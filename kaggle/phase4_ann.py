# %% [markdown]
# # Phase 4 — approximate FAISS indexes vs exact search for Dense, Dense+CE and AgreRank (2 × T4)
#
# Question: does an approximate-nearest-neighbour (ANN) index change, or even improve, the effectiveness of the
# dense first stage and of AgreRank's full-corpus re-query? The paper says AgreRank "re-queries the ANN index"
# without naming the index; all our earlier full-corpus runs used exact (flat) search.
#
# Inputs: `agreprf-phase2d` (query vectors, BM25 top-200, qrels, cached CE logits, index URLs, BeIR text repos) and
# `agreprf-phase4` (src/agreprf incl. ann.py; CE logits computed in Phase 2d; p4_manifest.json).
# Per collection (7 BEIR full corpora; DL19/20 on the full MS MARCO v1 passage corpus, 8.8M) and index variant:
#   dense top-200 (ArguAna: query's own document dropped, as Pyserini) → Dense, Dense+CE@200 (CE only),
#   Dense+CE-blend (AgreRank Eq. 6 on the dense list); AgreRank: paper seeds from BM25 top-200 × this index's
#   dense list, q' = Eq. 3 (α .65), re-query the SAME index top-200, gate β .5 → AgreRank, AgreRank+CE (Eq. 6, γ .5);
#   VPRF: dense top-3, α .5, re-query. Exact = torch brute force on GPU (as Phase 1d/2d).
# Variants: BEIR exact · HNSW32 ef 200/800 · HNSW16 ef 200 · IVF-Flat nprobe 1/8/64 · IVF-SQ8 nprobe 8/64 ·
#   IVF-PQ96 nprobe 8/64 · IVF-PQ48 nprobe 64 (nlist = 4√N). MS MARCO: exact · IVF4096-SQ8 / -PQ96 nprobe 8/64 ·
#   IVF4096-PQ48 nprobe 64 (HNSW-Flat and IVF-Flat need the 27 GB of vectors in RAM: not possible on Kaggle).
# Outputs (/kaggle/working/phase4[_dry]/, saved after every collection): res_<name>.json (per-query metrics per
# variant), ce_<name>.json (new CE logits), log.json.  **DRY_RUN = True first** (SciFact + NFCorpus, 8 queries).

# %%
DRY_RUN = False

import gc, json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

import numpy as np


def find_input(marker):
    for p in Path("/kaggle/input").rglob(marker):
        return p.parent
    raise FileNotFoundError(marker)


IN2D, IN4 = find_input("manifest.json"), find_input("p4_manifest.json")
WORK = Path("/kaggle/working") / ("phase4_dry" if DRY_RUN else "phase4c")
WORK.mkdir(parents=True, exist_ok=True)
SCRATCH = Path("/kaggle/tmp") if Path("/kaggle/tmp").exists() else Path("/tmp")
M, N_DRY, BUDGET_MIN = 200, 8, 690
CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"
BEIR_VARIANTS = [("exact", [0]), ("hnsw32", [200, 800]), ("hnsw16", [200]), ("ivfflat0", [1, 8, 64]),
                 ("ivfsq80", [8, 64]), ("ivfpq0x96", [8, 64]), ("ivfpq0x48", [64])]
MSMARCO_VARIANTS = [("exact", [0]), ("ivfsq84096", [8, 64]), ("ivfpq4096x96", [8, 64]), ("ivfpq4096x48", [64])]
if DRY_RUN:
    BEIR_VARIANTS = [("exact", [0]), ("hnsw16", [200]), ("ivfpq0x48", [8])]
PART = "b"      # runs b/c (2026-11-26/27): MS MARCO first + lean memory (c: FlatReader instead of mmap); BEIR only exact + PQ, with the dense-refine control
if PART == "b" and not DRY_RUN:
    BEIR_VARIANTS = [("exact", [0]), ("ivfpq0x96", [8, 64]), ("ivfpq0x48", [64])]
    MSMARCO_VARIANTS = [("exact", [0]), ("ivfpq4096x48", [64]), ("ivfpq4096x96", [8, 64]), ("ivfsq84096", [8, 64])]
t0 = time.time()
LOG = {"dry": DRY_RUN, "collections": {}, "errors": {}}


def log(m):
    print(f"[{(time.time() - t0) / 60:6.1f} min] {m}", flush=True)


def save_log():
    (WORK / "log.json").write_text(json.dumps(LOG, indent=1, default=str))


def mem():
    import psutil
    try:
        cg = int(Path("/sys/fs/cgroup/memory.current").read_text()) / 1e9
    except Exception:
        cg = -1.0
    return (f"rss {psutil.Process().memory_info().rss / 1e9:.1f} GB, cgroup {cg:.1f} GB, "
            f"avail {psutil.virtual_memory().available / 1e9:.1f} GB")


def index_size(index, key):
    """Serialized size for small indexes; analytic for MS MARCO (serializing would copy the whole index)."""
    if key != "msmarco":
        return A.index_bytes(index)
    import faiss as _f
    ivf = _f.extract_index_ivf(index)
    return int(ivf.ntotal * (ivf.code_size + 8) + ivf.nlist * ivf.d * 4)


sys.path.insert(0, str(IN4 / "src"))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faiss-cpu"], check=True)
import faiss  # noqa: E402
import torch  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from sentence_transformers import CrossEncoder  # noqa: E402
from agreprf import ann as A  # noqa: E402
from agreprf import ceprf as P  # noqa: E402
from agreprf import densesearch as D  # noqa: E402
assert hasattr(A, "FlatReader"), "stale agreprf-phase4 dataset version (needs ann.FlatReader)"

assert torch.cuda.is_available(), "GPU not enabled"
faiss.omp_set_num_threads(os.cpu_count())
MAN = json.loads((IN2D / "manifest.json").read_text())
subprocess.run(f"nvidia-smi --query-gpu=name,memory.total --format=csv; free -g; nproc; df -h /kaggle/working {SCRATCH}",
               shell=True)
ce_model = CrossEncoder(CE_MODEL, max_length=512, device="cuda")
ce_model.activation_fct = torch.nn.Identity()


def ce_predict(pairs, batch_size=128):
    if not pairs:
        return np.zeros(0)
    order = np.argsort([len(q) + len(d) for q, d in pairs], kind="stable")
    out = np.empty(len(pairs))
    out[order] = np.asarray(ce_model.predict([pairs[i] for i in order], batch_size=batch_size,
                                             show_progress_bar=False)).reshape(-1)
    return out


# %% [markdown]
# ## Index download, texts, exact search (as Phase 2d)

# %%
def get_index(key):
    info = MAN["index"][key]
    root = SCRATCH / f"idx_{key}"
    if not (root / "DONE").exists():
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True)
        log(f"downloading index {key} ...")
        cmd = (f"set -o pipefail; curl -sSfL --retry 5 '{info['url']}' | tee >(md5sum > {root}/md5.txt) "
               f"| tar -xz -C {root}")
        subprocess.run(["bash", "-c", cmd], check=True)
        time.sleep(5)
        got = (root / "md5.txt").read_text().split()[0]
        assert got == info["md5"], f"md5 mismatch {key}: {got}"
        (root / "DONE").write_text(got)
    d = next(p.parent for p in root.rglob("index"))
    xb = A.FlatReader.from_index(str(d / "index"))          # plain reads, no mmap (run b died at 29.5 GB RSS)
    ids = (d / "docid").read_text().split()
    assert len(ids) == xb.shape[0], (len(ids), xb.shape)
    log(f"index {key}: {xb.shape}")
    return xb, ids, {x: i for i, x in enumerate(ids)}


_PARQ = {}


def corpus_texts(key, need):
    need = {str(x) for x in need}
    if not need:
        return {}
    if key not in _PARQ:
        _PARQ[key] = hf_hub_download(MAN["index"][key]["hf"], "corpus/corpus-00000-of-00001.parquet",
                                     repo_type="dataset")
    pf = pq.ParquetFile(_PARQ[key])
    vs = pa.array(sorted(need))
    out = {}
    for b in pf.iter_batches(batch_size=200_000, columns=["_id", "title", "text"]):
        ids = pc.cast(b.column(0), pa.string())
        m = pc.is_in(ids, value_set=vs)
        if not pc.any(m).as_py():
            continue
        t = b.filter(m)
        for i, ti, tx in zip(pc.cast(t.column(0), pa.string()).to_pylist(), t.column(1).to_pylist(),
                             t.column(2).to_pylist()):
            out[i] = f"{ti or ''} {tx or ''}".strip()
    return out


def exact_search(Q, xb, k, qbatch=1024):
    I, S = [], []
    for i in range(0, len(Q), qbatch):
        ii, ss = D.topk_ip(np.ascontiguousarray(Q[i:i + qbatch], dtype=np.float32), xb, k, chunk=200_000)
        I.append(ii); S.append(ss)
    return np.vstack(I), np.vstack(S)


# %% [markdown]
# ## One (collection, index variant): dense → CE → AgreRank / VPRF re-query of the same index

# %%
def run_variant(label, searcher, xb, ids, pos, qids, Q, meta, qt, key, cache, new_logits, exact_lists):
    arguana = "arguana" in key
    kk = M + 1 if arguana else M

    def lists(I, S):
        out = []
        for qi, q in enumerate(qids):
            dd = [ids[j] if j >= 0 else None for j in I[qi]]
            dd, ss = A.drop_self(dd, S[qi].tolist(), q) if arguana else \
                ([d for d in dd if d is not None], [s for d, s in zip(dd, S[qi]) if d is not None])
            out.append((dd[:M], np.array(ss[:M])))
        return out

    ts = time.time()
    I, S = searcher(Q, kk)
    ms_q = (time.time() - ts) * 1000 / len(qids)
    dense = lists(I, S)
    # AgreRank + VPRF expanded queries from THIS variant's dense list
    QA, QV, seeds_n = [], [], []
    for qi, q in enumerate(qids):
        dl = dense[qi][0]
        sd = [(d, w) for d, w in A.agre_seeds(meta["bm25_top200"][q], dl) if d in pos]
        seeds_n.append(len(sd))
        QA.append(P.rocchio(Q[qi], np.asarray(xb[[pos[d] for d, _ in sd]]) if sd else [], [w for _, w in sd], 0.65))
        top3 = [pos[d] for d in dl[:3]]
        QV.append(P.rocchio(Q[qi], np.asarray(xb[top3]), [1.0] * len(top3), 0.5))
    IA, SA = searcher(np.asarray(QA, dtype=np.float32), kk)
    IV, SV = searcher(np.asarray(QV, dtype=np.float32), kk)
    agre_rq, vprf_rq = lists(IA, SA), lists(IV, SV)
    agre = []
    for qi, (dl, sc) in enumerate(agre_rq):
        cos = np.asarray(xb[[pos[d] for d in dl]], dtype=np.float32) @ Q[qi]
        g = A.gate(sc, cos, 0.5)
        o = np.argsort(-g, kind="stable")
        agre.append(([dl[i] for i in o], g[o]))
    # CE logits for every needed pair
    need = {(q, d) for qi, q in enumerate(qids) for d in dense[qi][0] + agre[qi][0] if f"{q}\t{d}" not in cache}
    tx = corpus_texts(key, {d for _, d in need})
    keys = [(q, d) for q, d in need if d in tx]
    lg = ce_predict([(qt[q], tx[d]) for q, d in keys])
    for (q, d), v in zip(keys, lg):
        cache[f"{q}\t{d}"] = new_logits[f"{q}\t{d}"] = float(v)

    def L(q, d):
        return cache.get(f"{q}\t{d}", -30.0)                 # no text → bottom

    rel_min = 2 if key == "msmarco" else 1
    R = {k: [] for k in ["dense", "dense_r100", "dense_ce", "dense_ce_blend", "agre", "agre_ce", "vprf",
                         "dense_refine", "dense_refine_ce_blend", "overlap10_exact", "overlap200_exact"]}
    for qi, q in enumerate(qids):
        rel = meta["qrels"][q]
        dl, ds = dense[qi]
        al, asc = agre[qi]
        dlg, alg = np.array([L(q, d) for d in dl]), np.array([L(q, d) for d in al])
        R["dense"].append(A.ndcg10(dl, rel))
        R["dense_r100"].append(A.recall(dl, rel, 100, rel_min))
        R["dense_ce"].append(A.ndcg10([dl[i] for i in np.argsort(-dlg, kind="stable")], rel))
        R["dense_ce_blend"].append(A.ndcg10([dl[i] for i in np.argsort(-A.paper_blend(dlg, ds), kind="stable")], rel))
        # control: the ANN top-200 re-scored with the exact vectors (FAISS "refine"), as AgreRank's gate does
        ex_s = np.asarray(xb[[pos[d] for d in dl]], dtype=np.float32) @ Q[qi]
        ro = np.argsort(-ex_s, kind="stable")
        R["dense_refine"].append(A.ndcg10([dl[i] for i in ro], rel))
        R["dense_refine_ce_blend"].append(A.ndcg10([dl[i] for i in np.argsort(-A.paper_blend(dlg, ex_s), kind="stable")],
                                                   rel))
        R["agre"].append(A.ndcg10(al, rel))
        R["agre_ce"].append(A.ndcg10([al[i] for i in np.argsort(-A.paper_blend(alg, asc), kind="stable")], rel))
        R["vprf"].append(A.ndcg10(vprf_rq[qi][0], rel))
        ex = exact_lists.get(q) if exact_lists else dl
        R["overlap10_exact"].append(len(set(dl[:10]) & set(ex[:10])) / 10)
        R["overlap200_exact"].append(len(set(dl) & set(ex)) / max(len(ex), 1))
    R["ms_per_query"], R["ce_new_pairs"], R["mean_seeds"] = ms_q, len(keys), float(np.mean(seeds_n))
    log(f"  {label}: dense {np.mean(R['dense']):.4f}  D+CE {np.mean(R['dense_ce']):.4f}  "
        f"AgreRank {np.mean(R['agre']):.4f}  Agre+CE {np.mean(R['agre_ce']):.4f}  VPRF {np.mean(R['vprf']):.4f}  "
        f"ov10 {np.mean(R['overlap10_exact']):.3f}  {ms_q:.2f} ms/q  CE+{len(keys)}")
    return R, {q: dense[qi][0] for qi, q in enumerate(qids)}


def load_coll(c):
    name = c["name"]
    z = np.load(IN2D / f"coll_{name}.npz")
    meta = json.loads((IN2D / f"coll_{name}.json").read_text())
    qids, qtexts, Q = [str(x) for x in z["qids"]], [str(x) for x in z["qtexts"]], z["q_vecs"].astype(np.float32)
    if DRY_RUN:
        qids, qtexts, Q = qids[:N_DRY], qtexts[:N_DRY], Q[:N_DRY]
    cache = json.loads((IN2D / f"ce_{name}.json").read_text())
    for f in [IN4 / f"ce_p2d_{name}.json", IN4 / f"ce_p4a_{name}.json"]:     # Phase 2d + Phase 4 run-a logits
        if f.exists():
            cache.update(json.loads(f.read_text()))
    return {"c": c, "name": name, "key": c["index"], "meta": meta, "qids": qids, "Q": Q,
            "qt": dict(zip(qids, qtexts)), "cache": cache, "new": {},
            "res": {"n": len(qids), "variants": {}, "build": {}}, "exact_lists": None}


def run_group(cs, xb, ids, pos):
    """Collections sharing one corpus (DL19 + DL20 on MS MARCO): each index is built ONCE, used for every
    collection, then freed before the next one is built (peak RAM = one index)."""
    S = [load_coll(c) for c in cs]
    key = S[0]["key"]
    variants = MSMARCO_VARIANTS if key == "msmarco" else BEIR_VARIANTS
    for spec, params in variants:
        if (time.time() - t0) / 60 > BUDGET_MIN:
            LOG["errors"]["time"] = f"budget reached at {key} {spec}"
            break
        index = None
        try:
            if spec != "exact":
                log(f"{key}: building {spec} ({mem()})")
                tb = time.time()
                index = A.build(spec, xb, chunk=100_000 if key == "msmarco" else 500_000)
                info = {"seconds": time.time() - tb, "bytes": index_size(index, key)}
                log(f"{key}: built {spec} in {info['seconds']:.0f}s, {info['bytes'] / 1e6:.0f} MB ({mem()})")
            for st in S:
                if spec != "exact":
                    st["res"]["build"][spec] = info
                for prm in params:
                    label = "exact" if spec == "exact" else f"{spec}@{prm}"
                    if index is None:
                        def searcher(Qx, k):
                            return exact_search(Qx, xb, k)
                    else:
                        A.set_param(index, prm)

                        def searcher(Qx, k, _ix=index):
                            return A.search(_ix, Qx, k)
                    log(f"{st['name']} {label}")
                    R, dl = run_variant(label, searcher, xb, ids, pos, st["qids"], st["Q"], st["meta"], st["qt"],
                                        key, st["cache"], st["new"], st["exact_lists"])
                    if spec == "exact":
                        st["exact_lists"] = dl
                    st["res"]["variants"][label] = R
                    (WORK / f"res_{st['name']}.json").write_text(json.dumps(st["res"]))
                    (WORK / f"ce_{st['name']}.json").write_text(json.dumps(st["new"]))
        except Exception:
            LOG["errors"][f"{key}|{spec}"] = traceback.format_exc()[-3000:]
            save_log()
            log(f"ERROR {key} {spec}: {LOG['errors'][f'{key}|{spec}'][-500:]}")
        del index
        gc.collect()
    for st in S:
        LOG["collections"][st["name"]] = {"n": len(st["qids"]), "variants": list(st["res"]["variants"]),
                                          "minutes": (time.time() - t0) / 60}
    save_log()


# %% [markdown]
# ## Run: groups of collections sharing a corpus

# %%
colls = {c["name"]: c for c in MAN["collections"]}
if DRY_RUN:
    groups = [["beir-scifact"], ["beir-nfcorpus"]]
elif PART == "b":
    groups = [["dl19-passage", "dl20-passage"]] + [[f"beir-{b}"] for b in
              ["scifact", "nfcorpus", "arguana", "scidocs", "fiqa", "trec-covid", "webis-touche2020"]]
else:
    groups = [[f"beir-{b}"] for b in ["scifact", "nfcorpus", "arguana", "scidocs", "fiqa", "trec-covid",
                                       "webis-touche2020"]] + [["dl19-passage", "dl20-passage"]]
loaded = None
for g in groups:
    if "time" in LOG["errors"]:
        break
    cs = [colls[n] for n in g]
    try:
        if loaded != cs[0]["index"]:
            if loaded is not None:
                del xb, ids, pos
                gc.collect()
                shutil.rmtree(SCRATCH / f"idx_{loaded}", ignore_errors=True)
            xb, ids, pos = get_index(cs[0]["index"])
            loaded = cs[0]["index"]
        run_group(cs, xb, ids, pos)
    except Exception:
        LOG["errors"]["|".join(g)] = traceback.format_exc()[-3000:]
        save_log()
        log(f"ERROR {g}: {LOG['errors']['|'.join(g)][-600:]}")
LOG["total_minutes"] = (time.time() - t0) / 60
save_log()
log("done")
