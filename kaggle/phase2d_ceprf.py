# %% [markdown]
# # Phase 2d — idea 3: CE-verified feedback seeds + full-corpus dense re-query (GPU)
#
# Input dataset `agreprf-phase2d` (scripts/phase2d_prepare_kaggle.py). For each collection (DL19, DL20 on the full
# MS MARCO v1 passage corpus; 7 BEIR sets on their full corpora), with BGE-base and ms-marco-MiniLM-L-12-v2:
#   1. dense top-300 over the whole corpus (exact inner product, Pyserini's prebuilt FAISS flat index)
#   2. CE logits for the dense top-300 (fp32, raw logits, as every earlier phase; cached pairs reused)
#   3. seeds per arm (src/agreprf/ceprf.py): vprf | agre | ce | ce_agree;  Rocchio q' (AgreRank Eq. 3)
#   4. full-corpus re-query top-200 for every configuration in one pass
#   5. CE logits for the new documents of dense top-200 ∪ re-query top-200
# Configurations: full grid (k × α) on DL19 + DL20; DL19 picks one config per arm (CE-only nDCG@10 of the union),
# which is the only config run on BEIR (plus the paper's agre α = .65). Evaluation/fusion/significance on the Mac
# (scripts/phase2d_eval.py). Doc texts: BeIR corpora on the HF Hub ("title text", as the Pyserini flat indexes);
# checked against the Mac's texts + logits (parity_*.json) before use.
#
# Outputs (saved after every collection) in /kaggle/working/phase2d[_dry]/: lists_<name>.json.gz, ce_<name>.json,
# log.json.  **DRY_RUN = True first**: SciFact (as dev) + NFCorpus, 8 queries each, + MS MARCO text parity only.

# %%
DRY_RUN = False

import gzip, json, shutil, subprocess, sys, time, traceback
from pathlib import Path

import numpy as np

INPUT = Path("/kaggle/input/agreprf-phase2d")
if not (INPUT / "manifest.json").exists():
    INPUT = next(Path("/kaggle/input").rglob("manifest.json")).parent
WORK = Path("/kaggle/working") / ("phase2d_dry" if DRY_RUN else "phase2d")
WORK.mkdir(parents=True, exist_ok=True)
SCRATCH = Path("/kaggle/tmp") if Path("/kaggle/tmp").exists() else Path("/tmp")
M, M_BUDGET = 200, 300
GRID_COLLS = ["beir-scifact"] if DRY_RUN else ["dl19-passage", "dl20-passage"]
DEV = GRID_COLLS[0]
N_DRY = 8
CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"
t0 = time.time()
LOG = {"dry": DRY_RUN, "collections": {}, "errors": {}}


def log(m):
    print(f"[{(time.time() - t0) / 60:6.1f} min] {m}", flush=True)


def save_log():
    (WORK / "log.json").write_text(json.dumps(LOG, indent=1, default=str))


sys.path.insert(0, str(INPUT / "src"))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faiss-cpu"], check=True)
import torch  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from sentence_transformers import CrossEncoder  # noqa: E402
from agreprf import ceprf as P  # noqa: E402
from agreprf import densesearch as D  # noqa: E402

assert torch.cuda.is_available(), "GPU not enabled"
MAN = json.loads((INPUT / "manifest.json").read_text())
subprocess.run(f"nvidia-smi --query-gpu=name,memory.total --format=csv; free -g; df -h /kaggle/working {SCRATCH}",
               shell=True)
ce_model = CrossEncoder(CE_MODEL, max_length=512, device="cuda")
ce_model.activation_fct = torch.nn.Identity()


def ce_predict(pairs, batch_size=128):
    """Raw CE logits, batched by length; returned in input order."""
    if not pairs:
        return np.zeros(0)
    order = np.argsort([len(q) + len(d) for q, d in pairs], kind="stable")
    out = np.empty(len(pairs))
    out[order] = np.asarray(ce_model.predict([pairs[i] for i in order], batch_size=batch_size,
                                             show_progress_bar=False)).reshape(-1)
    return out


# %% [markdown]
# ## Helpers: index download, corpus texts, search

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
    xb = D.faiss_flat_vectors(str(d / "index"))
    ids = (d / "docid").read_text().split()
    assert len(ids) == xb.shape[0], (len(ids), xb.shape)
    log(f"index {key}: {xb.shape}")
    return xb, ids, {x: i for i, x in enumerate(ids)}


_PARQ = {}


def corpus_texts(key, need):
    """{docid: 'title text'} for the docids in `need`, from the BeIR corpus parquet on the HF Hub."""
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


def search(Q, xb, k, qbatch=1024):
    I, S = [], []
    for i in range(0, len(Q), qbatch):
        ii, ss = D.topk_ip(np.ascontiguousarray(Q[i:i + qbatch], dtype=np.float32), xb, k, chunk=200_000)
        I.append(ii); S.append(ss)
    return np.vstack(I), np.vstack(S)


def parity(name, key):
    par = json.loads((INPUT / f"parity_{name}.json").read_text())
    hf = corpus_texts(key, [r["docid"] for r in par])
    same = np.mean([hf.get(r["docid"]) == r["text"] for r in par])
    l_mac = ce_predict([(r["q"], r["text"]) for r in par])
    ok = [r for r in par if r["docid"] in hf]
    l_hf = ce_predict([(r["q"], hf[r["docid"]]) for r in ok])
    d_model = float(np.abs(l_mac - np.array([r["logit"] for r in par])).max())
    d_text = float(np.abs(l_hf - np.array([r["logit"] for r in ok])).max()) if ok else None
    res = {"n": len(par), "hf_found": len(ok) / max(len(par), 1), "text_equal": float(same),
           "max_dlogit_model": d_model, "max_dlogit_hf_text": d_text}
    log(f"parity {name}: {res}")
    assert d_model < 5e-2, "CE logits differ from the cached ones"
    return res


# %% [markdown]
# ## Per-collection pipeline

# %%
def run_collection(c, cfgs, xb, ids, pos):
    name, key = c["name"], c["index"]
    z = np.load(INPUT / f"coll_{name}.npz")
    meta = json.loads((INPUT / f"coll_{name}.json").read_text())
    qids, qtexts, Q = [str(x) for x in z["qids"]], [str(x) for x in z["qtexts"]], z["q_vecs"]
    if DRY_RUN:
        qids, qtexts, Q = qids[:N_DRY], qtexts[:N_DRY], Q[:N_DRY]
    qt = dict(zip(qids, qtexts))
    st = {"n": len(qids), "configs": cfgs, "parity": parity(name, key)}
    cache = json.loads((INPUT / f"ce_{name}.json").read_text())
    new_logits, missing_text = {}, set()

    def score(pairs_by_q):
        need = {d for q, ds in pairs_by_q.items() for d in ds if f"{q}\t{d}" not in cache}
        tx = corpus_texts(key, need)
        missing_text.update(need - set(tx))
        keys = [(q, d) for q, ds in pairs_by_q.items() for d in ds if f"{q}\t{d}" not in cache and d in tx]
        ts = time.time()
        lg = ce_predict([(qt[q], tx[d]) for q, d in keys])
        for (q, d), v in zip(keys, lg):
            cache[f"{q}\t{d}"] = new_logits[f"{q}\t{d}"] = float(v)
        log(f"  {name}: CE {len(keys)} new pairs ({len(keys) / max(time.time() - ts, 1e-6):.0f}/s); "
            f"docs without text so far: {len(missing_text)}")
        return len(keys)

    # 1. dense top-300
    I, S = search(Q, xb, M_BUDGET)
    d0 = {q: [ids[j] for j in I[i]] for i, q in enumerate(qids)}
    d0s = {q: S[i].tolist() for i, q in enumerate(qids)}
    st["d0_top10_overlap_official"] = float(np.mean([len(set(d0[q][:10]) & set(meta["dense_top10"][q])) / 10
                                                    for q in qids]))
    log(f"{name}: dense top-10 overlap with the official run {st['d0_top10_overlap_official']:.3f}")
    # 2. CE on dense top-300
    st["ce_pairs_d0"] = score({q: d0[q] for q in qids})

    def lg(q, d):
        return cache.get(f"{q}\t{d}", -np.inf)                 # no text → never ranked up

    ce_rank = {q: P.ce_order(d0[q][:M], [lg(q, d) for d in d0[q][:M]]) for q in qids}
    # 3. Rocchio vectors for every (query, config)
    rows, QP = [], []
    qidx = {q: i for i, q in enumerate(qids)}
    for i, q in enumerate(qids):
        bmt = set(meta["bm25_top200"][q])
        for cfg in cfgs:
            arm, k, a = P.parse(cfg)
            sd, w = P.seeds(arm, k, d0[q], ce_rank[q], meta["agre_seeds"][q], bmt)
            keep = [(pos[d], wi) for d, wi in zip(sd, w) if d in pos]
            vec = P.rocchio(Q[i], np.asarray(xb[[r for r, _ in keep]]) if keep else [], [wi for _, wi in keep], a)
            rows.append((q, cfg, [d for d in sd]))
            QP.append(vec)
    QP = np.asarray(QP, dtype=np.float32)
    # 4. re-query
    I2, S2 = search(QP, xb, M)
    rq = {}
    for r, (q, cfg, sd) in enumerate(rows):
        rq.setdefault(cfg, {})[q] = [ids[j] for j in I2[r]]
    log(f"{name}: re-query done for {len(rows)} (query, config) vectors")
    # 5. CE on new docs of the unions
    un = {cfg: {q: P.union(d0[q], rq[cfg][q], M) for q in qids} for cfg in cfgs}
    st["ce_pairs_new"] = score({q: sorted({d for cfg in cfgs for d in un[cfg][q]}) for q in qids})
    # scores q·d and q'·d for every union doc (fusion on the Mac)
    out_un, seeds_out = {}, {}
    for r, (q, cfg, sd) in enumerate(rows):
        docs = un[cfg][q]
        V = np.asarray(xb[[pos[d] for d in docs]], dtype=np.float32)
        i = qidx[q]
        out_un.setdefault(cfg, {})[q] = [[d, float(a), float(b)] for d, a, b in
                                         zip(docs, V @ Q[i], V @ QP[r])]
        seeds_out.setdefault(cfg, {})[q] = sd
    # quick CE-only nDCG@10 (selection on DEV; sanity elsewhere)
    rel = meta["qrels"]
    nd = {"dense+ce@200": [P.ndcg10(ce_rank[q], rel[q]) for q in qids],
          "dense+ce@300": [P.ndcg10(P.ce_order(d0[q], [lg(q, d) for d in d0[q]]), rel[q]) for q in qids]}
    for cfg in cfgs:
        nd[cfg] = [P.ndcg10(P.ce_order(un[cfg][q], [lg(q, d) for d in un[cfg][q]]), rel[q]) for q in qids]
    st["ndcg10_ce_only"] = {k: float(np.mean(v)) for k, v in nd.items()}
    st["union_size"] = {cfg: float(np.mean([len(un[cfg][q]) for q in qids])) for cfg in cfgs}
    st["missing_text"] = len(missing_text)
    with gzip.open(WORK / f"lists_{name}.json.gz", "wt") as f:
        json.dump({"qids": qids, "d0": {q: [[d, s] for d, s in zip(d0[q], d0s[q])] for q in qids},
                   "union": out_un, "seeds": seeds_out}, f)
    (WORK / f"ce_{name}.json").write_text(json.dumps(new_logits))
    st["minutes"] = (time.time() - t0) / 60
    LOG["collections"][name] = st
    save_log()
    top = sorted(st["ndcg10_ce_only"].items(), key=lambda x: -x[1])[:6]
    log(f"{name} done: dense+ce@200 {st['ndcg10_ce_only']['dense+ce@200']:.4f}; best {top}")
    return {k: np.array(v) for k, v in nd.items()}


# %% [markdown]
# ## Run: DEV grid → selection → other collections (save after each)

# %%
colls = {c["name"]: c for c in MAN["collections"]}
if DRY_RUN:
    names = ["beir-scifact", "beir-nfcorpus"]
    try:
        LOG["dry_msmarco_text_parity"] = parity("dl19-passage", "msmarco")
    except Exception:
        LOG["errors"]["dry_msmarco_parity"] = traceback.format_exc()[-3000:]
    save_log()
else:
    names = GRID_COLLS + [n for n in colls if n not in GRID_COLLS]
selected = None
loaded = (None, None)
for name in names:
    c = colls[name]
    try:
        if loaded[0] != c["index"]:
            if loaded[0] is not None:
                del xb, ids, pos
                shutil.rmtree(SCRATCH / f"idx_{loaded[0]}", ignore_errors=True)       # free disk (MS MARCO 27 GB)
            xb, ids, pos = get_index(c["index"])
            loaded = (c["index"], None)
        if name in GRID_COLLS:
            cfgs = P.configs()
        else:
            cfgs = sorted(set(selected.values()) | {"agre|a0.65"})
        nd = run_collection(c, cfgs, xb, ids, pos)
        if name == DEV:
            selected = {arm: max((k for k in nd if k.startswith(arm + "|")), key=lambda k: nd[k].mean())
                        for arm in P.ARMS}
            LOG["selected_on_dev"] = selected
            save_log()
            log(f"selected on {DEV}: {selected}")
    except Exception:
        LOG["errors"][name] = traceback.format_exc()[-3000:]
        save_log()
        log(f"ERROR {name}: {LOG['errors'][name][-600:]}")
        if name == DEV:
            raise
log("done")
LOG["total_minutes"] = (time.time() - t0) / 60
save_log()
