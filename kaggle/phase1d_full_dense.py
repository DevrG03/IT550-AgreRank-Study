# %% [markdown]
# # Phase 1D — full-corpus BGE-base on MS MARCO v1 (TREC DL19/20) + AgreRank (paper variant) with ANN re-query
#
# * Input dataset `agreprf-phase1d` (built on the Mac by `scripts/phase1d_prepare_kaggle.py`): our `agreprf` source,
#   DL19/20 queries, BM25 top-1000 runs (Pyserini, k1 0.9 b 0.4), qrels, a sample of pool docids.
# * Corpus vectors: Pyserini's prebuilt FAISS flat index `msmarco-v1-passage.bge-base-en-v1.5` (25.2 GB tar.gz),
#   streamed from the official URL into local disk with an md5 check, then memory-mapped (no 27 GB RAM load).
# * Search: exact inner product on the GPU, one sequential pass over the corpus for all queries at once.
# * Outputs (saved after every phase in /kaggle/working): dense runs + eval vs 2CR, stage-3 lists of every
#   AgreRank configuration (τ × α grid + "no consensus" ablation) with both cosines so β is swept on the Mac,
#   sample vectors to cross-check the Mac pool encoding. Cross-encoder (Eq. 6) runs on the Mac afterwards.
#
# **First run: keep `DRY_RUN = True`** (synthetic 50k-doc corpus, 3 queries per set, ~5 min). Then set it to False.

# %%
DRY_RUN = False

import json, os, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np

INPUT = Path("/kaggle/input/agreprf-phase1d")
if not (INPUT / "sample_docids.txt").exists():           # mount path differs between Kaggle versions: search for it
    INPUT = next(Path("/kaggle/input").rglob("sample_docids.txt")).parent
WORK = Path("/kaggle/working")
SCRATCH = Path("/kaggle/tmp") if Path("/kaggle/tmp").exists() else Path("/tmp")
INDEX_URL = ("https://rgw.cs.uwaterloo.ca/pyserini/indexes/faiss/"
             "faiss-flat.msmarco-v1-passage.bge-base-en-v1.5.20240107.tar.gz")
INDEX_MD5 = "b21fb6abee3be6da3b6f39c9f6d9f280"
K = 1000
TOPIC_SETS = ["dl19-passage", "dl20-passage"]
EXPECTED_2CR = {"dl19-passage": {"nDCG@10": 0.7016, "R@1K": 0.8427},
                "dl20-passage": {"nDCG@10": 0.6768, "R@1K": 0.8547}}
GRID_TAU = [0.7, 0.8, 0.9]
GRID_ALPHA = [0.5, 0.65, 0.8]

sys.path.insert(0, str(INPUT / "src"))
OUT = WORK / ("phase1d_dry" if DRY_RUN else "phase1d")
OUT.mkdir(parents=True, exist_ok=True)
t_start = time.time()


def log(msg):
    print(f"[{(time.time() - t_start) / 60:6.1f} min] {msg}", flush=True)


subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv; free -g; df -h /kaggle/working "
               f"{SCRATCH}", shell=True)
free_gb = shutil.disk_usage(SCRATCH).free / 1e9
log(f"scratch {SCRATCH}: {free_gb:.0f} GB free")
if not DRY_RUN:
    assert free_gb > 30, f"need > 30 GB free in {SCRATCH} for the extracted 27 GB index (have {free_gb:.0f} GB)"

# %%
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faiss-cpu", "ir-measures"], check=True)
import torch  # noqa: E402
import ir_measures  # noqa: E402
from ir_measures import nDCG, R, AP  # noqa: E402
from agreprf import agrerank as A  # noqa: E402
from agreprf import densesearch as D  # noqa: E402
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
log(f"device={DEVICE}, torch={torch.__version__}")

# %% [markdown]
# ## 1. Inputs

# %%
def read_topics(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        qid, text = line.split("\t", 1)
        out[qid] = text
    return out


def read_run(path, k=K):
    run = {}
    for line in Path(path).read_text().splitlines():
        qid, _, docid, rank, score, _ = line.split()
        if int(rank) <= k:
            run.setdefault(qid, {})[docid] = float(score)
    return run


topics = {t: read_topics(INPUT / "topics" / f"{t}.tsv") for t in TOPIC_SETS}
bm25 = {t: read_run(INPUT / "runs" / f"run.msmarco-v1-passage.bm25-default.{t}.txt") for t in TOPIC_SETS}
qrels = {t: list(ir_measures.read_trec_qrels(str(INPUT / "qrels" / f"{t}.txt"))) for t in TOPIC_SETS}
sample_docids = (INPUT / "sample_docids.txt").read_text().split()
for t in TOPIC_SETS:                                       # BM25 run has all 200 DL20 topics; keep the judged ones
    bm25[t] = {q: bm25[t][q] for q in topics[t]}
if DRY_RUN:
    for t in TOPIC_SETS:
        keep = sorted(topics[t], key=int)[:3]
        topics[t] = {q: topics[t][q] for q in keep}
        bm25[t] = {q: bm25[t][q] for q in keep}
log({t: len(topics[t]) for t in TOPIC_SETS})

# %% [markdown]
# ## 2. Corpus vectors (stream + md5 + extract, or synthetic in DRY_RUN)

# %%
if DRY_RUN:
    import faiss
    rng = np.random.default_rng(0)
    ids = sorted({d for t in TOPIC_SETS for r in bm25[t].values() for d in r} | set(sample_docids))
    ids += [f"filler{i}" for i in range(50_000 - len(ids))]
    x = rng.normal(size=(len(ids), 768)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    idx_dir = SCRATCH / "dry_index"
    idx_dir.mkdir(parents=True, exist_ok=True)
    fi = faiss.IndexFlatIP(768)
    fi.add(x)
    faiss.write_index(fi, str(idx_dir / "index"))
    (idx_dir / "docid").write_text("\n".join(ids) + "\n")
else:
    idx_root = SCRATCH / "bge_index"
    marker = idx_root / "DONE"
    if not marker.exists():
        shutil.rmtree(idx_root, ignore_errors=True)
        idx_root.mkdir(parents=True)
        log("streaming 25.2 GB index (download | md5 | untar) ...")
        cmd = (f"set -o pipefail; curl -sSfL --retry 5 '{INDEX_URL}' | tee >(md5sum > {idx_root}/md5.txt) "
               f"| tar -xz -C {idx_root}")
        subprocess.run(["bash", "-c", cmd], check=True)
        time.sleep(5)                                              # let the md5 subshell flush
        got = (idx_root / "md5.txt").read_text().split()[0]
        assert got == INDEX_MD5, f"md5 mismatch {got}"
        marker.write_text(got)
    idx_dir = next(p.parent for p in idx_root.rglob("index"))
log(f"index dir {idx_dir}: {sorted(os.listdir(idx_dir))}")

xb = D.faiss_flat_vectors(str(idx_dir / "index"))
docids = (idx_dir / "docid").read_text().split()
assert len(docids) == xb.shape[0], (len(docids), xb.shape)
pos = {d: i for i, d in enumerate(docids)}
log(f"corpus {xb.shape}")


def get_vecs(dids):
    rows = np.array([pos[d] for d in dids], dtype=np.int64)
    order = np.argsort(rows)                                       # sequential reads from the memmap
    out = np.empty((len(rows), xb.shape[1]), dtype=np.float32)
    out[order] = xb[rows[order]]
    return out

# %% [markdown]
# ## 3. Pass 1 — dense retrieval for all queries (check vs 2CR)

# %%
qids_all, qvecs_all = [], []
for t in TOPIC_SETS:
    qs = list(topics[t])
    v = D.encode_queries_bge([topics[t][q] for q in qs], device=DEVICE)
    qids_all += [(t, q) for q in qs]
    qvecs_all.append(v)
qvecs_all = np.vstack(qvecs_all)
log(f"encoded {len(qids_all)} queries")
I1, S1 = D.topk_ip(qvecs_all, xb, K, device=DEVICE, progress=True)
log("pass 1 done")

dense = {t: {} for t in TOPIC_SETS}
for r, (t, q) in enumerate(qids_all):
    dense[t][q] = {docids[i]: float(s) for i, s in zip(I1[r], S1[r])}
dense_eval = {}
for t in TOPIC_SETS:
    with open(OUT / f"run.dense-bge-base.{t}.txt", "w") as f:
        for q, ds in dense[t].items():
            for rank, (d, s) in enumerate(sorted(ds.items(), key=lambda x: -x[1]), 1):
                f.write(f"{q} Q0 {d} {rank} {s:.6f} bge-base-flat\n")
    run = [ir_measures.ScoredDoc(q, d, s) for q, ds in dense[t].items() for d, s in ds.items()]
    agg = ir_measures.calc_aggregate([nDCG @ 10, R(rel=2) @ 1000, AP(rel=2)], qrels[t], run)
    dense_eval[t] = {str(k): v for k, v in agg.items()}
    log(f"{t} dense: {dense_eval[t]}  (2CR {EXPECTED_2CR[t]}; DRY_RUN numbers are meaningless)")
np.savez_compressed(OUT / "pass1_qvecs.npz", qids=np.array([f"{t}|{q}" for t, q in qids_all]), qvecs=qvecs_all)
(OUT / "dense_eval.json").write_text(json.dumps(dense_eval, indent=2))

# %% [markdown]
# ## 4. Expansions for every configuration (stages 1-2), then pass 2 — re-query all expanded vectors at once

# %%
configs = [{"name": f"tau{tau}_alpha{alpha}", "tau": tau, "alpha": alpha, "consensus": True}
           for tau in GRID_TAU for alpha in GRID_ALPHA]
configs.append({"name": "noconsensus_alpha0.65", "tau": 0.8, "alpha": 0.65, "consensus": False})

exp_vecs, exp_meta = [], []
for c in configs:
    p = A.Params(tau=c["tau"], alpha=c["alpha"])
    for r, (t, q) in enumerate(qids_all):
        ex = A.full_expand(bm25[t][q], dense[t][q], qvecs_all[r], get_vecs, p, use_consensus=c["consensus"])
        exp_vecs.append(ex.expanded.astype(np.float32))
        exp_meta.append({"config": c["name"], "topics": t, "qid": q, "seeds": ex.seeds,
                         "weights": [float(w) for w in ex.weights], "n_consensus": ex.n_consensus,
                         "fallback": ex.fallback, "row": r})
exp_vecs = np.vstack(exp_vecs)
(OUT / "expansions.json").write_text(json.dumps({"configs": configs, "meta": exp_meta}))
log(f"{len(exp_vecs)} expanded vectors ({len(configs)} configs)")

I2, S2 = D.topk_ip(exp_vecs, xb, K, device=DEVICE, progress=True)
log("pass 2 done")

# cos(v_q, v_d) for every re-query hit (needed for gating at any β)
orig = np.empty_like(S2)
uniq = np.unique(I2)
vec_u = np.empty((len(uniq), xb.shape[1]), dtype=np.float32)
for s in range(0, len(uniq), 200_000):
    vec_u[s:s + 200_000] = xb[uniq[s:s + 200_000]]
loc = np.searchsorted(uniq, I2)
for j, m in enumerate(exp_meta):
    orig[j] = vec_u[loc[j]] @ qvecs_all[m["row"]]
np.savez_compressed(OUT / "pass2_stage3.npz", doc_idx=I2.astype(np.int32), exp_scores=S2.astype(np.float32),
                    orig_scores=orig.astype(np.float32))
(OUT / "docids_used.json").write_text(json.dumps({int(i): docids[i] for i in uniq}))
log("saved pass-2 lists")

# %% [markdown]
# ## 5. Quick look (no CE): AgreRank paper variant, β = 0.5, vs dense

# %%
summary = {}
for c in configs:
    rows = [j for j, m in enumerate(exp_meta) if m["config"] == c["name"]]
    for t in TOPIC_SETS:
        run = []
        for j in rows:
            m = exp_meta[j]
            if m["topics"] != t:
                continue
            st3 = A.full_stage3(S2[j], orig[j], 0.5)
            run += [ir_measures.ScoredDoc(m["qid"], docids[i], float(s)) for i, s in zip(I2[j], st3)]
        agg = ir_measures.calc_aggregate([nDCG @ 10, R(rel=2) @ 1000], qrels[t], run)
        fb = sum(exp_meta[j]["fallback"] for j in rows if exp_meta[j]["topics"] == t)
        summary.setdefault(c["name"], {})[t] = {**{str(k): v for k, v in agg.items()}, "fallback_queries": fb}
    log(f"{c['name']}: {summary[c['name']]}")
(OUT / "stage3_eval_beta0.5.json").write_text(json.dumps(summary, indent=2))

# %% [markdown]
# ## 6. Sample vectors for the Mac pool-encoding cross-check, then pack outputs

# %%
have = [d for d in sample_docids if d in pos]
np.savez_compressed(OUT / "sample_vectors.npz", docids=np.array(have), vecs=get_vecs(have))
shutil.make_archive(str(WORK / OUT.name), "zip", OUT)
log(f"done; outputs in {OUT} and {OUT.name}.zip: {sorted(os.listdir(OUT))}")
