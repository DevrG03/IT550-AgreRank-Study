# %% [markdown]
# # Phase 1E — stronger open encoders + the paper's own TREC DL21/22 setting (GPU T4)
#
# 1. DL21/22 BM25 pools (top-1000, Pyserini msmarco-v2-passage, k1 0.9 b 0.4; checked against 2CR) + passage texts.
# 2. Encode queries + pool passages of DL19/20/21/22 with five open encoders (BGE-base, BGE-large, gte-large-en-v1.5,
#    Stella-400M-v5, Qwen3-Embedding-4B); sanity: dense-pool nDCG@10 per model/topic.
# 3. Cross-encoder (ms-marco-MiniLM-L-12-v2, raw logits, fp32 — same as Phase 1) on EVERY (query, pool passage) pair,
#    so the CE is independent of the encoder.
# Outputs (/kaggle/working): pool_<topic>.json, texts_<topic>.json, vecs_<model>_<topic>.npz, ce_<topic>.json, log.json
# Evaluation (AgreRank etc.) runs on the Mac with the tested code (scripts/phase1e_assemble.py → phase1c_eval.py).

# %%
DRY_RUN = False  # True: 2 queries per topic, 40 passages per pool, all models, all checks (~25 min incl. index download)

import json, os, subprocess, sys, time, traceback
from pathlib import Path

import numpy as np

INPUT = Path("/kaggle/input/agreprf-phase1e")
if not (INPUT / "pool_dl19-passage.json").exists():
    INPUT = next(Path("/kaggle/input").rglob("pool_dl19-passage.json")).parent
WORK = Path("/kaggle/working")
SCRATCH = Path("/kaggle/tmp") if Path("/kaggle/tmp").exists() else Path("/tmp")
SFX = "_dry" if DRY_RUN else ""
NQ, NDOC = (2, 40) if DRY_RUN else (None, None)
TOPICS = ["dl19-passage", "dl20-passage", "dl21-passage", "dl22-passage"]
REF_BM25 = {"dl21-passage": 0.4458, "dl22-passage": 0.2692}      # Pyserini 2CR msmarco-v2-passage BM25 nDCG@10
LOG = {"dry_run": DRY_RUN, "errors": {}}
t0 = time.time()


def log(m):
    print(f"[{(time.time() - t0) / 60:6.1f} min] {m}", flush=True)


def save_log():
    (WORK / f"log{SFX}.json").write_text(json.dumps(LOG, indent=1, default=str))


def pip(*a):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *a], check=True)


pip("ir_measures", "install-jdk")
import torch  # noqa: E402
import ir_measures  # noqa: E402
from ir_measures import nDCG  # noqa: E402

assert torch.cuda.is_available(), "GPU not enabled"
import sentence_transformers, transformers  # noqa: E402,E401
LOG["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__,
                   "sentence_transformers": sentence_transformers.__version__, "gpu": torch.cuda.get_device_name(0)}
log(LOG["versions"])

# %% Step 1 — DL21/22 BM25 pools on MS MARCO v2 (Pyserini, Java 21)
import jdk  # noqa: E402
java_home = next(Path("/tmp/jdk").glob("jdk-21*"), None) if Path("/tmp/jdk").exists() else None
if java_home is None:
    java_home = Path(jdk.install("21", path="/tmp/jdk"))
os.environ["JAVA_HOME"] = str(java_home)
os.environ["PATH"] = f"{java_home}/bin:" + os.environ["PATH"]
os.environ["PYSERINI_CACHE"] = str(SCRATCH / "pyserini_cache")
# Keep Kaggle's torch / transformers: install pyserini under constraints of what is already installed.
frz = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines()
keep = [line for line in frz if line.split("==")[0].lower() in
        ("torch", "transformers", "sentence-transformers", "numpy", "tokenizers")]
Path("/tmp/constraints.txt").write_text("\n".join(keep) + "\n")
pip("-c", "/tmp/constraints.txt", "pyserini==2.4.0", "faiss-cpu")
from pyserini.search import get_qrels_file, get_topics  # noqa: E402
from pyserini.search.lucene import LuceneSearcher  # noqa: E402


def qrels_of(topic):
    return list(ir_measures.read_trec_qrels(get_qrels_file(topic)))


def ndcg10(qrels, run):  # run: {qid: {docid: score}}; only the run's queries (dry run uses a subset)
    qrels = [q for q in qrels if q.query_id in run]
    return ir_measures.calc_aggregate([nDCG @ 10], qrels, run)[nDCG @ 10]


log("loading msmarco-v2-passage BM25 index (39 GB download on first use)")
searcher = LuceneSearcher.from_prebuilt_index("msmarco-v2-passage")
searcher.set_bm25(0.9, 0.4)
for topic in ("dl21-passage", "dl22-passage"):
    tname = topic.split("-")[0]                                     # dl21 / dl22
    tq = {str(k): v["title"] for k, v in get_topics(tname).items()}
    qrels = qrels_of(topic)
    judged = sorted({q.query_id for q in qrels})
    hits = searcher.batch_search([tq[q] for q in judged], judged, k=1000, threads=4)
    run = {q: {h.docid: float(h.score) for h in hits[q]} for q in judged}
    got = ndcg10(qrels, run)
    LOG.setdefault("bm25_check", {})[topic] = {"ndcg10": got, "ref_2cr": REF_BM25[topic], "n_queries": len(judged)}
    log(f"{topic}: {len(judged)} judged queries, BM25 nDCG@10 {got:.4f} (2CR {REF_BM25[topic]})")
    qids = judged[:NQ] if NQ else judged
    pool = {"qids": qids, "qtexts": [tq[q] for q in qids], "offsets": [0], "cand_ids": [], "bm25": []}
    for q in qids:
        top = hits[q][:NDOC] if NDOC else hits[q]
        pool["cand_ids"] += [h.docid for h in top]
        pool["bm25"] += [round(float(h.score), 4) for h in top]
        pool["offsets"].append(len(pool["cand_ids"]))
    texts = {}
    for d in set(pool["cand_ids"]):
        j = json.loads(searcher.doc(d).raw())
        texts[d] = j.get("passage") or j.get("contents") or j.get("text") or ""
    LOG.setdefault("empty_texts", {})[topic] = sum(not t for t in texts.values())
    (WORK / f"pool_{topic}{SFX}.json").write_text(json.dumps(pool))
    (WORK / f"texts_{topic}{SFX}.json").write_text(json.dumps(texts))
    save_log()
for t, v in LOG["bm25_check"].items():              # warn, don't stop: the encoders are still useful on DL19/20
    v["ok"] = abs(v["ndcg10"] - v["ref_2cr"]) < 2e-3
    if not v["ok"]:
        log(f"WARNING {t}: BM25 nDCG@10 {v['ndcg10']:.4f} differs from 2CR {v['ref_2cr']}")
log(f"empty passage texts: {LOG['empty_texts']}")
save_log()

# %% Load all four pools (DL19/20 from the input dataset, DL21/22 from step 1)
POOLS, TEXTS = {}, {}
for topic in TOPICS:
    src = INPUT if topic in ("dl19-passage", "dl20-passage") else WORK
    sfx = "" if src == INPUT else SFX
    p = json.loads((src / f"pool_{topic}{sfx}.json").read_text())
    tx = json.loads((src / f"texts_{topic}{sfx}.json").read_text())
    if DRY_RUN and src == INPUT:                                     # cut DL19/20 to the dry-run size as well
        o = p["offsets"]
        keep_q = range(min(NQ, len(p["qids"])))
        cand = [p["cand_ids"][o[i]:o[i] + NDOC] for i in keep_q]
        bm = [p["bm25"][o[i]:o[i] + NDOC] for i in keep_q]
        p = {"qids": p["qids"][:NQ], "qtexts": p["qtexts"][:NQ], "cand_ids": sum(cand, []), "bm25": sum(bm, []),
             "offsets": list(np.cumsum([0] + [len(c) for c in cand]).tolist())}
        (WORK / f"pool_{topic}{SFX}.json").write_text(json.dumps(p))
    POOLS[topic], TEXTS[topic] = p, tx
    log(f"{topic}: {len(p['qids'])} queries, {len(p['cand_ids'])} candidates")

# %% Step 2 — encoders, each in its own subprocess (a CUDA error in one model cannot poison the others)
# gte-large / Stella ship custom model code that breaks on transformers 5.x (removed get_extended_attention_mask):
# they run with a transformers-4.56 overlay put in front of Kaggle's packages via PYTHONPATH (pip --target, --no-deps:
# Kaggle's torch etc. are reused). A venv is not possible: Kaggle's python has no ensurepip (dry run v3).
TF4 = Path("/tmp/tf4lib")
try:
    if not (TF4 / "transformers").exists():
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(TF4),
                        "transformers==4.56.2", "sentence-transformers==5.1.2", "huggingface_hub==0.36.0",
                        "tokenizers==0.22.1"], check=True)
except Exception:
    LOG["errors"]["tf4_overlay"] = traceback.format_exc()[-3000:]
    save_log()
ENVS = {"default": dict(os.environ),
        "tf4": {**os.environ, "PYTHONPATH": f"{TF4}:{os.environ.get('PYTHONPATH', '')}".rstrip(":")}}

BGE_Q = "Represent this sentence for searching relevant passages: "
MODELS = {
    "bge-base": dict(name="BAAI/bge-base-en-v1.5", q=dict(prompt=BGE_Q), topics=["dl21-passage", "dl22-passage"]),
    "bge-large": dict(name="BAAI/bge-large-en-v1.5", q=dict(prompt=BGE_Q)),
    "gte-large": dict(name="Alibaba-NLP/gte-large-en-v1.5", q={}, trust=True, env="tf4"),
    "stella-400m": dict(name="NovaSearch/stella_en_400M_v5", alt="dunzhang/stella_en_400M_v5", q=dict(prompt_name="s2p_query"),
                        trust=True, env="tf4", config_kwargs={"use_memory_efficient_attention": False, "unpad_inputs": False}),
    "qwen3-4b": dict(name="Qwen/Qwen3-Embedding-4B", q=dict(prompt_name="query"), dtype="float16", batch=16,
                     tokenizer_kwargs={"padding_side": "left"}, parity=True),
}

WORKER = r"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from sentence_transformers import SentenceTransformer
key, spec, jobs, out_dir = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3]), Path(sys.argv[4])
res = {"versions": {"transformers": __import__("transformers").__version__}}

def load(dtype, device="cuda"):
    kw = dict(device=device, trust_remote_code=spec.get("trust", False))
    for k in ("config_kwargs", "tokenizer_kwargs"):
        if spec.get(k):
            kw[k] = spec[k]
    if dtype:
        kw["model_kwargs"] = {"torch_dtype": getattr(torch, dtype)}
    try:
        m = SentenceTransformer(spec["name"], **kw)
    except Exception:
        if not spec.get("alt"):
            raise
        m = SentenceTransformer(spec["alt"], **kw)
    m.max_seq_length = 512
    return m

def enc(model, texts, batch, **kw):
    order = np.argsort([len(t) for t in texts], kind="stable")
    e = model.encode([texts[i] for i in order], batch_size=batch, normalize_embeddings=True, convert_to_numpy=True,
                     show_progress_bar=False, **kw).astype(np.float32)
    out = np.empty_like(e); out[order] = e
    return out

dtype = spec.get("dtype")
model = load(dtype)
if spec.get("parity"):
    probe = json.loads(Path(jobs[0]["texts"]).read_text())
    probe = [probe[d] for d in sorted(probe)[:6]]
    a = enc(model, probe, 6)
    b = enc(load(None, "cpu"), probe, 6)
    cos = (a * b).sum(1)
    res["parity"] = {"min_cos": float(np.nanmin(cos)) if np.isfinite(cos).any() else None, "nan": bool(np.isnan(a).any())}
    if np.isnan(a).any() or cos.min() < 0.99:
        del model; torch.cuda.empty_cache()
        dtype = "bfloat16"; model = load(dtype); res["parity"]["used"] = dtype
for job in jobs:
    t = time.time()
    pool = json.loads(Path(job["pool"]).read_text()); tx = json.loads(Path(job["texts"]).read_text())
    uniq = sorted(set(pool["cand_ids"]))
    qv = enc(model, pool["qtexts"], spec.get("batch", 64), **spec["q"])
    dv = enc(model, [tx[d] for d in uniq], spec.get("batch", 64))
    assert np.isfinite(qv).all() and np.isfinite(dv).all(), "non-finite embeddings"
    np.savez_compressed(out_dir / job["out"], qids=np.array(pool["qids"]), q_vecs=qv, docids=np.array(uniq),
                        doc_vecs=dv.astype(np.float16))
    res[job["topic"]] = {"n": len(uniq), "dim": int(dv.shape[1]), "min": (time.time() - t) / 60}
    print(key, job["topic"], res[job["topic"]], flush=True)
res["dtype_used"] = dtype
(out_dir / f"worker_{key}.json").write_text(json.dumps(res))
"""
Path("/tmp/encode_worker.py").write_text(WORKER)


def pool_file(topic):
    return INPUT / f"pool_{topic}.json" if (topic in ("dl19-passage", "dl20-passage") and not DRY_RUN) \
        else WORK / f"pool_{topic}{SFX}.json"


def texts_file(topic):
    return INPUT / f"texts_{topic}.json" if topic in ("dl19-passage", "dl20-passage") else WORK / f"texts_{topic}{SFX}.json"


for key, spec in MODELS.items():
    ts = time.time()
    jobs = [{"topic": t, "pool": str(pool_file(t)), "texts": str(texts_file(t)), "out": f"vecs_{key}_{t}{SFX}.npz"}
            for t in spec.get("topics", TOPICS)]
    r = subprocess.run([sys.executable, "/tmp/encode_worker.py", key, json.dumps(spec), json.dumps(jobs),
                        str(WORK)], capture_output=True, text=True,
                       env=ENVS[spec.get("env", "default")])
    if r.returncode != 0:
        LOG["errors"][key] = r.stderr[-4000:]
        log(f"!! {key} failed:\n{r.stderr[-1500:]}")
        save_log()
        continue
    wr = json.loads((WORK / f"worker_{key}.json").read_text())
    LOG.setdefault("workers", {})[key] = wr
    LOG.setdefault("encode_minutes", {})[key] = (time.time() - ts) / 60
    for t in spec.get("topics", TOPICS):                              # sanity: dense-only nDCG@10 on the pool
        z, p = np.load(WORK / f"vecs_{key}_{t}{SFX}.npz"), POOLS[t]
        pos = {str(d): i for i, d in enumerate(z["docids"])}
        dv, qv, o, run = z["doc_vecs"].astype(np.float32), z["q_vecs"], p["offsets"], {}
        for i, q in enumerate(p["qids"]):
            ids = p["cand_ids"][o[i]:o[i + 1]]
            run[q] = {d: float(x) for d, x in zip(ids, dv[[pos[d] for d in ids]] @ qv[i])}
        nd = ndcg10(qrels_of(t), run)
        LOG.setdefault("dense_pool_ndcg10", {}).setdefault(key, {})[t] = nd
        log(f"{key} {t}: dim {dv.shape[1]}, dense-pool nDCG@10 {nd:.4f}")
    log(f"{key}: {wr.get('versions')} parity {wr.get('parity')} dtype {wr.get('dtype_used')}")
    save_log()

# %% Step 3 — cross-encoder logits for every (query, pool passage) pair
from sentence_transformers import CrossEncoder  # noqa: E402

ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-12-v2", max_length=512, device="cuda")
ce.activation_fct = torch.nn.Identity()
for topic in TOPICS:
    try:
        p, tx = POOLS[topic], TEXTS[topic]
        o, keys, pairs = p["offsets"], [], []
        for i, q in enumerate(p["qids"]):
            for d in p["cand_ids"][o[i]:o[i + 1]]:
                keys.append(f"{q}\t{d}")
                pairs.append((p["qtexts"][i], tx[d]))
        ts = time.time()
        order = np.argsort([len(a) + len(b) for a, b in pairs], kind="stable")
        logits = np.empty(len(pairs))
        logits[order] = np.asarray(ce.predict([pairs[i] for i in order], batch_size=128,
                                              show_progress_bar=False)).reshape(-1)
        assert np.isfinite(logits).all()
        (WORK / f"ce_{topic}{SFX}.json").write_text(json.dumps({k: float(v) for k, v in zip(keys, logits)}))
        log(f"CE {topic}: {len(pairs)} pairs, {len(pairs) / (time.time() - ts):.0f} pairs/s")
    except Exception:
        LOG["errors"][f"ce_{topic}"] = traceback.format_exc()
        log(f"!! CE {topic} failed:\n{LOG['errors'][f'ce_{topic}']}")
    save_log()
log(f"done; errors: {list(LOG['errors'])}")
