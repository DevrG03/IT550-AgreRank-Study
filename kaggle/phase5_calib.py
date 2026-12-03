# %% [markdown]
# # Phase 5 — label-free per-collection calibration of the rerank stage (GPU)
#
# Inputs: datasets `agreprf-phase2d` (queries, BGE query vectors, qrels, index URLs, MiniLM logit cache) and
# `agreprf-phase5` (src, extra MiniLM + Qwen3-Reranker-0.6B caches).
#   1. sample N_SYN documents per corpus (BeIR parquet on the HF Hub)
#   2. an instruction LLM writes ONE query per document, in the style of the collection's real (unlabelled) queries
#   3. BGE-base encodes the synthetic queries (parity check against the stored real-query vectors)
#   4. per corpus: exact full-corpus dense top-100 for the real AND the synthetic queries (one pass)
#   5. MiniLM-L-12 (fp32) and Qwen3-Reranker-0.6B (fp16) score every (query, top-100 doc) pair (caches reused)
# Selection of (reranker, depth, fusion weight) per collection on the synthetic queries, and the evaluation on the
# real queries, happen on the Mac (src/agreprf/calib.py, scripts/phase5_eval.py). No relevance label is used here
# except for the sanity numbers in log.json.
#
# Outputs in /kaggle/working/phase5[_dry]/: synq_<corpus>.json (after generation), real_<name>.json.gz,
# syn_<corpus>.json.gz, log.json — saved after every collection.  **DRY_RUN = True first.**

# %%
DRY_RUN = False

import gc, gzip, json, re, shutil, subprocess, sys, time, traceback
from pathlib import Path

import numpy as np

t0 = time.time()
BUDGET_MIN = 660                       # stop starting new reranker jobs after this (12 h session limit)
N_SYN = 6 if DRY_RUN else 200
N_DRY_REAL = 8
TOPK = 100
GEN_MODELS = ["Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-3B-Instruct"]      # second = fallback
CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"
QWEN_RR = "Qwen/Qwen3-Reranker-0.6B"
SEED = 13


def find(marker):
    return next(Path("/kaggle/input").rglob(marker)).parent


IN2D, IN5 = find("manifest.json"), find("phase5_manifest.json")
WORK = Path("/kaggle/working") / ("phase5_dry" if DRY_RUN else "phase5")
WORK.mkdir(parents=True, exist_ok=True)
SCRATCH = Path("/kaggle/tmp") if Path("/kaggle/tmp").exists() else Path("/tmp")
LOG = {"dry": DRY_RUN, "n_syn": N_SYN, "collections": {}, "corpora": {}, "errors": {}}


def log(m):
    print(f"[{(time.time() - t0) / 60:6.1f} min] {m}", flush=True)


def save_log():
    LOG["minutes"] = (time.time() - t0) / 60
    (WORK / "log.json").write_text(json.dumps(LOG, indent=1, default=str))


def left():
    return BUDGET_MIN - (time.time() - t0) / 60


sys.path.insert(0, str(IN5 / "src"))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faiss-cpu"], check=True)
import torch  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from agreprf import calib as C  # noqa: E402
from agreprf import densesearch as D  # noqa: E402

assert torch.cuda.is_available(), "GPU not enabled"
NGPU = torch.cuda.device_count()
MAN = json.loads((IN2D / "manifest.json").read_text())
ORDER = json.loads((IN5 / "phase5_manifest.json").read_text())["order"]
COLLS = {c["name"]: c for c in MAN["collections"]}
names = ["beir-scifact", "beir-nfcorpus"] if DRY_RUN else [n for n in ORDER if n in COLLS]
keys = list(dict.fromkeys(COLLS[n]["index"] for n in names))                 # corpora, in run order
subprocess.run(f"nvidia-smi --query-gpu=name,memory.total --format=csv; free -g; df -h /kaggle/working {SCRATCH}",
               shell=True)
log(f"collections {names}; corpora {keys}; gpus {NGPU}")


def load_coll(name):
    z = np.load(IN2D / f"coll_{name}.npz")
    qids, qtexts, Q = [str(x) for x in z["qids"]], [str(x) for x in z["qtexts"]], z["q_vecs"]
    if DRY_RUN:
        qids, qtexts, Q = qids[:N_DRY_REAL], qtexts[:N_DRY_REAL], Q[:N_DRY_REAL]
    return qids, qtexts, np.asarray(Q, dtype=np.float32)


# %% [markdown]
# ## 1. Corpus texts + document sample

# %%
_PARQ = {}


def parquet(key):
    if key not in _PARQ:
        _PARQ[key] = hf_hub_download(MAN["index"][key]["hf"], "corpus/corpus-00000-of-00001.parquet",
                                     repo_type="dataset")
    return pq.ParquetFile(_PARQ[key])


def corpus_texts(key, need):
    """{docid: 'title text'} (as the Pyserini flat indexes) for the docids in `need`."""
    need = {str(x) for x in need}
    if not need:
        return {}
    vs, out = pa.array(sorted(need)), {}
    for b in parquet(key).iter_batches(batch_size=200_000, columns=["_id", "title", "text"]):
        ids = pc.cast(b.column(0), pa.string())
        m = pc.is_in(ids, value_set=vs)
        if not pc.any(m).as_py():
            continue
        t = b.filter(m)
        for i, ti, tx in zip(pc.cast(t.column(0), pa.string()).to_pylist(), t.column(1).to_pylist(),
                             t.column(2).to_pylist()):
            out[i] = f"{ti or ''} {tx or ''}".strip()
    return out


def sample_docs(key, n, rng):
    """n random documents with ≥ 20 words: [(docid, text)]. Row positions are drawn first (4n), then read."""
    pf = parquet(key)
    total = pf.metadata.num_rows
    pick = np.sort(rng.choice(total, size=min(total, 4 * n), replace=False))
    got, off = [], 0
    for b in pf.iter_batches(batch_size=200_000, columns=["_id", "title", "text"]):
        loc = pick[(pick >= off) & (pick < off + b.num_rows)] - off
        if len(loc):
            t = b.take(pa.array(loc))
            for i, ti, tx in zip(pc.cast(t.column(0), pa.string()).to_pylist(), t.column(1).to_pylist(),
                                 t.column(2).to_pylist()):
                txt = f"{ti or ''} {tx or ''}".strip()
                if len(txt.split()) >= 20:
                    got.append((i, txt))
        off += b.num_rows
    o = rng.permutation(len(got))[:n]
    return [got[i] for i in o]


# %% [markdown]
# ## 2. Synthetic queries (style exemplars = real, unlabelled queries of the collection)

# %%
def words(s, n):
    w = s.split()
    return " ".join(w[:n]) + (" ..." if len(w) > n else "")


STYLES = {
    "std": "Write ONE new query, in the same style, format and approximate length as the examples, for which this "
           "document would be a correct result. Do not copy whole sentences from the document.",
    # dry run v1: "std" queries were trivial for dense search (source doc at rank 1 for 12/12), unlike real queries
    "hard": "Write ONE new query, in the same style, format and approximate length as the examples, that a user who "
            "has NOT seen this document would type when looking for the information it contains, and for which this "
            "document would be a correct result. Use your own words: wherever a natural paraphrase exists, avoid the "
            "document's distinctive terms, names and phrases.",
}


def prompt(examples, doc, style):
    ex = "\n".join(f"{i + 1}. {words(e, 150)}" for i, e in enumerate(examples))
    return [{"role": "system", "content": "You write search queries used to test a retrieval system."},
            {"role": "user", "content":
                "Below are example queries that users issue against a document collection.\n\n"
                f"Example queries:\n{ex}\n\nDocument:\n{words(doc, 300)}\n\n"
                f"{STYLES[style]} Output only the query."}]


def clean(s):
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^(query|new query)\s*:\s*", "", s, flags=re.I)
    return s.strip().strip('"').strip("'").strip()


def load_gen():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    for name in GEN_MODELS:
        try:
            tok = AutoTokenizer.from_pretrained(name, padding_side="left")
            m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, device_map="auto").eval()
            log(f"generator {name} loaded")
            return name, tok, m
        except Exception:
            LOG["errors"][f"gen_load_{name}"] = traceback.format_exc()[-2000:]
            log(f"generator {name} failed to load")
            gc.collect(); torch.cuda.empty_cache()
    raise RuntimeError("no generator model could be loaded")


def generate(tok, model, prompts, max_new, bs=8):
    texts = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in prompts]
    order = np.argsort([len(t) for t in texts], kind="stable")
    res = [None] * len(texts)
    with torch.no_grad():
        for s in range(0, len(texts), bs):
            idx = order[s:s + bs]
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)   # prompts are word-capped
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            for i, row in zip(idx, g[:, enc["input_ids"].shape[1]:]):
                res[i] = clean(tok.decode(row, skip_special_tokens=True))
    return res


real = {n: load_coll(n) for n in names}
rng = np.random.default_rng(SEED)
SYN = {}
gen_name, gtok, gmodel = load_gen()
LOG["generator"] = gen_name
for key in keys:
    try:
        ex_pool = [t for n in names if COLLS[n]["index"] == key for t in real[n][1]]
        docs = sample_docs(key, N_SYN, rng)
        med = int(np.median([len(gtok.encode(t)) for t in ex_pool]))
        max_new = int(min(256, max(24, 1.5 * med + 16)))
        exs = [[ex_pool[i] for i in rng.choice(len(ex_pool), size=min(4, len(ex_pool)), replace=False)]
               for _ in docs]
        ts = time.time()
        SYN[key] = []
        for style in STYLES:
            qs = generate(gtok, gmodel, [prompt(e, d, style) for e, (_, d) in zip(exs, docs)], max_new,
                          bs=4 if med > 60 else 8)
            SYN[key] += [{"sid": f"{style}{j}", "style": style, "src": did, "q": q}
                         for j, ((did, _), q) in enumerate(zip(docs, qs)) if len(q.split()) >= 1]
        (WORK / f"synq_{key}.json").write_text(json.dumps(SYN[key], indent=1))
        LOG["corpora"][key] = {"sampled": len(docs), "kept": len(SYN[key]), "exemplar_median_tokens": med,
                               "max_new_tokens": max_new, "gen_minutes": (time.time() - ts) / 60,
                               "median_syn_words": {st: float(np.median([len(x["q"].split()) for x in SYN[key]
                                                                         if x["style"] == st])) for st in STYLES},
                               "median_real_words": float(np.median([len(t.split()) for t in ex_pool])),
                               "examples": {st: [x["q"] for x in SYN[key] if x["style"] == st][:3] for st in STYLES}}
        log(f"{key}: {len(SYN[key])} synthetic queries in {(time.time() - ts) / 60:.1f} min; e.g. {SYN[key][0]['q'][:160]!r}")
    except Exception:
        LOG["errors"][f"gen_{key}"] = traceback.format_exc()[-3000:]
        log(f"ERROR generating for {key}: {LOG['errors'][f'gen_{key}'][-400:]}")
    save_log()
del gmodel, gtok
gc.collect(); torch.cuda.empty_cache()

# %% [markdown]
# ## 3. Encode synthetic queries (BGE-base) + parity with the stored real-query vectors

# %%
for key in list(SYN):
    SYN[key] = (SYN[key], D.encode_queries_bge([x["q"] for x in SYN[key]], device="cuda"))
par = {}
for n in names:
    qids, qtexts, Q = real[n]
    v = D.encode_queries_bge(qtexts[:50], device="cuda")
    cos = (v * Q[:50]).sum(1)
    par[n] = {"min": float(cos.min()), "median": float(np.median(cos))}
LOG["bge_query_parity_cos"] = par
log(f"BGE query parity (cos with stored vectors): {par}")
save_log()
gc.collect(); torch.cuda.empty_cache()


# %% [markdown]
# ## 4. Rerankers

# %%
class MiniLM:
    tag = "minilm"

    def __init__(self):
        from sentence_transformers import CrossEncoder
        self.m = CrossEncoder(CE_MODEL, max_length=512, device="cuda:0")          # fp32, as every earlier phase
        self.m.activation_fct = torch.nn.Identity()

    def score(self, pairs):
        order = np.argsort([len(q) + len(d) for q, d in pairs], kind="stable")
        out = np.empty(len(pairs))
        out[order] = np.asarray(self.m.predict([pairs[i] for i in order], batch_size=128,
                                               show_progress_bar=False), dtype=float).reshape(-1)
        return out


class QwenReranker:
    """Same prompt, truncation (512) and yes−no logit as Phase 3a (kaggle/phase3_worker.py) → its scores are reusable."""
    tag = "qwen"
    PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
              "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    INSTRUCT = "Given a web search query, retrieve relevant passages that answer the query"

    def __init__(self, max_len=512, bs=32):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.dev = f"cuda:{NGPU - 1}"
        self.tok = AutoTokenizer.from_pretrained(QWEN_RR, padding_side="left")
        self.m = AutoModelForCausalLM.from_pretrained(QWEN_RR, torch_dtype=torch.float16).to(self.dev).eval()
        yes, no = self.tok.convert_tokens_to_ids("yes"), self.tok.convert_tokens_to_ids("no")
        self.w = self.m.lm_head.weight[[yes, no]].detach()
        self.pre = self.tok.encode(self.PREFIX, add_special_tokens=False)
        self.suf = self.tok.encode(self.SUFFIX, add_special_tokens=False)
        self.max_len, self.bs = max_len, bs

    def _ids(self, q, d):
        body = self.tok(f"<Instruct>: {self.INSTRUCT}\n<Query>: {q}\n<Document>: {d}", add_special_tokens=False,
                        truncation=True, max_length=self.max_len - len(self.pre) - len(self.suf))["input_ids"]
        return self.pre + body + self.suf

    def score(self, pairs):
        ids = [self._ids(q, d) for q, d in pairs]
        order = np.argsort([len(x) for x in ids], kind="stable")
        out = np.empty(len(pairs))
        with torch.no_grad():
            for s in range(0, len(ids), self.bs):
                idx = order[s:s + self.bs]
                enc = self.tok.pad({"input_ids": [ids[i] for i in idx]}, padding=True,
                                   return_tensors="pt").to(self.dev)
                h = self.m.model(**enc).last_hidden_state[:, -1, :]
                lg = (h @ self.w.T).float()
                out[idx] = (lg[:, 0] - lg[:, 1]).cpu().numpy()
        return out


RR = [MiniLM(), QwenReranker()]
RATE = {"minilm": 110.0, "qwen": 30.0}                 # pairs/s, updated with measured values


def score_lists(rr, qtext, lists, texts, cache, what):
    """lists {qid: [docid]}. Returns {qid: [score per doc]} (None where the doc has no text); fills `cache`."""
    todo = [(q, d) for q, ds in lists.items() for d in ds if f"{q}\t{d}" not in cache and d in texts]
    est = len(todo) / RATE[rr.tag] / 60
    if est > left():
        log(f"  SKIP {rr.tag} {what}: {len(todo)} pairs ≈ {est:.0f} min > {left():.0f} min left")
        return None
    if todo:
        ts = time.time()
        s = rr.score([(qtext[q], texts[d]) for q, d in todo])
        dt = max(time.time() - ts, 1e-6)
        if len(todo) > 2000:
            RATE[rr.tag] = min(RATE[rr.tag], len(todo) / dt)
        for (q, d), v in zip(todo, s):
            cache[f"{q}\t{d}"] = float(v)
        log(f"  {rr.tag} {what}: {len(todo)} new pairs ({len(todo) / dt:.0f}/s)")
    return {q: [cache.get(f"{q}\t{d}") for d in ds] for q, ds in lists.items()}


# %% [markdown]
# ## 5. Per corpus: index → dense top-100 (real + synthetic) → rerankers → save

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
    return xb, ids


def mean_metric(queries, rels, cfg, metric):
    return float(np.mean([metric(C.order(queries[q], cfg), rels[q]) for q in queries]))


for key in keys:
    try:
        xb, ids = get_index(key)
        group = [n for n in names if COLLS[n]["index"] == key]
        syn_meta, syn_Q = SYN.get(key, ([], np.zeros((0, xb.shape[1]), dtype=np.float32)))
        blocks = [real[n][2] for n in group] + [syn_Q]
        I, S = D.topk_ip(np.ascontiguousarray(np.vstack(blocks), dtype=np.float32), xb, TOPK + 1, chunk=200_000)
        del xb
        gc.collect()
        off, dense = 0, {}
        for n, b in zip(group + ["__syn__"], blocks):
            dense[n] = (I[off:off + len(b)], S[off:off + len(b)])
            off += len(b)

        def lists_of(qids_, II, SS, drop_self):
            docs, sc = {}, {}
            for i, q in enumerate(qids_):
                row = [(ids[j], float(s)) for j, s in zip(II[i], SS[i]) if not (drop_self and ids[j] == q)][:TOPK]
                docs[q], sc[q] = [d for d, _ in row], [s for _, s in row]
            return docs, sc

        # texts for every listed document of this corpus (one parquet scan)
        # ArguAna queries are corpus documents (qid == docid): drop the self hit, as the official runs do
        L = {n: lists_of(real[n][0], *dense[n], drop_self=(key == "arguana")) for n in group}
        L["__syn__"] = lists_of([x["sid"] for x in syn_meta], *dense["__syn__"], drop_self=False)
        texts = corpus_texts(key, {d for docs, _ in L.values() for ds in docs.values() for d in ds})
        n_listed = len({d for docs, _ in L.values() for ds in docs.values() for d in ds})
        log(f"{key}: texts for {len(texts)} of {n_listed} listed docs")
        shutil.rmtree(SCRATCH / f"idx_{key}", ignore_errors=True)                   # free disk (MS MARCO 27 GB)

        # synthetic queries first (they are what the calibration needs), then the real queries
        if syn_meta:
            docs, sc = L["__syn__"]
            qt = {x["sid"]: x["q"] for x in syn_meta}
            src = {x["sid"]: x["src"] for x in syn_meta}
            rer = {rr.tag: score_lists(rr, qt, docs, texts, {}, f"{key} synthetic") for rr in RR}
            sty = {x["sid"]: x["style"] for x in syn_meta}
            out = {s: {"q": qt[s], "style": sty[s], "src": src[s], "docs": docs[s], "first": sc[s],
                       "rer": {t: v[s] for t, v in rer.items() if v is not None}} for s in docs}
            with gzip.open(WORK / f"syn_{key}.json.gz", "wt") as f:
                json.dump(out, f)
            st = {}
            for style in STYLES:
                part = {s: v for s, v in out.items() if v["style"] == style}
                if not part:
                    continue
                rels = C.syn_rels(part)
                x = {"n": len(part), "src_in_top100": float(np.mean([v["src"] in v["docs"] for v in part.values()])),
                     "rr10_dense": mean_metric(part, rels, C.NONE, C.rr10)}
                for t in rer:
                    if rer[t] is not None:
                        x[f"rr10_{t}_only"] = mean_metric(part, rels, (t, TOPK, 1.0), C.rr10)
                st[style] = x
            LOG["corpora"].setdefault(key, {})["syn"] = st
            log(f"{key} synthetic: {st}")
            save_log()
        for n in group:
            qids, qtexts, _ = real[n]
            docs, sc = L[n]
            meta = json.loads((IN2D / f"coll_{n}.json").read_text())
            qt = dict(zip(qids, qtexts))
            caches = {"minilm": json.loads((IN2D / f"ce_{n}.json").read_text()),
                      "qwen": json.loads((IN5 / f"qwen_{n}.json").read_text())}
            caches["minilm"].update(json.loads((IN5 / f"minilm2d_{n}.json").read_text()))
            hit = {t: float(np.mean([f"{q}\t{d}" in c for q in docs for d in docs[q]])) for t, c in caches.items()}
            rer = {rr.tag: score_lists(rr, qt, docs, texts, caches[rr.tag], f"{n} real") for rr in RR}
            out = {q: {"docs": docs[q], "first": sc[q], "rer": {t: v[q] for t, v in rer.items() if v is not None}}
                   for q in docs}
            with gzip.open(WORK / f"real_{n}.json.gz", "wt") as f:
                json.dump(out, f)
            rels = {q: {d: int(g) for d, g in meta["qrels"][q].items()} for q in qids}
            st = {"n": len(out), "cache_hit": hit, "ndcg10_dense": mean_metric(out, rels, C.NONE, C.ndcg10),
                  "dense_top10_overlap_official": float(np.mean(
                      [len(set(docs[q][:10]) & set(meta["dense_top10"][q])) / 10 for q in qids]))}
            for t in rer:
                if rer[t] is not None:
                    st[f"ndcg10_{t}_only"] = mean_metric(out, rels, (t, TOPK, 1.0), C.ndcg10)
            LOG["collections"][n] = st
            log(f"{n} real: {st}")
            save_log()
    except Exception:
        LOG["errors"][key] = traceback.format_exc()[-3000:]
        log(f"ERROR {key}: {LOG['errors'][key][-600:]}")
        save_log()
log("done")
save_log()
