# %% [markdown]
# # Phase 3a — modern rerankers on the AgreRank pools (2 × T4, one worker per GPU)
#
# Input dataset `agreprf-phase3` (scripts/phase3_prepare_kaggle.py): for DL19–22 + 7 BEIR, every judged query's
# union of the top-100 of dense / RRF / AgreRank (BGE-base pools). Each reranker scores exactly these pairs; the
# Mac re-runs the Phase 2c evaluation (all first stages × fusions × γ) with the new scores (scripts/phase3_eval.py).
# Rerankers (System 1, one forward pass per pair): bge-reranker-v2-m3 (568M cross-encoder, raw logit);
# Qwen3-Reranker-0.6B / -4B (score = logit(yes) − logit(no), model-card prompt); Laya (ModernBERT 421M "System 1"
# decision model, zero-shot, DL19/20 only, exploratory). Worker code: kaggle/phase3_worker.py (inlined below).
# Outputs: /kaggle/working/phase3[_dry]/<model>/<collection>.json {"qid\tdocid": score}, log_*.json, log.json.
# Max input length 512 tokens for every reranker. v1 dry run: Qwen OOM on long BEIR texts (full-vocabulary logits) → fixed (yes/no rows of lm_head only).

# %%
DRY_RUN = False

import json, os, subprocess, sys, time, traceback
from pathlib import Path

import numpy as np

INPUT = Path("/kaggle/input/agreprf-phase3")
if not (INPUT / "manifest.json").exists():
    INPUT = next(Path("/kaggle/input").rglob("manifest.json")).parent
WORK = Path("/kaggle/working") / ("phase3_dry" if DRY_RUN else "phase3")
WORK.mkdir(parents=True, exist_ok=True)
BUDGET_MIN = 640                                           # per worker; Kaggle session limit is 12 h
t0 = time.time()
LOG = {"dry": DRY_RUN, "errors": {}}


def log(m):
    print(f"[{(time.time() - t0) / 60:6.1f} min] {m}", flush=True)


subprocess.run("nvidia-smi --query-gpu=index,name,memory.total --format=csv", shell=True)
WORKER_SRC = r'''__WORKER_SOURCE__'''
(WORK / "phase3_worker.py").write_text(WORKER_SRC)

# %% [markdown]
# ## Parity: fp16 sentence-transformers MiniLM vs the cached fp32 logits (sanity of the CE path)

# %%
try:
    import torch
    from sentence_transformers import CrossEncoder
    par = json.loads((INPUT / "parity.json").read_text())
    ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-12-v2", max_length=512, device="cuda",
                      model_kwargs={"torch_dtype": torch.float16})
    ce.activation_fct = torch.nn.Identity()
    got = np.asarray(ce.predict([(r["q"], r["d"]) for r in par], batch_size=64, show_progress_bar=False)).reshape(-1)
    LOG["parity_minilm_fp16_max_abs"] = float(np.abs(got - np.array([r["mac"] for r in par])).max())
    log(f"MiniLM fp16 vs cached fp32: max |Δ| {LOG['parity_minilm_fp16_max_abs']:.3e}")
    del ce
    torch.cuda.empty_cache()
except Exception:
    LOG["errors"]["parity"] = traceback.format_exc()[-2000:]

# %% [markdown]
# ## Job plan (priority order per GPU) and launch

# %%
DL = ["dl19-passage", "dl20-passage", "dl21-passage", "dl22-passage"]
BEIR = ["beir-webis-touche2020", "beir-trec-covid", "beir-nfcorpus", "beir-scifact", "beir-fiqa", "beir-scidocs",
        "beir-arguana"]                                    # small → large
if DRY_RUN:
    JOBS = {0: [["bge-reranker-v2-m3", "dl19-passage"], ["bge-reranker-v2-m3", "beir-scifact"]],
            1: [["qwen3-reranker-0.6b", "dl19-passage"], ["qwen3-reranker-0.6b", "beir-scifact"],
                ["qwen3-reranker-4b", "beir-scifact"], ["laya", "dl19-passage"]]}
else:
    JOBS = {0: [["bge-reranker-v2-m3", c] for c in DL + BEIR] + [["qwen3-reranker-4b", c] for c in BEIR[:4]],
            1: [["qwen3-reranker-0.6b", c] for c in DL] + [["qwen3-reranker-4b", c] for c in DL]
               + [["laya", c] for c in DL[:2]] + [["qwen3-reranker-0.6b", c] for c in BEIR]
               + [["qwen3-reranker-4b", c] for c in BEIR[4:]]}
procs = []
for gpu, jobs in JOBS.items():
    jf = WORK / f"jobs_{gpu}.json"
    jf.write_text(json.dumps(jobs))
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PHASE3_DRY": "1" if DRY_RUN else "0",
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    procs.append(subprocess.Popen([sys.executable, str(WORK / "phase3_worker.py"), str(INPUT), str(WORK), str(jf),
                                   str(gpu), str(BUDGET_MIN)], env=env))
for p in procs:
    p.wait()
for gpu in JOBS:
    f = WORK / f"log_{gpu}.json"
    LOG[f"worker_{gpu}"] = json.loads(f.read_text()) if f.exists() else "no log"
LOG["total_minutes"] = (time.time() - t0) / 60
(WORK / "log.json").write_text(json.dumps(LOG, indent=1, default=str))
log(json.dumps({k: v for k, v in LOG.items() if k.startswith("worker")}, indent=1)[:4000])
log("done")
