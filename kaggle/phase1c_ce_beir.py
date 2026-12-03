# %% [markdown]
# # Phase 1C+ — cross-encoder logits for FiQA, SciDocs, ArguAna (GPU)
#
# Input: dataset `agreprf-phase1c-ce` built by scripts/phase1c_ce_pairs.py: pairs_<tag>.jsonl (exactly the pairs
# phase1c_eval.py will request), texts_<tag>.json, parity_scifact.json (300 pairs with the Mac's logits).
# Output: ce_<tag>.json {"qid\tdocid": raw logit} per dataset, merged into runs/ce_cache/<tag>.json locally.
# Model and settings are identical to the Mac run: ms-marco-MiniLM-L-12-v2, max_length 512, raw logits (Identity), fp32.

# %%
DRY_RUN = False  # True: parity check + 20 queries per dataset (throughput estimate), writes *_dry.json

import json, subprocess, sys, time
from pathlib import Path

import numpy as np

INPUT = Path("/kaggle/input/agreprf-phase1c-ce")
if not (INPUT / "parity_scifact.json").exists():
    INPUT = next(Path("/kaggle/input").rglob("parity_scifact.json")).parent
WORK = Path("/kaggle/working")
TAGS = ["beir-fiqa", "beir-scidocs", "beir-arguana"]
CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"
t0 = time.time()


def log(m):
    print(f"[{(time.time() - t0) / 60:6.1f} min] {m}", flush=True)


try:
    import sentence_transformers  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentence-transformers"], check=True)
import torch  # noqa: E402
from sentence_transformers import CrossEncoder  # noqa: E402

assert torch.cuda.is_available(), "GPU not enabled"
model = CrossEncoder(CE_MODEL, max_length=512, device="cuda")
model.activation_fct = torch.nn.Identity()
log(f"model on {torch.cuda.get_device_name(0)}")


def predict_sorted(pairs, batch_size=128):
    """CE logits for pairs, batched by text length (less padding); returned in the input order."""
    if not pairs:
        return np.zeros(0)
    order = np.argsort([len(q) + len(d) for q, d in pairs], kind="stable")
    out = np.empty(len(pairs))
    out[order] = np.asarray(model.predict([pairs[i] for i in order], batch_size=batch_size,
                                          show_progress_bar=False)).reshape(-1)
    return out


# %% Parity with the Mac (MPS) logits + sorted-vs-unsorted order check
par = json.loads((INPUT / "parity_scifact.json").read_text())
pp = [(r["q"], r["d"]) for r in par]
got = predict_sorted(pp)
plain = np.asarray(model.predict(pp, batch_size=16, show_progress_bar=False)).reshape(-1)
diff_mac, diff_order = np.abs(got - np.array([r["mac"] for r in par])), np.abs(got - plain)
log(f"parity vs Mac: max |Δ| {diff_mac.max():.2e} mean {diff_mac.mean():.2e}; sorted vs plain max |Δ| {diff_order.max():.2e}")
assert diff_order.max() < 1e-3, "reordering bug"
assert diff_mac.max() < 5e-2, "CE logits differ from the Mac run"

# %% Score every dataset; save after each one
for tag in TAGS:
    rows = [json.loads(line) for line in (INPUT / f"pairs_{tag}.jsonl").read_text().splitlines()]
    if DRY_RUN:
        rows = rows[:20]
    texts = json.loads((INPUT / f"texts_{tag}.json").read_text())
    keys = [f"{r['qid']}\t{d}" for r in rows for d in r["docs"]]
    pairs = [(r["q"], texts[d]) for r in rows for d in r["docs"]]
    ts = time.time()
    logits = predict_sorted(pairs)
    rate = len(pairs) / (time.time() - ts)
    assert np.isfinite(logits).all()
    out = WORK / f"ce_{tag}{'_dry' if DRY_RUN else ''}.json"
    out.write_text(json.dumps({k: float(v) for k, v in zip(keys, logits)}))
    log(f"{tag}: {len(rows)} queries, {len(pairs)} pairs, {rate:.0f} pairs/s → {out.name}")
log("done")
