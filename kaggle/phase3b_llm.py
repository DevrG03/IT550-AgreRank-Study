# %% [markdown]
# # Phase 3b — System-2 listwise LLM reranker (RankZephyr-7B) on top of the best System-1 pipeline (2 × T4)
#
# Input dataset `agreprf-phase3b` (scripts/phase3b_prepare_kaggle.py): per judged query the top-20 of System 1
# (BGE-base dense → Qwen3-Reranker-0.6B, z-fusion γ .7) with texts, for DL19–22 and four small BEIR sets.
# RankZephyr (castorini/rank_zephyr_7b_v1_full, fp16, split over both GPUs) permutes the 20 in ONE window with the
# RankLLM prompt (Pradeep et al. 2023); passages truncated to 150 words, shortened per query until the prompt fits
# 3,800 tokens (v1 dry run: 5.5k-token SciFact prompts produced degenerate output). Output parsed as "[i] > [j] > …"; missing
# ids are appended in System-1 order, so every output is a full permutation.
# Outputs (saved every 20 queries): /kaggle/working/phase3b[_dry]/perm_<name>.json {qid: [docid × 20]}, log.json
# **DRY_RUN = True first**: 3 queries of DL19 and of SciFact, raw generations logged.

# %%
DRY_RUN = False

import json, re, subprocess, time, traceback
from pathlib import Path

ONLY = None                                    # None = all collections of the dataset; else a list (split runs)
INPUT = Path("/kaggle/input/agreprf-phase3b")
if not (INPUT / "manifest.json").exists():
    INPUT = next(Path("/kaggle/input").rglob("manifest.json")).parent
WORK = Path("/kaggle/working") / ("phase3b_dry" if DRY_RUN else "phase3b")
WORK.mkdir(parents=True, exist_ok=True)
MODEL = "castorini/rank_zephyr_7b_v1_full"
BUDGET_MIN, WORDS, MAX_NEW, MAX_PROMPT = 660, 150, 160, 3800
t0 = time.time()
LOG = {"dry": DRY_RUN, "collections": {}, "errors": {}, "raw_examples": []}


def log(m):
    print(f"[{(time.time() - t0) / 60:6.1f} min] {m}", flush=True)


def save_log():
    (WORK / "log.json").write_text(json.dumps(LOG, indent=1, default=str))


subprocess.run("nvidia-smi --query-gpu=index,name,memory.total --format=csv", shell=True)
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="auto").eval()
log(f"loaded {MODEL}: {getattr(model, 'hf_device_map', None)}")

SYSTEM = "You are RankLLM, an intelligent assistant that can rank passages based on their relevancy to the query."


def prompt(q, texts, words=WORDS):
    n = len(texts)
    body = (f"I will provide you with {n} passages, each indicated by a numerical identifier []. Rank the passages "
            f"based on their relevance to the search query: {q}.\n\n")
    for i, t in enumerate(texts, 1):
        body += f"[{i}] {' '.join(t.split()[:words])}\n"
    body += (f"\nSearch Query: {q}.\nRank the {n} passages above based on their relevance to the search query. All "
             "the passages should be included and listed using identifiers, in descending order of relevance. The "
             "output format should be [] > [], e.g., [2] > [1], Answer concisely and only respond with the ranking "
             "results, do not say any word or explain.")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": body}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def parse(out, n):
    seen = []
    for m in re.findall(r"\[(\d+)\]", out):
        i = int(m)
        if 1 <= i <= n and i not in seen:
            seen.append(i)
    full = seen + [i for i in range(1, n + 1) if i not in seen]
    return [i - 1 for i in full], len(seen)


@torch.no_grad()
def rerank(q, texts):
    words = WORDS                                   # RankZephyr was trained with a 4k context: shrink passages to fit
    while True:
        enc = tok(prompt(q, texts, words), return_tensors="pt")
        if enc["input_ids"].shape[1] <= MAX_PROMPT or words <= 30:
            break
        words -= 15
    enc = enc.to(model.device)
    gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.eos_token_id)
    out = tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return out, enc["input_ids"].shape[1]


# %% [markdown]
# ## Run (save every 20 queries; time guard)

# %%
order = json.loads((INPUT / "manifest.json").read_text())["order"]
if ONLY:
    order = [n for n in order if n in ONLY]
if DRY_RUN:
    order = ["dl19-passage", "beir-scifact"]
for name in order:
    rows = [json.loads(x) for x in (INPUT / f"top20_{name}.jsonl").read_text().splitlines()]
    if DRY_RUN:
        rows = rows[:3]
    out_f = WORK / f"perm_{name}.json"
    perms, stats = {}, {"parsed_ids": [], "prompt_tokens": [], "seconds": []}
    for k, r in enumerate(rows):
        if (time.time() - t0) / 60 > BUDGET_MIN:
            LOG["errors"]["time"] = f"budget reached at {name} query {k}"
            break
        try:
            ts = time.time()
            out, ntok = rerank(r["q"], r["texts"])
            idx, nparsed = parse(out, len(r["docs"]))
            perms[r["qid"]] = [r["docs"][i] for i in idx]
            stats["parsed_ids"].append(nparsed); stats["prompt_tokens"].append(ntok)
            stats["seconds"].append(time.time() - ts)
            if len(LOG["raw_examples"]) < 6:
                LOG["raw_examples"].append({"name": name, "qid": r["qid"], "out": out})
        except Exception:
            LOG["errors"][f"{name}|{r['qid']}"] = traceback.format_exc()[-1500:]
        if (k + 1) % 20 == 0 or k + 1 == len(rows):
            out_f.write_text(json.dumps(perms))
            LOG["collections"][name] = {"done": len(perms), "of": len(rows),
                                        "mean_parsed_ids": sum(stats["parsed_ids"]) / max(len(perms), 1),
                                        "mean_prompt_tokens": sum(stats["prompt_tokens"]) / max(len(perms), 1),
                                        "mean_seconds": sum(stats["seconds"]) / max(len(perms), 1)}
            save_log()
            log(f"{name}: {len(perms)}/{len(rows)}  {LOG['collections'][name]}")
    if "time" in LOG["errors"]:
        break
LOG["total_minutes"] = (time.time() - t0) / 60
save_log()
log("done")
