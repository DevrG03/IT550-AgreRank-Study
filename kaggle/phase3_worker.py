"""Phase 3a worker: scores (query, passage) pairs with one or more rerankers on ONE GPU.

    python phase3_worker.py <input_dir> <work_dir> <jobs.json> <worker_id> <budget_minutes>
jobs.json: [[model_tag, collection], ...] in priority order. Writes <work_dir>/<tag>/<collection>.json
({"qid\\tdocid": score}) after every job and <work_dir>/log_<worker_id>.json. A job is skipped if its estimated
time (pairs / measured rate of that model, or a default) exceeds the remaining budget.
Inlined into the Kaggle notebook by scripts/phase3_build_notebook.py (kept as a file for pyflakes/tests).
"""
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

DEFAULT_RATE = {"bge-reranker-v2-m3": 60, "qwen3-reranker-0.6b": 35, "qwen3-reranker-4b": 5, "laya": 25}


def load_pairs(inp, name, dry):
    rows = [json.loads(x) for x in (inp / f"pairs_{name}.jsonl").read_text().splitlines()]
    if dry:
        rows = rows[:20]
    texts = json.loads((inp / f"texts_{name}.json").read_text())
    return ([f"{r['qid']}\t{d}" for r in rows for d in r["docs"]],
            [(r["q"], texts[d]) for r in rows for d in r["docs"]])


class CE:
    def __init__(self, name, max_len=512, bs=64):
        import torch
        from sentence_transformers import CrossEncoder
        self.m = CrossEncoder(name, max_length=max_len, device="cuda", model_kwargs={"torch_dtype": torch.float16})
        self.m.activation_fct = torch.nn.Identity()
        self.bs = bs

    def score(self, pairs):
        order = np.argsort([len(q) + len(d) for q, d in pairs], kind="stable")
        out = np.empty(len(pairs))
        out[order] = np.asarray(self.m.predict([pairs[i] for i in order], batch_size=self.bs,
                                               show_progress_bar=False), dtype=float).reshape(-1)
        return out


class QwenReranker:
    """Qwen3-Reranker (model card prompt). Score = logit('yes') − logit('no') at the last position, computed from the
    last hidden state with only the two lm_head rows (the full-vocabulary projection over every position OOMs)."""
    PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
              "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    INSTRUCT = "Given a web search query, retrieve relevant passages that answer the query"

    def __init__(self, name, max_len=1024, bs=16):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16).cuda().eval()
        yes, no = self.tok.convert_tokens_to_ids("yes"), self.tok.convert_tokens_to_ids("no")
        self.w = self.m.lm_head.weight[[yes, no]].detach()            # (2, hidden)
        self.pre = self.tok.encode(self.PREFIX, add_special_tokens=False)
        self.suf = self.tok.encode(self.SUFFIX, add_special_tokens=False)
        self.max_len, self.bs = max_len, bs

    def _ids(self, q, d):
        body = self.tok(f"<Instruct>: {self.INSTRUCT}\n<Query>: {q}\n<Document>: {d}", add_special_tokens=False,
                        truncation=True, max_length=self.max_len - len(self.pre) - len(self.suf))["input_ids"]
        return self.pre + body + self.suf

    def score(self, pairs):
        torch = self.torch
        ids = [self._ids(q, d) for q, d in pairs]
        order = np.argsort([len(x) for x in ids], kind="stable")
        out = np.empty(len(pairs))
        with torch.no_grad():
            for s in range(0, len(ids), self.bs):
                idx = order[s:s + self.bs]
                enc = self.tok.pad({"input_ids": [ids[i] for i in idx]}, padding=True, return_tensors="pt").to("cuda")
                h = self.m.model(**enc).last_hidden_state[:, -1, :]
                lg = (h @ self.w.T).float()
                out[idx] = (lg[:, 0] - lg[:, 1]).cpu().numpy()
        return out


class Laya:
    def __init__(self):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "laya"], check=True)
        import laya
        self.m = laya.load("convaiinnovations/laya")
        self.qs = {"rel": {"type": "noul", "instructions": "Does the passage answer the search query?"},
                   "rel_c": {"type": "choice", "instructions": "Does the passage answer the search query?",
                             "criteria": {"a": "the passage answers the query",
                                          "b": "the passage does not answer the query"}}}
        self.choice = []

    def score(self, pairs):
        out, self.choice = np.empty(len(pairs)), []
        for i, (q, d) in enumerate(pairs):
            r = self.m.predict({"query": q, "passage": d}, self.qs)["answers"]
            out[i] = float(r["rel"]["noul"])
            self.choice.append(float(r["rel_c"]["probabilities"]["a"]))
        return out


def build(tag):
    if tag == "bge-reranker-v2-m3":
        return CE("BAAI/bge-reranker-v2-m3", 512, 64)
    if tag == "qwen3-reranker-0.6b":
        return QwenReranker("Qwen/Qwen3-Reranker-0.6B", 512, 32)
    if tag == "qwen3-reranker-4b":
        return QwenReranker("Qwen/Qwen3-Reranker-4B", 512, 8)
    if tag == "laya":
        return Laya()
    raise ValueError(tag)


def main():
    inp, work, jobs_file, wid, budget = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], float(sys.argv[5])
    dry = os.environ.get("PHASE3_DRY") == "1"
    sizes = {c["name"]: c["pairs"] for c in json.loads((inp / "manifest.json").read_text())["collections"]}
    jobs = json.loads(Path(jobs_file).read_text())
    t0, log, rate, model, cur = time.time(), {"jobs": {}, "errors": {}}, dict(DEFAULT_RATE), None, None
    logf = work / f"log_{wid}.json"
    for tag, name in jobs:
        left = budget - (time.time() - t0) / 60
        est = (2000 if dry else sizes[name]) / rate[tag] / 60
        if est > left:
            log["jobs"][f"{tag}|{name}"] = f"skipped: est {est:.0f} min > {left:.0f} min left"
            logf.write_text(json.dumps(log, indent=1)); continue
        try:
            if cur != tag:
                model = None
                import torch
                torch.cuda.empty_cache()
                model, cur = build(tag), tag
            keys, pairs = load_pairs(inp, name, dry)
            ts = time.time()
            s = model.score(pairs)
            dt = time.time() - ts
            (work / tag).mkdir(parents=True, exist_ok=True)
            (work / tag / f"{name}.json").write_text(json.dumps({k: float(v) for k, v in zip(keys, s)}))
            if tag == "laya":
                (work / "laya-choice").mkdir(parents=True, exist_ok=True)
                (work / "laya-choice" / f"{name}.json").write_text(
                    json.dumps({k: v for k, v in zip(keys, model.choice)}))
            rate[tag] = min(rate[tag], len(pairs) / dt) if not dry else rate[tag]
            log["jobs"][f"{tag}|{name}"] = {"pairs": len(pairs), "pairs_per_s": len(pairs) / dt,
                                            "nonfinite": int((~np.isfinite(s)).sum()), "minutes": dt / 60}
            print(f"[w{wid} {(time.time() - t0) / 60:6.1f} min] {tag} {name}: {len(pairs)} pairs "
                  f"{len(pairs) / dt:.0f}/s", flush=True)
        except Exception:
            log["errors"][f"{tag}|{name}"] = traceback.format_exc()[-3000:]
            print(f"[w{wid}] ERROR {tag} {name}", flush=True)
            if cur == tag and "load" in log["errors"][f"{tag}|{name}"]:
                cur = None
        logf.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
