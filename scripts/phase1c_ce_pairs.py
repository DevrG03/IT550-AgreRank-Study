"""List every (query, passage) pair that phase1c_eval.py will send to the cross-encoder, without running the CE.

The CE calls in phase1c_eval.py only depend on first-stage / stage-3 scores, never on CE values, so a recording stub
that returns zeros gives the exact set. Output (one folder, uploaded to Kaggle as a private dataset):
    <out>/pairs_<tag>.jsonl   {"qid", "q", "docs": [...]} per query
    <out>/texts_<tag>.json    {docid: text} for the needed docs only
Pairs already in runs/ce_cache/<tag>.json are skipped.

    python scripts/phase1c_ce_pairs.py --out kaggle/phase1c_ce_input beir-fiqa beir-scidocs beir-arguana
    python scripts/phase1c_ce_pairs.py --check beir-scifact     # recorder vs an existing complete cache
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from agreprf import agrerank as A  # noqa: E402
from phase1c_eval import CE_K, M, load_pools  # noqa: E402


def needed_pairs(tag: str):
    """Yield (qid, qtext, sorted docids) — mirrors the CE calls in phase1c_eval.main()."""
    p_paper, p_code = A.Params(rerank_depth=M), A.Params(rerank_depth=2 * CE_K)
    for qid, qtext, cand, bm25, rbm25, qv, dv in load_pools(ROOT / "runs" / "pools" / f"{tag}.k1000.npz"):
        seen = set()

        def ce(idx):
            seen.update(int(i) for i in idx)
            return np.zeros(len(idx))

        for variant, p in (("paper", p_paper), ("code", p_code)):
            for sp in (bm25, rbm25):
                A.agrerank(sp, qv, dv, variant=variant, p=p, ce=ce)
        dense = dv @ qv
        rrf = A.rrf([dense, bm25])
        for s in (bm25, dense, rrf):
            A.ce_on_top(s, M, ce)
        yield qid, qtext, sorted(str(cand[i]) for i in seen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--out", default="kaggle/phase1c_ce_input")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    out = ROOT / a.out
    for tag in a.tags:
        cpath = ROOT / "runs" / "ce_cache" / f"{tag}.json"
        cache = json.loads(cpath.read_text()) if cpath.exists() else {}
        rows = [(q, t, [d for d in ds if f"{q}\t{d}" not in cache]) for q, t, ds in needed_pairs(tag)]
        n_new = sum(len(ds) for _, _, ds in rows)
        if a.check:
            print(f"{tag}: {len(rows)} queries, {n_new} pairs missing from the cache (expect 0); cache size {len(cache)}")
            continue
        out.mkdir(parents=True, exist_ok=True)
        texts_all = json.loads((ROOT / "runs" / "pools" / f"{tag}.k1000.texts.json").read_text())
        need = {d for _, _, ds in rows for d in ds}
        with open(out / f"pairs_{tag}.jsonl", "w") as f:
            for q, t, ds in rows:
                if ds:
                    f.write(json.dumps({"qid": q, "q": t, "docs": ds}) + "\n")
        (out / f"texts_{tag}.json").write_text(json.dumps({d: texts_all[d] for d in need}))
        print(f"{tag}: {len(rows)} queries, {n_new} pairs, {len(need)} docs")


if __name__ == "__main__":
    main()
