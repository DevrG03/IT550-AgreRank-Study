"""Phase 3b input: top-20 lists of the best System-1 pipeline for a System-2 listwise LLM reranker (RankZephyr-7B).

System 1 = BGE-base dense over the BM25 pool, top-100 reranked by Qwen3-Reranker-0.6B, z-score fusion γ = .7
(the DL19-tuned fusion for dense in results/phase3a_rerankers.md). For each judged query the top-20 of that ranking
(+ texts) is written; the LLM permutes them. Collections: DL19–22 + the four small BEIR sets.

kaggle/phase3b_input/: top20_<name>.jsonl {"qid", "q", "docs": [...], "texts": [...]} · manifest.json

    python scripts/phase3b_prepare_kaggle.py
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from phase1c_eval import load_pools  # noqa: E402
from phase2c_adaptive_gamma import COLL, qrels_graded, z  # noqa: E402
from phase3_prepare_kaggle import texts_file  # noqa: E402

OUT = ROOT / "kaggle" / "phase3b_input"
S1 = ROOT / "runs" / "kaggle_3" / "phase3" / "qwen3-reranker-0.6b"
NAMES = ["dl19-passage", "dl20-passage", "dl21-passage", "dl22-passage", "beir-trec-covid", "beir-webis-touche2020",
         "beir-nfcorpus", "beir-scifact"]
LARGE = ["beir-fiqa", "beir-scidocs", "beir-arguana"]       # second batch (2026-11-24): --large → kaggle/phase3b2_input
M, K, GAMMA = 100, 20, 0.7


def system1(name, pool_file, qkey):
    """Yield (qid, qtext, ranked docids top-M) of System 1."""
    sc = json.loads((S1 / f"{name}.json").read_text())
    rels = qrels_graded(qkey)
    for qid, qtext, cand, _bm, _rb, qv, dv in load_pools(ROOT / "runs" / "pools" / pool_file):
        if not any(v > 0 for v in rels.get(qid, {}).values()):
            continue
        dense = dv @ qv
        top = np.argsort(-dense, kind="stable")[:M]
        lg = np.array([sc[f"{qid}\t{cand[i]}"] for i in top])
        f = GAMMA * z(lg) + (1 - GAMMA) * z(dense[top])
        yield qid, qtext, [str(cand[top[i]]) for i in np.argsort(-f, kind="stable")]


def main():
    global OUT, NAMES
    if "--large" in sys.argv:
        OUT, NAMES = ROOT / "kaggle" / "phase3b2_input", LARGE
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    man = []
    for name, pool_file, qkey in COLL:
        if name not in NAMES:
            continue
        texts = json.loads(texts_file(pool_file, name).read_text())
        n = 0
        with open(OUT / f"top20_{name}.jsonl", "w") as f:
            for qid, qtext, ranked in system1(name, pool_file, qkey):
                docs = ranked[:K]
                f.write(json.dumps({"qid": qid, "q": qtext, "docs": docs, "texts": [texts[d] for d in docs]}) + "\n")
                n += 1
        man.append({"name": name, "queries": n})
        print(name, n, flush=True)
    (OUT / "manifest.json").write_text(json.dumps({"order": NAMES, "collections": man}, indent=1))
    ds = "agreprf-phase3b2" if OUT.name == "phase3b2_input" else "agreprf-phase3b"
    (OUT / "dataset-metadata.json").write_text(json.dumps(
        {"title": ds, "id": f"devrajsinhgohil/{ds}", "licenses": [{"name": "CC0-1.0"}]}, indent=1))
    print("MB", sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6)


if __name__ == "__main__":
    main()
