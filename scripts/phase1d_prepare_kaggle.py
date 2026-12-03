"""Assemble the Kaggle input dataset `agreprf-phase1d` in kaggle/phase1d_input/.

Contents: src/agreprf/{__init__,agrerank,densesearch}.py, topics/<set>.tsv, runs/ (Phase 1B BM25 top-1000),
qrels/<set>.txt, sample_docids.txt (2,000 random DL19 pool passages for the encoding cross-check),
dataset-metadata.json (for `kaggle datasets create`).

    source scripts/env.sh && python scripts/phase1d_prepare_kaggle.py
"""
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / "kaggle" / "phase1d_input"
SETS = ["dl19-passage", "dl20-passage"]


def main():
    from pyserini.search import get_qrels_file, get_topics
    shutil.rmtree(DST, ignore_errors=True)
    (DST / "src" / "agreprf").mkdir(parents=True)
    for f in ("__init__.py", "agrerank.py", "densesearch.py"):
        shutil.copy(ROOT / "src" / "agreprf" / f, DST / "src" / "agreprf" / f)
    for sub in ("topics", "runs", "qrels"):
        (DST / sub).mkdir()
    for s in SETS:
        run = ROOT / "runs" / "phase1b" / f"run.msmarco-v1-passage.bm25-default.{s}.txt"
        assert run.exists(), f"missing {run}: run Phase 1B first"
        shutil.copy(run, DST / "runs" / run.name)
        judged = {line.split()[0] for line in Path(get_qrels_file(s)).read_text().splitlines() if line.strip()}
        qids_in_run = {line.split()[0] for line in run.read_text().splitlines()} & judged   # DL20: 54 of 200
        topics = get_topics(s)
        with open(DST / "topics" / f"{s}.tsv", "w") as f:
            for qid in sorted(qids_in_run, key=int):
                f.write(f"{qid}\t{topics[int(qid)]['title']}\n")
        shutil.copy(get_qrels_file(s), DST / "qrels" / f"{s}.txt")
    pool = np.load(ROOT / "runs" / "pools" / "dl19-passage.k1000.npz")
    rng = np.random.default_rng(0)
    sample = rng.choice(np.unique(pool["cand_ids"]), size=2000, replace=False)
    (DST / "sample_docids.txt").write_text("\n".join(map(str, sample)) + "\n")
    (DST / "dataset-metadata.json").write_text(json.dumps(
        {"title": "agreprf-phase1d", "id": "devrajsinhgohil/agreprf-phase1d", "licenses": [{"name": "CC0-1.0"}]}, indent=1))
    size = sum(p.stat().st_size for p in DST.rglob("*") if p.is_file())
    print(f"wrote {DST} ({size / 1e6:.1f} MB):")
    for p in sorted(DST.rglob("*")):
        if p.is_file():
            print("  ", p.relative_to(DST))


if __name__ == "__main__":
    main()
