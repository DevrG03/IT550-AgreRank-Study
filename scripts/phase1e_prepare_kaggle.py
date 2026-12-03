"""Phase 1E: build the Kaggle input dataset for the encoder experiment (kaggle/phase1e_input, private).

DL19/20 pools (from runs/pools/*.k1000.npz): qids, query texts, candidate ids, BM25 scores, offsets + passage texts.
DL21/22 pools are built on Kaggle (MS MARCO v2 BM25 index, 39 GB).

    python scripts/phase1e_prepare_kaggle.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle" / "phase1e_input"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for t in ("dl19-passage", "dl20-passage"):
        p = ROOT / "runs" / "pools" / f"{t}.k1000.npz"
        with np.load(p) as z:
            pool = {"qids": [str(q) for q in z["qids"]], "qtexts": [str(q) for q in z["qtexts"]],
                    "offsets": z["offsets"].tolist(), "cand_ids": [str(d) for d in z["cand_ids"]],
                    "bm25": z["bm25"].astype(float).round(4).tolist()}
        texts = json.loads(p.with_suffix(".texts.json").read_text())
        assert set(pool["cand_ids"]) <= set(texts)
        (OUT / f"pool_{t}.json").write_text(json.dumps(pool))
        (OUT / f"texts_{t}.json").write_text(json.dumps({d: texts[d] for d in set(pool['cand_ids'])}))
        print(t, len(pool["qids"]), "queries", len(pool["cand_ids"]), "candidates", len(set(pool["cand_ids"])), "unique")
    (OUT / "dataset-metadata.json").write_text(json.dumps(
        {"title": "agreprf-phase1e", "id": "devrajsinhgohil/agreprf-phase1e", "licenses": [{"name": "CC0-1.0"}]}, indent=1))


if __name__ == "__main__":
    main()
