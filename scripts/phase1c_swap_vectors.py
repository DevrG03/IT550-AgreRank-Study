"""Replace Mac-encoded passage vectors in the DL19/20 pools with the prebuilt-index vectors exported from Kaggle.

Keeps query vectors (our query encoder reproduces 2CR exactly). The old pools are kept as *.macenc.npz.

    python scripts/phase1c_swap_vectors.py runs/kaggle_export/pool_vectors.npz
"""
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main(export_path: str):
    ex = np.load(export_path)
    pos = {str(d): i for i, d in enumerate(ex["docids"])}
    V = ex["vecs"]
    for t in ("dl19-passage", "dl20-passage"):
        p = ROOT / "runs" / "pools" / f"{t}.k1000.npz"
        backup = p.with_name(f"{t}.k1000.macenc.npz")
        if not backup.exists():
            shutil.copy(p, backup)
        with np.load(backup) as z:
            a = {k: z[k] for k in z.files}
        rows = np.array([pos[str(d)] for d in a["cand_ids"]])
        new = V[rows]
        cos = (new * a["doc_vecs"]).sum(1)
        o = a["offsets"]
        dshift = [np.corrcoef(new[o[i]:o[i + 1]] @ a["q_vecs"][i], a["doc_vecs"][o[i]:o[i + 1]] @ a["q_vecs"][i])[0, 1]
                  for i in range(len(o) - 1)]
        a["doc_vecs"] = new.astype(np.float32)
        np.savez_compressed(p, **a)
        print(f"{t}: {len(rows)} candidates replaced; cos(mac, index) median {np.median(cos):.4f}; "
              f"per-query corr of dense scores median {np.median(dshift):.4f} min {np.min(dshift):.4f}")


if __name__ == "__main__":
    main(sys.argv[1])
