# %% [markdown]
# # Phase 1D-b — export prebuilt BGE-base vectors for the DL19/20 pool passages (CPU only)
#
# Why: Mac-side passage encoding (Pyserini AutoDocumentEncoder) differs systematically from the vectors in Pyserini's
# prebuilt index `msmarco-v1-passage.bge-base-en-v1.5` (median cosine .988 on 2,000 passages; not explained by
# device, pooling, prefix, truncation, precision or attention implementation). Query encoding is unaffected (full-corpus
# dense = 2CR exactly). The pool-mode experiments therefore use the index's own vectors, as the BEIR pools already do.
#
# Input: dataset `agreprf-phase1d` (pool_docids.txt). Output: pool_vectors.npz (docids, vecs float32).

# %%
DRY_RUN = False  # True: synthetic 1k-doc index, checks the code path in < 1 min

import shutil, subprocess, sys, time
from pathlib import Path

import numpy as np

INPUT = Path("/kaggle/input/agreprf-phase1d")
if not (INPUT / "pool_docids.txt").exists():
    INPUT = next(Path("/kaggle/input").rglob("pool_docids.txt")).parent
WORK = Path("/kaggle/working")
SCRATCH = Path("/kaggle/tmp") if Path("/kaggle/tmp").exists() else Path("/tmp")
INDEX_URL = ("https://rgw.cs.uwaterloo.ca/pyserini/indexes/faiss/"
             "faiss-flat.msmarco-v1-passage.bge-base-en-v1.5.20240107.tar.gz")
INDEX_MD5 = "b21fb6abee3be6da3b6f39c9f6d9f280"
t0 = time.time()


def log(m):
    print(f"[{(time.time() - t0) / 60:6.1f} min] {m}", flush=True)


subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faiss-cpu"], check=True)
import faiss  # noqa: E402

want = (INPUT / "pool_docids.txt").read_text().split()
log(f"{len(want)} pool docids; scratch {shutil.disk_usage(SCRATCH).free / 1e9:.0f} GB free")

# %%
if DRY_RUN:
    idx_dir = SCRATCH / "dry_index"
    idx_dir.mkdir(parents=True, exist_ok=True)
    ids = want[:500] + [f"filler{i}" for i in range(500)]
    x = np.random.default_rng(0).normal(size=(len(ids), 768)).astype(np.float32)
    fi = faiss.IndexFlatIP(768)
    fi.add(x)
    faiss.write_index(fi, str(idx_dir / "index"))
    (idx_dir / "docid").write_text("\n".join(ids) + "\n")
    want = want[:500]
else:
    root = SCRATCH / "bge_index"
    if not (root / "DONE").exists():
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True)
        cmd = (f"set -o pipefail; curl -sSfL --retry 5 '{INDEX_URL}' | tee >(md5sum > {root}/md5.txt) "
               f"| tar -xz -C {root}")
        subprocess.run(["bash", "-c", cmd], check=True)
        time.sleep(5)
        got = (root / "md5.txt").read_text().split()[0]
        assert got == INDEX_MD5, f"md5 mismatch {got}"
        (root / "DONE").write_text(got)
    idx_dir = next(p.parent for p in root.rglob("index"))
log(f"index dir {idx_dir}")

# %%
index = faiss.read_index(str(idx_dir / "index"), faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY)
flat = faiss.downcast_index(index)
xb = faiss.rev_swig_ptr(flat.get_xb(), flat.ntotal * flat.d).reshape(flat.ntotal, flat.d)
docids = (idx_dir / "docid").read_text().split()
pos = {d: i for i, d in enumerate(docids)}
missing = [d for d in want if d not in pos]
assert not missing, f"{len(missing)} docids not in index, e.g. {missing[:3]}"
rows = np.array([pos[d] for d in want], dtype=np.int64)
order = np.argsort(rows)
vecs = np.empty((len(rows), flat.d), dtype=np.float32)
vecs[order] = xb[rows[order]]
out = WORK / ("pool_vectors_dry.npz" if DRY_RUN else "pool_vectors.npz")
np.savez_compressed(out, docids=np.array(want), vecs=vecs)
log(f"saved {out} {vecs.shape}, norms {np.linalg.norm(vecs, axis=1).min():.4f}..{np.linalg.norm(vecs, axis=1).max():.4f}")
