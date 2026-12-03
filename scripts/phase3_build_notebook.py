"""Inline kaggle/phase3_worker.py into kaggle/phase3_rerankers.py → kaggle/phase3_kernel/phase3_rerankers.ipynb.

    python scripts/phase3_build_notebook.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    src = (ROOT / "kaggle" / "phase3_rerankers.py").read_text()
    worker = (ROOT / "kaggle" / "phase3_worker.py").read_text()
    assert "'''" not in worker and "__WORKER_SOURCE__" in src
    out = ROOT / "kaggle" / "phase3_kernel" / "phase3_rerankers_built.py"
    out.write_text(src.replace("__WORKER_SOURCE__", worker))
    subprocess.run([sys.executable, str(ROOT / "scripts" / "py2ipynb.py"), str(out)], check=True)
    nb = out.with_suffix(".ipynb")
    nb.rename(out.parent / "phase3_rerankers.ipynb")
    out.unlink()
    print("built", out.parent / "phase3_rerankers.ipynb")


if __name__ == "__main__":
    main()
