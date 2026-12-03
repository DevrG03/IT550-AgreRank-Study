"""Convert a '# %%' percent-format script into a Jupyter notebook (no jupytext dependency).

    python scripts/py2ipynb.py kaggle/phase1d_full_dense.py      # writes kaggle/phase1d_full_dense.ipynb
"""
import json
import sys
from pathlib import Path


def convert(src: Path) -> Path:
    cells, cur, kind = [], [], None

    def flush():
        if kind is None:
            return
        while cur and not cur[-1].strip():
            cur.pop()
        if kind == "markdown":
            text = [line[2:] if line.startswith("# ") else line.lstrip("#") for line in cur]
            cells.append({"cell_type": "markdown", "metadata": {}, "source": "\n".join(text)})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                          "source": "\n".join(cur)})

    for line in src.read_text().splitlines():
        if line.startswith("# %%"):
            flush()
            cur, kind = [], ("markdown" if "[markdown]" in line else "code")
        else:
            cur.append(line)
    flush()
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    dst = src.with_suffix(".ipynb")
    dst.write_text(json.dumps(nb, indent=1))
    return dst


if __name__ == "__main__":
    print(convert(Path(sys.argv[1])))
