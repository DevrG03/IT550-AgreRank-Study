"""Build the small Kaggle input dataset for Phase 5 (label-free per-collection calibration).

The kernel also attaches the existing dataset `agreprf-phase2d` (queries + BGE query vectors, qrels, index URLs,
MiniLM logits of the pools). This dataset only adds:

kaggle/phase5_input/
  src/agreprf/                 our package (calib, densesearch, ceprf)
  phase5_manifest.json         marker + collection order
  minilm2d_<name>.json         MiniLM logits the Phase 2d kernel computed (full-corpus dense top-300 etc.)
  qwen_<name>.json             Qwen3-Reranker-0.6B scores from Phase 3a (pool-mode top-100 unions)

    python scripts/phase5_prepare_kaggle.py
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle" / "phase5_input"
# MS MARCO first (dev), then BEIR from small to large (time guard skips from the end)
ORDER = ["dl19-passage", "dl20-passage", "beir-trec-covid", "beir-webis-touche2020", "beir-scifact",
         "beir-nfcorpus", "beir-fiqa", "beir-scidocs", "beir-arguana"]


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "src").mkdir(parents=True)
    shutil.copytree(ROOT / "src" / "agreprf", OUT / "src" / "agreprf", ignore=shutil.ignore_patterns("__pycache__"))
    assert (OUT / "src" / "agreprf" / "calib.py").exists()
    n = {}
    for name in ORDER:
        a = ROOT / "runs" / "kaggle_2d" / "phase2d" / f"ce_{name}.json"
        b = ROOT / "runs" / "kaggle_3" / "phase3" / "qwen3-reranker-0.6b" / f"{name}.json"
        shutil.copy(a, OUT / f"minilm2d_{name}.json")
        shutil.copy(b, OUT / f"qwen_{name}.json")
        n[name] = {"minilm2d": len(json.loads(a.read_text())), "qwen": len(json.loads(b.read_text()))}
        print(name, n[name], flush=True)
    (OUT / "phase5_manifest.json").write_text(json.dumps({"order": ORDER, "cache_pairs": n}, indent=1))
    (OUT / "dataset-metadata.json").write_text(json.dumps(
        {"title": "agreprf-phase5", "id": "devrajsinhgohil/agreprf-phase5", "licenses": [{"name": "CC0-1.0"}]},
        indent=1))
    print("size MB", sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6)


if __name__ == "__main__":
    main()
