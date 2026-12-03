"""Extract Pyserini 2CR reference scores (bundled YAMLs) for the runs Phase 1B must reproduce.

Writes configs/reference_2cr.json. Source of truth: pyserini/2cr/*.yaml of the installed Pyserini version.
"""
import json
from importlib.metadata import version
from pathlib import Path

import yaml
import pyserini

ROOT = Path(__file__).resolve().parents[1]
TWO_CR = Path(pyserini.__file__).parent / "2cr"

MSMARCO_CONDITIONS = ["bm25-default", "bm25-rm3-default", "bge-base-en-v1.5.faiss-flat.pytorch"]
MSMARCO_TOPICS = ["dl19-passage", "dl20-passage"]
BEIR_CONDITIONS = ["bm25-flat", "bge-base-en-v1.5.faiss", "bge-base-en-v1.5.lucene-flat"]
BEIR_SETS = ["trec-covid", "nfcorpus", "scifact", "fiqa", "arguana", "webis-touche2020", "scidocs"]


def main() -> None:
    out = {"pyserini_version": version("pyserini"), "msmarco-v1-passage": {}, "beir": {}}

    y = yaml.safe_load(open(TWO_CR / "msmarco-v1-passage.yaml"))
    for c in y["conditions"]:
        if c["name"] not in MSMARCO_CONDITIONS:
            continue
        entry = {"command": c["command"], "scores": {}}
        for t in c["topics"]:
            if t["topic_key"] in MSMARCO_TOPICS:
                entry["scores"][t["topic_key"]] = t["scores"][0]
        out["msmarco-v1-passage"][c["name"]] = entry

    y = yaml.safe_load(open(TWO_CR / "beir.yaml"))
    for c in y["conditions"]:
        if c["name"] not in BEIR_CONDITIONS:
            continue
        entry = {"command": c["command"], "scores": {}}
        for d in c["datasets"]:
            if d["dataset"] in BEIR_SETS:
                entry["scores"][d["dataset"]] = d["scores"][0]
        out["beir"][c["name"]] = entry

    # trec_eval flags used by 2CR for TREC DL passage (pyserini/2cr/msmarco.py)
    out["trec_eval_flags_dl_passage"] = {"MAP": "-c -l 2 -m map", "nDCG@10": "-c -m ndcg_cut.10",
                                         "R@1K": "-c -l 2 -m recall.1000"}
    dst = ROOT / "configs" / "reference_2cr.json"
    dst.write_text(json.dumps(out, indent=2))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
