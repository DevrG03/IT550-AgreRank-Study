"""Phase 3a input: (query, passage) pairs for modern rerankers, on the same pools as Phases 1C/2C.

For every collection in phase2c.COLL (DL19–22 + 7 BEIR, BM25 top-1000 pools with BGE-base vectors) and every
judged query: union of the top-M (M = 100) of the three first stages dense / RRF / AgreRank (paper stage 3).
Rerankers on Kaggle score exactly these pairs, so phase2c's evaluation runs unchanged with CE_DIR swapped.

kaggle/phase3_input/
  src/agreprf/ (not needed by the notebook; kept for provenance) · manifest.json
  pairs_<name>.jsonl   {"qid", "q", "docs": [...]}
  texts_<name>.json    {docid: text} for the docs above
  parity.json          60 DL19 pairs with the cached MiniLM logits (checks the notebook's MiniLM path)

    python scripts/phase3_prepare_kaggle.py
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from agreprf import agrerank as A  # noqa: E402
from phase1c_eval import load_pools  # noqa: E402
from phase2c_adaptive_gamma import COLL, qrels_graded  # noqa: E402

M = 100
OUT = ROOT / "kaggle" / "phase3_input"


def texts_file(pool_file, name):
    for p in (ROOT / "runs" / "pools" / pool_file.replace(".npz", ".texts.json"),
              ROOT / "runs" / "pools" / f"{name}.k1000.texts.json"):
        if p.exists():
            return p
    raise FileNotFoundError(name)


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    man, total = {"M": M, "collections": []}, 0
    ce_ref = json.loads((ROOT / "runs" / "ce_cache" / "dl19-passage.json").read_text())
    parity = []
    for name, pool_file, qkey in COLL:
        rels = qrels_graded(qkey)
        texts = json.loads(texts_file(pool_file, name).read_text())
        need, n_pairs = set(), 0
        with open(OUT / f"pairs_{name}.jsonl", "w") as f:
            for qid, qtext, cand, bm25, _rb, qv, dv in load_pools(ROOT / "runs" / "pools" / pool_file):
                if not any(v > 0 for v in rels.get(qid, {}).values()):
                    continue
                dense = dv @ qv
                firsts = [dense, A.rrf([dense, bm25]), A.agrerank(bm25, qv, dv, variant="paper", ce=None).final]
                docs = []
                for sc in firsts:
                    for i in np.argsort(-sc, kind="stable")[:M]:
                        d = str(cand[i])
                        if d not in docs:
                            docs.append(d)
                f.write(json.dumps({"qid": qid, "q": qtext, "docs": docs}) + "\n")
                need.update(docs)
                n_pairs += len(docs)
                if name == "dl19-passage" and len(parity) < 60:
                    k = f"{qid}\t{docs[0]}"
                    parity.append({"q": qtext, "d": texts[docs[0]], "mac": ce_ref[k]})
        miss = [d for d in need if d not in texts]
        assert not miss, (name, miss[:5])
        (OUT / f"texts_{name}.json").write_text(json.dumps({d: texts[d] for d in need}))
        man["collections"].append({"name": name, "pairs": n_pairs})
        total += n_pairs
        print(f"{name}: {n_pairs} pairs, {len(need)} docs", flush=True)
    (OUT / "parity.json").write_text(json.dumps(parity))
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    (OUT / "dataset-metadata.json").write_text(json.dumps(
        {"title": "agreprf-phase3", "id": "devrajsinhgohil/agreprf-phase3", "licenses": [{"name": "CC0-1.0"}]},
        indent=1))
    print("total pairs", total, "| size MB", sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6)


if __name__ == "__main__":
    main()
