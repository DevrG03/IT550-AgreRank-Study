"""Build the Kaggle input dataset for Phase 2d (idea 3: CE-verified seeds + full-corpus dense re-query).

kaggle/phase2d_input/
  src/agreprf/                 our package (ceprf, densesearch)
  manifest.json                collections, index URLs + md5, HF corpus repos
  coll_<name>.npz              qids, qtexts, q_vecs (BGE-base, same vectors as the pools / official runs)
  coll_<name>.json             dense_top10 (official full-corpus run, sanity check), bm25_top200, agre_seeds, qrels
  ce_<name>.json               cached CE logits {"qid\\tdocid": logit} (runs/ce_cache; skip already-scored pairs)
  parity_<name>.json           ≤ 60 cached pairs with the Mac's text: checks HF corpus text + CE logits on Kaggle

    python scripts/phase2d_prepare_kaggle.py
"""
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from phase1c_eval import load_pools  # noqa: E402
from phase2a_feedback_precision import read_run  # noqa: E402

OUT = ROOT / "kaggle" / "phase2d_input"
BEIR = ["scifact", "nfcorpus", "arguana", "fiqa", "scidocs", "trec-covid", "webis-touche2020"]
MSMARCO = dict(url="https://rgw.cs.uwaterloo.ca/pyserini/indexes/faiss/"
                   "faiss-flat.msmarco-v1-passage.bge-base-en-v1.5.20240107.tar.gz",
               md5="b21fb6abee3be6da3b6f39c9f6d9f280", hf="BeIR/msmarco")
K = 1000


def collections():
    p1b, p1d = ROOT / "runs" / "phase1b", ROOT / "runs" / "kaggle_phase1d" / "phase1d"
    for t in ("dl19-passage", "dl20-passage"):
        yield dict(name=t, qrels=t, pool=f"{t}.k1000.npz", bm25=p1b / f"run.msmarco-v1-passage.bm25-default.{t}.txt",
                   dense=p1d / f"run.dense-bge-base.{t}.txt", index="msmarco")
    for b in BEIR:
        yield dict(name=f"beir-{b}", qrels=f"beir-v1.0.0-{b}-test", pool=f"beir-{b}.k1000.npz",
                   bm25=p1b / f"run.beir.bm25-flat.{b}.txt", dense=p1b / f"run.beir.bge-base-en-v1.5.faiss.{b}.txt",
                   index=b)


def agre_seeds(bm, de, tau=0.8, max_seeds=15, min_seeds=5, fb=10):
    """AgreRank paper seeds on the full-corpus top-K lists (as phase2a 'agrerank-seeds'), with w = Φ_s·Φ_d."""
    ps = {d: 1 - i / (K - 1) for i, d in enumerate(bm)}
    pd = {d: 1 - i / (K - 1) for i, d in enumerate(de)}
    cons = sorted((d for d in ps if d in pd and ps[d] > tau and pd[d] > tau), key=lambda d: -ps[d] * pd[d])
    if len(cons) >= min_seeds:
        sel = cons[:max_seeds]
    else:
        rrf = defaultdict(float)
        for lst in (bm, de):
            for i, d in enumerate(lst):
                rrf[d] += 1 / (60 + i + 1)
        sel = sorted(rrf, key=lambda d: -rrf[d])[:fb]
    return [[d, ps.get(d, 0.0) * pd.get(d, 0.0)] for d in sel]


def main():
    import ir_measures
    from pyserini.prebuilt_index_info import FAISS_INDEX_INFO
    from pyserini.search import get_qrels_file

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "src").mkdir(parents=True)
    shutil.copytree(ROOT / "src" / "agreprf", OUT / "src" / "agreprf", ignore=shutil.ignore_patterns("__pycache__"))
    man = {"collections": [], "index": {"msmarco": MSMARCO}}
    for b in BEIR:
        i = FAISS_INDEX_INFO[f"beir-v1.0.0-{b}.bge-base-en-v1.5"]
        man["index"][b] = dict(url=i["urls"][0], md5=i["md5"], hf=f"BeIR/{b}")
    for c in collections():
        name = c["name"]
        qrels = defaultdict(dict)
        for r in ir_measures.read_trec_qrels(get_qrels_file(c["qrels"])):
            qrels[r.query_id][r.doc_id] = int(r.relevance)
        bm, de = read_run(c["bm25"]), read_run(c["dense"])
        qids, qtexts, qvecs = [], [], []
        texts = json.loads((ROOT / "runs" / "pools" / c["pool"].replace(".npz", ".texts.json")).read_text()) \
            if (ROOT / "runs" / "pools" / c["pool"].replace(".npz", ".texts.json")).exists() else \
            json.loads((ROOT / "runs" / "pools" / f"{name}.k1000.texts.json").read_text())
        ce = json.loads((ROOT / "runs" / "ce_cache" / f"{name}.json").read_text())
        parity = []
        for qid, qt, cand, *_r, qv, _dv in load_pools(ROOT / "runs" / "pools" / c["pool"]):
            if not any(v > 0 for v in qrels.get(qid, {}).values()) or qid not in de or qid not in bm:
                continue
            qids.append(qid); qtexts.append(qt); qvecs.append(qv)
            if len(parity) < 60:
                for d in de[qid][:30]:
                    if f"{qid}\t{d}" in ce and d in texts:
                        parity.append({"qid": qid, "q": qt, "docid": d, "text": texts[d], "logit": ce[f"{qid}\t{d}"]})
                        break
        qv = np.asarray(qvecs, dtype=np.float32)
        assert np.allclose(np.linalg.norm(qv, axis=1), 1, atol=1e-3)
        np.savez_compressed(OUT / f"coll_{name}.npz", qids=np.array(qids), qtexts=np.array(qtexts), q_vecs=qv)
        meta = {"dense_top10": {q: de[q][:10] for q in qids},
                "bm25_top200": {q: bm[q][:200] for q in qids},
                "agre_seeds": {q: agre_seeds(bm[q], de[q]) for q in qids},
                "qrels": {q: qrels[q] for q in qids}}
        (OUT / f"coll_{name}.json").write_text(json.dumps(meta))
        qs = set(qids)
        (OUT / f"ce_{name}.json").write_text(json.dumps({k: v for k, v in ce.items() if k.split("\t", 1)[0] in qs}))
        (OUT / f"parity_{name}.json").write_text(json.dumps(parity))
        man["collections"].append(dict(name=name, index=c["index"], n=len(qids)))
        print(f"{name}: {len(qids)} queries, {len(parity)} parity pairs, "
              f"agre fallback {np.mean([len(meta['agre_seeds'][q]) == 10 for q in qids]):.2f}", flush=True)
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    (OUT / "dataset-metadata.json").write_text(json.dumps(
        {"title": "agreprf-phase2d", "id": "devrajsinhgohil/agreprf-phase2d", "licenses": [{"name": "CC0-1.0"}]},
        indent=1))
    print("size MB", sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6)


if __name__ == "__main__":
    main()
