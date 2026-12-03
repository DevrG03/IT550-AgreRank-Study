"""Phase 1E: turn the Kaggle encoder-run outputs into standard pool files for phase1c_eval.py.

For every (topic, encoder) with vectors: runs/pools/<topic>.<encoder>.k1000.npz in the deduplicated format
(uniq_vecs + cand_vec_idx) that phase1c_eval.load_pools reads. rank_bm25 (released code's sparse signal) is computed
here on the pool texts with the repo tokenizer (DL19/20: copied from the Phase 1 pools — identical pools).
Passage texts → runs/pools/<topic>.k1000.texts.json; CE logits merged into runs/ce_cache/<topic>.json.

    python scripts/phase1e_assemble.py runs/kaggle_1e
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from phase1c_build_pools import repo_tokenize  # noqa: E402

TOPICS = ["dl19-passage", "dl20-passage", "dl21-passage", "dl22-passage"]


def rank_bm25_scores(pool, texts):
    from rank_bm25 import BM25Okapi
    o, out = pool["offsets"], []
    for i, q in enumerate(pool["qtexts"]):
        ids = pool["cand_ids"][o[i]:o[i + 1]]
        out.extend(BM25Okapi([repo_tokenize(texts[d]) for d in ids]).get_scores(repo_tokenize(q)).tolist())
    return np.array(out)


def main(kg: str, sfx: str = ""):
    kg = Path(kg)
    pools_dir = ROOT / "runs" / "pools"
    for topic in TOPICS:
        pf = kg / f"pool_{topic}{sfx}.json"
        if not pf.exists():
            pf = ROOT / "kaggle" / "phase1e_input" / f"pool_{topic}.json"
        pool = json.loads(pf.read_text())
        tf = kg / f"texts_{topic}{sfx}.json"
        texts = json.loads((tf if tf.exists() else ROOT / "kaggle" / "phase1e_input" / f"texts_{topic}.json").read_text())
        old = pools_dir / f"{topic}.k1000.npz"
        if topic in ("dl19-passage", "dl20-passage") and not sfx:
            with np.load(old) as z:                                   # same pool → reuse Phase 1 rank_bm25
                assert [str(d) for d in z["cand_ids"]] == pool["cand_ids"]
                rb = z["rank_bm25"]
        else:
            rb = rank_bm25_scores(pool, texts)
            tp = pools_dir / f"{topic}.k1000{sfx}.texts.json"              # dry-run files never touch real ones
            if not tp.exists() or sfx:
                tp.write_text(json.dumps(texts))
        for vf in sorted(kg.glob(f"vecs_*_{topic}{sfx}.npz")):
            enc = vf.name[len("vecs_"):-len(f"_{topic}{sfx}.npz")]
            with np.load(vf) as z:
                assert [str(q) for q in z["qids"]] == pool["qids"]
                pos = {str(d): i for i, d in enumerate(z["docids"])}
                uniq = z["doc_vecs"].astype(np.float32)
                qv = z["q_vecs"].astype(np.float32)
            uniq /= np.linalg.norm(uniq, axis=1, keepdims=True)       # fp16 storage → re-normalise
            out = pools_dir / f"{topic}.{enc}.k1000{sfx}.npz"
            np.savez_compressed(out, qids=np.array(pool["qids"]), qtexts=np.array(pool["qtexts"]),
                                offsets=np.array(pool["offsets"]), cand_ids=np.array(pool["cand_ids"]),
                                bm25=np.array(pool["bm25"]), rank_bm25=rb, q_vecs=qv, uniq_vecs=uniq,
                                cand_vec_idx=np.array([pos[d] for d in pool["cand_ids"]]))
            print(f"{topic} {enc}: {len(pool['qids'])} q, {len(pool['cand_ids'])} cand, dim {uniq.shape[1]} → {out.name}")
        cf = kg / f"ce_{topic}{sfx}.json"
        if cf.exists() and not sfx:
            new = json.loads(cf.read_text())
            dst = ROOT / "runs" / "ce_cache" / f"{topic}.json"
            cache = json.loads(dst.read_text()) if dst.exists() else {}
            shared = [k for k in new if k in cache]
            if shared:
                d = np.abs(np.array([new[k] for k in shared]) - np.array([cache[k] for k in shared]))
                print(f"  CE {topic}: {len(shared)} pairs already cached; max |Kaggle − Mac| {d.max():.2e}")
            cache.update({k: v for k, v in new.items() if k not in cache})
            dst.write_text(json.dumps(cache))
            print(f"  CE {topic}: cache now {len(cache)} pairs")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "")
