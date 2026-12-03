"""Re-test AgreRank Table 3 ("consensus region holds 97 % of relevant passages") on the authors' released diagnostic
set (github.com/Nischal1011/agrerank-retrieval: data/preprocessed_to_json (19 papers) + data/qset.json).

Faithful re-implementation of their pipeline (read, not executed): fixed-size chunking with a title/section prefix
(src/chunk_json.py, cl100k tokens), BM25Okapi with their tokenizer, dense top-500 ∪ BM25 top-500 (score > 0) as the
per-query pool, percentile normalisation within the pool, buckets at 0.8 (src/reranker_eval/
sparse_dense_fusion_analysis.py). Dense encoder: BGE-base-en-v1.5 (the paper used OpenAI text-embedding-3-large).
Released set: 41 queries / 57 relevant chunks (paper: 100 / 145).

Controls added here:
  size        |both_high| per query and the precision of that set; dense top-m with m = |both_high| (size-matched)
  same-paper  share of ALL chunks of the query's paper that land in both_high (consensus ≈ "is from the named paper"?)
  no-title    the same analysis with the title/section prefix removed from chunks and quoted titles removed from queries

    python scripts/phase3_diag_consensus.py   → results/phase3_diag_consensus.{json,md}
"""
import bisect
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "agrerank_diag"
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_/][A-Za-z0-9]+)*")
STOP = set("the a an and or for to of in on at by from with as is are was were be been being this that these those "
           "which who whose where when".split())
BGE_PREFIX = "Represent this sentence for searching relevant passages: "


def toks(s):
    return [w for w in (x.lower() for x in _TOKEN_RE.findall(s or "")) if w not in STOP and len(w) > 1]


def chunk_corpus(max_tokens, prefix_budget=40, with_prefix=True):
    """Port of chunk_json.chunk_file (overlap 0). Returns [(chunk_id, text, paper_id)]."""
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    out = []
    for f in sorted((DATA / "preprocessed_to_json").glob("*.json")):
        d = json.loads(f.read_text())
        pid = d.get("id") or f.stem
        title = (d.get("title") or pid).strip()
        idx = 0
        for sec in d.get("sections") or []:
            sid, stitle = sec.get("id") or "section", (sec.get("title") or "Section").strip()
            full = f"{title}\nSection: {stitle}".strip()
            pref = full if len(enc.encode(full)) <= prefix_budget else f"Section: {stitle}".strip()
            pt = enc.encode(pref)[:prefix_budget]
            pref = enc.decode(pt)
            cap = max_tokens - len(pt)
            if cap < 20:
                pref, cap = "", max_tokens
            ptoks = enc.encode(pref + ("\n\n" if pref else ""))
            paras = [(p.get("text") or "").strip() for p in sec.get("paras") or []]
            ptok = [[] if (not t or t.startswith("[no_text_content")) else enc.encode(t) for t in paras]
            cum = [0]
            for x in ptok:
                cum.append(cum[-1] + len(x))
            total, start = cum[-1], 0
            while start < total:
                end = min(start + cap, total)
                body, pi, pos = [], max(0, bisect.bisect_right(cum, start) - 1), start
                while pos < end and pi < len(ptok):
                    base, pt_ = cum[pi], ptok[pi]
                    if pt_:
                        s, e = max(0, pos - base), min(len(pt_), end - base)
                        if s < e:
                            body.extend(pt_[s:e]); pos = base + e
                        else:
                            pos = base + len(pt_)
                    pi += 1
                if body:
                    text = enc.decode((ptoks if with_prefix else []) + body)
                    out.append((f"{pid}::{sid}::fixed_{idx:04d}", text, pid))
                    idx += 1
                if end >= total:
                    break
                start += cap
    return out


def pct(x):
    from scipy.stats import rankdata
    return (rankdata(x, method="average") - 1) / max(len(x) - 1, 1)


def analyse(chunks, qset, model, strip_titles=False, cands=500, thresh=0.8):
    from rank_bm25 import BM25Okapi
    ids = [c[0] for c in chunks]
    paper = np.array([c[2] for c in chunks])
    E = model.encode([c[1] for c in chunks], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    bm = BM25Okapi([toks(c[1]) for c in chunks])
    buckets, sizes, prec, prec_dense_m, same_paper, dense_rank = Counter(), [], [], [], [], []
    for q in qset:
        text = re.sub(r"'[^']{12,}'|\"[^\"]{12,}\"", "the paper", q["query_text"]) if strip_titles else q["query_text"]
        qv = model.encode([BGE_PREFIX + text], normalize_embeddings=True, show_progress_bar=False)[0]
        ds, ss = E @ qv, bm.get_scores(toks(text))
        dtop = np.argsort(-ds)[:cands]
        stop = [i for i in np.argsort(-ss)[:cands] if ss[i] > 0]
        pool = np.array(sorted(set(dtop) | set(stop)))
        pd, ps = pct(ds[pool]), pct(ss[pool])
        hi = {int(pool[i]) for i in range(len(pool)) if pd[i] >= thresh and ps[i] >= thresh}
        rel = {ids.index(r) for r in q["relevant_chunks"] if r in ids}
        where = {int(pool[i]): ("both_high" if pd[i] >= thresh and ps[i] >= thresh else "dense_only" if pd[i] >= thresh
                                else "sparse_only" if ps[i] >= thresh else "both_low") for i in range(len(pool))}
        for r in rel:
            buckets[where.get(r, "not_retrieved")] += 1
        sizes.append(len(hi))
        prec.append(len(hi & rel) / len(hi) if hi else np.nan)
        dm = set(np.argsort(-ds)[:max(len(hi), 1)].tolist())
        prec_dense_m.append(len(dm & rel) / len(dm))
        own = np.flatnonzero(paper == q["paper_id"])
        same_paper.append(np.mean([i in hi for i in own]))
        order = np.argsort(-ds)
        dense_rank += [int(np.flatnonzero(order == r)[0]) + 1 for r in rel]
    n_rel = sum(buckets.values())
    return {"n_queries": len(qset), "n_relevant": n_rel, "pool_mean": None,
            "buckets": {k: [v, round(100 * v / n_rel, 1)] for k, v in buckets.items()},
            "both_high_size_mean": float(np.mean(sizes)), "both_high_precision": float(np.nanmean(prec)),
            "dense_top_m_precision_size_matched": float(np.mean(prec_dense_m)),
            "share_of_named_papers_chunks_in_both_high": float(np.mean(same_paper)),
            "relevant_dense_rank_median": float(np.median(dense_rank)),
            "relevant_in_dense_top20pct_of_corpus": float(np.mean(np.array(dense_rank) <= 0.2 * len(chunks)))}


def main():
    from sentence_transformers import SentenceTransformer
    qset = json.loads((DATA / "qset.json").read_text())
    rel_ids = {r for q in qset for r in q["relevant_chunks"]}
    res = {"released": {"queries": len(qset), "relevant": len(rel_ids),
                        "types": dict(Counter(q["query_type"] for q in qset))}}
    best = None
    for mt in (250, 500):
        ch = chunk_corpus(mt)
        found = len(rel_ids & {c[0] for c in ch})
        res[f"chunks_{mt}"] = {"n": len(ch), "relevant_ids_found": found}
        print(f"tokens/chunk {mt}: {len(ch)} chunks, relevant ids found {found}/{len(rel_ids)}", flush=True)
        if found == len(rel_ids) and (best is None or abs(len(ch) - 1249) < abs(best[1] - 1249)):
            best = (mt, len(ch))
    assert best, "chunk ids do not match the released qrels"
    mt = best[0]
    res["chunking_used"] = mt
    model = SentenceTransformer("BAAI/bge-base-en-v1.5", device="mps")
    res["as_released"] = analyse(chunk_corpus(mt), qset, model)
    res["no_title"] = analyse(chunk_corpus(mt, with_prefix=False), qset, model, strip_titles=True)
    res["pool100"] = analyse(chunk_corpus(mt), qset, model, cands=100)
    (ROOT / "results" / "phase3_diag_consensus.json").write_text(json.dumps(res, indent=1))
    lines = ["# AgreRank Table 3 on the released diagnostic set (BGE-base instead of text-embedding-3-large)", "",
             f"Released: {res['released']}; chunking {mt} tokens → {best[1]} chunks (paper: 1,249).", "",
             "| setting | relevant in both-high | dense-only | BM25-only | both-low | not retrieved | |both-high| per q "
             "| P(both-high) | P(dense top-m, same size) | share of named paper's chunks in both-high |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for k in ("as_released", "pool100", "no_title"):
        r = res[k]
        b = {x: r["buckets"].get(x, [0, 0.0]) for x in ("both_high", "dense_only", "sparse_only", "both_low",
                                                        "not_retrieved")}
        lines.append(f"| {k} | {b['both_high'][0]}/{r['n_relevant']} ({b['both_high'][1]}%) | {b['dense_only'][1]}% | "
                     f"{b['sparse_only'][1]}% | {b['both_low'][1]}% | {b['not_retrieved'][1]}% | "
                     f"{r['both_high_size_mean']:.0f} | {r['both_high_precision']:.3f} | "
                     f"{r['dense_top_m_precision_size_matched']:.3f} | {r['share_of_named_papers_chunks_in_both_high']:.2f} |")
    lines += ["", "Paper Table 3: both-high 141/145 (97 %), dense-only 0.7 %, BM25-only 1.4 %, neither 0.7 %."]
    (ROOT / "results" / "phase3_diag_consensus.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
