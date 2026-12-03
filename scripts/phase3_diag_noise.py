"""Re-test AgreRank Table 4 (noise resilience under 9× corpus expansion) on the released diagnostic set, plus a
harder, realistic noise condition.

Corpora: clean (1,249 chunks, scripts/phase3_diag_consensus.chunk_corpus(250)); + the authors' 10,000 template
distractors (src/noisy_corpus.py regenerated with its seed 42 → data/agrerank_diag/noise_templates_10k.json; only
5,677 unique strings); + 10,000 near-domain distractors = random SciDocs scientific abstracts (BEIR, seed 0).
Systems as in the released noisy-eval scripts (read, re-implemented): pool = dense top-500 ∪ BM25 top-500 (score>0);
BM25 (rank_bm25, their tokenizer), Dense, RRF, RRF+CE (CE on RRF top-200, CE order), AgreRank as in
eval_agrerank_noisy.py (consensus τ .8 with ≤ 15 seeds weighted Φd·Φs, RRF top-10 fallback < 5, α .65, gating β .5,
CE on stage-3 top-200 min–max-normalised, γ .5 with Φ(stage 3)); added fair controls Dense+CE and Dense+CE-blend
(same CE fusion as AgreRank, dense instead of stage 3). Encoder BGE-base (paper: text-embedding-3-large), CE
ms-marco-MiniLM-L-12-v2 (as paper). Metrics as the paper: MRR@10 and R@10 on the single-chunk queries; plus
nDCG@10 over all 41 queries.

    python scripts/phase3_diag_noise.py → results/phase3_diag_noise.{json,md}
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from phase3_diag_consensus import BGE_PREFIX, DATA, chunk_corpus, toks  # noqa: E402

CANDS, M, TAU, ALPHA, BETA, GAMMA = 500, 200, 0.8, 0.65, 0.5, 0.5
CE_CACHE = DATA / "ce_cache_minilm.json"


def pct(x):
    return (rankdata(x, method="average") - 1) / max(len(x) - 1, 1)


class CE:
    def __init__(self):
        self.cache = json.loads(CE_CACHE.read_text()) if CE_CACHE.exists() else {}
        self.m = None

    def __call__(self, q, texts):
        need = [t for t in dict.fromkeys(texts) if f"{q}\t{t}" not in self.cache]
        if need:
            if self.m is None:
                import torch
                from sentence_transformers import CrossEncoder
                self.m = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-12-v2", max_length=512, device="mps")
                self.m.activation_fct = torch.nn.Identity()
            for t, s in zip(need, self.m.predict([(q, t) for t in need], batch_size=64, show_progress_bar=False)):
                self.cache[f"{q}\t{t}"] = float(s)
        return np.array([self.cache[f"{q}\t{t}"] for t in texts])

    def save(self):
        CE_CACHE.write_text(json.dumps(self.cache))


def minmax(x):
    r = x.max() - x.min()
    return (x - x.min()) / r if r > 1e-9 else np.zeros_like(x)


def run(corpus, qset, model, ce):
    from rank_bm25 import BM25Okapi
    ids, texts = [c[0] for c in corpus], [c[1] for c in corpus]
    uniq = list(dict.fromkeys(texts))
    U = model.encode(uniq, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    pos = {t: i for i, t in enumerate(uniq)}
    E = U[[pos[t] for t in texts]]
    bm = BM25Okapi([toks(t) for t in texts])
    out = {}
    for q in qset:
        qt = q["query_text"]
        qv = model.encode([BGE_PREFIX + qt], normalize_embeddings=True, show_progress_bar=False)[0]
        ds_all, ss_all = E @ qv, bm.get_scores(toks(qt))
        d_top = np.argsort(-ds_all, kind="stable")[:CANDS]
        s_top = [i for i in np.argsort(-ss_all, kind="stable")[:CANDS] if ss_all[i] > 0]
        pool = np.array(sorted(set(d_top.tolist()) | set(s_top)))
        ds, ss, V = ds_all[pool], ss_all[pool], E[pool]
        pd, ps = pct(ds), pct(ss)
        rd, rs = rankdata(-ds, method="ordinal"), rankdata(-ss, method="ordinal")
        rrf = 1 / (60 + rd) + 1 / (60 + rs)
        sysr = {"BM25": [ids[i] for i in np.argsort(-ss_all, kind="stable")[:10]],
                "Dense": [ids[i] for i in np.argsort(-ds_all, kind="stable")[:10]],
                "RRF": [ids[pool[i]] for i in np.argsort(-rrf, kind="stable")[:10]]}

        def ce_rank(first, blend):
            top = np.argsort(-first, kind="stable")[:min(M, len(first))]
            lg = ce(qt, [texts[pool[i]] for i in top])
            if blend:
                fin = pct(first).copy()
                fin[top] = GAMMA * minmax(lg) + (1 - GAMMA) * pct(first)[top]
                return [ids[pool[i]] for i in np.argsort(-fin, kind="stable")[:10]]
            return [ids[pool[top[i]]] for i in np.argsort(-lg, kind="stable")[:10]]

        sysr["RRF+CE"] = ce_rank(rrf, False)
        sysr["Dense+CE"] = ce_rank(ds, False)
        sysr["Dense+CE-blend"] = ce_rank(ds, True)
        cons = np.flatnonzero((pd > TAU) & (ps > TAU))
        if len(cons) < 5:
            seeds, w = np.argsort(rrf)[-10:], np.ones(10)
        else:
            if len(cons) > 15:
                cons = cons[np.argsort(pd[cons] * ps[cons])[-15:]]
            seeds, w = cons, pd[cons] * ps[cons]
        w = w / w.sum() if w.sum() > 0 else np.ones(len(seeds)) / len(seeds)
        eq = ALPHA * qv + (1 - ALPHA) * (V[seeds] * w[:, None]).sum(0)
        eq /= np.linalg.norm(eq)
        st3 = (V @ eq) * (BETA + (1 - BETA) * np.maximum(0, V @ qv))
        sysr["AgreRank"] = ce_rank(st3, True)
        sysr["AgreRank (no CE)"] = [ids[pool[i]] for i in np.argsort(-st3, kind="stable")[:10]]
        out[q["query_id"]] = sysr
    return out


def metrics(runs, qset):
    res = {}
    single = [q for q in qset if "single" in q["query_type"]]
    for s in next(iter(runs.values())):
        mrr, r10, nd = [], [], []
        for q in qset:
            top, rel = runs[q["query_id"]][s], set(q["relevant_chunks"])
            g = [1.0 if d in rel else 0.0 for d in top]
            idcg = sum(1 / np.log2(i + 2) for i in range(min(len(rel), 10)))
            nd.append(sum(x / np.log2(i + 2) for i, x in enumerate(g)) / idcg)
            if q in single:
                hit = [i for i, d in enumerate(top) if d in rel]
                mrr.append(1 / (hit[0] + 1) if hit else 0.0); r10.append(1.0 if hit else 0.0)
        res[s] = {"MRR@10": float(np.mean(mrr)), "R@10": float(np.mean(r10)), "nDCG@10": float(np.mean(nd))}
    return res


def main():
    from sentence_transformers import SentenceTransformer
    qset = json.loads((DATA / "qset.json").read_text())
    clean = chunk_corpus(250)
    tmpl = json.loads((DATA / "noise_templates_10k.json").read_text())
    sci = json.loads((ROOT / "runs" / "pools" / "beir-scidocs.k1000.texts.json").read_text())
    random.seed(0)
    sci_txt = [sci[k] for k in random.sample(sorted(sci), 10000)]
    corpora = {"clean": clean,
               "+10k template noise (paper)": clean + [(f"noise_{i:06d}", t, "noise") for i, t in enumerate(tmpl)],
               "+10k SciDocs abstracts": clean + [(f"sci_{i:06d}", t, "noise") for i, t in enumerate(sci_txt)]}
    model = SentenceTransformer("BAAI/bge-base-en-v1.5", device="mps")
    ce = CE()
    res = {}
    for name, corp in corpora.items():
        res[name] = metrics(run(corp, qset, model, ce), qset)
        ce.save()
        print(name, {s: round(v["MRR@10"], 3) for s, v in res[name].items()}, flush=True)
    (ROOT / "results" / "phase3_diag_noise.json").write_text(json.dumps(res, indent=1))
    systems = list(res["clean"])
    lines = ["# AgreRank Table 4 re-test (released diagnostic set; BGE-base, MiniLM CE)", "",
             "Single-chunk queries (25): MRR@10 / R@10; all 41 queries: nDCG@10. Δ = relative change vs clean.", "",
             "| system | clean MRR | +template MRR (Δ) | +SciDocs MRR (Δ) | clean R@10 | +template R@10 | +SciDocs R@10 "
             "| clean nDCG | +template nDCG | +SciDocs nDCG |", "|" + "---|" * 10]
    c, t, s = (res[k] for k in corpora)
    for m in systems:
        def d(x, y):
            return f"{(y - x) / x * 100:+.0f}%" if x else "–"
        lines.append(f"| {m} | {c[m]['MRR@10']:.3f} | {t[m]['MRR@10']:.3f} ({d(c[m]['MRR@10'], t[m]['MRR@10'])}) | "
                     f"{s[m]['MRR@10']:.3f} ({d(c[m]['MRR@10'], s[m]['MRR@10'])}) | {c[m]['R@10']:.2f} | "
                     f"{t[m]['R@10']:.2f} | {s[m]['R@10']:.2f} | {c[m]['nDCG@10']:.3f} | {t[m]['nDCG@10']:.3f} | "
                     f"{s[m]['nDCG@10']:.3f} |")
    lines += ["", "Paper Table 4 (MRR@10 clean → +noise): BM25 .487→.353 (−28%), Dense .417→.419, RRF .513→.442 "
              "(−14%), RRF+CE .581→.523 (−10%), AgreRank .556→.546 (−2%)."]
    (ROOT / "results" / "phase3_diag_noise.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
