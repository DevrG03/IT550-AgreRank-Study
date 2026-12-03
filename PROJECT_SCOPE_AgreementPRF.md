# Project Scope — Agreement-Aware Hybrid Pseudo-Relevance Feedback

Status: active (adopted 2026-10-26).
Faculty-facing summary: PROPOSAL_AgreementPRF.md. Evidence trail: RESEARCH_LOG.md Part H,
research/SIGIR2026_FUNNEL.md, research/AGRERANK_GAPS.md.

## 1. Claim we will make (and will not make)

**Will claim:** a training-free hybrid PRF method in which sparse–dense agreement (i) selects the feedback set for
BM25 and dense expansion and (ii) sets the feedback strength per query; plus a controlled study of where it helps,
on TREC DL19/20 and BEIR.

**Will not claim:** "first to use multiple systems for feedback" (Lynam 2004, Clarke 2009, Roitman 2018), "first to
use agreement for query difficulty" (Aslam & Pavlu 2007), or "first adaptive feedback strength" (Lv & Zhai 2009).

## 2. Notation

- q query; C corpus. R_s(q) BM25 ranking, R_d(q) dense ranking (BGE-base-en-v1.5).
- Φ_s(d), Φ_d(d): percentile rank of d in each list (as AgreRank Eq. 1), within the top-K candidates (K = 1000).
- **Agreement set** A(q) = { d : Φ_s(d) > τ ∧ Φ_d(d) > τ } restricted to the top-k of both lists; weight
  w_d = Φ_s(d)·Φ_d(d). Cap at m_max documents; if |A(q)| < m_min, fill from the RRF list (AgreRank's fallback).
  Variants to compare: percentile threshold τ ∈ {0.7, 0.8, 0.9}; plain intersection of top-k (k ∈ {10, 20, 50}).
- **Agreement score** a(q) ∈ [0,1]: Jaccard@k(R_s, R_d), rank-biased overlap RBO_p(R_s, R_d) (p = 0.9),
  |A(q)|/m_max, and Kendall τ on the union top-k. One is chosen on the tuning set; the others are reported.

## 3. Methods

**M1 — Agreement-selected sparse PRF.** RM3 (and Rocchio) for BM25 with feedback documents = A(q), document weights
w_d instead of uniform / retrieval-score weights. Pyserini RM3 defaults as reference (fb_docs, fb_terms = 10, λ = 0.5),
then tuned.

**M2 — Agreement-selected dense PRF.** Rocchio vector PRF (Li et al. TOIS 2023):
v_q' = α·v_q + (1−α)·Σ_{d∈A} w_d v_d / Σ w_d, re-query the dense index.

**M3 — Hybrid.** Fuse M1 and M2 runs (RRF k = 60 and tuned convex combination of normalised scores).

**M4 — Agreement-controlled strength.** λ(q) (RM3 original-query weight) and α(q) (dense Rocchio) set from a(q)
through a monotone map g fitted by cross-validation (isotonic or 2-parameter logistic), compared to fixed values.
The direction (more vs less expansion when agreement is high) is learned, not assumed.

**M5 (optional) — Reranking.** MiniLM-L-12 cross-encoder (as AgreRank) on top-100/200 with blend
S = γ(q)·CE + (1−γ(q))·Φ(first-stage); γ(q) from a(q) vs fixed γ = 0.5 vs CE only. **Every** baseline that is reranked
gets the same blending option, so gains are not an artefact of interpolation (AgreRank gap 2).

## 4. Baselines

| Group | System | Source |
|---|---|---|
| First stage | BM25 (Pyserini defaults; numbers checked against Pyserini 2CR), BGE-base dense | Pyserini |
| Classic PRF | BM25+RM3, BM25+Rocchio | Lavrenko & Croft 2001; Rocchio 1971 |
| Dense PRF | Dense Rocchio VPRF (top-k feedback) | Li et al. TOIS 2023 |
| Fusion | RRF(BM25, dense); tuned convex fusion | Cormack et al. 2009 |
| Hybrid PRF | Pre-/Post-/Both-PRF interpolation | Li et al. SIGIR 2022 |
| Cross-retriever PRF | BM25+RM3 with dense top-k feedback docs | Jedidi & Lin 2026 |
| Fused-list PRF | BM25+RM3 with RRF top-k feedback docs | Roitman ICTIR 2018 |
| Adaptive strength | Lv & Zhai adaptive coefficient; NQC / WIG / clarity as controller of λ(q) | Lv & Zhai 2009; Shtok et al.; Zhou & Croft |
| Base paper | AgreRank dense anchor expansion (+gating), with and without CE | Subedi & Shen 2026 |
| Upper bound | Per-query oracle λ(q) / α(q) chosen with qrels | — |

## 5. Data

- **Tuning:** TREC DL 2019 passage (43 queries) — all hyperparameters (τ, k, m, RM3 terms, mapping g) tuned here.
- **Test (in-domain):** TREC DL 2020 passage (54 queries).
- **Test (zero-shot):** BEIR — TREC-COVID, NFCorpus, SciFact, FiQA-2018, ArguAna, Touché-2020, SCIDOCS
  (+ DBPedia-entity if time). All via Pyserini prebuilt BM25 indexes; dense via prebuilt BGE indexes if available,
  otherwise encoded on Kaggle (small corpora).
- Not used: DL 2021/22 (MS MARCO v2, 138M passages — too large to encode); compare with published BM25 numbers only.

## 6. Evaluation

- nDCG@10 (primary), MAP@1000, MRR@10, Recall@100, Recall@1000 — ir_measures / trec_eval, unjudged = non-relevant.
- Paired t-test (and permutation test) vs the strongest baseline per collection, Holm–Bonferroni correction.
- Robustness index RI = (wins − losses)/|Q| vs BM25+RM3 and vs fixed-strength version; per-query win/loss plots.
- Feedback-set precision: fraction of feedback documents judged relevant (agreement set vs top-k vs fused top-k) —
  the direct mechanism check for RQ1, and a test of AgreRank's "97% in consensus region" claim on TREC qrels.
- RQ2: oracle-gap closed = (adaptive − fixed)/(oracle − fixed); correlation of a(q) with per-query AP / nDCG
  (compared with NQC, WIG).
- RQ3: breakdown by collection, query length, BM25–dense performance gap, vocabulary mismatch; explicit test of the
  Fusion Tax finding (sign of the agreement effect per collection).

## 7. Compute

BM25 + RM3: laptop CPU, minutes per collection. Dense: prebuilt indexes (MS MARCO v1 BGE index is tens of GB —
check disk) or Kaggle T4 encoding for BEIR corpora (~1–3 h total for the small ones). Cross-encoder (optional):
< 1 h on T4. No paid APIs.

## 8. Plan (phases, no fixed dates)

1. Setup & novelty re-check: Pyserini (Java 21), indexes, verify BM25/BM25+RM3/BGE numbers vs 2CR on DL19/20 and
   one BEIR set.
2. Baselines: all rows of §4 on DL19 (tuning) → DL20 + BEIR.
3. M1–M3: agreement-selected feedback; feedback-set precision analysis (RQ1).
4. M4: agreement score, mapping g, controller comparisons, oracle (RQ2).
5. Analysis across collections (RQ3), significance tests, robustness.
6. Optional M5 reranking; write-up, slides, manual update.

## 9. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Agreement-selected feedback ≈ fused top-k (no gain) | Feedback-precision analysis still answers RQ1; report as finding |
| Agreement signal does not transfer (Fusion Tax) | RQ3 is designed to characterise this; conditional result is reportable |
| Prebuilt dense indexes missing / too large | Encode small BEIR sets on Kaggle; use DL19/20 with prebuilt or subset |
| Pyserini/Java setup on Mac | Run everything on Kaggle CPU/GPU instead |
| Overfitting the mapping g | Tune on DL19 only; cross-validate; report zero-shot BEIR |
