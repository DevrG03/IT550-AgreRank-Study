# AgreRank (SIGIR 2026) — gap analysis from the full paper

Paper: Nischal Subedi, Cencheng Shen. "Consensus-Anchored Expansion for Noise-Resilient Re-ranking." SIGIR '26,
pp. 1688–1697, doi 10.1145/3805712.3809634. PDF: ~/Documents/3805712.3809634.pdf (read in full 2026-10-26).
Code: https://github.com/Nischal1011/agrerank-retrieval

Method: BM25 + text-embedding-3-large → percentile-normalised scores; consensus seeds (both > τ=0.8, ≤15, RRF top-10
fallback if <5); weighted-centroid query expansion (α=0.65), re-query ANN; geometric gating (β=0.5); MiniLM-L-12
cross-encoder on top M=200; final S = 0.5·CE + 0.5·Φ(S_stage3). Eval: TREC DL21 (53 q) / DL22 (76 q), MS MARCO v2,
k=1000; diagnostic corpus 1,249 passages / 100 queries (+10k distractors).

| # | Gap | Evidence in paper | Status |
|---|---|---|---|
| 1 | BM25 baseline ≈ half the standard value | Table 2: BM25 nDCG@10 .254/.132 with "Pyserini 0.19.0 … k1=0.9, b=0.4"; Pyserini 2CR msmarco-v2-passage BM25: .4458/.2692. §5.1 draws conclusions from it ("dilutes the strong dense signal with weak lexical scores"). Repo recomputes BM25 with rank_bm25 over the candidate pool. | Confirmed (paper + code) |
| 2 | Final-score interpolation only for AgreRank | Eq. 6: S_final = γ·CE + (1−γ)·Φ(S_stage3), γ=0.5; baselines "apply the cross-encoder directly". | Confirmed (paper) |
| 3 | Per-query claims inconsistent with means | Fig. 4: median per-query gain 69.8%, 57.9% of queries >50%, 5/76 degrade; mean gain vs RRF+CE ≈ +5.6% (Table 2) / +6.9% (k=500). | Not reconciled — reproduce |
| 4 | Paper vs code mismatch for dense retrieval | §4.5: FAISS HNSW over MS MARCO v2; repo dense-rescores BM25 top-k. | Needs checking |
| 5 | Missing baselines | Only BM25, Dense, RRF, +CE. No RM3, vector PRF/Rocchio w/o consensus, tuned convex/learned fusion (cited [13]), SPLADE, monoT5. | Confirmed |
| 6 | Key evidence on private toy corpus | Table 3 (97% consensus) on 145 relevant passages, own corpus; noise test injects "sports, finance, weather, and entertainment" distractors into an ML corpus (easy negatives). | Confirmed |
| 7 | Thin statistics | ‡ only on AgreRank nDCG@10, baseline unspecified, no correction; no tests for MAP/MRR; sensitivity analysis on DL22 = evaluation set. | Confirmed |
| 8 | "33M-parameter" claim excludes dense encoder | Table 8 compares parameter counts; text-embedding-3-large (proprietary) not counted. | Confirmed |
| 9 | Author-stated future work | "extend consensus filtering to learned sparse representations such as SPLADE, evaluate on broader heterogeneous benchmarks such as BEIR, explore learned combination weights, or study recall-oriented applications such as RAG pipelines." | Quote |

Proposed project: reproducibility & robustness study — correct Pyserini BM25, open encoders (BGE/E5), TREC DL19/20
(MS MARCO v1, prebuilt indexes) + BEIR; add RM3, dense Rocchio, tuned fusion, CE+interpolation for every baseline,
monoT5; verify consensus finding on TREC qrels; recompute per-query gains; near-topic distractor noise test;
nDCG@10, MRR@10, MAP, R@100/1000, paired tests with correction, robustness index.

## Paper vs released code (checked 2026-11-15, repo HEAD)

| # | Gap | Evidence | Status |
|---|---|---|---|
| 10 | Seed set in code is not the paper's consensus set | Code: top-15 of RRF + 0.5·[Φ_sp>0.8 ∧ Φ_de>0.8], unweighted mean; paper Eq. 2–3: strict set, w_d = Φ_sp·Φ_de | Confirmed (code) |
| 11 | Fallback never applied | `agrerank_fallback.py` counts queries with < 5 seeds but seed selection is unchanged | Confirmed (code) |
| 12 | No ANN re-query | Expanded vector rescores the BM25 top-1000 pool; paper §3.3 says it re-queries the ANN index for new candidates. With the pool fixed, recall@1000 cannot change | Confirmed (code) — strengthens gap 4 |
| 13 | CE fusion differs from Eq. 6 | CE scores min–max rescaled to the stage-3 score range, then 0.5/0.5; CE applied to 2×cross_encoder_k docs | Confirmed (code) |

## Released repo vs paper claims (checked 2026-11-18, repo HEAD pushed 2026-10-19; files read as data, not run)

| # | Gap | Evidence | Status |
|---|---|---|---|
| 14 | Fig. 4 per-query gains are vs RRF **without** CE | `src/reranker_eval/agrerank_per_query_analysis.py`: baseline run `run_b` = RRF(dense, rank_bm25) scores ("RRF_Base"), no cross-encoder; gain = mean/median of per-query relative % (baseline 0 → +100 %). Caption says "matches or exceeds RRF+CE". DL22 RRF .373 → AgreRank .627 = +68 % ≈ reported median 69.8 %. Consistent with our bound: vs RRF+CE (+.033 mean) the stated distribution would need the 5 degraded queries to lose ≈ .8 nDCG@10 each | Confirmed (code); caption/figure mismatch |
| 15 | Diagnostic set smaller than reported | `data/qset.json`: 41 queries (25 single-chunk, 16 multi-chunk), 57 relevant chunks, 16 papers; paper §4.1/Table 3: 100 queries (50/50), 145 relevant passages. Table 3 cannot be recomputed as published from the release | Confirmed (data) |
| 16 | Noise test distractors are synthetic templates | `src/noisy_corpus.py`: NOISE_TEMPLATES, e.g. "The weather forecast for {city} shows {condition} …", "{company} reported quarterly earnings …" — slot-filled sentences from unrelated domains, trivially separable from ML papers; not "realistic semantic drift" (§4.1, §5.4) | Confirmed (code) |
