# SIGIR 2026 main track → base-paper funnel (2026-10-26)

Source list: https://sigir2026.org/en-AU/pages/program/accepted-papers (parsed into
`sigir2026_accepted_papers.json`). Tracks: 233 full papers (main track), 151 short, 131 industry,
61 reproducibility, 28 resource, 24 demo, 15 low-resource, 12 perspective, 12 doctoral.

Constraints used: individual student, ~3–4 weeks, laptop CPU + free Kaggle T4, no paid APIs;
classical/core IR evaluated with nDCG / MRR / MAP / Recall on standard test collections.

## Stage 1 — title screen (233 → 16)
Excluded: ~95 recommender systems, ~40 multimodal (image/video/screenshot), ~30 RAG/agent systems
needing large LLMs, ~10 user studies (eye-tracking, fNIRS), graph learning, CTR/ads.
Kept (text ranking, ranking models, evaluation): #30 stopping rules, #59 Farzi & Dietz, #70 epistemic
click model, #79 OPS, #82 formalized information needs, #106 equity vs equality, #109 ReformIR,
#111 PLAID-PRF, #116 AgreRank, #133 topic-specific classifiers, #137 logit inflation, #151 embedding
dimension, #155 two-tower ULTR identifiability, #159 hybrid pooling (RCL), #178 podcast variability,
#188 Think When Needed.

## Stage 2 — full-text reads (scores: gap significance / solvability / classical-IR fit, 1–5)

| Paper | Full text | Scores | Main gap | Blocker |
|---|---|---|---|---|
| AgreRank — Consensus-Anchored Expansion (Subedi, Shen) | repo only (paper behind ACM/OpenReview) | 5 / 5 / 5 | Repo's BM25 baseline 0.254/0.132 nDCG@10 (DL21/22) vs Pyserini 0.4458/0.2692 — BM25 recomputed with rank_bm25 on the candidate pool only (verified in code, line ~299); "dense" only re-scores the BM25 pool; no RM3 / tuned fusion / monoT5 baselines; noise test on toy corpus; no BEIR; paid OpenAI embeddings | Must confirm in the paper PDF |
| Topic-Specific Classifiers as Judges (Gienapp, Potthast, Yates, Scells, Yang) | arXiv 2510.04633 | 4 / 5 / 5 | No classical classifier (SVM/LR) or shared cross-topic judge baseline; binary labels only; only topics with many relevant docs; per-topic averaged correlations | Evaluation methodology, not a retrieval system |
| ReformIR — When More Reformulations Hurt (Venktesh, Rathee, Anand) | arXiv 2605.00560 | 4 / 4 / 5 | MS MARCO only (no BEIR); nDCG@10/MRR omitted; "bandit" is greedy (no UCB/Thompson); no seeds/variance; adaptive-reranking baselines cited but not run; future work: smaller LLMs (<0.5B) | Main reformulator is gpt-4o-mini (use Qwen 0.5–1.5B) |
| PLAID-PRF (Wang, MacAvaney, Macdonald) | arXiv 2607.18626 | 4 / 3 / 5 | Stated future work: per-query adaptive expansion hyperparameters; BEIR β tuned on test queries; no robustness analysis | ColBERT/PLAID tooling fragile on Kaggle |
| Farzi & Dietz — Multi-Criteria LLM-Judge L2R | author PDF | 4 / 4 / 4 | No single-grade / cross-encoder / classical-feature baselines; judged-docs-only setup; no significance tests; NDCG@20 only | — |
| Epistemic Position-Based Click Model (Ramirez Milian, Oosterhuis) | arXiv 2607.18712 | 4 / 4 / 4 | No ranking metric at all; no uncertainty baselines; no coverage check | No code; reimplementation |
| Think When Needed — reasoning routing (Guo et al.) | arXiv 2601.18146 | 4 / 3–4 / 4 | No TREC DL/BEIR; +0.002 nDCG on MS MARCO; no significance tests; no QPP-router baseline; admitted distribution-shift limitation | LLM inference time on T4 |
| Hybrid Pooling / RCL (Otero, Parapar) | arXiv 2602.08457 | 4 / 4 / 4 | Single human budget (k=3), one LLM, no label-noise test, no Kendall τ | Evaluation methodology |
| Formalized Information Needs (Keller et al.) | arXiv 2604.04140 | 3 / 4 / 4 | No ≤8B judges with constrained decoding; no system-ranking τ | Small models weak in its pre-study |
| Logit Inflation in ListMLE (Bhat, Sen) | abstract only | 3 / 4.5 / 4.5 | Only ListMLE; post-hoc calibration baselines unclear | No full text |
| Equity vs Equality (Tu et al.) | arXiv 2602.00495 | 3 / 5 / 2–3 | Synthetic labels; recommender data | Poor classical-IR fit |
| Scaling Embedding Dimension (Killingback et al.) | arXiv 2602.05062 | 3 / 4 / 3 | No nDCG on DL/BEIR; checkpoint chosen on eval sets | Analysis only |
| Stopping Rules (Fletcher, Stevenson) | arXiv 2606.07071 | 4 / 2.5 / 3 | BM25-only ranker (stated) | CLEF-IP / review data hard to get; author follow-up exists |
| Two-tower ULTR identifiability (Fris, Hager) | not found | 3 / 3 / 5 | — | No full text |
| OPS sorting network (Wang et al.) | not found | ? / 2 / 4 | — | No full text; code link 404 |
| Podcast variability (Mansour et al.) | author PDF | 3 / 1 / 3 | No significance tests | Spotify podcast dataset no longer distributed (reported, unverified) |

## Stage 3 — shortlist
1. **AgreRank** — corrected, open-model reproduction + missing baselines on DL19/20 + BEIR. Cheapest,
   purest retrieval; strongest gap. Condition: confirm the baseline issue in the paper PDF.
2. **ReformIR** — method extensions (BEIR, small LLMs, true exploration, adaptive-reranking baselines).
3. **Topic-Specific Classifiers as Judges** — best evaluation-methodology option.
Backups: PLAID-PRF (adaptive PRF), Farzi & Dietz.
