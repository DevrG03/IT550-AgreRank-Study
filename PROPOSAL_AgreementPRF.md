# Project Proposal — Agreement-Aware Hybrid Pseudo-Relevance Feedback

**Course:** IT550 Information Retrieval · **Instructor:** Prof. Sandip Modha
**Base paper:** N. Subedi and C. Shen, "Consensus-Anchored Expansion for Noise-Resilient Re-ranking" (AgreRank),
SIGIR 2026, pp. 1688–1697. https://doi.org/10.1145/3805712.3809634

---

## 1. The problem in one paragraph

Search engines often improve a query by **pseudo-relevance feedback (PRF)**: they assume the top few results are
relevant, take useful words from them, and search again with a longer query (e.g. RM3, Rocchio). This works on
average but is fragile — if the top results contain wrong documents, the expanded query drifts away from what the
user wanted. Modern systems run two kinds of retrievers side by side: **keyword search (BM25)** and **embedding
search (dense retrieval)**. They make different kinds of mistakes, so a document that *both* rank highly is much more
likely to be relevant. Our project uses this agreement to make feedback safer: agreement decides **which documents
are used for feedback** and **how strongly to expand** each query.

## 2. The gap

The base paper (AgreRank, SIGIR 2026) shows that documents ranked highly by both BM25 and dense retrieval make good
"anchors". But:

1. It uses the anchors **only to expand the embedding query** — never the BM25 keyword query.
2. It uses **one fixed setting for every query** (expansion weight α = 0.65, reranker blend γ = 0.5).
3. It is evaluated **only on TREC DL 2021/2022** and a small private corpus. Its stated future work:
   *"Future work could extend consensus filtering to learned sparse representations such as SPLADE, evaluate on
   broader heterogeneous benchmarks such as BEIR, explore learned combination weights, or study recall-oriented
   applications such as RAG pipelines."*
4. Its comparison is incomplete: its BM25 baseline (nDCG@10 .254 / .132 on DL21/22) is about half the standard
   Pyserini value for the same configuration (.4458 / .2692), and classic feedback baselines (RM3, Rocchio) are absent.

Related work has used feedback documents from several systems or fused lists (Lynam et al. 2004; Clarke et al. 2009;
Roitman 2018; Li et al. 2022), and inter-system agreement to predict query difficulty (Aslam & Pavlu 2007). A recent
preprint ("The Fusion Tax", 2026) found that a sparse–dense overlap feature did not transfer across collections when
used to decide whether to fuse results. **No work we found uses the strict sparse–dense agreement set as the feedback
set for BM25 expansion, or uses the amount of agreement to set feedback strength per query.**

## 3. Research questions

- **RQ1 — Which documents to learn from?** Does choosing feedback documents by sparse–dense agreement give better
  expansion (BM25 RM3/Rocchio and dense Rocchio) than the usual choices: one retriever's top-k, a fused top-k, or
  dense results fed to BM25?
- **RQ2 — How much to expand?** Does the level of agreement for a query, used to set feedback strength (and the
  reranker blend), beat fixed settings and standard query-difficulty predictors used the same way?
- **RQ3 — Where does it work?** On which collections and query types does agreement help or hurt, and why?

## 4. Method (plain summary)

1. Retrieve with BM25 and with a dense model (BGE-base) for every query.
2. **Agreement set:** documents in the top-k of both lists (with a fallback when too few agree).
3. **Feedback:** expand the BM25 query (RM3 / Rocchio) and the dense query (Rocchio) using only the agreement set.
4. **Adaptive strength:** measure agreement between the two lists (overlap / rank-biased overlap) and map it to the
   feedback weight per query, learned with cross-validation.
5. Combine the expanded runs; optionally rerank with a small cross-encoder.

## 5. Evaluation

- **Collections:** TREC Deep Learning 2019 and 2020 (MS MARCO passages, human graded judgements) and 6–8 BEIR
  collections (e.g. TREC-COVID, NFCorpus, SciFact, FiQA, ArguAna, Touché-2020, SCIDOCS).
- **Metrics:** nDCG@10, MAP, MRR@10, Recall@100/1000; feedback-set precision against human judgements;
  wins/losses per query.
- **Statistics:** paired significance tests with multiple-comparison correction.
- **Baselines (about ten):** BM25, BM25+RM3, dense Rocchio PRF, RRF fusion, Li et al. 2022 interpolated PRF,
  BM25+RM3 with dense feedback documents (Jedidi & Lin 2026), fused-list feedback (Roitman 2018), Lv & Zhai 2009
  adaptive feedback, standard difficulty predictors (NQC, WIG) as controllers, and AgreRank's own expansion.

## 6. Feasibility

All components are open source (Pyserini, sentence-transformers). BM25 and feedback run on a laptop CPU; dense
retrieval uses Pyserini's prebuilt indexes or encodes the small BEIR collections on a free Kaggle T4 GPU in a few
hours. No paid services are needed.

## 7. Expected contribution

A new, training-free feedback method for hybrid search; a controlled answer to *whether agreement-based selection
and strength control help, and on which collections*; and an independent, open-model evaluation of the AgreRank idea
on benchmarks it was not tested on. A conditional result ("helps under vocabulary mismatch, not elsewhere") is still a
useful finding.

## References

1. Subedi, Shen. Consensus-Anchored Expansion for Noise-Resilient Re-ranking. SIGIR 2026.
2. Lavrenko, Croft. Relevance-Based Language Models. SIGIR 2001. (RM3 family)
3. Rocchio. Relevance Feedback in Information Retrieval. 1971.
4. Lynam, Buckley, Clarke, Cormack. A Multi-System Analysis of Document and Term Selection for Blind Feedback. CIKM 2004.
5. Clarke, Cormack, Lynam, Buckley, Harman. Swapping Documents and Terms. Information Retrieval Journal, 2009.
6. Roitman. Utilizing Pseudo-Relevance Feedback in Fusion-based Retrieval. ICTIR 2018.
7. Li, Wang, Zhuang, Mourad, Ma, Lin, Zuccon. To Interpolate or not to Interpolate: PRF, Dense and Sparse Retrievers. SIGIR 2022.
8. Li et al. Pseudo Relevance Feedback with Deep Language Models and Dense Retrievers: Successes and Pitfalls. TOIS 2023.
9. Jedidi, Lin. A Systematic Study of Pseudo-Relevance Feedback with LLMs. arXiv 2603.11008, 2026.
10. Aslam, Pavlu. Query Hardness Estimation Using Jensen-Shannon Divergence Among Multiple Scoring Functions. ECIR 2007.
11. Lv, Zhai. Adaptive Relevance Feedback in Information Retrieval. CIKM 2009.
12. Shtok, Kurland, Carmel, et al. Predicting Query Performance by Query-Drift Estimation (NQC). TOIS 2012.
13. Chauhan, Agarwal. The Fusion Tax. arXiv 2610.30612, 2026.
14. Cormack, Clarke, Buettcher. Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. SIGIR 2009.
15. Thakur et al. BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models. NeurIPS 2021.
16. Craswell et al. Overview of the TREC 2019 / 2020 Deep Learning Tracks.
17. Lin et al. Pyserini: A Python Toolkit for Reproducible IR Research. SIGIR 2021.
