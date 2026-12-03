# Research Log — Agreement-Aware Hybrid PRF

Literature search, novelty checks and base-paper selection. Experiment log: LAB_NOTEBOOK.md.

## Classical-IR gap search (2026-10-22)

Instructor feedback: project must centre on evaluable retrieval (nDCG, MRR, …). Four parallel literature
searches (query expansion/PRF; rank fusion/hybrid; lexical & learned-sparse; reranking & evaluation).
Venue status from camera-ready headers / Crossref DOIs. Top three re-verified by me against the PDFs
(DOI + verbatim quote + code repo HTTP 200).

| # | Gap source (venue, status) | Verbatim gap | Code |
|---|---|---|---|
| 1 | Jedidi & Lin, "Revisiting BM25 Feedback Models using HyDE", SIGIR 2026, doi 10.1145/3805712.3809889 (verified by me) | "An interesting area for future work would be to investigate how to adaptively reweight the α and β parameters for Rocchio using a scheme like that of MuGI." / "…how much further the gap can be reduced by developing feedback models which are better optimized for HyDE documents." | github.com/nourj98/hyde-feedback |
| 2 | Sharifymoghaddam, Ge, Lin, "Lighting the Way for BRIGHT", SIGIR 2026 repro, doi 10.1145/3805712.3808570 (verified by me) | "…optimal combination likely depends on query characteristics, domain, and retriever strength. Future work should investigate adaptive fusion strategies, hybrid dense–sparse–lexical systems, and query-dependent weighting schemes…" | castorini/pyserini (BRIGHT 2CR) |
| 3 | Chifu et al., "Uncovering the Limitations of QPP…", TOIS 44(6) 2026, doi 10.1145/3774427 (verified by me, arXiv v1 text) | "…QPP-driven selective query processing offers only marginal gains…"; "the meta-system does not outperform the best stand-alone system" | — |
| 3b | Abdallah et al., "Are LLM-Based Retrievers Worth Their Cost?", SIGIR 2026, doi 10.1145/3805712.3808566 (agent-verified) | "Raw retrieval scores are unreliable for confidence-based routing across all families." | DataScienceUIBK/LLM-Retrievers-Beyond-Relevance |
| 4 | Yu et al., "When LLM Judges Inflate Scores", SIGIR 2026, doi 10.1145/3805712.3809905 (agent-verified) | relies "only on TREC DL datasets"; "Extending beyond a single prompt is therefore essential…" | chutingyu/Exploring-Overrating |
| 5 | Polyakov, Scells, Eickhoff, "Understanding Wacky Weights", SIGIR 2026 repro, doi 10.1145/3805712.3808562 (agent-verified) | "future research could develop novel pruning techniques that selectively remove low-utility expansions…" | polgrisha/understanding-wacky-weights |

Also found (lower priority): Abe et al. SIGIR 2025 (LLM QE fails for unfamiliar/ambiguous queries; adaptive
QE module as future work); EviQE CIKM 2026; QueryGym repro SIGIR 2026; Balancing the Blend PVLDB 2026
(weakest-link in hybrid search); Exp4Fuse ACL Findings 2025; Otero et al. SIGIR 2025; Staudinger et al.
SIGIR 2026 (contamination). Unverified venues excluded: ThinkQE, Doc2Query++, difficulty-gated fusion
(CIKM claim only on arXiv), several fusion preprints.

Novelty risks to check before committing: #1 — Jedidi & Lin's own follow-up arXiv 2603.11008 (systematic
PRF study; scan full text for per-query weighting) and classic adaptive feedback (Lv & Zhai, CIKM 2009);
#2 — query-adaptive WRRF arXiv 2610.24341; #3 — Adaptive Re-Ranking arXiv 2606.25249.

Recommendation to user: #1 (adaptive Rocchio for HyDE) — syllabus fit (Rocchio/PRF), verified explicit
gap, public code, mostly CPU. Alternative: #3 (rerank-or-not gating). Awaiting user's choice.

### 2026-10-26: Jedidi & Lin taken by another student; gap analysis of Farzi & Dietz
Paper: Farzi & Dietz, "Learning to Rank with Multi-Criteria LLM-Judge Annotations", SIGIR 2026, pp. 324–335,
doi 10.1145/3805712.3809580 (Crossref-verified); full text https://www.cs.unh.edu/~dietz/papers/farzi2026learning.pdf
(read in full). Method: 4 criterion grades (Exactness, Coverage, Topicality, Contextual Fit; 0–3; prompts in
Table 1) from FLAN-T5-large / LLaMA-3-8B / LLaMA-3.3-70B + OrigScore → RankLips linear coordinate ascent
(MAP objective, binarized qrels, z-norm, 5-fold CV) reranking TREC DL19/20/23 submitted runs; +14–36% NDCG@20
(geometric mean gain ratio). Primary metric NDCG@20; MAP@20 in appendix.
Gaps identified:
1. No baselines beyond the original run: no single-grade LLM feature (UMBRELA-style), no cross-encoder feature,
   no classical L2R features — ablation only drops criteria.
2. Setup: "Documents without manual relevance labels are assigned a default value of −99 for all Multi-Criteria
   LLM-Judge features … evaluated with trec_eval, which restricts metric computation to documents with manual
   relevance judgments." → only judged docs graded/evaluated; realistic full-list setting untested.
3. "significantly improves" claimed; no statistical test found in the text.
4. Only NDCG@20/MAP@20; MS MARCO only; stated limitation: "The generalizability of our findings to more recent,
   LLM-heavy system landscapes remains an open question."
5. Cost not studied (4 prompts/pair; 0.24 s/pair on commercial endpoint); depth and single-prompt untested.
6. Only linear L2R on binarized labels; no LambdaMART / graded labels.
Proposed project: controlled, realistic re-evaluation of multi-criteria features vs single-grade, cross-encoder,
classical features; BM25 (+dense) first stage on DL19/20 (+2–3 BEIR graded sets); full-list vs judged-only
evaluation; nDCG@10/20, MRR@10, MAP, Recall; paired significance tests; cost per query. Novelty check pending.

### 2026-10-26: Novelty checks for agreement-based ideas (AgreRank as base)
Faculty: reproduction alone earns no marks; need an innovation. Two parallel novelty checks.
Idea A (sparse–dense agreement selects PRF feedback docs): PARTIALLY NOVEL, narrow. Prior: Lynam et al. CIKM 2004
and Clarke et al. IRJ 2009 (multi-system feedback-document swapping, CombMNZ +13%); Rabinovich et al. SIGIR 2014;
Roitman ICTIR 2018 (PRF from top-l fused list); Li et al. SIGIR 2022 (Pre-PRF: dense Rocchio on interpolated
BM25+dense list); Jedidi & Lin arXiv 2603.11008 (BM25 RM3 with Contriever feedback docs); AgreRank (dense-only
expansion, DL21/22 only); DESA arXiv 2608.15851 (LLM-generated, not consensus PRF). Open: strict-intersection
feedback set for BM25 RM3/Rocchio, compared against fused/single/cross-retriever top-k on DL19/20 + BEIR.
Idea B (agreement controls PRF strength and CE interpolation per query): PARTIALLY NOVEL. Prior: Aslam & Pavlu ECIR
2007 (multi-system JSD QPP); Diaz SIGIR 2007; Shtok/Kurland/Carmel 2010/TOIS 2016; Roitman ICTIR 2018 (fusion QPP);
"The Fusion Tax" arXiv 2610.30612 (sparse–dense Jaccard feature; router never beats static interpolation on held-out
corpus; sign flips on TREC-COVID) — main risk; Ma et al. 2610.24341 and DAT 2503.23013 (adaptive fusion, no
agreement feature); Lv & Zhai CIKM 2009 (adaptive feedback coefficient); Datta et al. ECIR 2024 (selective PRF);
Anand et al. 2404.02587 (QPP-weighted score interpolation). Open: unsupervised agreement as controller of PRF
strength + CE/first-stage weight.
Proposed combined project: "Agreement-Aware Hybrid Pseudo-Relevance Feedback" — RQ1 feedback-set selection by
agreement; RQ2 agreement-controlled feedback strength vs fixed / NQC / WIG / Lv–Zhai; RQ3 where it helps or hurts
(tests Fusion Tax negative transfer). Awaiting user go-ahead.

### 2026-11-18: Novelty + venue refresh for a paper on our AgreRank findings (web check, subagent; [V] = source read)
- Reproductions/critiques of AgreRank: **none found**. Semantic Scholar + Crossref: 0 citations [V]; repo 0 issues/forks.
  Closest: Zhang arXiv 2608.15851 "Dense Expands, Sparse Anchors" (does not cite AgreRank in abstract); Fusion Tax
  arXiv 2610.30612 (IEEE Access 14).
- Per finding: (1) size-matched agreement vs top-k feedback precision — no prior found (likely novel);
  (2) overlap predicts feedback precision — partial (Aslam & Pavlu 2007 query hardness; Chifu TOIS 2025);
  (3) agreement/QPP-set RM3 strength fails despite oracle headroom — partial/largely known (Lv & Zhai 2009, Chifu
  2025, Datta ECIR 2024 arXiv 2401.11198, Fusion Tax) → frame as confirmation with a new signal + headroom numbers;
  (4) per-query CE weight — partial (Wang/Zhuang/Zuccon ICTIR 2021, Askari IRJ 2024). Note: arXiv 2404.02587 is
  Anand et al. "Surprising Effectiveness of Rankers Trained on Expanded Queries", not a CE-interpolation paper;
  (5) CE-reranked feedback vs deeper CE at matched budget — no prior found (likely novel; Li et al. SIGIR 2022
  2205.05888 / 2205.00235 closest); (6) MiniLM CE hurts BGE on BEIR — known (Jacob et al. arXiv 2411.11767).
- Venue: **SIGIR 2027 Reproducibility track** — abstract 4 Feb 2027, paper 11 Feb 2027 (AoE), ≤ 9 pages + refs,
  ACM sigconf, double-anonymous [V: sigir2027.org/pages/submit-reproducibility.html]. ECIR 2027 repro (19 Oct 2026)
  passed. Fallbacks: SIGIR-AP 2027 (R&R), ECIR 2028 repro (~Oct 2027), TOIS.
- Paper reading (2026-11-18), new internal-consistency points: (a) Table 5 AgreRank without CE on DL22 = .536 <
  Dense alone .551 (Table 2) → by the paper's own numbers the gain appears only at the CE stage; (b) Fig. 4: with
  mean Δ +.033 vs RRF+CE (.594 → .627), "57.9% of queries gain > 50%" and "only 5 degrade" require the 5 degraded
  queries to lose ≈ .8 nDCG@10 each on average — contradicts the "mild failure" description (or Fig. 4 uses another
  baseline: RRF alone .373 → .627 = +68%, close to the reported 69.8% median); (c) diagnostic corpus (19 papers,
  preprocessed JSON) + qset.json (100 queries) are in the repo → Tables 3/4 can be re-tested (orig. used OpenAI
  embeddings; distractors via src/noisy_corpus.py).
