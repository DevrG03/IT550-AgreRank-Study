# TODO — Agreement-Aware Hybrid PRF (active project, adopted 2026-10-26)

Scope: PROJECT_SCOPE_AgreementPRF.md · Proposal: PROPOSAL_AgreementPRF.md · Evidence: RESEARCH_LOG.md

- [ ] **Course submission (deadline 3 Dec 2026)**: pushed to https://github.com/DevrG03/IT550-AgreRank-Study (PRIVATE, 2026-12-03); still open: team names/IDs on the title page, make public or add the professor as collaborator, submit link + PDF
- [x] Pivot after faculty feedback (classical IR, evaluable, must innovate) — SIGIR 2026 funnel (233 → 16 → 3),
      AgreRank gap analysis, novelty checks for ideas A and B
- [x] Write proposal + scope
- [x] Send proposal to instructor (user) — approved 2026-11-15
- [x] Phase 1 plan written (PHASE1_PLAN.md): paper-vs-code diff, data sizes, Mac vs Kaggle split
- [x] Free disk: 14 → 40 GB free (2026-11-15; caches, old venvs, recordings, Claude VM bundle)
- [x] 1A env: Python 3.12 venv, pyserini 2.4.0, JDK 25, faiss, torch (MPS) — see LAB_NOTEBOOK
- [x] 1B reference checks vs 2CR — all Mac runs exact (BM25, RM3, BEIR BM25 + BGE); MS MARCO BGE → Kaggle 1D
- [x] 1C pool-mode AgreRank — DL19/20 (+CE) and 7 BEIR sets (no CE) done; summary in LAB_NOTEBOOK
- [x] 1C+ CE on BEIR — all 7 sets (FiQA/SciDocs/ArguAna logits from Kaggle); V7 holds everywhere
- [x] V6 sweeps (τ, α, β, seeds) + ablation on DL19 + DL20 (results/phase1c_sweep_*.json): insensitive; no component significant
- [x] 1D Kaggle done (results/phase1d_full.json): full-corpus BGE dense DL19/20 (25.2 GB index), paper-variant ANN re-query, CE on BEIR
- [x] 1E (Kaggle): 5 encoders × DL19–22 pool mode + DL22 @500 vs paper Table 6c — done 2026-11-17 (results/phase1e_summary.md)
- [ ] 1E optional: DBPedia (BEIR) — not run
- [x] Validation table V1–V8 → research/PHASE1_VALIDATION.md
- [x] Phase 1 slides → pitch/phase1_presentation.{html,pdf} (fill team names on cover)
- [x] Phase 2a feasibility (results/phase2a_*): agreement does NOT select better feedback docs (size-matched); overlap@20 IS the best per-query feedback-quality predictor (mean Kendall .27 vs NQC .15)
- [x] Decided with user (2026-11-17): focus M4; M1–M3 negative result
- [x] Phase 2b: RM3 reference impl (exact 2CR) + λ grid on 9 collections; M4 = negative (results/phase2b_m4.md)
- [x] Phase 2c ideas 1+2 (AgreRank final stage): per-query γ negative; DL19-tuned fusion +.02–.03 on DL20–22 for AgreRank but equally for Dense+CE (results/phase2c_*.md)
- [x] Decide with user: idea 3 (CE-verified seeds + full-corpus re-query) vs write-up → user chose idea 3 (2026-11-18)
- [x] Phase 2d (idea 3): Kaggle `agreprf-phase2d-ceprf` dry run → full run → `scripts/phase2d_eval.py` → negative (2026-11-18)
- [x] Base paper fixed: AgreRank (Subedi & Shen, SIGIR 2026). Goal (user, 2026-11-18): keep experimenting/researching
      to get the best results; paper for SIGIR 2027 reproducibility track (abstract 4 Feb, paper 11 Feb 2027)
- [x] Phase 3a (Kaggle `agreprf-phase3-rerankers`, done 2026-11-20): bge-reranker-v2-m3, Qwen3-Reranker-0.6B/4B, Laya (zero-shot) on
      the pools → `scripts/phase3_eval.py` (is AgreRank's effect a weak-reranker artefact?)
- [x] Phase 3b/3c (2026-11-24): RankZephyr on top-20 = best pipeline (DL22 .638 > paper .627); cascade predictors ≈ random
- [x] Phase 3b2 (2026-11-25): RankZephyr on FiQA/SciDocs/ArguAna — no gain / −.009 / −.121 (ArguAna); 10-coll mean .572→.580; cascade still ≈ random; paper tab:s2 updated
- [x] Paper expansion (2026-11-25): related work, 5 new tables, cascade figure, threats to validity → 7 pp
- [x] Proofread pass + fixes (2026-11-25); Phase 2d ArguAna self-hit bug fixed; tool citations added (web-verified); abstract 338→262 words
- [x] Phase 4 (2026-11-27): approximate FAISS indexes — no effectiveness gain anywhere; HNSW/IVF-SQ8/PQ+refine match exact at 4–60× less memory; TREC-COVID full-corpus Agre+CE > blend (+.042, p .0003). In paper: Generalizability ¶ + Table tab:ann (2026-11-27)
- [x] Re-test paper Tables 3/4 on the released 41-query diagnostic set (gaps 14–16) — not reproduced as claimed
- [x] Bottleneck review of Phases 1–4 (2026-11-28, LAB_NOTEBOOK): expansion gains track seed precision (ρ .59, n 9)
- [x] Phase 5: label-free per-collection calibration on synthetic queries — done 2026-11-28 (results/phase5_calib.md):
      syn-hard .565 vs DL19-tuned fixed .498, dense .513, oracle .569; ≈ strong fixed Qwen γ.7 (.560, hindsight choice)
- [ ] Phase 5 robustness: bootstrap over synthetic queries (selection stability), second generation seed, N_SYN 50/100
- [ ] Phase 5b (if 5 works): same calibration for "escalate to RankZephyr or not" and "expand or not" per collection
- [ ] Novelty check for Phase 5 (synthetic-query model selection: Khramtsova et al. SIGIR 2023/2024 and follow-ups)
- [ ] Write-up: SIGIR 2027 repro paper (LaTeX, local) + course report + updated slides
- [ ] Phase 2: all baselines (scope §4), tuned on DL19
- [ ] Phase 3: M1–M3 agreement-selected feedback + feedback-set precision (RQ1)
- [ ] Phase 4: M4 agreement-controlled strength, controllers (NQC/WIG/Lv–Zhai), oracle (RQ2)
- [ ] Phase 5: cross-collection analysis, significance, robustness (RQ3)
- [ ] Phase 6 (optional): M5 reranking with blending for all systems; write-up, slides, manual
