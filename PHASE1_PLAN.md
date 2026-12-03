# Phase 1 Plan — Setup, AgreRank re-implementation and validation

Status: planned 2026-11-15 (instructor approved the project). Parent scope: PROJECT_SCOPE_AgreementPRF.md §8 phase 1.

## 1. Goal

Before building our method, (a) get a correct, standard pipeline (BM25, RM3, BGE, RRF, cross-encoder) whose numbers
match published references, and (b) re-implement AgreRank and check its main claims on open models and standard
collections. Everything built here is reused as the baselines of Phases 2–5.

## 2. What the paper says vs. what the code does (read 2026-11-15)

Paper: §3 Eq. 1–6, Table 1. Code: github.com/Nischal1011/agrerank-retrieval, `src/reranker_eval/agre_rank_with_baselines.py`
and `agrerank_fallback.py`.

| Step | Paper | Code |
|---|---|---|
| Candidate pool | BM25 (Pyserini) + dense ANN (FAISS HNSW over MS MARCO v2), k = 1000 | Pyserini BM25 top-1000 only; the dense model just rescores that pool |
| BM25 score | Pyserini BM25 (k1 = 0.9, b = 0.4) | `rank_bm25.BM25Okapi` recomputed on the 1000-doc pool (explains .254/.132) |
| Seeds | Docs with Φ_sp > 0.8 AND Φ_de > 0.8, ≤ 15; RRF top-10 if < 5 | Top-15 of (RRF + 0.5·[both > 0.8]); fallback is only counted, never applied |
| Centroid | Weighted by w_d = Φ_sp·Φ_de | Unweighted mean |
| Re-query | Expanded vector re-queries the ANN index (new documents) | Expanded vector rescores the same pool (no new documents) |
| Gating | G = 0.5 + 0.5·max(0, cos) | Same |
| CE | Top M = 200; S = 0.5·CE + 0.5·Φ(S3) | Top 2×cross_encoder_k; CE min–max rescaled to S3 range, then 0.5/0.5 |
| Baselines + CE | "apply the cross-encoder directly" | CE top-k placed above everything else (pure CE order) |

So we implement **two variants**: `agrerank-paper` (as written) and `agrerank-code` (as released) and report both.

## 3. Data — sizes and where each piece runs

Sizes from Pyserini's prebuilt-index catalog (castorini/prebuilt-indexes @ c6592d6), compressed download size.

| Item | Download | Needed for | Where |
|---|---|---|---|
| `msmarco-v1-passage` BM25 index (stores text) | 2.17 GB | DL19/20 BM25, RM3, passage text for pool encoding / CE | **Mac** |
| BEIR BM25 flat: trec-covid .23, nfcorpus .01, scifact .01, fiqa .06, arguana .01, scidocs .19, touche .75 | 1.27 GB total | BEIR BM25 / RM3 | **Mac** |
| BEIR BGE-base flat (same 7 sets): .53 + .01 + .02 + .18 + .03 + .08 + 1.20 | 2.05 GB total | BEIR dense, dense PRF (no encoding needed) | **Mac** |
| Models: bge-base-en-v1.5 (0.44 GB), ms-marco-MiniLM-L-12-v2 CE (0.13 GB), bge-large-en-v1.5 (1.34 GB, only for §5 V6) | ~1.9 GB | encoding, reranking | Mac + Kaggle |
| `msmarco-v1-passage.bge-base-en-v1.5` FAISS flat (or Lucene HNSW 26.0 GB) | **25.2 GB** | DL19/20 full-corpus dense retrieval + ANN re-query (paper variant) | **Kaggle** |
| DBPedia-entity BM25 (2.09 GB) + BGE flat (14.6 GB) | 16.7 GB | optional 8th BEIR set | Kaggle or skip |
| `msmarco-v2-passage` BM25 index (38.8 GB; slim 8.2 GB without text) | 8–39 GB | DL21/22 = the paper's own setting | Kaggle, stretch only |

Not feasible at all with free compute: full-corpus dense on MS MARCO v2 (138M passages to encode; days on a T4) and
text-embedding-3-large (paid API). The paper's own Table 6c gives open-model targets (BGE-large on DL22, k = 500:
RRF+CE .505, AgreRank .579), which the pool-mode run in V6 can compare against.

### This MacBook (M1, 8 GB RAM, 15 GB free disk)

- Mac work needs ≈ 13 GB peak (Python env ~2.5, MS MARCO v1 index ~5 extracted, BEIR ~3.5, models ~2, runs < 1).
  **With 15 GB free this is too tight — free up to ≥ 30 GB, or set `PYSERINI_CACHE` / `HF_HOME` to an external drive.**
- 8 GB RAM is fine for Lucene BM25, BGE-base encoding on MPS, and the small BEIR flat indexes; it is **not** enough
  for the 25 GB MS MARCO v1 dense index (flat FAISS needs it in RAM).
- Java: have 17, Pyserini needs **21** (`brew install openjdk@21`). Python: system is 3.14; use a **3.11 venv**
  (Pyserini / faiss wheels).

### Kaggle (free T4/P100, ~30 GB RAM — check `free -h` and `df -h` in the first cell)

Used for: full-corpus BGE dense on DL19/20, the paper variant's ANN re-query, cross-encoder over BEIR (~3.8k queries
× 200 pairs is hours on the M1, minutes on a T4), optional DBPedia, optional DL22. Per our convention, notebooks ship
with a `DRY_RUN` switch, static checks and unit-tested helpers instead of CPU dry runs.

## 4. Steps

**1A — Environment (Mac).** Java 21, Python 3.11 venv, `pyserini`, `faiss-cpu`, `sentence-transformers`,
`ir_measures`, `ir_datasets`. Move caches if disk is short. Repo layout: `src/` (retrieval, prf, agreement, agrerank,
eval), `scripts/`, `runs/`, `results/`, `tests/`, `kaggle/`.

**1B — Reference checks (Mac).** Must match published Pyserini 2CR values (to ~±0.002) before going on:
- BM25 (k1 0.9, b 0.4) DL19 / DL20 — nDCG@10 ≈ .5058 / .4796 (confirm on the 2CR page);
- BM25+RM3 (fb 10/10, λ 0.5) DL19 / DL20 — ≈ .5216 / .4896;
- BM25 flat + BGE-base flat on the 7 BEIR sets — vs 2CR BEIR table.

**1C — Pool-mode re-implementation (Mac).** For DL19/20: BM25 top-1000, encode the ~97k pool passages with BGE-base
on MPS (estimate 15–30 min), cache vectors. For BEIR: take dense vectors from the prebuilt flat indexes. Run BM25,
Dense (pool), RRF, ±CE, `agrerank-code`, and `agrerank-paper` restricted to the pool. CE only on DL19/20 on the Mac.

**1D — Full-corpus runs (Kaggle).** BGE-base FAISS dense retrieval on DL19/20 (k = 1000); RRF over BM25 + dense
lists; `agrerank-paper` with true ANN re-query; all CE runs for BEIR. Return run files only (small).

**1E — Stretch (Kaggle).** DL22 pool-mode with BGE-large to compare with Table 6c; DBPedia.

## 5. Validation checklist (what "the paper holds up" means)

| # | Claim / check | Test |
|---|---|---|
| V1 | Our baselines are correct | 1B matches 2CR |
| V2 | The .254/.132 BM25 is an artefact | `rank_bm25` on the pool vs Pyserini BM25 on the same queries (DL19/20; DL22 if 1E runs) |
| V3 | AgreRank > RRF+CE and Dense+CE by 3–6% nDCG@10 | Both variants, DL19/20 + BEIR, paired t-test + Holm |
| V4 | "Consensus region holds 97% of relevant passages" (Table 3, toy corpus) | Same 2×2 table on TREC/BEIR qrels within the pool |
| V5 | Fallback rare (~10% of queries) | Count queries with < 5 consensus seeds |
| V6 | Insensitive to τ ∈ [.7,.9], α ∈ [.5,.8], β ∈ [.4,.6]; ablation (seeding → expansion → gating → CE) | Sweeps on DL19 (tuning set), report DL20 |
| V7 | Gain is not just CE interpolation (our gap 2) | Give RRF+CE and Dense+CE the same 0.5 blend |
| V8 | Paper vs code variant difference | Both variants side by side |

Deliverable of Phase 1: a results table (V1–V8) and a short write-up in LAB_NOTEBOOK.md; this also forms the
"reproduction" section of the final report.
