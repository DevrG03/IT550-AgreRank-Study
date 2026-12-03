# Does Agreement Between Search Engines Help?

IT550 Information Retrieval course project (DAU, instructor Prof. Sandip Modha), by Devrajsinh Gohil and Kathan Shah.

**Report:** [`report/report.pdf`](report/report.pdf)

**Base paper:** N. Subedi and C. Shen, *Consensus-Anchored Expansion for Noise-Resilient Re-ranking* (AgreRank),
SIGIR 2026. https://doi.org/10.1145/3805712.3809634

## What this project does

1. **Reproduces AgreRank** with open components on TREC DL 2019–2022 and seven BEIR collections (11 collections), with
   nDCG@10, MRR@10, Recall and MAP and paired t-tests with Holm correction. The effectiveness level is reachable, but
   the gain over a fair baseline is not: it disappears when BM25 runs at its standard strength and the baselines get
   the same score blend (0 of 21 encoder–topic pools significant).
2. **Tests our proposed extension**, which uses BM25–dense agreement as a pseudo-relevance-feedback signal (which
   documents to feed back, how strongly, for both BM25/RM3 and dense/Rocchio). Agreement predicts query difficulty
   (Kendall τ 0.27, better than NQC) but none of four designs improves rankings. We also study modern rerankers,
   approximate FAISS indexes and a fast/slow LLM cascade (RankZephyr).
3. **Adds a new method: label-free per-collection calibration.** An LLM (Qwen2.5-7B-Instruct) writes synthetic
   queries for each corpus. The reranker, rerank depth and fusion weight are chosen on these queries, with no
   relevance labels.

| Mean over 8 test collections | nDCG@10 | MRR@10 |
|---|---|---|
| Dense retrieval (BGE-base) | 0.513 | 0.608 |
| One configuration tuned on DL19 with labels | 0.498 | 0.601 |
| **Ours: selected on synthetic queries, no labels** | **0.565** | **0.670** |
| Oracle: best configuration per collection with test labels (upper bound) | 0.569 | 0.673 |

## Repository layout

| Path | Contents |
|---|---|
| `src/agreprf/` | Library: `agrerank.py` (AgreRank, paper and released-code variants), `rm3.py` (RM3 with arbitrary feedback docs), `ceprf.py` (cross-encoder-verified feedback), `densesearch.py` (exact FAISS search, BGE encoding), `ann.py` (HNSW/IVF/PQ indexes), `calib.py` (per-collection calibration) |
| `tests/` | Unit tests (`pytest`, 51 tests) |
| `scripts/` | One script per experiment phase; each writes its tables to `results/` |
| `kaggle/` | GPU notebooks (encoders, rerankers, RankZephyr, synthetic-query generation) and their Kaggle kernel metadata |
| `results/` | All result tables (Markdown + JSON, including per-query scores) |
| `report/` | Course report (LaTeX source, figures, PDF) |
| `PROPOSAL_AgreementPRF.md`, `PROJECT_SCOPE_AgreementPRF.md` | Approved proposal and scope |
| `LAB_NOTEBOOK.md` | Dated record of every experiment, decision and failure |

Report section → result files: reproduction `results/phase1c_*`, `phase1e_summary.md`, `phase3_diag_*`;
agreement as feedback `phase2a_*`, `phase2b_m4.md`, `phase2c_*`, `phase2d_ceprf.md`; rerankers, ANN, cascade
`phase3a_rerankers.md`, `phase3c_cascade.md`, `phase4_ann.md`; calibration `phase5_calib.md`, `phase5_metrics.md`.

## Setup

Python 3.12 and a JDK (Pyserini 2.4 needs Java; we used Temurin 25).

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt      # exact versions we used: requirements.lock
# edit JAVA_HOME in scripts/env.sh if needed, then:
source scripts/env.sh
python -m pytest -q tests
```

## Reproducing the experiments

Laptop-side experiments (BM25, RM3, exact FAISS search, evaluation) run from `scripts/`. Each phase script states its
command in its docstring, for example:

```bash
source scripts/env.sh
python scripts/phase1b_reference.py           # BM25 / RM3 / BGE vs Pyserini reference runs
python scripts/phase2a_feedback_precision.py  # RQ1: size-matched feedback precision
python scripts/phase5_eval.py runs/kaggle_5/phase5   # calibration results → results/phase5_calib.md
python scripts/phase5_metrics.py runs/kaggle_5/phase5
```

GPU work runs on Kaggle (2× T4). For each phase, `scripts/phaseX_prepare_kaggle.py` builds the input dataset and
`kaggle/phaseX_*.py` is the notebook (converted to `.ipynb` with `scripts/py2ipynb.py`). Every notebook has a
`DRY_RUN` switch for a small test run first. Datasets, indexes and run files are not in the repository because of
their size (about 10 GB). Pyserini downloads the indexes and topics automatically, and the Kaggle notebooks write the
run files that the evaluation scripts read.
