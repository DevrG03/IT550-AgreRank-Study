# Lab Notebook — Agreement-Aware Hybrid PRF

Running log of decisions, experiments and results, kept as they happen for the paper. Newest entries at the bottom;
each entry dated. Literature and novelty trail: RESEARCH_LOG.md.

---

## 2026-10-22 — Instructor feedback
The course project must centre on retrieval that can be evaluated with standard metrics (nDCG, MRR, MAP, Recall)
and must contribute something new (reproduction alone does not count). This started the search for a new base paper.

### 2026-10-22 (cont.) — Classical-IR gap search done
See RESEARCH_LOG.md Part H for the five shortlisted 2025–26 gaps, verification status and novelty risks.
Recommended: adaptive Rocchio α/β for HyDE feedback (Jedidi & Lin, SIGIR 2026). Awaiting user's choice.

### 2026-10-23 — Option 1 scoped against Jedidi & Lin (SIGIR 2026), read in full
Their setup (from the camera-ready): HyDE with N=8 samples (≤512 tokens), Qwen2.5-7B / Qwen3-14B /
gpt-oss-20b; feedback terms k=128 (df<10% filter, Anserini procedure); **Rocchio fixed α=1, β=0.75; RM3
λ=0.5 (defaults, never tuned)**; **metric: Recall@20 only**; 14 datasets (DL19–23, 9 BEIR). Section 5 varies
#terms and #docs only. HyDE+Rocchio best overall (avg R@20 34.0–34.7 vs BM25 28.8, BGE 42.0 on BEIR).
Proposed additions: (1) per-query β from sample-agreement among HyDE docs, QPP, or MuGI-style length;
(2) global/per-dataset α/β sweep + per-query oracle upper bound; (3) nDCG@10, MRR@10, MAP, R@100/1000;
(4) per-query win/loss, significance tests, robustness index. Novelty checks pending: arXiv 2603.11008,
Lv & Zhai CIKM 2009 (adaptive feedback coefficient). Awaiting user go-ahead.

### 2026-10-26 — New base paper candidate: Farzi & Dietz (SIGIR 2026)
Jedidi & Lin was taken by another student. Read Farzi & Dietz in full; gaps logged in RESEARCH_LOG.md Part H (cont.).
Awaiting user go-ahead for novelty check + scope.

### 2026-10-26 (cont.) — SIGIR 2026 main-track funnel
233 full papers → 16 by title → 15 deep-read by 4 parallel agents (+ Farzi & Dietz read earlier) → shortlist
AgreRank / ReformIR / Topic-Specific Classifiers. Verified myself: AgreRank repo reports BM25 nDCG@10
0.254/0.132 (DL21/22) vs Pyserini 2CR 0.4458/0.2692; repo recomputes BM25 with rank_bm25 over the candidate pool
(agre_rank_with_baselines.py ~L299). Paper PDF not yet checked. Full table: research/SIGIR2026_FUNNEL.md.

### 2026-10-26 (cont. 2) — AgreRank PDF read (user-supplied)
BM25 baseline gap confirmed in paper Table 2 (.254/.132 vs Pyserini .4458/.2692). New gaps: CE+first-stage
interpolation (γ=0.5) only for AgreRank; Fig. 4 per-query median +69.8% inconsistent with ~+5.6% mean; paper (HNSW
over v2) vs code (rescoring BM25 pool) mismatch; missing RM3/PRF/tuned-fusion/monoT5 baselines; toy-corpus evidence;
thin statistics; 33M claim excludes the dense encoder. Details: research/AGRERANK_GAPS.md.

### 2026-10-26 (cont. 3) — New project adopted: Agreement-Aware Hybrid PRF
User approved. Wrote PROPOSAL_AgreementPRF.md (faculty) and PROJECT_SCOPE_AgreementPRF.md (methods M1–M5,
baselines, data split DL19 tune / DL20 + BEIR test, metrics, risks). TODO.md restructured.

### 2026-10-26 (cont. 4) — One-page pitch PDF
pitch/Pitch_When_Two_Search_Engines_Agree.pdf (source pitch/pitch.html): plain-language, no-jargon pitch for the
professor — problem, idea (3-step flow), why new, data, metrics table, feasibility.

### 2026-10-26 (cont. 5) — Author follow-up check (AgreRank authors)
arXiv: Nischal Subedi — 1 paper (GCN diagnostic study, Dec 2025), nothing on retrieval; AgreRank itself not on
arXiv. Cencheng Shen — graph encoder embedding / statistics (latest Dec 2025), nothing on retrieval/PRF.
GitHub Nischal1011: only agrerank-retrieval (last updated 2026-04-15) is IR; later repos are ODE/PINN/GNN/housing.
Web searches for AgreRank / 'Consensus-Anchored Expansion' follow-ups: none. Caveat: unpublished / under-review
work is invisible to us.

### 2026-10-30 — Old project removed
All files of the earlier project (generative-retrieval document IDs) deleted at the user's request; this notebook,
RESEARCH_LOG.md and TODO.md now cover only the current project.

### 2026-11-15 — Project approved; Phase 1 planned
Instructor approved the proposal. Re-read the AgreRank paper and its released code; wrote PHASE1_PLAN.md.
Key findings from the code (`agre_rank_with_baselines.py`, `agrerank_fallback.py`): candidate pool is Pyserini BM25
top-1000 only; the dense encoder rescores that pool (no ANN search); BM25 scores are recomputed with rank_bm25 on the
pool; seeds = top-15 of RRF + 0.5·[both percentiles > 0.8] with an unweighted mean (paper: strict consensus set,
w_d-weighted, RRF fallback); the fallback is only counted, never applied; the expanded query rescores the same pool
(paper: re-queries the ANN index). We will implement both a paper variant and a code variant.
Data sizes (Pyserini catalog, compressed): msmarco-v1-passage BM25 2.17 GB; 7 BEIR BM25 1.27 GB + BGE flat 2.05 GB;
MS MARCO v1 BGE-base FAISS 25.2 GB; msmarco-v2-passage BM25 38.8 GB (slim 8.2); v1 text-embedding-3-large FAISS 87.7 GB.
Machine: M1, 8 GB RAM, 15 GB free disk, Java 17, Python 3.14. Decision: BM25/RM3/BEIR/pool-mode work on the Mac
(after freeing disk); full-corpus MS MARCO dense, BEIR cross-encoder and any DL22 replication on Kaggle.

### 2026-11-15 (cont.) — Phase 1A environment
- Disk freed 14 → 43 GB (dev caches, old venvs, recordings, Claude VM bundle, Spotify/Brave caches; user-approved).
- **Decision: Python 3.11 venv (`.venv`, via uv) instead of system 3.14** — Pyserini/faiss wheels.
- **Decision: JDK 25 (Temurin, already installed) instead of installing JDK 21** — Pyserini 1.6.0 imports and runs on it.
  `scripts/env.sh` sets JAVA_HOME; source it before every run.
- **Decision: pin `openai<2`** — Pyserini 1.6.0 creates `openai.OpenAI(api_key='')` at import; openai 3.x raises on an
  empty key. We never call OpenAI. (Alternative, setting a fake key, rejected as fragile.)
- Versions: pyserini 1.6.0, faiss 1.16.0, torch 2.15.0 (MPS available). Full lock: requirements.lock.
- Layout: src/agreprf, scripts, configs, runs (gitignored content), results, tests, kaggle, logs.

### 2026-11-15 (cont.) — Phase 1B reference values
- Reference scores taken from the YAMLs bundled with the installed Pyserini (`pyserini/2cr/*.yaml`) by
  `scripts/extract_2cr_refs.py` → configs/reference_2cr.json (not from memory / web pages).
  DL19/DL20 nDCG@10: BM25 .5058/.4796; BM25+RM3 .5216/.4896; BGE-base flat .7016/.6768.
  BEIR nDCG@10 (BM25 flat / BGE-base): covid .5947/.7815, nfcorpus .3218/.3735, scifact .6789/.7408,
  fiqa .2361/.4065, arguana .3970/.6362, touche .4422/.2571, scidocs .1490/.2172.
- **Decision: replicate exact 2CR commands and trec_eval flags** (DL: `-c -l 2` for MAP/R@1K; BGE query prefix on
  all BEIR sets except ArguAna). Verdicts: OK (same 4th decimal), OKISH (≤ .0005, 2CR's own tolerance), CLOSE
  (≤ .002), FAIL (> .002 → investigate before moving on). Runner: scripts/phase1b_reference.py.

### 2026-11-15 (cont.) — Pyserini upgrade (supersedes the 3.11 / openai<2 decisions above)
- Pyserini 1.6.0 could not fetch BEIR topics: its URLs point to `castorini/anserini-tools/.../topics-and-qrels/`,
  which now 404s (repo renamed to `castorini/eval`, files moved to `topics/` and `qrels/`).
- Pyserini 2.x requires Python ≥ 3.12 — that is why uv resolved 1.6.0 on 3.11.
- **Decision: rebuild `.venv` on Python 3.12 with pyserini 2.4.0** (newest; fixes URLs; also fixes the OpenAI empty-key
  import crash, so the `openai<2` pin was dropped). 2CR reference scores and commands are identical in 2.4.0's YAMLs.
  JDK 25 still works. Lock: requirements.lock.

### 2026-11-15 (cont.) — Phase 1B first result
BM25 (k1 0.9, b 0.4) DL19: MAP .3013 / nDCG@10 .5058 / R@1K .7501 = 2CR exactly (OK on all three).

### 2026-11-15 (cont.) — Phase 1C AgreRank implementation (src/agreprf/agrerank.py)
Two variants in one function: `paper` (Eq. 1–6) and `code` (released `enhanced_reranker`).
- **Test oracle:** tests/test_agrerank.py contains a verbatim numpy port of the released `enhanced_reranker`; our `code`
  variant matches it to 1e-12 on 4 random pools. 12/12 tests pass.
- Choices the paper leaves open (also in the module docstring):
  D1 percentile ties → average rank (as code); D2 fallback seeds → RRF top-10 weighted by the same w_d;
  D3 > 15 consensus docs → keep the 15 with largest w_d; D4 CE in Eq. 6 → sigmoid(logit) so it lies in [0,1] as the
  paper states; D5 Φ(S3) over the whole pool, non-reranked docs kept below the top-M in stage-3 order.
- Extra code-vs-paper details found: code percentile = rank/n (paper (rank−1)/(n−1)); code L2-normalises the expanded
  query (no effect on cosine ranking); code applies percentile to the expanded-query scores before gating.
- **Decision: pools encoded with Pyserini's own BGE encoders** (CLS, L2, 2CR query prefix) so pool-mode dense scores
  are comparable to the full-corpus 2CR BGE run (to be cross-checked on Kaggle).
- Early V2 signal: on 2 DL19 queries, Spearman(Pyserini BM25, rank_bm25-on-pool) = −0.20 and 0.53. Hypothesis: IDF
  computed inside a BM25 pool is near zero for query terms (they occur in most pool docs) → the released code's
  "BM25" ranks by incidental rare terms → explains the .254/.132 BM25 baseline. To be measured on all queries.

### 2026-11-15 (cont.) — Network robustness
- DL20 BM25 run hung for minutes at 0% CPU: Pyserini 2.4 fetches `topics.json`/`qrels.json` (+ aliases) from
  raw.githubusercontent.com with `urlopen()` and **no timeout at every process start**; one GitHub IP never answered
  (socket stuck in SYN_SENT). Each fetch also takes ~10 s here, which is why each trec_eval call is slow.
- **Decision:** `scripts/pyhooks/sitecustomize.py` (on PYTHONPATH via env.sh) sets `socket.setdefaulttimeout(60)` for
  every Python process; `phase1b_reference.py` retries failed searches/evals up to 3× and writes runs to `.partial`
  first (renamed only on success) so a killed search can never leave a truncated run file. Pyserini itself untouched.
- Full-corpus paper variant `agrerank_full` (for Kaggle 1D) added with two more open choices:
  D6 Φ per modality computed within its own top-k list, missing docs get Φ = 0 (matches scope §2);
  D7 the stage-3 list is the top-k of the ANN re-query with v_q'. Unit test on a synthetic 2,000-doc corpus with
  brute-force search checks consensus seeding and Eq. 4–5 exactly. 13/13 tests pass.
- **Decision: evaluate in-process with ir_measures (pytrec_eval = C trec_eval)** instead of one Java `trec_eval`
  process per metric (> 1 min each here: JVM start + 2 slow GitHub fetches). Same settings as the 2CR flags
  (DL: AP/R@1K at rel ≥ 2, nDCG@10 graded; BEIR: rel ≥ 1). The first run of every invocation is cross-checked
  against Java trec_eval nDCG@10 and must agree to 5e-5 or the script stops.

### 2026-11-15 (cont.) — Phase 1D (Kaggle) prepared, not yet run
- **Decision: no Pyserini/Java on Kaggle.** The BGE index is a plain FAISS flat file; the notebook streams the official
  tarball (`curl | tee >(md5sum) | tar -xz`, md5 b21fb6ab…) to scratch, memory-maps the 8.8M×768 vectors
  (`faiss.IO_FLAG_MMAP`) and runs **exact GPU brute-force search** (`src/agreprf/densesearch.py::topk_ip`) in chunks.
  Two sequential corpus passes total: pass 1 = all DL19/20 queries; pass 2 = all expanded queries of every
  configuration at once (τ ∈ {.7,.8,.9} × α ∈ {.5,.65,.8} + "no consensus" ablation = 10 configs). Both cosines
  (v_q' and v_q) are stored for every re-query hit, so β (gating floor) is swept on the Mac with no new pass.
- Full-corpus API split into `full_expand` → re-query → `full_stage3` → `fuse_ce_paper` (Eq. 6 shared with pool
  mode). CE runs on the Mac (passage text from the local Lucene index).
- Our standalone BGE query encoder (`encode_queries_bge`) equals Pyserini's AutoQueryEncoder to 1e-5 (unit test);
  `topk_ip` equals numpy argsort incl. tie order and on memmaps; FAISS mmap round-trip tested. 20/20 tests pass.
- Built-in checks on Kaggle: dense DL19/20 vs 2CR (.7016 / .6768 nDCG@10); 2,000 sampled DL19-pool vectors returned
  to verify the Mac pool encoding against the index vectors.
- Notebook kaggle/phase1d_full_dense.ipynb (generated from the .py by scripts/py2ipynb.py), DRY_RUN = True default
  (synthetic 50k corpus, 3 queries/set); outputs saved after every phase. Static checks: pyflakes clean, compiles.

### 2026-11-15 (cont.) — Phase 1B: BM25 complete; BEIR dense crash fixed
- All BM25 reference runs = 2CR exactly: DL19/20 BM25 and BM25+RM3 (MAP, nDCG@10, R@1K) and BM25 flat on all 7 BEIR
  sets (nDCG@10, R@100, R@1000). ir_measures == Java trec_eval cross-check passed on DL19 and TREC-COVID.
- BGE faiss search on ArguAna aborted 3× (SIGABRT in `libomp __kmp_suspend`, JVM fatal error): faiss and torch each
  ship a libomp, loaded together with the JVM. **Decision: `OMP_NUM_THREADS=1` in env.sh.** ArguAna BGE then = 2CR
  exactly (nDCG@10 .6362). Our heavy compute uses MPS/GPU, so single-thread OpenMP costs little.
- DL19 pool built: 43 queries × 1000 BM25 candidates, BGE-base vectors on MPS, 35.7 min, 123 MB.
- **Fix:** Pyserini's `dl20-passage` topic file has all 200 TREC topics but only 54 are judged (DL19's file has just
  its 43 judged ones). Pool builder and Kaggle dataset builder now keep only queries present in the qrels
  (DL20 pool: 200 → 54 queries, ~2.8 h → ~30 min). Unjudged queries cannot be evaluated, so nothing is lost.

### 2026-11-15 (cont.) — Phase 1C first result: DL19, pool mode (BM25 top-1000, BGE-base, MiniLM-L-12 CE, M = 200)
| System | nDCG@10 | AP | RR@10 | R@100 |
|---|---|---|---|---|
| BM25 (Pyserini) | .5058 | .3013 | .7024 | .4910 |
| rank_bm25 on pool (released code's sparse) | .3584 | .1957 | .4884 | .3431 |
| Dense (BGE rerank of pool) | .7268 | .4446 | .8866 | .5872 |
| RRF | .6675 | .4116 | .8735 | .5931 |
| AgreRank-paper (no CE) | .7226 | .4566 | .8942 | .6081 |
| AgreRank-code (no CE) | .7232 | .4499 | .8953 | .5973 |
| BM25+CE | .7449 | .4450 | .8895 | .5642 |
| Dense+CE / RRF+CE | .7549 / .7549 | .4818 / .4842 | .9116 | .6051 / .6214 |
| Dense+CE blend γ=.5 / RRF+CE blend | .7422 / .7202 | .4781 / .4647 | | |
| **AgreRank-paper+CE** | .7389 | .4819 | .9128 | .6114 |
| **AgreRank-code+CE** | .7565 | .4873 | .9225 | .6104 |
R@1000 = .7501 for every system (fixed pool — confirms gap 12: pool-mode AgreRank cannot add recall).

Paired t-tests (43 q): AgreRank-code+CE vs RRF+CE / Dense+CE: +0.0016 (+0.2 %), p = .84, 17 W / 8 T / 18 L.
AgreRank-paper+CE vs Dense+CE: −0.0160 (−2.1 %), p = .24. AgreRank (no CE) vs Dense: −0.5 %, p ≈ .6.
AgreRank-paper vs RRF: +8.3 %, p = .002. rank_bm25 vs BM25: −29 %, p < .001.

Validation so far (DL19):
- **V2 confirmed.** rank_bm25 recomputed on the pool loses 29 % nDCG@10 vs Pyserini BM25 (paper: .254 vs 2CR .4458
  on DL21, −43 %). Spearman(Pyserini, rank_bm25) median .39, negative on 7 % of queries. Using rank_bm25 inside
  AgreRank changes little (paper-rb+CE .7348, code-rb+CE .7564).
- **V3 not reproduced on DL19.** Claimed +3.4–5.7 % over Dense+CE / RRF+CE; we get +0.2 % (code variant, n.s.) and
  −2.1 % (paper variant, n.s.). Without CE, AgreRank ≈ Dense; it only beats RRF (which the paper also reports).
- **V4 not reproduced.** Consensus region (both > 80th pct) holds 66 % of relevant pool passages (paper Table 3: 97 %
  on its toy corpus); dense-only 19 %, BM25-only 5 %, neither 10 %. Agreement is enriched, but far from 97 %.
- **V5:** fallback never triggered (0/43); consensus set is large (median 91, min 41 docs) — so the ≤ 15 cap, not the
  threshold, decides the seeds. Seed precision (rel ≥ 2) = .50.
- **V7:** the γ = .5 interpolation does not help baselines here (Dense+CE blend −1.7 %, n.s.); the code's min-max CE
  calibration works better than the paper's Eq. 6 with sigmoid (.7565 vs .7389).
- Dense+CE and RRF+CE give identical nDCG@10 (the paper also found them "nearly identical").
Caveats: one collection, 43 queries, open BGE-base instead of text-embedding-3-large, MS MARCO v1 not v2, pool mode
(no ANN re-query). DL20, BEIR and the Kaggle full-corpus run will test whether this holds.

### 2026-11-15 (cont.) — Phase 1B complete on the Mac
All 7 BEIR BGE-base faiss runs = 2CR exactly (nDCG@10 / R@100 / R@1000): arguana .6362, fiqa .4065, nfcorpus .3735,
scidocs .2172, scifact .7408, trec-covid .7815, touche .2571. With the BM25 results, **every reference run that can be
done on the Mac reproduces 2CR to the 4th decimal (V1).** Remaining: BGE full-corpus on DL19/20 (Kaggle, 1D).
- BEIR pools: passage vectors read from the prebuilt BGE faiss index, stored deduplicated (unique vectors + row index;
  ArguAna 1.4M candidates → 8.7k vectors). Check: pool dense scores = 2CR BGE run scores, max |Δ| 1.4e-6 (SciFact).

### 2026-11-15 (cont.) — Phase 1C: DL20 (54 judged queries) replicates DL19
nDCG@10: BM25 .4796 | rank_bm25 .3716 | Dense .6956 | RRF .6115 | AgreRank-paper .6924 | AgreRank-code .6877 |
Dense+CE .7372 | RRF+CE .7381 | AgreRank-paper+CE .7250 | AgreRank-code+CE .7399 | Dense+CE-blend .7236.
Holm-corrected paired t-tests (scripts/phase1c_compare.py): AgreRank+CE vs Dense+CE / RRF+CE: code +0.2–0.4 %,
paper −1.7 %, all p_holm = 1.0. Significant only: AgreRank-paper vs RRF +13.2 %; rank_bm25 vs BM25 −22.5 %.
V4: consensus region holds 69 % of relevant pool passages (dense-only 20 %, BM25-only 4 %, neither 7 %).
V5: fallback 0/54; consensus set median 85.5 docs. Seed precision (rel ≥ 2) .38. V2: Spearman median .31, 11 % < 0.
**Conclusion so far (pool mode, DL19+DL20, 97 queries): AgreRank's headline gain (V3) and the 97 % consensus
claim (V4) do not reproduce; the BM25-baseline artefact (V2) is confirmed on both sets.**

### 2026-11-15 (cont.) — Phase 1C: BEIR pool mode, no CE (5 of 7 sets; SciDocs/ArguAna re-running)
| Set | BM25 | rank_bm25 | Dense | RRF | AR-paper | AR-code | V4 both / dense-only / bm25-only | fallback | seed prec. |
|---|---|---|---|---|---|---|---|---|---|
| SciFact (300 q) | .6789 | .6359 | .7460 | .7405 | .7405 | .7405 | .96 / .04 / .00 | 0 | .07 |
| NFCorpus (323) | .3218 | .2910 | .3642 | .3577 | .3633 | .3627 | .36 / .17 / .09 | 91/308 | .32 |
| TREC-COVID (50) | .5947 | .4592 | .8076 | .7968 | **.8409** | .8306 | .27 / .25 / .14 | 0 | .81 |
| Touché (49) | .4422 | .3768 | .2655 | .3852 | .2583 | .2558 | .57 / .10 / .17 | 0 | .29 |
| FiQA (648) | .2361 | .1869 | .4062 | .3533 | .4020 | .4058 | .76 / .18 / .02 | 0 | .07 |
Holm-corrected: AgreRank vs Dense is n.s. everywhere **except TREC-COVID: paper +4.1 % (p_holm .022), code +2.8 %
(p_holm .022)**. Touché: AgreRank follows the (weak) dense signal, −33 % vs RRF. rank_bm25 < BM25 on every set
(−6 % to −23 %), significant on 4/5 → V2 holds on BEIR too.
Observations for our own project:
- Where AgreRank helps (TREC-COVID) its seeds are precise (.81); where seeds are imprecise (SciFact/FiQA .07, few
  relevant docs per query) it does nothing → feedback-set quality matters (RQ1) and a fixed strength is wrong for
  some collections/queries (RQ2).
- V4's "97 %" is reproduced only on SciFact (96 %, ~1 relevant doc per query, small corpus) — similar to the
  authors' small diagnostic corpus — and fails on larger / multi-relevant collections (27–76 %).
- NFCorpus: 15/323 queries get no BM25 hits; evaluation counts them as 0 for every system (same as 2CR `-c`).
- Fix: phase1c_eval stored runs as dicts-of-dicts → SciDocs/ArguAna OOM (exit 137, 8 GB RAM). Runs are now numpy
  arrays; SciFact re-run gives identical metrics (max |Δ| = 0).
- Second memory bug: `load_pools` indexed the NpzFile (`z["cand_ids"]` etc.) inside the per-query loop, and every
  NpzFile access decompresses the whole array again → ArguAna reached a 104 GB memory footprint and was killed
  (RSS stayed < 1 GB). Arrays are now read once. SciFact identical (max |Δ| 0), peak footprint 0.36 GB.
- `.gitignore`: runs/ (2.1 GB pools/caches/run files), logs/, kaggle/phase1d_input/ excluded; results/ JSONs tracked.
- Kaggle input dataset built locally (kaggle/phase1d_input, 10.2 MB; 43 + 54 judged queries). Not uploaded yet —
  waiting for the user's OK.

### 2026-11-15 (cont.) — Phase 1C: BEIR complete (no CE); peak memory now 0.86 / 1.05 GB
| Set | BM25 | rank_bm25 | Dense | RRF | AR-paper | AR-code | V4 both / dense / bm25 | fallback | seed prec. |
|---|---|---|---|---|---|---|---|---|---|
| SciDocs (1000 q) | .1490 | .1417 | .2156 | .1934 | .2160 | .2137 | .70 / .21 / .03 | 1 | .08 |
| ArguAna (1406 q) | .3970 | .4453 | .6395 | .5608 | .6400 | .6372 | .97 / .03 / .00 | 0 | .06 |
AgreRank vs Dense n.s. on both; vs RRF +11.7 % / +14.1 % (p_holm < .001).
V2 exception: on ArguAna rank_bm25 *beats* Pyserini BM25 (+12 %, p < .001; queries are whole arguments, where
pool-local IDF apparently helps). So V2 holds on 8 of 9 collections (significant on 6), not universally.
V4 ≈ 97 % on ArguAna and SciFact only — both have ~1 relevant doc per query.

**Phase 1C summary (pool mode, 9 collections, 4,123 queries):**
- AgreRank (no CE) vs Dense: n.s. on 8/9; significant gain only on TREC-COVID (+4.1 %).
- AgreRank (no CE) vs RRF: significantly better on 7/9, worse on Touché (−33 %), tie on SciFact.
- AgreRank + CE vs Dense+CE / RRF+CE (DL19, DL20): n.s. (code +0.2–0.4 %, paper −1.7 to −2.1 %).
- Consensus seeds are precise only on TREC-COVID (.81); .06–.50 elsewhere. Fallback almost never triggers.

### 2026-11-15 (cont.) — Kaggle dataset uploaded (user approved)
Private dataset https://www.kaggle.com/datasets/devrajsinhgohil/agreprf-phase1d (10.2 MB; Kaggle unpacked the
folders, layout as expected). kaggle CLI 2.2.5 installed in .venv (+ `six`). Note: ~/.kaggle/kaggle.json lists the
username as "devrajsinhigohil" but the authenticated account is "devrajsinhgohil" (CLI uses ~/.kaggle/access_token).
Notebook now locates the dataset under /kaggle/input if the mount path differs; regenerated .ipynb compiles.
- 1D notebook pushed via CLI (user approved option 1): private kernel
  https://www.kaggle.com/code/devrajsinhgohil/agreprf-phase1d-full-dense, T4, internet on, dataset attached,
  version 1 = DRY_RUN True. Kernel folder: kaggle/phase1d_kernel (kernel-metadata.json).
- Dry run v1 failed at the input cell: the DL20 BM25 run holds all 200 topics, DRY_RUN sampled queries from the
  run instead of the 54 judged topics (KeyError). Fixed (BM25 runs now filtered to judged topics in all modes);
  input cell exercised locally against the real dataset files before pushing v2.
  Kaggle environment seen: T4 ×2, 31 GB RAM, /kaggle/tmp absent → /tmp with ~1 TB free, Python 3.13, torch 2.11+cu130.
- Dry run v2: COMPLETE, all phases ran (synthetic 50k corpus, 6 queries, 10 configs, 0.7 min), all 9 output files
  written. Pushed v3 with DRY_RUN = False (real 25.2 GB MS MARCO v1 BGE index).

### 2026-11-15 (cont.) — CE on BEIR (Mac): TREC-COVID, Touché; V7 matters
| Set | Dense | Dense+CE | Dense+CE blend γ=.5 | RRF+CE | AR-paper+CE | AR-code+CE |
|---|---|---|---|---|---|---|
| TREC-COVID | .8076 | .7543 | .8161 | .7546 | .8311 | .8136 |
| Touché | .2655 | .2595 | .2721 | .2616 | .2757 | .2713 |
- TREC-COVID: AgreRank-paper+CE vs Dense+CE **+10.2 % (p_holm .006)**, but vs Dense+CE **with the same γ = .5 blend
  +1.8 % (p .059, n.s.)**. MiniLM CE *hurts* dense on TREC-COVID (.8076 → .7543); interpolating with the first-stage
  score recovers it. → **V7 confirmed: most of AgreRank's CE-stage gain where it exists comes from the score blend
  that only AgreRank receives in the paper (gap 2), not from consensus seeding.**
- Touché: all AgreRank+CE differences n.s. (+4.6 % to +6.2 %, p_holm 1.0).
- Runtime on M1 (MPS): TREC-COVID 12 min, Touché 13 min. SciFact, NFCorpus running.
- Kaggle 1D real run (v3, DRY_RUN False) started.
- scripts/phase1d_post.py written: V1 dense-vs-2CR, Mac-vs-index encoding cross-check (2,000 passages), V6 sweep of
  all 10 Kaggle configs × β ∈ {.4,.5,.6,1.0}, full-corpus RRF, CE (Dense+CE, RRF+CE, Dense+CE blend, AgreRank
  Eq. 6) reusing the Phase 1C CE cache, Holm-corrected paired tests. Exercised end to end on the DRY_RUN outputs
  with --no-ce (plumbing only; numbers meaningless).

### 2026-11-15 (cont.) — Phase 1D Kaggle full-corpus run: COMPLETE in 11.2 min (v3)
Streaming download + md5 + untar of the 25.2 GB index: 7.6 min; mmap load 2.2 min; pass 1 (97 queries) 0.3 min;
pass 2 (970 expanded vectors) 0.3 min on one T4.
- **V1 complete:** full-corpus BGE-base dense = 2CR exactly — DL19 nDCG@10 .7016 / R@1K .8427 / AP .4485;
  DL20 .6768 / .8547 / .4628. Every reference run in Phase 1 reproduces 2CR.
- Full-corpus AgreRank-paper (ANN re-query, β = .5, no CE), nDCG@10 / R@1K:
  | config | DL19 | DL20 |
  |---|---|---|
  | dense (no expansion) | .7016 / .8427 | .6768 / .8547 |
  | τ .8 α .65 (paper default) | .7296 / .8828 | .6803 / .8548 |
  | τ .7 / .9, α .65 | .7297 / .7272 | .6803 / .6766 |
  | α .5 / .8, τ .8 | .7222 / .7211 | .6669 / .6862 |
  | **no consensus (RRF top-15 seeds), α .65** | **.7283 / .8821** | **.6870 / .8622** |
  First look: the re-query raises DL19 recall (+4.0 pts R@1K) and nDCG@10 (+2.8 pts); on DL20 ≈ dense. τ hardly
  matters (consistent with paper Table 6a); **removing consensus seeding does not hurt** (DL19 −0.1, DL20 +0.7 pts)
  — contradicts paper Table 5 (−2.0 %). Fallback: 1/43 (DL19), 0/54 (DL20). Significance + CE: phase1d_post running.

### 2026-11-15 (cont.) — Phase 1D results with CE (full corpus, DL19 / DL20)
| System | DL19 nDCG@10 / R@1K | DL20 nDCG@10 / R@1K |
|---|---|---|
| Dense (full) | .7016 / .8427 | .6768 / .8547 |
| RRF (BM25 + dense, full) | .6848 / .8904 | .6310 / .8906 |
| AgreRank-paper (ANN re-query) | .7296 / .8828 | .6803 / .8548 |
| Dense+CE | .7520 | .7418 |
| RRF+CE | .7546 | .7426 |
| Dense+CE blend γ=.5 | .7376 | .7229 |
| **AgreRank-paper+CE** | **.7480** | **.7226** |
Holm-corrected: AgreRank+CE vs Dense+CE −0.5 % (DL19) / −2.6 % (DL20), vs RRF+CE −0.9 / −2.7 %, all n.s.
(DL20 W/L 16/33). vs Dense+CE blend +1.4 / −0.1 %, n.s. AgreRank (no CE) vs Dense +4.0 % (p .042, p_holm .17) /
+0.5 %; vs RRF +6.5 % (p_holm .03) / +7.8 % (p_holm .09).
**V3 does not reproduce in full-corpus mode either.** The ANN re-query raises DL19 recall but the CE stage erases the
advantage; the "no consensus" ablation (RRF seeds) is as good as consensus seeds.

### Encoding mismatch (pool mode, DL only) — decision
Mac passage vectors (Pyserini AutoDocumentEncoder, CLS, L2) vs the prebuilt index vectors for 2,000 passages:
median cosine .989, min .815; only 0.3 % > .999; uncorrelated with length (r = .01). Ruled out: MPS vs CPU
(identical), max_length 256/512, mean pooling (.967), query prefix on passages (.980), fp16/bf16, eager vs sdpa
attention, lowercasing — all ≈ .988. Unknown setting used when the index was built (Jan 2024). Queries are fine
(full-corpus dense = 2CR exactly). **Decision: rebuild DL pools with the index's own vectors** (as BEIR pools already
do) via a CPU-only Kaggle notebook kaggle/phase1d_export_vectors (92,899 pool passages, dataset v2 adds
pool_docids.txt), then re-run Phase 1C on DL19/20. Current DL pool-mode numbers are provisional until then.
- Vector export (Kaggle CPU, v2): 92,899 pool passages in 12.9 min (download 10.2), all norms 1.0000. Swapped into
  the DL pools (old ones kept as *.macenc.npz): cos(mac, index) median .989; per-query correlation of dense scores
  median .98 (min .94) — a real change, so DL19/20 pool mode is being re-run (old results kept as *.macenc.json).
- SciFact CE job hung 55 min at 0 % CPU: main thread blocked in a Metal (MPS) dispatch sync
  (`_dispatch_lane_barrier_sync` → `__psynch_cvwait`), likely after several processes shared the MPS GPU.
  **Decision: run MPS (GPU) jobs strictly one at a time.** Killed; SciFact + NFCorpus CE re-queued after the DL re-run.

### 2026-11-15 (cont.) — DL19/20 pool mode re-run with prebuilt-index vectors (FINAL pool-mode DL numbers)
| System | DL19 (Mac-enc → index) | DL20 (Mac-enc → index) |
|---|---|---|
| Dense (pool) | .7268 → **.6995** | .6956 → **.6728** |
| RRF | .6675 → .6682 | .6115 → .6184 |
| AgreRank-paper / -code | .7226/.7232 → **.7044/.7060** | .6924/.6877 → **.6753/.6679** |
| Dense+CE / RRF+CE | .7549/.7549 → **.7549/.7556** | .7372/.7381 → **.7369/.7381** |
| Dense+CE blend | .7422 → .7287 | .7236 → .7162 |
| AgreRank-paper+CE / -code+CE | .7389/.7565 → **.7305/.7552** | .7250/.7399 → **.7169/.7486** |
Holm: all AgreRank+CE vs Dense+CE / RRF+CE n.s. (DL19 code +0.0 %, paper −3.2 %; DL20 code +1.6 %, paper −2.7 %);
AgreRank (no CE) vs Dense n.s.; vs RRF +5.4 % / +9.2 % (p_holm .23 / .07). V4 both-high: 65.4 % / 68.7 %.
Seed precision .505 / .393. **Conclusions unchanged.** Pool dense with index vectors (.6995) ≈ full-corpus dense
(.7016), as expected. The Mac encoding happened to score higher, but the index vectors are the reference.
The *.macenc.json results are kept only as a record; all reporting uses the index-vector numbers.

### 2026-11-16 — BEIR CE: SciFact, NFCorpus (Mac MPS, sequential; 76 + 43 min)
| System (nDCG@10) | SciFact | NFCorpus |
|---|---|---|
| Dense / RRF | .7460 / .7405 | .3642 / .3577 |
| AgreRank-paper / -code | .7405 / .7405 | .3633 / .3627 |
| Dense+CE / RRF+CE | .6884 / .6874 | .3285 / .3276 |
| Dense+CE blend | .7134 | .3495 |
| AgreRank-paper+CE / -code+CE | **.7107** / .7058 | **.3517** / .3480 |
Holm: AgreRank+CE vs Dense+CE and RRF+CE **significant** on both sets (+2.5 to +3.4 % SciFact, +5.9 to +7.3 %
NFCorpus), but vs Dense+CE-blend n.s. (−0.4 % / +0.6 %). AgreRank (no CE) vs Dense n.s.; rank_bm25 < BM25
significant on both.
Reading: the MiniLM CE is *worse* than plain BGE on these domain sets (.69 vs .75; .33 vs .36), so any method
that keeps half the first-stage score wins against pure CE. **The gain comes from the γ-blend, not from agreement**
(V7 confirmed again, same pattern as TREC-COVID). Paper-style "AgreRank+CE beats Dense+CE" is therefore an
unfair comparison; the fair baseline is Dense+CE-blend. Decision: always report Dense+CE-blend alongside.

### 2026-11-16 — V6 sensitivity sweeps + component ablation (pool mode, paper variant; scripts/phase1c_sweep.py)
Added `use_weights=False` to `agrerank()` (uniform centroid weights; unit test added, 21 tests pass).
One parameter at a time from defaults (τ .8, α .65, β .5, 15 seeds); nDCG@10:
| | DL19 | DL20 |
|---|---|---|
| τ .5 → .95 | .7044 flat (.7027 at .95) | .6753 flat (.6744 at .95) |
| α .3/.5/.65/.8/.9/1.0 | .7031/.7081/.7044/.7082/.7055/.6995 | .6637/.6667/.6753/.6772/.6775/.6728 |
| β 0/.25/.5/.75/1 | .7067/.7061/.7044/.7070/.7074 | .6795/.6781/.6753/.6745/.6665 |
| seeds 3/5/10/15/30/50 | .7125/.7058/.7099/.7044/.7026/.7009 | .6844/.6783/.6750/.6753/.6704/.6654 |
| dense | .6995 | .6728 |
Ablation (Holm vs full; every row n.s. on both sets, with and without CE):
- DL19 no-CE: full .7044; −consensus .7061; −weighting .7042; −gating .7074; −expansion .6995.
- DL19 +CE: full .7305; −consensus .7345; −weighting .7303; −gating .7299; −expansion = Dense+CE-blend .7287.
- DL20 no-CE: full .6753; −consensus .6761; −weighting .6737; −gating .6665; −expansion .6728.
- DL20 +CE: full .7169; −consensus .7185; −weighting .7169; −gating .7193; −expansion .7162.
Reading:
- **τ has no effect** in [.5, .9]. The consensus set (median ≈ 85 docs) is always larger than the 15-seed cap, so the
  seeds are just the top-15 by Φ_sp·Φ_de whatever τ is. τ only matters when the cap is large or τ ≥ .95.
- **Removing consensus does not hurt** (slightly better with RRF seeds), as in full-corpus mode (1D). The paper's
  Table 5 (consensus as the most important component) does not reproduce.
- Weighting changes almost nothing: seed weights are all ≈ .9–1 once both Φ > .8.
- Fewer seeds (3) is best on both sets (+.008/+.009 over 15), which suggests a precision-over-recall feedback
  set. This motivates the Phase 3 idea of agreement-*selected* feedback strength.
- With α = 1 (no expansion), AgreRank+CE is identical to Dense+CE-blend. Gating with α = 1 is monotone in cos, and the
  fusion uses ranks only. So everything AgreRank adds on top of the blend is the expansion step, and it is n.s.
- **V6 verdict:** the method is insensitive to its hyper-parameters (all changes ≤ ±.013 and n.s.). The components
  the paper credits are not individually needed in our setting.

### 2026-11-16 — Phase 1 validation table written (research/PHASE1_VALIDATION.md)
Verdicts:
- V1 reproduced.
- V2: the weak BM25 baseline is an artefact of rank_bm25.
- V3 not reproduced.
- V4 mostly not reproduced.
- V5 reproduced. Note: NFCorpus falls back on 91/308 queries (30 %); every other set has 0–1.
- V6: robustness reproduced, component claims not.
- V7: the gain comes from the blend.
- V8: the paper and the code are different methods with similar scores.
Still pending: CE on FiQA, SciDocs and ArguAna. It needs Kaggle: about 430 MB of pools plus texts, roughly 2.4k
queries × 400 CE pairs. On the Mac this would take about 6 h for ArguAna alone (SciFact, 300 queries, took 76 min).

### 2026-11-16 — CE for FiQA / SciDocs / ArguAna on Kaggle (user chose option 1)
Decision: upload only the exact pairs phase1c_eval.py will request, not the whole pools. scripts/phase1c_ce_pairs.py
replays the eval loop with a recording CE stub; the CE calls depend only on first-stage and stage-3 scores, so this
is exact. Check: 0 missing pairs on the complete caches (SciFact, NFCorpus, DL19).
Needed pairs:
- FiQA: 315,070 pairs (648 queries).
- SciDocs: 478,486 pairs (1,000 queries).
- ArguAna: 676,413 pairs (1,406 queries).
- Total 1.47M pairs; upload about 125 MB, private dataset devrajsinhgohil/agreprf-phase1c-ce.
Kernel: devrajsinhgohil/agreprf-phase1c-ce-beir (private, T4, fp32, same settings as the Mac).
- Parity check: 300 SciFact pairs against the Mac logits (assert max |Δ| < .05).
- Length-sorted batching with an order check; helper tested locally against a stub model.
- DRY_RUN (20 queries per dataset) first. Results are merged into runs/ce_cache, then phase1c_eval.py runs on the Mac
  with no MPS work.
- Dry run (v1) passed:
  - Kaggle T4 logits match the Mac (MPS) logits to max |Δ| 4.3e-6 on 300 SciFact pairs.
  - Sorted and unsorted batching agree to 5e-6.
  - Throughput: FiQA 116, SciDocs 124, ArguAna 86 pairs/s (long ArguAna queries).
- Decision: keep fp32, not fp16. fp16 would be about 3× faster but breaks bit-level parity with the Mac cache, and
  the full run needs only about 4 h of the 12 h limit. The full run (v2) was pushed 2026-11-16.
- On completion, a local job merges the results into runs/ce_cache, verifies 0 missing pairs, runs phase1c_eval on
  the CPU (no MPS) and then the Holm comparisons.
- Full run (v2) COMPLETE in 223 min:
  - FiQA 123 pairs/s, SciDocs 134 pairs/s, ArguAna 94 pairs/s; parity vs Mac again 4.3e-6.
  - The local auto-follow-up job died with the previous session, so the merge was done by hand:
    1,469,969 logits merged into runs/ce_cache. `phase1c_ce_pairs.py --check`: 0 missing pairs on all three sets.
  - The eval and Holm comparisons then run on the CPU only.

### 2026-11-16 — BEIR CE: FiQA, SciDocs, ArguAna (Kaggle logits, Mac CPU eval) — Phase 1 complete
| nDCG@10 | FiQA | SciDocs | ArguAna |
|---|---|---|---|
| Dense / RRF | .4062 / .3533 | .2156 / .1934 | .6395 / .5608 |
| AgreRank-paper / -code | .4020 / .4058 | .2160 / .2137 | .6400 / .6372 |
| Dense+CE / RRF+CE | .3680 / .3672 | .1692 / .1669 | .3034 / .3035 |
| Dense+CE blend | .3843 | .1837 | .4338 |
| AgreRank-paper+CE / -code+CE | .3845 / .3927 | .1843 / .1856 | .4349 / .3992 |
Holm results:
- AgreRank+CE beats Dense+CE and RRF+CE significantly on all three sets (+4.5 to +43 %).
- But AgreRank+CE vs Dense+CE-blend is n.s. on all three (+0.0 %, +0.3 %, +0.3 %).
- AgreRank vs Dense: n.s.
- AgreRank vs RRF: significantly better (+12 to +14 %).
- rank_bm25 vs BM25: FiQA −21 % (significant); SciDocs −5 % (n.s.); ArguAna +12 % (significant).
Reading: the MS MARCO MiniLM CE is badly out of domain here. On ArguAna (counter-argument retrieval) it drops nDCG
from .64 to .30, so every system that keeps half the first-stage score wins big. **V7 holds on all 7 BEIR sets:**
the CE gains come from the blend.
Also: AgreRank-code+CE beats the blend on FiQA (.3927 vs .3843), but that comparison was not run as a paired test.
Decision: not chased further. The code variant's CE fusion differs (gap 13), and Phase 2 will use the blend as the
fixed baseline.
research/PHASE1_VALIDATION.md is updated; no pending rows remain. **Phase 1 is complete.**

### 2026-11-16 — Phase 1 presentation (local)
Built pitch/phase1_presentation.html, a self-contained 13-slide 16:9 deck (arrow keys, F fullscreen, P print), and
pitch/phase1_presentation.pdf (13 pages). Outline:
- Topic: PRF and our agreement idea.
- AgreRank pipeline.
- The paper's claims.
- What we did.
- Findings 1–3 and the scorecard.
- Verdict.
- M1–M4.
- Evaluation plan (RQ1–3).
- Phase plan.
Every number is taken from results/ and research/PHASE1_VALIDATION.md. The team names are a placeholder on the cover.

### 2026-11-16 — Phase 1E: stronger open encoders + the paper's own DL21/22 (user's choice)
Question: are the Phase 1 findings an artefact of the weaker encoder (BGE-base) or of not using the paper's data
(DL21/22 on MS MARCO v2, OpenAI text-embedding-3-large)?
Encoders (all open):
- BGE-large-en-v1.5: the paper's own open model in Table 6c.
- gte-large-en-v1.5.
- Stella-400M-v5 (s2p query prompt).
- Qwen3-Embedding-4B: fp16, with a parity check against fp32 on CPU and a bf16 fallback.
- BGE-base on DL21/22 only, as the link back to Phase 1.
Topics:
- DL21 (53 queries) and DL22 (76 queries) on MS MARCO v2.
- DL19/20 on MS MARCO v1.
Setup:
- Pool mode: BM25 top-1000, so only about 130k + 95k passages are encoded. Full-corpus mode is infeasible on MS MARCO v2
  (138M passages).
- CE (MiniLM-L-12, fp32, same as Phase 1) scores EVERY pool pair, so the CE is independent of the encoder.
Kaggle:
- Private dataset devrajsinhgohil/agreprf-phase1e (DL19/20 pools + texts, 37 MB).
- Private kernel devrajsinhgohil/agreprf-phase1e-encoders (T4).
- DL21/22 BM25 is checked against 2CR (.4458 / .2692; names and references verified locally); a mismatch only warns.
- One failing encoder does not stop the others; outputs are saved after each step.
- DRY_RUN pushed first.
Mac side:
- scripts/phase1e_assemble.py builds runs/pools/<topic>.<encoder>.k1000.npz (dedup format), computes rank_bm25
  locally and merges the CE cache.
- phase1c_eval.py gains `--encoder` and `--cut N` (BM25 top-N; for the paper's k = 500, Table 6c). Smoke-tested; the
  test output was deleted.
- Note: with `--cut`, rank_bm25 keeps the IDF of the 1000-doc pool. This only affects the *-rb variants.
- Dry run v1 (ERROR, but informative):
  - **DL21/22 BM25 = 2CR exactly** (.4458 / .2692, 53 / 76 judged queries). This is standard BM25 on the paper's own
    data, vs the paper's .254 / .132: gap 1 confirmed on their own benchmark.
  - BGE-base and BGE-large encode fine. Kaggle versions: torch 2.11, transformers 5.20, sentence-transformers 5.7.
  - gte-large failed: its custom code calls `get_extended_attention_mask`, which transformers 5.x removed. That run
    also triggered a CUDA device-side assert, which poisoned the CUDA context, so Stella, Qwen and the CE failed too.
  - The dense nDCG of about .02 was a dry-run artefact: the average was taken over all qrels queries. ndcg10 now
    restricts to the run's queries.
- Fix (v2):
  - Every encoder runs in its own subprocess (/tmp/encode_worker.py), so a crash cannot poison other models or the CE.
  - gte-large and Stella run in a side venv (--system-site-packages, reusing Kaggle's torch) with transformers 4.56.2
    and sentence-transformers 5.1.2.
  - The Qwen fp16/fp32 parity check moved into its worker.
  - Worker compiles and its helper passes the stub test. Dry run v2 pushed.

### 2026-11-16 — Phase 1E dry run v3 → v4
- v3 (re-push after accidental cancel): DL21/22 BM25 again matches 2CR exactly (.4458 / .2692; 53 / 76 queries; 0 empty texts).
  Failed at Step 2: `python -m venv` → ensurepip missing on Kaggle's system Python 3.13.
- **Decision:** drop the side venv. Install transformers 4.56.2 + sentence-transformers 5.1.2 + huggingface_hub 0.36.0 +
  tokenizers 0.22.1 with `pip --target /tmp/tf4lib --no-deps`, put it first on PYTHONPATH only for the gte/Stella
  worker subprocesses (Kaggle torch reused). All pins verified on PyPI (tokenizers abi3 wheel → py3.13 ok).
  Overlay install failure is logged (errors.tf4_overlay) and does not stop the BGE/Qwen/CE steps.
- Dry run v4 pushed (kernel version 4, DRY_RUN=True).
- Dry run v4: COMPLETE, errors {}. All 5 encoders produced vectors (gte/Stella on transformers 4.56.2 overlay, others 5.20.2);
  Qwen3-4B fp16 parity vs fp32 min cos .9994, no NaN → fp16 kept. CE files for all 4 topics. Assembler tested on dry
  outputs (suffix _dry), dry pool files then deleted. Dense-pool nDCG on 2-query/40-doc dry pools is not meaningful.
- Full run pushed (kernel version 5, DRY_RUN=False); outputs → runs/kaggle_1e.

### 2026-11-17 — Phase 1E full run (kernel v5) complete
- errors {}. Encode minutes on T4: bge-base 11 (DL21/22 only), bge-large 69, gte-large 99, stella 102, qwen3-4b 176 (fp16).
- Dense-only nDCG@10 on the BM25 top-1000 pool (Kaggle sanity numbers):
  | enc | DL19 | DL20 | DL21 | DL22 |
  |---|---|---|---|---|
  | bge-base | (Phase 1) | (Phase 1) | .626 | .540 |
  | bge-large | .723 | .699 | .647 | .561 |
  | gte-large | .740 | .723 | .683 | .547 |
  | stella-400m | .727 | .694 | .657 | .579 |
  | qwen3-4b | .752 | .720 | .691 | .585 |
- Assembled into runs/pools/<topic>.<enc>.k1000.npz. CE cache merged: Kaggle vs Mac on shared DL19/20 pairs max diff 1.1e-5.
- Evaluation of all 18 (topic, encoder) pools + DL22 bge-large cut500 running locally (phase1c_eval, CE fully cached).
- Eval interrupted when the session ended (7/19 done) → resumed with scripts/phase1e_eval_all.sh under nohup (skips
  finished configs). All 19 done. Summary: scripts/phase1e_summary.py → results/phase1e_summary.{json,md}.
- **Phase 1E findings** (21 pools = 5 encoders × DL19–22, BGE-base DL19/20 from Phase 1, + DL22 bge-large @500):
  - AgreRank-paper+CE vs Dense+CE-blend (γ=.5): mean Δ +.0015 nDCG@10, 0/21 significant (Holm), 13/21 positive. **V7 holds
    with every encoder and on the paper's own topics.**
  - vs Dense+CE: mean Δ −.006, 0/21 sig; vs RRF+CE: −.007, 0/21 sig. vs BM25+CE: +.027, 6/21 sig.
  - Best system per pool: RRF+CE 11, Dense+CE 5, Dense+CE-blend 4, AgreRank+CE 1 (DL21 qwen3-4b .701).
  - DL22: paper Table 2 Dense+CE .593 / AgreRank .627. Ours (qwen3-4b): Dense+CE .588, Dense+CE-blend .625, AgreRank+CE .618
    → we reproduce the paper's number, but the plain γ-blend gets it too.
  - DL22 @500 (paper Table 6c: RRF+CE .505 < AgreRank .579): ours bge-large RRF+CE .562 > AgreRank+CE .549 (n.s.).
    The paper's RRF+CE deficit comes from its weak BM25 (.132 vs 2CR .269).
  - Stronger encoders lift every dense-based system but do not open a gap for AgreRank.
  - V5: no fallback queries on DL21/22; consensus seeds median 72–84 (≫ cap 15). Seed precision DL21 .46, DL22 .27–.28.

### 2026-11-17 — Phase 2a: is agreement a good feedback signal? (RQ1 / M4 feasibility)
Setting: full-corpus top-1000 runs (BM25 2CR runs + BGE-base full-corpus dense: Phase 1D for DL19/20, Phase 1B for BEIR),
DL19/20 + 7 BEIR. Relevance ≥2 (DL) / ≥1 (BEIR). Scripts: phase2a_feedback_precision.py, phase2a_size_matched.py,
phase2a_agreement_qpp.py → results/phase2a_*.{json,md}.
1. **Fixed-size feedback sets (k = 3/5/10/20):** agreement-ranked selection (Φ_s·Φ_d, τ-consensus filled from RRF; τ tuned
   on DL19 → .99) ≈ RRF top-k; never better than the best single list (dense almost everywhere, BM25 on Touché).
   Significantly worse than dense top-k on FiQA/ArguAna/SciDocs (Holm).
2. **Strict agreement set (top-k ∩ top-k ≡ τ-consensus) is precise only because it is small.** Size-matched against the
   top-m of each list: never better than the best list on any collection at any k (Δ −.06 … +.002); often significantly
   worse than dense (FiQA, ArguAna, SciDocs) or BM25 (Touché). Also empty for 10–50 % of queries at k ≤ 10.
   → **M1–M3 hypothesis (agreement selects better feedback docs) is not supported.** Decision: keep M1–M3 only as
   baselines/negative results; do not invest in tuning them.
3. **Agreement as a query-level predictor (M4):** Kendall τ with feedback precision P(rrf@10), mean over 9 collections:
   overlap@20 +.27 (positive on 9/9), overlap@10 +.23, RBO .22, vs simple QPP baselines NQC-style(BM25) +.15, dense top-1
   score +.14, dense gap +.08. Weak on DL19 (+.06; n = 43). Agreement does not predict which list is better (τ ≈ −.1).
   → **Promising: agreement is a better per-query signal of feedback quality than the standard QPP baselines here.**
   Caveat: NQC is the crude std/|mean| (no corpus-score normalisation); proper NQC/WIG/clarity come in Phase 2d.
- **Proposed direction:** project focus moves to M4 (agreement-controlled PRF strength: high agreement → trust feedback
  more, low → stay closer to the original query), with M1–M3 reported as a negative finding (RQ1). Needs user OK.

### 2026-11-17 — Decision: M4 is the main contribution (user: "yes do it")
- User approved: focus on M4 (agreement-controlled PRF strength); M1–M3 reported as negative RQ1 finding (Phase 2a).

### 2026-11-17 — Phase 2b: RM3 reference implementation + λ grid
- Pyserini's Python RM3 needs stored term vectors (msmarco-v1-passage has none; Java RM3 re-analyses raw text).
  Wrote src/agreprf/rm3.py: same algorithm as pyserini RM3Reranker / Anserini (fb_docs 10, fb_terms 10, per-doc
  top-10 terms, score-weighted, L1, filter 2–20 chars alnum df/N ≤ .1), doc vectors from raw text with the default
  Porter+stopwords analyzer; df looked up WITHOUT re-analysis (pyserini's port re-stems the already-stemmed term).
  Feedback docs, their weights and λ are arguments.
- **Validation:** DL19 λ=.5 BM25 feedback vs 2CR bm25-rm3-default run: nDCG@10 .52155 vs .52158, AP .3418 vs .3416,
  R@1000 identical, top-10 identical for all 43 queries. → exact reproduction.
- scripts/phase2b_rm3_sweep.py: per collection, feedback source ∈ {bm25 (score-weighted = RM3 default), bm25u (uniform,
  λ=.5 only), dense top-10, RRF top-10} × λ ∈ {0,…,.9} (λ=1 = BM25); per-query nDCG@10/AP/R@100/R@1000 + agreement/QPP
  features → results/phase2b/<collection>.json. Any per-query λ policy is then a lookup (no re-search).
- SciFact done (5 min): BM25 .679 (= 2CR), RM3 default .646 (RM3 hurts on SciFact, as in the literature), dense .741.
- scripts/phase2b_m4.py: λ(q) = clip(λ0 + s·(pct(x_q) − ½)) snapped to grid; s sign free (direction learned).
  Protocol A: tune on DL19, apply elsewhere. Protocol B: 5-fold CV inside each collection. Controllers: overlap@10/20,
  RBO (ours) vs NQC-style, BM25 top-1, dense top-1, const (= best fixed source/λ). Oracle per-query λ as upper bound.
  SciFact (B): const .707, overlap@10 .717, RBO .715, overlap@20 .711, NQC .701, oracle .794.
  Note: dense alone (.741) > every RM3 variant on SciFact → final comparison must include hybrid/fusion (M3, RRF).
- Ops: `nohup` jobs hung in socket connect (detached processes lose network access in this environment); relaunched
  as tool-managed background job (scripts/phase2b_run_all.sh, 2 parallel queues, resumable per collection).

### 2026-11-18 — Phase 2b status + first M4 results (7/9 collections)
- Session end killed the SciDocs/ArguAna sweeps. Relaunch then failed: pyserini fetches prebuilt-index/topic metadata
  from raw.githubusercontent.com at IMPORT time (prebuilt_index_info.py:59, search/_base.py:62) → SSL handshake
  timeout. Same root cause as the earlier `nohup` hang. **Fix:** scripts/pyhooks/sitecustomize.py now caches those
  commit-pinned URLs in ~/.cache/pyserini/urlcache (17 files); verified imports work with network disabled. Detached
  (`nohup`) runs are therefore safe again. SciDocs + ArguAna relaunched.
- RM3 grid (nDCG@10): RM3 default helps only on DL19/20 (+.01), NFCorpus (+.025), Touché (+.04); hurts FiQA/SciFact.
  Dense-feedback RM3 (cross-retriever PRF) is the best sparse-PRF source everywhere (best fixed: dense, λ .4–.8).
  **Dense retrieval alone beats every sparse-PRF variant on 6/7 collections** (all but Touché).
- **M4 on RM3 strength — not working so far:** 5-fold CV controllers vs best fixed (source, λ): overlap@10 −.001
  (3/7 positive), overlap@20 −.007, RBO −.004, NQC −.005, dense top-1 −.003. Protocol A (DL19-tuned): DL19 picks slope 0
  for most predictors (= constant); overlap@10 +.011 on 5/6 but n.s. Oracle λ(q) headroom is large (+.07–.11).
  → a Kendall τ ≈ .2–.3 predictor is too weak to pick λ per query better than one well-chosen fixed λ.

### 2026-11-18 — Phase 2b final (9/9) + M4 verdict; Phase 2c started
- SciDocs + ArguAna finished after the metadata-cache fix. results/phase2b_m4.md (all 9).
- **M4 (agreement-controlled RM3 strength) = negative.** 5-fold CV: every controller ≈ best fixed λ (mean Δ −.0006 …
  −.0033; positive on 2–4 of 9). DL19-tuned overlap@10 looked significant on 4 BEIR sets (ArguAna, FiQA, NFCorpus,
  SciFact) vs the DL19-tuned constant — **confounded**: the controller's centre λ0 = .5 differs from the constant's .4.
  Against fixed dense-feedback λ = .5, the per-query part adds nothing (Δ −.012 … +.008; only DL19 itself, the tuning
  set, p = .03). Oracle headroom stays +.06–.11. Dense alone beats every sparse-PRF variant on 8/9 (not Touché).
- User asked how to improve AgreRank itself → plan (approved, run after 2b finished): idea 1 per-query CE weight γ(q)
  from CE–retriever agreement; idea 2 alternative fusions (z-score, weighted RRF); idea 3 CE-verified seeds (later).
  Fairness rule: every variant also applied to Dense+CE and RRF+CE.
- scripts/phase2c_adaptive_gamma.py: offline from cached CE logits, 11 collections, 3 first stages × 3 fusions × γ grid,
  controllers (Kendall τ CE vs first stage, CE/first-stage top-10 overlap, BM25–dense overlap@20, CE confidence) vs
  best fixed and vs paper γ=.5. **Check passed:** γ=.5 sigmoid reproduces Phase 1C Dense+CE-blend / AgreRank+CE /
  RRF+CE-blend on DL19 and TREC-COVID to 4 decimals. First full run crashed on an NFCorpus query with a 1-doc pool
  (top1−top10 gap) → guarded, rerunning.

### 2026-11-18 — Phase 2c results: improving AgreRank's final stage (results/phase2c_adaptive_gamma.md, phase2c_sig.md)
- Full run OK: 11 collections, 0 queries skipped (all CE logits cached).
- **Idea 1, per-query γ(q): negative.** 5-fold CV, every predictor vs the best fixed (fusion, γ): mean Δ −.004…+.003 for
  all 3 first stages; new CE–retriever agreement signals (Kendall τ, top-10 overlap) no better than BM25–dense overlap
  or CE confidence. Only scattered Holm-significant cells, in both directions.
- **Idea 2, better fusion (fixed, tuned on DL19): positive for the numbers, not for AgreRank's idea.**
  DL19 picks: dense → weighted RRF γ=.6; AgreRank → z-score γ=.8; RRF → weighted RRF γ=.8.
  AgreRank tuned vs paper γ=.5: DL20 .717→.743†, DL21 .655→.678, DL22 .576→.605†, FiQA +.018†, SciDocs +.007†,
  ArguAna −.024† (out-of-domain CE gets too much weight), others n.s.
  Dense+CE tuned vs paper blend: DL22 +.023†, FiQA +.018†, ArguAna +.019†, SciDocs +.017†, DL20/21 +.02 n.s.
  **Same tuned fusion for both → AgreRank vs Dense: 0/10 significantly better; significantly worse on NFCorpus,
  ArguAna, SciDocs.** AgreRank vs RRF (tuned): better on 4 BEIR sets (RRF carries the weaker BM25).
- Per-collection CV tuning (protocol B const) gives +.04 over the paper on 10–11/11 for every first stage, mostly by
  learning collection-specific CE weight (ArguAna: CE weight ≈ 0). This needs in-domain labels → not a zero-shot method.
- Also: on DL19–22, **CE only** (γ = 1) beats the paper's γ = .5 blend for every first stage.
- Verdict: the paper's fixed γ = .5 sigmoid blend is a poor fusion choice; replacing it improves AgreRank by +.02–.03
  on MS MARCO, but it improves Dense+CE equally → AgreRank's agreement step still adds nothing.

## 2026-11-18 — Phase 2d started: idea 3 (CE-verified seeds + full-corpus dense re-query)

User: "try idea 3". Design (src/agreprf/ceprf.py, tests/test_ceprf.py 6/6 pass):
- First stage: full-corpus BGE-base dense top-300 (exact IP on Pyserini's FAISS flat indexes). CE on top-300.
- Seeds per arm, same Rocchio (AgreRank Eq. 3) + full-corpus re-query top-200, only the seeds differ:
  vprf (dense top-k) | agre (AgreRank paper seeds from full BM25/dense runs, w = Φs·Φd) | ce (CE top-k of dense
  top-200) | ce_agree (CE order restricted to BM25 top-200, filled from CE order).
- Second CE pass over dense top-200 ∪ re-query top-200. Budget control: Dense+CE@300 (CE over 300 dense docs).
- Grid k ∈ {3,5,10} × α ∈ {.5,.65,.8} on DL19 + DL20; DL19 picks one config per arm (CE-only nDCG@10);
  BEIR runs only the picked configs + agre α=.65 (paper). Fusion per system chosen on DL19 on the Mac.
- Collections: DL19, DL20 (MS MARCO v1 full corpus) + 7 BEIR. DL21/22 excluded: MS MARCO v2 (138M passages) has
  no prebuilt BGE index and is too large to encode.
- Why Kaggle: CE on the Mac (MPS) runs at only 56 pairs/s on SciFact abstracts; ~1M+ pairs needed.
- Doc texts on Kaggle: BeIR corpora on the HF Hub (parquet), "title text" as the Pyserini flat indexes; verified
  per collection against the Mac's texts and cached CE logits (parity_*.json) before use. Cached logits reused.
- Kaggle dataset `agreprf-phase2d` (184 MB, private), kernel `agreprf-phase2d-ceprf` v1 pushed with DRY_RUN = True
  (SciFact as dev + NFCorpus, 8 queries; MS MARCO text parity).
- Dry run (v1, 2.2 min) clean: HF texts identical to the Mac's on MS MARCO (43/43) and BEIR (60/60); CE logits
  max |Δ| 5e-6 vs cache; full-corpus dense top-10 = official runs (overlap 1.000); CE 112–137 pairs/s (fp32 T4);
  scripts/phase2d_eval.py runs end to end on the dry outputs. Full run pushed as kernel v2 (DRY_RUN = False),
  expected ~3–4 h (≈1.2M CE pairs).
- Full run (kernel v2): 106 min, no errors, 0 docs without text, HF text parity 1.000 everywhere. Dense top-10 vs
  official run 1.000 except ArguAna .907 (near-duplicate docs with tied scores) / NFCorpus .999 / TREC-COVID .996.
- DL19 picked k = 3, α = .5 for every arm. The whole 30-config DL19 grid spans only .752–.756 nDCG@10 (CE only):
  new documents from the re-query almost never reach the CE top-10.
- Results (results/phase2d_ceprf.md), nDCG@10, CE-only final score, mean Δ vs D+CE@300 (budget control) on the
  8 non-dev collections: vprf +.0035, agre +.0037, ce +.0025, ce_agree +.0029, agre α=.65 +.0038 (all 8/8 > 0;
  significant only on NFCorpus/ArguAna/SciDocs, where the CE itself is worse than dense alone).
  With DL19-tuned fusion: vprf +.004 (6/8), agre −.005, ce −.007, ce_agree −.007 → fusion choice overfits DL19.
- CE seeds ARE the most precise on MS MARCO (seed precision DL19 .92 vs vprf .88 vs agreement .76; DL20 .90/.87/.61),
  but that does not carry over: CE seeds vs agreement seeds, CE-only nDCG@10: +.002/+.003 on DL19/20 (n.s.),
  −.001 to −.006 on all 7 BEIR (significant on ArguAna, SciDocs).
- Recall: the re-query finds no more new relevant docs than simply CE-scoring dense ranks 201–300
  (e.g. TREC-COVID +21.9 vs +27.8 per query; NFCorpus +1.4 vs +2.0; DL19 +6.9 vs +6.7).
- Side note: MiniLM-MARCO CE is worse than BGE-base dense alone on SciFact, NFCorpus, ArguAna, FiQA, SciDocs.
- **Verdict idea 3: negative.** Replacing agreement with CE verification gives better seeds, but full-corpus PRF
  re-query adds ≤ +.004 nDCG@10 over a budget-matched deeper CE pass, and no seed choice beats any other.
  Consistent with Phases 2a–2c: the bottleneck is not seed quality; a strong CE on a strong dense list is already
  near what PRF can add. Experiments closed → write-up.

## 2026-11-18 — Paper deep-read + released-repo check (for a SIGIR 2027 reproducibility paper)
- User asked for an in-depth analysis of AgreRank, gaps we can surely fill, and a paper. Venue/novelty refresh in
  RESEARCH_LOG.md (target SIGIR 2027 repro track, paper due 11 Feb 2027).
- New gaps 14–16 in research/AGRERANK_GAPS.md: Fig. 4 baseline is RRF without CE in the released per-query script;
  released diagnostic set has 41 queries / 57 relevant chunks (paper: 100 / 145); noise distractors are slot-filled
  templates (sports/weather/finance). Paper's own Table 5: AgreRank w/o CE .536 < Dense .551 (DL22).
- Rerank depth (Phase 2d data, Dense+CE, CE-only): optimum M = 20–50 on DL19/20 / TREC-COVID / Touché, and M ≤ 10
  (i.e. barely reranking) on SciFact, NFCorpus, FiQA, SciDocs, ArguAna; M = 200 is not optimal anywhere.
- SOTA context (web, 2026): reasoning/listwise LLM rerankers (ReasonRank, Rearank, Rank-R1, RankZephyr, RankGPT-4)
  and compact modern CEs (Qwen3-Reranker, jina v3.x, mxbai-large-v2; BEIR ≈ 59–63) are far stronger than MiniLM.
  Proposed: strong-reranker robustness check (does the blend / agreement still matter with a good CE?).

## 2026-11-18 — Phase 3a started: modern rerankers (does AgreRank's effect survive a good reranker?)
- User: fix the base paper, keep experimenting to the best result; asked about Laya ("System 1" ModernBERT decision
  model, Sept 2026): not a retrieval model (zero-shot ≈ chance on its own typed-decision benchmark, RAG relevance
  0.657 acc.), so only an exploratory zero-shot test; the useful idea is a System-1 → System-2 (LLM) cascade (3c).
- Disk: 3.1 GB free → gzipped runs/phase1c/*.txt (476 TREC runs, 5.8 → 1.2 GB; only written by phase1c_eval.py).
- Input: union of top-100 of dense/RRF/AgreRank per query on the 11 pools = 536,371 pairs (139 MB dataset
  `agreprf-phase3`). Rerank depth M = 100 for every system (Phase 2d: shallower is better; paper used 200).
- scripts/phase2c_adaptive_gamma.py: CE_DIR now configurable (default runs/ce_cache, unchanged behaviour).
- Kernel v1 pushed with DRY_RUN = True (20 queries of DL19 + SciFact per model; MiniLM fp16 parity).
- Dry runs: v1 Qwen OOM on long BEIR texts (full-vocab logits) → v2 two workers (one per T4), last-position yes/no
  lm_head rows only; clean. Rates (T4 fp16): bge-m3 202/s DL, 49/s SciFact; Qwen3-0.6B 68 / 21; Qwen3-4B ~8 / 3.8;
  Laya 25/s. MiniLM fp16 vs cached fp32 max |Δ| 4.9e-3. 20-query DL19 sanity (dense top-100, reranker only):
  bge-m3 .767, Qwen3-4B .755, MiniLM .751, Qwen3-0.6B .692, Laya zero-shot .602 (dense alone ≈ .70).
- Full run pushed (v3): max input 512 tokens for all rerankers; time guard skips Qwen3-4B on the large BEIR sets.

## 2026-11-18 — Paper Tables 3/4 re-tested on the authors' released diagnostic set (Mac)
- data/agrerank_diag/: 19 preprocessed papers + qset.json copied from the repo (data only; their code read, not run).
  Their chunker re-implemented (scripts/phase3_diag_consensus.chunk_corpus): 250 tokens → exactly 1,249 chunks
  (paper: 1,249); all 56 relevant ids found (500 tokens → 705 chunks, ids missing). Released qrels: 41 queries,
  57 (query, chunk) pairs / 56 unique chunks — paper claims 100 queries / 145 passages. 20/41 queries name a paper.
- Table 3 (results/phase3_diag_consensus.md), BGE-base instead of text-embedding-3-large, their procedure
  (dense top-500 ∪ BM25 top-500 pool over a 1,249-chunk corpus, top 20 % in both):
  as released 53/57 = 93 % in "both high" (paper 97 %) — BUT the region averages 70 chunks/query with precision
  .020, identical to dense top-70 (.019) → no precision gain at matched size; 62 % of ALL chunks of the named paper
  fall in it. Pool 100 per retriever: 79 %; titles stripped from chunks + queries: 75 %.
- Table 4: their 10,000 distractors are slot-filled templates (23 templates → only 5,677 unique strings).
  Re-test (scripts/phase3_diag_noise.py) with the template noise and with 10,000 SciDocs abstracts (near-domain) —
  running.
- Table 4 re-test done (results/phase3_diag_noise.md; first run killed at session end, rerun with nohup, CE cached in
  data/agrerank_diag/ce_cache_minilm.json). MRR@10 (25 single-chunk q), clean → +10k template noise → +10k SciDocs:
  BM25 .418 → .208 (−50 %) → .353 (−16 %); RRF .401 → .324 → .362; RRF+CE .575 → .575 → .574; Dense+CE same as
  RRF+CE; Dense+CE-blend .507 → .507 → .498; AgreRank .518 → .510 → .516; Dense .304 constant.
  → Paper's claim (RRF+CE −10 % vs AgreRank −2 %) not reproduced: every CE pipeline is noise-immune here; noise only
  hurts the systems without a CE; AgreRank is BELOW RRF+CE / Dense+CE in all three conditions (−.06 MRR, −.02 nDCG).
  Caveat: BGE-base instead of OpenAI embeddings; 41 released queries instead of 100.

## 2026-11-20 — Phase 3a results: modern rerankers (results/phase3a_rerankers.md)
- Kaggle v3 full run: 669 min, 0 errors, 0 non-finite scores. Qwen3-4B skipped FiQA/SciDocs/ArguAna (time guard).
- Mean nDCG@10 over the 10 non-DL19 collections, rerank depth 100, BGE-base pools (paper AgreRank setting = AgreRank
  + sig γ .5 | reranker only on dense | Dense + DL19-tuned fusion | AgreRank + tuned fusion):
  MiniLM-L12 (paper) .515 | .496 | .530 | .523;  bge-reranker-v2-m3 .554 | .532 | .554 | .549;
  Qwen3-Reranker-0.6B .564 | .553 | .572 | .572;  Qwen3-4B (7 coll.) .645 | .640 | .646 | .648.
- AgreRank vs Dense under the same tuned fusion: never significantly better with any reranker; significantly worse
  with bge-m3 on ArguAna and SciDocs (with MiniLM: NFCorpus, ArguAna, SciDocs). With Qwen3-0.6B/4B: no significant
  difference anywhere → the agreement stage is neutral with a good reranker.
- The blend matters less as the reranker improves (tuned fusion − reranker only: MiniLM +.034, bge +.022,
  Qwen-0.6B +.019, Qwen-4B +.006).
- Best open pipeline so far: DL22 .626 (Qwen3-4B + AgreRank tuned) / .620 (Dense tuned) vs paper .627 (OpenAI
  embeddings + MiniLM); DL19 .769, DL20 .757, DL21 .703 (Qwen3-4B, tuned). Over the 10 collections Qwen3-0.6B + Dense
  tuned .572 vs the paper's AgreRank setting .515 (+.057, +11 %).
- Laya (zero-shot System-1): reranker-only .578 / .526 on DL19 / DL20, below dense alone (.70 / .67); with fusion
  ≤ MiniLM. Not useful as a reranker without fine-tuning.

## 2026-11-20 — Phase 3b/3c: System-2 LLM reranker + cascade
- User: "do it" (3b + 3c, then the paper). System 1 = BGE-base dense → Qwen3-Reranker-0.6B, z-fusion γ .7 (best
  all-collection pipeline of 3a). System 2 = RankZephyr-7B (castorini/rank_zephyr_7b_v1_full, fp16 over 2 T4s),
  one listwise window over the System-1 top-20, RankLLM prompt. Collections: DL19–22 + TREC-COVID, Touché,
  NFCorpus, SciFact (933 queries; large BEIR sets too slow at ~15 s/query).
- Dry run v1: DL19 OK (11 s/query, 20/20 ids parsed); SciFact 5.5k-token prompts → degenerate "[ > [" output
  (RankZephyr trained with 4k context) → v2 shrinks passages per query until the prompt ≤ 3,800 tokens: 20/20 ids,
  18 s/query. Full run pushed (kernel `agreprf-phase3b-llm`). Cascade eval: scripts/phase3c_cascade.py.
- Paper draft started: paper/main.tex + refs.bib (acmart sigconf, anonymous review; 4 pp + refs so far).
  acmart installed via `tlmgr --usermode`; hyperxmp is not relocatable → paper/hyperxmp.sty local stub (PDF
  metadata only). Every number in the draft is taken from results/*.md; the "19/21 pools within ±.01" claim
  checked against results/phase1e_summary.md (exceptions: DL21 bge-large +.012, DL21 stella +.018).
  Section "Fast and Slow Rerankers" is a TODO until Phase 3b/3c results arrive.

## 2026-11-24 — Phase 3b/3c results (results/phase3c_cascade.md)
- RankZephyr-7B full run: 250 min, 933 queries, 0 errors; 20/20 ids parsed everywhere except NFCorpus (mean 16.4;
  missing ids appended in System-1 order). 11–19 s/query on 2 × T4.
- System 1 (BGE → Qwen3-Reranker-0.6B, z .7) → System 2 (RankZephyr on top-20), nDCG@10: DL19 .732 → .753 (n.s.),
  DL20 .713 → .771 (p<.001), DL21 .679 → .724 (p=.004), DL22 .583 → .638 (p<.001), TREC-COVID .873 → .904
  (p=.017), Touché .300 → .325 (n.s.), NFCorpus .399 → .400, SciFact .782 → .782. Mean over the 7 non-DL19
  collections .618 → .649. DL22 .638 is above the paper's .627 (text-embedding-3-large) with open models only.
- Cascade (escalate a share of queries to System 2; predictor direction fixed on DL19), mean over 7 collections:
  @30 % random .628, bd_ov20 .630, s1_std .630, s1_dense_tau .631, s1_gap .627, oracle .662; @50 % random .634,
  best .637, oracle .669. → No label-free predictor (agreement or reranker confidence) beats random by more than
  +.003; oracle shows +.03 headroom at 30 %. Same pattern as M4 / per-query γ: the signal correlates with difficulty
  but not with *where the expensive step helps*.
- 2026-11-24, user chose option 4: RankZephyr also on FiQA (648 q), SciDocs (1,000), ArguAna (1,406). ~15 GPU h >
  one 12 h session → dataset `agreprf-phase3b2` (System-1 top-20, 72 MB) and two kernels run in parallel:
  `agreprf-phase3b2a-llm` (FiQA + SciDocs) and `agreprf-phase3b2b-llm` (ArguAna); notebook gained ONLY = [...].
  phase3c_cascade.py now accepts extra run dirs: `python scripts/phase3c_cascade.py runs/kaggle_3b/phase3b
  runs/kaggle_3b2a/phase3b runs/kaggle_3b2b/phase3b`.
- 2026-11-25, large-BEIR RankZephyr batch DONE (both kernels complete, no errors; FiQA 648/648, SciDocs 1000/1000
  in 514 min; ArguAna 1406/1406 in 483 min; ≈20/20 ids parsed). Outputs: runs/kaggle_3b2a, runs/kaggle_3b2b.
  S1 → S2 nDCG@10: FiQA .450 → .450 (n.s.), SciDocs .230 → .221 (p .005), ArguAna .711 → .590 (p<.001, 101 W/489 L).
  ArguAna = counter-argument task + long queries (median 174 words, twice in prompt → passages truncated).
  10 test collections: S1 .572 → S2 .580. Cascade @30 %: random .575, predictors .575–.576, oracle .611;
  @50 %: random .576, best .579, oracle .616 → escalation predictors still ≈ random. results/phase3c_cascade.{md,json}.
  Paper Table tab:s2 now 11 columns + text updated; rebuilds (5 pp).
  Gotchas: source scripts/env.sh first (wrong JDK → UnsupportedClassVersionError); kaggle CLI is .venv/bin/kaggle,
  one download stalled → rerun with a timeout. A python str.replace with an empty match corrupted main.tex
  (inserted text between every char) — restored exactly by removing the inserted copies; use Edit for tex changes.
- 2026-11-25, paper expanded (user: "1 and 3", NOT 2 — no code release; the started release agent was stopped
  before writing anything). Added: Related Work (fusion, dense PRF, QPP/selective, rerankers, reproducibility;
  6 new bib entries), implementation/compute paragraph, Table tab:beir (BEIR pool mode), table* tab:rrfull
  (per-collection modern rerankers), tab:fbprec (size-matched precision k=10), tab:fbstr (RM3 strength, 5-fold CV),
  tab:ceprf (CE-verified feedback), Figure fig:cascade (scripts/paper_fig_cascade.py → paper/figs/cascade.pdf),
  discussion paragraphs (what agreement is good for; threats to validity). Abstract mentions LLM losses on
  ArguAna/SciDocs. Variant-difference claim corrected ≤0.03 → ≤0.04 (ArguAna .435 vs .399). Builds: 7 pages,
  references from p. 6, no overfull boxes. Proofread (independent agent, numbers vs results/) in progress.
- 2026-11-25, proofread done (independent agent cross-checked every table vs results/: all match except tab:s2 marks).
  BUG FOUND & FIXED: Phase 2d ArguAna lists contained the query's own document (dense top-1 for 98 % of queries;
  Pyserini official runs drop it). scripts/phase2d_eval.py now drops docid == qid from d0/union → ArguAna dense
  .453 → .638 (Pyserini .636); CE-only mean Δ vs D+CE@300 now +.0027…+.0040 (was +.0025…+.0038); tuned: vprf +.0043,
  others −.0063…−.0092. Conclusions unchanged. Caveat: kernel-side seeds for ArguAna could include the query doc.
  Other phases use Pyserini runs/pools → unaffected.
  Paper fixes: tab:s2 now Holm over 11 (TREC-COVID p .017 no longer †), collection order unified; abstract fusion
  claim 2–7 pts on DL20–22, Qwen3 swap .515→.564 (.572 tuned); C4 "≤2 %"; consensus share 27–97 % on BEIR; MiniLM
  worse than BGE on 7/7; +3.2…+43 % (n.s. Touché); oracle headroom up to +0.13; BM25: rank_bm25 gives exactly the
  paper's .254/.132 on DL21/22; abbreviations defined; CCS concepts + figure \Description; bib: Fusion Tax and Chifu
  authors verified on the web, C-Pack→SIGIR'24, M3→Findings ACL'24, full author lists, ACM publisher fields.
  Not done (need decisions/sources): citations for rank_bm25, FAISS, gte, Stella, RankLLM, Laya; abstract ~330 words.
- 2026-11-25, open points closed: citations added for rank_bm25 (Zenodo 10.5281/zenodo.4520057), FAISS (Johnson+ 2021),
  gte (Li+ 2023), Stella (Zhang+ 2025, arXiv 2412.19048), RankLLM (SIGIR'25, 10.1145/3726302.3730331), ModernBERT,
  Laya (model card only — no paper; text now notes the card says it is not meant for zero-shot use), Sentence-BERT for
  the MiniLM checkpoint. Abstract rewritten 338 → 262 words. Builds clean, 7 pages.
- 2026-11-26, Phase 4 (user: "try FAISS / approximate indexes, on Kaggle T4s, see if anything improves").
  Clarified: FAISS is the search library, not an embedder; all earlier full-corpus runs used exact (flat) search.
  New src/agreprf/ann.py (index_factory builds: HNSW<M>, IVF<nlist>{Flat,SQ8,PQ<m>}; nlist 0 → 4√N; set_param =
  efSearch/nprobe; agre_seeds identical to phase2d; gate; paper blend Eq. 6; drop_self for ArguAna) +
  tests/test_ann.py (12 pass; faiss 1.16 forbids attaching attrs to index objects → use index_factory).
  Kernel kaggle/phase4_ann.py → agreprf-phase4-ann (inputs agreprf-phase2d + new agreprf-phase4 = src + Phase 2d CE
  logits, 51 MB). Per collection × variant: Dense, D+CE@200, D+CE-blend, AgreRank (seeds from this index's dense
  list, re-query same index, gate), AgreRank+CE (γ .5), VPRF; overlap with exact; ms/query; index MB.
  BEIR: exact, HNSW32 ef200/800, HNSW16 ef200, IVF-Flat np 1/8/64, IVF-SQ8 np 8/64, IVF-PQ96 np 8/64, IVF-PQ48 np 64.
  MS MARCO (DL19/20): exact, IVF4096-SQ8/PQ96 np 8/64, PQ48 np 64 (HNSW/IVF-Flat need 27 GB RAM → excluded).
  Dry run (SciFact+NFCorpus, 8 q, 3 variants) pushed 2026-11-26.
- 2026-11-26, Phase 4 run a: dry run OK (3.3 min). Full run: all 7 BEIR × 12 variants done (72 min); kernel DIED
  (no traceback → likely RAM) ~1 min into building IVF4096-SQ8 on MS MARCO, after DL19 exact. Outputs
  runs/kaggle_4/phase4; scripts/phase4_eval.py → results/phase4_ann.{md,json}.
  BEIR findings: no ANN variant improves any system. HNSW32 ef200: −0.001 mean; ef800: −0.000; IVF np64 / SQ8 np64:
  −0.001 Dense (4× smaller with SQ8); IVF np1: −0.13; PQ96 np64: Dense −0.020 but D+CE +0.002, blend −0.008;
  PQ48: Dense −0.056. "Significant gains" only for D+CE on ArguAna/SciDocs under coarse indexes = artefact of the
  weak MiniLM CE (ArguAna D+CE .303 → .364 with nprobe 1, still far below Dense .638).
  NEW: full-corpus exact TREC-COVID: AgreRank+CE .844 vs Dense+CE-blend .801 (p<.01; pool mode was n.s.), stable
  under HNSW/IVF. Elsewhere Δ(A−bl) ≈ 0. DL19 exact full: Agre+CE .738 vs blend .728 (n.s.), D+CE .752.
  Caveat found: AgreRank's gate uses exact vectors → partly undoes PQ error; Dense had no exact re-scoring.
  Run b (kernel v3, out dir phase4b): MS MARCO first, one index in RAM at a time (built once, shared by DL19/20,
  freed), add chunk 100k, analytic size (no serialize copy), memory logging (rss/cgroup/avail); BEIR exact + PQ
  only; new control metrics dense_refine and dense_refine_ce_blend (ANN top-200 re-scored with exact vectors).
- 2026-11-27, Phase 4 run b also died: memory log showed rss 29.5 GB / cgroup 30.5 GB of 31 BEFORE the first
  MS MARCO build — the faiss IO_FLAG_MMAP view of the 27 GB flat index keeps every page touched by the exact
  passes resident. Saved anyway: DL19/DL20 exact incl. refine metrics (runs/kaggle_4b/phase4b). Also: index
  download took 36.5 min this time (9 min in run a).
  Fix (run c, kernel v4, out phase4c): ann.FlatReader — plain pread of contiguous slices + posix_fadvise DONTNEED,
  single-row preads for fancy indexing; vectors = last ntotal·d float32 of the IndexFlat file (unit-tested against
  a written IndexFlatIP, 13 tests pass). Kernel asserts the dataset has FlatReader.
- 2026-11-27, Phase 4 run c COMPLETE (85 min, no errors; MS MARCO peak rss 13 GB with FlatReader). Outputs
  runs/kaggle_4c/phase4c (kaggle CLI download stalled once → retried with a 200 s timeout loop).
  python scripts/phase4_eval.py runs/kaggle_4/phase4 runs/kaggle_4c/phase4c → results/phase4_ann.{md,json}
  (eval now merges runs and has the controls D-ref = ANN top-200 re-scored with exact vectors, D-ref+bl).
  Findings: NO ANN variant improves any system on any collection (only † "gains": D+CE on ArguAna/SciDocs under
  coarse IVF = weak-CE artefact). BEIR: HNSW / IVF np64 / SQ8 np64 ≈ exact (−0.001); PQ96/PQ48 + exact re-scoring
  ≈ exact (D-ref −0.001), i.e. 30–60× smaller at no loss if the top-200 is re-scored. AgreRank's apparent PQ
  robustness = its exact-vector gate: with the refine control D-ref+bl (−0.0015/−0.0005) beats Agre+CE
  (−0.007/−0.009). MS MARCO IVF4096 (nprobe ≤ 64 = 1.6 % of lists) loses 0.03–0.14 on DL19/20 for every system;
  exact re-scoring cannot fix the recall loss; nlist/nprobe would need tuning (or HNSW, impossible in 31 GB RAM).
  Exact full-corpus Agre+CE − D+CE-blend: TREC-COVID +0.0425 (p = .0003, Holm×9 ≈ .003) — only significant one;
  DL19 +0.010 (.37), DL20 +0.007 (.36), others |Δ| ≤ .003. Plain D+CE remains best on DL19/20 (.752/.742).
- 2026-11-27, paper: new paragraph "Full-corpus AgreRank and approximate indexes" (Generalizability) + Table tab:ann
  (mean Δ vs exact, BEIR 7 and DL19/20: Dense, D-bl, D-ref+bl, A+CE; size ratio), contribution (7), limitation
  (MS MARCO IVF not tuned beyond 4096 lists / 64 probes), one abstract sentence. TREC-COVID seed precision quoted as
  0.83 vs 0.06–0.28 (phase2d agre seeds; earlier chat said .31 — corrected). Builds: 8 pages, refs from p. 7.

## 2026-11-28 — Bottleneck review of all phases (user: "I failed to improve AgreRank; find bottlenecks")
- Cross-collection check on existing results (phase4 exact full-corpus Δ = Agre+CE − Dense+CE-blend vs phase2d agreement
  seed precision): TREC-COVID P .83 → +.0425 (p .0003); DL19 .76 → +.010; DL20 .61 → +.007; Touché .28 → −.003;
  NFCorpus .26 → −.001; SciDocs .08 → +.000; FiQA .07 → −.002; SciFact .07 → −.003; ArguAna .06 → +.000.
  Spearman ρ = .59 (n = 9, p = .096): the only positive deltas are the three collections with seed precision > .6.
- Diagnosis given to user: (1) expansion targets recall, but nDCG@10 here is limited by ranking, not recall (Phase 2d:
  re-query docs almost never reach the CE top-10; ≤ +.004 over budget-matched deeper CE); (2) most collections have ~1
  relevant doc/query → seeds imprecise (.06–.28) → centroid expansion has nothing to move toward; (3) per-query
  label-free controllers (Kendall τ .2–.3) too weak in 4 separate tests despite oracle headroom +.03–.11; (4) tuning on
  DL19 (43 q) overfits (Phase 2d tuned fusion); MDE ≈ .03 at n ≈ 50; (5) reranker quality dominates (.515 → .645).
- Suggested next steps (none guaranteed): A. characterise the regime where expansion helps (many-relevant collections,
  recall/MAP metrics; DBPedia-entity untested); B. label-free per-collection choice of reranker trust / depth (existing
  TODO item; Phase 2c shows +.04 per-collection headroom with labels); C. tune on a larger query set (MS MARCO dev or
  pooled DL19–22); D. keep the strong-reranker pipeline as the "best system" result. Awaiting user's choice.

## 2026-11-28 — Phase 5 started: label-free per-collection calibration (user: "create the upgraded pipeline, use Kaggle")
- Idea (option B of the bottleneck review): per-QUERY label-free control failed 4× but per-COLLECTION tuning with
  labels gains ~.04 (Phase 2c) and the large failures are collection-level. Choose (reranker ∈ {MiniLM-L12,
  Qwen3-Reranker-0.6B}, depth M ∈ {10,20,50,100}, z-fusion weight γ ∈ {.1…1}) per collection WITHOUT labels, on
  synthetic queries: Qwen2.5-7B-Instruct (fallback 3B) writes one query per sampled corpus document, with 4 real
  (unlabelled) queries of the collection as style exemplars; source doc = only positive; selection metric RR@10.
- Pipeline evaluated: BGE-base exact full-corpus dense top-100 → reranker → z-fusion (as Phase 3a's best), per
  collection config from the synthetic set. Baselines: dense, MiniLM γ1 / γ.5, Qwen γ.7, single config tuned with
  labels on DL19 (earlier protocol), per-collection oracle (labels; upper bound).
- Code: src/agreprf/calib.py (order / grid / perf / select incl. 1-SE rule; tests/test_calib.py, 9 tests; suite 49 pass;
  bug caught by test: non-finite reranker scores tied with the minimum instead of ranking below it),
  scripts/phase5_prepare_kaggle.py → dataset `agreprf-phase5` (89 MB: src + Phase 2d MiniLM logits + Phase 3a Qwen
  scores as caches), kaggle/phase5_calib.py → private kernel `agreprf-phase5-calib` (T4 ×2; attaches agreprf-phase2d +
  agreprf-phase5), scripts/phase5_eval.py → results/phase5_calib.{md,json}.
- Design details: synthetic queries per CORPUS (DL19/20 share the MS MARCO set, 200 per corpus); one exact pass per
  index for real + synthetic queries; ArguAna self-hit dropped (qid == docid) for real queries only on ArguAna;
  generation saved before retrieval (synq_<corpus>.json); time guard on reranker jobs; outputs saved per collection.
- Known risks: synthetic queries may not match real ones where the relevance relation is unusual (ArguAna =
  counter-arguments); single-positive synthetic qrels on many-relevant collections (TREC-COVID); prior art to check
  before claiming novelty: LLM/synthetic-query-based dense-retriever selection (Khramtsova et al., SIGIR 2023/2024).
- Kernel v1 pushed with DRY_RUN = True (SciFact + NFCorpus, 6 synthetic + 8 real queries each). Not run on CPU locally
  (user preference): pyflakes + py_compile + unit tests only.
- 2026-11-28, Phase 5 dry run v1 (5.4 min, errors {}): Qwen2.5-7B loaded; BGE query parity cos 1.000; dense top-10
  = official run (1.000); caches hit (MiniLM 1.0; Qwen .67 SciFact / .29 NFCorpus → the rest is scored).
  **Problem found:** synthetic queries were trivial for dense search — source doc at rank 1 for 12/12 (RR@10 1.0 on
  both corpora); rerankers looked worse than dense (SciFact .92), while on the 8 real queries Qwen-only beats dense
  (.87 vs .70). phase5_eval.py on the dry outputs (plumbing test, then deleted) selected "no reranker" on both →
  regret .16 (SciFact). Cause: queries written while reading the document reuse its terms.
  Fix: a second "hard" style per document (user who has not seen the doc, own words, avoid distinctive terms); eval
  selects on std / hard / both separately. Dry run v2 pushed to check hard queries are harder.
- 2026-11-28, Phase 5 dry run v2 (7.6 min, errors {}): "hard" queries are paraphrases (e.g. SciFact claim → "What
  factors influence serum human chorionic gonadotropin levels in pregnant women?") but only slightly harder: dense
  RR@10 .92 vs 1.0 (std), 6 queries per corpus. Style drift: SciFact hard queries become questions (real = claims).
  Added label-free difficulty matching (calib.match_weights: re-weight synthetic queries so their dense top-1 score
  distribution matches the real queries'; quantile bins of the real feature; 2 new tests, 11 pass) → eval variants
  hard+match, both+match. Plumbing test on dry v2 outputs (deleted after): checked a suspicious equal value
  (SciFact qwen M=10 = dense .704) per query — correct: relevant docs at ranks 1/2 or ≥ 17, so M = 10 changes nothing.
- Full run pushed (kernel v3, DRY_RUN = False, 200 docs × 2 styles per corpus, 7 corpora, 9 collections).
- 2026-11-28, **Phase 5 full run done** (kernel v3, 497 min, errors {}, Qwen2.5-7B generator; 200 docs × {std, hard}
  per corpus; real-query dense top-10 = official runs ≥ .996). `python scripts/phase5_eval.py runs/kaggle_5/phase5`
  → results/phase5_calib.{md,json}. Mean nDCG@10 over the 8 test collections (DL19 excluded = tuning set):
  dense .513 | MiniLM γ1 .464 | **fixed config tuned with labels on DL19 = (MiniLM, 100, .8) .498** | Qwen-0.6B z γ.7
  .560 | syn-std .547 | **syn-hard .565** | syn-both .563 | syn-hard+match .556 | syn-both+match .564 | oracle .569.
  - Every synthetic variant beats dense (+.034…+.053) and the DL19-tuned fixed config (+.049…+.068, 7–8/8 positive;
    ArguAna +.27: DL19 picks MiniLM, which collapses there). Synthetic selection picks MiniLM on MS MARCO and Qwen on
    BEIR, i.e. the right reranker per collection without labels.
  - vs the strong fixed baseline Qwen γ.7: −.013…+.006 (syn-hard +.006, 5/8 positive; DL20 +.037†, TREC-COVID
    +.023†, SciDocs −.013†). Caveat: Qwen-0.6B was chosen as THE Phase 3a pipeline after seeing all collections
    (γ .7 tuned on DL19), so that baseline uses hindsight. Headroom of per-collection tuning over it is only .009
    (oracle .569) → syn-hard captures ~half of it.
  - "std" queries are the worst variant (regret up to .054 on DL20, .045 SciFact): easy queries mislead, as the dry
    run predicted. Difficulty matching (+match) does not help on average (hard+match: TREC-COVID regret .080).
  - Proxy quality (Spearman of synthetic vs real mean over the ~81 configs): .5–.85 on most sets with hard/both;
    weak on SciDocs (.03–.24; citation-prediction task).
  - Caveats: 8 variants/rules compared, no primary pre-registered → report all; one generation seed; RR@10 on a single
    positive as selection metric. Prior art to check: LARMOR (Khramtsova et al., SIGIR 2024 — LLM pseudo-queries to
    rank dense retrievers) and Khramtsova et al. 2023 (dense retriever selection).

## 2026-11-29 — Course submission prepared (deadline 3 Dec: GitHub repo link + report PDF)
- report/report.tex → report/report.pdf (IEEE two-column conference format at the user's request, 9 pp): reproduction (C1–C6), extension 1 (agreement as PRF
  signal, RQ1–RQ3), extension 2 (rerankers, ANN, cascade), bottleneck analysis, Phase 5 as the new method, appendix
  with repo map. Bib = paper/refs.bib + LARMOR, Khramtsova 2023, InPars, Promptagator, Qwen2.5, IIR, nDCG, BM25.
- New: scripts/phase5_metrics.py → results/phase5_metrics.md (MRR@10, R@10, MAP@100 for the main Phase 5 systems;
  mean over 8 test sets: syn-hard .565/.670/.430/.367 vs DL19-tuned .498/.601/.375/.315, oracle .569/.673/.433/.368).
  scripts/report_fig_phase5.py → report/figs/phase5.pdf.
- README.md written; .gitignore extended (kaggle/*_input, hs_err logs, course syllabus PDF, LaTeX build files,
  paper/ = anonymous SIGIR draft kept out of the public repo). 51 tests pass.
- Open: teammate names / IDs on the title page (macros \teammembers, \repourl at the top of report.tex); repo
  visibility (earlier decision: no public code release for the SIGIR paper) — waiting for the user before pushing.
- 2026-12-03: pushed to https://github.com/DevrG03/IT550-AgreRank-Study (private; the GitHub login is DevrG03, not Devrajsinh-Gohil). Report URL corrected and rebuilt.
- 2026-12-03: repo made public at the user's request (overrides the earlier no-public-release decision for the course).
