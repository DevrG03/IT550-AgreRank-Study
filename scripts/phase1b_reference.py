"""Phase 1B: reproduce Pyserini 2CR reference runs and compare with configs/reference_2cr.json.

Runs exactly the 2CR commands (same index, flags, query prefix) and evaluates with the same trec_eval flags.
Existing run files are reused, so the script can be re-run safely.

    source scripts/env.sh
    python scripts/phase1b_reference.py --group msmarco            # BM25, BM25+RM3 on DL19/20 (Mac)
    python scripts/phase1b_reference.py --group beir               # BM25 flat + BGE-base faiss on 7 BEIR sets (Mac)
    python scripts/phase1b_reference.py --group msmarco-dense      # BGE-base faiss on DL19/20 (Kaggle: 25 GB index)
    python scripts/phase1b_reference.py --group beir --dry-run     # print commands only
"""
import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFS = json.loads((ROOT / "configs" / "reference_2cr.json").read_text())
RUNS = ROOT / "runs" / "phase1b"
OUT = ROOT / "results" / "phase1b_reference.json"

DL_FLAGS = {"MAP": "-c -l 2 -m map", "nDCG@10": "-c -m ndcg_cut.10", "R@1K": "-c -l 2 -m recall.1000"}
BEIR_FLAGS = {"nDCG@10": "-c -m ndcg_cut.10", "R@100": "-c -m recall.100", "R@1000": "-c -m recall.1000"}
BGE_PREFIX = "Represent this sentence for searching relevant passages:"
THREADS, BATCH = 8, 64

OK_TOL, OKISH_TOL, CLOSE_TOL = 5e-5, 5e-4, 2e-3   # OK = same 4th decimal; 2CR "OKish" = 0.0005; >0.002 = investigate


def jobs(group: str):
    """Yield (name, topic_or_dataset, run_path, command, qrels_key, flags, expected)."""
    if group in ("msmarco", "msmarco-dense"):
        conds = ["bm25-default", "bm25-rm3-default"] if group == "msmarco" else ["bge-base-en-v1.5.faiss-flat.pytorch"]
        for cond in conds:
            ref = REFS["msmarco-v1-passage"][cond]
            for topic in ("dl19-passage", "dl20-passage"):
                run = RUNS / f"run.msmarco-v1-passage.{cond}.{topic}.txt"
                cmd = (ref["command"].replace("${sparse_threads}", str(THREADS)).replace("${dense_threads}", str(THREADS))
                       .replace("${sparse_batch_size}", str(BATCH)).replace("${dense_batch_size}", str(BATCH))
                       .replace("$topics", topic).replace("$output", str(run)))
                yield cond, topic, run, cmd, topic, DL_FLAGS, ref["scores"][topic]
    elif group == "beir":
        for cond in ("bm25-flat", "bge-base-en-v1.5.faiss"):
            ref = REFS["beir"][cond]
            for ds, exp in ref["scores"].items():
                run = RUNS / f"run.beir.{cond}.{ds}.txt"
                prefix = f'"{BGE_PREFIX}"' if (cond == "bge-base-en-v1.5.faiss" and ds not in ("quora", "arguana")) else '""'
                cmd = (ref["command"].replace("${sparse_threads}", str(THREADS)).replace("${dense_threads}", str(THREADS))
                       .replace("${sparse_batch_size}", str(BATCH)).replace("${dense_batch_size}", str(BATCH))
                       .replace("${dataset}", ds).replace("${query_prefix}", prefix).replace("$output", str(run)))
                yield cond, ds, run, cmd, f"beir-v1.0.0-{ds}-test", BEIR_FLAGS, exp
    else:
        raise ValueError(group)


def run_with_retry(cmd, tries: int = 3, **kw):
    """Network hiccups (GitHub metadata fetch at Pyserini start-up) surface as a non-zero exit: retry."""
    for i in range(1, tries + 1):
        try:
            return subprocess.run(cmd, check=True, **kw)
        except subprocess.CalledProcessError:
            if i == tries:
                raise
            print(f"   ! attempt {i} failed, retrying", flush=True)


def trec_eval(flags: str, qrels: str, run: Path) -> float:
    cmd = [sys.executable, "-m", "pyserini.eval.trec_eval", *flags.split(), qrels, str(run)]
    out = run_with_retry(cmd, capture_output=True, text=True).stdout
    m = re.search(r"^\S+\s+all\s+([0-9.]+)\s*$", out, re.M)
    if not m:
        raise RuntimeError(f"cannot parse trec_eval output:\n{out}")
    return float(m.group(1))


# In-process evaluation (decision 2026-11-15): ir_measures → pytrec_eval (the C trec_eval), same settings as the 2CR
# trec_eval flags above. Each Java trec_eval call costs a JVM start + two slow GitHub metadata fetches (> 1 min here).
# The first job of every invocation is cross-checked against Java trec_eval for nDCG@10.
_QRELS = {}


def _measure(metric: str, dl: bool):
    """trec_eval flags → ir_measures: DL uses -l 2 (relevant = grade >= 2) for MAP and recall; BEIR uses grade >= 1."""
    from ir_measures import AP, R, nDCG
    dl_map = {"MAP": AP(rel=2), "nDCG@10": nDCG @ 10, "R@1K": R(rel=2) @ 1000}
    beir_map = {"nDCG@10": nDCG @ 10, "R@100": R @ 100, "R@1000": R @ 1000}
    return (dl_map if dl else beir_map)[metric]


def evaluate(metrics, qrels_key: str, run: Path, dl: bool) -> dict:
    import ir_measures
    from pyserini.search import get_qrels_file
    if qrels_key not in _QRELS:
        _QRELS[qrels_key] = list(ir_measures.read_trec_qrels(get_qrels_file(qrels_key)))
    ms = {m: _measure(m, dl) for m in metrics}
    agg = ir_measures.calc_aggregate(list(ms.values()), _QRELS[qrels_key], ir_measures.read_trec_run(str(run)))
    return {m: float(agg[x]) for m, x in ms.items()}


def verdict(got: float, exp: float) -> str:
    d = abs(got - exp)
    return "OK" if d <= OK_TOL else "OKISH" if d <= OKISH_TOL else "CLOSE" if d <= CLOSE_TOL else "FAIL"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=["msmarco", "msmarco-dense", "beir"])
    ap.add_argument("--only", default=None, help="restrict to one topic/dataset")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)

    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    crosschecked = False
    for cond, key, run, cmd, qrels, flags, exp in jobs(args.group):
        if args.only and key != args.only:
            continue
        print(f"\n== {cond} / {key}\n{cmd}", flush=True)
        if args.dry_run:
            continue
        if not run.exists() or run.stat().st_size == 0:
            tmp = run.with_suffix(".partial")          # only a finished search is renamed to the real run file
            tmp.unlink(missing_ok=True)
            run_with_retry(shlex.split(cmd.replace("python -m", f"{sys.executable} -m", 1).replace(str(run), str(tmp))))
            tmp.rename(run)
        row = {}
        scores = evaluate(list(flags), qrels, run, dl=(flags is DL_FLAGS))
        if not crosschecked:
            java = trec_eval(flags["nDCG@10"], qrels, run)
            assert abs(java - scores["nDCG@10"]) <= OK_TOL, f"ir_measures {scores['nDCG@10']} != trec_eval {java}"
            print(f"   cross-check nDCG@10: ir_measures {scores['nDCG@10']:.4f} == trec_eval {java:.4f}", flush=True)
            crosschecked = True
        for metric in flags:
            got = scores[metric]
            row[metric] = {"got": got, "expected": exp.get(metric), "verdict": verdict(got, exp[metric]) if metric in exp else "n/a"}
            print(f"   {metric:8s} got {got:.4f}  expected {exp.get(metric)}  -> {row[metric]['verdict']}", flush=True)
        results.setdefault(cond, {})[key] = row
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(results, indent=2))
    if not args.dry_run:
        print(f"\nsaved {OUT}")


if __name__ == "__main__":
    main()
