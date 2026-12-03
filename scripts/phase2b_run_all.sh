#!/bin/bash
# Phase 2b: RM3 sweep on all collections, 2 parallel queues (8 GB Mac: max 2 JVMs). Resumable (skips saved results).
cd "$(dirname "$0")/.." && source scripts/env.sh >/dev/null 2>&1
mkdir -p runs/logs
q() { for c in "$@"; do python scripts/phase2b_rm3_sweep.py $c 2>&1 | grep -v -E "WARN|Redirects|SLF4J"; done; }
q dl19-passage dl20-passage beir:trec-covid beir:webis-touche2020 > runs/logs/2b_q1.out &
q beir:nfcorpus beir:fiqa beir:scidocs beir:arguana > runs/logs/2b_q2.out &
wait; echo ALLDONE > runs/logs/2b_done
