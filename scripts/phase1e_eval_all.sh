#!/bin/bash
# Phase 1E: evaluate every (topic, encoder) pool + DL22 bge-large cut500; skips configs whose results JSON exists.
cd "$(dirname "$0")/.." && source scripts/env.sh >/dev/null 2>&1
mkdir -p runs/logs
run() {  # tag args...
  local tag=$1; shift
  [ -f results/phase1c_${tag}.json ] && { echo "skip $tag"; return; }
  echo "== $tag $(date +%H:%M)"
  python scripts/phase1c_eval.py "$@" > runs/logs/1e_${tag}.log 2>&1 || echo "FAIL $tag"
}
for t in dl19-passage dl20-passage dl21-passage dl22-passage; do
  for e in bge-base bge-large gte-large stella-400m qwen3-4b; do
    [ $e = bge-base ] && { [ $t = dl19-passage ] || [ $t = dl20-passage ]; } && continue
    run $t.$e --topics $t --encoder $e
  done
done
run dl22-passage.bge-large.cut500 --topics dl22-passage --encoder bge-large --cut 500
echo ALLDONE
