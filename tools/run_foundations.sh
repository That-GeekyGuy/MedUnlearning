#!/usr/bin/env bash
# Purpose: run every project 1 stage on the GPU server from a frozen copy of the shipped commit, cell by cell, resumably.
# Inputs: the synced tree in /workspace/v2 (with COMMIT), configs/foundations.yaml, the venv /workspace/v2/.venv; optional SEEDS (default "0 1 2").
# Outputs: /workspace/v2/data/runs/foundations/{code-<commit>,results,...}; logs in /workspace/v2/data/runs/logs/; rerunning skips finished units.
# Claims: B1, S1, C1 (produces their result files).
# Spec: M1-M8 via mu.cli
# Start detached:  tmux new -d -s found 'bash /workspace/v2/tools/run_foundations.sh'
set -euo pipefail

SRC=/workspace/v2
RUN=$SRC/data/runs/foundations
LOGS=$SRC/data/runs/logs
COMMIT=$(cat "$SRC/COMMIT")
CODE=$RUN/code-$COMMIT
mkdir -p "$RUN" "$LOGS"
if [ ! -f "$CODE/COMMIT" ]; then  # frozen copy: a later sync of /workspace/v2 cannot change a running job's code or commit
  mkdir -p "$CODE.tmp"
  (cd "$SRC" && tar --exclude=./.venv --exclude=./data/cache --exclude=./data/features --exclude=./data/torch \
     --exclude=./data/runs --exclude=./data/gt_v2.csv --exclude=./.uv-cache --exclude=./.incoming -cf - .) | tar -xf - -C "$CODE.tmp"
  mv "$CODE.tmp" "$CODE"
fi
cd "$CODE"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_HOME=$SRC/data/torch
CFG=configs/foundations.yaml

stage() {  # stage <log name> <args...>
  local log=$LOGS/$1.log; shift
  echo "$(date -u +%FT%TZ) start $* (commit $COMMIT)" >> "$log"
  "$SRC/.venv/bin/python" -m mu.cli "$@" --config "$CFG" >> "$log" 2>&1
  echo "$(date -u +%FT%TZ) done  $*" >> "$log"
}

stage data fetch-check
stage data fingerprint
stage data cache
stage data features
stage data partition
for s in ${SEEDS:-0 1 2}; do
  for m in iid non_iid; do
    for st in train merge evaluate revoke; do
      stage "seed${s}_${m}" "$st" --seed "$s" --mode "$m"
    done
  done
done
stage compare compare
echo "$(date -u +%FT%TZ) all stages finished" >> "$LOGS/data.log"
