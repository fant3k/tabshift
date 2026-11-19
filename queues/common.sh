#!/bin/bash
# Shared helpers for the run queues. Usage: source common.sh <threads> <log-name>
set -eo pipefail
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${TABSHIFT_ROOT:-/data/tabshift}"
export TABSHIFT_ROOT="$ROOT"
cd "$ROOT"
mkdir -p logs results
THREADS=$1
LOG=logs/$2.log
PY="${PYTHON:-$ROOT/.venv/bin/python}"
# Each queue gets a fixed share of the 12 CPU threads. Unbounded OpenMP pools in parallel
# processes oversubscribe the CPU and slowed LightGBM down about seventeenfold in a first round.
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS OMP_WAIT_POLICY=PASSIVE
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # several GPU queues share 12 GB

logged() {
  local script=$1
  shift
  "$PY" "$CODE/$script.py" "$@" >> "$LOG" 2>&1 || {
    local rc=$?
    echo "FAILED $script $* (exit $rc, see $LOG)" | tee -a "$LOG" >&2
    return "$rc"
  }
}
run()  { logged run --threads "$THREADS" "$@"; }
tune() { logged tune --threads "$THREADS" "$@"; }
wait_gpu() { nvidia-smi > /dev/null || { echo "GPU unavailable" >&2; return 1; }; }
wait_type() {
  if [[ "$1" != Win64 && ( ! -s "types/$1/meta_train.parquet" || ! -s "types/$1/meta_test.parquet" ) ]]; then
    echo "Missing prepared data for $1. Run queues/vec.sh first." >&2
    return 1
  fi
}
T=results/tuning
SEEDS5="0 1 2 3 4"
SEEDS3="0 1 2"
TYPES="Win32 Dot_Net APK ELF PDF"

# Everything for one model: tuning and five seeds on Win64 for the long-gap split with
# temporal and with random validation, the same for the official split, then three seeds on
# each other file type with the Win64 long-gap settings. tune.py and run.py skip finished work.
pipeline() {
  local m=$1 official_trials=$2
  tune --model $m --split longgap --trials 25
  for s in $SEEDS5; do run --model $m --split longgap --seed $s --params $T/${m}_longgap.json; done
  tune --model $m --split longgap --val random --trials 25
  for s in $SEEDS5; do run --model $m --split longgap --val random --seed $s --params $T/${m}_longgap_randval.json; done
  tune --model $m --split official_tune --trials "$official_trials"
  for s in $SEEDS5; do run --model $m --split official --seed $s --params $T/${m}_official_tune.json; done
  for ds in $TYPES; do
    wait_type $ds
    for s in $SEEDS3; do run --model $m --dataset $ds --split longgap --seed $s --params $T/${m}_longgap.json; done
  done
  echo "PIPELINE_DONE $m" >> "$LOG"
}
