#!/bin/bash
# Run one model per invocation so CPU LightGBM can share the machine with CUDA XGBoost.
set -euo pipefail
model=${1:?usage: second_origin.sh lgbm|xgb}
extra='{}'
case "$model" in
  lgbm) threads=7; splits=(origin2) ;;
  xgb) threads=4; splits=(origin1 origin2); extra='{"device": "cuda"}' ;;
  *) echo "Expected lgbm or xgb" >&2; exit 2 ;;
esac
source "$(dirname "$0")/common.sh" "$threads" "q_second_origin_$model"
if [[ "$model" == xgb ]]; then wait_gpu; fi

for split in "${splits[@]}"; do
  for suffix in mtemp mrand; do
    mode=matched_temporal
    if [[ "$suffix" == mrand ]]; then mode=matched_random; fi
    tune --model "$model" --split "$split" --val "$mode" --trials 25 --extra "$extra"
    for seed in $SEEDS5; do
      run --model "$model" --split "$split" --val "$mode" --seed "$seed" \
          --params "$T/${model}_${split}_${suffix}.json" --tag second_origin
    done
  done
done
echo QUEUE_DONE >> "$LOG"
