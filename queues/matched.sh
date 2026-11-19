#!/bin/bash
# Matched-data check of random versus temporal validation, on the CPU (idle once LightGBM is
# done): both modes train on the same rows and differ only in the rows used for selection.
# XGBoost runs on the CPU here for both modes, so the comparison within it stays like for like.
source "$(dirname "$0")/common.sh" 7 q_matched
suffix() { [ "$1" = matched_temporal ] && echo _mtemp || echo _mrand; }
for vm in matched_temporal matched_random; do
  tune --model lgbm --split longgap --val $vm --trials 25
  for s in $SEEDS5; do run --model lgbm --split longgap --val $vm --seed $s --params $T/lgbm_longgap$(suffix $vm).json; done
done
for vm in matched_temporal matched_random; do
  tune --model xgb --split longgap --val $vm --trials 25 --extra '{"device": "cpu"}'
  for s in $SEEDS5; do run --model xgb --split longgap --val $vm --seed $s --params $T/xgb_longgap$(suffix $vm).json; done
done
echo QUEUE_DONE >> "$LOG"
