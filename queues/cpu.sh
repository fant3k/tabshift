#!/bin/bash
# LightGBM on the CPU, 7 threads.
source "$(dirname "$0")/common.sh" 7 q_cpu
pipeline lgbm 12
# Ablation: LightGBM without its native categorical handling, to test whether that handling
# explains its gap to XGBoost on evasive samples.
for split in longgap official; do
  p=$T/lgbm_${split}.json; [ $split = official ] && p=$T/lgbm_official_tune.json
  for s in $SEEDS3; do run --model lgbm --split $split --seed $s --params $p --extra '{"use_categorical": false}' --tag ablation_nocat; done
done
echo QUEUE_DONE >> "$LOG"
