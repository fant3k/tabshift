#!/bin/bash
# XGBoost, MLP and CatBoost share the second GPU stream.
source "$(dirname "$0")/common.sh" 2 q_gpu_light
wait_gpu
export TABSHIFT_CATBOOST_GPU_RAM=0.9
for m in xgb mlp catboost; do pipeline $m 12; done
echo QUEUE_DONE >> "$LOG"
