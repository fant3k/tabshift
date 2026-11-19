#!/bin/bash
# Check the effect of per-member batches and gradient clipping with five paired seeds.
source "$(dirname "$0")/../common.sh" 2 q_tabm_fix
for s in 0 1 2 3 4; do
  run --model tabm --split longgap --seed $s --params $T/tabm_longgap.json \
      --extra '{"member_batches": true, "grad_clip": 1.0}' --tag tabm_member_batches
done
echo QUEUE_DONE >> "$LOG"
