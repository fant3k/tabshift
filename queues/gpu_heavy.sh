#!/bin/bash
# TabM, the most expensive model, on its own GPU stream.
source "$(dirname "$0")/common.sh" 2 q_gpu_heavy
wait_gpu
pipeline tabm 12
echo QUEUE_DONE >> "$LOG"
