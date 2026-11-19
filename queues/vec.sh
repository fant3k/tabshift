#!/bin/bash
# Download and vectorize the other file types. Win32 is cut to 10,000 files a week, like Win64.
source "$(dirname "$0")/common.sh" 1 q_vec
for t in $TYPES; do
  options=()
  if [[ "$t" == Win32 ]]; then options=(--per-week 10000); fi
  logged vectorize_types "$t" --workers 3 "${options[@]}"
done
echo QUEUE_DONE >> "$LOG"
