#!/bin/bash
# Run the whole study from scratch.
#
#   ./reproduce.sh            # work directory ./work, or set TABSHIFT_ROOT
#
set -euo pipefail
CODE="$(cd "$(dirname "$0")" && pwd)"
export TABSHIFT_ROOT="${TABSHIFT_ROOT:-$CODE/work}"
mkdir -p "$TABSHIFT_ROOT"/{logs,results}
cd "$TABSHIFT_ROOT"
export TABSHIFT_ROOT="$PWD"

[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q -r "$CODE/requirements.txt"
if [ ! -d EMBER2024 ]; then
  git clone -q https://github.com/FutureComputing4AI/EMBER2024.git
  git -C EMBER2024 checkout -q 0ef753e81d98bf209f71b03cd331dfc190b5b54d
fi
if [[ "$(git -C EMBER2024 rev-parse HEAD)" != 0ef753e81d98bf209f71b03cd331dfc190b5b54d ]]; then
  echo "Existing EMBER2024 checkout differs from the study revision" >&2
  exit 1
fi
.venv/bin/pip install -q ./EMBER2024 "signify==0.7.1"

.venv/bin/python "$CODE/prepare_win64.py"        # Win64 + challenge set, official vectorizer
.venv/bin/python "$CODE/prepare_index.py"        # one row per file, week of every row
.venv/bin/python "$CODE/check_twins.py"          # exact feature twins between train and test

# Finish data preparation first. Run one queue at a time to fit the 12 GB card.
for queue in vec cpu gpu_heavy gpu_light matched; do
  bash "$CODE/queues/$queue.sh"
done
bash "$CODE/queues/ops/tabm_fix.sh"
.venv/bin/python "$CODE/audit.py" --tabm-check
.venv/bin/python "$CODE/summarize.py"
.venv/bin/python "$CODE/analyze_families.py"
