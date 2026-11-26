#!/bin/bash
# Train and audit the original 181 runs from scratch.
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
.venv/bin/python -c 'from thrember.features import PEFeatureExtractor; assert PEFeatureExtractor().dim == 2568'

.venv/bin/python "$CODE/prepare_win64.py"        # Win64 + challenge set, official vectorizer
.venv/bin/python "$CODE/prepare_index.py"        # one row per file, week of every row
.venv/bin/python "$CODE/check_twins.py"          # exact feature twins between train and test

# Finish data preparation first. Run one queue at a time to fit the 12 GB card.
for queue in vec cpu gpu_heavy gpu_light matched; do
  bash "$CODE/queues/$queue.sh"
done
bash "$CODE/queues/ops/tabm_fix.sh"
.venv/bin/python "$CODE/audit.py"
.venv/bin/python "$CODE/audit.py" --tabm-check
.venv/bin/python "$CODE/summarize.py"
.venv/bin/python "$CODE/analyze_families.py"
