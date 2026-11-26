"""Replay one threshold policy on archived Win64 LightGBM predictions.

Run with the study data directory as the argument. Writes a CSV to stdout.
The four calibration weeks must end five whole weeks before the test week.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def replay(weeks, labels, scores, frozen):
    """Yield per-week confusion counts for the baseline and delayed recalibration."""
    for week in range(22, 65):
        first, last = week - 9, week - 6
        history = (weeks >= first) & (weeks <= last) & (labels == 0)
        evaluation = weeks == week
        if len(np.unique(weeks[history])) != 4 or not evaluation.any():
            raise ValueError(f"Incomplete history or evaluation in week {week}")
        threshold = np.quantile(scores[history], 0.99)
        y, p = labels[evaluation], scores[evaluation]
        benign, malicious = (y == 0), (y == 1)
        if not benign.any() or not malicious.any():
            raise ValueError(f"Missing class in week {week}")
        yield (week, first, last, int(history.sum()), int(benign.sum()), int(malicious.sum()),
               int((p[benign] >= frozen).sum()), int((p[malicious] < frozen).sum()),
               int((p[benign] >= threshold).sum()), int((p[malicious] < threshold).sum()))


def write_replay(data_root, stream):
    root = data_root / "results/final/Win64"
    out = csv.writer(stream, lineterminator="\n")
    out.writerow(("seed", "week", "history_first", "history_last", "history_benign",
                  "benign", "malicious", "frozen_fp", "frozen_fn", "updated_fp", "updated_fn"))
    for seed in range(5):
        stem = f"lgbm_longgap_s{seed}"
        run = json.loads((root / f"{stem}.json").read_text())
        with np.load(root / "preds" / f"{stem}.npz", allow_pickle=False) as pred:
            for row in replay(pred["eval_week"], pred["eval_y"], pred["eval_score"].astype(float),
                              run["thresholds"]["1%"]):
                out.writerow((seed, *row))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    write_replay(parser.parse_args().data_root, sys.stdout)
