"""Calibration-file sensitivity at frozen 1% and 0.1% thresholds on Win64."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TARGETS = (0.01, 0.001)
FIELDS = ("seed", "target_fpr", "metric", "observed", "p025", "p975")


def calibration_thresholds(clean, draws=2000):
    """Use the same resampled file indices for all five predictions of each file."""
    rng = np.random.default_rng(26011)
    n = clean.shape[1]
    quantiles = 1 - np.asarray(TARGETS)
    thresholds = np.empty((len(clean), len(TARGETS), draws))
    for start in range(0, draws, 32):
        stop = min(start + 32, draws)
        indices = rng.integers(n, size=(stop - start, n))
        for seed, scores in enumerate(clean):
            thresholds[seed, :, start:stop] = np.quantile(scores[indices], quantiles, axis=1)
    return thresholds


def weekly_rates(scores, labels, weeks, thresholds):
    # Sort each week's scores once, so all bootstrap thresholds use identical test files.
    rates = np.zeros((2, *thresholds.shape))
    for week in range(13, 65):
        for label in (0, 1):
            values = np.sort(scores[(labels == label) & (weeks == week)])
            if not len(values):
                raise ValueError(f"Missing class {label} in week {week}")
            rates[label] += (len(values) - np.searchsorted(values, thresholds, side="left")) / len(values)
    return rates / 52


def write_table(root, stream):
    folder = root / "results/final/Win64"
    clean, paths = [], []
    for seed in range(5):
        path = folder / "preds" / f"lgbm_longgap_s{seed}.npz"
        paths.append(path)
        with np.load(path, allow_pickle=False) as data:
            labels = data["calib_y"]
            if seed == 0:
                reference = labels
            elif not np.array_equal(labels, reference):
                raise ValueError("Calibration label order differs across seeds")
            clean.append(data["calib_score"][labels == 0].astype(float))
    resampled = calibration_thresholds(np.stack(clean))
    all_rates = []
    for seed, path in enumerate(paths):
        thresholds = json.loads((folder / (path.stem + ".json")).read_text())["thresholds"]
        original = np.array([thresholds["1%"], thresholds["0.1%"]])
        cutoffs = np.column_stack((original, resampled[seed]))
        with np.load(path, allow_pickle=False) as data:
            all_rates.append(weekly_rates(data["eval_score"].astype(float), data["eval_y"],
                                          data["eval_week"], cutoffs))
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(FIELDS)
    for seed, rates in zip([*range(5), "paired_mean"], [*all_rates, np.mean(all_rates, axis=0)], strict=True):
        for i, metric in enumerate(("FPR", "TPR")):
            for j, target in enumerate(TARGETS):
                values = rates[i, j]
                low, high = np.quantile(values[1:], [0.025, 0.975])
                writer.writerow((seed, target, metric, *(f"{v:.8f}" for v in (values[0], low, high))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    write_table(parser.parse_args().root, sys.stdout)
