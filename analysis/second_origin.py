"""Export and compare matched-validation results from two 20-week windows."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit import VAL_SUFFIX, validate
from protocols import SPLITS

MODELS = ("lgbm", "xgb")
MODES = ("matched_temporal", "matched_random")
ORIGINS = ("origin1", "origin2")
SEEDS = range(5)
FIELDS = ("origin", "model", "validation", "seed", "week", "files",
          "logloss", "tpr_at_0_1pct_target", "fpr_at_1pct_target")
NAMES = {"lgbm": "LightGBM", "xgb": "XGBoost"}


def run_files(root, origin, model, mode, seed):
    archived = origin == "origin1" and model == "lgbm"
    split = "longgap" if archived else origin
    tag = "final" if archived else "second_origin"
    folder = root / "results" / tag / "Win64"
    stem = f"{model}_{split}{VAL_SUFFIX[mode]}_s{seed}"
    return split, folder / f"{stem}.json", folder / "preds" / f"{stem}.npz"


def export(root, output):
    """Write one record per seed and evaluation week from audited predictions."""
    rows = []
    for origin in ORIGINS:
        start, stop = SPLITS[origin]["eval"]
        reference = None
        for model in MODELS:
            for mode in MODES:
                for seed in SEEDS:
                    split, metadata, prediction = run_files(root, origin, model, mode, seed)
                    run = validate(metadata, prediction, "Win64", model, split, mode, seed)
                    study_path = root / run["params_source"]
                    study = json.loads(study_path.read_text())
                    if (study["trials"] != 25 or len(study["log"]) != 25 or
                            (study["model"], study["split"], study["val_mode"]) != (model, split, mode) or
                            run["params"] != study["best_params"]):
                        raise ValueError(f"Incorrect tuning study in {study_path}")
                    if model == "xgb" and run["params"].get("device") != "cuda":
                        raise ValueError(f"Expected CUDA parameters in {metadata}")
                    with np.load(prediction, allow_pickle=False) as saved:
                        mask = (saved["eval_week"] >= start) & (saved["eval_week"] <= stop)
                        weeks, labels = saved["eval_week"][mask], saved["eval_y"][mask]
                        scores = np.clip(saved["eval_score"][mask].astype(float), 1e-7, 1 - 1e-7)
                    if reference is None:
                        reference = weeks, labels
                    if not all(np.array_equal(a, b) for a, b in zip(reference, (weeks, labels), strict=True)):
                        raise ValueError(f"Evaluation weeks or labels differ in {prediction}")
                    losses = -np.where(labels == 1, np.log(scores), np.log1p(-scores))
                    for record in run["weeks"]:
                        week = record["week"]
                        if start <= week <= stop:
                            loss = losses[weeks == week].mean()
                            rows.append(dict(zip(FIELDS, (origin, model, mode, seed, week, record["n"],
                                                          loss, record["tpr@0.1%"], record["fpr@1%"]),
                                                 strict=True)))
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(path):
    """Pair by evaluation week within each date and average after matching seeds."""
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_key = {(row["origin"], row["model"], row["validation"], int(row["seed"]), int(row["week"])): row
              for row in rows}
    if len(rows) != 800 or len(by_key) != len(rows):
        raise ValueError("Expected 800 distinct origin/model/validation/seed/week records")

    rng = np.random.default_rng(0)
    indices = (rng.integers(0, 17, (10_000, 5, 1)) + np.arange(4)).reshape(-1, 20)
    lines = [
        "| Training origin | Model | Temporal log-loss | Random log-loss | Random − temporal (95% interval) | Seeds with temporal advantage | Δ TPR (pp) | Δ FPR (pp) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for origin in ORIGINS:
        first, last = SPLITS[origin]["eval"]
        for model in MODELS:
            paired = [[by_key[origin, model, mode, seed, week]
                       for seed in SEEDS for week in range(first, last + 1)]
                      for mode in MODES]
            if [row["files"] for row in paired[0]] != [row["files"] for row in paired[1]]:
                raise ValueError("Paired modes have different weekly file counts")
            losses = np.array([[float(row["logloss"]) for row in mode] for mode in paired]).reshape(2, 5, 20)
            delta = losses[1] - losses[0]
            lo, hi = np.quantile(delta.mean(axis=0)[indices].mean(axis=1), [.025, .975])
            advantages = np.count_nonzero(delta.mean(axis=1) > 0)
            tpr, fpr = (
                100 * np.mean([float(a[metric]) - float(b[metric]) for a, b in zip(paired[1], paired[0], strict=True)])
                for metric in FIELDS[-2:]
            )
            lines.append(f"| {origin[-1]} | {NAMES[model]} | {losses[0].mean():.5f} | {losses[1].mean():.5f} "
                         f"| {delta.mean():+.5f} [{lo:+.5f}, {hi:+.5f}] | {advantages}/5 | {tpr:+.2f} | {fpr:+.2f} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-root", type=Path, help="export from a data root with prediction archives")
    parser.add_argument("--csv", type=Path, default=Path(__file__).resolve().parents[1] /
                        "results/report/second_origin_weeks.csv")
    args = parser.parse_args()
    if args.predictions_root:
        export(args.predictions_root, args.csv)
    print(summarize(args.csv))


if __name__ == "__main__":
    main()
