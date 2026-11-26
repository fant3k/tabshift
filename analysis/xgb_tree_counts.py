"""Cross the two archived XGBoost finalists with their validation-selected tree counts."""
import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from protocols import SPLITS

ORIGINS = ("origin1", "origin2")
CONFIGS = ("temporal", "random")
COUNTS = (*CONFIGS, "fixed")


def experiment():
    import run
    import xgboost as xgb

    run.THREADS = 4
    data = run.Data("Win64")
    for origin in ORIGINS:
        split = run.SPLITS[origin]
        fit, validation = run.make_sets(data, split, "matched_temporal", seed=0)
        train = xgb.QuantileDMatrix(*fit, nthread=run.THREADS)
        del fit, validation
        features, labels, weeks = data.take(*split["eval"])
        future = xgb.DMatrix(features, nthread=run.THREADS)
        del features
        for seed in range(5):
            finalists = {}
            for rule, suffix in (("temporal", "mtemp"), ("random", "mrand")):
                path = run.ROOT / "results/second_origin/Win64" / f"xgb_{origin}_{suffix}_s{seed}.json"
                record = json.loads(path.read_text())
                if (record["model"], record["split"], record["seed"], record["val_mode"]) != (
                    "xgb", origin, seed, "matched_" + rule
                ) or record["params"]["device"] != "cuda":
                    raise ValueError(f"Unexpected finalist in {path}")
                finalists[rule] = record
            counts = {rule: r["fit_info"]["best_iteration"] + 1 for rule, r in finalists.items()}
            counts["fixed"] = 1000
            for config, record in finalists.items():
                model = xgb.train(run.xgb_parameters(seed, record["params"]), train,
                                  num_boost_round=max(counts.values()))
                for rule, trees in counts.items():
                    scores = model.predict(future, iteration_range=(0, trees)).astype(float)
                    scores = np.clip(scores, 1e-7, 1 - 1e-7)
                    losses = -np.where(labels == 1, np.log(scores), np.log1p(-scores))
                    for week in range(split["eval"][0], split["eval"][1] + 1):
                        yield origin, seed, config, rule, trees, week, losses[weeks == week].mean()
                print(f"{origin} seed {seed} {config} complete", file=sys.stderr, flush=True)
        del train, future


def read_cells(path):
    """Verify all six crossed outcomes per seed/week against the archived tree counts."""
    cells = np.full((2, 5, 2, 3, 20), np.nan)
    counts = {}
    for origin in ORIGINS:
        for seed in range(5):
            counts[origin, seed, "fixed"] = 1000
            for mode, suffix in zip(CONFIGS, ("mtemp", "mrand")):
                stem = f"xgb_{origin}_{suffix}_s{seed}.json"
                record = json.loads((ROOT / "results/second_origin/Win64" / stem).read_text())
                counts[origin, seed, mode] = record["fit_info"]["best_iteration"] + 1
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            origin, seed = row["origin"], int(row["seed"])
            low, high = SPLITS[origin]["eval"]
            week = int(row["week"])
            if not low <= week <= high or int(row["trees"]) != counts[origin, seed, row["round_source"]]:
                raise ValueError(f"Unexpected week or tree count: {row}")
            idx = (ORIGINS.index(origin), seed, CONFIGS.index(row["configuration"]),
                   COUNTS.index(row["round_source"]), week - low)
            value = float(row["logloss"])
            if not np.isnan(cells[idx]) or not np.isfinite(value) or value < 0:
                raise ValueError(f"Duplicate cell or invalid loss: {row}")
            cells[idx] = value
    if np.isnan(cells).any():
        raise ValueError("Missing crossed predictions")
    return cells


def summarize(path):
    cells = read_cells(path)
    lines = ["| Origin | XGBoost configuration | Temporal count | Random count | 1,000 trees |",
             "|---|---|---:|---:|---:|"]
    for i, origin in enumerate(ORIGINS):
        for j, config in enumerate(CONFIGS):
            a, b, fixed = cells[i, :, j].mean(axis=(0, 2))
            lines.append(f"| {origin[-1]} | {config} | {a:.5f} | {b:.5f} | {fixed:.5f} |")
    lines.extend(["", "| Origin | Original diagonal Δ | Configuration contribution | Tree-count contribution | Δ at 1,000 trees |",
                  "|---|---:|---:|---:|---:|"])
    for i, origin in enumerate(ORIGINS):
        temporal, random = cells[i].mean(axis=(0, 3))
        config_effect = ((random[0] - temporal[0]) + (random[1] - temporal[1])) / 2
        count_effect = ((temporal[1] - temporal[0]) + (random[1] - random[0])) / 2
        lines.append(f"| {origin[-1]} | {random[1] - temporal[0]:+.5f} | {config_effect:+.5f} | "
                     f"{count_effect:+.5f} | {random[2] - temporal[2]:+.5f} |")
    differences = []
    with (ROOT / "results/report/second_origin_weeks.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["model"] == "xgb":
                origin = row["origin"]
                mode = CONFIGS.index(row["validation"].removeprefix("matched_"))
                week = int(row["week"]) - SPLITS[origin]["eval"][0]
                matched = cells[ORIGINS.index(origin), int(row["seed"]), mode, mode, week]
                differences.append(abs(matched - float(row["logloss"])))
    if len(differences) != 400:
        raise ValueError("Expected 400 archived XGBoost seed-week comparisons")
    return "\n".join(lines), max(differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="refit the finalists on CUDA before reporting")
    parser.add_argument("csv_path", nargs="?", type=Path,
                        default=ROOT / "results/report/xgb_tree_counts.csv")
    args = parser.parse_args()
    if args.train:
        with tempfile.TemporaryDirectory(dir=args.csv_path.parent) as staging:
            tmp = Path(staging) / "tree_counts.csv"
            with tmp.open("w", newline="") as out:
                writer = csv.writer(out, lineterminator="\n")
                writer.writerow(("origin", "seed", "configuration", "round_source", "trees", "week", "logloss"))
                writer.writerows(experiment())
            read_cells(tmp)
            tmp.replace(args.csv_path)
    table, difference = summarize(args.csv_path)
    print(table)
    print(f"Maximum absolute weekly log-loss difference from the original diagonal: {difference:.8g}")


if __name__ == "__main__":
    main()
