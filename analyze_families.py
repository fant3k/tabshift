#!/usr/bin/env python3
"""Where do the models disagree? Detection per malware family, for every model.

For each family with enough malicious files in the evaluation weeks, report each model's
detection rate at the frozen 0.1% threshold (per file: share of seeds that flag it), with a
95% bootstrap interval over files, and how many files of that family the models saw in
training. Families are sorted by the gap between the best tree model and the best neural
network, so the largest disagreements come first.

    analyze_families.py [--split longgap] [--min-files 300]
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from analyze_weeks import eval_meta
from run import SPLITS

ROOT = Path(os.environ.get("TABSHIFT_ROOT", "/data/tabshift"))
MODELS = ["lgbm", "xgb", "catboost", "mlp", "tabm"]
TREES, NETS = ["lgbm", "xgb", "catboost"], ["mlp", "tabm"]
RNG = np.random.default_rng(0)


def per_file_detection(dataset: str, split_name: str, model: str, meta: pl.DataFrame, thr: str) -> np.ndarray | None:
    run_dir = ROOT / "results" / "final" / dataset
    runs = sorted(run_dir.glob(f"{model}_{split_name}_s*.json"))
    if not runs:
        return None
    flags = []
    for path in runs:
        r = json.loads(path.read_text())
        p = np.load(run_dir / "preds" / f"{path.stem}.npz")
        assert (p["eval_y"] == meta["label"].to_numpy()).all(), "row order mismatch"
        flags.append(p["eval_score"] >= r["thresholds"][thr])
    return np.mean(flags, axis=0)


def boot(values: np.ndarray) -> tuple[float, float]:
    idx = RNG.integers(0, len(values), size=(2000, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="Win64")
    ap.add_argument("--split", default="longgap")
    ap.add_argument("--threshold", default="0.1%")
    ap.add_argument("--min-files", type=int, default=300)
    args = ap.parse_args()
    split = SPLITS[args.split]

    meta, metas, week_no = eval_meta(args.dataset, split)
    meta = meta.with_columns(pl.col("family").fill_null("(none)"))
    det = {m: per_file_detection(args.dataset, args.split, m, meta, args.threshold) for m in MODELS}
    det = {m: d for m, d in det.items() if d is not None}

    fit_lo, fit_hi = split["fit"]
    train_count = Counter()
    for m in metas:
        m = m.with_columns(pl.col("week_start").replace_strict(week_no, return_dtype=pl.Int64).alias("week"))
        train_count.update(m.filter((pl.col("week") >= fit_lo) & (pl.col("week") <= fit_hi) & (pl.col("label") == 1))
                           ["family"].fill_null("(none)").to_list())

    malicious = (meta["label"] == 1).to_numpy()
    fam = meta["family"].to_numpy()
    rows = []
    for f, n in Counter(fam[malicious]).most_common():
        if n < args.min_files:
            break
        mask = malicious & (fam == f)
        row = {"family": f, "eval_files": int(n), "train_files": int(train_count.get(f, 0)),
               "weeks_present": int(meta.filter(pl.Series(mask))["week"].n_unique())}
        for m, d in det.items():
            row[m] = float(d[mask].mean())
            row[f"{m}_ci"] = boot(d[mask])
        trees = [row[m] for m in TREES if m in det]
        nets = [row[m] for m in NETS if m in det]
        if trees and nets:
            row["tree_minus_net"] = max(trees) - max(nets)
        rows.append(row)
    rows.sort(key=lambda r: -abs(r.get("tree_minus_net", 0)))

    total_missed = {m: float((1 - d[malicious]).sum()) for m, d in det.items()}
    print(f"{args.dataset} {args.split}, detection at the frozen {args.threshold} threshold, by family "
          f"(families with at least {args.min_files} malicious evaluation files)")
    header = "| family | eval files | train files | weeks | " + " | ".join(det) + " | best tree − best net |"
    print(header)
    print("|" + "---|" * (header.count("|") - 1))
    for r in rows:
        cells = [f"{100 * r[m]:.1f}" for m in det]
        gap = f"{100 * r['tree_minus_net']:+.1f}" if "tree_minus_net" in r else "–"
        print(f"| {r['family']} | {r['eval_files']} | {r['train_files']} | {r['weeks_present']} | "
              + " | ".join(cells) + f" | {gap} |")
    print("missed malicious files in total: " + ", ".join(f"{m} {v:.0f}" for m, v in total_missed.items()))
    if rows and "tree_minus_net" in rows[0]:
        family_figure(rows[0]["family"], meta, det, args)
    (ROOT / "results" / f"families_{args.dataset}_{args.split}.json").write_text(
        json.dumps({"threshold": args.threshold, "families": rows, "total_missed": total_missed}, indent=2))


def family_figure(family: str, meta: pl.DataFrame, det: dict, args) -> None:
    """Weekly detection of one family per model, with the family's weekly volume underneath."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"lgbm": "LightGBM", "xgb": "XGBoost", "catboost": "CatBoost", "mlp": "MLP", "tabm": "TabM"}
    colors = dict(zip(MODELS, ["#1f5fa8", "#5aa0d8", "#7b4fa0", "#d1495b", "#f0a030"]))
    mask = ((meta["family"] == family) & (meta["label"] == 1)).to_numpy()
    weeks = meta["week"].to_numpy()
    gap = weeks - SPLITS[args.split]["calib"][1]
    counts = {g: int((mask & (gap == g)).sum()) for g in sorted(set(gap[mask]))}
    present = sorted(counts)
    shown = [g for g in present if counts[g] >= 20]  # a rate from a handful of files is noise
    fig, (ax, axn) = plt.subplots(2, 1, figsize=(9, 5), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.35})
    for m, d in det.items():
        xs = list(range(min(shown), max(shown) + 1))  # NaN for missing weeks breaks the line there
        ys = [100 * d[mask & (gap == g)].mean() if g in shown else np.nan for g in xs]
        ax.plot(xs, ys, marker="o", markersize=3.5, linewidth=1.4, color=colors[m], label=names[m])
    ax.set_ylabel(f"detected at the {args.threshold} threshold, %")
    ax.set_title(f"{family}: detection by week ({args.dataset}, {args.split} split, mean over seeds; "
                 f"weeks with at least 20 files)", fontsize=10)
    ax.set_ylim(-3, 103)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.02))
    axn.bar(present, [counts[g] for g in present], color="#888888")
    axn.set_ylabel("files")
    axn.set_xlabel("weeks since thresholds were fixed")
    out = ROOT / "results" / "report"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"family_{family}_{args.dataset}_{args.split}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
