#!/usr/bin/env python3
"""Which malware families drive the weekly swings in detection?

For the Win64 long-gap runs, every malicious evaluation file is matched to its family label
(assigned by the benchmark with ClarAVy). For each evaluation week the script reports the
detection rate at the frozen 0.1% threshold, the families that account for most missed files,
and whether those families were present in the training weeks at all.

    analyze_weeks.py [--model lgbm] [--top 3]
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from run import SPLITS, dataset_dirs

ROOT = Path(os.environ.get("TABSHIFT_ROOT", "/data/tabshift"))


def eval_meta(dataset: str, split: dict) -> pl.DataFrame:
    """Metadata in exactly the row order of Data.take(*split['eval'])."""
    _, index_dir = dataset_dirs(dataset)
    metas = [pl.read_parquet(index_dir / f"meta_{s}.parquet").filter(pl.col("keep")) for s in ("train", "test")]
    weeks = sorted(set(metas[0]["week_start"]) | set(metas[1]["week_start"]))
    week_no = {w: i + 1 for i, w in enumerate(weeks)}
    lo, hi = split["eval"]
    parts = []
    for m in metas:
        m = m.with_columns(pl.col("week_start").replace_strict(week_no, return_dtype=pl.Int64).alias("week"))
        parts.append(m.filter((pl.col("week") >= lo) & (pl.col("week") <= hi)))
    return pl.concat(parts), metas, week_no


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="lgbm")
    ap.add_argument("--dataset", default="Win64")
    ap.add_argument("--split", default="longgap")
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()
    split = SPLITS[args.split]

    meta, metas, week_no = eval_meta(args.dataset, split)
    run_dir = ROOT / "results" / "final" / args.dataset
    runs = sorted(run_dir.glob(f"{args.model}_{args.split}_s*.json"))
    flags = []
    for path in runs:
        r = json.loads(path.read_text())
        p = np.load(run_dir / "preds" / f"{path.stem}.npz")
        assert len(p["eval_y"]) == meta.height and (p["eval_y"] == meta["label"].to_numpy()).all(), "row order mismatch"
        assert (p["eval_week"] == meta["week"].to_numpy()).all(), "week mismatch"
        flags.append(p["eval_score"] >= r["thresholds"]["0.1%"])
    detected = np.mean(flags, axis=0) >= 0.5  # flagged by the majority of seeds
    meta = meta.with_columns(pl.Series("detected", detected))

    fit_lo, fit_hi = split["fit"]
    train_fams = Counter()
    for m in metas:
        m = m.with_columns(pl.col("week_start").replace_strict(week_no, return_dtype=pl.Int64).alias("week"))
        train_fams.update(m.filter((pl.col("week") >= fit_lo) & (pl.col("week") <= fit_hi) & (pl.col("label") == 1))
                          ["family"].fill_null("(none)").to_list())

    mal = meta.filter(pl.col("label") == 1).with_columns(pl.col("family").fill_null("(none)"))
    weekly = mal.group_by("week").agg(pl.col("detected").mean().alias("tpr"), pl.len().alias("n")).sort("week")
    median = float(weekly["tpr"].median())
    out = {"model": args.model, "dataset": args.dataset, "split": args.split, "seeds": len(runs),
           "median_weekly_tpr": median, "weeks": []}
    print(f"{args.dataset} {args.split} {args.model}: median weekly detection at the 0.1% threshold {median:.3f}")
    for week, tpr, n in weekly.iter_rows():
        missed = mal.filter((pl.col("week") == week) & ~pl.col("detected"))
        fams = missed.group_by("family").len().sort("len", descending=True).head(args.top)
        top = [{"family": f, "missed": int(c), "share_of_missed": c / max(1, missed.height),
                "family_size_this_week": int(mal.filter((pl.col("week") == week) & (pl.col("family") == f)).height),
                "seen_in_training": int(train_fams.get(f, 0))} for f, c in fams.iter_rows()]
        out["weeks"].append({"week": int(week), "gap_weeks": int(week - split["calib"][1]), "tpr": float(tpr),
                             "n_malicious": int(n), "top_missed_families": top})
        if tpr < median - 0.05:
            desc = "; ".join(f"{t['family']}: {t['missed']} missed of {t['family_size_this_week']}, "
                             f"{t['seen_in_training']} in training" for t in top)
            print(f"  gap {week - split['calib'][1]:>2} (week {week}): detection {tpr:.3f}  <- {desc}")
    (ROOT / "results" / f"weeks_{args.dataset}_{args.split}_{args.model}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
