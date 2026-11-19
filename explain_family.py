#!/usr/bin/env python3
"""Why do trees catch a family that neural networks miss?

Retrains the long-gap LightGBM (tuned settings, seed 0), then for the malicious files of one
family in the evaluation weeks:
  * ranks features by mean absolute contribution to the LightGBM score (TreeSHAP);
  * for the top features, compares values in that family (training and evaluation weeks)
    with benign training files, and records what the neural networks' quantile transform
    maps those values to.

    explain_family.py --family strelastealer
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.preprocessing import QuantileTransformer
from thrember.features import PEFeatureExtractor

from analyze_weeks import eval_meta
from run import CATEGORICAL, SPLITS, Data

ROOT = Path(os.environ.get("TABSHIFT_ROOT", "/data/tabshift"))


def feature_names() -> list[str]:
    names = []
    for fe in PEFeatureExtractor().features:
        names += [f"{fe.name}[{i}]" for i in range(fe.dim)]
    return names


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", default="strelastealer")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    split = SPLITS["longgap"]
    names = feature_names()

    data = Data("Win64")
    Xf, yf, wf = data.take(*split["fit"])
    Xv, yv, _ = data.take(*split["val"])
    params = json.loads((ROOT / "results" / "tuning" / "lgbm_longgap.json").read_text())["best_params"]
    params = {"objective": "binary", "bagging_freq": 1, "metric": "binary_logloss", "verbosity": -1, "seed": 0,
              "bagging_seed": 0, "feature_fraction_seed": 0, "num_threads": args.threads, **params}
    train = lgb.Dataset(Xf, yf, categorical_feature=CATEGORICAL)
    model = lgb.train(params, train, 3000, valid_sets=[lgb.Dataset(Xv, yv, reference=train)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])

    meta, metas, week_no = eval_meta("Win64", split)
    Xe, ye, _ = data.take(*split["eval"])
    fam_eval = ((meta["family"] == args.family) & (meta["label"] == 1)).fill_null(False).to_numpy()
    fit_meta = pl.concat([m.with_columns(pl.col("week_start").replace_strict(week_no, return_dtype=pl.Int64).alias("week"))
                          for m in metas])
    fit_meta = fit_meta.filter((pl.col("week") >= split["fit"][0]) & (pl.col("week") <= split["fit"][1]))
    assert (fit_meta["label"].to_numpy() == yf).all(), "fit row order mismatch"
    fam_fit = ((fit_meta["family"] == args.family) & (fit_meta["label"] == 1)).fill_null(False).to_numpy()
    benign_fit = yf == 0

    contrib = model.predict(Xe[fam_eval], num_iteration=model.best_iteration, pred_contrib=True)[:, :-1]
    order = np.argsort(-np.abs(contrib).mean(axis=0))[: args.top]
    share = np.abs(contrib).mean(axis=0)[order] / np.abs(contrib).mean(axis=0).sum()

    # The neural networks' input transform, fitted as in run.fit_nn (seed 0).
    rng = np.random.default_rng(0)
    keep = Xf.max(axis=0) > Xf.min(axis=0)
    sample = Xf[rng.choice(len(Xf), min(100_000, len(Xf)), replace=False)][:, keep]
    qt = QuantileTransformer(n_quantiles=256, output_distribution="normal", subsample=None).fit(sample)
    kept_index = -np.ones(Xf.shape[1], dtype=int)
    kept_index[np.where(keep)[0]] = np.arange(keep.sum())

    def describe(values: np.ndarray) -> str:
        q = np.quantile(values, [0.1, 0.5, 0.9])
        return f"{q[0]:.3g} / {q[1]:.3g} / {q[2]:.3g}"

    print(f"family {args.family}: {fam_fit.sum()} files in fit weeks, {fam_eval.sum()} in evaluation weeks; "
          f"LightGBM best iteration {model.best_iteration}")
    print("| feature | share of |SHAP| | family, fit weeks (p10/p50/p90) | family, eval weeks | benign, fit weeks "
          "| distinct values in fit | quantile-transformed: family eval median vs benign median |")
    print("|---|---|---|---|---|---|---|")
    rows = []
    for j, s in zip(order, share):
        col_eval, col_fit_fam, col_benign = Xe[fam_eval, j], Xf[fam_fit, j], Xf[benign_fit, j]
        if keep[j]:
            z = np.full((1, keep.sum()), 0.0)
            def tz(v):
                z[0, kept_index[j]] = v
                full = np.zeros((1, Xf.shape[1]), dtype=np.float32)
                full[0, j] = v
                return float(qt.transform(full[:, keep])[0, kept_index[j]])
            qt_text = f"{tz(np.median(col_eval)):+.2f} vs {tz(np.median(col_benign)):+.2f}"
        else:
            qt_text = "column dropped (constant in fit weeks)"
        n_distinct = len(np.unique(Xf[:, j]))
        rows.append({"feature": names[j], "index": int(j), "shap_share": float(s), "distinct_in_fit": n_distinct})
        print(f"| {names[j]} | {100 * s:.1f}% | {describe(col_fit_fam) if len(col_fit_fam) else '–'} | "
              f"{describe(col_eval)} | {describe(col_benign)} | {n_distinct} | {qt_text} |")

    # How unusual are these files as a whole? Share of their feature values outside the range seen in fit weeks.
    lo, hi = Xf.min(axis=0), Xf.max(axis=0)
    out_of_range = ((Xe[fam_eval] < lo) | (Xe[fam_eval] > hi)).mean(axis=1)
    other_mal = (ye == 1) & ~fam_eval
    out_other = ((Xe[other_mal] < lo) | (Xe[other_mal] > hi)).mean(axis=1)
    print(f"\nfeatures outside the fit-week range per file: {args.family} median {100 * np.median(out_of_range):.2f}%, "
          f"other malicious median {100 * np.median(out_other):.2f}%")
    (ROOT / "results" / f"explain_{args.family}.json").write_text(json.dumps(
        {"family": args.family, "fit_files": int(fam_fit.sum()), "eval_files": int(fam_eval.sum()), "top": rows,
         "out_of_range_median_family": float(np.median(out_of_range)),
         "out_of_range_median_other": float(np.median(out_other))}, indent=2))


if __name__ == "__main__":
    main()
