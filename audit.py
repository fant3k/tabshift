#!/usr/bin/env python3
"""Check the planned runs. The default reads the predictions; --inventory only lists files."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from zipfile import BadZipFile
from zlib import error as DecompressionError

import numpy as np

from protocols import SPLITS

ROOT = Path(os.environ.get("TABSHIFT_ROOT", "/data/tabshift"))
MODELS = ["lgbm", "xgb", "catboost", "mlp", "tabm"]
TYPES = ["Win32", "Dot_Net", "APK", "ELF", "PDF"]
VAL_SUFFIX = {"temporal": "", "random": "_randval", "matched_temporal": "_mtemp", "matched_random": "_mrand"}
RATES = ("auc", "tpr@1%", "fpr@1%", "tpr@0.1%", "fpr@0.1%")
INVALID_RESULT = (ValueError, TypeError, KeyError, OSError, EOFError, BadZipFile, DecompressionError, AttributeError, OverflowError)


def plan():
    for model in MODELS:
        for split, mode in (("longgap", "temporal"), ("longgap", "random"), ("official", "temporal")):
            for seed in range(5):
                yield "final", "Win64", model, split, mode, seed
        for dataset in TYPES:
            for seed in range(3):
                yield "final", dataset, model, "longgap", "temporal", seed
    for model in ("lgbm", "xgb"):
        for mode in ("matched_temporal", "matched_random"):
            for seed in range(5):
                yield "final", "Win64", model, "longgap", mode, seed
    for split in ("longgap", "official"):
        for seed in range(3):
            yield "ablation_nocat", "Win64", "lgbm", split, "temporal", seed


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rate(value):
    require(isinstance(value, (int, float)) and 0 <= value <= 1, "invalid rate or probability")


def check_auc(labels, scores, reported, name, rounded):
    """Use the binary AUC pair-count identity; equal scores receive half credit."""
    negative = np.sort(scores[labels == 0])
    positive = np.sort(scores[labels == 1])
    require(negative.size and positive.size, f"missing class in {name}")
    pairs = negative.size * positive.size
    lower = np.searchsorted(negative, positive, side="left").sum(dtype=np.int64) / pairs
    upper = np.searchsorted(negative, positive, side="right").sum(dtype=np.int64) / pairs
    if not rounded:
        lower = upper = (lower + upper) / 2
    # Float64 predictions archived as float32 can merge opposite-class scores.
    # Only their ordering within the tied group is unrecoverable.
    require(lower - 1e-12 <= reported <= upper + 1e-12, f"inconsistent {name}")


def validate(metadata, predictions, dataset, model, split, mode, seed):
    """Accept existing-format results and cross-check metadata against persisted arrays."""
    r = json.loads(metadata.read_text())
    identity = (r["dataset"], r["model"], r["split"], r["val_mode"], r["seed"])
    require(identity == (dataset, model, split, mode, seed), "configuration differs from filename")
    require(isinstance(r["params"], dict), "missing parameter dictionary")
    for key in ("val_logloss", "eval_logloss"):
        require(math.isfinite(r[key]) and r[key] >= 0, f"invalid {key}")
    for key in ("val_auc", "calib_auc", "eval_auc"):
        rate(r[key])
    lo, hi = SPLITS[split]["eval"]
    weeks = r["weeks"]
    require([w["week"] for w in weeks] == list(range(lo, hi + 1)), "incorrect evaluation weeks")
    for key in RATES:
        values = [w[key] for w in weeks]
        for value in values:
            rate(value)
        require(math.isclose(r["mean_" + key], np.mean(values), abs_tol=1e-7), f"incorrect mean {key}")

    with np.load(predictions, allow_pickle=False) as z:
        scores = {}
        for subset in ("calib", "eval", "challenge"):
            s = scores[subset] = z[subset + "_score"]
            require(s.ndim == 1 and s.size and s.dtype.kind == "f" and
                    np.all((s >= 0) & (s <= 1)), f"invalid {subset} scores")
        yc, y = z["calib_y"], z["eval_y"]
        for subset, labels in (("calib", yc), ("eval", y)):
            require(labels.shape == scores[subset].shape and np.array_equal(np.unique(labels), [0, 1]),
                    f"invalid {subset} labels")
        clean = scores["calib"][yc == 0]
        require(clean.size == r["n_calib_benign"], "incorrect calibration count")

        ew, cw, ct = z["eval_week"], z["challenge_week"], z["challenge_type"]
        require(ew.shape == y.shape and ew.dtype.kind in "iu" and np.all((ew >= lo) & (ew <= hi)),
                "invalid evaluation week index")
        counts = np.bincount(ew.astype(int), minlength=hi + 1)[lo:]
        require(np.array_equal(counts, [w["n"] for w in weeks]) and np.all(counts > 0),
                "incorrect weekly row counts")
        high_precision_model = model in ("lgbm", "catboost")
        eval_rounded = high_precision_model and scores["eval"].dtype.itemsize == 4
        check_auc(yc, scores["calib"], r["calib_auc"], "calib_auc",
                  high_precision_model and scores["calib"].dtype.itemsize == 4)
        check_auc(y, scores["eval"], r["eval_auc"], "eval_auc", eval_rounded)
        for row in weeks:
            mask = ew == row["week"]
            check_auc(y[mask], scores["eval"][mask], row["auc"], f"weekly AUC {row['week']}", eval_rounded)
        require(cw.shape == ct.shape == scores["challenge"].shape and cw.dtype.kind in "iu"
                and ct.dtype.kind == "U" and np.all((cw >= 0) & (cw <= 64)), "invalid challenge index")
        own = (ct == dataset) & (cw >= lo) & (cw <= hi)
        require(own.sum() == r["challenge"]["n"], "incorrect challenge count")
        for label, q in (("1%", 0.99), ("0.1%", 0.999)):
            threshold = r["thresholds"][label]
            rate(threshold)
            require(np.isclose(threshold, np.quantile(clean.astype(float), q), rtol=1e-6, atol=1e-7),
                    f"incorrect calibration threshold {label}")
            for cls, metric in ((0, "fpr@"), (1, "tpr@")):
                mask = y == cls
                week_index = ew[mask].astype(int)
                total = np.bincount(week_index, minlength=hi + 1)[lo:]
                require(np.all(total > 0), "missing class in evaluation week")
                rounded = np.float32(threshold)
                selected = scores["eval"][mask]
                lower = np.bincount(week_index, selected > rounded, minlength=hi + 1)[lo:] / total
                upper = np.bincount(week_index, selected >= rounded, minlength=hi + 1)[lo:] / total
                values = np.array([w[metric + label] for w in weeks])
                require(np.all((lower - 1e-9 <= values) & (values <= upper + 1e-9)),
                        f"inconsistent weekly {metric}{label}")
            observed = r["challenge"]["tpr@" + label]
            if own.any():
                rate(observed)
                # Some original models computed rates in float64 and stored float32 scores.
                # Counts at the rounded threshold can legitimately lie on either side.
                selected = scores["challenge"][own]
                rounded = np.float32(threshold)
                require((selected > rounded).mean() - 1e-9 <= observed <=
                        (selected >= rounded).mean() + 1e-9, "inconsistent challenge detection rate")
            else:
                require(observed is None, "unexpected detection rate for empty challenge subset")
        p = np.clip(scores["eval"].astype(float), 1e-7, 1 - 1e-7)
        loss = -np.where(y == 1, np.log(p), np.log1p(-p)).mean()
        require(np.isclose(loss, r["eval_logloss"], rtol=1e-5, atol=1e-7), "incorrect evaluation log-loss")
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inventory", action="store_true", help="fast file-presence check for progress displays")
    ap.add_argument("--tabm-check", action="store_true", help="check the five additional TabM runs separately")
    ap.add_argument("--second-origin", action="store_true", help="check the 30 additional time-origin runs")
    args = ap.parse_args()
    if args.second_origin and args.tabm_check:
        ap.error("choose one additional experiment")
    runs = list(plan())
    if args.second_origin:
        runs = [("second_origin", "Win64", model, split, mode, seed)
                for model, splits in (("lgbm", ("origin2",)), ("xgb", ("origin1", "origin2")))
                for split in splits for mode in ("matched_random", "matched_temporal") for seed in range(5)]
    if args.tabm_check:
        runs = [("tabm_member_batches", "Win64", "tabm", "longgap", "temporal", s) for s in range(5)]
    missing, incomplete = [], []
    for tag, ds, model, split, mode, seed in runs:
        stem = f"{model}_{split}{VAL_SUFFIX[mode]}_s{seed}"
        name = f"{tag}/{ds}/{stem}"
        path = ROOT / "results" / (name + ".json")
        pred = path.parent / "preds" / (stem + ".npz")
        if not path.exists():
            missing.append(name)
            continue
        try:
            require(path.stat().st_size and pred.stat().st_size, "empty result file")
            if not args.inventory:
                r = validate(path, pred, ds, model, split, mode, seed)
                if tag == "second_origin" and model == "xgb":
                    require(r["params"].get("device") == "cuda", "XGBoost comparison requires CUDA on both dates")
                if tag == "ablation_nocat":
                    require(r["params"].get("use_categorical") is False, "incorrect categorical ablation")
                if tag == "tabm_member_batches":
                    require(r["params"].get("member_batches") is True and r["params"].get("grad_clip") == 1,
                            "incorrect TabM ablation")
        except INVALID_RESULT as exc:
            incomplete.append((name, str(exc)))
    done = len(runs) - len(missing) - len(incomplete)
    print(f"planned {len(runs)}, done {done}, missing {len(missing)}, incomplete {len(incomplete)}")
    for name in missing:
        print("  missing   ", name)
    for name, reason in incomplete:
        print(f"  incomplete {name}: {reason}")
    return int(bool(missing or incomplete))


if __name__ == "__main__":
    raise SystemExit(main())
