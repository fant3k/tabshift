#!/usr/bin/env python3
"""Aggregate final runs into tables with confidence intervals, paired comparisons and figures.

    summarize.py [--tag final] [--out results/report]

Uncertainty is reported two ways:
  * spread over seeds (mean ± sd): how much a result depends on training randomness;
  * 95% bootstrap intervals that also cover sampling of the data:
      - per-week metrics: moving-block bootstrap over evaluation weeks (blocks of 4 weeks,
        since neighbouring weeks are correlated), on the seed-averaged weekly values;
      - evasive samples: bootstrap over samples, on each sample's detection rate across seeds.
Model comparisons are paired: the same resampled weeks or samples are used for both models,
so the interval is for the difference itself.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("TABSHIFT_ROOT", "/data/tabshift"))
ORDER = ["lgbm", "xgb", "catboost", "mlp", "tabm"]
NAMES = {"lgbm": "LightGBM", "xgb": "XGBoost", "catboost": "CatBoost", "mlp": "MLP", "tabm": "TabM"}
B = 2000
RNG = np.random.default_rng(0)


# ----------------------------------------------------------------------------- loading
def load(tag: str) -> dict:
    """{(dataset, split, val_mode, model): [run, ...]} with predictions attached."""
    groups = defaultdict(list)
    for path in sorted((ROOT / "results" / tag).glob("*/*.json")):
        r = json.loads(path.read_text())
        npz = path.parent / "preds" / f"{path.stem}.npz"
        r["preds"] = dict(np.load(npz, allow_pickle=False)) if npz.exists() else None
        groups[(r["dataset"], r["split"], r.get("val_mode", "temporal"), r["model"])].append(r)
    return groups


def week_matrix(runs: list, key: str) -> np.ndarray:
    return np.array([[w[key] for w in r["weeks"]] for r in runs])  # (seeds, weeks)


def evasive_detection(runs: list, thr_key: str) -> np.ndarray:
    """Per evasive sample (own file type, after calibration): share of seeds that flag it."""
    rows = []
    for r in runs:
        p = r["preds"]
        lo, hi = r["weeks"][0]["week"], r["weeks"][-1]["week"]
        own = (p["challenge_type"] == r["dataset"]) & (p["challenge_week"] >= lo) & (p["challenge_week"] <= hi)
        rows.append(p["challenge_score"][own] >= r["thresholds"][thr_key])
    return np.mean(rows, axis=0)


# ----------------------------------------------------------------------------- bootstrap
def block_indices(n: int, block: int = 4) -> np.ndarray:
    starts = RNG.integers(0, n - block + 1, size=(B, int(np.ceil(n / block))))
    idx = (starts[:, :, None] + np.arange(block)).reshape(B, -1)[:, :n]
    return idx


def ci(samples: np.ndarray) -> tuple[float, float]:
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def weekly_ci(values: np.ndarray) -> tuple[float, float]:
    idx = block_indices(len(values))
    return ci(values[idx].mean(axis=1))


def sample_ci(values: np.ndarray) -> tuple[float, float]:
    idx = RNG.integers(0, len(values), size=(B, len(values)))
    return ci(values[idx].mean(axis=1))


def fmt(mean: float, lo: float, hi: float, pct: bool = True) -> str:
    if pct:
        return f"{100 * mean:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"
    return f"{mean:.4f} [{lo:.4f}, {hi:.4f}]"


def seed_sd(runs: list, key: str, pct: bool = True) -> str:
    v = np.array([r[key] for r in runs]) * (100 if pct else 1)
    return f"{v.mean():.{1 if pct else 4}f} ± {v.std():.{1 if pct else 4}f}"


# ----------------------------------------------------------------------------- tables
def main_table(groups, dataset, split, val_mode) -> list[str]:
    out = [f"### {dataset}, {split} split, {val_mode} validation", "",
           "Per-week metrics averaged over evaluation weeks; 95% block-bootstrap intervals over weeks. "
           "Evasive: own-type challenge samples first seen after calibration; 95% bootstrap over samples. "
           "Seed spread is mean ± sd over seeds.", "",
           "| model | seeds | ROC AUC | TPR @1% thr | realised FPR @1% thr | TPR @0.1% thr | realised FPR @0.1% thr "
           "| evasive TPR @1% | evasive TPR @0.1% | TPR @0.1%, seed spread |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    n_ev = None
    for m in ORDER:
        runs = groups.get((dataset, split, val_mode, m))
        if not runs:
            continue
        # A 0.1% threshold needs enough benign calibration files to be estimated at all: with
        # fewer than 5 files above it, it is essentially the single highest benign score.
        thin = runs[0].get("n_calib_benign", 10**6) * 1e-3 < 5
        cells = []
        for key, pct in (("auc", False), ("tpr@1%", True), ("fpr@1%", True), ("tpr@0.1%", True), ("fpr@0.1%", True)):
            if thin and key.endswith("0.1%"):
                cells.append("n/a")
                continue
            v = week_matrix(runs, key).mean(axis=0)
            cells.append(fmt(v.mean(), *weekly_ci(v), pct=pct))
        if runs[0]["preds"] is not None and runs[0]["challenge"]["n"]:
            for thr in ("1%", "0.1%"):
                if thin and thr == "0.1%":
                    cells.append("n/a")
                    continue
                d = evasive_detection(runs, thr)
                n_ev = len(d)
                cells.append(fmt(d.mean(), *sample_ci(d)))
        else:
            cells += ["–", "–"]
        cells.append("n/a" if thin else seed_sd(runs, "mean_tpr@0.1%"))
        out.append(f"| {NAMES[m]} | {len(runs)} | " + " | ".join(cells) + " |")
    if n_ev:
        out.append(f"\nEvasive samples in this setting: {n_ev}.")
    first = next((groups[(dataset, split, val_mode, m)][0] for m in ORDER if (dataset, split, val_mode, m) in groups), None)
    if first is not None:
        n_cal = first.get("n_calib_benign")
        if n_cal:
            out.append(f"Thresholds were fixed on {n_cal} benign calibration files"
                       + (" (too few for a 0.1% threshold; the 1% threshold rests on about "
                          f"{round(n_cal * 0.01)} files above it)." if n_cal * 1e-3 < 5 else "."))
    return out + [""]


def paired_table(groups, dataset, split, val_mode, ref: str = "xgb") -> list[str]:
    ref_runs = groups.get((dataset, split, val_mode, ref))
    if not ref_runs:
        return []
    out = [f"#### Paired differences against {NAMES[ref]} ({dataset}, {split}, {val_mode})", "",
           "Difference = model minus reference, in percentage points (AUC in absolute units). "
           "Bold: the 95% interval excludes zero.", "",
           "| model | Δ ROC AUC | Δ TPR @0.1% thr | Δ realised FPR @1% thr | Δ evasive TPR @1% |", "|---|---|---|---|---|"]
    for m in ORDER:
        runs = groups.get((dataset, split, val_mode, m))
        if not runs or m == ref:
            continue
        thin = runs[0].get("n_calib_benign", 10**6) * 1e-3 < 5
        cells = []
        for key, pct in (("auc", False), ("tpr@0.1%", True), ("fpr@1%", True)):
            if thin and key.endswith("0.1%"):
                cells.append("n/a")
                continue
            d = week_matrix(runs, key).mean(0) - week_matrix(ref_runs, key).mean(0)
            cells.append(bold_if(d.mean(), *weekly_ci(d), pct))
        if runs[0]["preds"] is not None and ref_runs[0]["preds"] is not None and runs[0]["challenge"]["n"]:
            d = evasive_detection(runs, "1%") - evasive_detection(ref_runs, "1%")
            cells.append(bold_if(d.mean(), *sample_ci(d), True))
        else:
            cells.append("–")
        out.append(f"| {NAMES[m]} | " + " | ".join(cells) + " |")
    return out + [""]


def bold_if(mean, lo, hi, pct):
    s = 100 if pct else 1
    digits = 1 if pct else 4
    text = f"{s * mean:+.{digits}f} [{s * lo:+.{digits}f}, {s * hi:+.{digits}f}]"
    return f"**{text}**" if lo > 0 or hi < 0 else text


def drift_table(groups, dataset, split) -> list[str]:
    width = 6 if split == "official" else 8
    out = [f"### Drift: first {width} versus last {width} evaluation weeks ({dataset}, {split}, temporal validation)", "",
           "| model | ROC AUC early → late | realised FPR @1% thr early → late | TPR @0.1% thr early → late |",
           "|---|---|---|---|"]
    for m in ORDER:
        runs = groups.get((dataset, split, "temporal", m))
        if not runs:
            continue
        cells = []
        for key, pct in (("auc", False), ("fpr@1%", True), ("tpr@0.1%", True)):
            v = week_matrix(runs, key).mean(0)
            a, b = v[:width].mean(), v[-width:].mean()
            cells.append(f"{a:.4f} → {b:.4f}" if not pct else f"{100 * a:.2f} → {100 * b:.2f}")
        out.append(f"| {NAMES[m]} | " + " | ".join(cells) + " |")
    return out + [""]


def validation_table(groups, dataset="Win64", split="longgap") -> list[str]:
    """TabReD's question: does a random hold-out mislead model selection?"""
    out = ["### Random versus temporal validation (Win64, long-gap split)", "",
           "temporal/random: the model trains on weeks 1-8 (temporal) or on weeks 1-10 minus a random hold-out (random). "
           "matched_*: both train on the same rows (weeks 1-8 minus a fixed hold-out) and differ only in the validation set.", "",
           "Validation log-loss is what model selection sees; evaluation log-loss is what the model "
           "actually achieves on later weeks. Optimism = evaluation minus validation.", "",
           "| model | validation | val log-loss | eval log-loss | optimism | TPR @0.1% thr | realised FPR @1% thr | evasive TPR @1% |",
           "|---|---|---|---|---|---|---|---|"]
    ranks = {}
    for vm in ("temporal", "random", "matched_temporal", "matched_random"):
        rows = []
        for m in ORDER:
            runs = groups.get((dataset, split, vm, m))
            if not runs or "val_logloss" not in runs[0]:
                continue
            vl = np.mean([r["val_logloss"] for r in runs])
            el = np.mean([r["eval_logloss"] for r in runs])
            ev = evasive_detection(runs, "1%").mean() if runs[0]["preds"] is not None else float("nan")
            rows.append((m, vl, el))
            out.append(f"| {NAMES[m]} | {vm} | {vl:.4f} | {el:.4f} | {el - vl:+.4f} | "
                       f"{100 * np.mean([r['mean_tpr@0.1%'] for r in runs]):.1f} | "
                       f"{100 * np.mean([r['mean_fpr@1%'] for r in runs]):.2f} | {100 * ev:.1f} |")
        if rows:
            ranks[vm] = ([NAMES[m] for m, vl, _ in sorted(rows, key=lambda x: x[1])],
                         [NAMES[m] for m, _, el in sorted(rows, key=lambda x: x[2])])
    for vm, (by_val, by_eval) in ranks.items():
        out.append(f"\n{vm} validation ranks models as {' < '.join(by_val)}; "
                   f"on later weeks the order is {' < '.join(by_eval)} (lower log-loss first).")
    return out + [""]


def weekly_logloss(runs: list) -> np.ndarray:
    """Evaluation log-loss per week, averaged over seeds (from the saved predictions)."""
    out = []
    for r in runs:
        p = r["preds"]
        y, s, w = p["eval_y"].astype(np.float64), np.clip(p["eval_score"].astype(np.float64), 1e-7, 1 - 1e-7), p["eval_week"]
        ll = -(y * np.log(s) + (1 - y) * np.log(1 - s))
        out.append([ll[w == week].mean() for week in sorted(set(w))])
    return np.mean(out, axis=0)


def validation_pairs(groups, dataset="Win64", split="longgap") -> list[str]:
    """Paired effect of the validation mode on what the selected model achieves on later weeks."""
    out = ["#### Effect of the validation mode on later weeks (paired over evaluation weeks)", "",
           "Δ = (random-validation model) − (temporal-validation model). Positive Δ log-loss means the random "
           "hold-out picked a worse model for the future. In the unmatched pair the random mode also trains on the "
           "two most recent weeks; the matched pair removes that difference. Bold: 95% interval excludes zero.", "",
           "| model | pair | Δ eval log-loss | Δ TPR @0.1% thr (pp) | Δ realised FPR @1% thr (pp) |", "|---|---|---|---|---|"]
    for m in ORDER:
        for a, b, name in (("random", "temporal", "unmatched"), ("matched_random", "matched_temporal", "matched data")):
            ra, rb = groups.get((dataset, split, a, m)), groups.get((dataset, split, b, m))
            if not ra or not rb or ra[0]["preds"] is None or rb[0]["preds"] is None:
                continue
            d_ll = weekly_logloss(ra) - weekly_logloss(rb)
            cells = [bold_if(d_ll.mean(), *weekly_ci(d_ll), False)]
            for key in ("tpr@0.1%", "fpr@1%"):
                d = week_matrix(ra, key).mean(0) - week_matrix(rb, key).mean(0)
                cells.append(bold_if(d.mean(), *weekly_ci(d), True))
            out.append(f"| {NAMES[m]} | {name} | " + " | ".join(cells) + " |")
    return out + [""]


def ablation_table(groups, abl_groups) -> list[str]:
    out = ["### Ablation: LightGBM without native categorical handling (Win64)", "",
           "| split | variant | seeds | TPR @0.1% thr | evasive TPR @1% | Δ evasive vs native, 95% CI |",
           "|---|---|---|---|---|---|"]
    for split in ("longgap", "official"):
        base = groups.get(("Win64", split, "temporal", "lgbm"))
        abl = abl_groups.get(("Win64", split, "temporal", "lgbm"))
        if not base or not abl:
            continue
        for name, runs in (("native categorical", base), ("plain numeric", abl)):
            ev = evasive_detection(runs, "1%")
            out.append(f"| {split} | {name} | {len(runs)} | {100 * np.mean([r['mean_tpr@0.1%'] for r in runs]):.1f} | "
                       f"{fmt(ev.mean(), *sample_ci(ev))} | "
                       + ("" if runs is base else bold_if((d := evasive_detection(abl, "1%") - evasive_detection(base, "1%")).mean(),
                                                         *sample_ci(d), True)) + " |")
    return out + [""]


def tabm_training_table(main_runs, variants):
    key = ("Win64", "longgap", "temporal", "tabm")
    base = {r["seed"]: r for r in main_runs.get(key, [])}
    alt = {r["seed"]: r for r in variants.get(key, [])}
    seeds = sorted(base.keys() & alt.keys())
    if not seeds:
        return []
    rows = ["### TabM training sensitivity on Win64", "",
            "Both variants use the same seeds: " + ", ".join(map(str, seeds)) + ".", "",
            "| Training variant | Mean weekly detection at the strict threshold | Realised false-alarm rate |",
            "|---|---:|---:|"]
    for label, runs in (("Original", base), ("Per-member batches with gradient clipping", alt)):
        tpr = np.mean([runs[s]["mean_tpr@0.1%"] for s in seeds])
        fpr = np.mean([runs[s]["mean_fpr@0.1%"] for s in seeds])
        rows.append(f"| {label} | {tpr:.2%} | {fpr:.2%} |")
    return rows + [""]


# ----------------------------------------------------------------------------- figures
def figures(groups, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Trees in blues/purple, networks in warm colours, so the two families read apart at a glance.
    colors = dict(zip(ORDER, ["#1f5fa8", "#5aa0d8", "#7b4fa0", "#d1495b", "#f0a030"]))
    panels = [("auc", "ROC AUC", False), ("tpr@0.1%", "Detection rate at the 0.1% threshold", True),
              ("fpr@1%", "Realised false-positive rate at the 1% threshold", True)]
    for dataset, split in sorted({(d, s) for d, s, v, _ in groups if v == "temporal"}):
        first = next(runs[0] for (d, s, v, _), runs in groups.items()
                     if (d, s, v) == (dataset, split, "temporal"))
        shown = [p for p in panels if p[0] != "tpr@0.1%" or first.get("n_calib_benign", 0) * 0.001 >= 5]
        fig, axes = plt.subplots(1, len(shown), figsize=(5 * len(shown), 4))
        for ax, (key, title, pct) in zip(axes, shown):
            for m in ORDER:
                runs = groups.get((dataset, split, "temporal", m))
                if not runs:
                    continue
                gaps = [w["gap_weeks"] for w in runs[0]["weeks"]]
                ys = week_matrix(runs, key) * (100 if pct else 1)
                ax.plot(gaps, ys.mean(0), color=colors[m], label=NAMES[m], linewidth=1.6)
                ax.fill_between(gaps, ys.min(0), ys.max(0), color=colors[m], alpha=0.15, linewidth=0)
            if key == "fpr@1%":
                ax.axhline(1.0, color="black", linestyle=":", linewidth=1, label="target 1%")
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("weeks since thresholds were fixed")
            ax.set_ylabel("%" if pct else "")
            ax.grid(alpha=0.25)
        axes[-1].legend(frameon=False, fontsize=8)
        fig.suptitle(f"{dataset}, {split} split (line: mean over seeds; band: min–max over seeds)", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"drift_{dataset}_{split}.png", dpi=160)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="final")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--partial", action="store_true", help="generate an explicitly labelled interim report")
    args = ap.parse_args()
    if args.tag == "final" and not args.partial:
        subprocess.run([sys.executable, str(Path(__file__).with_name("audit.py"))], check=True)
    out = args.out or ROOT / "results" / ("report_partial" if args.partial else "report")
    out.mkdir(parents=True, exist_ok=True)

    groups = load(args.tag)
    if not groups:
        ap.error(f"no results for tag {args.tag!r}")
    abl = load("ablation_nocat") if args.tag == "final" and (ROOT / "results" / "ablation_nocat").exists() else {}
    lines = ["# Interim results" if args.partial else "# Results", ""]
    for dataset, split, val_mode in sorted({(d, s, v) for d, s, v, _ in groups},
                                           key=lambda k: (k[0] != "Win64", k[0], k[1], k[2])):
        lines += main_table(groups, dataset, split, val_mode)
        lines += paired_table(groups, dataset, split, val_mode)
    for split in ("longgap", "official"):
        lines += drift_table(groups, "Win64", split)
    lines += validation_table(groups)
    lines += validation_pairs(groups)
    if abl:
        lines += ablation_table(groups, abl)
    if args.tag == "final" and (ROOT / "results" / "tabm_member_batches").is_dir():
        lines += tabm_training_table(groups, load("tabm_member_batches"))
    (out / "results.md").write_text("\n".join(lines))
    figures(groups, out)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
