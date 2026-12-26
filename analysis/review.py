"""Reproduce the headline results on a CPU from the published run records."""
import argparse
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("lgbm", "xgb", "catboost", "mlp", "tabm")


def runs(model, suffix="", *, dataset="Win64"):
    mode = {"": "temporal", "_mrand": "matched_random", "_mtemp": "matched_temporal"}[suffix]
    directory = ROOT / "results/final" / dataset
    result = []
    for seed in range(5 if dataset == "Win64" else 3):
        path = directory / f"{model}_longgap{suffix}_s{seed}.json"
        run = json.loads(path.read_text())
        identity = tuple(run[k] for k in ("dataset", "model", "split", "val_mode", "seed"))
        if identity != (dataset, model, "longgap", mode, seed):
            raise ValueError(f"Incorrect configuration in {path}")
        if [w["week"] for w in run["weeks"]] != list(range(13, 65)):
            raise ValueError(f"Unexpected evaluation weeks in {path}")
        result.append(run)
    return result


def weekly(records, metric):
    return [mean(w[metric] for w in week) for week in zip(*(r["weeks"] for r in records), strict=True)]


def read_replay(stream, records):
    """Validate the published Win64 replay using only the CSV and weekly run records."""
    reader = csv.DictReader(stream)
    columns = {"seed", "week", "history_first", "history_last", "history_benign",
               "benign", "malicious", "frozen_fp", "frozen_fn", "updated_fp", "updated_fn"}
    headers = reader.fieldnames or []
    if set(headers) != columns or len(headers) != len(columns):
        raise ValueError("Unexpected or duplicate replay columns")

    expected = {(run["seed"], week["week"]): week for run in records
                for week in run["weeks"] if week["week"] >= 22}
    cohorts = {}
    rows = []
    for raw in reader:
        location = f"Replay line {reader.line_num}"
        try:
            row = {key: int(value) for key, value in raw.items()}
        except (ValueError, TypeError) as error:
            raise ValueError(f"{location}: expected integer counts") from error
        week = row["week"]
        record = expected.pop((row["seed"], week), None)
        if record is None:
            raise ValueError(f"{location}: duplicate or unexpected seed-week")
        if (row["history_first"], row["history_last"]) != (week - 9, week - 6):
            raise ValueError(f"{location}: incorrect four-week history or label delay")

        benign, malicious = row["benign"], row["malicious"]
        cohort = (benign, malicious, row["history_benign"])
        if min(cohort) <= 0:
            raise ValueError(f"{location}: empty class or history")
        for policy in ("frozen", "updated"):
            if not (0 <= row[policy + "_fp"] <= benign and 0 <= row[policy + "_fn"] <= malicious):
                raise ValueError(f"{location}: impossible {policy} count")

        # Compare counts, allowing only floating-point roundoff from the stored rates.
        expected_fp = benign * record["fpr@1%"]
        expected_fn = malicious * (1 - record["tpr@1%"])
        if (benign + malicious != record["n"]
                or not isclose(row["frozen_fp"], expected_fp, rel_tol=0, abs_tol=1e-6)
                or not isclose(row["frozen_fn"], expected_fn, rel_tol=0, abs_tol=1e-6)):
            raise ValueError(f"{location}: class sizes or frozen counts differ from weekly record")
        if cohorts.setdefault(week, cohort) != cohort:
            raise ValueError(f"{location}: different population counts across seeds")
        rows.append(row)

    if expected:
        raise ValueError("Missing replay seed-week records")
    # Earlier history predates the CSV. Check overlapping weeks without assuming
    # a constant number of benign files in each batch.
    for week, (_, _, actual) in cohorts.items():
        history = range(week - 9, week - 5)
        if all(w in cohorts for w in history) and sum(cohorts[w][0] for w in history) != actual:
            raise ValueError(f"Replay week {week}: inconsistent history count")
    return rows


def figure(records, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter

    fig, axes = plt.subplots(2, 1, figsize=(10, 4.85), sharex=True)
    fig.subplots_adjust(left=.28, right=.97, top=.83, bottom=.18, hspace=.32)
    paper, ink, teal, muted = "#faf9f6", "#172b36", "#006459", "#445964"
    fig.set_facecolor(paper)
    fig.text(.035, .90, "A year at a frozen alert threshold", color=ink, fontsize=20, weight="bold")
    x = list(range(1, 53))
    fp = [10_000 * v for v in weekly(records, "fpr@1%")]
    auc = weekly(records, "auc")
    for ax, values, color in zip(axes, (fp, auc), (teal, "#455c95")):
        ax.set_facecolor(paper)
        ax.axvspan(.5, 8.5, color=color, alpha=.07, lw=0)
        ax.axvspan(44.5, 52.5, color=color, alpha=.07, lw=0)
        ax.plot(x, values, color=color, lw=1.7)
        for start in (0, 44):
            ax.hlines(mean(values[start:start+8]), start+.5, start+8.5, color=color, linewidth=3)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, colors=muted, labelsize=9, pad=5)
        ax.grid(axis="y", color=ink, alpha=.10)
        ax.set_xlim(.5, 52.5)
    axes[0].axhline(100, ls="--", lw=1, color=muted)
    axes[0].text(20, 108, "calibration target", fontsize=8, color=muted)
    axes[0].set_ylim(0, max(fp)*1.12)
    axes[1].yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    axes[1].set_xticks([1,8,16,24,32,40,45,52])
    axes[1].set_xlabel("Weeks since calibration", color=ink, labelpad=7)
    for y, title, value in ((.71, "False alarms per 10,000\nbenign files", f"{mean(fp[:8]):.0f} → {mean(fp[-8:]):.0f}"),
                            (.32, "ROC AUC", f"{mean(auc[:8]):.4f} → {mean(auc[-8:]):.4f}")):
        fig.text(.035, y, title, color=muted, fontsize=10)
        fig.text(.035, y-.08, value, color=ink, fontsize=16, weight="bold")
    fig.text(.035, .035, "Win64  ·  LightGBM  ·  5 seeds  ·  shaded windows show the first and last 8 weeks",
             fontsize=9, color=muted)
    fig.savefig(path, dpi=170, facecolor=paper)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=Path, help="also render the README figure (requires Matplotlib)")
    args = parser.parse_args()
    print("Win64 errors per 10,000 files of each class, first vs last 8 weeks at the frozen 1% threshold")
    for model in MODELS:
        records = runs(model)
        fp = [10_000 * v for v in weekly(records, "fpr@1%")]
        fn = [10_000 * (1-v) for v in weekly(records, "tpr@1%")]
        print(f"{model:9} false alarms {mean(fp[:8]):.0f} -> {mean(fp[-8:]):.0f}    "
              f"misses {mean(fn[:8]):.0f} -> {mean(fn[-8:]):.0f}")
    for model in ("lgbm", "xgb"):
        diff = [a["eval_logloss"]-b["eval_logloss"] for a, b in zip(runs(model, "_mrand"), runs(model, "_mtemp"), strict=True)]
        print(f"{model:9} random minus temporal log-loss {mean(diff):+.5f}, positive in {sum(v>0 for v in diff)}/5 seeds")
    with (ROOT / "results/report/threshold_replay.csv").open(newline="") as f:
        rows = read_replay(f, runs("lgbm"))
    for policy in ("frozen", "updated"):
        fp = mean(r[f"{policy}_fp"] / r["benign"] for r in rows)
        fn = mean(r[f"{policy}_fn"] / r["malicious"] for r in rows)
        print(f"{policy:9} replay weeks 22–64: {10000*fp:.0f} false alarms and {10000*fn:.0f} misses per 10,000 of each class")
    if args.figure:
        figure(runs("lgbm"), args.figure)


if __name__ == "__main__":
    main()
