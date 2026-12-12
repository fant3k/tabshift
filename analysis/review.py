"""Reproduce the headline results on a CPU from the published run records."""
import argparse
import csv
import json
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
    with (ROOT / "results/report/threshold_replay.csv").open() as f:
        rows = list(csv.DictReader(f))
    pairs = [(int(r["seed"]), int(r["week"])) for r in rows]
    if sorted(pairs) != [(s, w) for s in range(5) for w in range(22, 65)]:
        raise ValueError("Threshold replay has missing or duplicate seed-week records")
    for policy in ("frozen", "updated"):
        fp = mean(int(r[f"{policy}_fp"])/int(r["benign"]) for r in rows)
        fn = mean(int(r[f"{policy}_fn"])/int(r["malicious"]) for r in rows)
        print(f"{policy:9} replay weeks 22–64: {10000*fp:.0f} false alarms and {10000*fn:.0f} misses per 10,000 of each class")
    if args.figure:
        figure(runs("lgbm"), args.figure)


if __name__ == "__main__":
    main()
