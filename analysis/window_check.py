"""Check how endpoint choice and file format affect the frozen 1% FPR result."""
import argparse
import csv
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.review import MODELS, runs, weekly

FORMATS = ("Win64", "Win32", "Dot_Net", "APK", "ELF", "PDF")
WIDTHS = range(4, 27)
SCALE = 10_000


def compare(series, width):
    """Compare equal non-overlapping endpoints, retaining each seed as a pair."""
    if not series or any(len(values) != len(series[0]) for values in series):
        raise ValueError("Expected aligned seed records")
    if width < 1 or 2 * width > len(series[0]):
        raise ValueError("Endpoint windows must be positive and disjoint")
    early = [mean(values[:width]) for values in series]
    late = [mean(values[-width:]) for values in series]
    diffs = [b - a for a, b in zip(early, late, strict=True)]
    return dict(first=mean(early), last=mean(late), change=mean(diffs),
                min_seed_change=min(diffs), max_seed_change=max(diffs),
                seeds_up=sum(d > 1e-9 for d in diffs), seeds=len(series))


def by_week(records):
    sizes = [w["n"] for w in records[0]["weeks"]]
    if any(type(n) is not int or n <= 0 for n in sizes):
        raise ValueError("Expected positive weekly file counts")
    result = []
    for r in records:
        if [w["n"] for w in r["weeks"]] != sizes:
            raise ValueError("Week sizes differ across seeds")
        rates = [w["fpr@1%"] for w in r["weeks"]]
        if not all(type(v) in (float, int) and 0 <= v <= 1 for v in rates):
            raise ValueError("Invalid weekly false-positive rate")
        result.append([v * SCALE for v in rates])
    return result


def calculate():
    for dataset in FORMATS:
        for model in MODELS:
            series = by_week(runs(model, dataset=dataset))
            for width in WIDTHS:
                yield dict(dataset=dataset, model=model, weeks=width, **compare(series, width))


def table(rows):
    out = ["| Format | LightGBM | XGBoost | CatBoost | MLP | TabM |",
           "|---|---:|---:|---:|---:|---:|"]
    for dataset in FORMATS:
        cells = []
        for model in MODELS:
            values = {r["weeks"]: r["change"] for r in rows
                      if r["dataset"] == dataset and r["model"] == model}
            up = sum(v > 1e-9 for v in values.values())
            cells.append(f"{values[8]:+.1f} ({up}/{len(values)})")
        name = ".NET" if dataset == "Dot_Net" else dataset
        out.append("| " + " | ".join([name, *cells]) + " |")
    return "\n".join(out)


def write_csv(rows, stream):
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()})


def check_headline(rows, readme):
    row = next(r for r in rows if (r["dataset"], r["model"], r["weeks"]) == ("Win64", "lgbm", 8))
    auc = weekly(runs("lgbm"), "auc")
    first = readme.split("\n\n")[1]
    expected = (f"{mean(auc[:8]):.4f} to {mean(auc[-8:]):.4f}",
                f"{row['first']:.0f} to {row['last']:.0f} per 10,000 benign files")
    if any(value not in first for value in expected):
        raise ValueError("README headline differs from the eight-week comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="export all window widths and seed ranges")
    parser.add_argument("--check", action="store_true", help="compare with the published results")
    args = parser.parse_args()
    rows = list(calculate())
    summary = table(rows)
    print(summary)
    if args.check:
        check_headline(rows, (ROOT / "README.md").read_text())
        if summary not in (ROOT / "ERROR_ANALYSIS.md").read_text():
            raise ValueError("Window comparison differs from ERROR_ANALYSIS.md")
        win64 = [r for r in rows if r["dataset"] == "Win64"]
        if any(r["seeds_up"] != r["seeds"] for r in win64):
            raise ValueError("Win64 all-seeds result has changed")
        print(f"Verified {len(rows)} comparisons and all Win64 seed directions.")
    if args.csv:
        with args.csv.open("w", newline="") as stream:
            write_csv(rows, stream)


if __name__ == "__main__":
    main()
