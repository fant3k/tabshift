"""Reproduce the weekly Win64 LightGBM values behind the README figure."""
import argparse
import csv
import io
import sys
from itertools import zip_longest
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.review import ROOT, runs, weekly
from analysis.window_check import by_week

PUBLISHED = ROOT / "results/report/tabshift-win64.csv"


def render(records):
    """Average each week's five seeds before rounding for publication."""
    alarms = map(mean, zip(*by_week(records), strict=True))
    for run in records:
        for week in run["weeks"]:
            auc = week["auc"]
            if type(auc) not in (float, int) or not 0 <= auc <= 1:
                raise ValueError(f"Invalid ROC AUC for seed {run['seed']}, week {week['week']}")

    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\r\n")
    writer.writerow(("evaluation_week", "dataset_week",
                     "win64_lgbm_mean_false_alarms_per_10000_benign", "mean_auc"))
    weeks = zip(records[0]["weeks"], alarms, weekly(records, "auc"), strict=True)
    for index, (week, fp, auc) in enumerate(weeks, start=1):
        writer.writerow((index, week["week"], round(fp, 6), round(auc, 8)))
    return stream.getvalue().encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", type=Path, nargs="?", const=PUBLISHED, metavar="PATH",
                        help="verify a CSV byte for byte (defaults to the published table)")
    action.add_argument("--csv", type=Path, metavar="PATH", help="write the 52 weekly rows")
    args = parser.parse_args()
    try:
        data = render(runs("lgbm"))
        if args.check:
            with args.check.open("rb") as stream:
                for line, (actual, expected) in enumerate(zip_longest(stream, io.BytesIO(data)), start=1):
                    if actual != expected:
                        parser.error(f"{args.check}: line {line} differs from the regenerated CSV")
            print("Verified 52 Win64 LightGBM weeks against five run records.")
        else:
            args.csv.write_bytes(data)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
