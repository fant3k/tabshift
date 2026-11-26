"""Verify the public CPU demo against its prediction archives and reported tables."""
import hashlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import calibration, second_origin, threshold_replay, xgb_tree_counts
from audit import validate


def main():
    folder = ROOT / "results/final/Win64"
    preds = folder / "preds"
    lines = (preds / "SHA256SUMS").read_text().splitlines()
    hashes = {filename: digest for digest, filename in (line.split() for line in lines)}
    for seed in range(5):
        stem = f"lgbm_longgap_s{seed}"
        path = preds / (stem + ".npz")
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path.name]:
            raise ValueError(f"Checksum mismatch for {path.name}")
        validate(folder / (stem + ".json"), path, "Win64", "lgbm", "longgap", "temporal", seed)
    print("Verified five archive checksums, 260 weekly AUCs, frozen thresholds and error rates.")
    report = ROOT / "results/report"
    for name, write in (("threshold_replay", threshold_replay.write_replay),
                        ("calibration_sensitivity", calibration.write_table)):
        stream = io.StringIO()
        write(ROOT, stream)
        if stream.getvalue() != (report / (name + ".csv")).read_text():
            raise ValueError(f"Published {name} differs from predictions")
        print(f"Reproduced {name}.csv from per-file predictions.")
    manuscript = (ROOT / "REPORT.md").read_text()
    if second_origin.summarize(report / "second_origin_weeks.csv") not in manuscript:
        raise ValueError("Two-date comparison differs from the published table")
    print("Reproduced the two-date comparison from 800 weekly records.")
    table, deviation = xgb_tree_counts.summarize(report / "xgb_tree_counts.csv")
    if table not in manuscript or deviation >= 2e-8:
        raise ValueError("Published tree-count data disagree with the report or the original XGBoost diagonal")
    print(f"Reproduced the tree-count tables. Maximum diagonal discrepancy: {deviation:.8g}.")


if __name__ == "__main__":
    main()
