"""Check hash overlap and UTC submission dates in the Win64 study indexes."""
import argparse
from itertools import combinations
from pathlib import Path

import polars as pl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index_dir", type=Path)
    args = parser.parse_args()
    sample_ids = {}
    for subset in ("train", "test", "challenge"):
        frame = pl.read_parquet(args.index_dir / f"meta_{subset}.parquet").filter(pl.col("keep"))
        sample_ids[subset] = set(frame["sha256"])
        if len(sample_ids[subset]) != frame.height:
            raise ValueError(f"Duplicate retained hashes in {subset}")
        days = (pl.from_epoch("first_submission_date").dt.date() -
                pl.col("week_start").str.to_date()).dt.total_days()
        offsets = frame.with_columns(days.alias("offset")).filter(~pl.col("offset").is_between(0, 6))
        print(f"{subset}: {frame.height} retained files, {offsets.height} dates outside assigned week")
        if offsets.height:
            print(offsets.group_by("week_start", "offset", "label").len().sort("week_start"))
    for left, right in combinations(sample_ids, 2):
        overlap = len(sample_ids[left] & sample_ids[right])
        print(f"{left}/{right}: {overlap} shared SHA-256 hashes")
        if overlap:
            raise ValueError(f"File overlap between {left} and {right}")


if __name__ == "__main__":
    main()
