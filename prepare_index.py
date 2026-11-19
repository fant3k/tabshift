#!/usr/bin/env python3
"""Build a per-row index for the vectorized EMBER2024 matrices and mark duplicate rows.

The weekly .jsonl files currently distributed on the Hub contain every record twice
(the second copy differs only in the `caps` and `mbc` fields added by a later update),
so the official vectorizer writes each sample into X_*.dat two times. This script records,
for every row of X_*.dat, which file and week it came from, and flags the first occurrence
of each sha256 as the one to keep.

Row order matches thrember.create_vectorized_features: files sorted by name, lines in order.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
from thrember.features import PEFeatureExtractor
from thrember.model import gather_feature_paths

ROOT = Path(os.environ.get("TABSHIFT_ROOT", "/data/tabshift"))
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "index"
OUT.mkdir(parents=True, exist_ok=True)
DIM = PEFeatureExtractor().dim

for subset in ("train", "test", "challenge"):
    rows, seen = [], set()
    for path in gather_feature_paths(DATA, subset):
        week_start = path.name[:10]
        with path.open() as fh:
            for line in fh:
                d = json.loads(line)
                first = d["sha256"] not in seen
                seen.add(d["sha256"])
                rows.append((d["sha256"], week_start, d.get("week_id"), d["first_submission_date"],
                             d["label"], d.get("family"), d.get("file_type"), first))
    meta = pl.DataFrame(rows, orient="row", schema=[
        "sha256", "week_start", "week_id", "first_submission_date", "label", "family", "file_type", "keep"])
    meta = meta.with_row_index("row")

    # The matrix must have exactly one row per jsonl line, and duplicate rows should be identical
    # in feature space (the fields that differ are not part of the feature vector).
    X = np.memmap(DATA / f"X_{subset}.dat", dtype=np.float32, mode="r").reshape(-1, DIM)
    assert X.shape[0] == meta.height, (subset, X.shape, meta.height)
    dup = meta.filter(~pl.col("keep")).head(2000)
    first_row = dict(meta.filter(pl.col("keep")).select("sha256", "row").iter_rows())
    identical = sum(np.array_equal(X[first_row[s]], X[r]) for s, r in dup.select("sha256", "row").iter_rows())

    if identical != dup.height:
        raise ValueError(f"{subset}: duplicate features disagree with the matrix row index")
    staged = OUT / f"meta_{subset}.parquet.tmp"
    meta.write_parquet(staged)
    staged.replace(OUT / f"meta_{subset}.parquet")
    kept = meta.filter(pl.col("keep"))
    print(f"{subset}: {meta.height} rows, {kept.height} unique files, "
          f"{kept['week_start'].n_unique()} weeks, malicious share {kept['label'].mean():.3f}; "
          f"duplicate rows identical in feature space: {identical}/{dup.height}")
