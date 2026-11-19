#!/usr/bin/env python3
"""Download one EMBER2024 file type and vectorize it into de-duplicated feature matrices.

    vectorize_types.py <FileType> [--per-week N]

Writes /data/tabshift/types/<FileType>/{X_train.dat, X_test.dat, meta_train.parquet, meta_test.parquet}.

Unlike thrember.create_vectorized_features this
  * keeps one row per sha256 (the distributed files list every record twice),
  * streams each weekly file out of the zip, so the raw .jsonl never has to fit on disk,
  * can keep a fixed, label-balanced number of files per week (--per-week), so that a large
    file type (Win32: 30,000 files a week) can be studied at the same size as Win64,
  * deletes each downloaded zip as soon as it has been processed.
Feature vectors come from the same thrember.PEFeatureExtractor, so all types share one layout.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(os.environ.get("TABSHIFT_ROOT", "/data/tabshift"))
SHA = re.compile(r'"sha256":\s*"([0-9a-f]{64})"')
LABEL = re.compile(r'"label":\s*(-?\d+|null)')


def process_member(args):
    zip_path, member, per_week, seed = args
    from thrember.features import PEFeatureExtractor
    extractor = PEFeatureExtractor()
    week_start = Path(member).name[:10]

    # Pass 1: cheap scan of ids and labels to de-duplicate and pick the rows to keep.
    first_line, labels = {}, {}
    with zipfile.ZipFile(zip_path) as zf, zf.open(member) as fh:
        for i, line in enumerate(fh):
            head = line[:4000].decode("utf-8", "ignore")
            sha = SHA.search(head)
            if sha is None:
                sha = SHA.search(line.decode("utf-8", "ignore"))
            sha = sha.group(1)
            if sha in first_line:
                continue
            lab = LABEL.search(head) or LABEL.search(line.decode("utf-8", "ignore"))
            lab = lab.group(1)
            if lab == "null":
                continue
            first_line[sha], labels[sha] = i, int(lab)
    shas = sorted(first_line)
    if per_week:
        rng = np.random.default_rng([seed, int(week_start.replace("-", ""))])
        keep = []
        for lab in (0, 1):
            group = [s for s in shas if labels[s] == lab]
            take = min(len(group), per_week // 2)
            keep += [group[j] for j in rng.choice(len(group), take, replace=False)]
        shas = keep
    wanted = {first_line[s]: s for s in shas}

    # Pass 2: full parse and feature extraction for the kept rows only.
    X = np.zeros((len(wanted), extractor.dim), dtype=np.float32)
    meta, k = [], 0
    with zipfile.ZipFile(zip_path) as zf, zf.open(member) as fh:
        for i, line in enumerate(fh):
            if i not in wanted:
                continue
            d = json.loads(line)
            X[k] = extractor.process_raw_features(d)
            meta.append((d["sha256"], week_start, d.get("week_id"), d["first_submission_date"], d["label"],
                         d.get("family"), d.get("file_type")))
            k += 1
    return member, X[:k], meta


def vectorize_split(file_type: str, split: str, per_week: int, workers: int) -> None:
    from dataset_source import feature_archive
    out = ROOT / "types" / file_type
    out.mkdir(parents=True, exist_ok=True)
    index = out / f"meta_{split}.parquet"
    if index.exists():
        from thrember.features import PEFeatureExtractor
        rows = pl.scan_parquet(index).select(pl.len()).collect().item()
        matrix = out / f"X_{split}.dat"
        expected_bytes = rows * PEFeatureExtractor().dim * np.dtype(np.float32).itemsize
        if rows and matrix.is_file() and matrix.stat().st_size == expected_bytes:
            print(f"{file_type} {split}: already prepared ({rows} rows)")
            return
        raise ValueError(f"Existing index and matrix disagree for {file_type} {split}: {matrix}")
    with feature_archive(f"{file_type}_{split}.zip") as zip_path:
        with zipfile.ZipFile(zip_path) as zf:
            members = sorted(m for m in zf.namelist() if m.endswith(".jsonl"))
        print(f"{file_type} {split}: {len(members)} weekly files", flush=True)

        x_path = out / f"X_{split}.dat"
        rows, seen = [], set()
        with open(x_path, "wb") as xf, mp.get_context("fork").Pool(workers) as pool:
            tasks = [(zip_path, m, per_week, 0) for m in members]
            for member, X, meta in pool.imap(process_member, tasks):  # imap keeps weekly order
                keep = np.array([m[0] not in seen for m in meta], dtype=bool)
                seen.update(m[0] for m in meta)
                X = X[keep]
                meta = [m for m, k in zip(meta, keep) if k]
                X.tofile(xf)
                rows += meta
                print(f"  {Path(member).name}: {len(meta)} files", flush=True)
    df = pl.DataFrame(rows, orient="row", schema=["sha256", "week_start", "week_id", "first_submission_date",
                                                  "label", "family", "file_type"])
    df = df.with_row_index("row").with_columns(pl.lit(True).alias("keep"))
    staged = out / f"meta_{split}.parquet.tmp"
    df.write_parquet(staged)
    staged.replace(out / f"meta_{split}.parquet")
    print(f"{file_type} {split}: {df.height} unique files, {df['week_start'].n_unique()} weeks, "
          f"malicious share {df['label'].mean():.3f}, matrix {x_path.stat().st_size / 1e9:.1f} GB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file_type")
    ap.add_argument("--per-week", type=int, default=0, help="label-balanced files kept per week (0 = all)")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    for split in ("test", "train"):
        vectorize_split(args.file_type, split, args.per_week, args.workers)
    print(f"VECTORIZE DONE {args.file_type}")


if __name__ == "__main__":
    main()
