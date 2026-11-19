#!/usr/bin/env python3
"""Download the Win64 part of EMBER2024 and the challenge set, and vectorize them with the
official tool (thrember.create_vectorized_features).

The de-duplicated row index is built afterwards by prepare_index.py. The other file types
go through vectorize_types.py, which de-duplicates while it vectorizes.
"""
from __future__ import annotations

import multiprocessing
import os
import zipfile
from pathlib import Path

import thrember

from dataset_source import feature_archive

ROOT = Path(os.environ.get("TABSHIFT_ROOT", "/data/tabshift"))

if __name__ == "__main__":
    # Python 3.14 defaults to the forkserver start method; thrember's worker pool needs fork.
    multiprocessing.set_start_method("fork")
    data = ROOT / "data"
    data.mkdir(parents=True, exist_ok=True)
    matrices = [data / f"X_{split}.dat" for split in ("train", "test", "challenge")]
    pending = data / ".preparing-win64"
    if pending.exists() or not all(p.is_file() and p.stat().st_size for p in matrices):
        if any(p.is_symlink() for p in matrices):
            raise RuntimeError("Incomplete linked Win64 matrices. Check their storage before rebuilding.")
        pending.touch()
        for archive in ("Win64_train.zip", "Win64_test.zip", "challenge.zip"):
            with feature_archive(archive) as path, zipfile.ZipFile(path) as files:
                files.extractall(data)
        thrember.create_vectorized_features(str(data))
        pending.unlink()
    print("WIN64 READY")
