#!/usr/bin/env python3
"""How many evaluation files have an exact feature-vector twin among the training files?

Different files (different sha256) can still map to the same 2,568 numbers, e.g. repacked
copies of one malware sample. A twin in training makes a test file easy for any model, so a
high share would inflate every score. Checked for Win64 under both splits.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from run import SPLITS, Data, ROOT


def row_hashes(X: np.ndarray, chunk: int = 20_000) -> np.ndarray:
    out = []
    for i in range(0, len(X), chunk):
        block = np.ascontiguousarray(X[i:i + chunk])
        out += [hashlib.blake2b(row.tobytes(), digest_size=12).digest() for row in block]
    return np.array(out, dtype=object)


def main() -> None:
    data = Data("Win64")
    result = {}
    for split_name in ("longgap", "official"):
        split = SPLITS[split_name]
        Xf, yf, _ = data.take(split["fit"][0], split["val"][1])
        Xe, ye, we = data.take(*split["eval"])
        hf, he = row_hashes(Xf), row_hashes(Xe)
        train_set = set(hf)
        label_of = {}
        for h, y in zip(hf, yf):
            label_of.setdefault(h, set()).add(int(y))
        twin = np.array([h in train_set for h in he])
        same_label = np.array([h in label_of and int(y) in label_of[h] for h, y in zip(he, ye)])
        conflicting = int(sum(len(v) > 1 for v in label_of.values()))
        result[split_name] = {
            "eval_files": int(len(he)),
            "with_train_twin": float(twin.mean()),
            "with_train_twin_benign": float(twin[ye == 0].mean()),
            "with_train_twin_malicious": float(twin[ye == 1].mean()),
            "twin_with_same_label": float(same_label[twin].mean()) if twin.any() else None,
            "train_vectors_with_both_labels": conflicting,
        }
        print(split_name, json.dumps(result[split_name]), flush=True)
    (ROOT / "results" / "twins_Win64.json").write_text(json.dumps(result, indent=2))
    print("TWINS DONE")


if __name__ == "__main__":
    main()
