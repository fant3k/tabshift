"""Exercise the Linux training CLI, archive validator and resume path on tiny numeric inputs."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
from thrember.features import PEFeatureExtractor

CODE = Path(__file__).resolve().parents[1]


def smoke(root):
    data, index = root / "data", root / "index"
    data.mkdir()
    index.mkdir()
    dim = PEFeatureExtractor().dim
    assert dim == 2568
    rng = np.random.default_rng(12)
    for subset, weeks in (("train", range(1, 53)), ("test", range(53, 65)), ("challenge", [15])):
        week = np.repeat(list(weeks), 16)
        y = np.arange(len(week)) % 2
        x = np.zeros((len(y), dim), dtype=np.float32)
        x[:, 0] = y + rng.normal(scale=0.4, size=len(y))
        x.tofile(data / f"X_{subset}.dat")
        pl.DataFrame({"row": np.arange(len(y)), "week_start": week, "label": y,
                      "keep": np.ones(len(y), dtype=bool), "file_type": ["Win64"] * len(y)}
                     ).write_parquet(index / f"meta_{subset}.parquet")
    argv = [sys.executable, CODE / "run.py", "--model", "lgbm", "--split", "longgap", "--threads", "2",
            "--params", '{"num_iterations": 12, "min_data_in_leaf": 4}']
    env = {**os.environ, "TABSHIFT_ROOT": str(root)}
    subprocess.run(argv, env=env, check=True)
    folder = root / "results/final/Win64"
    record = json.loads((folder / "lgbm_longgap_s0.json").read_text())
    assert len(record["weeks"]) == 52 and record["eval_auc"] > 0.8
    assert (folder / "preds/lgbm_longgap_s0.npz").is_file()
    resumed = subprocess.run(argv, env=env, capture_output=True, text=True, check=True)
    assert "verified, skipping" in resumed.stdout


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        smoke(Path(directory))
