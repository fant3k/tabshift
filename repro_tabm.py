#!/usr/bin/env python3
"""Sanity check of the TabM set-up: reproduce a published TabM result on the lab's own data.

Dataset: higgs-small from the TabM paper (Gorishniy et al., ICLR 2025), with the train/val/test
split and the tuned hyperparameters the authors publish in yandex-research/tabm
(paper/exp/tabm/higgs-small/0-evaluation/0.toml). Their reported test accuracy is the mean
over 15 seeds in paper/exp/tabm/higgs-small/0-evaluation/*/report.json.

Two variants are trained with 3 seeds each:
  lab   a re-implementation of the authors' training loop: noisy quantile transform,
        two-class cross-entropy, a different batch for every ensemble member, gradient
        clipping, early stopping on validation accuracy;
  ours  run.fit_nn('tabm'), the exact code used for every TabM result in this project, given
        the authors' model hyperparameters.
If both land near the published number, the TabM results on EMBER2024 are not an artefact of
a broken TabM set-up.

    repro_tabm.py --data /path/to/tabm-data/higgs-small --exp /path/to/tabm/paper/exp/tabm/higgs-small
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import time
import tomllib
from pathlib import Path

import numpy as np
import torch

import run

ROOT = Path(os.environ.get("TABSHIFT_ROOT", "/data/tabshift"))


def load(data: Path):
    part = {p: (np.load(data / f"X_num_{p}.npy").astype(np.float32), np.load(data / f"Y_{p}.npy").astype(np.int64))
            for p in ("train", "val", "test")}
    return part


def lab_variant(part, cfg, seed: int) -> float:
    from sklearn.preprocessing import QuantileTransformer
    import tabm

    dev = torch.device("cuda")
    torch.manual_seed(seed)
    Xtr, ytr = part["train"]
    qt = QuantileTransformer(n_quantiles=max(min(len(Xtr) // 30, 1000), 10), output_distribution="normal",
                             subsample=1_000_000_000, random_state=seed)
    qt.fit(Xtr + np.random.RandomState(seed).normal(0.0, 1e-5, Xtr.shape).astype(Xtr.dtype))
    X = {p: torch.as_tensor(qt.transform(x).astype(np.float32), device=dev) for p, (x, _) in part.items()}
    Y = {p: torch.as_tensor(y, device=dev) for p, (_, y) in part.items()}

    m, bb, k = cfg["model"], cfg["model"]["backbone"], cfg["model"]["k"]
    net = tabm.TabM.make(n_num_features=X["train"].shape[1], d_out=2, k=k, n_blocks=bb["n_blocks"],
                         d_block=bb["d_block"], dropout=bb["dropout"]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["optimizer"]["lr"], weight_decay=cfg["optimizer"]["weight_decay"])
    gen = torch.Generator(device=dev).manual_seed(seed)
    bs, n = cfg["batch_size"], len(X["train"])

    @torch.no_grad()
    def accuracy(p):
        net.eval()
        probs = []
        for i in range(0, len(X[p]), 8192):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(X[p][i:i + 8192]).float()
            probs.append(torch.softmax(out, dim=-1)[..., 1].mean(1))
        return float(((torch.cat(probs) > 0.5).long() == Y[p]).float().mean())

    best_val, best_test, bad = -1.0, None, 0
    while bad < cfg["patience"]:
        net.train()
        # Every ensemble member gets its own random batch (share_training_batches = false).
        order = torch.rand((k, n), generator=gen, device=dev).argsort(dim=1)
        for chunk in order.split(bs, dim=1):
            idx = chunk.transpose(0, 1)  # (batch, k)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(X["train"][idx])  # (batch, k, 2)
            loss = torch.nn.functional.cross_entropy(out.float().flatten(0, 1), Y["train"][idx].flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["gradient_clipping_norm"])
            opt.step()
        val = accuracy("val")
        if val > best_val:
            best_val, best_test, bad = val, accuracy("test"), 0
        else:
            bad += 1
    return best_test


def ours_variant(part, cfg, seed: int) -> float:
    bb = cfg["model"]["backbone"]
    params = {"lr": cfg["optimizer"]["lr"], "weight_decay": cfg["optimizer"]["weight_decay"], "k": cfg["model"]["k"],
              "n_blocks": bb["n_blocks"], "d_block": bb["d_block"], "dropout": bb["dropout"],
              "batch_size": cfg["batch_size"], "patience": cfg["patience"], "max_epochs": 1000}
    predict, _ = run.fit_nn("tabm", part["train"], part["val"], seed, params)
    Xte, yte = part["test"]
    return float(((predict(Xte) > 0.5).astype(np.int64) == yte).mean())


def ours_fixed_variant(part, cfg, seed: int) -> float:
    """run.fit_nn with the two training-loop options the authors use: own batches per member, clipping."""
    bb = cfg["model"]["backbone"]
    params = {"lr": cfg["optimizer"]["lr"], "weight_decay": cfg["optimizer"]["weight_decay"], "k": cfg["model"]["k"],
              "n_blocks": bb["n_blocks"], "d_block": bb["d_block"], "dropout": bb["dropout"],
              "batch_size": cfg["batch_size"], "patience": cfg["patience"], "max_epochs": 1000,
              "member_batches": True, "grad_clip": cfg["gradient_clipping_norm"]}
    predict, _ = run.fit_nn("tabm", part["train"], part["val"], seed, params)
    Xte, yte = part["test"]
    return float(((predict(Xte) > 0.5).astype(np.int64) == yte).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--exp", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--variants", default="lab,ours")
    args = ap.parse_args()

    cfg = tomllib.loads((args.exp / "0-evaluation" / "0.toml").read_text())
    published = [json.load(open(f))["metrics"]["test"]["score"]
                 for f in sorted(glob.glob(str(args.exp / "0-evaluation" / "*" / "report.json")))]
    part = load(args.data)
    # Results are written after every seed and reused, so the check can be stopped and resumed.
    out_path = ROOT / "results" / f"repro_tabm_{args.data.name}.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    out.update({"dataset": args.data.name, "published_seeds": len(published),
                "published_mean": statistics.mean(published), "published_sd": statistics.pstdev(published)})
    print(f"published TabM test accuracy: {out['published_mean']:.4f} ± {out['published_sd']:.4f} "
          f"({len(published)} seeds)", flush=True)
    variants = {"lab": lab_variant, "ours": ours_variant, "ours_fixed": ours_fixed_variant}
    for name in args.variants.split(","):
        done = {int(k): v for k, v in out.get(name, {}).get("by_seed", {}).items()}
        for seed in range(args.seeds):
            if seed in done:
                continue
            t0 = time.time()
            done[seed] = variants[name](part, cfg, seed)
            print(f"  {name} seed {seed}: {done[seed]:.4f} ({time.time() - t0:.0f}s)", flush=True)
            scores = [done[k] for k in sorted(done)]
            out[name] = {"by_seed": {str(k): done[k] for k in sorted(done)}, "mean": statistics.mean(scores),
                         "sd": statistics.pstdev(scores)}
            out_path.write_text(json.dumps(out, indent=2))
        print(f"{name}: {out[name]['mean']:.4f} ± {out[name]['sd']:.4f} over {len(done)} seeds", flush=True)


if __name__ == "__main__":
    main()
