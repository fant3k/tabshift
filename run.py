#!/usr/bin/env python3
"""Train one model under a time-aware protocol and score it week by week.

    run.py --model {lgbm,xgb,catboost,mlp,tabm} --split {official,longgap} --seed 0
           [--dataset Win64] [--val temporal|random] [--params '{...}' | tuning.json] [--threads N]

The temporal protocol divides 64 collection weeks into four consecutive blocks:

    fit    weeks the model is trained on
    val    early stopping (and, in tune.py, hyperparameter selection)
    calib  benign files here fix the alert thresholds (1% and 0.1% false positives)
    eval   every later week is scored separately, at those fixed thresholds

`official` fits through week 44 and finishes calibration at the dataset boundary, week 52.
`longgap` fits through week 8 and freezes thresholds at week 12, then evaluates 52 weeks.
`official_tune` is `official` with only the last 22 fit weeks; it is used for tuning only.

Thresholds are fixed before the evaluation weeks are seen, so both numbers a deployed
detector cares about can move: the detection rate, and the realised false-positive rate.

Evasive malware (the EMBER2024 challenge set) is scored only for the file type the model
was trained on, and only for samples first seen after the calibration weeks.

Scores for every evaluated file are saved next to the metrics, so confidence intervals and
paired comparisons between models can be computed afterwards (summarize.py).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import time
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from audit import INVALID_RESULT, VAL_SUFFIX, validate

ROOT = Path(os.environ.get("TABSHIFT_ROOT", "/data/tabshift"))
CATEGORICAL = [2, 3, 4, 5, 6, 701, 702]  # as in thrember.train_model
SPLITS = {  # 1-based inclusive week ranges
    "official": {"fit": (1, 44), "val": (45, 48), "calib": (49, 52), "eval": (53, 64)},
    "official_tune": {"fit": (23, 44), "val": (45, 48), "calib": (49, 52), "eval": (53, 64)},
    "longgap": {"fit": (1, 8), "val": (9, 10), "calib": (11, 12), "eval": (13, 64)},
}
TARGET_FPR = {"1%": 1e-2, "0.1%": 1e-3}
THREADS = 0  # 0 = library default; set by --threads


def dataset_dirs(name: str) -> tuple[Path, Path]:
    """(matrix dir, index dir). Win64 was vectorized by the official tool; the rest by vectorize_types.py."""
    if name == "Win64":
        return ROOT / "data", ROOT / "index"
    return ROOT / "types" / name, ROOT / "types" / name


# ----------------------------------------------------------------------------- data
class Data:
    """De-duplicated train+test rows of one file type, addressed by collection week (1..64)."""

    def __init__(self, dataset: str = "Win64") -> None:
        from thrember.features import PEFeatureExtractor
        self.dim = PEFeatureExtractor().dim
        self.dataset = dataset
        data_dir, index_dir = dataset_dirs(dataset)
        metas = {s: pl.read_parquet(index_dir / f"meta_{s}.parquet").filter(pl.col("keep")) for s in ("train", "test")}
        self.weeks = sorted(set(metas["train"]["week_start"]) | set(metas["test"]["week_start"]))
        assert len(self.weeks) == 64, (dataset, len(self.weeks))
        self.week_no = {w: i + 1 for i, w in enumerate(self.weeks)}
        self.parts = []
        for s in ("train", "test"):
            X = np.memmap(data_dir / f"X_{s}.dat", dtype=np.float32, mode="r").reshape(-1, self.dim)
            m = metas[s]
            self.parts.append((X, m["row"].to_numpy(), m["label"].to_numpy().astype(np.int32),
                               np.array([self.week_no[w] for w in m["week_start"]])))

        # The challenge set (all malicious, all file types) was vectorized once, with the Win64 data.
        mc = pl.read_parquet(ROOT / "index" / "meta_challenge.parquet").filter(pl.col("keep"))
        Xc = np.memmap(ROOT / "data" / "X_challenge.dat", dtype=np.float32, mode="r").reshape(-1, self.dim)
        self.challenge = np.ascontiguousarray(Xc[mc["row"].to_numpy()])
        self.challenge_week = np.array([self.week_no.get(w, 0) for w in mc["week_start"]])
        self.challenge_type = mc["file_type"].to_numpy().astype(str)

    def take(self, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xs, ys, ws = [], [], []
        for X, rows, y, week in self.parts:
            m = (week >= lo) & (week <= hi)
            if m.any():
                xs.append(np.ascontiguousarray(X[rows[m]])); ys.append(y[m]); ws.append(week[m])
        return np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)


# ----------------------------------------------------------------------------- tree models
def fit_lgbm(fit, val, seed, p):
    import lightgbm as lgb
    p = dict(p)
    categorical = CATEGORICAL if p.pop("use_categorical", True) else []
    params = {"objective": "binary", "learning_rate": 0.1, "num_leaves": 64, "min_data_in_leaf": 100,
              "bagging_fraction": 0.9, "bagging_freq": 1, "feature_fraction": 0.9, "lambda_l2": 1.0,
              "metric": "binary_logloss", "verbosity": -1, "seed": seed, "bagging_seed": seed,
              "feature_fraction_seed": seed, "num_threads": THREADS, **p}
    rounds = params.pop("num_iterations", 3000)
    train = lgb.Dataset(fit[0], fit[1], categorical_feature=categorical)
    model = lgb.train(params, train, num_boost_round=rounds,
                      valid_sets=[lgb.Dataset(val[0], val[1], reference=train)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
    return (lambda X: model.predict(X, num_iteration=model.best_iteration)), {"best_iteration": model.best_iteration}


def fit_xgb(fit, val, seed, p):
    import xgboost as xgb
    # max_cached_hist_node bounds the histogram cache (deep trees on 2,568 features otherwise ask
    # for 8 GB while another GPU job is running); histograms beyond it are rebuilt, not reused.
    params = {"objective": "binary:logistic", "tree_method": "hist", "device": "cuda", "eta": 0.1,
              "max_depth": 8, "subsample": 0.9, "colsample_bytree": 0.9, "lambda": 1.0,
              "max_cached_hist_node": 128, "eval_metric": "logloss", "seed": seed, "nthread": THREADS or None, **p}
    rounds = params.pop("num_iterations", 3000)
    dtrain = xgb.QuantileDMatrix(fit[0], fit[1], nthread=THREADS or None)
    dval = xgb.QuantileDMatrix(val[0], val[1], ref=dtrain, nthread=THREADS or None)
    model = xgb.train(params, dtrain, rounds, evals=[(dval, "val")], early_stopping_rounds=100, verbose_eval=False)

    def predict(X):
        out = []
        for i in range(0, len(X), 200_000):  # bounded GPU memory for large evaluation sets
            out.append(model.predict(xgb.DMatrix(X[i:i + 200_000]), iteration_range=(0, model.best_iteration + 1)))
        return np.concatenate(out)
    return predict, {"best_iteration": model.best_iteration}


def fit_catboost(fit, val, seed, p):
    from catboost import CatBoostClassifier
    params = {"iterations": 20000, "learning_rate": 0.08, "depth": 8, "task_type": "GPU",
              "early_stopping_rounds": 200, "random_seed": seed, "verbose": False, **p}
    if params["task_type"] == "GPU":
        # CatBoost reserves a fixed share of GPU memory up front (95% by default). Next to another
        # GPU job it gets TABSHIFT_CATBOOST_GPU_RAM of it; this changes memory use, not the model.
        params.setdefault("gpu_ram_part", float(os.environ.get("TABSHIFT_CATBOOST_GPU_RAM", "0.35")))
    if THREADS:
        params["thread_count"] = THREADS
    model = CatBoostClassifier(**params)
    model.fit(fit[0], fit[1], eval_set=(val[0], val[1]))
    return (lambda X: model.predict_proba(X)[:, 1]), {"best_iteration": model.get_best_iteration()}


# ----------------------------------------------------------------------------- neural models
def fit_nn(kind, fit, val, seed, p):
    import torch
    from sklearn.preprocessing import QuantileTransformer

    if THREADS:
        torch.set_num_threads(THREADS)
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda")
    cfg = {"lr": 1e-3 if kind == "mlp" else 2e-3, "weight_decay": 3e-4, "batch_size": 1024, "n_blocks": 3,
           "d_block": 512, "dropout": 0.1, "k": 32, "max_epochs": 100, "patience": 10,
           # member_batches: every TabM member draws its own batches, as in the TabM authors' code
           # (share_training_batches = false); grad_clip: gradient-norm clipping. Both off by default.
           "member_batches": False, "grad_clip": None, **p}

    # Heavy-tailed counts and hashed features: map each column to a normal shape, fitted on fit weeks only.
    rng = np.random.default_rng(seed)
    keep = fit[0].max(axis=0) > fit[0].min(axis=0)  # drop constant columns
    sample = fit[0][rng.choice(len(fit[0]), min(100_000, len(fit[0])), replace=False)][:, keep]
    qt = QuantileTransformer(n_quantiles=256, output_distribution="normal", subsample=None).fit(sample)
    d_in = int(keep.sum())

    def to_gpu(X, chunk=50_000):
        # Transformed features go straight to the GPU in bfloat16, the precision the first layer
        # computes in under autocast anyway; this keeps host and device memory low.
        out = torch.empty((len(X), d_in), dtype=torch.bfloat16, device=dev)
        for i in range(0, len(X), chunk):
            z = np.nan_to_num(qt.transform(X[i:i + chunk][:, keep]), posinf=5.0, neginf=-5.0)
            out[i:i + chunk] = torch.from_numpy(np.clip(z, -5.0, 5.0).astype(np.float32)).to(dev)
        return out

    Xf = to_gpu(fit[0])
    yf = torch.from_numpy(fit[1].astype(np.float32)).to(dev)
    Xv, yv = to_gpu(val[0]), val[1]

    if kind == "mlp":
        layers, d = [], d_in
        for _ in range(cfg["n_blocks"]):
            layers += [torch.nn.Linear(d, cfg["d_block"]), torch.nn.ReLU(), torch.nn.Dropout(cfg["dropout"])]
            d = cfg["d_block"]
        net = torch.nn.Sequential(*layers, torch.nn.Linear(d, 1)).to(dev)
    else:
        import tabm
        net = tabm.TabM.make(n_num_features=d_in, d_out=1, k=cfg["k"], n_blocks=cfg["n_blocks"],
                             d_block=cfg["d_block"], dropout=cfg["dropout"]).to(dev)

    def logits(x):  # (batch, members): the MLP is a one-member ensemble
        out = net(x)
        return out.squeeze(-1) if kind == "tabm" else out

    @torch.no_grad()
    def proba(Xt):
        net.eval()
        outs = []
        for i in range(0, len(Xt), 8192):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = logits(Xt[i:i + 8192])
            outs.append(torch.sigmoid(z.float()).mean(dim=1))  # average member probabilities
        return torch.cat(outs).cpu().numpy()

    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best, best_state, bad, epochs = np.inf, None, 0, 0
    for epoch in range(cfg["max_epochs"]):
        net.train()
        if kind == "tabm" and cfg["member_batches"]:
            order = torch.rand((cfg["k"], len(Xf)), device=dev).argsort(dim=1)
            batches = [c.transpose(0, 1) for c in order.split(cfg["batch_size"], dim=1)]  # (batch, k)
        else:
            perm = torch.randperm(len(Xf), device=dev)
            batches = list(perm.split(cfg["batch_size"]))
        for idx in batches:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = logits(Xf[idx])
            # Every ensemble member is trained on its own target rows; the loss is averaged over members.
            target = yf[idx] if idx.dim() == 2 else yf[idx].unsqueeze(1).expand_as(z)
            loss = loss_fn(z.float(), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg["grad_clip"]:
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["grad_clip"])
            opt.step()
        pv = np.clip(proba(Xv), 1e-7, 1 - 1e-7)
        val_loss = float(-(yv * np.log(pv) + (1 - yv) * np.log(1 - pv)).mean())
        epochs = epoch + 1
        if val_loss < best - 1e-5:
            best, bad = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    net.load_state_dict(best_state)
    del Xf, yf, Xv
    torch.cuda.empty_cache()

    def predict(X):
        return np.concatenate([proba(to_gpu(X[i:i + 100_000])) for i in range(0, len(X), 100_000)])
    return predict, {"epochs": epochs, "best_val_logloss": best, "n_features_used": d_in}


FITTERS = {"lgbm": fit_lgbm, "xgb": fit_xgb, "catboost": fit_catboost,
           "mlp": lambda *a: fit_nn("mlp", *a), "tabm": lambda *a: fit_nn("tabm", *a)}


# ----------------------------------------------------------------------------- evaluation
def evaluate(predict, data: Data, split: dict) -> tuple[dict, dict]:
    Xc, yc, _ = data.take(*split["calib"])
    sc = predict(Xc)
    thr = {k: float(np.quantile(sc[yc == 0], 1 - f)) for k, f in TARGET_FPR.items()}
    out = {"thresholds": thr, "calib_auc": float(roc_auc_score(yc, sc)), "n_calib_benign": int((yc == 0).sum()),
           "weeks": []}
    del Xc

    lo, hi = split["eval"]
    Xe, ye, we = data.take(lo, hi)
    se = predict(Xe)
    del Xe
    for week in range(lo, hi + 1):
        m = we == week
        row = {"week": week, "gap_weeks": week - split["calib"][1], "n": int(m.sum()),
               "auc": float(roc_auc_score(ye[m], se[m]))}
        for k, t in thr.items():
            row[f"tpr@{k}"] = float((se[m][ye[m] == 1] >= t).mean())
            row[f"fpr@{k}"] = float((se[m][ye[m] == 0] >= t).mean())
        out["weeks"].append(row)
    out["eval_auc"] = float(roc_auc_score(ye, se))
    for key in ("auc", "tpr@1%", "fpr@1%", "tpr@0.1%", "fpr@0.1%"):
        out[f"mean_{key}"] = float(np.mean([r[key] for r in out["weeks"]]))

    # Evasive malware of the same file type, first seen after the thresholds were fixed.
    s_ch = predict(data.challenge)
    own = (data.challenge_type == data.dataset) & (data.challenge_week >= lo)
    out["challenge"] = {"n": int(own.sum()), **{f"tpr@{k}": float((s_ch[own] >= t).mean()) if own.any() else None
                                                for k, t in thr.items()}}
    preds = {"calib_score": sc.astype(np.float32), "calib_y": yc.astype(np.int8),
             "eval_score": se.astype(np.float32), "eval_y": ye.astype(np.int8), "eval_week": we.astype(np.int16),
             "challenge_score": s_ch.astype(np.float32), "challenge_week": data.challenge_week.astype(np.int16),
             "challenge_type": data.challenge_type}
    return out, preds


def make_sets(data: Data, split: dict, val_mode: str, seed: int):
    """Training and validation rows.

    temporal: validation is the block of weeks right after the training weeks.
    random:   the same number of validation rows drawn at random from the training and
              validation weeks together, i.e. the usual i.i.d. hold-out. Calibration and
              evaluation weeks are identical in both modes.
              Note that the model then also trains on the most recent (validation) weeks.
    matched_temporal / matched_random:
              both train on exactly the same rows: the fit weeks minus a fixed random hold-out
              of the validation block's size. matched_temporal validates on the validation
              weeks, matched_random on that hold-out. This separates the effect of how the
              model is selected from the effect of training on more recent data.
    """
    fit, val = data.take(*split["fit"])[:2], data.take(*split["val"])[:2]
    if val_mode == "temporal":
        return fit, val
    if val_mode.startswith("matched"):
        perm = np.random.default_rng(12345).permutation(len(fit[1]))  # same hold-out for every seed and mode
        hold, rest = np.sort(perm[:len(val[1])]), np.sort(perm[len(val[1]):])
        fit_rest = (fit[0][rest], fit[1][rest])
        return (fit_rest, val) if val_mode == "matched_temporal" else (fit_rest, (fit[0][hold], fit[1][hold]))
    X, y = np.concatenate([fit[0], val[0]]), np.concatenate([fit[1], val[1]])
    n_val = len(val[1])
    del fit, val
    perm = np.random.default_rng(seed).permutation(len(y))
    vi, fi = np.sort(perm[:n_val]), np.sort(perm[n_val:])
    return (X[fi], y[fi]), (X[vi], y[vi])


def logloss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def main() -> None:
    global THREADS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(FITTERS))
    ap.add_argument("--split", default="official", choices=sorted(SPLITS))
    ap.add_argument("--dataset", default="Win64", help="file type: Win64, Win32, Dot_Net, APK, ELF, PDF")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--params", default="{}", help="JSON overrides, or a path to a tuning result file")
    ap.add_argument("--extra", default="{}", help="JSON merged over --params (e.g. ablations)")
    ap.add_argument("--val", default="temporal", choices=sorted(VAL_SUFFIX), help="how validation rows are chosen")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--tag", default="final", help="results sub-folder")
    args = ap.parse_args()
    THREADS = args.threads

    params = json.loads(Path(args.params).read_text())["best_params"] if args.params.endswith(".json") \
        else json.loads(args.params)
    params = {**params, **json.loads(args.extra)}
    out_dir = ROOT / "results" / args.tag / args.dataset
    suffix = VAL_SUFFIX[args.val]
    stem = f"{args.model}_{args.split}{suffix}_s{args.seed}"
    metrics_path = out_dir / f"{stem}.json"
    pred_path = out_dir / "preds" / f"{stem}.npz"
    lock_dir = out_dir / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    # Kernel locks release on process exit. Keep the inode so all waiters lock the same file.
    with (lock_dir / stem).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if metrics_path.exists():
            try:
                saved = validate(metrics_path, pred_path, args.dataset, args.model,
                                 args.split, args.val, args.seed)
            except INVALID_RESULT as exc:
                print(f"{stem}: rebuilding incomplete result ({exc})", flush=True)
            else:
                if params != saved["params"]:
                    raise ValueError(f"{stem} already uses different parameters. Choose another --tag.")
                print(f"{stem} verified, skipping")
                return
        # Several queues share one GPU; when another job holds the memory, wait and try again.
        for attempt in range(8):
            try:
                train_and_save(args, params, out_dir, stem, suffix)
                break
            except Exception as exc:  # torch.OutOfMemoryError, XGBoostError, CatBoostError
                if "out of memory" not in str(exc).lower() or attempt == 7:
                    raise
            # Free the GPU only here, after the except block: inside it the traceback still
            # holds the failed attempt's tensors, and waiting while holding them starves the
            # other queue, which then waits on this one.
            print(f"{stem}: out of GPU memory, retrying in 3 min (attempt {attempt + 1})", flush=True)
            free_gpu()
            time.sleep(180)


def free_gpu() -> None:
    import gc
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass


def train_and_save(args, params: dict, out_dir: Path, stem: str, suffix: str) -> None:
    t0 = time.time()
    data, split = Data(args.dataset), SPLITS[args.split]
    fit, val = make_sets(data, split, args.val, args.seed)
    predict, info = FITTERS[args.model](fit, val, args.seed, params)
    train_seconds = time.time() - t0
    del fit
    metrics, preds = evaluate(predict, data, split)
    val_score = predict(val[0])
    result = {"model": args.model, "dataset": args.dataset, "split": args.split, "val_mode": args.val,
              "seed": args.seed, "params": params, "params_source": args.params,
              "train_seconds": round(train_seconds), "fit_info": info,
              "val_auc": float(roc_auc_score(val[1], val_score)), "val_logloss": logloss(val[1], val_score),
              "eval_logloss": logloss(preds["eval_y"], preds["eval_score"].astype(np.float64)), **metrics}

    (out_dir / "preds").mkdir(parents=True, exist_ok=True)
    # Stage the pair on the same filesystem. The JSON is its completion marker.
    with tempfile.TemporaryDirectory(dir=out_dir) as staging:
        metadata = Path(staging) / "metrics.json"
        predictions = Path(staging) / "predictions.npz"
        np.savez_compressed(predictions, **preds)
        metadata.write_text(json.dumps(result, indent=2, allow_nan=False))
        validate(metadata, predictions, args.dataset, args.model, args.split, args.val, args.seed)
        destination = out_dir / f"{stem}.json"
        destination.unlink(missing_ok=True)
        predictions.replace(out_dir / "preds" / f"{stem}.npz")
        metadata.replace(destination)
    c = result["challenge"]
    print(f"{args.dataset} {args.model} {args.split}{suffix} seed={args.seed} train={train_seconds:.0f}s {info}")
    print(f"  eval auc {result['eval_auc']:.4f} | tpr@1% {result['mean_tpr@1%']:.4f} (fpr {result['mean_fpr@1%']:.4f})"
          f" | tpr@0.1% {result['mean_tpr@0.1%']:.4f} (fpr {result['mean_fpr@0.1%']:.4f})"
          f" | evasive n={c['n']} tpr@1% {c['tpr@1%']} tpr@0.1% {c['tpr@0.1%']}")
    print("RUN DONE")


if __name__ == "__main__":
    main()
