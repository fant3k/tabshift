#!/usr/bin/env python3
"""Hyperparameter search with the same budget for every model.

    tune.py --model tabm --split longgap [--val temporal|random] [--trials 25]

Every model gets the same number of Optuna (TPE) trials, one seed, and the same objective:
log-loss on the validation rows. Evaluation weeks are never touched here. The best setting
is written to results/tuning/ and reused by run.py for the multi-seed final runs.
"""
from __future__ import annotations

import argparse
import fcntl
import gc
import json
import math
import time

import optuna

import run
from run import FITTERS, ROOT, SPLITS, VAL_SUFFIX, Data, logloss, make_sets


def space(model: str, t: optuna.Trial) -> dict:
    if model == "lgbm":
        return {"learning_rate": t.suggest_float("learning_rate", 0.03, 0.3, log=True),
                "num_leaves": t.suggest_int("num_leaves", 16, 256, log=True),
                "min_data_in_leaf": t.suggest_int("min_data_in_leaf", 20, 500, log=True),
                "feature_fraction": t.suggest_float("feature_fraction", 0.3, 1.0),
                "bagging_fraction": t.suggest_float("bagging_fraction", 0.5, 1.0),
                "lambda_l2": t.suggest_float("lambda_l2", 0.1, 10.0, log=True)}
    if model == "xgb":
        return {"eta": t.suggest_float("eta", 0.03, 0.3, log=True),
                "max_depth": t.suggest_int("max_depth", 4, 12),
                "min_child_weight": t.suggest_float("min_child_weight", 1.0, 100.0, log=True),
                "subsample": t.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": t.suggest_float("colsample_bytree", 0.3, 1.0),
                "lambda": t.suggest_float("lambda", 0.1, 10.0, log=True)}
    if model == "catboost":
        return {"learning_rate": t.suggest_float("learning_rate", 0.03, 0.3, log=True),
                "depth": t.suggest_int("depth", 4, 10),
                "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 0.1, 10.0, log=True)}
    nn = {"n_blocks": t.suggest_int("n_blocks", 1, 5 if model == "mlp" else 4),
          "d_block": t.suggest_int("d_block", 256, 1024 if model == "mlp" else 768, step=128),
          "dropout": t.suggest_float("dropout", 0.0, 0.5),
          "lr": t.suggest_float("lr", 1e-4 if model == "mlp" else 3e-4, 5e-3, log=True),
          "weight_decay": t.suggest_float("weight_decay", 1e-6, 1e-2, log=True)}
    return nn


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(FITTERS))
    ap.add_argument("--split", default="longgap", choices=sorted(SPLITS))
    ap.add_argument("--val", default="temporal", choices=sorted(VAL_SUFFIX))
    ap.add_argument("--extra", default="{}", help="JSON merged into every trial (e.g. {\"device\": \"cpu\"})")
    ap.add_argument("--trials", type=int, default=25)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    run.THREADS = args.threads

    out = ROOT / "results" / "tuning"
    out.mkdir(parents=True, exist_ok=True)
    suffix = VAL_SUFFIX[args.val]
    out_path = out / f"{args.model}_{args.split}{suffix}.json"
    with out_path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        search(args, out_path)


def search(args, out_path):
    out = out_path.parent
    extra = json.loads(args.extra)
    if out_path.exists():
        cached = json.loads(out_path.read_text())
        identity = (cached["model"], cached["split"], cached["val_mode"])
        trials = cached["log"]
        if (identity != (args.model, args.split, args.val) or len(trials) != cached["trials"]
                or any(not math.isfinite(t["val_logloss"]) or not extra.items() <= t["params"].items()
                       for t in trials)):
            raise ValueError(f"Inconsistent tuning history in {out_path}")
        best = min(trials, key=lambda t: t["val_logloss"])
        if cached["best_params"] != best["params"] or cached["best_val_logloss"] != best["val_logloss"]:
            raise ValueError(f"Best parameters do not match trial history in {out_path}")
        if len(trials) == args.trials:
            print(f"{out_path.name}: verified {args.trials} trials, skipping")
            return
        if len(trials) > args.trials or not out_path.with_suffix(".db").is_file():
            raise ValueError(f"{out_path.name}: incompatible budget or missing resumable study")

    data = Data()
    fit, val = make_sets(data, SPLITS[args.split], args.val, seed=0)

    def fit_with_retry(params):
        # Two queues share one GPU. If the other one holds the memory a trial needs, wait and
        # retry instead of scoring the trial as bad: a penalty would bias the search against
        # memory-hungry settings for reasons unrelated to the model.
        for attempt in range(6):
            try:
                return FITTERS[args.model](fit, val, 0, params)
            except Exception as exc:  # XGBoostError, CatBoostError, torch.OutOfMemoryError
                if "out of memory" not in str(exc).lower() or attempt == 5:
                    raise
            # Outside the except block, so the failed attempt's tensors are released first.
            print(f"  out of GPU memory, retrying in 3 min (attempt {attempt + 1})", flush=True)
            run.free_gpu()
            time.sleep(180)

    def objective(trial: optuna.Trial) -> float:
        t0 = time.time()
        params = {**space(args.model, trial), **json.loads(args.extra)}
        predict, info = fit_with_retry(params)
        loss = logloss(val[1], predict(val[0]))
        # Everything about the trial is stored in the study database, so an interrupted search
        # resumes where it stopped instead of starting over.
        trial.set_user_attr("params", params)
        trial.set_user_attr("seconds", round(time.time() - t0))
        trial.set_user_attr("fit_info", json.loads(json.dumps(info, default=float)))
        print(f"trial {trial.number:>2} loss {loss:.5f} {time.time() - t0:.0f}s {params}", flush=True)
        del predict
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass
        return loss

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = f"sqlite:///{out / (out_path.stem + '.db')}"
    probe = optuna.load_study(study_name=out_path.stem, storage=storage) if (out / (out_path.stem + ".db")).exists() else None
    for t in (probe.trials if probe else []):
        if t.state == optuna.trial.TrialState.RUNNING:  # left over from an interrupted run
            probe.tell(t.number, state=optuna.trial.TrialState.FAIL)
    done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in (probe.trials if probe else []))
    # A fresh sampler seed after a resume, so the random start-up trials are not repeated.
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=done),
                                storage=storage, study_name=out_path.stem, load_if_exists=True)
    if done:
        print(f"resuming {out_path.stem}: {done} of {args.trials} trials already done", flush=True)
    if args.trials - done > 0:
        study.optimize(objective, n_trials=args.trials - done)
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if len(complete) != args.trials or any(not extra.items() <= t.user_attrs["params"].items() for t in complete):
        raise ValueError(f"Study {out_path.stem} has incompatible completed trials")
    best = min(complete, key=lambda t: t.value)
    log = [{"params": t.user_attrs["params"], "val_logloss": t.value, "seconds": t.user_attrs["seconds"],
            "fit_info": t.user_attrs["fit_info"]} for t in complete]
    staged = out_path.with_suffix(".tmp")
    staged.write_text(json.dumps({"model": args.model, "split": args.split, "val_mode": args.val,
                                    "trials": len(complete), "best_params": best.user_attrs["params"],
                                    "best_val_logloss": best.value, "log": log}, indent=2, allow_nan=False))
    staged.replace(out_path)
    print(f"TUNE DONE {args.model} {args.split} best {best.value:.5f} {best.user_attrs['params']}")


if __name__ == "__main__":
    main()
