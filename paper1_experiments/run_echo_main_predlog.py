#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CF-HPO main experiment with per-trial prediction logging
========================================================

The main comparison: 9 LCBench tasks x 20 seeds x 5 methods, 50 trials. For
every configuration CF-HPO (EchoSampler) proposes, the GP-predicted outcome
(mean and standard deviation) is recorded BEFORE the trial is evaluated, so
that the stated expectations can be compared with the observed results.

The configuration is that of output_extendedv2/Experiment_01 (same tasks, task
ids, search-space bounds, epoch budget, seeds and methods) with one
difference: restart_patience is 20 here and 15 there.

Usage (from the repository root):
    python paper1_experiments/run_echo_main_predlog.py --smoke   # short check
    python paper1_experiments/run_echo_main_predlog.py           # full run
    python paper1_experiments/run_echo_main_predlog.py --qual    # one verbose run that
                                                                 # captures the sampler's
                                                                 # own proposal transcript
    python paper1_experiments/run_echo_main_predlog.py --aggregate

Outputs under paper1_experiments/results_echo/:
    checkpoints/<label>_s<seed>_<method>.json     per-run raw data (resumable)
    aggregated/echo_main_results.csv              one row per run
    aggregated/echo_predictions.csv               one row per predicted trial
    qualitative_transcript.json                   from --qual
    ECHO_MAIN_REPORT.txt                          performance + faithfulness summary
Checkpoints of --smoke go to _smoke_ckpts/ and never mix with full runs.
"""

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

RESULTS_DIR = os.path.join(SCRIPT_DIR, "results_echo")
CKPT_DIR = os.path.join(RESULTS_DIR, "checkpoints")
AGG_DIR = os.path.join(RESULTS_DIR, "aggregated")
for d in (RESULTS_DIR, CKPT_DIR, AGG_DIR):
    os.makedirs(d, exist_ok=True)

import optuna
from optuna.samplers import TPESampler, RandomSampler
optuna.logging.set_verbosity(optuna.logging.WARNING)

from scipy import stats as sps

from yahpo_gym import local_config, benchmark_set
local_config.init_config()
local_config.set_data_path(os.path.join(PROJECT_ROOT, "yahpo_data"))

from echo_sampler import EchoSampler
from experiment_manager import GPBOSampler, SMACLikeSampler

# ----------------------------------------------------------------------------
# Configuration: that of output_extendedv2/Experiment_01, except
# restart_patience (20 here, 15 there)
# ----------------------------------------------------------------------------
# Labels: five keys below are not the names of the datasets behind these OpenML
# tasks. Task 167149 is kr-vs-kp (not segment), 167185 is cnae-9 (not vehicle),
# 167190 is phoneme (not credit-g), 168330 is jannis (not higgs) and 168331 is
# volkert (not jannis). The keys are kept because the checkpoint file names and
# the released logs use them; the task identifiers are the ones that were run.
DATASETS = {
    "segment": "167149", "vehicle": "167185", "kc1": "167181",
    "credit-g": "167190", "blood-transfusion": "167184",
    "australian": "167104", "higgs": "168330", "helena": "168329",
    "jannis": "168331",
}
N_SEEDS = 20
N_TRIALS = 50
METHODS = ["random", "tpe", "gpbo", "smac", "echo"]

SEARCH_SPACE = {
    "batch_size": (16, 512, True),          # (low, high, log)
    "learning_rate": (0.0001001, 0.0999, True),
    "momentum": (0.1001, 0.9899, False),
    "weight_decay": (1.001e-05, 0.0999, True),
    "num_layers": (1, 5, False),
    "max_units": (64, 1024, True),
    "max_dropout": (0.001, 0.999, False),
}
INT_PARAMS = {"batch_size", "num_layers", "max_units"}
EPOCH = 50

ECHO_KWARGS = dict(
    warmup_trials=5, echo_ratio=1.0, exploration_noise=0.05,
    update_frequency=1, exploration_strategy="restart",
    initial_exploration=0.3, min_exploration=0.1, restart_patience=20,
    n_regions=3, ucb_beta=2.0, smart_noise=True, verbose=0,
)


# ----------------------------------------------------------------------------
# ECHO subclass that records its stated expectation for every proposal
# ----------------------------------------------------------------------------
class PredLoggingEchoSampler(EchoSampler):
    """EchoSampler that stores (trial_number, predicted mean, predicted std)
    at proposal time, before the trial is evaluated. Trials proposed in
    warmup or pure-exploration mode carry no prediction and are recorded
    as None, which is itself a quantity of interest (claim coverage)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prediction_log = []
        self.transcript = []          # verbose>=2 only: human-readable proposals
        self._pl_pred = None

    def _generate_counterfactual(self):
        # The parent computes (config, changed, pred_mean, pred_std, noise) on
        # every counterfactual proposal but only stores the prediction when
        # verbose >= 2; capture it here unconditionally, without altering
        # sampler behavior.
        result = super()._generate_counterfactual()
        try:
            config, _changed, pred_mean, pred_std, _noise = result
            if config is not None and pred_mean is not None and pred_mean > 0:
                self._pl_pred = (float(pred_mean), float(pred_std))
            else:
                self._pl_pred = None
        except Exception:
            self._pl_pred = None
        return result

    def sample_relative(self, study, trial, search_space):
        self._pl_pred = None
        params = super().sample_relative(study, trial, search_space)
        pm, ps = (self._pl_pred if self._pl_pred is not None else (None, None))
        self.prediction_log.append({
            "trial_number": trial.number,
            "pred_mean": pm,
            "pred_std": ps,
        })
        if self.verbose >= 2 and self._output_buffer:
            self.transcript.append({
                "trial_number": trial.number,
                "lines": list(self._output_buffer),
            })
        return params


# ----------------------------------------------------------------------------
# Single run
# ----------------------------------------------------------------------------
def make_sampler(method: str, seed: int):
    if method == "random":
        return RandomSampler(seed=seed)
    if method == "tpe":
        return TPESampler(seed=seed)
    if method == "gpbo":
        return GPBOSampler(seed=seed, n_startup_trials=10)
    if method == "smac":
        return SMACLikeSampler(seed=seed, n_startup_trials=10)
    if method == "echo":
        return PredLoggingEchoSampler(seed=seed, **ECHO_KWARGS)
    raise ValueError(method)


def run_single(dataset: str, task_id: str, seed: int, method: str,
               n_trials: int = N_TRIALS, verbose_echo: int = 0):
    bench = benchmark_set.BenchmarkSet("lcbench")
    bench.set_instance(task_id)

    trial_history, best_so_far, configs = [], [], []
    current_best = -np.inf

    def objective(trial):
        nonlocal current_best
        cfg = {}
        for name, (lo, hi, log) in SEARCH_SPACE.items():
            if name in INT_PARAMS:
                cfg[name] = trial.suggest_int(name, int(lo), int(hi), log=log)
            else:
                cfg[name] = trial.suggest_float(name, lo, hi, log=log)
        full = dict(cfg)
        full["epoch"] = EPOCH
        full["OpenML_task_id"] = task_id
        acc = bench.objective_function(full)[0]["val_accuracy"]
        trial_history.append(float(acc))
        current_best = max(current_best, float(acc))
        best_so_far.append(current_best)
        configs.append(cfg)
        return acc

    sampler = make_sampler(method, seed)
    if method == "echo" and verbose_echo:
        sampler.verbose = verbose_echo

    study = optuna.create_study(direction="maximize", sampler=sampler)
    t0 = time.time()
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    elapsed = time.time() - t0

    rec = {
        "dataset": dataset, "task_id": task_id, "seed": seed, "method": method,
        "n_trials": n_trials, "best_accuracy": float(study.best_value),
        "best_trial": int(study.best_trial.number),
        "best_config": study.best_params,
        "trial_history": trial_history, "best_so_far": best_so_far,
        "time_seconds": elapsed,
    }
    if method == "echo":
        plog = sampler.prediction_log
        # join predictions with actual outcomes by trial number
        joined = []
        for p in plog:
            tn = p["trial_number"]
            actual = trial_history[tn] if tn < len(trial_history) else None
            joined.append({**p, "actual": actual})
        rec["predictions"] = joined
        if sampler.transcript:
            rec["transcript"] = sampler.transcript[:60]
    return rec


SMOKE_CKPT_DIR = os.path.join(RESULTS_DIR, "_smoke_ckpts")


def ckpt_path(dataset, seed, method, smoke=False):
    d = SMOKE_CKPT_DIR if smoke else CKPT_DIR
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "%s_s%d_%s.json" % (dataset, seed, method))


# ----------------------------------------------------------------------------
# Aggregation: performance + prediction faithfulness
# ----------------------------------------------------------------------------
def aggregate():
    import csv
    runs = []
    for fn in sorted(os.listdir(CKPT_DIR)):
        if fn.endswith(".json"):
            runs.append(json.load(open(os.path.join(CKPT_DIR, fn))))
    if not runs:
        print("No checkpoints yet.")
        return

    rows = [{k: r[k] for k in ("dataset", "seed", "method", "best_accuracy",
                               "best_trial", "time_seconds")} for r in runs]
    with open(os.path.join(AGG_DIR, "echo_main_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    pred_rows = []
    for r in runs:
        for p in r.get("predictions", []):
            if p["pred_mean"] is not None and p["actual"] is not None:
                pred_rows.append({
                    "dataset": r["dataset"], "seed": r["seed"],
                    "trial_number": p["trial_number"],
                    "pred_mean": p["pred_mean"], "pred_std": p["pred_std"],
                    "actual": p["actual"],
                })
    if pred_rows:
        with open(os.path.join(AGG_DIR, "echo_predictions.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(pred_rows[0].keys()))
            w.writeheader(); w.writerows(pred_rows)

    # ---------- report ----------
    L = []
    L.append("=" * 78)
    L.append("ECHO MAIN EXPERIMENT REPORT (predictions logged)")
    L.append("Generated: %s" % time.strftime("%Y-%m-%d %H:%M:%S"))
    L.append("Config: %d datasets x %d seeds x %d trials, methods: %s"
             % (len(DATASETS), N_SEEDS, N_TRIALS, ",".join(METHODS)))
    L.append("=" * 78)

    by_m = {}
    for r in runs:
        by_m.setdefault(r["method"], []).append(r)

    L.append("\nOVERALL BEST ACCURACY (mean +- sd over dataset x seed runs)")
    for m in METHODS:
        if m in by_m:
            v = [r["best_accuracy"] for r in by_m[m]]
            t = [r["time_seconds"] for r in by_m[m]]
            L.append("  %-8s %7.3f +- %6.3f   (n=%d, %5.1fs/run)"
                     % (m, np.mean(v), np.std(v), len(v), np.mean(t)))

    if "echo" in by_m:
        def paired(mo):
            key = lambda r: (r["dataset"], r["seed"])
            a = {key(r): r["best_accuracy"] for r in by_m["echo"]}
            b = {key(r): r["best_accuracy"] for r in by_m[mo]}
            ks = sorted(set(a) & set(b))
            return np.array([a[k] for k in ks]), np.array([b[k] for k in ks])
        L.append("\nPAIRED COMPARISONS (echo vs baseline, Wilcoxon, Holm-corrected)")
        stats_rows = []
        for m in METHODS:
            if m == "echo" or m not in by_m:
                continue
            a, b = paired(m)
            if len(a) == 0:
                continue
            try:
                _, p = sps.wilcoxon(a, b)
            except ValueError:
                p = 1.0
            d = (a - b)
            stats_rows.append((m, float(np.mean(d)), p,
                               float(np.mean(d) / (np.std(d) + 1e-12)),
                               int((d > 0).sum()), int((d < 0).sum())))
        stats_rows.sort(key=lambda x: x[2])
        n_tests = len(stats_rows)
        for i, (m, diff, p, dz, w_, l_) in enumerate(stats_rows):
            p_holm = min(1.0, p * (n_tests - i))
            L.append("  vs %-8s diff=%+7.3f  p=%.5f  p_holm=%.5f  dz=%.2f  W/L=%d/%d"
                     % (m, diff, p, p_holm, dz, w_, l_))

    if pred_rows:
        pm = np.array([p["pred_mean"] for p in pred_rows])
        ps = np.array([p["pred_std"] for p in pred_rows if p["pred_std"] is not None])
        ac = np.array([p["actual"] for p in pred_rows])
        err = ac - pm
        n_claims = len(pred_rows)
        n_echo_trials = sum(len(r.get("predictions", [])) for r in runs)
        cover = None
        if len(ps) == len(pm):
            cover = float(np.mean(np.abs(err) <= 1.96 * ps))
        L.append("\nPREDICTION FAITHFULNESS (ECHO's stated expectations vs outcomes)")
        L.append("  claims made: %d of %d ECHO proposals (%.1f%%)"
                 % (n_claims, n_echo_trials, 100.0 * n_claims / max(1, n_echo_trials)))
        L.append("  MAE:  %.3f accuracy points" % np.mean(np.abs(err)))
        L.append("  bias: %+.3f (negative = ECHO over-promises)" % np.mean(err))
        L.append("  Pearson r(pred, actual): %.3f" % np.corrcoef(pm, ac)[0, 1])
        if cover is not None:
            L.append("  95%% interval coverage: %.1f%%" % (100 * cover))
        thirds = np.array_split(np.argsort([p["trial_number"] for p in pred_rows]), 3)
        for name, idx in zip(("early", "mid", "late"), thirds):
            if len(idx):
                L.append("  MAE %-5s trials: %.3f"
                         % (name, np.mean(np.abs(err[idx]))))

    rep = "\n".join(L)
    open(os.path.join(RESULTS_DIR, "ECHO_MAIN_REPORT.txt"), "w").write(rep + "\n")
    print(rep)
    print("\nSaved: results_echo/aggregated/*.csv + ECHO_MAIN_REPORT.txt")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="2 datasets x 2 seeds x [tpe, echo], 20 trials")
    ap.add_argument("--qual", action="store_true",
                    help="single verbose ECHO run (credit-g, seed 0) capturing the proposal transcript")
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()

    if args.aggregate:
        aggregate()
        return

    if args.qual:
        print("Qualitative run: credit-g seed 0, ECHO verbose=2 ...")
        rec = run_single("credit-g", DATASETS["credit-g"], 0, "echo",
                         n_trials=N_TRIALS, verbose_echo=2)
        out = os.path.join(RESULTS_DIR, "qualitative_transcript.json")
        json.dump(rec, open(out, "w"), indent=1)
        print("Saved:", out)
        return

    datasets = dict(list(DATASETS.items())[:2]) if args.smoke else DATASETS
    seeds = range(2) if args.smoke else range(N_SEEDS)
    methods = ["tpe", "echo"] if args.smoke else METHODS
    n_trials = 20 if args.smoke else N_TRIALS

    todo = [(d, tid, s, m) for d, tid in datasets.items()
            for s in seeds for m in methods
            if not os.path.exists(ckpt_path(d, s, m, smoke=args.smoke))]
    total = len(datasets) * len(list(seeds)) * len(methods)
    print("Runs total=%d done=%d todo=%d (smoke=%s)"
          % (total, total - len(todo), len(todo), args.smoke))

    t0 = time.time()
    for k, (d, tid, s, m) in enumerate(todo):
        rec = run_single(d, tid, s, m, n_trials=n_trials)
        json.dump(rec, open(ckpt_path(d, s, m, smoke=args.smoke), "w"))
        el = time.time() - t0
        eta = el / (k + 1) * (len(todo) - k - 1)
        print("[%3d/%3d] %-17s seed=%2d %-6s best=%6.2f  %5.1fs (ETA %4.1f min)"
              % (k + 1, len(todo), d, s, m, rec["best_accuracy"],
                 rec["time_seconds"], eta / 60), flush=True)
    print("All runs complete.")
    if not args.smoke:
        aggregate()


if __name__ == "__main__":
    main()
