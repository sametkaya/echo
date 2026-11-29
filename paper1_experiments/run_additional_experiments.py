#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CF-HPO: additional experiments
==============================

Independent parts. Every run is checkpointed and a part resumes where it
stopped.

  --part baselines   GP-BO and the greedy random-forest sampler on the main
                     protocol (9 tasks x 20 seeds x 50 trials, 360 runs) with
                     their own predictions logged, so that predict-then-verify
                     claims can be compared across surrogates with the same
                     metrics.

  --part ucb         The UCB-exploration variant of CF-HPO on the main
                     nine-task protocol (180 runs, predictions logged).

  --part families    Two further model families, iaml_ranger and rbv2_xgboost
                     (two instances each, numeric subspace, objective AUC):
                     the comparison of the main protocol with CF-HPO's
                     predictions logged. 2 x 2 x 20 seeds x 5 methods = 400
                     runs.

  --part rfei        SMAC-style baseline, a random forest with expected
                     improvement (RF+EI), predictions logged: the main
                     protocol (180 runs) and the first two instances of each
                     family (80 runs).

  --part families2   The remaining instances of the family study: two of
                     iaml_ranger (1489, 1067) and eight of rbv2_xgboost
                     (40984, 54, 1067, 31, 1464, 23512, 41169, 41168).
                     10 instances x 20 seeds x 6 methods = 1200 runs
                     (--methods restricts the method list).

  --part noisy       Optional. lcbench with zero-mean Gaussian noise added to
                     every evaluation (--noise-sd, default 1.0 accuracy
                     points; the noise-free value is logged as well) for tpe,
                     gpbo, rfei and echo, 9 tasks x 10 seeds. YAHPO Gym's own
                     noisy mode cannot be used: yahpo_data 1.0.2 ships no
                     model_noisy.onnx and yahpo_gym 1.0.2 ignores the flag.
                     No results of this part are reported; the noise study of
                     the paper is run by run_followup_experiments.py.

  --aggregate        Builds all tables and the report from the checkpoints.
  --smoke            Reduced check run of the selected part. Its checkpoints
                     go to _smoke_ckpts/ and never mix with full runs.

Usage (from the repository root):
    python3 paper1_experiments/run_additional_experiments.py --part baselines
    python3 paper1_experiments/run_additional_experiments.py --part ucb
    python3 paper1_experiments/run_additional_experiments.py --part families
    python3 paper1_experiments/run_additional_experiments.py --part rfei
    python3 paper1_experiments/run_additional_experiments.py --part families2
    python3 paper1_experiments/run_additional_experiments.py --aggregate

Outputs: paper1_experiments/results_additional/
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
sys.path.insert(0, SCRIPT_DIR)

RES_DIR = os.path.join(SCRIPT_DIR, "results_additional")
CKPT_DIR = os.path.join(RES_DIR, "checkpoints")
AGG_DIR = os.path.join(RES_DIR, "aggregated")
ECHO_RES = os.path.join(SCRIPT_DIR, "results_echo")
for d in (RES_DIR, CKPT_DIR, AGG_DIR):
    os.makedirs(d, exist_ok=True)

import optuna
from optuna.samplers import RandomSampler, TPESampler
optuna.logging.set_verbosity(optuna.logging.WARNING)
from optuna.distributions import FloatDistribution, IntDistribution
from optuna.trial import TrialState
from scipy.stats import norm as _norm

from scipy import stats as sps

from yahpo_gym import local_config, benchmark_set
local_config.init_config()
local_config.set_data_path(os.path.join(PROJECT_ROOT, "yahpo_data"))

from experiment_manager import GPBOSampler, SMACLikeSampler
from run_echo_main_predlog import (PredLoggingEchoSampler, ECHO_KWARGS,
                                   DATASETS, SEARCH_SPACE, INT_PARAMS, EPOCH,
                                   N_SEEDS, N_TRIALS)

# ----------------------------------------------------------------------------
# Prediction-logging wrappers for the baselines
# ----------------------------------------------------------------------------
def _normalize_point(suggestion, param_names, dists):
    row = []
    for name in param_names:
        val = suggestion[name]
        d = dists[name]
        if getattr(d, "log", False):
            row.append((np.log(val) - np.log(d.low)) / (np.log(d.high) - np.log(d.low)))
        else:
            row.append((val - d.low) / (d.high - d.low))
    return np.array(row).reshape(1, -1)


class PredLogGPBO(GPBOSampler):
    """GP-BO that records (mu, sigma) of its EI-chosen point before evaluation."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.prediction_log = []

    def _fit_and_suggest(self, study):
        completed = [t for t in study.trials
                     if t.state == optuna.trial.TrialState.COMPLETE]
        super()._fit_and_suggest(study)
        entry = {"trial_number": len(completed), "pred_mean": None, "pred_std": None}
        try:
            if self.is_fitted and getattr(self, "_next_suggestion", None):
                x = _normalize_point(self._next_suggestion, self._param_names,
                                     self._param_distributions)
                mu, sigma = self.gp.predict(x, return_std=True)
                entry["pred_mean"] = float(mu[0])
                entry["pred_std"] = float(max(sigma[0], 1e-9))
        except Exception:
            pass
        self.prediction_log.append(entry)


class PredLogSMAC(SMACLikeSampler):
    """SMAC-style sampler recording the RF mean and across-tree std of its pick."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.prediction_log = []

    def _fit_and_suggest(self, study):
        completed = [t for t in study.trials
                     if t.state == optuna.trial.TrialState.COMPLETE]
        super()._fit_and_suggest(study)
        entry = {"trial_number": len(completed), "pred_mean": None, "pred_std": None}
        try:
            if getattr(self, "_next_suggestion", None):
                x = _normalize_point(self._next_suggestion, self._param_names,
                                     self._param_distributions)
                per_tree = np.array([t.predict(x)[0] for t in self.rf.estimators_])
                entry["pred_mean"] = float(per_tree.mean())
                entry["pred_std"] = float(max(per_tree.std(), 1e-9))
        except Exception:
            pass
        self.prediction_log.append(entry)


class RFEISampler(SMACLikeSampler):
    """SMAC-style baseline proper: random forest surrogate with expected
    improvement.

    Same forest as the greedy SMAC-style sampler (100 trees, depth 10, fitted on
    the warped [0, 1] inputs) but the next point maximizes expected improvement
    over the incumbent, with the forest mean and the across-tree standard
    deviation as the predictive distribution. EI is maximized over 1000 uniform
    random candidates plus 100 local perturbations (sigma 0.1 in warped space)
    of the five best observed configurations, which mirrors SMAC's random plus
    local search acquisition optimization in a simplified form.
    """

    N_RANDOM = 1000
    N_LOCAL_PARENTS = 5
    N_LOCAL_PER_PARENT = 20
    LOCAL_SIGMA = 0.1

    def _warp(self, name, val):
        dist = self._param_distributions[name]
        if getattr(dist, "log", False):
            return (np.log(val) - np.log(dist.low)) / (np.log(dist.high) - np.log(dist.low))
        return (val - dist.low) / (dist.high - dist.low)

    def _unwarp(self, name, u):
        dist = self._param_distributions[name]
        u = min(1.0, max(0.0, float(u)))
        if getattr(dist, "log", False):
            val = np.exp(u * (np.log(dist.high) - np.log(dist.low)) + np.log(dist.low))
        else:
            val = u * (dist.high - dist.low) + dist.low
        if isinstance(dist, IntDistribution):
            return int(min(dist.high, max(dist.low, int(round(val)))))
        return float(min(dist.high, max(dist.low, val)))

    def _fit_and_suggest(self, study):
        completed = [t for t in study.trials if t.state == TrialState.COMPLETE]
        if len(completed) < self.n_startup_trials:
            return
        X = np.array([[self._warp(n, t.params[n]) for n in self._param_names] for t in completed])
        sign = 1.0 if study.direction.name == "MAXIMIZE" else -1.0
        y = np.array([sign * t.value for t in completed])
        try:
            self.rf.fit(X, y)
            self.is_fitted = True
        except Exception:
            self._next_suggestion = self._random_suggestion()
            return
        d = len(self._param_names)
        cands = [self.rng.uniform(0, 1, (self.N_RANDOM, d))]
        top = np.argsort(y)[::-1][:self.N_LOCAL_PARENTS]
        for i in top:
            loc = X[i] + self.rng.normal(0, self.LOCAL_SIGMA, (self.N_LOCAL_PER_PARENT, d))
            cands.append(np.clip(loc, 0.0, 1.0))
        C = np.vstack(cands)
        per_tree = np.stack([tree.predict(C) for tree in self.rf.estimators_])
        mu = per_tree.mean(axis=0)
        sd = per_tree.std(axis=0)
        best_y = float(y.max())
        imp = mu - best_y
        ei = np.where(sd > 1e-12,
                      imp * _norm.cdf(imp / np.maximum(sd, 1e-12)) + sd * _norm.pdf(imp / np.maximum(sd, 1e-12)),
                      np.maximum(imp, 0.0))
        k = int(np.argmax(ei))
        self._last_ei = float(ei[k])
        self._next_suggestion = {n: self._unwarp(n, C[k, j]) for j, n in enumerate(self._param_names)}


class PredLogRFEI(RFEISampler):
    """RF+EI sampler recording the forest mean and across-tree std of its pick."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.prediction_log = []

    def _fit_and_suggest(self, study):
        completed = [t for t in study.trials if t.state == TrialState.COMPLETE]
        super()._fit_and_suggest(study)
        entry = {"trial_number": len(completed), "pred_mean": None, "pred_std": None}
        try:
            if getattr(self, "_next_suggestion", None) and self.is_fitted:
                x = _normalize_point(self._next_suggestion, self._param_names,
                                     self._param_distributions)
                per_tree = np.array([t.predict(x)[0] for t in self.rf.estimators_])
                entry["pred_mean"] = float(per_tree.mean())
                entry["pred_std"] = float(max(per_tree.std(), 1e-9))
        except Exception:
            pass
        self.prediction_log.append(entry)


def make_sampler(method, seed):
    if method == "random":
        return RandomSampler(seed=seed)
    if method == "tpe":
        return TPESampler(seed=seed)
    if method == "gpbo":
        return PredLogGPBO(seed=seed, n_startup_trials=10)
    if method == "smac":
        return PredLogSMAC(seed=seed, n_startup_trials=10)
    if method == "rfei":
        return PredLogRFEI(seed=seed, n_startup_trials=10)
    if method == "echo":
        return PredLoggingEchoSampler(seed=seed, **ECHO_KWARGS)
    if method == "echo_ucb":
        kw = dict(ECHO_KWARGS)
        kw["exploration_strategy"] = "ucb"
        return PredLoggingEchoSampler(seed=seed, **kw)
    raise ValueError(method)


# ----------------------------------------------------------------------------
# Objectives: lcbench (main protocol) and numeric subspaces of other families
# ----------------------------------------------------------------------------
def lcbench_objective_factory(bench, task_id, trial_history, best_so_far,
                              noise_sd=0.0, noise_rng=None, noise_free_history=None):
    state = {"best": -np.inf}

    def objective(trial):
        cfg = {}
        for name, (lo, hi, log) in SEARCH_SPACE.items():
            if name in INT_PARAMS:
                cfg[name] = trial.suggest_int(name, int(lo), int(hi), log=log)
            else:
                cfg[name] = trial.suggest_float(name, lo, hi, log=log)
        full = dict(cfg); full["epoch"] = EPOCH; full["OpenML_task_id"] = task_id
        acc = float(bench.objective_function(full)[0]["val_accuracy"])
        if noise_sd > 0:
            if noise_free_history is not None:
                noise_free_history.append(acc)
            acc = float(acc + noise_rng.normal(0.0, noise_sd))
        trial_history.append(acc)
        state["best"] = max(state["best"], acc)
        best_so_far.append(state["best"])
        return acc
    return objective


FAMILY_SCENARIOS = {
    "iaml_ranger": {"instances": ["40981", "41146"], "metric": "auc",
                    # remaining instances of the scenario (families2 part)
                    "instances2": ["1489", "1067"],
                    "fixed": {"replace": "TRUE", "respect.unordered.factors": "ignore",
                              "splitrule": "gini"},
                    "fidelity": {"trainsize": 1.0}, "instance_param": "task_id"},
    "rbv2_xgboost": {"instances": ["40981", "41146"], "metric": "auc",
                     # further instances (families2 part): OpenML datasets segment,
                     # vehicle, kc1, credit-g, blood-transfusion-service-center, higgs,
                     # helena and jannis
                     "instances2": ["40984", "54", "1067", "31", "1464", "23512", "41169", "41168"],
                     "fixed": {"booster": "gbtree",
                               "num.impute.selected.cpo": "impute.mean"},
                     "fidelity": {"trainsize": 1.0, "repl": 10},
                     "instance_param": "task_id"},
}
FAMILY_METHODS = ("random", "tpe", "gpbo", "smac", "rfei", "echo")
NOISY_METHODS = ("tpe", "gpbo", "rfei", "echo")
NOISY_SEEDS = 10


def family_space(scenario):
    """Numeric hyperparameters active under the fixed categorical choices."""
    bench = benchmark_set.BenchmarkSet(scenario)
    cs = bench.get_opt_space(drop_fidelity_params=True)
    spec = FAMILY_SCENARIOS[scenario]
    base = dict(cs.get_default_configuration())
    base.update(spec["fixed"])
    params = []
    for hp in cs.get_hyperparameters():
        name = hp.name
        if name == spec["instance_param"] or name in spec["fixed"]:
            continue
        cls = type(hp).__name__
        active = True
        for cond in cs.get_conditions():
            try:
                if cond.child.name == name:
                    ok = getattr(cond, "values", None) or [getattr(cond, "value", None)]
                    if base.get(cond.parent.name) not in ok:
                        active = False
            except Exception:
                pass
        if active and cls in ("UniformFloatHyperparameter", "UniformIntegerHyperparameter"):
            params.append((name, float(hp.lower), float(hp.upper), bool(hp.log),
                           cls == "UniformIntegerHyperparameter"))
    return bench, params, spec


def family_objective_factory(bench, params, spec, instance, trial_history, best_so_far):
    state = {"best": -np.inf}

    def objective(trial):
        cfg = dict(spec["fixed"]); cfg.update(spec["fidelity"])
        cfg[spec["instance_param"]] = instance
        for name, lo, hi, log, is_int in params:
            if is_int:
                cfg[name] = trial.suggest_int(name, int(lo), int(hi), log=log)
            else:
                v = trial.suggest_float(name, lo, hi, log=log)
                cfg[name] = min(hi, max(lo, v))
        val = float(bench.objective_function(cfg)[0][spec["metric"]]) * 100.0
        trial_history.append(val)
        state["best"] = max(state["best"], val)
        best_so_far.append(state["best"])
        return val
    return objective


# ----------------------------------------------------------------------------
# Run one unit, with prediction join
# ----------------------------------------------------------------------------
def run_unit(tag, objective_factory_args, method, seed, n_trials, kind, noise_sd=0.0):
    trial_history, best_so_far = [], []
    noise_free = []
    if kind == "lcbench":
        bench, task_id = objective_factory_args
        objective = lcbench_objective_factory(
            bench, task_id, trial_history, best_so_far, noise_sd=noise_sd,
            noise_rng=np.random.RandomState(10_000 + seed) if noise_sd > 0 else None,
            noise_free_history=noise_free)
    else:
        bench, params, spec, instance = objective_factory_args
        objective = family_objective_factory(bench, params, spec, instance,
                                             trial_history, best_so_far)
    sampler = make_sampler(method, seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    t0 = time.time()
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    rec = {
        "tag": tag, "method": method, "seed": seed, "n_trials": n_trials,
        "best_value": float(study.best_value),
        "trial_history": trial_history, "best_so_far": best_so_far,
        "time_seconds": time.time() - t0,
    }
    if noise_sd > 0:
        rec["noise_sd"] = noise_sd
        rec["trial_history_noise_free"] = noise_free
        # best noise-free value among the trials the sampler actually ran
        rec["best_value_noise_free"] = float(max(noise_free)) if noise_free else None
        # noise-free value of the trial the study reports as best
        rec["noise_free_of_best"] = float(noise_free[int(study.best_trial.number)]) if noise_free else None
    plog = getattr(sampler, "prediction_log", None)
    if plog:
        joined = []
        for p in plog:
            tn = p["trial_number"]
            entry = {**p, "actual": trial_history[tn] if tn < len(trial_history) else None}
            if noise_sd > 0 and tn < len(noise_free):
                entry["actual_noise_free"] = noise_free[tn]
            joined.append(entry)
        rec["predictions"] = joined
    return rec


SMOKE_CKPT_DIR = os.path.join(RES_DIR, "_smoke_ckpts")


def ckpt(tag, seed, method, smoke=False):
    d = SMOKE_CKPT_DIR if smoke else CKPT_DIR
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "%s_s%d_%s.json" % (tag, seed, method))


def run_part(part, smoke, methods=None, noise_sd=1.0, kinds=None):
    units = []
    if part == "baselines":
        ds = dict(list(DATASETS.items())[:1]) if smoke else DATASETS
        seeds = range(2) if smoke else range(N_SEEDS)
        n_tr = 20 if smoke else N_TRIALS
        bcache = {}
        for d, tid in ds.items():
            for s in seeds:
                for m in ("gpbo", "smac"):
                    units.append(("lcbench-%s" % d, ("lcbench", tid), m, s, n_tr, "lcbench"))
    elif part == "ucb":
        ds = dict(list(DATASETS.items())[:1]) if smoke else DATASETS
        seeds = range(2) if smoke else range(N_SEEDS)
        n_tr = 20 if smoke else N_TRIALS
        for d, tid in ds.items():
            for s in seeds:
                units.append(("lcbench-%s" % d, ("lcbench", tid), "echo_ucb", s, n_tr, "lcbench"))
    elif part == "families":
        seeds = range(2) if smoke else range(N_SEEDS)
        n_tr = 20 if smoke else N_TRIALS
        methods = ("tpe", "echo") if smoke else ("random", "tpe", "gpbo", "smac", "echo")
        for scen, spec in FAMILY_SCENARIOS.items():
            insts = spec["instances"][:1] if smoke else spec["instances"]
            for inst in insts:
                for s in seeds:
                    for m in methods:
                        units.append(("%s-%s" % (scen, inst), (scen, inst), m, s, n_tr, "family"))
    elif part == "rfei":
        ds = dict(list(DATASETS.items())[:1]) if smoke else DATASETS
        seeds = range(2) if smoke else range(N_SEEDS)
        n_tr = 20 if smoke else N_TRIALS
        for d, tid in ds.items():
            for s in seeds:
                units.append(("lcbench-%s" % d, ("lcbench", tid), "rfei", s, n_tr, "lcbench"))
        for scen, spec in FAMILY_SCENARIOS.items():
            insts = spec["instances"][:1] if smoke else spec["instances"]
            for inst in insts:
                for s in seeds:
                    units.append(("%s-%s" % (scen, inst), (scen, inst), "rfei", s, n_tr, "family"))
    elif part == "families2":
        seeds = range(2) if smoke else range(N_SEEDS)
        n_tr = 20 if smoke else N_TRIALS
        ms = tuple(methods) if methods else FAMILY_METHODS
        if smoke:
            ms = tuple(m for m in ms if m in ("tpe", "rfei", "echo"))
        for scen, spec in FAMILY_SCENARIOS.items():
            insts = spec["instances2"][:1] if smoke else spec["instances2"]
            for inst in insts:
                for s in seeds:
                    for m in ms:
                        units.append(("%s-%s" % (scen, inst), (scen, inst), m, s, n_tr, "family"))
    elif part == "noisy":
        ds = dict(list(DATASETS.items())[:1]) if smoke else DATASETS
        seeds = range(2) if smoke else range(NOISY_SEEDS)
        n_tr = 20 if smoke else N_TRIALS
        ms = tuple(methods) if methods else NOISY_METHODS
        if smoke:
            ms = tuple(m for m in ms if m in ("tpe", "echo"))
        for d, tid in ds.items():
            for s in seeds:
                for m in ms:
                    units.append(("lcbenchnoisy-%s" % d, ("lcbench", tid), m, s, n_tr, "lcbench_noisy"))
    else:
        raise ValueError(part)

    if kinds:
        units = [u for u in units if u[5] in kinds]
    todo = [u for u in units if not os.path.exists(ckpt(u[0], u[3], u[2], smoke))]
    print("Part=%s runs total=%d done=%d todo=%d (smoke=%s)"
          % (part, len(units), len(units) - len(todo), len(todo), smoke))

    lc_bench = None
    fam_cache = {}
    t0 = time.time()
    for k, (tag, args, m, s, n_tr, kind) in enumerate(todo):
        if kind == "lcbench":
            if lc_bench is None:
                lc_bench = benchmark_set.BenchmarkSet("lcbench")
            lc_bench.set_instance(args[1])
            rec = run_unit(tag, (lc_bench, args[1]), m, s, n_tr, "lcbench")
        elif kind == "lcbench_noisy":
            if lc_bench is None:
                lc_bench = benchmark_set.BenchmarkSet("lcbench")
            lc_bench.set_instance(args[1])
            rec = run_unit(tag, (lc_bench, args[1]), m, s, n_tr, "lcbench", noise_sd=noise_sd)
        else:
            scen, inst = args
            if scen not in fam_cache:
                fam_cache[scen] = family_space(scen)
            bench, params, spec = fam_cache[scen]
            bench.set_instance(inst)
            rec = run_unit(tag, (bench, params, spec, inst), m, s, n_tr, kind)
        json.dump(rec, open(ckpt(tag, s, m, smoke), "w"))
        el = time.time() - t0
        eta = el / (k + 1) * (len(todo) - k - 1)
        print("[%3d/%3d] %-24s seed=%2d %-8s best=%7.2f %6.1fs (ETA %5.1f min)"
              % (k + 1, len(todo), tag, s, m, rec["best_value"],
                 rec["time_seconds"], eta / 60), flush=True)
    print("Part %s complete." % part)


# ----------------------------------------------------------------------------
# Aggregation
# ----------------------------------------------------------------------------
def _faith_stats(pred_rows):
    pm = np.array([p["pred_mean"] for p in pred_rows])
    ps = np.array([p["pred_std"] for p in pred_rows])
    ac = np.array([p["actual"] for p in pred_rows])
    err = ac - pm
    out = {
        "n_claims": len(pred_rows),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "cover95": float(np.mean(np.abs(err) <= 1.96 * ps)),
    }
    by_task = {}
    for p, e in zip(pred_rows, err):
        by_task.setdefault(p["task"], []).append((p["pred_mean"], p["actual"]))
    rs = []
    for v in by_task.values():
        a = np.array(v)
        if len(a) >= 30 and a[:, 0].std() > 0 and a[:, 1].std() > 0:
            rs.append(np.corrcoef(a[:, 0], a[:, 1])[0, 1])
    out["r_per_task_median"] = float(np.median(rs)) if rs else float("nan")
    return out


def _paired_block(L, ref, others, label_ref="echo", holm=True):
    """Append paired Wilcoxon comparisons ref vs each other method (dict key -> value)."""
    rows = []
    for m, vals in others:
        ks = sorted(set(ref) & set(vals))
        if len(ks) < 5:
            continue
        d = np.array([ref[k] - vals[k] for k in ks])
        try:
            _, p = sps.wilcoxon(d)
        except ValueError:
            p = 1.0
        rows.append([m, float(d.mean()), float(p), float(d.mean() / (d.std() + 1e-12)),
                     int((d > 0).sum()), int((d < 0).sum()), len(ks)])
    if holm and rows:
        order = sorted(range(len(rows)), key=lambda i: rows[i][2])
        n = len(rows)
        running = 0.0
        for rank, i in enumerate(order):
            adj = min(1.0, rows[i][2] * (n - rank))
            running = max(running, adj)
            rows[i].append(running)
    for r in rows:
        ph = ("p_holm=%.5f " % r[7]) if len(r) > 7 else ""
        L.append("  %s vs %-6s diff=%+7.3f p=%.5f %sdz=%+.2f W/L=%d/%d (n=%d)"
                 % (label_ref, r[0], r[1], r[2], ph, r[3], r[4], r[5], r[6]))
    return rows


def aggregate():
    recs = []
    for fn in sorted(os.listdir(CKPT_DIR)):
        if fn.endswith(".json"):
            recs.append(json.load(open(os.path.join(CKPT_DIR, fn))))
    L = ["=" * 78, "CF-HPO ADDITIONAL EXPERIMENTS REPORT",
         "Generated: %s" % time.strftime("%Y-%m-%d %H:%M:%S"), "=" * 78]
    summary = {}

    fam_of = lambda r: r["tag"].split("-")[0]

    # ---------- faithfulness comparison (lcbench main protocol) ----------
    preds = {"gpbo": [], "smac": [], "rfei": [], "echo_ucb": []}
    for r in recs:
        if "predictions" in r and r["method"] in preds and fam_of(r) == "lcbench":
            for p in r["predictions"]:
                if p["pred_mean"] is not None and p["actual"] is not None:
                    preds[r["method"]].append({**p, "task": r["tag"]})
    echo_rows = []
    echo_pred_csv = os.path.join(ECHO_RES, "aggregated", "echo_predictions.csv")
    if os.path.exists(echo_pred_csv):
        import csv as _csv
        for p in _csv.DictReader(open(echo_pred_csv)):
            echo_rows.append({"pred_mean": float(p["pred_mean"]),
                              "pred_std": float(p["pred_std"]),
                              "actual": float(p["actual"]), "task": p["dataset"]})
    L.append("\nFAITHFULNESS AT SELECTED POINTS (lcbench main protocol)")
    L.append("%-22s %8s %8s %8s %10s %14s" %
             ("Sampler", "claims", "MAE", "bias", "95% cover", "median task r"))
    summary["faithfulness_lcbench"] = {}
    for name, rows in [("CF-HPO (restart)", echo_rows), ("CF-HPO (ucb)", preds["echo_ucb"]),
                       ("GP-BO (EI point)", preds["gpbo"]), ("SMAC-style greedy", preds["smac"]),
                       ("RF+EI (EI point)", preds["rfei"])]:
        if rows:
            s = _faith_stats(rows)
            summary["faithfulness_lcbench"][name] = s
            L.append("%-22s %8d %8.3f %+8.3f %9.1f%% %14.3f" %
                     (name, s["n_claims"], s["mae"], s["bias"],
                      100 * s["cover95"], s["r_per_task_median"]))
    L.append("  (persistence references, skill, CRPS and interval scores: "
             "python3 paper1_experiments/compute_faithfulness_scores.py)")

    # ---------- main-run baseline values for paired comparisons ----------
    base = {}
    main_csv = os.path.join(ECHO_RES, "aggregated", "echo_main_results.csv")
    if os.path.exists(main_csv):
        import csv as _csv
        for row in _csv.DictReader(open(main_csv)):
            base.setdefault(row["method"], {})[("lcbench-%s" % row["dataset"],
                                                int(row["seed"]))] = float(row["best_accuracy"])

    # ---------- ucb variant vs main-run methods ----------
    ucb = {(r["tag"], r["seed"]): r["best_value"] for r in recs
           if r["method"] == "echo_ucb" and fam_of(r) == "lcbench"}
    if ucb and base:
        L.append("\nUCB VARIANT ON THE MAIN PROTOCOL (paired vs existing runs)")
        v = np.array([ucb[k] for k in sorted(ucb)])
        L.append("  echo_ucb mean best: %.3f +- %.3f (n=%d)" % (v.mean(), v.std(), len(v)))
        _paired_block(L, ucb, [(m, base[m]) for m in ("echo", "gpbo", "tpe", "smac") if m in base],
                      label_ref="echo_ucb", holm=False)

    # ---------- RF+EI on the main protocol ----------
    rfei = {(r["tag"], r["seed"]): r["best_value"] for r in recs
            if r["method"] == "rfei" and fam_of(r) == "lcbench"}
    if rfei and base:
        L.append("\nRF+EI (SMAC-style with expected improvement) ON THE MAIN PROTOCOL")
        v = np.array([rfei[k] for k in sorted(rfei)])
        tsec = np.mean([r["time_seconds"] for r in recs if r["method"] == "rfei" and fam_of(r) == "lcbench"])
        L.append("  rfei mean best: %.3f +- %.3f (n=%d, %.1fs/run)" % (v.mean(), v.std(), len(v), tsec))
        summary["rfei_lcbench"] = {"mean": float(v.mean()), "sd": float(v.std()), "n": int(len(v)),
                                   "time_per_run": float(tsec)}
        if "echo" in base:
            rows = _paired_block(L, base["echo"], [("rfei", rfei)], label_ref="echo", holm=False)
            summary["rfei_lcbench"]["echo_vs_rfei"] = rows
        for m in ("gpbo", "tpe", "smac", "random"):
            if m in base:
                _paired_block(L, rfei, [(m, base[m])], label_ref="rfei", holm=False)
        # per-task means for the appendix table
        by_task = {}
        for (tag, s), val in rfei.items():
            by_task.setdefault(tag, []).append(val)
        summary["rfei_lcbench"]["per_task"] = {t: [float(np.mean(v)), float(np.std(v)), len(v)]
                                               for t, v in sorted(by_task.items())}
        L.append("  per task: " + ", ".join("%s %.2f (%.2f)" % (t.split("-", 1)[1], np.mean(v), np.std(v))
                                           for t, v in sorted(by_task.items())))

    # ---------- families ----------
    fams = sorted({fam_of(r) for r in recs} - {"lcbench", "lcbenchnoisy"})
    summary["families"] = {}
    for fam in fams:
        spec = FAMILY_SCENARIOS.get(fam, {})
        inst_sets = {"orig2": list(spec.get("instances", [])),
                     "all": list(spec.get("instances", [])) + list(spec.get("instances2", []))}
        rs_all = [r for r in recs if fam_of(r) == fam]
        present = sorted({r["tag"].split("-", 1)[1] for r in rs_all})
        summary["families"][fam] = {"instances_present": present}
        for set_name, insts in inst_sets.items():
            insts = [i for i in insts if i in present]
            if not insts or (set_name == "all" and len(insts) == len([i for i in inst_sets["orig2"] if i in present])):
                continue
            rs = [r for r in rs_all if r["tag"].split("-", 1)[1] in insts]
            by = {}
            for r in rs:
                by.setdefault(r["method"], {})[(r["tag"], r["seed"])] = r["best_value"]
            L.append("\nFAMILY: %s [%s: %d instances, %d runs] (AUC x 100)"
                     % (fam, set_name, len(insts), len(rs)))
            block = {"instances": insts, "n_runs": len(rs), "methods": {}, "pairs": []}
            for m in FAMILY_METHODS:
                if m in by:
                    v = np.array(list(by[m].values()))
                    tsec = np.mean([r["time_seconds"] for r in rs if r["method"] == m])
                    block["methods"][m] = {"mean": float(v.mean()), "sd": float(v.std()),
                                           "n": int(len(v)), "time_per_run": float(tsec)}
                    L.append("  %-8s %7.3f +- %6.3f (n=%d, %5.1fs/run)" % (m, v.mean(), v.std(), len(v), tsec))
            if "echo" in by:
                rows = _paired_block(L, by["echo"], [(m, by[m]) for m in FAMILY_METHODS if m != "echo" and m in by])
                block["pairs"] = rows
            # per-instance means
            per_inst = {}
            for r in rs:
                per_inst.setdefault(r["tag"].split("-", 1)[1], {}).setdefault(r["method"], []).append(r["best_value"])
            block["per_instance"] = {i: {m: [float(np.mean(v)), float(np.std(v)), len(v)] for m, v in d.items()}
                                     for i, d in per_inst.items()}
            for i in insts:
                d = per_inst.get(i, {})
                L.append("  instance %-6s " % i + " ".join("%s=%.3f" % (m, np.mean(d[m])) for m in FAMILY_METHODS if m in d))
            # echo (and rfei) faithfulness on this set
            for meth in ("echo", "rfei"):
                fpred = []
                for r in rs:
                    if r["method"] == meth and "predictions" in r:
                        for p in r["predictions"]:
                            if p["pred_mean"] is not None and p["actual"] is not None:
                                fpred.append({**p, "task": r["tag"]})
                if fpred:
                    s = _faith_stats(fpred)
                    block["faith_" + meth] = s
                    L.append("  %s faithfulness: claims=%d MAE=%.3f bias=%+.3f cover95=%.1f%% r_task=%.3f"
                             % (meth, s["n_claims"], s["mae"], s["bias"], 100 * s["cover95"],
                                s["r_per_task_median"]))
            summary["families"][fam][set_name] = block

    # ---------- noisy objective ----------
    rs = [r for r in recs if fam_of(r) == "lcbenchnoisy"]
    if rs:
        sd_used = sorted({r.get("noise_sd") for r in rs})
        L.append("\nNOISY OBJECTIVE (lcbench + Gaussian noise, sd=%s; %d runs)" % (sd_used, len(rs)))
        by, by_nf = {}, {}
        for r in rs:
            by.setdefault(r["method"], {})[(r["tag"], r["seed"])] = r["best_value"]
            if r.get("noise_free_of_best") is not None:
                by_nf.setdefault(r["method"], {})[(r["tag"], r["seed"])] = r["noise_free_of_best"]
        block = {"methods": {}, "pairs_noise_free": [], "faith": {}}
        for m in NOISY_METHODS + ("random", "smac"):
            if m in by:
                v = np.array(list(by[m].values()))
                vnf = np.array(list(by_nf.get(m, {}).values())) if m in by_nf else None
                block["methods"][m] = {"best_observed_mean": float(v.mean()), "n": int(len(v)),
                                       "noise_free_of_best_mean": float(vnf.mean()) if vnf is not None else None}
                L.append("  %-8s observed best %7.3f +- %6.3f | noise-free value of that trial %7.3f (n=%d)"
                         % (m, v.mean(), v.std(), vnf.mean() if vnf is not None else float("nan"), len(v)))
        if "echo" in by_nf:
            L.append("  paired on the noise-free value of the selected best trial:")
            block["pairs_noise_free"] = _paired_block(
                L, by_nf["echo"], [(m, by_nf[m]) for m in by_nf if m != "echo"])
        for m in ("echo", "gpbo", "rfei"):
            fp = [{**p, "task": r["tag"]} for r in rs if r["method"] == m and "predictions" in r
                  for p in r["predictions"] if p["pred_mean"] is not None and p["actual"] is not None]
            if fp:
                s_obs = _faith_stats(fp)
                fp_nf = [{**p, "actual": p["actual_noise_free"]} for p in fp if p.get("actual_noise_free") is not None]
                s_nf = _faith_stats(fp_nf) if fp_nf else None
                block["faith"][m] = {"vs_observed": s_obs, "vs_noise_free": s_nf}
                L.append("  %-6s faithfulness vs observed: MAE=%.3f cover95=%.1f%% | vs noise-free: MAE=%.3f cover95=%.1f%% (claims=%d)"
                         % (m, s_obs["mae"], 100 * s_obs["cover95"],
                            s_nf["mae"] if s_nf else float("nan"),
                            100 * s_nf["cover95"] if s_nf else float("nan"), s_obs["n_claims"]))
        summary["noisy"] = block

    rep = "\n".join(L)
    open(os.path.join(RES_DIR, "ADDITIONAL_REPORT.txt"), "w").write(rep + "\n")
    json.dump(summary, open(os.path.join(AGG_DIR, "additional_summary.json"), "w"), indent=1)
    print(rep)
    print("\nSaved: results_additional/ADDITIONAL_REPORT.txt, results_additional/aggregated/additional_summary.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["baselines", "ucb", "families", "rfei", "families2", "noisy"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--methods", default=None,
                    help="comma-separated method list (families2 and noisy parts), "
                         "e.g. random,tpe,gpbo,rfei,echo")
    ap.add_argument("--noise-sd", type=float, default=1.0,
                    help="standard deviation of the Gaussian noise of the noisy part (accuracy points)")
    ap.add_argument("--kinds", default=None,
                    help="comma-separated filter on the unit kind: lcbench, family, lcbench_noisy "
                         "(e.g. --kinds lcbench runs only the lcbench units of the rfei part)")
    args = ap.parse_args()
    if args.aggregate:
        aggregate()
        return
    if not args.part:
        ap.error("--part veya --aggregate gerekli")
    methods = tuple(m.strip() for m in args.methods.split(",")) if args.methods else None
    kinds = tuple(k.strip() for k in args.kinds.split(",")) if args.kinds else None
    run_part(args.part, args.smoke, methods=methods, noise_sd=args.noise_sd, kinds=kinds)
    if not args.smoke:
        aggregate()


if __name__ == "__main__":
    main()
