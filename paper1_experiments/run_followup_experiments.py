#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Follow-up experiments for the CF-HPO paper.

Four independent parts. Every run is checkpointed, and a run whose checkpoint
exists is never recomputed.

  --part accounting   Re-runs CF-HPO under the protocols of the paper with
                      per-step bookkeeping: which branch of the sampler
                      produced each proposal, which hyperparameters differ
                      from the incumbent, and, for steps on which the
                      duplicate-avoidance noise was applied, the surrogate's
                      prediction at the configuration that is actually
                      evaluated (on such steps the released sampler states
                      the prediction of the unperturbed edit). The bookkeeping
                      does not change what is proposed: every run is compared
                      trial by trial with the released log of the same task,
                      seed and variant, and the result is stored in the
                      checkpoint.
                      --kinds main (lcbench, default configuration),
                              ucb (lcbench, UCB exploration),
                              families (iaml_ranger and rbv2_xgboost).

  --part generators   Candidate-generator ablation. The surrogate, the score
                      mu + 0.5 sigma, the best-of-20 rule, the exploration
                      strategy and the duplicate handling of CF-HPO are kept;
                      only the way the 20 candidates are drawn is replaced:
                        sparse  one or two coordinates of the incumbent are
                                redrawn over their range (CF-HPO itself,
                                re-implemented here so that this script can be
                                validated against the released runs);
                        global  20 uniform draws from the whole space, with
                                no reference to the incumbent;
                        dense   every coordinate of the incumbent is perturbed
                                in the warped unit cube by Gaussian noise whose
                                expected squared step length equals that of
                                the sparse edits.
                      --kinds ablation (six lcbench tasks, ten seeds, patience
                              15, the protocol of output_extendedv2),
                              main (nine tasks, twenty seeds, patience 20).

  --part noisy        CF-HPO on lcbench with zero-mean Gaussian observation
                      noise (--noise-sd, default 0.5 and 1.0 accuracy points),
                      once with the released interpolating surrogate and once
                      with a learned noise term (white-noise kernel); nine
                      tasks, ten seeds, predictions logged against both the
                      noisy and the noise-free outcome.

  --part reference    Reference-package baseline: Optuna's GPSampler with its
                      default settings under the protocols of the paper. This
                      is the only part that needs PyTorch.
                      --kinds main (lcbench, nine tasks, twenty seeds),
                              families (iaml_ranger and rbv2_xgboost).

Usage (from the repository root):
    python paper1_experiments/run_followup_experiments.py --part accounting
    python paper1_experiments/run_followup_experiments.py --part generators
    python paper1_experiments/run_followup_experiments.py --part noisy
    python paper1_experiments/run_followup_experiments.py --part reference
    python paper1_experiments/compute_followup_tables.py

Options:
    --kinds a,b       restrict a part to some of its kinds
    --budget SECONDS  stop starting new runs after this many seconds
    --shard I/N       run every N-th unit, offset I (parallel workers)

Outputs: paper1_experiments/results_followup/checkpoints/<part>/*.json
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

RES_DIR = os.path.join(SCRIPT_DIR, "results_followup")
CKPT_DIR = os.path.join(RES_DIR, "checkpoints")

import optuna
from optuna.distributions import FloatDistribution, IntDistribution
from optuna.trial import TrialState
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

optuna.logging.set_verbosity(optuna.logging.WARNING)

from yahpo_gym import benchmark_set

from echo_sampler import EchoSampler
from run_echo_main_predlog import DATASETS, ECHO_KWARGS, N_TRIALS
from run_additional_experiments import (FAMILY_SCENARIOS, family_objective_factory,
                                      family_space, lcbench_objective_factory)

ABLATION_TASKS = ["segment", "vehicle", "kc1", "credit-g", "blood-transfusion", "australian"]
MAIN_PATIENCE = 20       # main protocol (run_echo_main_predlog.py)
ABLATION_PATIENCE = 15   # ablation and budget experiments (experiment_manager.py)
N_CANDIDATES = 20


# ----------------------------------------------------------------------------
# CF-HPO with per-step bookkeeping
# ----------------------------------------------------------------------------
class AccountingEchoSampler(EchoSampler):
    """EchoSampler that records, for every proposal, the branch that produced
    it and the stated prediction, without changing what is proposed. None of
    the hooks below draws a random number or modifies the sampler's state."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.step_log = []
        self._step = None

    def _predict(self, config):
        arr = self._config_to_array(config)
        mean, std = self._gp.predict(self._scaler.transform(arr.reshape(1, -1)), return_std=True)
        return float(mean[0]), float(std[0])

    def _should_restart(self):
        fire = super()._should_restart()
        if fire and self._step is not None:
            self._step["branch"] = "restart"
        return fire

    def _should_explore(self):
        fire = super()._should_explore()
        if fire and self._step is not None:
            self._step["branch"] = {"ucb": "explore_ucb", "multi_region": "explore_region"}.get(
                self.exploration_strategy, "explore_random")
        return fire

    def _record_counterfactual(self, result, base):
        config, _changed, pred_mean, pred_std, noise_added = result
        step = self._step
        if step is None:
            return
        if config is None:
            step["branch"] = "tpe_fallback"       # still a duplicate after three perturbations
            return
        if base is None:
            step["branch"] = "random_unfitted"    # surrogate not available
            return
        step["branch"] = "cf_noise" if noise_added else "cf"
        step["changed"] = sorted(p for p in self._param_names if config[p] != base[p])
        if pred_mean is not None and pred_mean > 0:   # the rule of the released prediction logger
            step["pred_mean"], step["pred_std"] = float(pred_mean), float(pred_std)
            if noise_added:
                step["pred_mean_rescored"], step["pred_std_rescored"] = self._predict(config)
            else:
                step["pred_mean_rescored"], step["pred_std_rescored"] = step["pred_mean"], step["pred_std"]

    def _generate_counterfactual(self):
        base = dict(self._best_config) if (self._is_fitted and self._best_config is not None) else None
        result = super()._generate_counterfactual()
        self._record_counterfactual(result, base)
        return result

    def sample_relative(self, study, trial, search_space):
        self._step = {"trial_number": trial.number, "branch": None, "changed": None,
                      "pred_mean": None, "pred_std": None,
                      "pred_mean_rescored": None, "pred_std_rescored": None}
        n_completed = sum(1 for t in study.trials if t.state == TrialState.COMPLETE)
        if not search_space or n_completed < self.warmup_trials:
            self._step["branch"] = "warmup"
        params = super().sample_relative(study, trial, search_space)
        if self._step["branch"] is None:
            self._step["branch"] = "tpe_ratio"    # the counterfactual-ratio coin chose TPE
        self.step_log.append(self._step)
        return params


class GeneratorEchoSampler(AccountingEchoSampler):
    """CF-HPO with a replaceable candidate generator. With generator="sparse"
    this reproduces EchoSampler._generate_counterfactual call for call."""

    generator = "sparse"

    def _array_to_config(self, z):
        config = {}
        for i, name in enumerate(self._param_names):
            dist = self._distributions[name]
            if dist.log:
                val = float(np.exp(np.log(dist.low) + z[i] * (np.log(dist.high) - np.log(dist.low))))
            else:
                val = float(dist.low + z[i] * (dist.high - dist.low))
            val = min(dist.high, max(dist.low, val))
            if isinstance(dist, IntDistribution):
                val = int(min(dist.high, max(dist.low, int(np.round(val)))))
            config[name] = val
        return config

    def _draw_candidate(self, base):
        if self.generator == "sparse":
            n_changes = self._rng.randint(1, 3)
            params_to_change = self._rng.choice(
                self._param_names, size=min(n_changes, len(self._param_names)), replace=False)
            cf = base.copy()
            for param in params_to_change:
                dist = self._distributions.get(param)
                if dist is None:
                    continue
                if isinstance(dist, FloatDistribution):
                    if dist.log:
                        cf[param] = float(np.exp(self._rng.uniform(np.log(dist.low), np.log(dist.high))))
                    else:
                        cf[param] = float(self._rng.uniform(dist.low, dist.high))
                elif isinstance(dist, IntDistribution):
                    if dist.log:
                        cf[param] = int(np.round(np.exp(self._rng.uniform(np.log(dist.low), np.log(dist.high)))))
                    else:
                        cf[param] = int(self._rng.randint(dist.low, dist.high + 1))
            return cf, list(params_to_change)
        if self.generator == "global":
            return self._sample_random_config(), list(self._param_names)
        if self.generator == "dense":
            u = self._config_to_array(base)
            # A sparse edit redraws 1.5 coordinates on average, each with an
            # expected squared displacement of 1/6 in the unit cube.
            sd = float(np.sqrt(1.5 / (6.0 * len(u))))
            z = np.clip(u + self._rng.normal(0.0, sd, size=len(u)), 0.0, 1.0)
            return self._array_to_config(z), list(self._param_names)
        raise ValueError(self.generator)

    def _generate_counterfactual(self):
        if not self.smart_noise:
            raise NotImplementedError("the generator ablation uses the default sensitivity-scaled noise")
        if not self._is_fitted or self._best_config is None:
            config = self._sample_random_config()
            self._add_to_cache(config)
            result = (config, [], 0, 0, False)
            self._record_counterfactual(result, None)
            return result

        base = self._best_config.copy()
        best_cf, best_score, best_mean, best_std, best_changed = None, -np.inf, 0, 0, []
        for _ in range(N_CANDIDATES):
            cf, changed = self._draw_candidate(base)
            arr = self._config_to_array(cf)
            if arr is None:
                continue
            mean, std = self._gp.predict(self._scaler.transform(arr.reshape(1, -1)), return_std=True)
            score = mean[0] + 0.5 * std[0]
            if score > best_score:
                best_cf, best_score, best_mean, best_std, best_changed = cf, score, mean[0], std[0], changed

        noise_added = False
        if best_cf is None or not best_changed:
            best_cf, best_changed = self._add_smart_noise(base)
            noise_added = True
            best_mean, best_std = self._predict(best_cf)

        if self._is_duplicate_config(best_cf):
            for _attempt in range(3):
                best_cf, best_changed = self._add_smart_noise(best_cf)
                noise_added = True
                if not self._is_duplicate_config(best_cf):
                    break
            if self._is_duplicate_config(best_cf):
                result = (None, [], 0, 0, False)
                self._record_counterfactual(result, base)
                return result

        self._add_to_cache(best_cf)
        result = (best_cf, best_changed, best_mean, best_std, noise_added)
        self._record_counterfactual(result, base)
        return result


class NoiseAwareEchoSampler(AccountingEchoSampler):
    """CF-HPO whose surrogate learns an observation-noise level."""

    def _fit_gp(self):
        if len(self._X) < 3:
            return
        try:
            x_scaled = self._scaler.fit_transform(np.array(self._X))
            kernel = (ConstantKernel(1.0) * Matern(nu=2.5)
                      + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-8, 1e1)))
            self._gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                                n_restarts_optimizer=3, random_state=42)
            self._gp.fit(x_scaled, np.array(self._y))
            self._is_fitted = True
        except Exception:
            self._is_fitted = False


def make_sampler(variant, seed, patience):
    kwargs = dict(ECHO_KWARGS)
    kwargs["restart_patience"] = patience
    if variant == "echo":
        return AccountingEchoSampler(seed=seed, **kwargs)
    if variant == "echo_ucb":
        kwargs["exploration_strategy"] = "ucb"
        return AccountingEchoSampler(seed=seed, **kwargs)
    if variant == "echo_noiseaware":
        return NoiseAwareEchoSampler(seed=seed, **kwargs)
    if variant.startswith("gen_"):
        sampler = GeneratorEchoSampler(seed=seed, **kwargs)
        sampler.generator = variant[4:]
        return sampler
    if variant == "optuna_gp":
        import torch
        from optuna.samplers import GPSampler
        torch.set_num_threads(1)
        return GPSampler(seed=seed)
    raise ValueError(variant)


# ----------------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------------
_BENCH = {}


def _bench(scenario):
    if scenario not in _BENCH:
        _BENCH[scenario] = benchmark_set.BenchmarkSet(scenario)
    return _BENCH[scenario]


_FAMILY = {}


def _family(scenario):
    if scenario not in _FAMILY:
        _FAMILY[scenario] = family_space(scenario)
    return _FAMILY[scenario]


def run_unit(unit):
    tag, seed, variant = unit["tag"], unit["seed"], unit["variant"]
    noise_sd = unit.get("noise_sd", 0.0)
    scenario, instance = tag.split("-", 1)
    trial_history, best_so_far, noise_free = [], [], []
    if scenario == "lcbench":
        bench = _bench("lcbench")
        task_id = DATASETS[instance]
        bench.set_instance(task_id)
        objective = lcbench_objective_factory(
            bench, task_id, trial_history, best_so_far, noise_sd=noise_sd,
            noise_rng=np.random.RandomState(10_000 + seed) if noise_sd > 0 else None,
            noise_free_history=noise_free)
    else:
        bench, params, spec = _family(scenario)
        bench.set_instance(instance)
        objective = family_objective_factory(bench, params, spec, instance, trial_history, best_so_far)

    sampler = make_sampler(variant, seed, unit["patience"])
    study = optuna.create_study(direction="maximize", sampler=sampler)
    t0 = time.time()
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    elapsed = time.time() - t0

    steps = []
    for step in getattr(sampler, "step_log", []):
        entry = dict(step)
        tn = step["trial_number"]
        entry["actual"] = trial_history[tn]
        if noise_sd > 0:
            entry["actual_noise_free"] = noise_free[tn]
        steps.append(entry)
    rec = {
        "tag": tag, "variant": variant, "seed": seed, "n_trials": N_TRIALS,
        "part": unit["part"], "kind": unit["kind"], "patience": unit["patience"],
        "best_value": float(study.best_value),
        "trial_history": trial_history, "best_so_far": best_so_far,
        "configs": [t.params for t in study.trials],
        "steps": steps, "time_seconds": elapsed,
    }
    if unit["part"] == "reference":
        import torch
        rec["versions"] = {"optuna": optuna.__version__, "torch": torch.__version__}
    if noise_sd > 0:
        rec["noise_sd"] = noise_sd
        rec["trial_history_noise_free"] = noise_free
        rec["noise_free_of_best"] = float(noise_free[int(study.best_trial.number)])
        rec["best_value_noise_free"] = float(max(noise_free))
    released = unit.get("released")
    if released:
        if os.path.exists(released):
            old = json.load(open(released))
            rec["matches_released_run"] = bool(old["trial_history"] == trial_history)
            old_claims = [(p["pred_mean"], p["pred_std"]) for p in old.get("predictions", [])]
            new_claims = [(s["pred_mean"], s["pred_std"]) for s in steps]
            rec["matches_released_claims"] = bool(old_claims == new_claims)
        else:
            rec["matches_released_run"] = None
    return rec


# ----------------------------------------------------------------------------
# Units of each part
# ----------------------------------------------------------------------------
def _sd_label(sd):
    return ("%g" % sd).replace(".", "p")


def units_of(part, kinds, noise_sds):
    units = []

    def add(kind, tag, seed, variant, patience, suffix="", **extra):
        name = "%s_s%d_%s%s.json" % (tag, seed, variant, suffix)
        units.append(dict(part=part, kind=kind, tag=tag, seed=seed, variant=variant,
                          patience=patience, path=os.path.join(CKPT_DIR, part, name), **extra))

    if part == "accounting":
        echo_ckpt = os.path.join(SCRIPT_DIR, "results_echo", "checkpoints")
        rev_ckpt = os.path.join(SCRIPT_DIR, "results_additional", "checkpoints")
        if "main" in kinds:
            for label in DATASETS:
                for seed in range(20):
                    add("main", "lcbench-" + label, seed, "echo", MAIN_PATIENCE,
                        released=os.path.join(echo_ckpt, "%s_s%d_echo.json" % (label, seed)))
        if "ucb" in kinds:
            for label in DATASETS:
                for seed in range(20):
                    add("ucb", "lcbench-" + label, seed, "echo_ucb", MAIN_PATIENCE,
                        released=os.path.join(rev_ckpt, "lcbench-%s_s%d_echo_ucb.json" % (label, seed)))
        if "families" in kinds:
            for scenario, spec in FAMILY_SCENARIOS.items():
                for instance in spec["instances"] + spec["instances2"]:
                    for seed in range(20):
                        tag = "%s-%s" % (scenario, instance)
                        add("families", tag, seed, "echo", MAIN_PATIENCE,
                            released=os.path.join(rev_ckpt, "%s_s%d_echo.json" % (tag, seed)))
    elif part == "generators":
        if "ablation" in kinds:
            for label in ABLATION_TASKS:
                for seed in range(10):
                    for gen in ("sparse", "global", "dense"):
                        add("ablation", "lcbench-" + label, seed, "gen_" + gen, ABLATION_PATIENCE, "_p15")
        if "main" in kinds:
            for label in DATASETS:
                for seed in range(20):
                    for gen in ("sparse", "global", "dense"):
                        add("main", "lcbench-" + label, seed, "gen_" + gen, MAIN_PATIENCE,
                            released=(os.path.join(SCRIPT_DIR, "results_echo", "checkpoints",
                                                   "%s_s%d_echo.json" % (label, seed))
                                      if gen == "sparse" else None))
    elif part == "noisy":
        for sd in noise_sds:
            for label in DATASETS:
                for seed in range(10):
                    for variant in ("echo", "echo_noiseaware"):
                        add("sd" + _sd_label(sd), "lcbench-" + label, seed, variant, MAIN_PATIENCE,
                            "_sd" + _sd_label(sd), noise_sd=sd)
    elif part == "reference":
        if "main" in kinds:
            for label in DATASETS:
                for seed in range(20):
                    add("main", "lcbench-" + label, seed, "optuna_gp", None)
        if "families" in kinds:
            for scenario, spec in FAMILY_SCENARIOS.items():
                for instance in spec["instances"] + spec["instances2"]:
                    for seed in range(20):
                        add("families", "%s-%s" % (scenario, instance), seed, "optuna_gp", None)
    return units


def _is_done(path):
    """A checkpoint counts only if it exists and parses (an interrupted or
    concurrent write is redone)."""
    if not os.path.exists(path):
        return False
    try:
        with open(path) as fh:
            json.load(fh)
        return True
    except ValueError:
        return False


PART_KINDS = {"accounting": ["main", "ucb", "families"], "generators": ["ablation", "main"], "noisy": [],
              "reference": ["main", "families"]}


def main():
    ap = argparse.ArgumentParser(description="Follow-up experiments for the CF-HPO paper.")
    ap.add_argument("--part", required=True, choices=sorted(PART_KINDS))
    ap.add_argument("--kinds", default=None, help="comma-separated subset of the part's kinds")
    ap.add_argument("--noise-sd", default="0.5,1.0", help="noise levels of the noisy part")
    ap.add_argument("--budget", type=float, default=None, help="seconds after which no new run is started")
    ap.add_argument("--shard", default=None, help="I/N: run every N-th unit, offset I")
    args = ap.parse_args()

    kinds = args.kinds.split(",") if args.kinds else PART_KINDS[args.part]
    units = units_of(args.part, kinds, [float(s) for s in args.noise_sd.split(",")])
    mine = units
    if args.shard:
        i, n = (int(v) for v in args.shard.split("/"))
        mine = units[i::n]      # fixed assignment, independent of what is already done
    todo = [u for u in mine if not _is_done(u["path"])]
    os.makedirs(os.path.join(CKPT_DIR, args.part), exist_ok=True)
    print("%s: %d units, %d pending in this worker" % (args.part, len(units), len(todo)), flush=True)

    t_start, done = time.time(), 0
    for unit in todo:
        if args.budget is not None and time.time() - t_start > args.budget:
            break
        if _is_done(unit["path"]):
            continue
        rec = run_unit(unit)
        with open(unit["path"], "w", newline="\n") as fh:
            json.dump(rec, fh)
        done += 1
        if done % 20 == 0:
            print("  %d done, %.0f s" % (done, time.time() - t_start), flush=True)
    print("%s: %d runs finished in %.0f s, %d still pending in this worker"
          % (args.part, done, time.time() - t_start, len(todo) - done), flush=True)


if __name__ == "__main__":
    main()
