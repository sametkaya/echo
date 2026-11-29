#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sampler time per 50-trial run, measured side by side.

Runs CF-HPO, Optuna's GPSampler and, on lcbench, GP-BO once per task or
instance (seed 0) in one process and one thread, and records the wall time of
study.optimize. On these surrogate benchmarks an evaluation takes
milliseconds, so this is sampler time. The overheads reported with the main
comparison come from the logs of those runs; this script puts the samplers
named here on one machine, so that their ratios can be compared.

Usage (from the repository root):
    python paper1_experiments/time_samplers.py
    python paper1_experiments/time_samplers.py --scenario lcbench --methods echo,optuna_gp

Measurements already in the output file are kept. Output:
paper1_experiments/results_followup/aggregated/sampler_seconds_side_by_side.json
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, SCRIPT_DIR)
OUT = os.path.join(SCRIPT_DIR, "results_followup", "aggregated", "sampler_seconds_side_by_side.json")

import optuna
from yahpo_gym import benchmark_set

import run_additional_experiments as A

optuna.logging.set_verbosity(optuna.logging.WARNING)

N_TRIALS, SEED = 50, 0
DEFAULT_METHODS = {"lcbench": ["echo", "optuna_gp", "gpbo"], "iaml_ranger": ["echo", "optuna_gp"],
                   "rbv2_xgboost": ["echo", "optuna_gp"]}


def make_sampler(method):
    if method == "optuna_gp":
        import torch
        from optuna.samplers import GPSampler
        torch.set_num_threads(1)
        return GPSampler(seed=SEED)
    return A.make_sampler(method, SEED)


def units_of(scenario):
    if scenario == "lcbench":
        bench = benchmark_set.BenchmarkSet("lcbench")
        return [("lcbench-" + label, (bench, task_id)) for label, task_id in A.DATASETS.items()]
    bench, params, spec = A.family_space(scenario)
    return [("%s-%s" % (scenario, i), (bench, params, spec, i)) for i in spec["instances"] + spec["instances2"]]


def time_run(scenario, args, method):
    history, best = [], []
    if scenario == "lcbench":
        args[0].set_instance(args[1])
        objective = A.lcbench_objective_factory(args[0], args[1], history, best)
    else:
        args[0].set_instance(args[3])
        objective = A.family_objective_factory(args[0], args[1], args[2], args[3], history, best)
    study = optuna.create_study(direction="maximize", sampler=make_sampler(method))
    t0 = time.time()
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scenario", default="lcbench,iaml_ranger,rbv2_xgboost")
    ap.add_argument("--methods", default=None, help="comma-separated: echo, optuna_gp, gpbo")
    args = ap.parse_args()
    out = json.load(open(OUT)) if os.path.exists(OUT) else {"n_trials": N_TRIALS, "seed": SEED, "seconds": {}}
    for scenario in args.scenario.split(","):
        methods = args.methods.split(",") if args.methods else DEFAULT_METHODS[scenario]
        block = out["seconds"].setdefault(scenario, {})
        for method in methods:
            done = block.setdefault(method, {})
            for tag, unit in units_of(scenario):
                if tag not in done:
                    done[tag] = time_run(scenario, unit, method)
                    _write(out)
    _write(out)
    for scenario, block in out["mean_seconds"].items():
        print("%-13s " % scenario + "  ".join("%s %.2f s" % kv for kv in block.items())
              + "   ratio to CF-HPO: " + "  ".join("%s %.1f" % kv for kv in out["ratio_to_cfhpo"][scenario].items()))


def _write(out):
    out["mean_seconds"] = {s: {m: float(np.mean(list(v.values()))) for m, v in b.items() if v}
                           for s, b in out["seconds"].items()}
    out["ratio_to_cfhpo"] = {s: {m: v / b["echo"] for m, v in b.items() if m != "echo"}
                             for s, b in out["mean_seconds"].items() if "echo" in b}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="\n") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
