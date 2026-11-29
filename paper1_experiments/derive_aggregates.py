#!/usr/bin/env python3
"""Recompute the aggregate files behind Figures 2-4, Table 3 and Section 5.3
from the committed per-run logs.

  results_echo/derived_curves.json
      Mean and standard error of the running best per trial, pooled over the
      nine lcbench tasks of the main protocol, 180 runs per method (Figure 2).

  results_additional/derived_faith.json
      Signed error (observed minus stated prediction) of every logged claim
      per sampler on the lcbench main protocol, with the mean absolute error
      per five-trial bin and the 5/25/50/75/95th percentiles (Figure 4b; the
      CF-HPO bins are the curve of Figure 3b).

  results_echo/derived_jan_aggregates.json
      Per-method means and paired comparisons against CF-HPO for the sixteen
      experiments under output_extendedv2/: the main comparison with a
      restart patience of 15, the twelve ablation configurations (Table 3)
      and the three budgets of the sample-efficiency study (Section 5.3).
      Table 3 reports the "tpe"
      entry of paired_vs_echo with the sign as stored (variant minus TPE).

Usage (from the repository root):
    python paper1_experiments/derive_aggregates.py           # rewrite the three files
    python paper1_experiments/derive_aggregates.py --check   # compare with the committed files

Standard deviations are population values (numpy's default, ddof = 0), the
convention of the paper's tables. Deterministic; no random numbers are used.
"""
import argparse
import glob
import json
import math
import os

import numpy as np
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ECHO = os.path.join(HERE, "results_echo")
REV = os.path.join(HERE, "results_additional")
JAN = os.path.join(ROOT, "output_extendedv2")


def _runs(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    return [json.load(open(f)) for f in files]


# ----------------------------------------------------------------------------
# Figure 2: running-best curves
# ----------------------------------------------------------------------------
CURVE_SOURCES = [
    ("echo", os.path.join(ECHO, "checkpoints", "*_echo.json")),
    ("gpbo", os.path.join(ECHO, "checkpoints", "*_gpbo.json")),
    ("random", os.path.join(ECHO, "checkpoints", "*_random.json")),
    ("smac", os.path.join(ECHO, "checkpoints", "*_smac.json")),
    ("tpe", os.path.join(ECHO, "checkpoints", "*_tpe.json")),
    ("rfei", os.path.join(REV, "checkpoints", "lcbench-*_rfei.json")),
]


def derive_curves():
    out = {}
    for key, pattern in CURVE_SOURCES:
        m = np.array([r["best_so_far"] for r in _runs(pattern)], dtype=float)
        n = m.shape[0]
        sem = m.std(axis=0) / math.sqrt(n)
        out[key] = {
            "n": int(n),
            "mean": [round(float(v), 4) for v in m.mean(axis=0)],
            "sem": [round(float(v), 4) for v in sem],
        }
    return out


# ----------------------------------------------------------------------------
# Figures 3b and 4b: signed errors of the stated predictions
# ----------------------------------------------------------------------------
FAITH_SOURCES = [
    ("echo_ucb", os.path.join(REV, "checkpoints", "lcbench-*_echo_ucb.json")),
    ("gpbo", os.path.join(REV, "checkpoints", "lcbench-*_gpbo.json")),
    ("smac", os.path.join(REV, "checkpoints", "lcbench-*_smac.json")),
    ("echo", os.path.join(ECHO, "checkpoints", "*_echo.json")),
    ("rfei", os.path.join(REV, "checkpoints", "lcbench-*_rfei.json")),
]


def derive_faith():
    out = {}
    for key, pattern in FAITH_SOURCES:
        err, trial = [], []
        for run in _runs(pattern):
            for p in run["predictions"]:
                if p["pred_mean"] is None:
                    continue  # warmup, exploration and fallback steps claim nothing
                err.append(p["actual"] - p["pred_mean"])
                trial.append(p["trial_number"])
        e = np.array(err, dtype=float)
        t = np.array(trial)
        bins = {}
        for lo in range(0, int(t.max()) + 1, 5):
            sel = (t >= lo) & (t < lo + 5)
            if sel.any():
                bins[str(lo)] = float(np.abs(e[sel]).mean())
        out[key] = {
            "n": int(e.size),
            "mae": float(np.abs(e).mean()),
            "bias": float(e.mean()),
            "bins": bins,
            "quantiles": [float(q) for q in np.percentile(e, [5, 25, 50, 75, 95])],
            "errors": [round(float(v), 3) for v in e],
        }
    return out


# ----------------------------------------------------------------------------
# Table 2 and Section 5.3: ablation and budget experiments
# ----------------------------------------------------------------------------
def derive_jan():
    out = {}
    for d in sorted(glob.glob(os.path.join(JAN, "Experiment_*"))):
        exp = os.path.basename(d)
        cfg = json.load(open(os.path.join(d, "data", exp + "_config.json")))
        res = json.load(open(os.path.join(d, "data", exp + "_results.json")))
        best = {}
        for r in res:
            best.setdefault(r["method"], {})[(r["dataset"], r["seed"])] = r["best_accuracy"]
        methods = {}
        for m in sorted(best):
            v = np.array(list(best[m].values()), dtype=float)
            methods[m] = {
                "mean": round(float(v.mean()), 3),
                "sd": round(float(v.std()), 3),
                "n": int(v.size),
            }
        keys = sorted(best["echo"])
        a = np.array([best["echo"][k] for k in keys], dtype=float)
        paired = {}
        for m in sorted(best):
            if m == "echo":
                continue
            b = np.array([best[m][k] for k in keys], dtype=float)
            diff = a - b
            paired[m] = {
                "diff": round(float(diff.mean()), 3),
                "p": float(sps.wilcoxon(a, b).pvalue),
                "dz": round(float(diff.mean() / diff.std()), 2),
                "W": int((diff > 0).sum()),
                "L": int((diff < 0).sum()),
                "n": int(diff.size),
            }
        out[exp] = {
            "name": cfg["name"],
            "n_seeds": cfg["n_seeds"],
            "n_trials": cfg["n_trials"],
            "datasets": list(cfg["datasets"]),
            "methods": methods,
            "paired_vs_echo": paired,
        }
    return out


# ----------------------------------------------------------------------------
TARGETS = [
    (os.path.join(ECHO, "derived_curves.json"), derive_curves, None),
    (os.path.join(REV, "derived_faith.json"), derive_faith, None),
    (os.path.join(ECHO, "derived_jan_aggregates.json"), derive_jan, 1),
]


def _max_dev(a, b, path=""):
    """Largest absolute numeric deviation between two JSON trees; structural
    differences are returned as messages."""
    worst, notes = 0.0, []
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b):
            notes.append("%s: keys differ" % (path or "<root>"))
        for k in a:
            if k in b:
                w, n = _max_dev(a[k], b[k], "%s/%s" % (path, k))
                worst, notes = max(worst, w), notes + n
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            notes.append("%s: lengths %d vs %d" % (path, len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            w, n = _max_dev(x, y, "%s[%d]" % (path, i))
            worst, notes = max(worst, w), notes + n
    elif isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str):
        if a != b:
            notes.append("%s: %r vs %r" % (path, a, b))
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        worst = abs(a - b)
    elif a != b:
        notes.append("%s: %r vs %r" % (path, a, b))
    return worst, notes


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true",
                    help="compare the recomputed aggregates with the committed files instead of rewriting them")
    args = ap.parse_args()
    ok = True
    for path, fn, indent in TARGETS:
        new = fn()
        rel = os.path.relpath(path, ROOT)
        if args.check:
            old = json.load(open(path))
            worst, notes = _max_dev(old, new)
            same = not notes and worst < 1e-9
            ok = ok and same
            print("%-55s %s  (max abs deviation %.3g)" % (rel, "OK" if same else "DIFFERS", worst))
            for n in notes[:10]:
                print("    " + n)
        else:
            with open(path, "w", newline="\n") as fh:
                json.dump(new, fh, indent=indent)
            print("wrote " + rel)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
