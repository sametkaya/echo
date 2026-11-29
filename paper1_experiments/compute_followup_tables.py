#!/usr/bin/env python3
"""Tables of the follow-up analyses of the CF-HPO paper.

Reads the released per-run logs (results_echo/, results_additional/,
output_extendedv2/) and the logs written by run_followup_experiments.py
(results_followup/checkpoints/) and computes

  accounting     how the proposals of CF-HPO split over the branches of the
                 sampler, and the faithfulness audit with the claims as stated
                 by the released sampler and with the claims of noise steps
                 re-scored at the configuration that was actually evaluated;
  generators     the candidate-generator ablation (sparse / dense / global);
  noisy          the audit under observation noise, with and without a learned
                 noise term;
  recalibration  what an online correction of the stated claims achieves
                 without changing any proposal: shrinking the stated mean
                 toward the incumbent, m = y* + w (mu - y*), and widening the
                 stated spread by a factor c >= 1. Both are estimated from the
                 run's own earlier claims only: w is the least-squares slope
                 through the origin of realized on predicted change, clipped
                 to [0, 1], and c scales the 95% interval to the 95th
                 percentile of the earlier standardized errors. Until K_MIN
                 claims of the run have been settled, w = 0 and c = 1;
  task_level     per-task means, ranks and normalized scores of the main
                 comparison, task-level win counts, and equivalence tests
                 (TOST) of CF-HPO against GP-BO on the two further families;
  reference      Optuna's GPSampler (default settings) under the protocols of
                 the paper, paired against the six samplers of the comparison;
  text           statistics quoted in the text that no other output file
                 holds: the main comparison with Holm correction over its five
                 baselines, the per-task table, the interval, equivalence test
                 and Holm correction of the ablation suite, the correlations
                 of the stated claims, and two details of the noise study.

Writes results_followup/aggregated/followup_summary.json and
results_followup/FOLLOWUP_REPORT.txt. Sections whose logs are missing are
skipped. Standard deviations are population values (ddof = 0), as elsewhere
in the paper. Deterministic; no random numbers are used.

Usage (from the repository root):
    python paper1_experiments/compute_followup_tables.py
"""
import glob
import json
import math
import os
from collections import Counter

import numpy as np
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ECHO = os.path.join(HERE, "results_echo", "checkpoints")
REV = os.path.join(HERE, "results_additional", "checkpoints")
FOL = os.path.join(HERE, "results_followup")
FCK = os.path.join(FOL, "checkpoints")
JAN = os.path.join(ROOT, "output_extendedv2")

Z95 = 1.959963984540054
K_MIN = 5              # settled claims required before a correction is applied
TOST_MARGIN = 0.5      # equivalence margin in objective points

# Labels used by the code and the logs, the OpenML task they point to, and the
# dataset behind that task (https://www.openml.org/api/v1/json/task/<id>).
TASKS = {
    "segment": ("167149", "kr-vs-kp"), "vehicle": ("167185", "cnae-9"),
    "kc1": ("167181", "kc1"), "credit-g": ("167190", "phoneme"),
    "blood-transfusion": ("167184", "blood-transfusion-service-center"),
    "australian": ("167104", "Australian"), "higgs": ("168330", "jannis"),
    "helena": ("168329", "helena"), "jannis": ("168331", "volkert"),
}
METHODS = ["random", "tpe", "smac", "rfei", "gpbo", "echo"]


_CACHE = {}


def _load(pattern):
    if pattern not in _CACHE:
        runs = []
        for f in sorted(glob.glob(pattern)):
            with open(f) as fh:
                runs.append(json.load(fh))
        _CACHE[pattern] = runs
    return _CACHE[pattern]


# ----------------------------------------------------------------------------
# Scores of a set of claims: rows of (mean, sd, incumbent, outcome)
# ----------------------------------------------------------------------------
def _crps(mu, sd, y):
    out = np.abs(y - mu)
    ok = sd > 0
    z = (y[ok] - mu[ok]) / sd[ok]
    out[ok] = sd[ok] * (z * (2 * sps.norm.cdf(z) - 1) + 2 * sps.norm.pdf(z) - 1 / math.sqrt(math.pi))
    return out


def _is95(mu, sd, y):
    lo, hi = mu - Z95 * sd, mu + Z95 * sd
    return (hi - lo) + 40.0 * np.maximum(lo - y, 0) + 40.0 * np.maximum(y - hi, 0)


def score(rows):
    if not len(rows):
        return None
    a = np.asarray(rows, dtype=float)
    mu, sd, inc, y = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    err, pers = y - mu, y - inc
    claim_up = mu > inc
    return {
        "n": int(len(a)),
        "mae": float(np.abs(err).mean()), "median_ae": float(np.median(np.abs(err))),
        "bias": float(err.mean()),
        "mae_persistence": float(np.abs(pers).mean()),
        "skill_mae": float(1 - np.abs(err).mean() / np.abs(pers).mean()),
        "crps": float(_crps(mu, sd, y).mean()), "is95": float(_is95(mu, sd, y).mean()),
        "coverage95": float((np.abs(err) <= Z95 * sd).mean()),
        "share_claiming_improvement": float(claim_up.mean()),
        "improved_when_claimed": float((y[claim_up] > inc[claim_up]).mean()) if claim_up.any() else None,
        "improved_otherwise": float((y[~claim_up] > inc[~claim_up]).mean()) if (~claim_up).any() else None,
    }


def rows_released(runs):
    """Claims of released logs (results_echo / results_additional), per run."""
    out = []
    for r in runs:
        best = r["best_so_far"]
        out.append([(p["pred_mean"], p["pred_std"], best[p["trial_number"] - 1], p["actual"], p["trial_number"])
                    for p in r["predictions"] if p["pred_mean"] is not None])
    return out


def rows_followup(runs, rescored=False, branches=("cf", "cf_noise"), outcome="actual"):
    m, s = ("pred_mean_rescored", "pred_std_rescored") if rescored else ("pred_mean", "pred_std")
    out = []
    for r in runs:
        best = r["best_so_far"]
        out.append([(st[m], st[s], best[st["trial_number"] - 1], st[outcome], st["trial_number"])
                    for st in r["steps"] if st["pred_mean"] is not None and st["branch"] in branches])
    return out


def flat(per_run):
    return [row[:4] for run in per_run for row in run]


# ----------------------------------------------------------------------------
# Online recalibration of the stated claims
# ----------------------------------------------------------------------------
def recalibrate(per_run, k_min=K_MIN, shrink=True, widen=True):
    """Returns the corrected claims and the weights used. For the claim of
    trial t only the claims settled before t in the same run are used."""
    out, weights, factors = [], [], []
    for run in per_run:
        a_hist, b_hist, ratio_hist = [], [], []
        for mu, sd, inc, y, _t in run:
            a = mu - inc
            w, c = 1.0, 1.0
            if len(a_hist) < k_min:
                w = 0.0 if shrink else 1.0
            elif shrink:
                den = float(np.dot(a_hist, a_hist))
                w = min(1.0, max(0.0, float(np.dot(a_hist, b_hist)) / den)) if den > 0 else 0.0
            m = inc + w * a
            if widen and len(ratio_hist) >= k_min:
                finite = [v for v in ratio_hist if math.isfinite(v)]
                if finite:      # conformal-style factor: aim the 95% interval at 95% of past errors
                    c = max(1.0, float(np.quantile(finite, 0.95)) / Z95)
            out.append((m, c * sd, inc, y))
            weights.append(w)
            factors.append(c)
            a_hist.append(a)
            b_hist.append(y - inc)
            ratio_hist.append(abs(y - m) / sd if sd > 0 else float("inf"))
    return out, float(np.mean(weights)), float(np.median(factors))


def recalibration_block(per_run):
    block = {"as_logged": score(flat(per_run))}
    for name, kw in (("shrunk_mean", dict(widen=False)), ("widened_spread", dict(shrink=False)),
                     ("shrunk_and_widened", dict())):
        rows, w_mean, c_median = recalibrate(per_run, **kw)
        block[name] = dict(score(rows), mean_weight=w_mean, median_factor=c_median)
    block["sensitivity_k_min"] = {}
    for k in (1, 3, 10):
        rows, w_mean, _c = recalibrate(per_run, k_min=k)
        sc = score(rows)
        block["sensitivity_k_min"][str(k)] = {"skill_mae": sc["skill_mae"], "coverage95": sc["coverage95"],
                                              "mean_weight": w_mean}
    # constant-weight curve: the best any fixed shrinkage could do in hindsight
    a = np.asarray(flat(per_run), dtype=float)
    pers = np.abs(a[:, 3] - a[:, 2]).mean()
    grid = [round(0.1 * i, 1) for i in range(11)]
    curve = [float(1 - np.abs(a[:, 3] - (a[:, 2] + w * (a[:, 0] - a[:, 2]))).mean() / pers) for w in grid]
    block["hindsight_constant_weight"] = {"weights": grid, "skill_mae": curve}
    return block


# ----------------------------------------------------------------------------
# Paired comparisons
# ----------------------------------------------------------------------------
def paired(x, y):
    """x minus y over the same (task, seed) pairs."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    p = float(sps.wilcoxon(x, y).pvalue) if np.any(d != 0) else 1.0
    return {"diff": float(d.mean()), "p_wilcoxon": p,
            "dz": float(d.mean() / d.std()) if d.std() > 0 else 0.0,
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "ties": int((d == 0).sum()),
            "n": int(len(d))}


def tost(x, y, margin=TOST_MARGIN):
    """Paired two one-sided t tests for |mean(x - y)| < margin."""
    d = np.asarray(x, float) - np.asarray(y, float)
    n, mean, se = len(d), d.mean(), d.std(ddof=1) / math.sqrt(len(d))
    p_lower = 1 - sps.t.cdf((mean + margin) / se, n - 1)
    p_upper = sps.t.cdf((mean - margin) / se, n - 1)
    half = sps.t.ppf(0.975, n - 1) * se
    return {"diff": float(mean), "ci95": [float(mean - half), float(mean + half)], "margin": margin,
            "p_tost": float(max(p_lower, p_upper)), "n": int(n)}


_BEST = {}


def best_released(method):
    """Best value per (label, seed) on the lcbench main protocol."""
    if method in _BEST:
        return _BEST[method]
    out = _BEST[method] = {}
    if method in ("random", "tpe", "gpbo", "smac", "echo"):
        for r in _load(os.path.join(ECHO, "*_%s.json" % method)):
            out[(r["dataset"], r["seed"])] = r["best_accuracy"]
    else:
        for r in _load(os.path.join(REV, "lcbench-*_%s.json" % method)):
            out[(r["tag"][len("lcbench-"):], r["seed"])] = r["best_value"]
    return out


# ----------------------------------------------------------------------------
# Sections
# ----------------------------------------------------------------------------
def section_accounting():
    out = {}
    groups = {"main": "lcbench-*_echo.json", "ucb": "lcbench-*_echo_ucb.json",
              "iaml_ranger": "iaml_ranger-*_echo.json", "rbv2_xgboost": "rbv2_xgboost-*_echo.json"}
    for name, pattern in groups.items():
        runs = _load(os.path.join(FCK, "accounting", pattern))
        if not runs:
            continue
        steps = [s for r in runs for s in r["steps"]]
        branches = Counter(s["branch"] for s in steps)
        changed = Counter("%s:%d" % (s["branch"], len(s["changed"])) for s in steps if s["changed"] is not None)
        exact = [r for r in runs if r.get("matches_released_run") is True]
        out[name] = {
            "runs": len(runs), "proposals": len(steps),
            "runs_identical_to_released": len(exact),
            "runs_with_tpe_fallback": sum(1 for r in runs if any(s["branch"] == "tpe_fallback" for s in r["steps"])),
            "branches": dict(branches.most_common()),
            "changed_coordinates": dict(sorted(changed.items())),
            "claims_as_stated": score(flat(rows_followup(runs))),
            "claims_rescored": score(flat(rows_followup(runs, rescored=True))),
            "plain_steps": score(flat(rows_followup(runs, branches=("cf",)))),
            "noise_steps_as_stated": score(flat(rows_followup(runs, branches=("cf_noise",)))),
            "noise_steps_rescored": score(flat(rows_followup(runs, rescored=True, branches=("cf_noise",)))),
        }
    return out


def section_generators():
    out = {}
    runs = _load(os.path.join(FCK, "generators", "*.json"))
    for kind in ("ablation", "main"):
        by = {}
        for r in runs:
            if r["kind"] == kind:
                by.setdefault(r["variant"], {})[(r["tag"][len("lcbench-"):], r["seed"])] = r
        if "gen_sparse" not in by:
            continue
        keys = sorted(by["gen_sparse"])
        if kind == "ablation":
            jan = json.load(open(os.path.join(JAN, "Experiment_06", "data", "Experiment_06_results.json")))
            ref = {}
            for r in jan:
                ref.setdefault(r["method"], {})[(r["dataset"], r["seed"])] = r
            refs = {m: [ref[m][k]["best_accuracy"] for k in keys] for m in ("tpe", "gpbo", "echo")}
            same = sum(by["gen_sparse"][k]["trial_history"] == ref["echo"][k]["trial_history"] for k in keys)
        else:
            refs = {m: [best_released(m)[k] for k in keys] for m in ("tpe", "rfei", "gpbo", "echo")}
            same = sum(by["gen_sparse"][k].get("matches_released_run") is True for k in keys)
        block = {"pairs": len(keys), "sparse_runs_identical_to_released_cfhpo": int(same),
                 "reference_means": {m: float(np.mean(v)) for m, v in refs.items()}, "generators": {}}
        for variant in ("gen_sparse", "gen_dense", "gen_global"):
            if variant not in by or len(by[variant]) < len(keys):
                continue
            x = [by[variant][k]["best_value"] for k in keys]
            sub = [by[variant][k] for k in keys]
            block["generators"][variant[4:]] = {
                "mean": float(np.mean(x)), "sd": float(np.std(x)), "n": len(x),
                "vs": {m: paired(x, v) for m, v in refs.items()},
                "claims_as_stated": score(flat(rows_followup(sub))),
                "claims_rescored": score(flat(rows_followup(sub, rescored=True))),
                "seconds_per_run": float(np.mean([r["time_seconds"] for r in sub])),
            }
        out[kind] = block
    return out


def section_noisy():
    out = {}
    runs = _load(os.path.join(FCK, "noisy", "*.json"))
    ref = [r for r in _load(os.path.join(FCK, "accounting", "lcbench-*_echo.json")) if r["seed"] < 10]
    if ref:
        out["sd0"] = {"echo": {"runs": len(ref),
                               "claims_as_stated": score(flat(rows_followup(ref))),
                               "claims_rescored": score(flat(rows_followup(ref, rescored=True))),
                               "value_of_reported_best": float(np.mean([r["best_value"] for r in ref]))}}
    for sd in sorted(set(r["noise_sd"] for r in runs)):
        block = {}
        for variant in ("echo", "echo_noiseaware"):
            sub = [r for r in runs if r["noise_sd"] == sd and r["variant"] == variant]
            if not sub:
                continue
            truth = np.asarray(flat(rows_followup(sub, outcome="actual_noise_free")), float)
            truth_r = np.asarray(flat(rows_followup(sub, rescored=True, outcome="actual_noise_free")), float)
            block[variant] = {
                "runs": len(sub),
                "claims_as_stated": score(flat(rows_followup(sub))),
                "claims_rescored": score(flat(rows_followup(sub, rescored=True))),
                "mae_against_noise_free_outcome": float(np.abs(truth[:, 3] - truth[:, 0]).mean()),
                "mae_against_noise_free_outcome_rescored": float(np.abs(truth_r[:, 3] - truth_r[:, 0]).mean()),
                "noise_free_value_of_reported_best": float(np.mean([r["noise_free_of_best"] for r in sub])),
                "best_noise_free_value_visited": float(np.mean([r["best_value_noise_free"] for r in sub])),
            }
        out["sd%g" % sd] = block
    return out


def section_recalibration():
    out = {}
    sets = {
        "lcbench_default": os.path.join(ECHO, "*_echo.json"),
        "lcbench_ucb": os.path.join(REV, "lcbench-*_echo_ucb.json"),
        "iaml_ranger": os.path.join(REV, "iaml_ranger-*_echo.json"),
        "rbv2_xgboost": os.path.join(REV, "rbv2_xgboost-*_echo.json"),
    }
    for name, pattern in sets.items():
        runs = _load(pattern)
        if runs:
            out[name] = recalibration_block(rows_released(runs))
    rescored_sets = {
        "lcbench_default": "lcbench-*_echo.json", "lcbench_ucb": "lcbench-*_echo_ucb.json",
        "iaml_ranger": "iaml_ranger-*_echo.json", "rbv2_xgboost": "rbv2_xgboost-*_echo.json",
    }
    for name, pattern in rescored_sets.items():
        runs = _load(os.path.join(FCK, "accounting", pattern))
        if runs:
            out[name + "_rescored"] = recalibration_block(rows_followup(runs, rescored=True))
    for sd_dir in ("0p5", "1"):
        sub = _load(os.path.join(FCK, "noisy", "*_echo_noiseaware_sd%s.json" % sd_dir))
        if sub:
            out["lcbench_noise_aware_sd" + sd_dir] = recalibration_block(rows_followup(sub, rescored=True))
    return out


def section_task_level():
    best = {m: best_released(m) for m in METHODS}
    labels = list(TASKS)
    seeds = sorted(set(s for (_l, s) in best["echo"]))
    means = {m: {lab: float(np.mean([best[m][(lab, s)] for s in seeds])) for lab in labels} for m in METHODS}
    # ranks of the six task means (1 = best), and ranks within every (task, seed) pair
    rank_of_means = {m: [] for m in METHODS}
    for lab in labels:
        r = sps.rankdata([-means[m][lab] for m in METHODS])
        for m, v in zip(METHODS, r):
            rank_of_means[m].append(float(v))
    run_ranks = {m: [] for m in METHODS}
    for lab in labels:
        for s in seeds:
            r = sps.rankdata([-best[m][(lab, s)] for m in METHODS])
            for m, v in zip(METHODS, r):
                run_ranks[m].append(float(v))
    norm = {m: [] for m in METHODS}
    for lab in labels:
        lo, hi = min(means[m][lab] for m in METHODS), max(means[m][lab] for m in METHODS)
        for m in METHODS:
            norm[m].append((means[m][lab] - lo) / (hi - lo))
    friedman = sps.friedmanchisquare(*[[means[m][lab] for lab in labels] for m in METHODS])
    out = {
        "task_means": means,
        "mean_rank_of_task_means": {m: float(np.mean(v)) for m, v in rank_of_means.items()},
        "mean_rank_within_task_seed_pairs": {m: float(np.mean(v)) for m, v in run_ranks.items()},
        "mean_normalized_score": {m: float(np.mean(v)) for m, v in norm.items()},
        "friedman_p_over_tasks": float(friedman.pvalue),
        "cfhpo_vs": {},
    }
    keys = [(lab, s) for lab in labels for s in seeds]
    win_sets = {}
    for m in METHODS[:-1]:
        x = [means["echo"][lab] for lab in labels]
        y = [means[m][lab] for lab in labels]
        d = np.asarray(x) - np.asarray(y)
        out["cfhpo_vs"][m] = {
            "tasks_won": int((d > 0).sum()), "tasks_lost": int((d < 0).sum()),
            "p_wilcoxon_over_tasks": float(sps.wilcoxon(x, y).pvalue),
            "p_sign_over_tasks": float(sps.binomtest(int((d > 0).sum()), int((d != 0).sum()), 0.5).pvalue),
            "pairs": paired([best["echo"][k] for k in keys], [best[m][k] for k in keys]),
        }
        win_sets[m] = set(k for k in keys if best["echo"][k] > best[m][k])
    out["identical_win_counts"] = {
        "sizes": {m: len(win_sets[m]) for m in ("tpe", "smac", "rfei")},
        "shared_winning_pairs": {"tpe&smac": len(win_sets["tpe"] & win_sets["smac"]),
                                 "tpe&rfei": len(win_sets["tpe"] & win_sets["rfei"]),
                                 "smac&rfei": len(win_sets["smac"] & win_sets["rfei"])},
    }
    # sampler seconds per run and equivalence against GP-BO on the further families
    seconds = {"lcbench": {m: float(np.mean([r["time_seconds"] for r in _load(os.path.join(ECHO, "*_%s.json" % m))]))
                           for m in ("echo", "gpbo")}}
    fam = {}
    for scen in ("iaml_ranger", "rbv2_xgboost"):
        by = {}
        for r in _load(os.path.join(REV, "%s-*.json" % scen)):
            by.setdefault(r["method"], {})[(r["tag"], r["seed"])] = r
        if "echo" not in by or "gpbo" not in by:
            continue
        ks = sorted(by["echo"])
        x = [by["echo"][k]["best_value"] for k in ks]
        y = [by["gpbo"][k]["best_value"] for k in ks]
        inst = sorted(set(k[0] for k in ks))
        xi = [float(np.mean([by["echo"][k]["best_value"] for k in ks if k[0] == i])) for i in inst]
        yi = [float(np.mean([by["gpbo"][k]["best_value"] for k in ks if k[0] == i])) for i in inst]
        fam[scen] = {"pairs": paired(x, y), "tost_pairs": tost(x, y),
                     "tost_instance_means": tost(xi, yi) if len(inst) > 2 else None,
                     "instance_differences": {i: float(a - b) for i, a, b in zip(inst, xi, yi)}}
        seconds[scen] = {m: float(np.mean([by[m][k]["time_seconds"] for k in ks])) for m in ("echo", "gpbo")}
    out["families_cfhpo_vs_gpbo"] = fam
    out["sampler_seconds_per_run"] = seconds
    return out


def section_reference():
    """Optuna's GPSampler under the protocols of the paper. Every entry of
    "minus" is the reference sampler minus the named method over the same
    (task, seed) pairs."""
    out = {}
    runs = _load(os.path.join(FCK, "reference", "*_optuna_gp.json"))
    if not runs:
        return out
    by = {(r["tag"][len("lcbench-"):], r["seed"]): r for r in runs if r["kind"] == "main"}
    keys = sorted(best_released("echo"))
    if keys and all(k in by for k in keys):
        x = [by[k]["best_value"] for k in keys]
        task_mean = {lab: float(np.mean([by[k]["best_value"] for k in keys if k[0] == lab])) for lab in TASKS}
        ahead = {}
        for m in ("gpbo", "echo"):
            ref = best_released(m)
            ahead[m] = int(sum(task_mean[lab] > np.mean([ref[k] for k in keys if k[0] == lab]) for lab in TASKS))
        out["lcbench"] = {
            "mean": float(np.mean(x)), "sd": float(np.std(x)), "n": len(x),
            "seconds_per_run": float(np.mean([by[k]["time_seconds"] for k in keys])),
            "versions": by[keys[0]].get("versions"),
            "minus": {m: paired(x, [best_released(m)[k] for k in keys]) for m in METHODS},
            "task_means": task_mean, "tasks_with_higher_mean_than": ahead,
        }
    for scen in ("iaml_ranger", "rbv2_xgboost"):
        ref = {}
        for r in _load(os.path.join(REV, "%s-*.json" % scen)):
            ref.setdefault(r["method"], {})[(r["tag"], r["seed"])] = r
        mine = {(r["tag"], r["seed"]): r for r in runs if r["kind"] == "families" and r["tag"].startswith(scen + "-")}
        ks = sorted(ref.get("echo", {}))
        if not ks or not all(k in mine for k in ks):
            continue
        x = [mine[k]["best_value"] for k in ks]
        inst = sorted(set(k[0] for k in ks))
        out[scen] = {
            "mean": float(np.mean(x)), "sd": float(np.std(x)), "n": len(x),
            "seconds_per_run": float(np.mean([mine[k]["time_seconds"] for k in ks])),
            "minus": {m: paired(x, [ref[m][k]["best_value"] for k in ks]) for m in METHODS if m in ref},
            "tost_cfhpo_minus_reference": tost([ref["echo"][k]["best_value"] for k in ks], x),
            "instance_means": {i: float(np.mean([mine[k]["best_value"] for k in ks if k[0] == i])) for i in inst},
        }
    return out


def holm(pvalues):
    """Holm step-down adjustment of a dict of p-values."""
    order = sorted(pvalues, key=pvalues.get)
    adjusted, running = {}, 0.0
    for i, key in enumerate(order):
        running = max(running, min(1.0, pvalues[key] * (len(order) - i)))
        adjusted[key] = running
    return adjusted


# rows of the ablation table: label -> experiment under output_extendedv2
ABLATION_ROWS = {"counterfactuals_off": 3, "sensitivity_noise_off": 2, "strategy_none": 4, "strategy_decay": 5,
                 "strategy_restart": 6, "strategy_ucb": 7, "warmup_3": 8, "warmup_10": 10, "ratio_0.5": 11,
                 "ratio_0.75": 12}


def _pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def section_text():
    out = {}
    # main comparison: CF-HPO minus each baseline, Holm over the five baselines
    best = {m: best_released(m) for m in METHODS}
    keys = sorted(best["echo"])
    echo = [best["echo"][k] for k in keys]
    pairs = {m: paired(echo, [best[m][k] for k in keys]) for m in METHODS if m != "echo"}
    adjusted = holm({m: c["p_wilcoxon"] for m, c in pairs.items()})
    out["main_comparison"] = {m: {"mean": float(np.mean([best[m][k] for k in keys])),
                                  "sd": float(np.std([best[m][k] for k in keys])),
                                  "cfhpo_minus": pairs[m]["diff"] if m != "echo" else None,
                                  "p_holm": adjusted.get(m), "dz": pairs[m]["dz"] if m != "echo" else None,
                                  "wins": pairs[m]["wins"] if m != "echo" else None,
                                  "losses": pairs[m]["losses"] if m != "echo" else None} for m in METHODS}
    # per-task means and standard deviations (the table of the appendix), with the reference sampler
    per_task = {}
    ref_runs = {(r["tag"][len("lcbench-"):], r["seed"]): r["best_value"]
                for r in _load(os.path.join(FCK, "reference", "lcbench-*_optuna_gp.json"))}
    for lab, (_tid, name) in TASKS.items():
        row = {}
        for m in METHODS:
            v = [best[m][k] for k in keys if k[0] == lab]
            row[m] = [float(np.mean(v)), float(np.std(v))]
        v = [ref_runs[k] for k in keys if k[0] == lab and k in ref_runs]
        if v:
            row["optuna_gp"] = [float(np.mean(v)), float(np.std(v))]
        per_task[name] = row
    out["per_task"] = per_task
    # ablation suite: every variant against the TPE runs of its own experiment
    abl = {}
    for label, num in ABLATION_ROWS.items():
        path = os.path.join(JAN, "Experiment_%02d" % num, "data", "Experiment_%02d_results.json" % num)
        if not os.path.exists(path):
            continue
        by = {}
        for r in json.load(open(path)):
            by.setdefault(r["method"], {})[(r["dataset"], r["seed"])] = r["best_accuracy"]
        ks = sorted(by["echo"])
        x, y = [by["echo"][k] for k in ks], [by["tpe"][k] for k in ks]
        abl[label] = dict(paired(x, y), mean=float(np.mean(x)), sd=float(np.std(x)), tost=tost(x, y),
                          tpe_mean=float(np.mean(y)), tpe_sd=float(np.std(y)))
    if abl:
        adjusted = holm({k: v["p_wilcoxon"] for k, v in abl.items()})
        for k in abl:
            abl[k]["p_holm_over_variants"] = adjusted[k]
        out["ablation_vs_tpe"] = abl
    # the two further families: CF-HPO minus each method, Holm over the five baselines of a family
    families = {}
    ref_fam = _load(os.path.join(FCK, "reference", "*_optuna_gp.json"))
    for scen in ("iaml_ranger", "rbv2_xgboost"):
        by = {}
        for r in _load(os.path.join(REV, "%s-*.json" % scen)):
            by.setdefault(r["method"], {})[(r["tag"], r["seed"])] = r["best_value"]
        by["optuna_gp"] = {(r["tag"], r["seed"]): r["best_value"] for r in ref_fam if r["tag"].startswith(scen + "-")}
        if "echo" not in by:
            continue
        ks = sorted(by["echo"])
        x = [by["echo"][k] for k in ks]
        cmp_ = {m: paired(x, [by[m][k] for k in ks]) for m in METHODS + ["optuna_gp"]
                if m != "echo" and len(by.get(m, {})) == len(ks)}
        adjusted = holm({m: c["p_wilcoxon"] for m, c in cmp_.items() if m != "optuna_gp"})
        block = {"echo": {"mean": float(np.mean(x)), "sd": float(np.std(x)), "n": len(x)}}
        for m, c in cmp_.items():
            v = [by[m][k] for k in ks]
            block[m] = {"mean": float(np.mean(v)), "sd": float(np.std(v)), "cfhpo_minus": c["diff"],
                        "p": c["p_wilcoxon"], "p_holm": adjusted.get(m), "wins": c["wins"], "losses": c["losses"]}
        families[scen] = block
    if families:
        out["families"] = families
    # correlations between stated predictions and outcomes (main experiment)
    runs = _load(os.path.join(ECHO, "*_echo.json"))
    pooled, by_task, per_run = [], {}, []
    for r in runs:
        rows = [(p["pred_mean"], p["actual"]) for p in r.get("predictions", [])
                if p["pred_mean"] is not None and p["actual"] is not None]
        pooled += rows
        by_task.setdefault(r["dataset"], []).extend(rows)
        c = _pearson([a for a, _b in rows], [b for _a, b in rows])
        if c is not None:
            per_run.append(c)
    task_r = {TASKS[lab][1]: _pearson([a for a, _b in v], [b for _a, b in v]) for lab, v in by_task.items()}
    out["claim_correlations"] = {
        "pooled": _pearson([a for a, _b in pooled], [b for _a, b in pooled]),
        "per_task": task_r, "per_task_median": float(np.median(list(task_r.values()))),
        "per_task_min": float(min(task_r.values())), "per_task_max": float(max(task_r.values())),
        "per_run_median": float(np.median(per_run)), "per_run_q25": float(np.percentile(per_run, 25)),
        "per_run_q75": float(np.percentile(per_run, 75)), "runs": len(per_run)}
    # noise study: degenerate spreads, and the search result of the two surrogates
    noisy = {}
    runs = _load(os.path.join(FCK, "noisy", "*.json"))
    for sd in sorted(set(r["noise_sd"] for r in runs)):
        by = {}
        for r in runs:
            if r["noise_sd"] == sd:
                by.setdefault(r["variant"], {})[(r["tag"], r["seed"])] = r
        block = {}
        for variant, d in by.items():
            spreads = [s["pred_std"] for r in d.values() for s in r["steps"] if s.get("pred_mean") is not None]
            block[variant] = {"share_of_stated_sd_above_50": float(np.mean(np.asarray(spreads) > 50))}
        if "echo" in by and "echo_noiseaware" in by:
            ks = sorted(set(by["echo"]) & set(by["echo_noiseaware"]))
            block["noise_aware_minus_interpolating"] = paired(
                [by["echo_noiseaware"][k]["noise_free_of_best"] for k in ks],
                [by["echo"][k]["noise_free_of_best"] for k in ks])
        noisy["sd%g" % sd] = block
    if noisy:
        out["noisy"] = noisy
    return out


# ----------------------------------------------------------------------------
def _fmt_score(s):
    return ("n=%5d  MAE %.2f  pers. %.2f  skill %+.2f  bias %+.2f  CRPS %.2f  IS95 %.1f  cover %.1f%%"
            % (s["n"], s["mae"], s["mae_persistence"], s["skill_mae"], s["bias"], s["crps"], s["is95"],
               100 * s["coverage95"]))


def report(summary):
    L = ["=" * 78, "CF-HPO FOLLOW-UP ANALYSES", "=" * 78, "",
         "TASK LABELS (label in code and logs -> OpenML task -> dataset)"]
    for lab, (tid, name) in TASKS.items():
        L.append("  %-18s %s  %s" % (lab, tid, name))
    acc = summary.get("accounting", {})
    for name, b in acc.items():
        L += ["", "ACCOUNTING: %s (%d runs, %d proposals; %d runs identical to the released logs)"
              % (name, b["runs"], b["proposals"], b["runs_identical_to_released"]),
              "  branches: " + ", ".join("%s %d" % kv for kv in b["branches"].items()),
              "  changed coordinates: " + ", ".join("%s %d" % kv for kv in b["changed_coordinates"].items()),
              "  claims as stated   " + _fmt_score(b["claims_as_stated"]),
              "  claims re-scored   " + _fmt_score(b["claims_rescored"]),
              "  plain steps        " + _fmt_score(b["plain_steps"])]
        if b["noise_steps_as_stated"]:
            L += ["  noise steps stated " + _fmt_score(b["noise_steps_as_stated"]),
                  "  noise steps resc.  " + _fmt_score(b["noise_steps_rescored"])]
    for kind, b in summary.get("generators", {}).items():
        L += ["", "GENERATORS: %s protocol (%d pairs; sparse identical to released CF-HPO in %d)"
              % (kind, b["pairs"], b["sparse_runs_identical_to_released_cfhpo"])]
        for g, v in b["generators"].items():
            L.append("  %-7s %.2f (%.2f)  " % (g, v["mean"], v["sd"]) + "  ".join(
                "vs %s %+.2f p=%.3g %d/%d" % (m, c["diff"], c["p_wilcoxon"], c["wins"], c["losses"])
                for m, c in v["vs"].items()))
            L.append("          claims stated   " + _fmt_score(v["claims_as_stated"]))
    for sd, b in summary.get("noisy", {}).items():
        for variant, v in b.items():
            L += ["", "NOISY %s %s (%d runs)" % (sd, variant, v["runs"]),
                  "  claims as stated   " + _fmt_score(v["claims_as_stated"]),
                  "  claims re-scored   " + _fmt_score(v["claims_rescored"])]
            if "mae_against_noise_free_outcome" in v:
                L.append("  MAE against the noise-free outcome %.2f; noise-free value of the reported best %.2f"
                         % (v["mae_against_noise_free_outcome"], v["noise_free_value_of_reported_best"]))
    for name, b in summary.get("recalibration", {}).items():
        L += ["", "RECALIBRATION: %s" % name]
        for key in ("as_logged", "shrunk_mean", "widened_spread", "shrunk_and_widened"):
            extra = ""
            if key != "as_logged":
                extra = "  (mean w %.2f, median c %.2f)" % (b[key]["mean_weight"], b[key]["median_factor"])
            L.append("  %-19s" % key + _fmt_score(b[key]) + extra)
        h = b["hindsight_constant_weight"]
        k = int(np.argmax(h["skill_mae"]))
        L.append("  best fixed weight in hindsight: w = %.1f, skill %+.3f" % (h["weights"][k], h["skill_mae"][k]))
    t = summary.get("task_level")
    if t:
        L += ["", "TASK LEVEL (main comparison)",
              "  method   mean rank of task means / within pairs / normalized score"]
        for m in METHODS:
            L.append("  %-7s  %.2f / %.2f / %.2f" % (m, t["mean_rank_of_task_means"][m],
                                                    t["mean_rank_within_task_seed_pairs"][m],
                                                    t["mean_normalized_score"][m]))
        L.append("  Friedman over tasks: p = %.2g" % t["friedman_p_over_tasks"])
        for m, c in t["cfhpo_vs"].items():
            L.append("  CF-HPO vs %-6s tasks %d/%d (Wilcoxon over tasks p=%.3f), pairs %d/%d"
                     % (m, c["tasks_won"], c["tasks_lost"], c["p_wilcoxon_over_tasks"],
                        c["pairs"]["wins"], c["pairs"]["losses"]))
        L.append("  shared winning pairs: %s" % t["identical_win_counts"]["shared_winning_pairs"])
        for scen, f in t["families_cfhpo_vs_gpbo"].items():
            L.append("  %s: CF-HPO - GP-BO %+.2f, 95%% CI [%+.2f, %+.2f], TOST (margin %.1f) p=%.3g"
                     % (scen, f["tost_pairs"]["diff"], f["tost_pairs"]["ci95"][0], f["tost_pairs"]["ci95"][1],
                        f["tost_pairs"]["margin"], f["tost_pairs"]["p_tost"]))
        L.append("  sampler seconds per run: %s" % {k: {m: round(v, 1) for m, v in d.items()}
                                                     for k, d in t["sampler_seconds_per_run"].items()})
    for scen, b in summary.get("reference", {}).items():
        L += ["", "REFERENCE: Optuna GPSampler, default settings, %s (%d runs)" % (scen, b["n"]),
              "  best %.2f (%.2f), %.1f s per run" % (b["mean"], b["sd"], b["seconds_per_run"])]
        for m, c in b["minus"].items():
            L.append("  minus %-6s %+.2f  p=%.3g  dz=%+.2f  W/L %d/%d (ties %d)"
                     % (m, c["diff"], c["p_wilcoxon"], c["dz"], c["wins"], c["losses"], c["ties"]))
        if "tasks_with_higher_mean_than" in b:
            L.append("  tasks with the higher mean: %s of %d" % (b["tasks_with_higher_mean_than"], len(b["task_means"])))
        if "tost_cfhpo_minus_reference" in b:
            f = b["tost_cfhpo_minus_reference"]
            L.append("  CF-HPO minus reference %+.2f, 95%% CI [%+.2f, %+.2f], TOST (margin %.1f) p=%.3g"
                     % (f["diff"], f["ci95"][0], f["ci95"][1], f["margin"], f["p_tost"]))
    t = summary.get("text")
    if t:
        L += ["", "TEXT: main comparison, CF-HPO minus method (Holm over the five baselines)"]
        for m, c in t["main_comparison"].items():
            if c["cfhpo_minus"] is None:
                L.append("  %-7s %.2f (%.2f)" % (m, c["mean"], c["sd"]))
            else:
                L.append("  %-7s %.2f (%.2f)  %+.2f  p_holm=%.2g  dz=%+.2f  W/L %d/%d"
                         % (m, c["mean"], c["sd"], c["cfhpo_minus"], c["p_holm"], c["dz"], c["wins"], c["losses"]))
        L += ["", "TEXT: per-task mean (sd)"]
        for name, row in sorted(t["per_task"].items(), key=lambda kv: kv[0].lower()):
            L.append("  %-33s " % name + "  ".join("%s %.2f (%.2f)" % (m, v[0], v[1]) for m, v in row.items()))
        if "ablation_vs_tpe" in t:
            L += ["", "TEXT: ablation variants minus TPE (60 pairs each)"]
            for k, c in t["ablation_vs_tpe"].items():
                L.append("  %-22s %.2f (%.2f)  %+.2f  p=%.3g  p_holm=%.3g  W/L %d/%d  95%% CI [%+.2f, %+.2f]  TOST p=%.2g"
                         % (k, c["mean"], c["sd"], c["diff"], c["p_wilcoxon"], c["p_holm_over_variants"], c["wins"],
                            c["losses"], c["tost"]["ci95"][0], c["tost"]["ci95"][1], c["tost"]["p_tost"]))
            c = next(iter(t["ablation_vs_tpe"].values()))
            L.append("  TPE of the same experiments: %.2f (%.2f)" % (c["tpe_mean"], c["tpe_sd"]))
        for scen, b in t.get("families", {}).items():
            L += ["", "TEXT: %s, CF-HPO minus method (Holm over the five baselines; optuna_gp unadjusted)" % scen]
            for m, c in b.items():
                if m == "echo":
                    L.append("  %-9s %.2f (%.2f)" % (m, c["mean"], c["sd"]))
                else:
                    L.append("  %-9s %.2f (%.2f)  %+.2f  p=%.3g%s  W/L %d/%d"
                             % (m, c["mean"], c["sd"], c["cfhpo_minus"], c["p"],
                                "" if c["p_holm"] is None else "  p_holm=%.3g" % c["p_holm"], c["wins"], c["losses"]))
        c = t["claim_correlations"]
        L += ["", "TEXT: correlation of stated predictions and outcomes (main experiment)",
              "  pooled %.3f; per task median %.2f (range %.2f to %.2f); per run median %.2f (IQR %.2f to %.2f, %d runs)"
              % (c["pooled"], c["per_task_median"], c["per_task_min"], c["per_task_max"], c["per_run_median"],
                 c["per_run_q25"], c["per_run_q75"], c["runs"])]
        for sd, b in t.get("noisy", {}).items():
            line = "  %s: share of stated sd above 50: " % sd + ", ".join(
                "%s %.1f%%" % (v, 100 * d["share_of_stated_sd_above_50"]) for v, d in b.items() if "share_of_stated_sd_above_50" in d)
            if "noise_aware_minus_interpolating" in b:
                c = b["noise_aware_minus_interpolating"]
                line += "; noise-aware minus interpolating (noise-free value of the reported best) %+.2f p=%.3g W/L %d/%d" % (
                    c["diff"], c["p_wilcoxon"], c["wins"], c["losses"])
            L += ["", "TEXT: noise study"] if sd == sorted(t["noisy"])[0] else []
            L.append(line)
    return "\n".join(L) + "\n"


def main():
    summary = {"task_labels": {lab: {"openml_task": tid, "dataset": name} for lab, (tid, name) in TASKS.items()}}
    for name, fn in (("accounting", section_accounting), ("generators", section_generators),
                     ("noisy", section_noisy), ("recalibration", section_recalibration),
                     ("task_level", section_task_level), ("reference", section_reference),
                     ("text", section_text)):
        block = fn()
        if block:
            summary[name] = block
    os.makedirs(os.path.join(FOL, "aggregated"), exist_ok=True)
    with open(os.path.join(FOL, "aggregated", "followup_summary.json"), "w", newline="\n") as fh:
        json.dump(summary, fh, indent=1)
    text = report(summary)
    with open(os.path.join(FOL, "FOLLOWUP_REPORT.txt"), "w", newline="\n") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
