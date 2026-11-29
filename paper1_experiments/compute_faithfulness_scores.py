#!/usr/bin/env python3
"""Naive-reference and proper-scoring analysis of the logged predictions.

Reads the per-run checkpoints written by run_echo_main_predlog.py and
run_additional_experiments.py and computes, for every sampler whose
predictions were logged, the quantities reported in the faithfulness
tables of the paper:

  * MAE and signed bias of the stated point predictions;
  * the persistence reference (predict the incumbent value, i.e. the best
    value observed before the trial), its MAE and bias, and the MAE skill
    score 1 - MAE_model / MAE_persistence;
  * the Gaussian CRPS of the stated N(mu, sigma^2) claims and the 95%
    interval score (Winkler score, alpha = 0.05) of the stated intervals;
  * naive probabilistic references that use only the run's own history:
      - persistence dressed with an online spread, centred on the incumbent
        with sigma equal to the root-mean-square deviation from the
        incumbent of the run's previous claim-carrying trials (all previous
        trials while fewer than two such trials exist);
      - the same with a robust spread (1.4826 x median absolute deviation);
      - climatology, the empirical distribution of the run's previous
        outcomes;
    with CRPS skill scores of the stated claims against them;
  * a diagnostic hybrid: the incumbent value paired with the sampler's own
    stated sigma, which isolates the contribution of the mean;
  * improvement-direction statistics: the share of claims that predict an
    improvement over the incumbent, and the realized improvement rate
    among claims that do and do not predict one;
  * the main quantities by five-trial bins and by thirds of the run
    (trials 0-16, 17-33, 34-49).

Writes results_additional/derived_scores.json and prints a summary.
Deterministic; no random numbers are used.
"""
from __future__ import annotations

import glob
import json
import math
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
Z95 = 1.959963984540054
ALPHA = 0.05
MAD_TO_SIGMA = 1.4826

GROUPS = {
    "echo_main": "results_echo/checkpoints/*_echo.json",
    "gpbo_lcbench": "results_additional/checkpoints/lcbench-*_gpbo.json",
    "smac_lcbench": "results_additional/checkpoints/lcbench-*_smac.json",
    "echo_ucb_lcbench": "results_additional/checkpoints/lcbench-*_echo_ucb.json",
    "echo_iaml_ranger": "results_additional/checkpoints/iaml_ranger-*_echo.json",
    "echo_rbv2_xgboost": "results_additional/checkpoints/rbv2_xgboost-*_echo.json",
    # RF+EI runs (rfei part of run_additional_experiments.py)
    "rfei_lcbench": "results_additional/checkpoints/lcbench-*_rfei.json",
    "rfei_iaml_ranger": "results_additional/checkpoints/iaml_ranger-*_rfei.json",
    "rfei_rbv2_xgboost": "results_additional/checkpoints/rbv2_xgboost-*_rfei.json",
    # additional family instances (families2 part), CF-HPO claims
    "echo_iaml_ranger_all": "results_additional/checkpoints/iaml_ranger-*_echo.json",
    "echo_rbv2_xgboost_all": "results_additional/checkpoints/rbv2_xgboost-*_echo.json",
}

BINS = [(0, 9, "0-9"), (10, 19, "10-19"), (20, 29, "20-29"), (30, 39, "30-39"), (40, 49, "40-49")]
THIRDS = [(0, 16, "early"), (17, 33, "middle"), (34, 49, "late")]
BIN_KEYS = ("n", "mae", "mae_persist", "skill_mae", "crps", "crps_ref_rms", "crps_ref_mad",
            "skill_crps_rms", "skill_crps_mad", "interval_score95", "interval_score95_ref_rms", "cover95")


def norm_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def crps_gaussian(mu: float, sigma: float, y: float) -> float:
    sigma = max(float(sigma), 1e-9)
    z = (y - mu) / sigma
    return sigma * (z * (2.0 * norm_cdf(z) - 1.0) + 2.0 * norm_pdf(z) - 1.0 / math.sqrt(math.pi))


def crps_empirical(sample: list[float], y: float) -> float:
    n = len(sample)
    term1 = sum(abs(x - y) for x in sample) / n
    xs = sorted(sample)
    acc = 0.0
    for i, x in enumerate(xs):
        acc += x * (2 * i - n + 1)
    term2 = 2.0 * acc / (n * n)  # E|X - X'| for the empirical distribution
    return term1 - 0.5 * term2


def interval_score(lo: float, hi: float, y: float, alpha: float = ALPHA) -> float:
    s = hi - lo
    if y < lo:
        s += (2.0 / alpha) * (lo - y)
    elif y > hi:
        s += (2.0 / alpha) * (y - hi)
    return s


def rms(xs: list[float]) -> float:
    return math.sqrt(sum(x * x for x in xs) / len(xs))


def robust_sigma(xs: list[float]) -> float:
    med = statistics.median(xs)
    return MAD_TO_SIGMA * statistics.median([abs(x - med) for x in xs])


def load_runs(pattern: str) -> list[dict]:
    runs = []
    for f in sorted(glob.glob(os.path.join(HERE, pattern))):
        with open(f) as fh:
            d = json.load(fh)
        if d.get("predictions"):
            runs.append(d)
    return runs


def claim_rows(run: dict) -> list[dict]:
    hist = [float(v) for v in run["trial_history"]]
    best = [float(v) for v in run["best_so_far"]]
    preds = {}
    for p in run["predictions"]:
        if p.get("pred_mean") is not None and p.get("pred_std") is not None:
            preds[int(p["trial_number"])] = p
    rows = []
    for t in sorted(preds):
        if t < 1 or t >= len(hist):
            continue
        p = preds[t]
        mu, sd = float(p["pred_mean"]), float(p["pred_std"])
        y = float(p["actual"]) if p.get("actual") is not None else hist[t]
        inc = best[t - 1]
        resid_all = [hist[j] - best[j - 1] for j in range(1, t)]
        resid_claims = [hist[j] - best[j - 1] for j in range(1, t) if j in preds]
        if not resid_all:
            continue
        src = resid_claims if len(resid_claims) >= 2 else resid_all
        s_rms = rms(src)
        src_mad = resid_claims if len(resid_claims) >= 3 else resid_all
        s_mad = robust_sigma(src_mad)
        if s_rms <= 0:
            continue
        s_mad = max(s_mad, 1e-3)
        lo, hi = mu - Z95 * sd, mu + Z95 * sd
        rlo, rhi = inc - Z95 * s_rms, inc + Z95 * s_rms
        mlo, mhi = inc - Z95 * s_mad, inc + Z95 * s_mad
        rows.append({
            "t": t,
            "ae": abs(y - mu),
            "err": y - mu,
            "ae_persist": abs(y - inc),
            "err_persist": y - inc,
            "crps": crps_gaussian(mu, sd, y),
            "crps_ref_rms": crps_gaussian(inc, s_rms, y),
            "crps_ref_mad": crps_gaussian(inc, s_mad, y),
            "crps_clim": crps_empirical(hist[:t], y),
            "crps_inc_own_sigma": crps_gaussian(inc, sd, y),
            "is95": interval_score(lo, hi, y),
            "is95_ref_rms": interval_score(rlo, rhi, y),
            "is95_ref_mad": interval_score(mlo, mhi, y),
            "cover": 1.0 if lo <= y <= hi else 0.0,
            "cover_ref_rms": 1.0 if rlo <= y <= rhi else 0.0,
            "cover_ref_mad": 1.0 if mlo <= y <= mhi else 0.0,
            "sigma": sd,
            "sigma_ref_rms": s_rms,
            "sigma_ref_mad": s_mad,
            "improves": y > inc,
            "pred_improves": mu > inc,
        })
    return rows


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}

    def mean(k: str) -> float:
        return sum(r[k] for r in rows) / n

    def skill(a: float, b: float):
        return 1.0 - a / b if b > 0 else None

    mae, mae_p = mean("ae"), mean("ae_persist")
    crps, c_rms, c_mad, c_clim = mean("crps"), mean("crps_ref_rms"), mean("crps_ref_mad"), mean("crps_clim")
    is95, i_rms, i_mad = mean("is95"), mean("is95_ref_rms"), mean("is95_ref_mad")
    pred_imp = [r for r in rows if r["pred_improves"]]
    pred_no = [r for r in rows if not r["pred_improves"]]
    ae_sorted = sorted(r["ae"] for r in rows)
    aep_sorted = sorted(r["ae_persist"] for r in rows)
    return {
        "n": n,
        "mae": mae,
        "median_ae": ae_sorted[n // 2],
        "bias": mean("err"),
        "mae_persist": mae_p,
        "median_ae_persist": aep_sorted[n // 2],
        "bias_persist": mean("err_persist"),
        "skill_mae": skill(mae, mae_p),
        "crps": crps,
        "crps_ref_rms": c_rms,
        "crps_ref_mad": c_mad,
        "crps_clim": c_clim,
        "crps_inc_own_sigma": mean("crps_inc_own_sigma"),
        "skill_crps_rms": skill(crps, c_rms),
        "skill_crps_mad": skill(crps, c_mad),
        "skill_crps_clim": skill(crps, c_clim),
        "interval_score95": is95,
        "interval_score95_ref_rms": i_rms,
        "interval_score95_ref_mad": i_mad,
        "skill_is95_rms": skill(is95, i_rms),
        "skill_is95_mad": skill(is95, i_mad),
        "cover95": mean("cover"),
        "cover95_ref_rms": mean("cover_ref_rms"),
        "cover95_ref_mad": mean("cover_ref_mad"),
        "mean_sigma": mean("sigma"),
        "mean_sigma_ref_rms": mean("sigma_ref_rms"),
        "mean_sigma_ref_mad": mean("sigma_ref_mad"),
        "improve_rate": sum(1 for r in rows if r["improves"]) / n,
        "pred_improve_rate": len(pred_imp) / n,
        "improve_rate_when_predicted": (sum(1 for r in pred_imp if r["improves"]) / len(pred_imp)) if pred_imp else None,
        "improve_rate_when_not_predicted": (sum(1 for r in pred_no if r["improves"]) / len(pred_no)) if pred_no else None,
    }


def analyse(runs: list[dict]) -> dict:
    rows = []
    for run in runs:
        rows.extend(claim_rows(run))
    out = summarize(rows)
    out["runs"] = len(runs)
    out["by_bin"] = {}
    for lo, hi, name in BINS:
        sub = [r for r in rows if lo <= r["t"] <= hi]
        if sub:
            s = summarize(sub)
            out["by_bin"][name] = {k: s[k] for k in BIN_KEYS}
    out["by_third"] = {}
    for lo, hi, name in THIRDS:
        sub = [r for r in rows if lo <= r["t"] <= hi]
        if sub:
            s = summarize(sub)
            out["by_third"][name] = {k: s[k] for k in BIN_KEYS}
    out["by_bin5"] = {}  # five-trial bins, as in the figures
    for lo in range(0, 50, 5):
        sub = [r for r in rows if lo <= r["t"] <= lo + 4]
        if sub:
            s = summarize(sub)
            out["by_bin5"][f"{lo}-{lo + 4}"] = {k: s[k] for k in ("n", "mae", "mae_persist", "crps", "crps_ref_rms")}
    return out


def main() -> None:
    results = {}
    for name, pattern in GROUPS.items():
        runs = load_runs(pattern)
        if not runs:
            continue
        if name.endswith("_all"):
            base = name[: -len("_all")]
            if base in results and results[base]["runs"] == len(runs):
                continue  # no additional instances beyond the original two
        results[name] = analyse(runs)
    out_path = os.path.join(HERE, "results_additional", "derived_scores.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=1)

    hdr = f"{'group':<22}{'runs':>5}{'n':>6}{'MAE':>7}{'pMAE':>7}{'skill':>7}{'CRPS':>7}{'refRMS':>7}{'refMAD':>7}{'clim':>7}{'IS95':>7}{'refRMS':>7}{'refMAD':>7}{'cov':>6}{'covR':>6}{'covM':>6}{'pImp':>6}{'hit':>5}{'miss':>5}"
    print(hdr)
    for name, r in results.items():
        if r.get("n", 0) == 0:
            continue
        print(f"{name:<22}{r['runs']:>5}{r['n']:>6}{r['mae']:>7.3f}{r['mae_persist']:>7.3f}{r['skill_mae']:>+7.2f}"
              f"{r['crps']:>7.3f}{r['crps_ref_rms']:>7.3f}{r['crps_ref_mad']:>7.3f}{r['crps_clim']:>7.3f}"
              f"{r['interval_score95']:>7.2f}{r['interval_score95_ref_rms']:>7.2f}{r['interval_score95_ref_mad']:>7.2f}"
              f"{100*r['cover95']:>5.1f}%{100*r['cover95_ref_rms']:>5.1f}%{100*r['cover95_ref_mad']:>5.1f}%"
              f"{100*r['pred_improve_rate']:>5.0f}%{100*(r['improve_rate_when_predicted'] or 0):>4.0f}%{100*(r['improve_rate_when_not_predicted'] or 0):>4.0f}%")
    for name in results:
        r = results[name]
        if r.get("n", 0) == 0:
            continue
        print(f"\n{name}: bins  n  MAE  pMAE  skill  CRPS  refRMS  refMAD  IS95  refRMS  cover")
        for label, part in (("bin", r["by_bin"]), ("third", r["by_third"])):
            for b, s in part.items():
                print(f"  {label:<6}{b:<8}{s['n']:>6}{s['mae']:>7.3f}{s['mae_persist']:>7.3f}{s['skill_mae']:>+7.2f}"
                      f"{s['crps']:>7.3f}{s['crps_ref_rms']:>7.3f}{s['crps_ref_mad']:>7.3f}"
                      f"{s['interval_score95']:>7.2f}{s['interval_score95_ref_rms']:>7.2f}{100*s['cover95']:>6.1f}%")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()

