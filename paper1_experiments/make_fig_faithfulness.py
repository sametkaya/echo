#!/usr/bin/env python3
"""Figure 3 of the CF-HPO paper: audit of CF-HPO's stated predictions in the
main experiment (nine lcbench tasks, twenty seeds, 7313 counterfactual
proposals).

(a) Stated prediction against observed outcome for every claim, pooled across
    tasks, with the identity line and the pooled Pearson correlation.
(b) Mean absolute prediction error per five-trial bin.

Input: results_echo/aggregated/echo_predictions.csv, one row per claim,
written by run_echo_main_predlog.py.
Output: fig_faithfulness.pdf / .png next to this script.
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "results_echo", "aggregated", "echo_predictions.csv")

with open(CSV, newline="") as fh:
    rows = list(csv.DictReader(fh))
pred = np.array([float(r["pred_mean"]) for r in rows])
obs = np.array([float(r["actual"]) for r in rows])
trial = np.array([int(r["trial_number"]) for r in rows])
abs_err = np.abs(obs - pred)
r_pooled = float(np.corrcoef(pred, obs)[0, 1])

BLUE = "#0072B2"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.5, 2.7))

# (a) stated prediction against observed outcome
lo, hi = 38, 102
ax.plot([lo, hi], [lo, hi], color="0.45", lw=0.8, zorder=1)
ax.scatter(pred, obs, s=3, color=BLUE, alpha=0.12, linewidths=0, zorder=2, rasterized=True)
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_xticks([40, 60, 80, 100])
ax.set_yticks([40, 50, 60, 70, 80, 90, 100])
ax.text(0.06, 0.93, "r = %.3f\nn = %d" % (r_pooled, pred.size), transform=ax.transAxes,
        va="top", ha="left", fontsize=8.5)
ax.set_xlabel("Stated prediction (%)")
ax.set_ylabel("Observed accuracy (%)")
ax.set_title("(a) Prediction vs outcome", loc="left", fontsize=9)

# (b) mean absolute error per five-trial bin
starts = np.arange(0, int(trial.max()) + 1, 5)
starts = np.array([s for s in starts if ((trial >= s) & (trial < s + 5)).any()])
mae = np.array([abs_err[(trial >= s) & (trial < s + 5)].mean() for s in starts])
bx.plot(starts + 2, mae, "-o", color=BLUE, lw=1.8, ms=4)
bx.set_ylim(0, 3.25)
bx.set_xlabel("Trial")
bx.set_ylabel("Prediction MAE (points)")
bx.set_title("(b) Error shrinks with evidence", loc="left", fontsize=9)
bx.grid(axis="y", lw=0.4, alpha=0.5)

fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_faithfulness.pdf"), dpi=300)
fig.savefig(os.path.join(HERE, "fig_faithfulness.png"), dpi=150)
print("wrote fig_faithfulness.pdf/png  (n = %d, pooled r = %.3f, MAE by bin: %s)"
      % (pred.size, r_pooled, ", ".join("%.2f" % m for m in mae)))
