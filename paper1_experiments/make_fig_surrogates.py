#!/usr/bin/env python3
"""Figure 4 of the CF-HPO paper: faithfulness of each sampler's stated
prediction at its own next configuration, with the persistence reference.

Inputs (both produced on the experiment machine):
  derived_scores.json  : compute_faithfulness_scores.py output (by_bin5 gives
                         MAE of the stated prediction and of persistence per
                         five-trial bin)
  derived_faith.json   : signed errors (observed minus predicted) per sampler
Output: fig_surrogates.pdf / .png next to this script.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    for d in (HERE, os.path.join(HERE, "results_additional")):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return json.load(open(p))
    raise FileNotFoundError(name)


scores = _load("derived_scores.json")
faith = _load("derived_faith.json")

COL = {"cfhpo": "#0072B2", "gpbo": "#E69F00", "smac": "#D55E00"}
SERIES = [
    # key in derived_scores, key in derived_faith, label, colour, linestyle, marker
    ("rfei_lcbench", "rfei", "SMAC-style (RF+EI)", COL["smac"], (0, (6, 2)), "s"),
    ("gpbo_lcbench", "gpbo", "GP-BO", COL["gpbo"], "--", "o"),
    ("smac_lcbench", "smac", "RF-greedy", COL["smac"], "-.", "o"),
    ("echo_ucb_lcbench", "echo_ucb", "CF-HPO (UCB)", COL["cfhpo"], "--", "o"),
    ("echo_main", "echo", "CF-HPO (default)", COL["cfhpo"], "-", "o"),
]

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.15, 1]})

# (a) MAE of the stated prediction per five-trial bin, with persistence
for skey, fkey, label, colour, ls, mk in SERIES:
    bins = scores[skey]["by_bin5"]
    xs = np.array([int(k.split("-")[0]) + 2 for k in bins])
    mae = np.array([v["mae"] for v in bins.values()])
    pers = np.array([v["mae_persist"] for v in bins.values()])
    ax.plot(xs, mae, ls=ls, marker=mk, ms=3.5, lw=1.6, color=colour, label=label)
    if skey in ("echo_main", "gpbo_lcbench"):  # the two poles discussed in the text; the rest stay flat
        ax.plot(xs, pers, ":", lw=1.2, color=colour, alpha=0.9)
ax.set_xlabel("Trial")
ax.set_ylabel("Prediction MAE (points)")
ax.set_title("(a) Error of the stated prediction", loc="left", fontsize=9.5)
ax.set_ylim(0, 12.2)
ax.grid(axis="y", lw=0.4, alpha=0.5)
handles, labels = ax.get_legend_handles_labels()
handles.append(Line2D([0], [0], color="0.35", ls=":", lw=1.2))
labels.append("persistence, same trials")
ax.legend(handles, labels, ncol=2, fontsize=7.4, frameon=False, loc="upper left", handlelength=2.6, columnspacing=1.0)

# (b) signed error distributions
order = [("rfei", "RF+EI", COL["smac"]), ("gpbo", "GP-BO", COL["gpbo"]),
         ("smac", "RF-greedy", COL["smac"]),
         ("echo_ucb", "CF-HPO (UCB)", COL["cfhpo"]), ("echo", "CF-HPO (default)", COL["cfhpo"])]
for i, (fkey, label, colour) in enumerate(order):
    e = np.asarray(faith[fkey]["errors"], dtype=float)
    q5, q25, q50, q75, q95 = np.percentile(e, [5, 25, 50, 75, 95])
    y = len(order) - 1 - i
    bx.plot([q5, q95], [y, y], color=colour, lw=1.2)
    bx.add_patch(plt.Rectangle((q25, y - 0.18), q75 - q25, 0.36, color=colour, lw=0))
    bx.plot([q50, q50], [y - 0.18, y + 0.18], color="white", lw=1.2)
    bx.text(q95 + 0.6, y, label, va="center", ha="left", fontsize=8, color=colour)
bx.axvline(0, color="0.5", lw=0.8, zorder=0)
bx.set_yticks([])
bx.set_xlim(-14, 19)
bx.set_xlabel("Observed minus predicted (points)")
bx.set_title("(b) Signed error, 5–95% and IQR", loc="left", fontsize=9.5)
bx.spines["left"].set_visible(False)

fig.tight_layout(w_pad=1.5)
fig.savefig(os.path.join(HERE, "fig_surrogates.pdf"))
fig.savefig(os.path.join(HERE, "fig_surrogates.png"), dpi=150)
print("wrote fig_surrogates.pdf/png")
