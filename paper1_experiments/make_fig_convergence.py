#!/usr/bin/env python3
"""Figure 2 of the CF-HPO paper: mean best validation accuracy per trial,
pooled over the nine lcbench tasks of the main experiment (180 runs per
method), with one-standard-error bands.

Input: derived_curves.json (mean and SEM of the running best per trial for
random, tpe, smac (RF-greedy), rfei (SMAC-style RF+EI), gpbo and echo),
next to this script or under results_echo/.
Output: fig_convergence.pdf / .png next to this script.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    for d in (HERE, os.path.join(HERE, "results_echo")):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return json.load(open(p))
    raise FileNotFoundError(name)


curves = _load("derived_curves.json")

SERIES = [
    # key, label, colour, linestyle
    ("gpbo", "GP-BO", "#E69F00", (0, (5, 2))),
    ("echo", "CF-HPO", "#0072B2", "-"),
    ("rfei", "SMAC-style (RF+EI)", "#D55E00", (0, (6, 2))),
    ("smac", "RF-greedy", "#D55E00", "-."),
    ("tpe", "TPE", "#009E73", (0, (4, 1.5, 1, 1.5))),
    ("random", "Random", "#CC79A7", (0, (1, 2))),
]

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(7.6, 4.2))
xs = np.arange(1, 51)
ends = []
for key, label, colour, ls in SERIES:
    m = np.array(curves[key]["mean"])
    s = np.array(curves[key]["sem"])
    ax.plot(xs, m, ls=ls, lw=1.9, color=colour, label=label)
    ax.fill_between(xs, m - s, m + s, color=colour, alpha=0.13, lw=0)
    ends.append((label, colour, float(m[-1])))

# dodged end labels with leader lines
MIN_GAP = 1.35
ends_sorted = sorted(ends, key=lambda e: e[2])
ys = [e[2] for e in ends_sorted]
for i in range(1, len(ys)):
    if ys[i] - ys[i - 1] < MIN_GAP:
        ys[i] = ys[i - 1] + MIN_GAP
shift = (sum(ys) - sum(e[2] for e in ends_sorted)) / len(ys)
ys = [y - shift for y in ys]
for (label, colour, y0), y in zip(ends_sorted, ys):
    ax.annotate(label, xy=(50.3, y0), xytext=(52.3, y),
                color=colour, fontsize=9, va="center", ha="left",
                arrowprops=dict(arrowstyle="-", color=colour, lw=0.7,
                                shrinkA=0, shrinkB=0, alpha=0.75))
ax.set_xlim(1, 63)
ax.set_xticks([10, 20, 30, 40, 50])
ax.set_xlabel("Trial")
ax.set_ylabel("Mean best validation accuracy (%)")
ax.grid(axis="y", lw=0.4, alpha=0.5)
ax.legend(loc="lower right", frameon=False, fontsize=9)

fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_convergence.pdf"))
fig.savefig(os.path.join(HERE, "fig_convergence.png"), dpi=150)
print("wrote fig_convergence.pdf/png")
