#!/usr/bin/env python3
"""Figures for the label-noise study. Reads results/full_method_out.json only."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WS = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(WS, "results")
d = json.load(open(os.path.join(RES, "full_method_out.json")))
a = d["analysis"]
draws = d["draws"]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# 1. accuracy vs e per n (LR and NB), with seed-level spread
ax = axes[0]
for n in ["250", "1000", "4000"]:
    rows = [r for r in draws if r["arm"] == "asym" and str(r["n"]) == n]
    es = sorted({r["e"] for r in rows})
    for model, ls in [("lr", "-"), ("nb", "--")]:
        mu, lo, hi = [], [], []
        for e in es:
            v = np.array([r[model]["acc"] for r in rows if r["e"] == e])
            mu.append(v.mean())
            lo.append(v.min())
            hi.append(v.max())
        ax.plot(es, mu, ls, marker="o", ms=3, label=f"{'LR' if model == 'lr' else 'MNB'} n={n}")
        ax.fill_between(es, lo, hi, alpha=0.08)
ax.set_xlabel("overall label-flip rate e (training labels)")
ax.set_ylabel("clean test accuracy")
ax.set_title("Accuracy vs noise (band = seed min-max)")
ax.legend(fontsize=7, ncol=2)

# 2. paired difference LR - NB vs e, zero line, crossover markers
ax = axes[1]
for n, c in a["cells"].items():
    e = np.array(c["e_grid"])
    dm = np.array(c["mean_d_LR_minus_NB"])
    ax.plot(e, dm, marker="o", ms=3, label=f"n={n}")
    if c["crossover_e"] is not None:
        ax.axvline(c["crossover_e"], lw=0.8, ls=":", color="grey")
        ax.plot([c["crossover_e"]], [0], "k*", ms=8)
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("overall label-flip rate e")
ax.set_ylabel("mean paired difference (LR - MNB)")
ax.set_title("Paired difference; stars = interpolated crossover")
ax.legend(fontsize=8)

# 3. Arm B (prior-only) vs asymmetric excess at n=4000
ax = axes[2]
labels, vals, errs = [], [], []
for key, name in [("asym_n4000_e0.1", "asym e=0.10"), ("prior_n4000_e0.1", "prior-only p=0.45"),
                  ("asym_n4000_e0.3", "asym e=0.30"), ("prior_n4000_e0.3", "prior-only p=0.35")]:
    src = a["excess"].get(key) or a["armB"].get(key)
    if src is None:
        continue
    labels.append(name)
    vals.append(src["mean"])
    lo, hi = src["ci95"]
    errs.append([src["mean"] - lo, hi - src["mean"]])
errs = np.array(errs).T
ax.bar(range(len(vals)), vals, yerr=errs, capsize=4, color=["#8aa", "#a88", "#8aa", "#a88"])
ax.set_xticks(range(len(vals)))
ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
ax.set_ylabel("NB-specific excess (NB drop - LR drop)")
ax.set_title("n=4000: asymmetric noise vs prior-only (95% bootstrap CI)")

fig.tight_layout()
out = os.path.join(RES, "figures_study.png")
fig.savefig(out, dpi=130)
print("wrote", out)
