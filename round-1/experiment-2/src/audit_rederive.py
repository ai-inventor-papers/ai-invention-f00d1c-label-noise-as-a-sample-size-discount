#!/usr/bin/env python3
"""Independent re-derivation of headline numbers, from the raw per-seed JSON only.

Different code path from analyze.py: pure-Python dicts (no pandas), its own bootstrap RNG (random.Random),
and its own sign-change logic. Placebo: random sign flips of the paired seed differences; a valid test
should give an interval covering zero in about 95% of placebo draws, and the claimed intervals should
not be reproduced by placebo.
"""
import glob
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "results", "raw")
OUT = os.path.join(HERE, "results", "audit_rederivation.json")

acc = {}      # (model, n_label, arm, e) -> {seed: test_acc}
for f in glob.glob(os.path.join(RAW, "seed*_n*.json")):
    d = json.load(open(f))
    for r in d["records"]:
        key = (r["model"], r["n_label"], r["arm"], round(float(r["e"]), 2))
        acc.setdefault(key, {})[r["seed"]] = r["test_acc"]

seeds = sorted(next(iter(acc.values())).keys())
S = len(seeds)
assert S == 20, S


def vec(model, n, arm, e):
    d = acc[(model, n, arm, round(e, 2))]
    return [d[s] for s in seeds]


def clean(model, n):
    return vec(model, n, "clean", 0.0)


def paired(a, b):
    return [x - y for x, y in zip(a, b)]


def boot_ci(vals, rng, B=10000):
    means = []
    for _ in range(B):
        samp = [vals[rng.randrange(S)] for _ in range(S)]
        means.append(sum(samp) / S)
    means.sort()
    return means[int(0.025 * B)], means[int(0.975 * B) - 1]


def mean(v):
    return sum(v) / len(v)


rng = random.Random(777)
results = {}

# H1: NB asymmetric-minus-symmetric drop at n=all, e=0.30
nb_clean = clean("NB", "all")
drop_nb_asym = paired(nb_clean, vec("NB", "all", "asymmetric", 0.30))
drop_nb_sym = paired(nb_clean, vec("NB", "all", "symmetric", 0.30))
h1 = paired(drop_nb_asym, drop_nb_sym)
results["H1_NB_asym_minus_sym_drop_all_e0.30"] = {"point": mean(h1), "ci95": boot_ci(h1, rng)}

# H2: NB-specific excess (difference in differences) at n=all, e=0.30
lr_clean = clean("LR", "all")
drop_lr_asym = paired(lr_clean, vec("LR", "all", "asymmetric", 0.30))
drop_lr_sym = paired(lr_clean, vec("LR", "all", "symmetric", 0.30))
did = [(a - b) - (c - d) for a, b, c, d in zip(drop_nb_asym, drop_lr_asym, drop_nb_sym, drop_lr_sym)]
results["H2_DiD_all_e0.30"] = {"point": mean(did), "ci95": boot_ci(did, rng)}

# H3: clean baselines at n=all
results["H3_clean_NB_all"] = {"point": mean(nb_clean)}
results["H3_clean_LR_all"] = {"point": mean(lr_clean)}

# H4: LR minus NB under asymmetric at e=0.05 and 0.10, n=all, sign-change interpolation
def lr_minus_nb(arm, e, n="all"):
    return paired(vec("LR", n, arm, e), vec("NB", n, arm, e))

grid = [0.0, 0.05, 0.10, 0.20, 0.30]
d_asym = [paired(clean("LR", "all"), clean("NB", "all"))] + [lr_minus_nb("asymmetric", e) for e in grid[1:]]
means = [mean(x) for x in d_asym]


def cross(vals_by_grid):
    """first sign change between consecutive grid points, linear interpolation"""
    for i in range(len(grid) - 1):
        a, b = vals_by_grid[i], vals_by_grid[i + 1]
        if a == 0:
            return grid[i]
        if (a < 0) != (b < 0):
            return grid[i] - a * (grid[i + 1] - grid[i]) / (b - a)
    return None


results["H4_asym_all_mean_LR_minus_NB_by_grid"] = {str(g): m for g, m in zip(grid, means)}
results["H4_asym_all_crossover_point"] = cross(means)
boots = []
for _ in range(2000):
    idx = [rng.randrange(S) for _ in range(S)]
    bm = [sum(x[i] for i in idx) / S for x in d_asym]
    c = cross(bm)
    if c is not None:
        boots.append(c)
boots.sort()
results["H4_asym_all_crossover_ci95_(2000 boots)"] = [boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]]

# PLACEBO: random sign flips of the paired per-seed differences (true mean 0 under the null).
def sign_flip_placebo(vals, trials=400):
    cover = 0
    excl = 0
    for _ in range(trials):
        flipped = [v if rng.random() < 0.5 else -v for v in vals]
        lo, hi = boot_ci(flipped, rng, B=1000)
        if lo <= 0 <= hi:
            cover += 1
        else:
            excl += 1
    return {"trials": trials, "ci_covers_zero": cover, "ci_excludes_zero": excl,
            "share_excluding_zero": excl / trials}

results["PLACEBO_H1_sign_flip"] = sign_flip_placebo(h1)
results["PLACEBO_H2_sign_flip"] = sign_flip_placebo(did)

# PLACEBO for the point estimate: shuffled arm labels across seeds (permute seed order in one arm)
shuffled = vec("NB", "all", "asymmetric", 0.30)
rng.shuffle(shuffled)
placebo_drop = paired(nb_clean, shuffled)
results["PLACEBO_permuted_seed_drop_mean"] = mean(placebo_drop)

with open(OUT, "w") as f:
    json.dump(results, f, indent=1)
print(json.dumps(results, indent=1))
