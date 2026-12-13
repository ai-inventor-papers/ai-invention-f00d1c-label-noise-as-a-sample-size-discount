#!/usr/bin/env python3
"""Independent re-derivation of headline numbers, through code paths different from analyze.py.

Differences from analyze.py:
  * aggregation with pandas pivot tables, not dict grouping;
  * crossovers located with a plain scan over sorted points, not the vectorised helper;
  * bootstrap with Python's random module and an explicit loop, not numpy fancy indexing;
  * subset and flip recipe re-implemented here (same rules), and draws refit with a
    sklearn Pipeline that fits TF-IDF inside the pipeline, not the shared vectoriser.
Placebo: the same bootstrap on per-seed randomly swapped LR/NB labels. It must NOT reach significance
for a cell whose real difference is significant.
Writes results/audit.json.
"""
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
NB_RESAMPLES = 10000


def load_draws():
    rows = [json.loads(line) for line in open(RES / "draws.jsonl") if line.strip()]
    return pd.DataFrame(rows)


def pivot_cell(df, arm, e, n):
    sub = df[(df.arm == arm) & (np.isclose(df.e, e)) & (df.n.astype(str) == str(n))]
    lr = sub[sub.model == "LR"].set_index("seed").sort_index()
    nb = sub[sub.model == "NB"].set_index("seed").sort_index()
    seeds = sorted(set(lr.index) & set(nb.index))
    return seeds, lr.loc[seeds], nb.loc[seeds]


def boot_mean_ci(values, rng, resamples=NB_RESAMPLES):
    """Percentile CI of the mean, resampling seeds in a plain Python loop."""
    vals = list(values)
    S = len(vals)
    means = []
    for _ in range(resamples):
        draw = [vals[rng.randrange(S)] for _ in range(S)]
        means.append(sum(draw) / S)
    means.sort()
    lo = means[int(0.025 * resamples)]
    hi = means[int(0.975 * resamples) - 1]
    return lo, hi


def scan_crossover(points, diffs):
    """Plain scan: first adjacent pair with opposite signs, linear interpolation."""
    for i in range(len(points) - 1):
        a, b = diffs[i], diffs[i + 1]
        if a * b < 0:
            return points[i] + a / (a - b) * (points[i + 1] - points[i])
    return None


def crossover_point_and_ci(df, arm, n, grid, rng, points):
    per_point_seeds = {}
    values = {}
    for e in points:
        cell_arm = "clean" if e == 0 else arm  # clean cells are stored under arm 'clean'
        seeds, lr, nb = pivot_cell(df, cell_arm, e, n)
        if not seeds:
            return None, None, None
        per_point_seeds[e] = seeds
        values[e] = (lr[f"test_acc_{grid}"].to_numpy(), nb["test_acc"].to_numpy())
    common = sorted(set.intersection(*[set(v) for v in per_point_seeds.values()]))
    S = len(common)
    D = {}
    for e in points:
        seeds = per_point_seeds[e]
        pos = [seeds.index(s) for s in common]
        lr_v, nb_v = values[e]
        D[e] = np.array(lr_v)[pos] - np.array(nb_v)[pos]
    pts = list(points)
    point = scan_crossover(pts, [D[e].mean() for e in pts])
    boot = []
    censored = 0
    for _ in range(NB_RESAMPLES):
        idx = [rng.randrange(S) for _ in range(S)]
        x = scan_crossover(pts, [D[e][idx].mean() for e in pts])
        if x is None or not (0.05 <= x <= 0.30):
            censored += 1
        else:
            boot.append(x)
    boot.sort()
    ci = (boot[int(0.025 * len(boot))], boot[int(0.975 * len(boot)) - 1]) if boot else (None, None)
    return point, ci, censored / NB_RESAMPLES


def placebo_mean_ci(d, rng):
    """Placebo: flip the sign of each seed's difference at random (swapping the two models)."""
    flipped = [x * (1 if rng.random() < 0.5 else -1) for x in d]
    return boot_mean_ci(flipped, rng, resamples=NB_RESAMPLES)


def refit_check(draws_row_lr, draws_row_nb, rng_seed_unused=None):
    """Re-create one draw from the rules and refit with a sklearn Pipeline."""
    import datasets
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import accuracy_score

    ds = datasets.load_dataset("cornell-movie-review-data/rotten_tomatoes")
    texts = np.array(sum([list(ds[s]["text"]) for s in ("train", "validation", "test")], []), dtype=object)
    y = np.array(sum([list(ds[s]["label"]) for s in ("train", "validation", "test")], []), dtype=int)
    all_idx = np.arange(len(y))
    tr_pool, te = train_test_split(all_idx, test_size=0.2, stratify=y, random_state=0)
    tr_pool, te = np.sort(tr_pool), np.sort(te)
    arm, e, n, seed = draws_row_lr["arm"], draws_row_lr["e"], draws_row_lr["n"], draws_row_lr["seed"]
    if str(n) == "all":
        tr = np.sort(tr_pool)
    else:
        r = np.random.default_rng(np.random.SeedSequence([seed, int(n)]))
        pos = tr_pool[y[tr_pool] == 1]
        neg = tr_pool[y[tr_pool] == 0]
        half = int(n) // 2
        tr = np.sort(np.concatenate([r.choice(pos, half, replace=False),
                                     r.choice(neg, int(n) - half, replace=False)]))
    yc = y[tr]
    if arm == "clean" or e == 0:
        p_pn = p_np = 0.0
    elif arm == "asym":
        p_pn, p_np = 1.5 * e, 0.5 * e
    else:
        p_pn, p_np = 0.5 * e, 1.5 * e
    n_code = 0 if str(n) == "all" else int(n)
    fr = np.random.default_rng(np.random.SeedSequence(
        [seed, n_code, {"clean": 0, "asym": 1, "mirror": 2}[arm], int(round(e * 1000))]))
    u = fr.random(len(yc))
    flip = np.where(yc == 1, u < p_pn, u < p_np)
    ytr = np.where(flip, 1 - yc, yc)
    lr = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=False),
                       LogisticRegression(C=float(draws_row_lr["C_new"]), penalty="l2",
                                          solver="lbfgs", max_iter=2000))
    lr.fit(texts[tr], ytr)
    acc_lr = accuracy_score(y[te], lr.predict(texts[te]))
    nb = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=False),
                       MultinomialNB(alpha=float(draws_row_nb["alpha"])))
    nb.fit(texts[tr], ytr)
    acc_nb = accuracy_score(y[te], nb.predict(texts[te]))
    return {"arm": arm, "e": e, "n": str(n), "seed": int(seed),
            "refit_acc_LR_new": float(acc_lr), "stored_acc_LR_new": float(draws_row_lr["test_acc_new"]),
            "refit_acc_NB": float(acc_nb), "stored_acc_NB": float(draws_row_nb["test_acc"]),
            "test_size": int(len(te))}


def main():
    df = load_draws()
    rng = random.Random(7)  # independent generator from analyze.py's numpy default_rng
    out = {"method": "independent re-derivation (pandas, plain-python bootstrap, refit)",
           "bootstrap_resamples": NB_RESAMPLES, "headline": {}, "placebo": {}, "refit": []}

    # H1: NB-specific cell asym e=0.30 n=all, d_new mean and CI
    seeds, lr, nb = pivot_cell(df, "asym", 0.30, "all")
    d = (lr["test_acc_new"] - nb["test_acc"]).to_numpy()
    lo, hi = boot_mean_ci(d, rng)
    out["headline"]["asym_e0.30_all_d_new"] = {"n_seeds": len(seeds), "mean": float(d.mean()), "ci95": [lo, hi]}
    plo, phi = placebo_mean_ci(d, rng)
    out["placebo"]["asym_e0.30_all_d_new_swap"] = {"ci95": [plo, phi],
                                                   "excludes_zero": bool(plo > 0 or phi < 0)}

    # H2: asym n=all crossovers, both grids
    pts = [0.0, 0.02, 0.04, 0.05, 0.06, 0.10, 0.20, 0.30]
    for grid in ("new", "old"):
        point, ci, cens = crossover_point_and_ci(df, "asym", "all", grid, rng, pts)
        out["headline"][f"asym_all_crossover_{grid}"] = {
            "point": point, "ci95": list(ci) if ci else None, "censored_fraction": cens}

    # H3: edge hit counts in cells
    eh = {}
    for arm, e, n in [("clean", 0.0, "all"), ("asym", 0.10, "all"), ("asym", 0.10, "1000")]:
        _, lr_c, _ = pivot_cell(df, arm, e, n)
        eh[f"{arm}|{e}|{n}"] = {"C_new_eq_100": int((lr_c["C_new"] == 100).sum()),
                                "C_old_eq_30": int((lr_c["C_old"] == 30).sum())}
    out["headline"]["edge_hits"] = eh

    # H4: mirror n=all e=0.20 d_new
    _, lr_m, nb_m = pivot_cell(df, "mirror", 0.20, "all")
    dm = (lr_m["test_acc_new"] - nb_m["test_acc"]).to_numpy()
    mlo, mhi = boot_mean_ci(dm, rng)
    out["headline"]["mirror_e0.20_all_d_new"] = {"mean": float(dm.mean()), "ci95": [mlo, mhi]}

    # Refit three stored draws through a sklearn Pipeline (TF-IDF inside the pipeline)
    picks = [("asym", 0.10, "all", 0), ("mirror", 0.20, "1000", 3), ("asym", 0.05, "4000", 5)]
    for arm, e, n, seed in picks:
        sub = df[(df.arm == arm) & (np.isclose(df.e, e)) & (df.n.astype(str) == n) & (df.seed == seed)]
        row_lr = sub[sub.model == "LR"].iloc[0].to_dict()
        row_nb = sub[sub.model == "NB"].iloc[0].to_dict()
        out["refit"].append(refit_check(row_lr, row_nb))

    with open(RES / "audit.json", "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
