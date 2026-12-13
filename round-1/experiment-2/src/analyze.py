#!/usr/bin/env python3
"""Aggregate the per-(seed, n) raw records written by method.py.

Writes:
  results/method_out.json   per-run-cell records in the exp_gen_sol_out schema
  results/tables.md         means, SDs, paired differences with bootstrap CIs, sign-change crossovers
  results/flip_rates.csv    realised flip rates and prior shift for every training draw
  results/analysis.json     every summary number used in the write-up, with its bootstrap interval
  figures/*.json            chart specs for aii-data-fig-gen (rendered by chart_gen.py)

Bootstrap: resample seeds with replacement, 10,000 resamples, percentile 95% interval of the mean.
The same seed resample is used for every cell of a comparison, so paired differences stay paired.
"""
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "results", "raw")
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

NLAB = ["250", "1000", "4000", "all"]
NX = {"250": 250, "1000": 1000, "4000": 4000, "all": 8529}
ARMS = ["symmetric", "asymmetric", "mirror_asymmetric"]
E_GRID = [0.05, 0.10, 0.20, 0.30]
E_ALL = [0.0] + E_GRID          # e = 0 is the clean baseline (arm 'clean')
B = 10000
RNG = np.random.default_rng(20260101)

# -------------------------------------------------------------- load
recs = []
for f in sorted(glob.glob(os.path.join(RAW, "seed*_n*.json"))):
    with open(f) as fh:
        d = json.load(fh)
    recs.extend(d["records"])
df = pd.DataFrame(recs)
meta = json.load(open(os.path.join(RAW, "run_meta.json")))
SEEDS = sorted(df["seed"].unique().tolist())
S = len(SEEDS)
assert S == meta["seeds"], f"found {S} seeds, expected {meta['seeds']}"
expected_cells = len(SEEDS) * len(NLAB) * (1 + len(ARMS) * len(E_GRID)) * 3
assert len(df) == expected_cells, f"records {len(df)} != expected {expected_cells}"

# accuracy arrays aligned over seeds: acc[(model, n, arm, e)] -> np.array(S)
def arr(model, n, arm, e, col="test_acc"):
    sub = df[(df.model == model) & (df.n_label == n) & (df.arm == arm) & (np.isclose(df.e, e))]
    sub = sub.set_index("seed").loc[SEEDS]
    return sub[col].to_numpy(dtype=float)

def ci_of_mean(vals):
    """Percentile 95% CI of the mean, resampling seeds (returns lo, hi, bootstrap_array)."""
    idx = RNG.integers(0, len(vals), size=(B, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)

def summ(vals):
    lo, hi = ci_of_mean(vals)
    return {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)), "ci95": [lo, hi], "n_seeds": int(len(vals))}

analysis = {"n_seeds": S, "bootstrap_resamples": B, "seeds": SEEDS}

# -------------------------------------------------------------- 1. cell summaries (accuracy)
cell_rows = []
acc_cell = {}
for model in ["LR", "NB", "NB_noprior"]:
    for n in NLAB:
        clean = arr(model, n, "clean", 0.0)
        acc_cell[(model, n, "clean", 0.0)] = clean
        cell_rows.append({"model": model, "n": n, "arm": "clean", "e": 0.0, **summ(clean)})
        for arm in ARMS:
            for e in E_GRID:
                v = arr(model, n, arm, e)
                acc_cell[(model, n, arm, e)] = v
                cell_rows.append({"model": model, "n": n, "arm": arm, "e": e, **summ(v)})
analysis["accuracy_cells"] = cell_rows

# -------------------------------------------------------------- 2. drops from the clean baseline (paired by seed)
drop_rows = []
drop = {}
for model in ["LR", "NB", "NB_noprior"]:
    for n in NLAB:
        for arm in ARMS:
            for e in E_GRID:
                d = acc_cell[(model, n, "clean", 0.0)] - acc_cell[(model, n, arm, e)]
                drop[(model, n, arm, e)] = d
                drop_rows.append({"model": model, "n": n, "arm": arm, "e": e, **summ(d)})
analysis["drop_from_clean"] = drop_rows

# -------------------------------------------------------------- 3. paired LR minus NB accuracy differences
diff_rows = []
diff = {}   # (arm, n, e) -> seed-vector LR - NB   (e=0 uses the clean arm)
for n in NLAB:
    v0 = acc_cell[("LR", n, "clean", 0.0)] - acc_cell[("NB", n, "clean", 0.0)]
    diff[("clean", n, 0.0)] = v0
    diff_rows.append({"arm": "clean", "n": n, "e": 0.0, **summ(v0)})
    for arm in ARMS:
        for e in E_GRID:
            v = acc_cell[("LR", n, arm, e)] - acc_cell[("NB", n, arm, e)]
            diff[(arm, n, e)] = v
            diff_rows.append({"arm": arm, "n": n, "e": e, **summ(v)})
analysis["paired_LR_minus_NB"] = diff_rows

# -------------------------------------------------------------- 4. asymmetric-minus-symmetric drop difference, per model
asym_sym_rows = []
for model in ["LR", "NB"]:
    for n in NLAB:
        for e in E_GRID:
            v = drop[(model, n, "asymmetric", e)] - drop[(model, n, "symmetric", e)]
            asym_sym_rows.append({"model": model, "n": n, "e": e, **summ(v)})
analysis["asym_minus_sym_drop"] = asym_sym_rows

# -------------------------------------------------------------- 5. NB-minus-LR drop difference per arm, and the
#     difference-in-differences: [NB drop - LR drop] under asymmetric minus under symmetric
nb_lr_rows = []
did_rows = []
for n in NLAB:
    for e in E_GRID:
        for arm in ARMS:
            v = drop[("NB", n, arm, e)] - drop[("LR", n, arm, e)]
            nb_lr_rows.append({"arm": arm, "n": n, "e": e, **summ(v)})
        dv = (drop[("NB", n, "asymmetric", e)] - drop[("LR", n, "asymmetric", e)]) - \
             (drop[("NB", n, "symmetric", e)] - drop[("LR", n, "symmetric", e)])
        did_rows.append({"n": n, "e": e, **summ(dv)})
analysis["nb_minus_lr_drop_by_arm"] = nb_lr_rows
analysis["did_asym_vs_sym_NB_excess"] = did_rows

# -------------------------------------------------------------- 6. prior shift diagnostics
prior_rows = []
flip_df = df[df.model == "LR"][["seed", "n_label", "arm", "e", "n_train", "flip_overall", "flip_pos_to_neg",
                                 "flip_neg_to_pos", "n_flipped", "train_label_pos_frac_noisy"]].copy()
flip_df.to_csv(os.path.join(RES, "flip_rates.csv"), index=False, float_format="%.5f")
for model in ["LR", "NB", "NB_noprior"]:
    for n in NLAB:
        for arm in ARMS:
            for e in E_GRID:
                sub = df[(df.model == model) & (df.n_label == n) & (df.arm == arm) & (np.isclose(df.e, e))]
                pp = sub.set_index("seed").loc[SEEDS]["pred_pos_rate"].to_numpy(float)
                prior_rows.append({"model": model, "n": n, "arm": arm, "e": e,
                                   "pred_pos_rate_mean": float(pp.mean()),
                                   "pred_pos_rate_sd": float(pp.std(ddof=1)),
                                   "noisy_pos_frac_mean": float(sub.set_index("seed").loc[SEEDS]["train_label_pos_frac_noisy"].mean()),
                                   "majority_floor_acc_mean": float(sub.set_index("seed").loc[SEEDS]["majority_floor_acc"].mean())})
analysis["prior_shift"] = prior_rows
# the realised flip rates, summarised over all draws
fr = []
for arm in ARMS:
    for e in E_GRID:
        sub = flip_df[(flip_df.arm == arm) & np.isclose(flip_df.e, e)]
        fr.append({"arm": arm, "e": e,
                   "overall_mean": float(sub.flip_overall.mean()), "overall_min": float(sub.flip_overall.min()),
                   "overall_max": float(sub.flip_overall.max()),
                   "pos_to_neg_mean": float(sub.flip_pos_to_neg.mean()), "neg_to_pos_mean": float(sub.flip_neg_to_pos.mean())})
analysis["realised_flip_rates"] = fr

# -------------------------------------------------------------- 7. sign change of LR minus NB along the noise grid
# grid: clean (e=0) then the four noise levels; first sign change is located by linear interpolation.
GRID = [0.0] + E_GRID
xs_sign = []
for arm in ARMS:
    for n in NLAB:
        D = [diff[("clean", n, 0.0)]] + [diff[(arm, n, e)] for e in E_GRID]  # list of seed-vectors
        Dm = np.array([x.mean() for x in D])
        # bootstrap seed resamples (same for every grid point)
        idx = RNG.integers(0, S, size=(B, S))
        Db = np.stack([x[idx].mean(axis=1) for x in D], axis=1)      # B x len(GRID)

        def first_cross(vec):
            for i in range(len(vec) - 1):
                if vec[i] == 0:
                    return GRID[i]
                if np.sign(vec[i]) != np.sign(vec[i + 1]):
                    return GRID[i] - vec[i] * (GRID[i + 1] - GRID[i]) / (vec[i + 1] - vec[i])
            return None

        point = first_cross(Dm)
        # which grid interval the crossing lies in
        interval = None
        for i in range(len(Dm) - 1):
            if np.sign(Dm[i]) != np.sign(Dm[i + 1]) or Dm[i] == 0:
                interval = [GRID[i], GRID[i + 1]]
                break
        boot = np.array([first_cross(row) if first_cross(row) is not None else np.nan for row in Db])
        valid = boot[~np.isnan(boot)]
        ci = [float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))] if valid.size > 20 else None
        xs_sign.append({
            "arm": arm, "n": n,
            "mean_diff_by_grid_e": {str(GRID[i]): float(Dm[i]) for i in range(len(GRID))},
            "first_crossing_e": (None if point is None else float(point)),
            "crossing_interval": interval,
            "grid_width": (None if interval is None else float(interval[1] - interval[0])),
            "bootstrap_crossing_ci95": ci,
            "bootstrap_share_with_crossing": float(valid.size / B),
            "note": "none in grid" if point is None else "linear interpolation between bracketing grid points",
        })
analysis["sign_change_crossover"] = xs_sign

# -------------------------------------------------------------- 8. method_out.json (exp_gen_sol_out schema)
examples = []
for seed in SEEDS:
    for n in NLAB:
        for arm in ["clean"] + ARMS:
            for e in ([0.0] if arm == "clean" else E_GRID):
                sub = df[(df.seed == seed) & (df.n_label == n) & (df.arm == arm) & np.isclose(df.e, e)]
                if len(sub) != 3:
                    continue
                byname = {r["model"]: r for _, r in sub.iterrows()}
                lr, nb, nbnp = byname["LR"], byname["NB"], byname["NB_noprior"]
                examples.append({
                    "input": (f"Rotten Tomatoes sentence polarity; training draw n={lr['n_train']} "
                              f"(stratified 50/50 unless n=all); label noise arm={arm}, e={e:.2f}; "
                              f"seed={seed}; models: TF-IDF(1-2 grams) with LR (C tuned), NB (alpha tuned), "
                              f"NB fit_prior=False diagnostic; test accuracy on clean labels (2,133 items)."),
                    "output": (f"LR test accuracy {lr['test_acc']:.4f}; NB {nb['test_acc']:.4f}; "
                               f"NB_noprior {nbnp['test_acc']:.4f}"),
                    "predict_LR": f"{lr['test_acc']:.4f}",
                    "predict_NB": f"{nb['test_acc']:.4f}",
                    "predict_NB_noprior": f"{nbnp['test_acc']:.4f}",
                    "metadata_seed": int(seed),
                    "metadata_n": n,
                    "metadata_arm": arm,
                    "metadata_e": float(e),
                    "metadata_flip_overall": float(lr["flip_overall"]),
                    "metadata_flip_pos_to_neg": float(lr["flip_pos_to_neg"]) if lr["flip_pos_to_neg"] == lr["flip_pos_to_neg"] else None,
                    "metadata_flip_neg_to_pos": float(lr["flip_neg_to_pos"]) if lr["flip_neg_to_pos"] == lr["flip_neg_to_pos"] else None,
                    "metadata_noisy_pos_frac": float(lr["train_label_pos_frac_noisy"]),
                    "metadata_LR_C": float(lr["best_value"]),
                    "metadata_NB_alpha": float(nb["best_value"]),
                    "metadata_NB_noprior_alpha": float(nbnp["best_value"]),
                    "metadata_LR_pred_pos_rate": float(lr["pred_pos_rate"]),
                    "metadata_NB_pred_pos_rate": float(nb["pred_pos_rate"]),
                    "metadata_NB_noprior_pred_pos_rate": float(nbnp["pred_pos_rate"]),
                    "metadata_majority_floor_acc": float(lr["majority_floor_acc"]),
                    "metadata_vocab_size": int(lr["vocab_size"]),
                })
method_out = {
    "metadata": {
        "method_name": "Label noise vs. naive Bayes and logistic regression (TF-IDF 1-2 grams)",
        "description": ("One example per (seed, training size, noise arm, noise level). Accuracy is measured on a "
                        "fixed clean 20% test split; full per-model records and realised flip rates are in each example."),
        "parameters": {"C_GRID": meta["C_GRID"], "ALPHA_GRID": meta["ALPHA_GRID"], "inner_folds": meta["inner_folds"],
                       "n_list": meta["n_list"], "e_list": meta["e_list"], "arms": meta["arms"],
                       "seeds": S, "test_label_sha256": meta["test_label_sha256"], "bootstrap_resamples": B},
    },
    "datasets": [{"dataset": "rotten_tomatoes", "examples": examples}],
}
with open(os.path.join(RES, "method_out.json"), "w") as f:
    json.dump(method_out, f, indent=1)

# full / mini / preview variants at the workspace root, following the aii-json rules:
# full = every example; mini = first 3 examples; preview = mini with every string cut to 200 characters
import copy
ROOT = HERE
EXPECTED_EXAMPLES = len(SEEDS) * len(NLAB) * (1 + len(ARMS) * len(E_GRID))
assert len(examples) == EXPECTED_EXAMPLES, f"examples {len(examples)} != {EXPECTED_EXAMPLES}"
full = copy.deepcopy(method_out)
with open(os.path.join(ROOT, "full_method_out.json"), "w") as f:
    json.dump(full, f, indent=1)
mini = copy.deepcopy(method_out)
for ds in mini["datasets"]:
    ds["examples"] = ds["examples"][:3]
with open(os.path.join(ROOT, "mini_method_out.json"), "w") as f:
    json.dump(mini, f, indent=1)


def _cut(o):
    if isinstance(o, str):
        return o[:200]
    if isinstance(o, list):
        return [_cut(x) for x in o]
    if isinstance(o, dict):
        return {k: _cut(v) for k, v in o.items()}
    return o


with open(os.path.join(ROOT, "preview_method_out.json"), "w") as f:
    json.dump(_cut(mini), f, indent=1)
with open(os.path.join(ROOT, "method_out.json"), "w") as f:
    json.dump(method_out, f, indent=1)
print(f"examples written: {len(examples)} (expected {EXPECTED_EXAMPLES})")

with open(os.path.join(RES, "analysis.json"), "w") as f:
    json.dump(analysis, f, indent=1, default=lambda o: None if (isinstance(o, float) and math.isnan(o)) else o)

# -------------------------------------------------------------- 9. tables.md
def fmt_ci(d):
    return f"{d['mean']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"

L = []
L.append("# Results tables\n")
L.append(f"Seeds per cell: {S}. Test set: 2,133 items with clean labels (balanced). Accuracy in proportion; "
         "means and SDs over seeds. Differences show the mean with a 95% percentile bootstrap CI from "
         f"{B} seed resamples. The n=all cell varies only the noise and fold seeds (the training pool is fixed).\n")

L.append("## 1. Test accuracy by model, training size, arm and noise level (mean ± SD over seeds)\n")
for n in NLAB:
    L.append(f"\n### n = {n}\n")
    L.append("| arm | e | LR | NB | NB (fit_prior=False) |")
    L.append("|---|---|---|---|---|")
    for arm in ["clean"] + ARMS:
        for e in ([0.0] if arm == "clean" else E_GRID):
            cells = []
            for model in ["LR", "NB", "NB_noprior"]:
                v = acc_cell[(model, n, arm, e)]
                cells.append(f"{v.mean():.4f} ± {v.std(ddof=1):.4f}")
            L.append(f"| {arm} | {e:.2f} | {cells[0]} | {cells[1]} | {cells[2]} |")

L.append("\n## 2. Drop from the clean baseline (clean minus noisy, paired by seed), with 95% CI\n")
L.append("| model | n | arm | e | drop (mean) | 95% CI |")
L.append("|---|---|---|---|---|---|")
for r in drop_rows:
    if r["model"] == "NB_noprior":
        continue
    L.append(f"| {r['model']} | {r['n']} | {r['arm']} | {r['e']:.2f} | {r['mean']:+.4f} | [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] |")

L.append("\n## 3. Paired LR minus NB accuracy difference (mean and 95% CI)\n")
L.append("| arm | n | e | LR − NB | 95% CI |")
L.append("|---|---|---|---|---|")
for r in diff_rows:
    L.append(f"| {r['arm']} | {r['n']} | {r['e']:.2f} | {r['mean']:+.4f} | [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] |")

L.append("\n## 4. Asymmetric minus symmetric drop, per model (positive = asymmetric hurts more)\n")
L.append("| model | n | e | asym − sym drop | 95% CI |")
L.append("|---|---|---|---|---|")
for r in asym_sym_rows:
    L.append(f"| {r['model']} | {r['n']} | {r['e']:.2f} | {r['mean']:+.4f} | [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] |")

L.append("\n## 5. NB-specific excess: (NB drop − LR drop) under asymmetric minus under symmetric\n")
L.append("| n | e | DiD | 95% CI |")
L.append("|---|---|---|---|")
for r in did_rows:
    L.append(f"| {r['n']} | {r['e']:.2f} | {r['mean']:+.4f} | [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] |")

L.append("\n## 6. Predicted-positive rate on the balanced test set (mean over seeds) and noisy positive fraction\n")
L.append("| arm | n | e | noisy train pos. fraction | LR pred-pos | NB pred-pos | NB (no prior) pred-pos |")
L.append("|---|---|---|---|---|---|---|")
for arm in ARMS:
    for n in NLAB:
        for e in E_GRID:
            row = {r["model"]: r for r in prior_rows if r["arm"] == arm and r["n"] == n and r["e"] == e}
            L.append(f"| {arm} | {n} | {e:.2f} | {row['LR']['noisy_pos_frac_mean']:.3f} | "
                     f"{row['LR']['pred_pos_rate_mean']:.3f} | {row['NB']['pred_pos_rate_mean']:.3f} | "
                     f"{row['NB_noprior']['pred_pos_rate_mean']:.3f} |")

L.append("\n## 7. Realised flip rates per draw (mean over all draws, min and max of the overall rate)\n")
L.append("| arm | e | overall mean | overall min | overall max | pos→neg mean | neg→pos mean |")
L.append("|---|---|---|---|---|---|---|")
for r in fr:
    L.append(f"| {r['arm']} | {r['e']:.2f} | {r['overall_mean']:.4f} | {r['overall_min']:.4f} | {r['overall_max']:.4f} | "
             f"{r['pos_to_neg_mean']:.4f} | {r['neg_to_pos_mean']:.4f} |")

L.append("\n## 8. Sign change of LR minus NB along the grid (clean, 0.05, 0.10, 0.20, 0.30)\n")
L.append("Crossover e* is located by linear interpolation between the two grid points that bracket the first sign change. "
         "The bootstrap interval uses the 10,000 seed resamples; it is the 2.5th to 97.5th percentile of e* over resamples that contain a crossing.\n")
L.append("| arm | n | mean LR−NB at e=0, 0.05, 0.10, 0.20, 0.30 | crossing e* | bracketing interval | bootstrap 95% of e* | share of resamples with crossing |")
L.append("|---|---|---|---|---|---|---|")
for r in xs_sign:
    m = r["mean_diff_by_grid_e"]
    vals = ", ".join(f"{m[k]:+.4f}" for k in ["0.0", "0.05", "0.1", "0.2", "0.3"])
    cross = "none in grid" if r["first_crossing_e"] is None else f"{r['first_crossing_e']:.4f}"
    ci = "n/a" if r["bootstrap_crossing_ci95"] is None else f"[{r['bootstrap_crossing_ci95'][0]:.4f}, {r['bootstrap_crossing_ci95'][1]:.4f}]"
    iv = "n/a" if r["crossing_interval"] is None else f"[{r['crossing_interval'][0]:.2f}, {r['crossing_interval'][1]:.2f}]"
    L.append(f"| {r['arm']} | {r['n']} | {vals} | {cross} | {iv} | {ci} | {r['bootstrap_share_with_crossing']:.3f} |")

with open(os.path.join(RES, "tables.md"), "w") as f:
    f.write("\n".join(L) + "\n")

# -------------------------------------------------------------- 10. figure specs for aii-data-fig-gen
XN = [NX[n] for n in NLAB]
def means(model, arm, e):
    return [float(acc_cell[(model, n, arm, e)].mean()) for n in NLAB]

fig1 = {
    "type": "line", "title": "Clean-label accuracy rises with training size",
    "xlabel": "Training items (n; all = 8,529 pool items)", "ylabel": "Test accuracy (clean labels)",
    "aspect": "16:9",
    "series": [
        {"label": "LR, clean", "x": XN, "values": means("LR", "clean", 0.0)},
        {"label": "NB, clean", "x": XN, "values": means("NB", "clean", 0.0)},
        {"label": "LR, asymmetric e=0.30", "x": XN, "values": means("LR", "asymmetric", 0.30)},
        {"label": "NB, asymmetric e=0.30", "x": XN, "values": means("NB", "asymmetric", 0.30)},
    ],
}
fig2 = {
    "type": "line", "title": "Symmetric noise: accuracy against effective size n(1-2e)^2",
    "xlabel": "Effective size n(1-2e)^2 (all = 8,529 at e=0)", "ylabel": "Test accuracy (clean labels)",
    "aspect": "16:9",
    "series": [],
}
for model in ["LR", "NB"]:
    pts = []
    for n in NLAB:
        for e in [0.0] + E_GRID:
            arm = "clean" if e == 0 else "symmetric"
            pts.append((NX[n] * (1 - 2 * e) ** 2, float(acc_cell[(model, n, arm, e)].mean())))
    pts.sort()
    fig2["series"].append({"label": f"{model}, symmetric (all n and e)", "x": [round(p[0], 1) for p in pts],
                           "values": [round(p[1], 4) for p in pts]})
fig3 = {
    "type": "line", "title": "Accuracy drop from clean baseline at n = 1000",
    "xlabel": "Noise level e (overall flip rate)", "ylabel": "Accuracy drop (points as proportion)",
    "aspect": "16:9", "series": [],
}
for model in ["LR", "NB"]:
    for arm in ARMS:
        fig3["series"].append({"label": f"{model}, {arm}", "x": E_GRID,
                               "values": [float(drop[(model, "1000", arm, e)].mean()) for e in E_GRID]})
fig4 = {
    "type": "line", "title": "Predicted-positive rate under asymmetric noise (n = 4000)",
    "xlabel": "Noise level e", "ylabel": "Predicted-positive rate on balanced test set",
    "aspect": "16:9", "series": [],
}
for model in ["LR", "NB", "NB_noprior"]:
    pr = {(r["arm"], r["e"]): r for r in prior_rows if r["model"] == model and r["n"] == "4000"}
    fig4["series"].append({"label": f"{model}, asymmetric", "x": E_GRID,
                           "values": [pr[("asymmetric", e)]["pred_pos_rate_mean"] for e in E_GRID]})
fig5 = {
    "type": "line", "title": "LR minus NB accuracy along the noise grid (n = all)",
    "xlabel": "Noise level e (clean point at e = 0)", "ylabel": "LR minus NB (accuracy)",
    "aspect": "16:9", "series": [],
}
for arm in ARMS:
    xs = [0.0] + E_GRID
    vals = [float(diff[("clean", "all", 0.0)].mean())] + [float(diff[(arm, "all", e)].mean()) for e in E_GRID]
    fig5["series"].append({"label": arm, "x": xs, "values": vals})
for name, spec in [("fig1_accuracy_vs_n", fig1), ("fig2_symmetric_effective_n", fig2),
                   ("fig3_drop_vs_e", fig3), ("fig4_predicted_positive_rate", fig4),
                   ("fig5_lr_minus_nb_vs_e", fig5)]:
    with open(os.path.join(FIG, name + ".json"), "w") as f:
        json.dump(spec, f, indent=1)

print(f"analysed {len(df)} records over {S} seeds; wrote tables, method_out.json, flip_rates.csv, analysis.json, figure specs")
