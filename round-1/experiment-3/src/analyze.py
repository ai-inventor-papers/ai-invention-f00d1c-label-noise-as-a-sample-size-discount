"""Regenerates every table and figure from results/raw_results.csv.

Run: uv run --with numpy --with pandas --with matplotlib python analyze.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
N_BOOT = 10000
RNG = np.random.default_rng(2024)

# one house style for every figure in this artifact
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "legend.fontsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
})
COLORS = {"LR": "#1b6ca8", "NB": "#b5523b", "EM-NB": "#2e8b57", "EM-NB-oracle-e": "#7a5195"}
MODEL_LABEL = {"LR": "LR (L2)", "NB": "NB (uncorrected)", "EM-NB": "EM-NB (e estimated, e0=0.1)",
               "EM-NB-oracle-e": "EM-NB (oracle e)"}

raw = pd.read_csv(os.path.join(RES, "raw_results.csv"))
raw["n"] = raw["n"].astype(int)
E_GRID = sorted(raw["e_true"].unique())
N_LIST = sorted(raw["n"].unique())
SEEDS = sorted(raw["seed"].unique())
n_seeds = len(SEEDS)

acc = raw.pivot_table(index=["seed", "n", "e_true"], columns="model", values="test_acc")
ehat = raw[raw.model == "EM-NB"].set_index(["seed", "n", "e_true"])[["e_hat", "e_realised", "em_iters", "em_converged"]]


def boot_ci(v):
    v = np.asarray(v, dtype=float)
    idx = RNG.integers(0, len(v), size=(N_BOOT, len(v)))
    means = v[idx].mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


# ---------------------------------------------------------- paired diffs ---
PAIRS = [("LR", "NB"), ("LR", "EM-NB"), ("EM-NB", "NB"), ("EM-NB-oracle-e", "NB"),
         ("EM-NB-oracle-e", "LR"), ("EM-NB-e0=0.05", "EM-NB"), ("EM-NB-e0=0.25", "EM-NB")]
rows = []
for n in N_LIST:
    for e in E_GRID:
        sub = acc.xs((slice(None), n, e), level=("seed", "n", "e_true"))
        for a, b in PAIRS:
            if a not in sub or b not in sub:
                continue
            d = (sub[a] - sub[b]).to_numpy()
            lo, hi = boot_ci(d)
            rows.append(dict(n=n, e_true=e, contrast=f"{a} minus {b}", mean_diff=d.mean(),
                             ci_low=lo, ci_high=hi, n_seeds=len(d),
                             frac_seeds_positive=(d > 0).mean()))
pd_df = pd.DataFrame(rows)
pd_df.to_csv(os.path.join(RES, "paired_differences.csv"), index=False)

# clean-label means and raw accuracies
mean_acc = raw.groupby(["model", "n", "e_true"])["test_acc"].agg(["mean", "std", "count"]).reset_index()
ci_rows = []
for (m, n, e), g in raw.groupby(["model", "n", "e_true"]):
    lo, hi = boot_ci(g["test_acc"].to_numpy())
    ci_rows.append(dict(model=m, n=n, e_true=e, mean_acc=g["test_acc"].mean(),
                        ci_low=lo, ci_high=hi, n_seeds=len(g)))
acc_ci = pd.DataFrame(ci_rows)
acc_ci.to_csv(os.path.join(RES, "accuracy_by_cell.csv"), index=False)


# ------------------------------------------------------- sign change -----
def sign_change_e(diffs_by_e):
    """diffs_by_e: array (len(E_GRID),) of mean paired differences. Returns interpolated e where the
    mean changes sign from positive to negative (first crossing), or NaN."""
    es = np.asarray(E_GRID)
    d = np.asarray(diffs_by_e)
    for i in range(len(d) - 1):
        if d[i] > 0 and d[i + 1] <= 0:
            t = d[i] / (d[i] - d[i + 1])
            return es[i] + t * (es[i + 1] - es[i])
    return np.nan


sc_rows = []
for n in N_LIST:
    for a, b in [("LR", "NB"), ("LR", "EM-NB")]:
        per_seed = {}
        means = []
        for e in E_GRID:
            sub = acc.xs((slice(None), n, e), level=("seed", "n", "e_true"))
            means.append((sub[a] - sub[b]).mean())
        point = sign_change_e(means)
        boots = []
        for _ in range(N_BOOT // 10):   # 1000 seed resamples for the interpolation CI
            seeds_b = RNG.integers(0, n_seeds, size=n_seeds)
            mb = []
            for e in E_GRID:
                sub = acc.xs((slice(None), n, e), level=("seed", "n", "e_true"))
                dd = (sub[a] - sub[b]).to_numpy()
                mb.append(dd[seeds_b].mean())
            boots.append(sign_change_e(mb))
        boots = np.asarray(boots, dtype=float)
        valid = boots[~np.isnan(boots)]
        lo, hi = (np.percentile(valid, [2.5, 97.5]) if len(valid) > 20 else (np.nan, np.nan))
        sc_rows.append(dict(n=n, pair=f"{a} minus {b}", sign_change_e=point,
                            ci_low=lo, ci_high=hi, frac_boot_with_crossing=len(valid) / len(boots),
                            mean_diff_by_e=";".join(f"{x:.4f}" for x in means)))
sc_df = pd.DataFrame(sc_rows)
sc_df.to_csv(os.path.join(RES, "sign_change.csv"), index=False)

# ------------------------------------------------- estimator quality -----
eq_rows = []
for n in N_LIST:
    for e in E_GRID:
        g = ehat.xs((slice(None), n, e), level=("seed", "n", "e_true"))
        spread = raw[(raw.n == n) & (raw.e_true == e) & raw.model.str.startswith("EM-NB")]
        eq_rows.append(dict(n=n, e_true=e, e_realised_mean=g["e_realised"].mean(),
                            e_hat_mean=g["e_hat"].mean(), e_hat_sd=g["e_hat"].std(),
                            frac_at_lower_clip=(g["e_hat"] <= 0.0011).mean(),
                            em_converged_frac=g["em_converged"].astype(float).mean(),
                            em_iters_median=g["em_iters"].median()))
eq_df = pd.DataFrame(eq_rows)
eq_df.to_csv(os.path.join(RES, "estimator_quality.csv"), index=False)

# restart spread (e0 = 0.05, 0.1, 0.25) per draw
rs = raw[raw.model.isin(["EM-NB", "EM-NB-e0=0.05", "EM-NB-e0=0.25"])].pivot_table(
    index=["seed", "n", "e_true"], columns="model", values="e_hat")
rs["spread"] = rs.max(axis=1) - rs.min(axis=1)
restart_summary = rs.groupby(["n", "e_true"])["spread"].agg(["mean", "max"]).reset_index()
restart_summary.to_csv(os.path.join(RES, "restart_spread.csv"), index=False)

# ------------------------------------------------------------ figures ----
# 1. accuracy vs raw n, one panel per e
fig, axes = plt.subplots(2, 4, figsize=(10, 5), sharey=True)
for ax, e in zip(axes.ravel(), E_GRID):
    for m in ["LR", "NB", "EM-NB", "EM-NB-oracle-e"]:
        g = acc_ci[(acc_ci.model == m) & (acc_ci.e_true == e)].sort_values("n")
        ax.errorbar(g.n, g.mean_acc, yerr=[g.mean_acc - g.ci_low, g.ci_high - g.mean_acc],
                    marker="o", ms=3, lw=1.2, capsize=2, color=COLORS[m], label=MODEL_LABEL[m])
    ax.set_xscale("log")
    ax.set_title(f"noise e = {e:.2f}")
    ax.set_xlabel("training items n (log)")
axes.ravel()[-1].axis("off")
axes[0, 0].set_ylabel("clean test accuracy")
axes[1, 0].set_ylabel("clean test accuracy")
h, l = axes.ravel()[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower right", bbox_to_anchor=(0.98, 0.12), frameon=False)
fig.suptitle("Clean test accuracy against training size, by label-noise rate (mean, 95% bootstrap CI over seeds)")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "accuracy_vs_n_by_noise.png"))
plt.close(fig)

# 2. collapse test: accuracy vs n(1-2e)^2
fig, ax = plt.subplots(figsize=(6, 4))
for m in ["LR", "NB", "EM-NB", "EM-NB-oracle-e"]:
    g = acc_ci[acc_ci.model == m].copy()
    g["neff"] = g.n * (1 - 2 * g.e_true) ** 2
    g = g[g.neff > 0]
    ax.scatter(g.neff, g.mean_acc, s=14, color=COLORS[m], label=MODEL_LABEL[m], alpha=0.85)
ax.set_xscale("log")
ax.set_xlabel("effective size n(1-2e)^2 (log)")
ax.set_ylabel("clean test accuracy (cell mean)")
ax.set_title("Collapse test: do noisy cells fall on one curve in n(1-2e)^2?")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "accuracy_vs_effective_n.png"))
plt.close(fig)

# 3. estimated vs realised e
fig, ax = plt.subplots(figsize=(5, 4.5))
for n, c in zip(N_LIST, ["#9ecae1", "#4292c6", "#2171b5", "#08306b"]):
    g = eq_df[eq_df.n == n]
    ax.errorbar(g.e_realised_mean, g.e_hat_mean, yerr=g.e_hat_sd, marker="o", ms=3, lw=1,
                capsize=2, color=c, label=f"n = {n}")
lim = [0, 0.4]
ax.plot(lim, lim, color="black", lw=0.8, ls="--", label="identity")
ax.set_xlabel("realised flip rate e")
ax.set_ylabel("EM estimate e_hat (e0 = 0.1)")
ax.set_title("EM estimate of the noise rate against the realised rate")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "e_hat_vs_e_realised.png"))
plt.close(fig)

# 4. EM convergence counts
fig, ax = plt.subplots(figsize=(6, 3.5))
conv = raw[raw.model == "EM-NB"].groupby("n")["em_converged"].agg(["sum", "count"]).reset_index()
ax.bar(conv.n.astype(str), conv["sum"] / conv["count"], color="#2e8b57")
ax.set_ylim(0, 1.05)
ax.set_ylabel("fraction of EM runs converged")
ax.set_xlabel("training items n")
ax.set_title("EM convergence (tolerance 1e-6, cap 50 iterations)")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "em_convergence.png"))
plt.close(fig)

# -------------------------------------------------------- summary.md ----
def md(df):
    return df.to_markdown(index=False, floatfmt=".4f")


main_rows = []
for n in N_LIST:
    for e in E_GRID:
        r = {"n": n, "e": e}
        for m in ["LR", "NB", "EM-NB", "EM-NB-oracle-e"]:
            g = acc_ci[(acc_ci.model == m) & (acc_ci.n == n) & (acc_ci.e_true == e)]
            r[m] = f"{g.mean_acc.iloc[0]:.4f} [{g.ci_low.iloc[0]:.4f}, {g.ci_high.iloc[0]:.4f}]"
        main_rows.append(r)
main_df = pd.DataFrame(main_rows)

key_pd = pd_df[pd_df.contrast.isin(["LR minus NB", "LR minus EM-NB", "EM-NB minus NB",
                                    "EM-NB-oracle-e minus NB"])].copy()
key_pd["diff [95% CI]"] = key_pd.apply(
    lambda r: f"{r.mean_diff:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]", axis=1)
key_pd = key_pd[["n", "e_true", "contrast", "diff [95% CI]"]]

pivot_pd = key_pd.pivot_table(index=["n", "e_true"], columns="contrast", values="diff [95% CI]",
                              aggfunc="first").reset_index()

ehat_tbl = eq_df.copy()
for c in ["e_realised_mean", "e_hat_mean", "e_hat_sd"]:
    ehat_tbl[c] = ehat_tbl[c].round(4)
rs_tbl = restart_summary.round(4)
sc_tbl = sc_df.copy()
sc_tbl = sc_tbl[["n", "pair", "sign_change_e", "ci_low", "ci_high", "frac_boot_with_crossing"]]

n_runs = len(raw)
nonmono = 0
selftest_path = os.path.join(RES, "selftest.json")
selftest_txt = open(selftest_path).read() if os.path.exists(selftest_path) else "(not run)"
hash_txt = open(os.path.join(RES, "test_label_hash.txt")).read()

summary = f"""# Results summary: label noise, NB and LR on sentence polarity

Generated by analyze.py from results/raw_results.csv ({n_runs} rows, {n_seeds} seeds,
sizes {N_LIST}, noise grid {E_GRID}). All accuracies are clean-label test accuracy on a fixed,
never-noised test set (n_test = 2133). Brackets are 95% bootstrap CIs over seeds (10,000 resamples).

## Integrity checks
- Synthetic EM check (`results/selftest.json`):
```
{selftest_txt}
```
- Test-label hash (`results/test_label_hash.txt`):
```
{hash_txt}```

## Main table: clean test accuracy by model, size and noise
{md(main_df)}

## Paired differences (mean over seeds, bootstrap 95% CI)
{md(pivot_pd)}

## Sign-change noise rate (LR minus NB, LR minus EM-NB)
Linear interpolation of the first +-to-- crossing of the mean paired difference on the noise grid.
{md(sc_tbl)}

## Estimator quality (EM-NB, primary e0 = 0.1)
{md(ehat_tbl)}

## EM restart spread (max minus min of e_hat across e0 in 0.05, 0.1, 0.25)
{md(rs_tbl)}

## Departures from the brief
See README.md, section "Departures from the plan", for each departure and its cost.
"""
with open(os.path.join(RES, "summary.md"), "w") as f:
    f.write(summary)
print("wrote", os.path.join(RES, "summary.md"))
