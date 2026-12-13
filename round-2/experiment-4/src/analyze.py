#!/usr/bin/env python3
"""Analysis for the LR-vs-NB label-noise study with old (C<=30) and new (C<=100) LR grids.

Reads results/draws.jsonl and writes:
  results/cells.json, results/crossovers.json, results/summary_tables.md,
  figures/d_vs_e_old_vs_new.png, figures/edge_hits.png, figures/crossover_vs_n.png,
  full_method_out.json, mini_method_out.json, preview_method_out.json.

Definitions:
  d_old = LR_old - NB, d_new = LR_new - NB (test accuracy, paired per seed).
  Percentile bootstrap, 10,000 resamples of seed indices, the same indices for every
  statistic in a cell so that paired differences stay paired.
  Crossover: the first sign change of the mean d along the e points (0, then the noise
  grid and priority-2 points), located by linear interpolation between the two points.
  A crossover is valid if it lies in [0.05, 0.30]; otherwise the cell is flagged censored.
  Censored fraction = share of bootstrap resamples with no valid crossover.
  Move test: per resample, crossover_new - crossover_old where both are valid.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = HERE / "figures"
B = 10000
BOOT_SEED = 20260101
NOISE = [0.05, 0.10, 0.20, 0.30]
EXTRA = [0.02, 0.04, 0.06]
N_ORDER = ["250", "1000", "4000", "all"]
ARMS = ["asym", "mirror"]
VALID_LO, VALID_HI = 0.05, 0.30
LR_NEW_TOP = 100.0
LR_OLD_TOP = 30.0


def load_rows():
    rows = [json.loads(line) for line in open(RES / "draws.jsonl") if line.strip()]
    keys = [(r["arm"], float(r["e"]), str(r["n"]), int(r["seed"]), r["model"]) for r in rows]
    dup = len(keys) - len(set(keys))
    return rows, dup


def group(rows):
    cells = {}
    for r in rows:
        key = (r["arm"], float(r["e"]), str(r["n"]))
        cells.setdefault(key, {}).setdefault(int(r["seed"]), {})[r["model"]] = r
    return cells


def points_for(arm, n):
    pts = [0.0] + NOISE
    if arm == "asym" and n in ("4000", "all"):
        pts = [0.0] + sorted(EXTRA + NOISE)
    return pts


def first_crossover(es, D):
    """D: (B, P) array of mean differences at points es (ascending).
    Returns (B,) array of located crossovers, NaN where no sign change."""
    out = np.full(D.shape[0], np.nan)
    found = np.zeros(D.shape[0], dtype=bool)
    for i in range(len(es) - 1):
        a, b = D[:, i], D[:, i + 1]
        cross = (~found) & (a * b < 0)
        t = a / (a - b + 0.0)
        val = es[i] + t * (es[i + 1] - es[i])
        out[cross] = val[cross]
        found |= cross
    return out


def valid(x):
    return np.isfinite(x) & (x >= VALID_LO) & (x <= VALID_HI)


def ci(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return [None, None]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def cell_stats(c, rng_idx):
    seeds = sorted(s for s in c if "LR" in c[s] and "NB" in c[s])
    if not seeds:
        return None
    lr_old = np.array([c[s]["LR"]["test_acc_old"] for s in seeds])
    lr_new = np.array([c[s]["LR"]["test_acc_new"] for s in seeds])
    nb = np.array([c[s]["NB"]["test_acc"] for s in seeds])
    d_old, d_new = lr_old - nb, lr_new - nb
    S = len(seeds)
    idx = rng_idx(S)
    boot = lambda v: v[idx].mean(axis=1)  # noqa: E731
    chk = [c[s]["LR_check"] for s in seeds if "LR_check" in c[s]]
    out = {
        "n_seeds": S,
        "seeds": seeds,
        "acc_LR_old": float(lr_old.mean()), "acc_LR_new": float(lr_new.mean()),
        "acc_NB": float(nb.mean()),
        "d_old_mean": float(d_old.mean()), "d_old_ci": ci(boot(d_old)),
        "d_new_mean": float(d_new.mean()), "d_new_ci": ci(boot(d_new)),
        "grid_effect_mean": float((lr_new - lr_old).mean()),
        "grid_effect_ci": ci(boot(lr_new - lr_old)),
        "per_seed": {"LR_old": lr_old.tolist(), "LR_new": lr_new.tolist(), "NB": nb.tolist()},
        "C_old_hist": {str(k): int(v) for k, v in zip(*np.unique(
            [c[s]["LR"]["C_old"] for s in seeds], return_counts=True))},
        "C_new_hist": {str(k): int(v) for k, v in zip(*np.unique(
            [c[s]["LR"]["C_new"] for s in seeds], return_counts=True))},
        "alpha_hist": {str(k): int(v) for k, v in zip(*np.unique(
            [c[s]["NB"]["alpha"] for s in seeds], return_counts=True))},
        "edge_hits": {
            "LR_old_C30": int(sum(c[s]["LR"]["edge_old_top"] for s in seeds)),
            "LR_new_C100": int(sum(c[s]["LR"]["edge_new_top"] for s in seeds)),
            "LR_new_C0.01": int(sum(c[s]["LR"]["edge_new_bottom"] for s in seeds)),
            "NB_alpha_0.01": int(sum(c[s]["NB"]["edge_low"] for s in seeds)),
            "NB_alpha_3": int(sum(c[s]["NB"]["edge_high"] for s in seeds)),
        },
        "pred_pos_frac_LR_new": float(np.mean([c[s]["LR"]["pred_pos_frac_new"] for s in seeds])),
        "pred_pos_frac_NB": float(np.mean([c[s]["NB"]["pred_pos_frac"] for s in seeds])),
        "flip_pos_to_neg_realised": float(np.mean([c[s]["LR"]["flip_pos_to_neg"] for s in seeds])),
        "flip_neg_to_pos_realised": float(np.mean([c[s]["LR"]["flip_neg_to_pos"] for s in seeds])),
        "flip_overall_realised": float(np.mean([c[s]["LR"]["flip_overall"] for s in seeds])),
        "n_convergence_warnings_total": int(sum(c[s]["LR"]["n_convergence_warnings"] for s in seeds)),
    }
    if chk:
        cs = len(chk)
        C_chk = [r["C_check"] for r in chk]
        ac = np.array([r["test_acc_check"] for r in chk])
        out["check"] = {
            "n_draws": cs,
            "C_check_hist": {str(k): int(v) for k, v in zip(*np.unique(C_chk, return_counts=True))},
            "edge_C1000": int(sum(r["edge_check_top"] for r in chk)),
            "acc_check_mean": float(ac.mean()),
            "d_check_mean": float((ac - np.array([c[r["seed"]]["NB"]["test_acc"] for r in chk])).mean()),
        }
    return out


def crossover_table(cells, rng_idx):
    """Crossover location for each arm, n and grid (old, new), with bootstrap CIs."""
    res = {}
    for arm in ARMS:
        for n in N_ORDER:
            pts = points_for(arm, n)
            have = [(e, cells[(arm, e, n)]) for e in pts if (arm, e, n) in cells]
            have = [(e, st) for e, st in have if st is not None]
            if len(have) < 3:
                continue
            es = np.array([e for e, _ in have])
            # common seeds across points: use the seed set of each point, requiring equality
            seed_sets = [tuple(st["seeds"]) for _, st in have]
            if len(set(seed_sets)) != 1:
                # align on common seeds
                common = sorted(set.intersection(*[set(s) for s in seed_sets]))
            else:
                common = list(seed_sets[0])
            S = len(common)
            if S < 2:
                continue
            idx = rng_idx(S)
            for grid in ("old", "new"):
                D = np.zeros((len(es), S))
                for k, (e, st) in enumerate(have):
                    cell_seeds = st["seeds"]
                    pos = [cell_seeds.index(s) for s in common]
                    lr = np.array(st["per_seed"][f"LR_{grid}"])[pos]
                    nb = np.array(st["per_seed"]["NB"])[pos]
                    D[k] = lr - nb
                point = first_crossover(es, D.mean(axis=1)[None, :])[0]
                boot_D = D[:, idx].mean(axis=2).T  # (B, P)
                boot_x = first_crossover(es, boot_D)
                ok = valid(boot_x)
                pv = bool(np.isfinite(point) and VALID_LO <= point <= VALID_HI)
                gap = None
                if np.isfinite(point):
                    j = int(np.searchsorted(es, point)) - 1
                    j = min(max(j, 0), len(es) - 2)
                    gap = float(es[j + 1] - es[j])
                cr_ci = ci(boot_x[ok]) if ok.any() else [None, None]
                width = (cr_ci[1] - cr_ci[0]) if cr_ci[0] is not None else None
                res[(arm, n, grid)] = {
                    "arm": arm, "n": n, "grid": grid, "points": es.tolist(), "n_seeds": S,
                    "crossover_e": float(point) if pv else None,
                    "located_raw": float(point) if np.isfinite(point) else None,
                    "censored": not pv,
                    "censored_fraction_bootstrap": float(1 - ok.mean()),
                    "ci95": cr_ci,
                    "local_grid_gap": gap,
                    "unresolved": bool(pv and width is not None and gap is not None and width > gap),
                    "boot_values": boot_x[ok],
                }
    return res


def paired_move(cells, rng_idx):
    """Bootstrap distribution of crossover_new - crossover_old with shared resamples."""
    out = {}
    for arm in ARMS:
        for n in N_ORDER:
            pts = points_for(arm, n)
            have = [(e, cells[(arm, e, n)]) for e in pts if (arm, e, n) in cells]
            have = [(e, st) for e, st in have if st is not None]
            if len(have) < 3:
                continue
            es = np.array([e for e, _ in have])
            seed_sets = [set(st["seeds"]) for _, st in have]
            common = sorted(set.intersection(*seed_sets))
            S = len(common)
            if S < 2:
                continue
            idx = rng_idx(S)
            Ds = {}
            for grid in ("old", "new"):
                D = np.zeros((len(es), S))
                for k, (e, st) in enumerate(have):
                    pos = [st["seeds"].index(s) for s in common]
                    lr = np.array(st["per_seed"][f"LR_{grid}"])[pos]
                    nb = np.array(st["per_seed"]["NB"])[pos]
                    D[k] = lr - nb
                Ds[grid] = first_crossover(es, D[:, idx].mean(axis=2).T)
                Ds[grid + "_point"] = first_crossover(es, D.mean(axis=1)[None, :])[0]
            both = valid(Ds["old"]) & valid(Ds["new"])
            diff = Ds["new"][both] - Ds["old"][both]
            p_o, p_n = Ds["old_point"], Ds["new_point"]
            pt_ok = (VALID_LO <= p_o <= VALID_HI) and (VALID_LO <= p_n <= VALID_HI) \
                if np.isfinite(p_o) and np.isfinite(p_n) else False
            out[(arm, n)] = {
                "crossover_old": float(p_o) if np.isfinite(p_o) else None,
                "crossover_new": float(p_n) if np.isfinite(p_n) else None,
                "point_diff_new_minus_old": float(p_n - p_o) if pt_ok else None,
                "diff_ci95": ci(diff),
                "fraction_both_valid": float(both.mean()),
                "n_seeds": S,
            }
    return out


def main():
    rows, dup = load_rows()
    cells_raw = group(rows)
    rng = np.random.default_rng(BOOT_SEED)
    rng_idx = lambda S: rng.integers(0, S, size=(B, S))  # noqa: E731

    cells = {}
    for key, c in cells_raw.items():
        st = cell_stats(c, rng_idx)
        if st is not None:
            cells[key] = st
    cross = crossover_table(cells, rng_idx)
    move = paired_move(cells, rng_idx)

    # ---- sanity checks
    sanity = {"duplicate_rows": dup, "cells": len(cells)}
    short = {k: v["n_seeds"] for k, v in cells.items() if v["n_seeds"] < 20}
    sanity["cells_with_fewer_than_20_seeds"] = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in short.items()}
    accs = [r["test_acc_new"] for r in rows if r["model"] == "LR"] + \
           [r["test_acc"] for r in rows if r["model"] == "NB"]
    sanity["test_acc_min"] = float(min(accs))
    sanity["test_acc_max"] = float(max(accs))
    sanity["test_acc_in_0.5_0.9"] = bool(0.5 <= min(accs) and max(accs) <= 0.9)
    sanity["new_C_outside_grid"] = int(sum(1 for r in rows if r["model"] == "LR" and r["C_new"] not in (0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100)))
    sanity["old_C_above_30"] = int(sum(1 for r in rows if r["model"] == "LR" and r["C_old"] > 30))

    # ---- write results
    def clean_cell(k, v):
        d = {kk: vv for kk, vv in v.items()}
        return {"arm": k[0], "e": k[1], "n": k[2], **d}

    cells_out = [clean_cell(k, v) for k, v in sorted(cells.items(), key=lambda kv: (kv[0][0], N_ORDER.index(kv[0][2]) if kv[0][2] in N_ORDER else 9, kv[0][1]))]
    with open(RES / "cells.json", "w") as f:
        json.dump({"bootstrap": {"resamples": B, "seed": BOOT_SEED, "unit": "seed (joint over models)"},
                   "sanity": sanity, "cells": cells_out}, f, indent=1)

    cross_out = []
    for key, v in cross.items():
        vv = {kk: vv for kk, vv in v.items() if kk != "boot_values"}
        cross_out.append(vv)
    with open(RES / "crossovers.json", "w") as f:
        json.dump({"search_points_note": "first sign change of mean d along e points; valid in [0.05,0.30]",
                   "crossovers": cross_out,
                   "move_test_paired": {f"{a}|{n}": v for (a, n), v in move.items()}}, f, indent=1)

    write_tables(cells, cross, move, sanity)
    make_figures(cells, cross)
    print(json.dumps(sanity, indent=1))


def write_tables(cells, cross, move, sanity):
    L = ["## Cell table (mean test accuracy; d = LR - NB; 95% bootstrap CI over seeds)", "",
         "| arm | e | n | seeds | LR old | LR new | NB | d_old [CI] | d_new [CI] | edges: C=30 old / C=100 new / alpha 3 NB | check C=1000 hits |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(cells, key=lambda kk: (kk[0], N_ORDER.index(kk[2]), kk[1])):
        v = cells[k]
        eh = v["edge_hits"]
        chk = f"{v['check']['edge_C1000']}/{v['check']['n_draws']}" if "check" in v else "not run"
        L.append(f"| {k[0]} | {k[1]:.2f} | {k[2]} | {v['n_seeds']} | {v['acc_LR_old']:.4f} | "
                 f"{v['acc_LR_new']:.4f} | {v['acc_NB']:.4f} | {v['d_old_mean']:+.4f} "
                 f"[{v['d_old_ci'][0]:+.4f}, {v['d_old_ci'][1]:+.4f}] | {v['d_new_mean']:+.4f} "
                 f"[{v['d_new_ci'][0]:+.4f}, {v['d_new_ci'][1]:+.4f}] | "
                 f"{eh['LR_old_C30']} / {eh['LR_new_C100']} / {eh['NB_alpha_3']} | {chk} |")
    L += ["", "## Crossovers (LR minus NB; located by interpolation; CI over seeds)", "",
          "| arm | n | grid | crossover e | 95% CI | censored | censored frac | unresolved |",
          "|---|---|---|---|---|---|---|---|"]
    for (arm, n, grid), v in sorted(cross.items(), key=lambda kv: (kv[0][0], N_ORDER.index(kv[0][1]), kv[0][2])):
        ce = "none" if v["crossover_e"] is None else f"{v['crossover_e']:.3f}"
        ci_s = "n/a" if v["ci95"][0] is None else f"[{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]"
        L.append(f"| {arm} | {n} | {grid} | {ce} | {ci_s} | {v['censored']} | "
                 f"{v['censored_fraction_bootstrap']:.3f} | {v['unresolved']} |")
    L += ["", "## Move test (crossover_new minus crossover_old, paired over seeds)", "",
          "| arm | n | old | new | point diff | 95% CI of diff | fraction with both valid |",
          "|---|---|---|---|---|---|---|"]
    for (arm, n), v in sorted(move.items(), key=lambda kv: (kv[0][0], N_ORDER.index(kv[0][1]))):
        o = "none" if v["crossover_old"] is None else f"{v['crossover_old']:.3f}"
        nn = "none" if v["crossover_new"] is None else f"{v['crossover_new']:.3f}"
        pd_ = "n/a" if v["point_diff_new_minus_old"] is None else f"{v['point_diff_new_minus_old']:+.3f}"
        cis = "n/a" if v["diff_ci95"][0] is None else f"[{v['diff_ci95'][0]:+.3f}, {v['diff_ci95'][1]:+.3f}]"
        L.append(f"| {arm} | {n} | {o} | {nn} | {pd_} | {cis} | {v['fraction_both_valid']:.3f} |")
    L += ["", "## Sanity", "", "```", json.dumps(sanity, indent=1), "```", ""]
    (RES / "summary_tables.md").write_text("\n".join(L))


def make_figures(cells, cross):
    FIG.mkdir(exist_ok=True)
    fig, axes = plt.subplots(len(ARMS), len(N_ORDER), figsize=(14, 6.5), sharex=True, sharey=True)
    for i, arm in enumerate(ARMS):
        for j, n in enumerate(N_ORDER):
            ax = axes[i][j]
            pts = [0.0] + sorted(set(NOISE + (EXTRA if (arm == "asym" and n in ("4000", "all")) else [])))
            for key, col, lab in (("d_old", "#888888", "LR old grid (C<=30)"),
                                  ("d_new", "#1f5fa8", "LR new grid (C<=100)")):
                xs, ms, lo, hi = [], [], [], []
                for e in pts:
                    st = cells.get((arm, e, n))
                    if st is None:
                        continue
                    xs.append(e); ms.append(st[f"{key}_mean"])
                    lo.append(st[f"{key}_ci"][0]); hi.append(st[f"{key}_ci"][1])
                if xs:
                    ax.plot(xs, ms, "-o", color=col, ms=3.5, lw=1.4, label=lab)
                    ax.fill_between(xs, lo, hi, color=col, alpha=0.15, lw=0)
            ax.axhline(0, color="black", lw=0.7)
            ax.set_title(f"{arm}, n = {n}", fontsize=10)
            ax.grid(alpha=0.25, lw=0.5)
            if i == len(ARMS) - 1:
                ax.set_xlabel("overall noise rate e")
            if j == 0:
                ax.set_ylabel("LR minus NB test accuracy")
    axes[0][0].legend(fontsize=8, loc="best")
    fig.suptitle("Paired LR-minus-NB difference vs noise (95% bootstrap bands over seeds)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "d_vs_e_old_vs_new.png", dpi=150)
    plt.close(fig)

    # edge hits
    keys = sorted(cells, key=lambda kk: (kk[0], N_ORDER.index(kk[2]), kk[1]))
    labels = [f"{k[0][:2]} {k[1]:.2f}\nn={k[2]}" for k in keys]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(max(10, 0.45 * len(keys)), 4.2))
    w = 0.27
    fr = lambda name: [cells[k]["edge_hits"][name] / cells[k]["n_seeds"] for k in keys]  # noqa: E731
    ax.bar(x - w, fr("LR_old_C30"), w, label="LR old grid: C=30 (top)", color="#888888")
    ax.bar(x, fr("LR_new_C100"), w, label="LR new grid: C=100 (top)", color="#1f5fa8")
    ax.bar(x + w, fr("NB_alpha_3"), w, label="NB: alpha=3 (top)", color="#c0622b")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6, rotation=90)
    ax.set_ylabel("share of draws at edge")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.set_title("Grid edge hits per cell")
    fig.tight_layout()
    fig.savefig(FIG / "edge_hits.png", dpi=150)
    plt.close(fig)

    # crossover vs n
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    xs_n = {n: i for i, n in enumerate(N_ORDER)}
    for arm, mk in (("asym", "o"), ("mirror", "s")):
        for grid, col in (("old", "#888888"), ("new", "#1f5fa8")):
            xs, ys, lo, hi = [], [], [], []
            for n in N_ORDER:
                v = cross.get((arm, n, grid))
                if v is None or v["crossover_e"] is None:
                    continue
                xs.append(xs_n[n] + (0.06 if grid == "new" else -0.06) + (0.1 if arm == "mirror" else 0))
                ys.append(v["crossover_e"]); lo.append(v["ci95"][0]); hi.append(v["ci95"][1])
            if xs:
                ys_a = np.array(ys); lo_a = np.array(lo); hi_a = np.array(hi)
                ax.errorbar(xs, ys_a, yerr=[ys_a - lo_a, hi_a - ys_a], fmt=mk, color=col,
                            ms=5, capsize=3, label=f"{arm}, {grid} grid")
    ax.set_xticks(range(len(N_ORDER)))
    ax.set_xticklabels(N_ORDER)
    ax.set_xlabel("training size n")
    ax.set_ylabel("LR-NB crossover noise rate e")
    ax.set_ylim(0, 0.32)
    ax.legend(fontsize=8)
    ax.set_title("Crossover location vs training size (bootstrap CI)")
    ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(FIG / "crossover_vs_n.png", dpi=150)
    plt.close(fig)


def write_method_outputs(rows):
    def pack(sel, name, desc):
        payload = {"artifact": name, "description": desc,
                   "fields": "one row per (arm, e, n, seed, model); model in LR, NB, LR_check",
                   "rows": sel}
        return payload

    full = pack(rows, "full_method_out.json", "All draws (copy of results/draws.jsonl).")
    mini_sel = [r for r in rows if (r["seed"] in (0, 1)) and str(r["n"]) in ("250", "all")]
    mini = pack(mini_sel, "mini_method_out.json", "2 seeds, n=250 and n=all only.")
    prev_sel = [r for r in rows if r["seed"] == 0 and str(r["n"]) == "250"]
    prev = pack(prev_sel, "preview_method_out.json", "1 seed, n=250 only.")
    for name, payload in (("full_method_out.json", full), ("mini_method_out.json", mini),
                          ("preview_method_out.json", prev)):
        with open(HERE / name, "w") as f:
            json.dump(payload, f)


if __name__ == "__main__":
    main()
