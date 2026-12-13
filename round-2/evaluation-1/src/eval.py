#!/usr/bin/env python3
"""Retrain-free evaluation: does accuracy under symmetric label noise collapse onto
the effective size x = n(1-2e)^2 for logistic regression (LR) and naive Bayes (NB)?

Inputs (copies of the declared dependency outputs, read-only here):
  inputs/dep2_3tIiv1G6smzB_full_method_out.json   (label noise and two sentiment classifiers; symmetric arm + clean arm)
  inputs/dep3_aZ8if5rt4e7i_full_method_out.json   (label noise flips the NB vs LR ranking; symmetric arm)
Outputs (all under results/ and figures/ of this workspace):
  results/analysis.json        full numbers, bootstrap intervals, fitted knots, comparators, sensitivity runs
  results/cell_summary.csv     per artifact x model x cell: mean accuracy, CI, realised flip, x, edge hits
  results/boot_R.npz           raw bootstrap distributions of the spread ratios
  results/eval_out.json        the same cell and fit results in exp_eval_sol_out schema
Run:  python3 eval.py            (full: 2000 bootstrap resamples)
      python3 eval.py --quick    (50 resamples, for a smoke test; writes to results/quick/)
"""
import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

WS = Path(__file__).resolve().parent
INPUTS = {
    "dep2_3tIi": WS / "inputs" / "dep2_3tIiv1G6smzB_full_method_out.json",
    "dep3_aZ8": WS / "inputs" / "dep3_aZ8if5rt4e7i_full_method_out.json",
}
N_VALUES = [250, 1000, 4000, 8529]           # 8529 is 'all'
E_VALUES = [0.0, 0.05, 0.10, 0.20, 0.30]     # plan: 0, 0.05, 0.10, 0.20, 0.30 only
MODELS = ["LR", "NB"]
NSEEDS = 20
KNOT_FRAC = [0.0, 1 / 3, 2 / 3, 1.0]         # quantile positions for the x-axis knots
RAW_KNOTS = np.log(N_VALUES)                 # fixed knots for raw n (plan)
LR_C_TOP = 30.0                              # top of the LR C grid in dep2 records
P_COMPARATORS = [0, 1, 2, 3]
THRESH = 0.75                                # pre-set collapse rule
ALPHA_CI = (2.5, 97.5)
RNG_SEED = 20261213
M_TRI = np.tril(np.ones((4, 4)))             # knot values v = M @ theta, theta = [a, d1, d2, d3], d >= 0


# ----------------------------------------------------------------------------- loading
def _n_of(tok):
    return 8529 if tok == "all" else int(tok)


def load_dep2(path):
    d = json.load(open(path))
    ds = [x for x in d["datasets"] if x["dataset"] == "rotten_tomatoes"][0]
    rec = {}
    for ex in ds["examples"]:
        arm = ex["metadata_arm"]
        if arm not in ("clean", "symmetric"):
            continue
        n = _n_of(str(ex["metadata_n"]))
        e = round(float(ex["metadata_e"]), 4)
        if n not in N_VALUES or e not in E_VALUES:
            continue
        if arm == "clean":
            assert e == 0.0
        seed = int(ex["metadata_seed"])
        rec.setdefault((n, e), {})[seed] = dict(
            LR=float(ex["predict_LR"]), NB=float(ex["predict_NB"]),
            flip=float(ex["metadata_flip_overall"]), lr_c=float(ex["metadata_LR_C"]))
    return rec


def load_dep3(path):
    d = json.load(open(path))
    ds = [x for x in d["datasets"] if x["dataset"] == "sentence_polarity_cells"][0]
    rec = {}
    for ex in ds["examples"]:
        seed = int(re.search(r"seed=(\d+)", ex["input"]).group(1))
        n = _n_of(re.search(r"training items n=(\w+)", ex["input"]).group(1))
        e = round(float(ex["metadata_e_true"]), 4)
        if n not in N_VALUES or e not in E_VALUES:
            continue
        rec.setdefault((n, e), {})[seed] = dict(
            LR=float(ex["predict_LR"]), NB=float(ex["predict_NB"]),
            flip=float(ex["metadata_e_realised"]), lr_c=None)
    return rec


def to_arrays(rec):
    """Cells in fixed order (n-major, then e). Returns dict of (C, S) arrays."""
    cells = [(n, e) for n in N_VALUES for e in E_VALUES]
    S = None
    out = {"cells": cells, "n": np.array([c[0] for c in cells], float),
           "e": np.array([c[1] for c in cells], float)}
    for key in ["LR", "NB", "flip", "lr_c"]:
        rows = []
        for c in cells:
            seeds = rec[c]
            assert sorted(seeds) == list(range(NSEEDS)), (c, sorted(seeds))
            rows.append([seeds[s][key] for s in range(NSEEDS)])
        out[key] = np.array(rows, float) if rows[0][0] is not None and rows[0][0] == rows[0][0] else None
        if key == "lr_c" and rec[cells[0]][0]["lr_c"] is None:
            out[key] = None
    return out


# ----------------------------------------------------------------------------- fitting
def hat_design(u, knots):
    """Piecewise-linear hat basis on the knots, constant extrapolation outside them."""
    K = np.asarray(knots, float)
    cols = [np.interp(u, K, np.eye(len(K))[j]) for j in range(len(K))]
    return np.column_stack(cols)


def fit_monotone(u, y, knots):
    """Least-squares fit of a monotone non-decreasing piecewise-linear curve in u with 4 knots.
    Knot values v = M @ theta, theta = [a, d1, d2, d3], d >= 0 gives v non-decreasing.
    Returns (RMS residual over the cells, fitted values, knot values)."""
    knots = np.asarray(knots, float)
    if not np.all(np.diff(knots) > 0):
        return np.nan, None, None
    X = hat_design(u, knots) @ M_TRI
    lb = np.array([-np.inf, 0.0, 0.0, 0.0])
    ub = np.full(4, np.inf)
    sol = lsq_linear(X, y, bounds=(lb, ub), method="bvls")
    pred = X @ sol.x
    rms = float(np.sqrt(np.mean((y - pred) ** 2)))
    return rms, pred, M_TRI @ sol.x


def spread(acc, flip, n_vec, e_vec, idx, p=2, use_realised=True, mask=None):
    """Spread ratio R = RMS(x) / RMS(raw n) for one model, on the seed indices idx.
    acc, flip: (C, S) arrays. Returns dict with rms_n, rms_x, R and the x-knot positions used."""
    if mask is not None:
        acc, flip, n_vec, e_vec = acc[mask], flip[mask], n_vec[mask], e_vec[mask]
    y = acc[:, idx].mean(axis=1)
    e_hat = flip[:, idx].mean(axis=1) if use_realised else e_vec
    ux = np.log(n_vec * (1.0 - 2.0 * e_hat) ** p)
    un = np.log(n_vec)
    rms_n, _, v_n = fit_monotone(un, y, RAW_KNOTS)
    knots_x = np.quantile(ux, KNOT_FRAC)
    rms_x, _, v_x = fit_monotone(ux, y, knots_x)
    R = rms_x / rms_n if (rms_n and np.isfinite(rms_n) and np.isfinite(rms_x)) else np.nan
    return dict(rms_n=rms_n, rms_x=rms_x, R=R, knots_x=knots_x.tolist())


def boot_spread(acc, flip, n_vec, e_vec, p, B, rng, use_realised=True, mask=None):
    S = acc.shape[1]
    Rs = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, S, S)            # one set of seed indices, shared by all cells
        Rs[b] = spread(acc, flip, n_vec, e_vec, idx, p=p, use_realised=use_realised, mask=mask)["R"]
    return Rs


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    lo, hi = np.percentile(x, ALPHA_CI)
    return float(lo), float(hi), int(len(x))


# ----------------------------------------------------------------------------- analysis
def run(B, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)
    arts = {}
    arts["dep2_3tIi"] = to_arrays(load_dep2(INPUTS["dep2_3tIi"]))
    arts["dep3_aZ8"] = to_arrays(load_dep3(INPUTS["dep3_aZ8"]))
    # pooled draws: concatenate seeds of the two artifacts per cell (40 draws per cell)
    pooled = {k: (np.hstack([arts["dep2_3tIi"][k], arts["dep3_aZ8"][k]])
                  if isinstance(arts["dep2_3tIi"][k], np.ndarray) and arts["dep2_3tIi"][k].ndim == 2 else None)
              for k in ["LR", "NB", "flip"]}
    pooled.update(n=arts["dep2_3tIi"]["n"], e=arts["dep2_3tIi"]["e"], cells=arts["dep2_3tIi"]["cells"], lr_c=None)
    arts["pooled"] = pooled

    results = {"config": dict(B=B, rng_seed=RNG_SEED, knots_raw=RAW_KNOTS.tolist(), knot_frac=KNOT_FRAC,
                              threshold=THRESH, n_values=N_VALUES, e_values=E_VALUES,
                              p_comparators=P_COMPARATORS, lr_c_top=LR_C_TOP,
                              note_x="x = n(1-2e)^2 with e the mean realised flip rate over the seeds in each resample "
                                     "(sensitivity: nominal e)"),
                   "artifacts": {}}
    cell_rows = []
    boot_store = {}
    eval_examples = []

    for aname, A in arts.items():
        res_a = {"n_seeds": int(A["LR"].shape[1]), "clean_NB_by_n": {}, "clean_LR_by_n": {},
                 "models": {}, "paired_LR_minus_NB": [], "edge_hits_by_cell": None}
        if aname == "dep2_3tIi" and A["lr_c"] is not None:
            edge = (A["lr_c"] >= LR_C_TOP).sum(axis=1)     # seeds per cell with LR best C at top of grid
            res_a["edge_hits_by_cell"] = {f"n={int(n)},e={e}": int(h)
                                          for (n, e), h in zip(A["cells"], edge)}
            edge_mask = edge == 0
        else:
            edge = np.full(len(A["cells"]), -1)
            edge_mask = None
        for ci_c, (n, e) in enumerate(A["cells"]):
            if e == 0.0:
                res_a["clean_NB_by_n"][str(int(n))] = float(A["NB"][ci_c].mean())
                res_a["clean_LR_by_n"][str(int(n))] = float(A["LR"][ci_c].mean())

        S = A["LR"].shape[1]
        all_idx = np.arange(S)
        # per-cell summaries and paired differences with seed-level bootstrap
        for ci_c, (n, e) in enumerate(A["cells"]):
            for m in MODELS:
                v = A[m][ci_c]
                lo, hi, _ = ci(np.array([
                    v[rng.integers(0, S, S)].mean() for _ in range(B)]))
                cell_rows.append(dict(artifact=aname, model=m, n=int(n), e=float(e),
                                      mean_acc=float(v.mean()), sd_acc=float(v.std(ddof=1)),
                                      boot_lo=lo, boot_hi=hi,
                                      mean_realised_flip=float(A["flip"][ci_c].mean()),
                                      x_nominal=float(n * (1 - 2 * e) ** 2),
                                      x_realised=float(n * (1 - 2 * A["flip"][ci_c].mean()) ** 2),
                                      lr_edge_hits=int(edge[ci_c]) if edge[ci_c] >= 0 else None))
            d = A["LR"][ci_c] - A["NB"][ci_c]
            bd = np.array([d[rng.integers(0, S, S)].mean() for _ in range(B)])
            lo, hi, _ = ci(bd)
            res_a["paired_LR_minus_NB"].append(dict(n=int(n), e=float(e), mean=float(d.mean()),
                                                    ci_lo=lo, ci_hi=hi))

        for m in MODELS:
            acc = A[m]
            flip = A["flip"]
            mdl = {}
            point = spread(acc, flip, A["n"], A["e"], all_idx, p=2)
            point_nom = spread(acc, flip, A["n"], A["e"], all_idx, p=2, use_realised=False)
            point_comp = {p: spread(acc, flip, A["n"], A["e"], all_idx, p=p) for p in P_COMPARATORS}
            rms_rows = {"rms_n": point["rms_n"], "rms_x": point["rms_x"], "R": point["R"],
                        "knots_x_positions": point["knots_x"], "R_nominal_e": point_nom["R"]}
            Rb = boot_spread(acc, flip, A["n"], A["e"], 2, B, rng)
            Rb_nom = boot_spread(acc, flip, A["n"], A["e"], 2, B, rng, use_realised=False)
            lo, hi, nv = ci(Rb)
            lo_n, hi_n, _ = ci(Rb_nom)
            rms_rows.update(R_ci_lo=lo, R_ci_hi=hi, R_boot_valid=nv, R_nominal_ci_lo=lo_n, R_nominal_ci_hi=hi_n,
                            collapse_supported_preset_rule=bool(hi < THRESH))
            boot_store[f"{aname}_{m}_R"] = Rb
            comp = {}
            for p in P_COMPARATORS:
                Rp = boot_spread(acc, flip, A["n"], A["e"], p, B, rng) if p != 2 else Rb
                plo, phi, _ = ci(Rp)
                comp[str(p)] = dict(R=point_comp[p]["R"], rms_p=point_comp[p]["rms_x"],
                                    ci_lo=plo, ci_hi=phi)
                if p != 2:
                    boot_store[f"{aname}_{m}_R_p{p}"] = Rp
            # rank of p = 2 among the four exponents by point R (1 = smallest spread)
            order = sorted(P_COMPARATORS, key=lambda p: comp[str(p)]["R"])
            rms_rows["comparators"] = comp
            rms_rows["rank_of_p2_by_point_R"] = int(order.index(2) + 1)
            mdl["all_seeds"] = rms_rows
            # edge-hit sensitivity: drop cells where any seed hit the top of the LR C grid
            if m == "LR" and edge_mask is not None:
                keep = int(edge_mask.sum())
                if keep >= 4:
                    sp = spread(acc, flip, A["n"], A["e"], all_idx, p=2, mask=edge_mask)
                    Rs = boot_spread(acc, flip, A["n"], A["e"], 2, B, rng, mask=edge_mask)
                    slo, shi, snv = ci(Rs)
                    mdl["edge_excluded"] = dict(cells_kept=keep, cells_kept_labels=[
                        f"n={int(n)},e={e}" for (n, e), k in zip(A["cells"], edge_mask) if k],
                        rms_n=sp["rms_n"], rms_x=sp["rms_x"], R=sp["R"], R_ci_lo=slo, R_ci_hi=shi,
                        R_boot_valid=snv, collapse_supported_preset_rule=bool(shi < THRESH),
                        note="descriptive sensitivity; fewer cells and 4 knots per parameterisation")
                    boot_store[f"{aname}_LR_R_edge_excluded"] = Rs
                else:
                    mdl["edge_excluded"] = dict(cells_kept=keep, note="too few cells for a 4-knot fit; not run")
            res_a["models"][m] = mdl

            eval_examples.append(dict(
                input=f"artifact={aname}, model={m}: spread ratio R = RMS(x)/RMS(raw n), x = n(1-2e)^2, "
                      f"seed-level bootstrap {B} resamples, pre-set rule upper bound < {THRESH}",
                output=(f"R={rms_rows['R']:.4f} [{lo:.4f}, {hi:.4f}]; "
                        f"collapse_supported={'yes' if hi < THRESH else 'no'}; "
                        f"RMS_n={rms_rows['rms_n']:.5f}; RMS_x={rms_rows['rms_x']:.5f}"),
                metadata_artifact=aname, metadata_model=m, metadata_quantity="spread_ratio_R_p2",
                eval_R=rms_rows["R"], eval_R_ci_lo=lo, eval_R_ci_hi=hi,
                eval_rms_n=rms_rows["rms_n"], eval_rms_x=rms_rows["rms_x"],
                eval_R_nominal_e=rms_rows["R_nominal_e"]))
        results["artifacts"][aname] = res_a

    # descriptive comparators and sensitivity are already in results; write cell table
    cell_path = out_dir / "cell_summary.csv"
    with open(cell_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cell_rows[0].keys()))
        w.writeheader()
        w.writerows(cell_rows)
    for r in cell_rows:
        eval_examples.append(dict(
            input=f"artifact={r['artifact']}, model={r['model']}, n={r['n']}, e={r['e']}: "
                  f"clean-test accuracy averaged over 20 seeds (bootstrap over seeds)",
            output=f"mean accuracy {r['mean_acc']:.4f}, bootstrap 95% CI [{r['boot_lo']:.4f}, {r['boot_hi']:.4f}]",
            metadata_artifact=r["artifact"], metadata_model=r["model"], metadata_n=r["n"], metadata_e=r["e"],
            metadata_x_nominal=r["x_nominal"], metadata_x_realised=r["x_realised"],
            metadata_mean_realised_flip=r["mean_realised_flip"],
            metadata_lr_edge_hits=(r["lr_edge_hits"] if r["lr_edge_hits"] is not None else -1),
            eval_mean_acc=r["mean_acc"], eval_sd_acc=r["sd_acc"],
            eval_boot_ci_lo=r["boot_lo"], eval_boot_ci_hi=r["boot_hi"]))

    np.savez(out_dir / "boot_R.npz", **boot_store)
    results["cell_summary_csv"] = str(cell_path.relative_to(WS)) if cell_path.is_relative_to(WS) else str(cell_path)

    with open(out_dir / "analysis.json", "w") as f:
        json.dump(results, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

    metrics = {}
    for aname, res_a in results["artifacts"].items():
        for m, mdl in res_a["models"].items():
            s = mdl["all_seeds"]
            key = f"{aname}_{m}".replace("-", "_")
            metrics[f"R_{key}"] = float(s["R"])
            metrics[f"Rlo_{key}"] = float(s["R_ci_lo"])
            metrics[f"Rhi_{key}"] = float(s["R_ci_hi"])
    metrics = {k: v for k, v in metrics.items() if np.isfinite(v)}
    eval_out = {
        "metadata": {"evaluation_name": "x = n(1-2e)^2 collapse test (retrain-free)",
                     "config": results["config"],
                     "inputs": {k: str(v.relative_to(WS)) for k, v in INPUTS.items()}},
        "metrics_agg": metrics,
        "datasets": [dict(dataset="collapse_and_cell_summary", examples=eval_examples)],
    }
    with open(out_dir / "eval_out.json", "w") as f:
        json.dump(eval_out, f, indent=1)
    # full / mini / preview variants in the workspace root (mini = first 3 examples per dataset;
    # preview = mini with strings cut to 200 characters), matching the aii-json formatter's layout
    import copy
    full = copy.deepcopy(eval_out)
    mini = copy.deepcopy(eval_out)
    for ds in mini["datasets"]:
        ds["examples"] = ds["examples"][:3]
    preview = copy.deepcopy(mini)
    for ds in preview["datasets"]:
        for ex in ds["examples"]:
            for k, v in list(ex.items()):
                if isinstance(v, str) and len(v) > 200:
                    ex[k] = v[:200] + "..."
    for name, obj in [("full_eval_out.json", full), ("mini_eval_out.json", mini), ("preview_eval_out.json", preview)]:
        with open(WS / name, "w") as f:
            json.dump(obj, f, indent=1)
        with open(out_dir / name, "w") as f:
            json.dump(obj, f, indent=1)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    B = 50 if a.quick else 2000
    out = WS / "results" / ("quick" if a.quick else "")
    res = run(B, out)
    print(json.dumps({k: v["models"] and {m: {kk: vv for kk, vv in mm["all_seeds"].items() if kk in
                     ("R", "R_ci_lo", "R_ci_hi", "rms_n", "rms_x", "rank_of_p2_by_point_R")}
                     for m, mm in v["models"].items()} for k, v in res["artifacts"].items()}, indent=1))
