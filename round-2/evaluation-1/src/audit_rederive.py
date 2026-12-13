#!/usr/bin/env python3
"""Independent re-derivation of the headline spread ratios, plus a placebo check.

Different code path from eval.py:
  * raw JSON parsed here directly from inputs/ (own parser, own cell keys, own flip handling);
  * fitting by SLSQP on the sorted knot values with the interpolation done by np.interp on the
    knots (eval.py uses a hat-basis design matrix and scipy.optimize.lsq_linear with a cumulative-sum
    reparameterisation);
  * the placebo permutes accuracy across the 20 cells (breaks the n and e structure) and checks that
    the pre-set rule does not pass on that input.
Writes results/audit_rederivation.json. Bootstrap intervals are NOT re-derived here (stated in README).
"""
import json
import re
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

WS = Path(__file__).resolve().parent
IN2 = WS / "inputs/dep2_3tIiv1G6smzB_full_method_out.json"
IN3 = WS / "inputs/dep3_aZ8if5rt4e7i_full_method_out.json"
NS = [250, 1000, 4000, 8529]
ES = [0.0, 0.05, 0.10, 0.20, 0.30]
rng = np.random.default_rng(7)


def parse_dep2():
    ex = [x for x in json.load(open(IN2))["datasets"] if x["dataset"] == "rotten_tomatoes"][0]["examples"]
    out = {}
    for e_ in ex:
        arm = e_["metadata_arm"]
        n = 8529 if str(e_["metadata_n"]) == "all" else int(e_["metadata_n"])
        e = round(float(e_["metadata_e"]), 2)
        if arm == "asymmetric" or arm == "mirror_asymmetric":
            continue
        out.setdefault((n, e), {})[int(e_["metadata_seed"])] = (float(e_["predict_LR"]), float(e_["predict_NB"]), float(e_["metadata_flip_overall"]))
    return out


def parse_dep3():
    ex = [x for x in json.load(open(IN3))["datasets"] if x["dataset"] == "sentence_polarity_cells"][0]["examples"]
    out = {}
    for e_ in ex:
        seed = int(re.search(r"seed=(\d+)", e_["input"]).group(1))
        n = int(re.search(r"training items n=(\w+)", e_["input"]).group(1).replace("all", "8529"))
        e = round(float(e_["metadata_e_true"]), 2)
        out.setdefault((n, e), {})[seed] = (float(e_["predict_LR"]), float(e_["predict_NB"]), float(e_["metadata_e_realised"]))
    return out


def cells(d):
    keys = [(n, e) for n in NS for e in ES]
    return keys, d


def cell_arrays(d, keys):
    acc = {"LR": [], "NB": []}
    flip = []
    for k in keys:
        seeds = d[k]
        assert sorted(seeds) == list(range(20))
        acc["LR"].append([seeds[s][0] for s in range(20)])
        acc["NB"].append([seeds[s][1] for s in range(20)])
        flip.append([seeds[s][2] for s in range(20)])
    return {m: np.array(v) for m, v in acc.items()}, np.array(flip)


def fit_rms(u, y, knots):
    """Monotone piecewise-linear fit by SLSQP on sorted knot values (independent of eval.py)."""
    knots = np.asarray(knots, float)
    def obj(v):
        return np.sum((y - np.interp(u, knots, v)) ** 2)
    v0 = np.full(4, y.mean())
    cons = [{"type": "ineq", "fun": (lambda v, i=i: v[i + 1] - v[i])} for i in range(3)]
    res = minimize(obj, v0, method="SLSQP", constraints=cons, options={"maxiter": 500, "ftol": 1e-14})
    return float(np.sqrt(np.mean((y - np.interp(u, knots, res.x)) ** 2)))


def R_point(y, n_vec, e_hat, p=2):
    un = np.log(n_vec)
    ux = np.log(n_vec * (1 - 2 * e_hat) ** p)
    rn = fit_rms(un, y, np.log(NS))
    rx = fit_rms(ux, y, np.quantile(ux, [0, 1 / 3, 2 / 3, 1]))
    return rx / rn


def main():
    keys, d2 = cells(parse_dep2())
    _, d3 = cells(parse_dep3())
    n_vec = np.array([k[0] for k in keys], float)
    e_nom = np.array([k[1] for k in keys], float)
    res = {"method": "SLSQP re-fit on raw JSON, independent parser", "headline": {}, "placebo": {}}
    data = {}
    for name, d in [("dep2_3tIi", d2), ("dep3_aZ8", d3)]:
        acc, fl = cell_arrays(d, keys)
        data[name] = (acc, fl)
    pooled_acc = {m: np.hstack([data["dep2_3tIi"][0][m], data["dep3_aZ8"][0][m]]) for m in ["LR", "NB"]}
    pooled_fl = np.hstack([data["dep2_3tIi"][1], data["dep3_aZ8"][1]])
    data["pooled"] = (pooled_acc, pooled_fl)
    for name, (acc, fl) in data.items():
        for m in ["LR", "NB"]:
            y = acc[m].mean(axis=1)
            ehat = fl.mean(axis=1)
            R2 = R_point(y, n_vec, ehat, 2)
            R1 = R_point(y, n_vec, ehat, 1)
            R3 = R_point(y, n_vec, ehat, 3)
            res["headline"][f"{name}_{m}"] = dict(R_p2=R2, R_p1=R1, R_p3=R3,
                                                  p2_smallest=bool(R2 < min(R1, R3)))
        res["headline"][f"{name}_clean_NB_n250"] = float(data[name][0]["NB"][0].mean())
    res["headline"]["clean_NB_n250_gap_dep2_minus_dep3"] = res["headline"]["dep2_3tIi_clean_NB_n250"] - res["headline"]["dep3_aZ8_clean_NB_n250"]

    # Placebo: permute accuracy across the 20 cells (breaks n and e structure), keep flip as is.
    # Pre-set rule uses an upper interval bound; the point-R version of the rule is checked here
    # as R < 0.75, which is weaker than the bootstrap rule, so a pass on placebo would be a failure.
    for name in ["dep2_3tIi", "dep3_aZ8"]:
        acc, fl = data[name]
        y = acc["LR"].mean(axis=1)
        ehat = fl.mean(axis=1)
        Rs = []
        for _ in range(200):
            perm = rng.permutation(len(y))
            Rs.append(R_point(y[perm], n_vec, ehat, 2))
        Rs = np.array(Rs)
        res["placebo"][f"{name}_LR_permuted_cells"] = dict(
            n_perm=200, R_median=float(np.nanmedian(Rs)), frac_R_below_0p75=float(np.nanmean(Rs < 0.75)))
    out = WS / "results" / "audit_rederivation.json"
    json.dump(res, open(out, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
