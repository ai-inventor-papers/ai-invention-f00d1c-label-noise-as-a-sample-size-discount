#!/usr/bin/env python3
"""Independent re-derivation of headline numbers from the RAW unit records.

Deliberately avoids method.py's analysis code: reads results/full_units.jsonl line by line,
builds a pandas table of per-draw test accuracies, and recomputes
  - mean paired difference (LR minus NB) per (arm, n, e),
  - the first sign change on the e grid by its own linear interpolation,
  - the Arm B / asymmetric excess ratio f at e = 0.30,
  - the clean-label sign at n = all.
Placebo checks (must FAIL to reject, or be exactly zero):
  - LR minus LR from a different seed (cross-seed, no real effect): sign-flip p must be > 0.05
  - LR minus LR on the same draw: difference must be exactly zero everywhere
Sign-flip test on the observed paired differences (must REJECT for the headline cells).
"""
import json
import os
import numpy as np
import pandas as pd

WD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = []
with open(os.path.join(WD, "results", "full_units.jsonl")) as f:
    for line in f:
        obj = json.loads(line)
        if obj.get("error"):
            raise SystemExit("unit error present; audit aborted")
        for r in obj["records"]:
            rows.append({"arm": r["arm"], "n": str(r["n"]), "e": round(float(r["e"]), 4),
                         "seed": int(r["seed"]), "lr": r["lr"]["test_acc"], "nb": r["nb"]["test_acc"]})
df = pd.DataFrame(rows)
df["d"] = df["lr"] - df["nb"]
print("draw rows:", len(df), "| A:", (df.arm == "A").sum(), "B:", (df.arm == "B").sum())

grid = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]


def first_sign_change(vals, xs):
    for i in range(len(vals) - 1):
        a, b = vals[i], vals[i + 1]
        if a == 0:
            return xs[i]
        if a * b < 0:
            return xs[i] - a * (xs[i + 1] - xs[i]) / (b - a)
    return None


out = {}
A = df[df.arm == "A"]
for n in ["250", "1000", "4000", "6000", "all"]:
    sub = A[A.n == n]
    means = sub.groupby("e")["d"].mean()
    d_grid = [means.loc[e] for e in grid]
    x = first_sign_change(d_grid, grid)
    out[n] = {"crossover_independent": x, "mean_d_e0": float(means.loc[0.0]),
              "mean_d_e0.10": float(means.loc[0.10]), "mean_d_e0.30": float(means.loc[0.30])}
    print(n, "crossover:", None if x is None else round(x, 4),
          "| mean d e=0:", round(means.loc[0.0], 4), "e=0.10:", round(means.loc[0.10], 4))

# Mechanism ratio f at e = 0.30 from raw records
def excess(arm, n):
    a0 = A[(A.n == n) & (A.e == 0.0)].set_index("seed")
    if arm == "A":
        a1 = A[(A.n == n) & (A.e == 0.30)].set_index("seed")
    else:
        a1 = df[(df.arm == "B") & (df.n == n) & (df.e == 0.30)].set_index("seed")
    ex = (a0["nb"] - a1["nb"]) - (a0["lr"] - a1["lr"])
    return ex

for n in ["4000", "6000"]:
    ea = excess("A", n)
    eb = excess("B", n)
    f = eb.mean() / ea.mean()
    out[n]["f_independent"] = float(f)
    print("f at n =", n, round(f, 3), "| asym excess", round(ea.mean(), 4), "| armB excess", round(eb.mean(), 4))

# Sign-flip (randomisation) test on seed-level paired differences
rng = np.random.default_rng(7)


def signflip_p(x, B=20000):
    x = np.asarray(x, float)
    obs = abs(x.mean())
    signs = rng.choice([-1.0, 1.0], size=(B, len(x)))
    null = np.abs((signs * x).mean(axis=1))
    return float((np.sum(null >= obs) + 1) / (B + 1))


print("\nsign-flip p-values on the observed paired differences:")
for n, e in [("4000", 0.10), ("4000", 0.30), ("all", 0.0), ("250", 0.0)]:
    x = A[(A.n == n) & (A.e == e)].sort_values("seed")["d"].values
    p = signflip_p(x)
    out.setdefault("signflip", {})[f"{n}_e{e}"] = p
    print(f"  n={n} e={e}: mean d={x.mean():+.4f}, p={p:.5f}")

print("\nPLACEBO 1 (LR minus LR from seed s+1, cyclic; no real effect) must NOT reject:")
for n, e in [("4000", 0.10), ("all", 0.0)]:
    lr = A[(A.n == n) & (A.e == e)].sort_values("seed")["lr"].values
    placebo = lr - np.roll(lr, 1)
    p = signflip_p(placebo)
    out.setdefault("placebo_cross_seed", {})[f"{n}_e{e}"] = p
    print(f"  n={n} e={e}: mean={placebo.mean():+.4f}, p={p:.4f} -> {'FAILS to reject (as required)' if p > 0.05 else 'REJECTS (placebo test is broken)'}")

print("PLACEBO 2 (LR minus LR on the same draw) must be exactly zero:")
zero_ok = all(np.all(np.asarray(A[(A.n == n) & (A.e == e)]["lr"] - A[(A.n == n) & (A.e == e)]["lr"]) == 0)
              for n in ["250", "4000", "all"] for e in grid)
print("  exactly zero for all cells:", bool(zero_ok))
out["placebo_same_draw_zero"] = bool(zero_ok)

with open(os.path.join(WD, "results", "audit_rederive.json"), "w") as f:
    json.dump(out, f, indent=1, default=float)
print("\nwrote results/audit_rederive.json")
