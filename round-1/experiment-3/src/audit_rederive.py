"""Independent re-derivation of headline numbers from raw_results.csv using only the csv module
and a fresh bootstrap (no pandas, no analyze.py code). Includes a placebo that must fail."""
import csv
import random
import os

HERE = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(HERE, "results", "raw_results.csv"))))
rng = random.Random(7)


def acc_map(model, n, e):
    return {int(r["seed"]): float(r["test_acc"]) for r in rows
            if r["model"] == model and int(r["n"]) == n and abs(float(r["e_true"]) - e) < 1e-9}


def paired(a, b, n, e):
    A, B = acc_map(a, n, e), acc_map(b, n, e)
    return [A[s] - B[s] for s in sorted(A)]


def boot(d, B=10000):
    means = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(B))
    return means[int(0.025 * B)], means[int(0.975 * B)]


checks = {
    "LR-NB n=8529 e=0.20": ("LR", "NB", 8529, 0.2),
    "oracle-NB n=4000 e=0.20": ("EM-NB-oracle-e", "NB", 4000, 0.2),
    "oracle-NB n=8529 e=0.20": ("EM-NB-oracle-e", "NB", 8529, 0.2),
    "EM-NB-NB n=8529 e=0.20": ("EM-NB", "NB", 8529, 0.2),
}
for name, (a, b, n, e) in checks.items():
    d = paired(a, b, n, e)
    m = sum(d) / len(d)
    lo, hi = boot(d)
    print(f"{name}: mean={m:+.4f} CI=[{lo:+.4f},{hi:+.4f}] seeds={len(d)}")

# placebo: randomly swap the two model labels within each seed; the 'difference' should be ~0 and CI should cover 0
d = paired("LR", "NB", 8529, 0.2)
A, B = acc_map("LR", 8529, 0.2), acc_map("NB", 8529, 0.2)
placebo = []
for s in sorted(A):
    x, y = (A[s], B[s]) if rng.random() < 0.5 else (B[s], A[s])
    placebo.append(x - y)
m = sum(placebo) / len(placebo)
lo, hi = boot(placebo)
print(f"PLACEBO (random label swap) LR-NB n=8529 e=0.20: mean={m:+.4f} CI=[{lo:+.4f},{hi:+.4f}]  covers zero: {lo <= 0 <= hi}")

# EM noise estimates re-derived directly from the csv
ehats = [float(r["e_hat"]) for r in rows if r["model"] == "EM-NB" and r["e_hat"] not in ("", "nan")]
print(f"EM-NB e_hat: count={len(ehats)} min={min(ehats):.4f} max={max(ehats):.4f}")
