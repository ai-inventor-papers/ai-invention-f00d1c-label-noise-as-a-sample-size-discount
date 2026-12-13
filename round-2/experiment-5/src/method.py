#!/usr/bin/env python3
"""
Where small label noise flips the winner.

Logistic regression (L2, TF-IDF uni+bigrams) versus multinomial naive Bayes on the
Rotten Tomatoes sentence-polarity corpus (Pang and Lee 2005), under

  Arm A  asymmetric class-conditional label noise on training labels only
         (flip prob. min(1.5e,1) for positives, 0.5e for negatives; overall rate e);
  Arm B  prior-only control: clean labels, with the positive share set to the
         share Arm A produces at the same e, p(e) = 0.5 - 0.5e.

Modes
  preview  seed 0, n=250, e in {0, 0.10}                       (smoke test, seconds)
  mini     seeds 0-1, n in {250, 1000}, full e grid, Arm A only (timing / prototype)
  full     seeds 0-19, n in {250, 1000, 4000, 6000, all}, full e grid (Arm A),
           plus Arm B at n in {4000, 6000} (Arm B at n=all is infeasible, see README)

Usage
  python3 method.py --mode preview
  python3 method.py --mode mini
  python3 method.py --mode full --workers 2
  python3 method.py --mode full --analyze-only

Outputs (workspace root): {mode}_method_out.json ; results/ holds split.json,
{mode}_units.jsonl (one line per (arm, n, seed) unit, resumable), figures and figure_data.json.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import hashlib
import json
import math
import time
import traceback
import warnings
from collections import Counter

import numpy as np

WD = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(WD, "results")

# ---------------- configuration (from the artifact plan) ----------------
SPLIT_STATE = 20260101          # StratifiedShuffleSplit random_state
TEST_SIZE = 0.2
N_SEEDS = 20
N_LIST_FULL = [250, 1000, 4000, 6000, "all"]
E_ALL = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.30]
E_SIGN = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]   # sign-change search grid
ARMB_N = [4000, 6000]
ARMB_E = [0.10, 0.30]
C_GRID = np.logspace(-2, 2, 13)
ALPHA_GRID = np.array([0.01, 0.03, 0.1, 0.3, 1.0, 3.0])
C_CAP = 30.0                    # grid-edge sensitivity: LR C capped at 30
N_BOOT = 10000
BOOT_STATE = 20260102
POOL_N_EXPECT = 10662
PER_CLASS_EXPECT = 5331
NEG_POOL_EXPECTED_MIN = None    # set at runtime from the pool

G = {}  # global data, set by init_data() before the worker pool is forked


def log(msg):
    print(time.strftime("%H:%M:%S") + " " + msg, flush=True)


def sha(arr):
    return hashlib.sha1(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


def to_py(o):
    if isinstance(o, dict):
        return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, np.ndarray):
        return [to_py(v) for v in o.tolist()]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, float):
        return None if not math.isfinite(o) else o
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


# ---------------- data ----------------
def init_data():
    from datasets import load_dataset
    name_used = "cornell-movie-review-data/rotten_tomatoes"
    try:
        ds = load_dataset(name_used)
    except Exception as ex:  # fallback id from the plan
        log(f"primary dataset id failed ({ex!r}); trying fallback id 'rotten_tomatoes'")
        name_used = "rotten_tomatoes"
        ds = load_dataset(name_used)
    texts, labels = [], []
    for sp in ["train", "validation", "test"]:
        texts.extend(ds[sp]["text"])
        labels.extend(ds[sp]["label"])
    y = np.asarray(labels, dtype=int)
    texts = np.asarray(texts, dtype=object)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if len(y) != POOL_N_EXPECT or n_pos != PER_CLASS_EXPECT or n_neg != PER_CLASS_EXPECT:
        raise RuntimeError(
            f"dataset count check failed: rows={len(y)} pos={n_pos} neg={n_neg}; "
            f"expected {POOL_N_EXPECT} rows with {PER_CLASS_EXPECT} per class")
    from sklearn.model_selection import StratifiedShuffleSplit
    sss = StratifiedShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SPLIT_STATE)
    pool_idx, test_idx = next(sss.split(np.zeros(len(y)), y))
    pool_idx = np.sort(pool_idx)
    test_idx = np.sort(test_idx)
    pool_pos = pool_idx[y[pool_idx] == 1]
    pool_neg = pool_idx[y[pool_idx] == 0]
    G.update(dataset=name_used, texts=texts, y=y, pool_idx=pool_idx, test_idx=test_idx,
             pool_pos=pool_pos, pool_neg=pool_neg, test_texts=texts[test_idx], yte=y[test_idx],
             n_total=len(y), n_pos=n_pos, n_neg=n_neg)
    log(f"data: {name_used} rows={len(y)} pos={n_pos} neg={n_neg} pool={len(pool_idx)} "
        f"(pos {len(pool_pos)}, neg {len(pool_neg)}) test={len(test_idx)} "
        f"(pos {int((G['yte'] == 1).sum())}, neg {int((G['yte'] == 0).sum())})")


def write_split():
    os.makedirs(RES, exist_ok=True)
    out = {
        "source": G["dataset"] + " (train+validation+test concatenated)",
        "split": f"StratifiedShuffleSplit(n_splits=1, test_size={TEST_SIZE}, random_state={SPLIT_STATE})",
        "n_total": G["n_total"], "n_pos_total": G["n_pos"], "n_neg_total": G["n_neg"],
        "pool_size": int(len(G["pool_idx"])), "pool_pos": int(len(G["pool_pos"])),
        "pool_neg": int(len(G["pool_neg"])),
        "test_size": int(len(G["test_idx"])),
        "test_pos": int((G["yte"] == 1).sum()), "test_neg": int((G["yte"] == 0).sum()),
        "pool_indices": G["pool_idx"].tolist(), "test_indices": G["test_idx"].tolist(),
    }
    with open(os.path.join(RES, "split.json"), "w") as f:
        json.dump(out, f)


def seed_streams(seed):
    """Per-seed permutations of the pool (prefixes are without-replacement draws) and
    the uniforms that drive label flips. Uniforms are shared across n (prefix) and across e
    (threshold), so flip sets are nested: the items that flip at e are a subset of those at e'>e."""
    rng = np.random.default_rng(1000 + seed)
    pos_perm = rng.permutation(G["pool_pos"])
    neg_perm = rng.permutation(G["pool_neg"])
    u_full = np.random.default_rng(5000 + seed).random(len(G["pool_idx"]))
    return pos_perm, neg_perm, u_full


def asym_train_idx(n, pos_perm, neg_perm):
    if n == "all":
        return np.concatenate([pos_perm, neg_perm])
    h = int(n) // 2
    return np.concatenate([pos_perm[:h], neg_perm[:h]])


def noisy_labels(yc, u, e):
    """Arm A: positives flip with prob min(1.5e,1), negatives with prob 0.5e (training labels only)."""
    p_pos = min(1.5 * e, 1.0)
    p_neg = 0.5 * e
    prob = np.where(yc == 1, p_pos, p_neg)
    flip = u < prob
    yn = np.where(flip, 1 - yc, yc)
    return yn, flip


def flip_stats(yc, flip):
    pos = yc == 1
    neg = ~pos
    return {"overall": float(flip.mean()), "pos": float(flip[pos].mean()),
            "neg": float(flip[neg].mean()), "n_flipped": int(flip.sum())}


def featurize(train_texts, test_texts):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=False, min_df=1)
    Xtr = vec.fit_transform(train_texts)      # unsupervised: no labels used
    Xte = vec.transform(test_texts)           # clean test texts
    return Xtr, Xte, int(len(vec.vocabulary_))


def fit_and_score(Xtr, ytr, Xte, yte, seed):
    """Inner 3-fold stratified CV on the (noisy) training labels picks each model's hyperparameter
    by mean CV accuracy (ties -> smaller C / smaller alpha). Test accuracy is also stored for every
    grid point; selection never uses the test set, the stored per-grid test accuracies only feed
    the C-cap sensitivity analysis and the edge diagnostics."""
    from sklearn.model_selection import StratifiedKFold
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=seed).split(Xtr, ytr))
    nC, nA = len(C_GRID), len(ALPHA_GRID)
    lr_cv = np.zeros((nC, 3))
    lr_test = np.zeros(nC)
    nb_cv = np.zeros((nA, 3))
    nb_test = np.zeros(nA)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        for ci, C in enumerate(C_GRID):
            for fi, (a, b) in enumerate(folds):
                m = LogisticRegression(penalty="l2", solver="liblinear", C=float(C),
                                       max_iter=2000, random_state=seed)
                m.fit(Xtr[a], ytr[a])
                lr_cv[ci, fi] = m.score(Xtr[b], ytr[b])
            m = LogisticRegression(penalty="l2", solver="liblinear", C=float(C),
                                   max_iter=2000, random_state=seed)
            m.fit(Xtr, ytr)
            lr_test[ci] = m.score(Xte, yte)
        for ai, al in enumerate(ALPHA_GRID):
            for fi, (a, b) in enumerate(folds):
                m = MultinomialNB(alpha=float(al))
                m.fit(Xtr[a], ytr[a])
                nb_cv[ai, fi] = m.score(Xtr[b], ytr[b])
            m = MultinomialNB(alpha=float(al))
            m.fit(Xtr, ytr)
            nb_test[ai] = m.score(Xte, yte)
    n_conv = int(sum(1 for w in wl if "onverge" in str(w.message)))
    lr_cvm = lr_cv.mean(axis=1)
    nb_cvm = nb_cv.mean(axis=1)
    li = int(np.argmax(lr_cvm))           # first max -> smaller C on ties (grid ascending)
    ni = int(np.argmax(nb_cvm))
    lr_edge = "lower" if li == 0 else ("upper" if li == nC - 1 else None)
    nb_edge = "lower" if ni == 0 else ("upper" if ni == nA - 1 else None)
    return {
        "lr": {"C_grid": [float(c) for c in C_GRID], "cv_mean_by_C": lr_cvm.tolist(),
               "cv_fold_scores_by_C": lr_cv.tolist(), "test_acc_by_C": lr_test.tolist(),
               "chosen_index": li, "chosen_C": float(C_GRID[li]), "test_acc": float(lr_test[li]),
               "edge": lr_edge, "n_convergence_warnings": n_conv},
        "nb": {"alpha_grid": ALPHA_GRID.tolist(), "cv_mean_by_alpha": nb_cvm.tolist(),
               "cv_fold_scores_by_alpha": nb_cv.tolist(), "test_acc_by_alpha": nb_test.tolist(),
               "chosen_index": ni, "chosen_alpha": float(ALPHA_GRID[ni]),
               "test_acc": float(nb_test[ni]), "edge": nb_edge},
    }


# ---------------- units of work ----------------
def unit_asym(n, seed, e_list):
    pos_perm, neg_perm, u_full = seed_streams(seed)
    idx = asym_train_idx(n, pos_perm, neg_perm)
    yc = G["y"][idx]
    u = u_full[:len(idx)]
    Xtr, Xte, vocab = featurize(G["texts"][idx], G["test_texts"])
    recs = []
    for e in e_list:
        t0 = time.time()
        yn, flip = noisy_labels(yc, u, e)
        res = fit_and_score(Xtr, yn, Xte, G["yte"], seed)
        rec = {"arm": "A", "n": n, "e": float(e), "seed": seed, "n_train": int(len(idx)),
               "n_pos_clean": int((yc == 1).sum()), "noisy_pos_share": float((yn == 1).mean()),
               "realised_flip": flip_stats(yc, flip), "noisy_label_sha1": sha(yn),
               "train_idx_sha1": sha(idx), "test_idx_sha1": sha(G["test_idx"]),
               "vocab_size": vocab}
        rec.update(res)
        rec["fit_seconds"] = round(time.time() - t0, 3)
        recs.append(rec)
    return recs


def unit_armB(n, seed):
    pos_perm, neg_perm, _ = seed_streams(seed)
    recs = []
    for e in ARMB_E:
        p = 0.5 * (1 - 1.5 * e) + 0.5 * (0.5 * e)     # plan step 15 formula, = 0.5 - 0.5e
        k = int(round(p * n))
        n_neg = n - k
        feasible = (k <= len(pos_perm)) and (n_neg <= len(neg_perm))
        if not feasible:
            recs.append({"arm": "B", "n": n, "e": float(e), "seed": seed, "feasible": False,
                         "p_target": p, "k_pos": k})
            continue
        t0 = time.time()
        idx = np.concatenate([pos_perm[:k], neg_perm[:n_neg]])
        yc = G["y"][idx]                              # clean labels, no flips
        Xtr, Xte, vocab = featurize(G["texts"][idx], G["test_texts"])
        res = fit_and_score(Xtr, yc, Xte, G["yte"], seed)
        rec = {"arm": "B", "n": n, "e": float(e), "seed": seed, "feasible": True,
               "p_target": p, "k_pos": k, "n_train": int(len(idx)),
               "noisy_pos_share": float((yc == 1).mean()),
               "share_check": bool(int((yc == 1).sum()) == k),
               "realised_flip": None, "noisy_label_sha1": sha(yc),
               "train_idx_sha1": sha(idx), "test_idx_sha1": sha(G["test_idx"]),
               "vocab_size": vocab}
        rec.update(res)
        rec["fit_seconds"] = round(time.time() - t0, 3)
        recs.append(rec)
    return recs


def run_task(task):
    t0 = time.time()
    try:
        if task["kind"] == "A":
            recs = unit_asym(task["n"], task["seed"], task["e_list"])
        else:
            recs = unit_armB(task["n"], task["seed"])
        return {"task": task, "records": to_py(recs), "unit_seconds": round(time.time() - t0, 2),
                "error": None}
    except Exception:
        return {"task": task, "records": [], "unit_seconds": round(time.time() - t0, 2),
                "error": traceback.format_exc()}


def build_tasks(mode):
    if mode == "preview":
        return [{"kind": "A", "n": 250, "seed": 0, "e_list": [0.0, 0.10]}]
    if mode == "mini":
        return [{"kind": "A", "n": n, "seed": s, "e_list": E_ALL}
                for n in [1000, 250] for s in [0, 1]]
    tasks = []
    for n in ["all", 6000, 4000, 1000, 250]:
        for s in range(N_SEEDS):
            tasks.append({"kind": "A", "n": n, "seed": s, "e_list": E_ALL})
    for n in [6000, 4000]:
        for s in range(N_SEEDS):
            tasks.append({"kind": "B", "n": n, "seed": s})
    return tasks


def task_key(t):
    return (t["kind"], str(t["n"]), int(t["seed"]))


def run_mode(mode, workers):
    from multiprocessing import get_context
    tasks = build_tasks(mode)
    path = os.path.join(RES, f"{mode}_units.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    obj = json.loads(line)
                    if obj.get("error") is None:
                        done.add(task_key(obj["task"]))
    todo = [t for t in tasks if task_key(t) not in done]
    log(f"mode={mode}: {len(tasks)} units total, {len(done)} already done, {len(todo)} to run, "
        f"workers={workers}")
    t_start = time.time()
    k = 0
    with open(path, "a") as out, get_context("fork").Pool(processes=workers) as pool:
        for res in pool.imap_unordered(run_task, todo, chunksize=1):
            out.write(json.dumps(to_py(res)) + "\n")
            out.flush()
            k += 1
            status = "ERROR" if res["error"] else "ok"
            log(f"[{k}/{len(todo)}] {res['task']} {status} unit={res['unit_seconds']}s "
                f"elapsed={time.time() - t_start:.0f}s")
            if res["error"]:
                log(res["error"][-1500:])
    log(f"run finished in {time.time() - t_start:.0f}s")


# ---------------- analysis ----------------
def load_units(path):
    recs_map, errors, unit_secs = {}, [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("error"):
                errors.append({"task": obj["task"], "error": obj["error"][-800:]})
                continue
            unit_secs.append(obj["unit_seconds"])
            for r in obj["records"]:
                recs_map[(r["arm"], str(r["n"]), float(r["e"]), int(r["seed"]))] = r
    return list(recs_map.values()), errors, unit_secs


def n_sort_key(n):
    return (1, 0) if n == "all" else (0, n)


def crossover(d, grid):
    """First adjacent sign change of the mean paired difference d = acc_LR - acc_NB on the e grid,
    linearly interpolated to zero. Returns (value or None, flag, direction, bracket or None)."""
    d = np.asarray(d, float)
    grid = np.asarray(grid, float)
    if not np.all(np.isfinite(d)):
        return None, "nan", None, None
    for i in range(len(d) - 1):
        a, b = d[i], d[i + 1]
        if a == 0:
            return float(grid[i]), "on_grid", "zero", [float(grid[i]), float(grid[i])]
        if a * b < 0:
            val = grid[i] - a * (grid[i + 1] - grid[i]) / (b - a)
            direction = "LR_overtakes_NB" if b > 0 else "NB_overtakes_LR"
            return float(val), "interior", direction, [float(grid[i]), float(grid[i + 1])]
    if d[-1] == 0:
        return float(grid[-1]), "on_grid", "zero", [float(grid[-1]), float(grid[-1])]
    if d[0] > 0:
        return None, "censored_low", None, None      # LR already ahead at the lowest e
    return None, "censored_high", None, None         # NB still ahead at the highest e


def boot_ci(x, BI):
    x = np.asarray(x, float)
    m = float(np.mean(x))
    if len(x) < 2:
        return {"mean": m, "lo": None, "hi": None}
    bm = x[BI].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return {"mean": m, "lo": float(lo), "hi": float(hi)}


def analyze(mode):
    path = os.path.join(RES, f"{mode}_units.jsonl")
    recs, errors, unit_secs = load_units(path)
    A, B = {}, {}
    for r in recs:
        key = (str(r["n"]), float(r["e"]), int(r["seed"]))
        (A if r["arm"] == "A" else B)[key] = r
    nA = sorted({k[0] for k in A}, key=lambda s: n_sort_key("all" if s == "all" else int(s)))
    nA = [int(s) if s != "all" else "all" for s in nA]
    eA = sorted({k[1] for k in A})
    seeds_all = sorted({k[2] for k in A})
    S = [s for s in seeds_all if all((str(n), e, s) in A for n in nA for e in eA)]
    nS = len(S)
    BI = np.random.default_rng(BOOT_STATE).integers(0, nS, size=(N_BOOT, nS))

    def cells(store, n, e, fn):
        return np.array([fn(store[(str(n), float(e), s)]) for s in S], float)

    def cap_lr(r):
        cvm = np.asarray(r["lr"]["cv_mean_by_C"], float)
        te = np.asarray(r["lr"]["test_acc_by_C"], float)
        allowed = np.flatnonzero(C_GRID <= C_CAP + 1e-9)
        j = int(allowed[np.argmax(cvm[allowed])])
        return float(te[j]), j

    def LR(n, e):
        return cells(A, n, e, lambda r: r["lr"]["test_acc"])

    def NB(n, e):
        return cells(A, n, e, lambda r: r["nb"]["test_acc"])

    def LRC(n, e):
        return cells(A, n, e, lambda r: cap_lr(r)[0])

    def D(n, e):
        return LR(n, e) - NB(n, e)

    def DC(n, e):
        return LRC(n, e) - NB(n, e)

    def LRB(n, e):
        return cells(B, n, e, lambda r: r["lr"]["test_acc"])

    def NBB(n, e):
        return cells(B, n, e, lambda r: r["nb"]["test_acc"])

    def has_B(n, e):
        return all((str(n), float(e), s) in B for s in S)

    # ---- accuracy and paired-difference tables ----
    acc_rows = []
    for n in nA:
        for e in eA:
            row = {"arm": "A", "n": n, "e": e}
            row["LR"] = boot_ci(LR(n, e), BI)
            row["NB"] = boot_ci(NB(n, e), BI)
            row["paired_diff_LR_minus_NB"] = boot_ci(D(n, e), BI)
            row["paired_diff_LRcap30_minus_NB"] = boot_ci(DC(n, e), BI)
            acc_rows.append(row)
    for n in ARMB_N:
        for e in ARMB_E:
            if n in nA and has_B(n, e):
                acc_rows.append({"arm": "B", "n": n, "e": e, "p_target": 0.5 - 0.5 * e,
                                 "LR": boot_ci(LRB(n, e), BI), "NB": boot_ci(NBB(n, e), BI),
                                 "paired_diff_LR_minus_NB": boot_ci(LRB(n, e) - NBB(n, e), BI)})

    # ---- sign-change (crossover) per n ----
    def sign_block(fn, n):
        grid = [e for e in E_SIGN if e in eA]
        if len(grid) < 2:
            return None
        Dm = np.stack([fn(n, e) for e in grid], axis=1)      # nS x nE
        pt = Dm.mean(axis=0)
        Db = Dm[BI].mean(axis=1)                              # B x nE
        val, flag, direction, bracket = crossover(pt, grid)
        vals, flags = [], Counter()
        for b in range(N_BOOT):
            v, fl, _, _ = crossover(Db[b], grid)
            flags[fl] += 1
            if fl in ("interior", "on_grid"):
                vals.append(v)
        ci = None
        if len(vals) >= 2:
            lo, hi = np.percentile(vals, [2.5, 97.5])
            ci = [float(lo), float(hi)]
        lo_d, hi_d = np.percentile(Db, [2.5, 97.5], axis=0)
        return {
            "grid": grid, "mean_d_by_e": pt.tolist(),
            "ci95_d_by_e": [[float(a), float(b)] for a, b in zip(lo_d, hi_d)],
            "crossover": val, "flag": flag, "direction": direction, "bracket": bracket,
            "bracket_sign_check": (bracket is None) or (
                float(pt[grid.index(bracket[0])]) * float(pt[grid.index(bracket[1])]) <= 0),
            "crossover_ci95": ci,
            "n_resamples_with_crossover": len(vals),
            "frac_resamples_without_crossover": float(1 - len(vals) / N_BOOT),
            "resample_flags": dict(flags),
        }

    sign_main, sign_cap = {}, {}
    for n in nA:
        sb = sign_block(D, n)
        if sb is not None:
            sign_main[str(n)] = sb
        sc = sign_block(DC, n)
        if sc is not None:
            sign_cap[str(n)] = sc

    # ---- NB-specific excess ----
    excess_rows = []
    excess_store = {}
    for n in nA:
        for e in eA:
            if e == 0.0:
                continue
            ex = (NB(n, 0.0) - NB(n, e)) - (LR(n, 0.0) - LR(n, e))
            excess_store[("A", str(n), e)] = ex
            excess_rows.append({"arm": "A", "n": n, "e": e, "excess": boot_ci(ex, BI)})
    for n in ARMB_N:
        for e in ARMB_E:
            if n in nA and has_B(n, e):
                ex = (NB(n, 0.0) - NBB(n, e)) - (LR(n, 0.0) - LRB(n, e))
                excess_store[("B", str(n), e)] = ex
                excess_rows.append({"arm": "B", "n": n, "e": e, "excess": boot_ci(ex, BI)})

    # ---- mechanism rule (pre-set): f = Arm B excess / asymmetric excess at e = 0.30 ----
    mech = {}
    for n in ARMB_N:
        ka, kb = ("A", str(n), 0.30), ("B", str(n), 0.30)
        if ka in excess_store and kb in excess_store:
            a, b = excess_store[ka], excess_store[kb]
            f_pt = float(np.mean(b) / np.mean(a)) if np.mean(a) != 0 else None
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = b[BI].mean(axis=1) / a[BI].mean(axis=1)
            ratio = ratio[np.isfinite(ratio)]
            if f_pt is None:
                outcome = "undefined (asymmetric excess is zero)"
            elif f_pt >= 0.5:
                outcome = "marginal_shift"
            elif f_pt < 0.25:
                outcome = "word_likelihoods"
            else:
                outcome = "mixed"
            mech[str(n)] = {
                "f_point": f_pt, "f_ci95": (None if len(ratio) < 2 else
                                             [float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))]),
                "frac_resamples_f_ge_0.5": float(np.mean(ratio >= 0.5)) if len(ratio) else None,
                "frac_resamples_f_lt_0.25": float(np.mean(ratio < 0.25)) if len(ratio) else None,
                "asym_excess_e0.30": boot_ci(a, BI), "armB_excess_p0.35": boot_ci(b, BI),
                "rule_outcome": outcome,
            }
            if ("A", str(n), 0.10) in excess_store and ("B", str(n), 0.10) in excess_store:
                a10 = excess_store[("A", str(n), 0.10)]
                b10 = excess_store[("B", str(n), 0.10)]
                mech[str(n)]["descriptive_e0.10_f_point"] = (
                    float(np.mean(b10) / np.mean(a10)) if np.mean(a10) != 0 else None)

    # ---- realised flip rates ----
    flip_rows = []
    for n in nA:
        for e in eA:
            rs = [r for k, r in A.items() if k[0] == str(n) and k[1] == e]
            if not rs:
                continue
            ov = np.array([r["realised_flip"]["overall"] for r in rs])
            ps = np.array([r["realised_flip"]["pos"] for r in rs])
            ng = np.array([r["realised_flip"]["neg"] for r in rs])
            flip_rows.append({"n": n, "e": e, "n_draws": len(rs),
                              "overall_mean": float(ov.mean()), "overall_min": float(ov.min()),
                              "overall_max": float(ov.max()),
                              "pos_mean": float(ps.mean()), "pos_min": float(ps.min()),
                              "pos_max": float(ps.max()), "neg_mean": float(ng.mean()),
                              "neg_min": float(ng.min()), "neg_max": float(ng.max()),
                              "target_pos": min(1.5 * e, 1.0), "target_neg": 0.5 * e})

    # ---- edge hits ----
    edge_rows = []
    for store, arm in [(A, "A"), (B, "B")]:
        cells_k = sorted({(k[0], k[1]) for k in store}, key=lambda t: (n_sort_key("all" if t[0] == "all" else int(t[0])), t[1]))
        for (n, e) in cells_k:
            rs = [r for k, r in store.items() if k[0] == n and k[1] == e]
            ci_ = [r["lr"]["chosen_index"] for r in rs]
            ai_ = [r["nb"]["chosen_index"] for r in rs]
            edge_rows.append({"arm": arm, "n": (n if n == "all" else int(n)), "e": e, "n_draws": len(rs),
                              "LR_C_at_1e-2": int(sum(1 for i in ci_ if i == 0)),
                              "LR_C_at_1e2": int(sum(1 for i in ci_ if i == len(C_GRID) - 1)),
                              "LR_C_at_largest_grid_point_le_30": int(sum(1 for r in rs if cap_lr(r)[1] == int(np.flatnonzero(C_GRID <= C_CAP + 1e-9)[-1]))),
                              "NB_alpha_at_0.01": int(sum(1 for i in ai_ if i == 0)),
                              "NB_alpha_at_3.0": int(sum(1 for i in ai_ if i == len(ALPHA_GRID) - 1)),
                              "LR_convergence_warnings": int(sum(r["lr"]["n_convergence_warnings"] for r in rs))})

    # ---- checks ----
    checks = {}
    split = json.load(open(os.path.join(RES, "split.json")))
    checks["dataset_counts"] = {"rows": split["n_total"], "pos": split["n_pos_total"],
                                "neg": split["n_neg_total"], "pool": split["pool_size"],
                                "test": split["test_size"],
                                "rows_ok": split["n_total"] == POOL_N_EXPECT and split["n_pos_total"] == PER_CLASS_EXPECT,
                                "split_ok": split["pool_size"] == 8529 and split["test_size"] == 2133}
    # flip-rate check at e=0.10 (n=4000 if available, else the largest numeric n with e=0.10)
    num_ns = [n for n in nA if n != "all" and all((str(n), 0.10, s) in A for s in S)]
    n_chk = 4000 if 4000 in num_ns else (max(num_ns) if num_ns else None)
    if n_chk is not None:
        rs = [A[(str(n_chk), 0.10, s)] for s in S]
        ov = np.array([r["realised_flip"]["overall"] for r in rs])
        ps = np.array([r["realised_flip"]["pos"] for r in rs])
        ng = np.array([r["realised_flip"]["neg"] for r in rs])
        n_tr = rs[0]["n_train"]
        exp_sd = math.sqrt((n_tr / 2 * 0.15 * 0.85 + n_tr / 2 * 0.05 * 0.95)) / n_tr
        checks["flip_rate_e0.10"] = {
            "n": n_chk, "n_draws": len(rs),
            "overall_within_0.01_frac": float(np.mean(np.abs(ov - 0.10) <= 0.01)),
            "overall_sd_observed": float(ov.std(ddof=1)) if len(ov) > 1 else None,
            "overall_sd_binomial_expected": exp_sd,
            "pos_within_0.02_frac": float(np.mean(np.abs(ps - 0.15) <= 0.02)),
            "neg_within_0.02_frac": float(np.mean(np.abs(ng - 0.05) <= 0.02)),
            "note": "the plan's 0.01 overall tolerance is about 2 binomial SDs at this n; the observed SD is reported next to it",
        }
    checks["arm_B_share"] = {
        "draws": len(B), "feasible_draws": sum(1 for r in B.values() if r.get("feasible")),
        "all_share_exact": all(r.get("share_check", False) for r in B.values() if r.get("feasible")),
        "infeasible_draws": sum(1 for r in B.values() if not r.get("feasible")),
        "n_all_infeasible": "Arm B at n=all needs 0.65*8529=5544 negatives; pool has 4264 (not run)",
    }
    all_recs = list(A.values()) + list(B.values())
    finite_ok = all(np.isfinite(r["lr"]["test_acc"]) and np.isfinite(r["nb"]["test_acc"]) for r in all_recs)
    checks["nan_free"] = bool(finite_ok)
    checks["unit_errors"] = len(errors)
    checks["clean_baseline_sign"] = {}
    for n in nA:
        if all((str(n), 0.0, s) in A for s in S):
            d0 = D(n, 0.0)
            checks["clean_baseline_sign"][str(n)] = {
                "mean_LR_minus_NB": float(d0.mean()),
                "NB_ahead_on_clean_labels": bool(d0.mean() < 0),
                "mean_acc_LR": float(LR(n, 0.0).mean()), "mean_acc_NB": float(NB(n, 0.0).mean())}
    if 250 in nA:
        lr250, nb250 = LR(250, 0.0), NB(250, 0.0)
        checks["clean_n250_plausible_0.55_0.70"] = bool(
            0.55 <= lr250.mean() <= 0.70 and 0.55 <= nb250.mean() <= 0.70)
    checks["bootstrap_contains_point_at_e0"] = {}
    for n in nA:
        if all((str(n), 0.0, s) in A for s in S):
            bc = boot_ci(D(n, 0.0), BI)
            checks["bootstrap_contains_point_at_e0"][str(n)] = bool(bc["lo"] is None or bc["lo"] <= bc["mean"] <= bc["hi"])
    checks["sign_change_brackets_ok"] = {k: v["bracket_sign_check"] for k, v in sign_main.items()}
    checks["paired_inputs"] = ("both models are fitted inside one call on the same noisy label array "
                               "(noisy_label_sha1 stored once per draw) and the same train/test matrices")

    # ---- timing ----
    timing = {"sum_unit_seconds": float(np.sum(unit_secs)) if unit_secs else None,
              "n_units_ok": len(unit_secs), "n_units_error": len(errors),
              "mean_fit_seconds_per_draw_by_n": {}}
    for n in nA:
        ts = [r["fit_seconds"] for k, r in A.items() if k[0] == str(n)]
        if ts:
            timing["mean_fit_seconds_per_draw_by_n"][str(n)] = float(np.mean(ts))

    config = {
        "mode": mode, "dataset": G.get("dataset", split.get("source")),
        "n_list": nA, "e_list": eA, "seeds": S, "n_seeds": nS,
        "sign_grid": E_SIGN, "C_grid": [float(c) for c in C_GRID], "alpha_grid": ALPHA_GRID.tolist(),
        "C_cap_sensitivity": C_CAP, "bootstrap_resamples": N_BOOT,
        "deviations_and_choices": [
            "Test accuracy is stored for every LR C and NB alpha grid point (diagnostic only). The capped-at-30 "
            "sensitivity needs test accuracy at C<=30 under the inner-CV choice, which the plan's 'no refitting' "
            "wording cannot supply; selection never uses the test set.",
            "Training subsets are per-seed permutation prefixes: a balanced n draw is the first n/2 positives and "
            "first n/2 negatives of the seed's permutation, so draws are nested within a seed across n.",
            "Label-flip uniforms are one array per seed; flip sets are nested across e (threshold rule).",
            "The TF-IDF vocabulary and IDF are fit on the training texts of each draw (no labels), once per (n, seed) "
            "and reused across e; the test texts are transformed with that vectorizer.",
            "Bootstrap resample indices are drawn once per run and shared across all cells, so paired differences and "
            "excesses are resampled on the same seeds.",
            "Arm B clean subsample uses the same per-seed permutations, so the Arm B and clean balanced draws share items.",
            "Arm B at n=all is infeasible (negatives needed 5544 > 4264) and is logged, not run.",
            "Sign-change location is linear interpolation on the 9-point e grid; the crossover can be censored.",
            "Figures are plain matplotlib in one fixed house style; the aii-data-fig-gen skill was not available in this session.",
        ],
    }

    analysis = {
        "config": config, "checks": checks, "timing": timing,
        "accuracy_table": acc_rows, "sign_change": sign_main, "sign_change_capped_C30": sign_cap,
        "NB_specific_excess": excess_rows, "arm_B_mechanism_rule": mech,
        "realised_flip_rates": flip_rows, "edge_hits": edge_rows, "errors": errors,
    }
    fig_data = {"seeds": S, "n_list": nA, "e_list": eA, "accuracy": {}, "paired_diff": {},
                "sign_change": sign_main, "armB_bars": {}}
    for n in nA:
        fig_data["accuracy"][str(n)] = {str(e): {"LR": LR(n, e).tolist(), "NB": NB(n, e).tolist()} for e in eA}
        fig_data["paired_diff"][str(n)] = {str(e): D(n, e).tolist() for e in eA}
    for n in ARMB_N:
        for e in ARMB_E:
            ka, kb = ("A", str(n), e), ("B", str(n), e)
            if ka in excess_store and kb in excess_store:
                fig_data["armB_bars"][f"n={n},e={e}"] = {
                    "asym_excess": boot_ci(excess_store[ka], BI), "armB_excess": boot_ci(excess_store[kb], BI)}
    return analysis, fig_data, recs


def write_examples(recs):
    examples = []
    for r in sorted(recs, key=lambda r: (r["arm"], n_sort_key("all" if r["n"] == "all" else int(r["n"])), r["e"], r["seed"])):
        examples.append({
            "input": json.dumps({"arm": r["arm"], "n": r["n"], "e": r["e"], "seed": r["seed"],
                                 "n_train": r["n_train"]}),
            "output": json.dumps({
                "lr_test_acc": r["lr"]["test_acc"], "lr_chosen_C": r["lr"]["chosen_C"],
                "lr_edge": r["lr"]["edge"], "nb_test_acc": r["nb"]["test_acc"],
                "nb_chosen_alpha": r["nb"]["chosen_alpha"], "nb_edge": r["nb"]["edge"],
                "realised_flip": r.get("realised_flip"), "noisy_pos_share": r.get("noisy_pos_share"),
                "vocab_size": r.get("vocab_size")}),
            "predict_logreg_tfidf": f"{r['lr']['test_acc']:.4f}",
            "predict_multinomial_nb": f"{r['nb']['test_acc']:.4f}",
        })
    return examples


def make_figures(fig, figdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(figdir, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
        "axes.labelsize": 10, "legend.fontsize": 9, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"})
    COL_LR, COL_NB, COL_ASYM, COL_B = "#1f5fa8", "#c0392b", "#7f7f7f", "#4f8f2f"
    S = fig["seeds"]
    nl, el = fig["n_list"], fig["e_list"]
    S_arr = np.asarray(S)
    rng = np.random.default_rng(BOOT_STATE)
    BI = rng.integers(0, len(S), size=(N_BOOT, len(S)))

    def band(x):
        x = np.asarray(x, float)
        bm = x[BI].mean(axis=1) if len(x) > 1 else np.repeat(x.mean(), N_BOOT)
        return x.mean(), *np.percentile(bm, [2.5, 97.5])

    def label(n):
        return "n = all (8,529)" if n == "all" else f"n = {n}"

    # Figure 1: accuracy vs e
    fig1, axes = plt.subplots(2, 3, figsize=(11, 7.6), sharey=True)
    for ax, n in zip(axes.flat, nl):
        for name, col in [("LR", COL_LR), ("NB", COL_NB)]:
            m, lo, hi = zip(*[band(fig["accuracy"][str(n)][str(e)][name]) for e in el])
            ax.plot(el, m, "-o", color=col, ms=3.5, lw=1.4, label=("logistic regression" if name == "LR" else "naive Bayes"))
            ax.fill_between(el, lo, hi, color=col, alpha=0.18, lw=0)
        ax.axvline(0.0, color="#999999", lw=0.8, ls=":")
        ax.set_title(label(n))
        ax.set_xlabel("overall label-noise rate e")
    axes.flat[0].set_ylabel("test accuracy (clean)")
    if len(nl) < 6:
        axes.flat[len(nl)].set_axis_off()
    axes.flat[0].legend(loc="lower left", frameon=False)
    fig1.suptitle("Test accuracy versus asymmetric label noise (mean over seeds, 95% bootstrap band)")
    fig1.savefig(os.path.join(figdir, "fig1_accuracy_vs_noise.png"))
    plt.close(fig1)

    # Figure 2: paired difference vs e with crossover marker
    fig2, axes = plt.subplots(2, 3, figsize=(11, 7.8), sharey=False)
    for ax, n in zip(axes.flat, nl):
        dd = [band(fig["paired_diff"][str(n)][str(e)]) for e in el]
        m, lo, hi = zip(*dd)
        ax.plot(el, m, "-o", color="#333333", ms=3.5, lw=1.4)
        ax.fill_between(el, lo, hi, color="#333333", alpha=0.15, lw=0)
        ax.axhline(0, color=COL_ASYM, lw=1)
        sc = fig["sign_change"].get(str(n))
        if sc and sc["crossover"] is not None:
            ax.axvline(sc["crossover"], color="#8e44ad", lw=1.2, ls="--")
            if sc["crossover_ci95"]:
                ax.axvspan(sc["crossover_ci95"][0], sc["crossover_ci95"][1], color="#8e44ad", alpha=0.12, lw=0)
            ax.text(0.02, 0.92, f"crossover e = {sc['crossover']:.3f}", transform=ax.transAxes, fontsize=8, color="#8e44ad")
        elif sc:
            ax.text(0.02, 0.92, f"no crossover ({sc['flag']})", transform=ax.transAxes, fontsize=8, color="#8e44ad")
        ax.set_title(label(n))
        ax.set_xlabel("overall label-noise rate e")
    axes.flat[0].set_ylabel("accuracy LR minus NB")
    if len(nl) < 6:
        axes.flat[len(nl)].set_axis_off()
    fig2.suptitle("Paired difference (LR minus NB) versus noise; dashed line marks the sign change")
    fig2.savefig(os.path.join(figdir, "fig2_paired_difference_vs_noise.png"))
    plt.close(fig2)

    # Figure 3: NB-specific excess, asymmetric versus prior-only control
    keys = [k for k in fig["armB_bars"].keys()]
    if keys:
        fig3, ax = plt.subplots(figsize=(8, 4.5))
        width = 0.2
        xs = np.arange(len(keys))
        bars = [("asymmetric noise, e=0.10", "asym_excess", COL_ASYM), ("prior-only control, p=0.45", "armB_excess", COL_B)]
        for j, (lab, field, col) in enumerate(bars):
            vals = [fig["armB_bars"][k][field] for k in keys]
            mm = np.array([v["mean"] for v in vals])
            lo = np.array([v["lo"] if v["lo"] is not None else v["mean"] for v in vals])
            hi = np.array([v["hi"] if v["hi"] is not None else v["mean"] for v in vals])
            ax.bar(xs + (j - 0.5) * width * 2, mm, width=width * 1.8, color=col, label=lab)
            ax.errorbar(xs + (j - 0.5) * width * 2, mm, yerr=[mm - lo, hi - mm], fmt="none", ecolor="#222222", capsize=3)
        ax.axhline(0, color="#333333", lw=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels([k.replace(",", ", ") for k in keys])
        ax.set_ylabel("NB-specific excess (accuracy drop)")
        ax.legend(frameon=False, loc="upper right")
        ax.set_title("Prior-only control versus asymmetric noise (bars: mean; whiskers: 95% bootstrap)")
        fig3.savefig(os.path.join(figdir, "fig3_armB_vs_asymmetric_excess.png"))
        plt.close(fig3)


def analyze_and_write(mode):
    analysis, fig_data, recs = analyze(mode)
    out_name = f"{mode}_method_out.json"
    out = {
        "metadata": {
            "artifact": "Where small label noise flips the winner",
            "mode": mode,
            "question": "Does small asymmetric label noise change which of logistic regression (TF-IDF) "
                        "or multinomial naive Bayes generalises better on Rotten Tomatoes sentence polarity?",
            "method_script": "method.py",
            "dataset": G.get("dataset", "cornell-movie-review-data/rotten_tomatoes"),
        },
        "datasets": [{"dataset": "rotten_tomatoes_draws", "examples": write_examples(recs)}],
        "analysis": analysis,
    }
    with open(os.path.join(WD, out_name), "w") as f:
        json.dump(to_py(out), f, indent=1)
    with open(os.path.join(RES, f"{mode}_figure_data.json"), "w") as f:
        json.dump(to_py(fig_data), f)
    if mode == "full":
        make_figures(fig_data, os.path.join(RES, "figures"))
        with open(os.path.join(RES, "figure_data.json"), "w") as f:
            json.dump(to_py(fig_data), f)
    log(f"wrote {out_name} ({len(recs)} draw records, {len(analysis['errors'])} unit errors)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["preview", "mini", "full"], required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    init_data()
    write_split()
    if not args.analyze_only:
        run_mode(args.mode, args.workers)
    analyze_and_write(args.mode)


if __name__ == "__main__":
    main()
