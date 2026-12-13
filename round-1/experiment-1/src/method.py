#!/usr/bin/env python3
"""Label noise and which text classifier wins (Rotten Tomatoes, CPU only).

Stages (run in order, each reads the previous stage's files):
  data      : load the pooled corpus, fixed stratified split, test-label hash
  grid      : per (n, seed) fit LR, NB, NB_counts (reference), majority over all noise rates
  control   : LR with C fixed at its clean optimum per n (LR_fixedC) and its paired fits
  analyze   : paired differences, bootstrap CIs, crossing noise rates, clean baselines, collapse test
  figures   : accuracy-vs-n and accuracy-vs-effective-n figures
  all       : run every stage
  smoke     : reduced grid for timing and sanity checks (writes under scratch/smoke)

Models
  LR         LogisticRegression(L2) on TF-IDF uni+bigrams, C tuned by 3-fold inner CV on noisy labels
  NB         MultinomialNB on TF-IDF uni+bigrams, alpha tuned by the same inner CV
  LR_fixedC  LR with C fixed to the per-n clean optimum (no inner CV), control for the tuning protocol
  NB_counts  MultinomialNB on raw count uni+bigrams, reference only (same inner CV)
  majority   DummyClassifier(most_frequent) fit on the noisy training labels (accuracy floor)
"""
import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

WS = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(WS, "results")
FIG = os.path.join(WS, "figures")
SCR = os.path.join(WS, "scratch")

ALL_N = "ALL"  # the whole training pool (8529 items)
NS = [250, 1000, 4000, ALL_N]
ES = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
SEEDS = list(range(20))
C_GRID = [float(c) for c in np.logspace(-2, 2, 5)]  # 0.01 .. 100
ALPHA_GRID = [0.01, 0.1, 0.3, 1.0, 3.0]
N_BOOT = 2000
MODELS = ["LR", "NB", "LR_fixedC", "NB_counts", "majority"]


def _p(*parts):
    return os.path.join(*parts)


def ensure_dirs():
    for d in (RES, FIG, SCR):
        os.makedirs(d, exist_ok=True)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------- data
def load_pool():
    from datasets import concatenate_datasets, load_dataset

    ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
    pool = concatenate_datasets([ds["train"], ds["validation"], ds["test"]])
    df = pd.DataFrame(
        {"idx": np.arange(len(pool)), "text": list(pool["text"]), "label": np.asarray(pool["label"], dtype=int)}
    )
    assert len(df) == 10662, len(df)
    counts = df["label"].value_counts().to_dict()
    assert counts == {0: 5331, 1: 5331}, counts
    return df


def test_label_hash(labels):
    return hashlib.sha256(np.asarray(labels, dtype=np.int64).tobytes()).hexdigest()


def stage_data(smoke=False):
    out = SCR if smoke else RES
    os.makedirs(out, exist_ok=True)
    df = load_pool()
    train_idx, test_idx = train_test_split(
        df["idx"].values, test_size=0.2, stratify=df["label"].values, random_state=0
    )
    train_idx = np.sort(train_idx)
    test_idx = np.sort(test_idx)
    assert len(test_idx) == 2133, len(test_idx)
    assert len(train_idx) == 8529, len(train_idx)
    assert len(set(train_idx) & set(test_idx)) == 0
    assert len(set(train_idx) | set(test_idx)) == 10662
    h = test_label_hash(df.loc[test_idx, "label"].values)
    h2 = test_label_hash(load_pool().set_index("idx").loc[test_idx, "label"].values)
    assert h == h2, "test-label hash unstable across loads"
    df.to_csv(_p(out, "pool.csv"), index=False)
    with open(_p(out, "test_idx.json"), "w") as f:
        json.dump([int(i) for i in test_idx], f)
    with open(_p(out, "train_pool_idx.json"), "w") as f:
        json.dump([int(i) for i in train_idx], f)
    with open(_p(out, "test_label_hash.txt"), "w") as f:
        f.write(f"sha256(int64 clean test labels, test_idx order) = {h}\n")
    log(f"data ok: pool=10662 test=2133 train_pool=8529 hash={h[:16]}...")
    return df, train_idx, test_idx


def load_split(out=RES):
    df = pd.read_csv(_p(out, "pool.csv"), keep_default_na=False)
    with open(_p(out, "test_idx.json")) as f:
        test_idx = np.array(json.load(f))
    with open(_p(out, "train_pool_idx.json")) as f:
        train_idx = np.array(json.load(f))
    return df, train_idx, test_idx


# ---------------------------------------------------------------- helpers
def stratified_subset(train_idx, labels, n, seed):
    """Stratified draw of n training items from the pool with RandomState(seed)."""
    if n == ALL_N:
        return np.array(train_idx, copy=True)
    rng = np.random.RandomState(seed)
    parts = []
    for c in (0, 1):
        cls = train_idx[labels[train_idx] == c]
        parts.append(rng.choice(cls, size=n // 2, replace=False))
    sub = np.concatenate(parts)
    rng.shuffle(sub)
    return sub


def flip_mask(n_items, seed):
    """Nested common-random-numbers draw: item i flips at noise rate e iff u_i < e."""
    u = np.random.RandomState(1000 + seed).uniform(size=n_items)
    return u


def noisy_labels(y, u, e):
    mask = u < e
    return np.where(mask, 1 - y, y), mask


def make_splits(y_noisy, seed):
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y_noisy)), y_noisy))


def inner_cv_select(make_model, grid, X, y, splits):
    """Pick the grid value with the highest mean inner-CV accuracy; ties go to the earlier (smaller) value."""
    scores = []
    for g in grid:
        accs = []
        for tr, va in splits:
            m = make_model(g).fit(X[tr], y[tr])
            accs.append(accuracy_score(y[va], m.predict(X[va])))
        scores.append(float(np.mean(accs)))
    scores = np.array(scores)
    assert np.all(np.isfinite(scores)), "non-finite inner CV score"
    i = int(np.argmax(scores))
    return grid[i], float(scores[i])


def fit_model(name, param, Xtr, ytr, Xte, yte):
    t0 = time.time()
    if name == "LR":
        m = LogisticRegression(C=param, penalty="l2", max_iter=2000)
    elif name in ("NB", "NB_counts"):
        m = MultinomialNB(alpha=param)
    else:
        raise ValueError(name)
    m.fit(Xtr, ytr)
    pred = m.predict(Xte)
    return float(accuracy_score(yte, pred)), pred, time.time() - t0


# ---------------------------------------------------------------- grid worker (phase A)
def grid_job(args):
    """All noise rates for one (n, seed). Features depend only on (n, seed), so they are built once."""
    n_req, seed, es, df_path, out_dir = args
    df = pd.read_csv(df_path, keep_default_na=False)
    labels = df["label"].values.astype(int)
    texts = df["text"].values
    train_idx = np.array(json.load(open(_p(out_dir, "train_pool_idx.json"))))
    test_idx = np.array(json.load(open(_p(out_dir, "test_idx.json"))))

    sub = stratified_subset(train_idx, labels, n_req, seed)
    n = len(sub)
    y_clean = labels[sub]
    y_test = labels[test_idx]
    u = flip_mask(n, seed)

    # features: fit on the subset texts only; labels are not used.
    tf = TfidfVectorizer(ngram_range=(1, 2))
    Xtr = tf.fit_transform(texts[sub])
    Xte = tf.transform(texts[test_idx])
    cv = CountVectorizer(ngram_range=(1, 2))
    Ctr = cv.fit_transform(texts[sub])
    Cte = cv.transform(texts[test_idx])

    rows, clean_preds = [], {}
    for e in es:
        y_e, mask = noisy_labels(y_clean, u, e)
        realised = float(mask.mean())
        splits = make_splits(y_e, seed)

        # LR (TF-IDF), tuned C
        t0 = time.time()
        c_best, cv_lr = inner_cv_select(lambda c: LogisticRegression(C=c, penalty="l2", max_iter=2000), C_GRID, Xtr, y_e, splits)
        acc, pred, _ = fit_model("LR", c_best, Xtr, y_e, Xte, y_test)
        rows.append(dict(n=n, seed=seed, e=e, realised_flip=realised, model="LR", chosen_param=c_best,
                         inner_cv_mean=cv_lr, test_acc=acc, fit_seconds=time.time() - t0))
        if e == 0.0:
            clean_preds["LR"] = (pred == y_test).astype(np.int8)

        # NB (TF-IDF), tuned alpha
        t0 = time.time()
        a_best, cv_nb = inner_cv_select(lambda a: MultinomialNB(alpha=a), ALPHA_GRID, Xtr, y_e, splits)
        acc, pred, _ = fit_model("NB", a_best, Xtr, y_e, Xte, y_test)
        rows.append(dict(n=n, seed=seed, e=e, realised_flip=realised, model="NB", chosen_param=a_best,
                         inner_cv_mean=cv_nb, test_acc=acc, fit_seconds=time.time() - t0))
        if e == 0.0:
            clean_preds["NB"] = (pred == y_test).astype(np.int8)

        # NB on counts (reference only)
        t0 = time.time()
        a_c, cv_c = inner_cv_select(lambda a: MultinomialNB(alpha=a), ALPHA_GRID, Ctr, y_e, splits)
        acc, pred, _ = fit_model("NB_counts", a_c, Ctr, y_e, Cte, y_test)
        rows.append(dict(n=n, seed=seed, e=e, realised_flip=realised, model="NB_counts", chosen_param=a_c,
                         inner_cv_mean=cv_c, test_acc=acc, fit_seconds=time.time() - t0))

        # majority-class floor from the noisy training labels
        t0 = time.time()
        dm = DummyClassifier(strategy="most_frequent").fit(Xtr, y_e)
        acc_m = float(accuracy_score(y_test, dm.predict(Xte)))
        rows.append(dict(n=n, seed=seed, e=e, realised_flip=realised, model="majority", chosen_param=float(dm.classes_[0]),
                         inner_cv_mean=np.nan, test_acc=acc_m, fit_seconds=time.time() - t0))
        log(f"  n={n} seed={seed} e={e:.2f} flip={realised:.3f} LR C={c_best:g} acc={rows[-4]['test_acc']:.4f}"
            f" NB a={a_best:g} acc={rows[-3]['test_acc']:.4f} NBcounts acc={rows[-2]['test_acc']:.4f}")

    if clean_preds:
        np.savez_compressed(_p(out_dir, f"clean_correct_n{n}_seed{seed}.npz"),
                            LR=clean_preds["LR"], NB=clean_preds["NB"])
    return rows


# ---------------------------------------------------------------- control worker (phase B)
def control_job(args):
    """LR with C fixed to the per-n clean optimum (no inner CV), and the same noisy draws."""
    n_req, seed, es, c_fixed, df_path, out_dir = args
    df = pd.read_csv(df_path, keep_default_na=False)
    labels = df["label"].values.astype(int)
    texts = df["text"].values
    train_idx = np.array(json.load(open(_p(out_dir, "train_pool_idx.json"))))
    test_idx = np.array(json.load(open(_p(out_dir, "test_idx.json"))))
    sub = stratified_subset(train_idx, labels, n_req, seed)
    n = len(sub)
    y_clean = labels[sub]
    y_test = labels[test_idx]
    u = flip_mask(n, seed)
    tf = TfidfVectorizer(ngram_range=(1, 2))
    Xtr = tf.fit_transform(texts[sub])
    Xte = tf.transform(texts[test_idx])
    rows = []
    for e in es:
        y_e, mask = noisy_labels(y_clean, u, e)
        t0 = time.time()
        acc, _, _ = fit_model("LR", c_fixed, Xtr, y_e, Xte, y_test)
        rows.append(dict(n=n, seed=seed, e=e, realised_flip=float(mask.mean()), model="LR_fixedC",
                         chosen_param=c_fixed, inner_cv_mean=np.nan, test_acc=acc, fit_seconds=time.time() - t0))
    return rows


def run_pool(fn, jobs, procs):
    with Pool(processes=procs, maxtasksperchild=1) as pool:
        results = []
        for k, r in enumerate(pool.imap_unordered(fn, jobs), 1):
            results.append(r)
            log(f"  job {k}/{len(jobs)} done")
    return [row for rows in results for row in rows]


def stage_grid(smoke=False, ns=None, seeds=None, es=None, procs=6):
    out = SCR if smoke else RES
    ns = NS if ns is None else ns
    seeds = SEEDS if seeds is None else seeds
    es = ES if es is None else es
    df_path = _p(out, "pool.csv")
    jobs = [(n, s, es, df_path, out) for n in ns for s in seeds]
    log(f"phase A: {len(jobs)} (n, seed) jobs x {len(es)} noise rates, {procs} processes")
    t0 = time.time()
    rows = run_pool(grid_job, jobs, procs)
    per = pd.DataFrame(rows)
    per.to_csv(_p(out, "per_draw_phaseA.csv"), index=False)
    log(f"phase A finished in {time.time() - t0:.0f}s")
    return per


def stage_control(per, smoke=False, ns=None, seeds=None, es=None, procs=6):
    out = SCR if smoke else RES
    ns = NS if ns is None else ns
    seeds = SEEDS if seeds is None else seeds
    es = ES if es is None else es
    # clean-optimum C per n: median over seeds of the chosen C at e=0, rounded to the grid (in log space)
    c_fixed = {}
    for n in ns:
        sub = per[(per["model"] == "LR") & (per["e"] == 0.0) & (per["n"] == n_actual(n))]
        logc = np.median(np.log10(sub["chosen_param"].astype(float).values))
        grid_log = np.log10(C_GRID)
        c_fixed[n] = float(C_GRID[int(np.argmin(np.abs(grid_log - logc)))])
    log(f"C_fixed per n: {c_fixed}")
    df_path = _p(out, "pool.csv")
    jobs = [(n, s, es, c_fixed[n], df_path, out) for n in ns for s in seeds]
    t0 = time.time()
    rows = run_pool(control_job, jobs, procs)
    ctrl = pd.DataFrame(rows)
    full = pd.concat([per, ctrl], ignore_index=True)
    full.to_csv(_p(out, "per_draw.csv"), index=False)
    with open(_p(out, "c_fixed.json"), "w") as f:
        json.dump({str(k): v for k, v in c_fixed.items()}, f, indent=2)
    log(f"control finished in {time.time() - t0:.0f}s; per_draw.csv has {len(full)} rows")
    return full


def n_actual(n):
    return 8529 if n == ALL_N else n


# ---------------------------------------------------------------- analysis
def bootstrap_ci(values, rng, n_boot=N_BOOT, stat=np.mean):
    values = np.asarray(values, dtype=float)
    k = len(values)
    bs = np.array([stat(values[rng.randint(0, k, k)]) for _ in range(n_boot)])
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def crossing_from_curve(md, es):
    """md: mean paired difference d = acc_A - acc_B along the noise grid es.

    Returns (status, value): 'censored' if the sign at e=0 equals the sign at the largest e (no sign change
    on the grid); otherwise 'value' with the first linear-interpolated zero of md between adjacent grid points.
    """
    s = md >= 0
    if s[0] == s[-1]:
        return "censored", None
    for k in range(len(md) - 1):
        if s[k] != s[k + 1]:
            e_a, e_b, d_a, d_b = es[k], es[k + 1], md[k], md[k + 1]
            return "value", float(e_a + (0 - d_a) * (e_b - e_a) / (d_b - d_a))
    return "censored", None


def acc_array(per, model, ns, es, seeds):
    """A[n_index, e_index, seed_index] accuracy."""
    A = np.full((len(ns), len(es), len(seeds)), np.nan)
    sub = per[per["model"] == model]
    for i, n in enumerate(ns):
        for j, e in enumerate(es):
            for k, s in enumerate(seeds):
                r = sub[(sub["n"] == n_actual(n)) & (np.isclose(sub["e"], e)) & (sub["seed"] == s)]
                assert len(r) == 1, (model, n, e, s, len(r))
                A[i, j, k] = float(r["test_acc"].iloc[0])
    return A


def stage_analyze(smoke=False, ns=None, seeds=None, es=None):
    out = SCR if smoke else RES
    ns = NS if ns is None else ns
    seeds = SEEDS if seeds is None else seeds
    es = ES if es is None else es
    per = pd.read_csv(_p(out, "per_draw.csv"))
    rng = np.random.RandomState(20260101)
    A = {m: acc_array(per, m, ns, es, seeds) for m in ["LR", "NB", "LR_fixedC", "NB_counts", "majority"]}
    es_arr = np.array(es)
    ns_actual = [n_actual(n) for n in ns]
    S = len(seeds)

    # --- paired differences and CIs (LR - NB; control LR_fixedC - NB)
    rows = []
    cross = {}
    for pair_name, (ma, mb) in {"LR_minus_NB": ("LR", "NB"), "LR_fixedC_minus_NB": ("LR_fixedC", "NB")}.items():
        D = A[ma] - A[mb]  # n, e, seed
        cross[pair_name] = {}
        for i, n in enumerate(ns):
            md = D[i].mean(axis=1)
            lo, hi = [], []
            for j in range(len(es)):
                l, h = bootstrap_ci(D[i, j], rng)
                lo.append(l)
                hi.append(h)
            if pair_name == "LR_minus_NB":
                for j, e in enumerate(es):
                    rows.append(dict(n=n_actual(n), e=e, mean_diff_LR_minus_NB=md[j], ci_low=lo[j], ci_high=hi[j],
                                     n_seeds=S, mean_acc_LR=A["LR"][i, j].mean(), mean_acc_NB=A["NB"][i, j].mean()))
            # crossings with seed-level bootstrap (resample seeds jointly across all e)
            status, val = crossing_from_curve(md, es)
            vals, n_cens = [], 0
            for _ in range(N_BOOT):
                idx = rng.randint(0, S, S)
                st, v = crossing_from_curve(D[i][:, idx].mean(axis=1), es)
                if st == "censored":
                    n_cens += 1
                else:
                    vals.append(v)
            ci = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) >= 0.5 * N_BOOT else (None, None)
            cross[pair_name][str(n_actual(n))] = dict(
                status=status, crossing_noise_rate=val, ci_low=ci[0], ci_high=ci[1],
                boot_censored_fraction=n_cens / N_BOOT, n_seeds=S,
                mean_diff_by_e={str(e): float(m) for e, m in zip(es, md)},
                note=("no sign change on the grid: censored, no value reported" if status == "censored"
                      else "first zero of mean difference, linear interpolation"),
            )
    pd.DataFrame(rows).to_csv(_p(out, "paired_diff.csv"), index=False)
    with open(_p(out, "crossings.json"), "w") as f:
        json.dump(cross, f, indent=2)

    # --- clean baselines per n (e = 0)
    base_rows = []
    for i, n in enumerate(ns):
        row = dict(n=n_actual(n), n_seeds=S)
        for m in ["LR", "NB", "LR_fixedC", "majority", "NB_counts"]:
            v = A[m][i, 0]
            lo, hi = bootstrap_ci(v, rng)
            row[f"{m}_mean"] = float(v.mean())
            row[f"{m}_ci_low"] = lo
            row[f"{m}_ci_high"] = hi
        # paired bootstrap over the 2133 fixed test items for LR - NB at clean labels
        diffs = []
        for s in seeds:
            f = _p(out, f"clean_correct_n{n_actual(n)}_seed{s}.npz")
            z = np.load(f)
            diffs.append(z["LR"].astype(float) - z["NB"].astype(float))
        dmat = np.mean(np.stack(diffs), axis=0)  # per test item, averaged over seeds
        item_lo, item_hi = bootstrap_ci(dmat, rng)
        row["LR_minus_NB_clean_item_boot_low"] = item_lo
        row["LR_minus_NB_clean_item_boot_high"] = item_hi
        row["LR_minus_NB_clean_seed_mean"] = float(A["LR"][i, 0].mean() - A["NB"][i, 0].mean())
        base_rows.append(row)
    pd.DataFrame(base_rows).to_csv(_p(out, "clean_baselines.csv"), index=False)

    # --- reference: count-based NB next to TF-IDF NB (paired diff per n, e)
    ref = []
    for i, n in enumerate(ns):
        for j, e in enumerate(es):
            dd = A["NB_counts"][i, j] - A["NB"][i, j]
            lo, hi = bootstrap_ci(dd, rng)
            ref.append(dict(n=n_actual(n), e=e, NB_counts_mean=A["NB_counts"][i, j].mean(), NB_tfidf_mean=A["NB"][i, j].mean(),
                            diff_NBcounts_minus_NBtfidf=dd.mean(), ci_low=lo, ci_high=hi, n_seeds=S))
    pd.DataFrame(ref).to_csv(_p(out, "reference_nb_counts.csv"), index=False)

    # --- collapse test: quadratic fit in log10(n) vs log10(n_eff), n_eff = n (1-2e)^2
    def rms_fit(x, y):
        c = np.polyfit(x, y, 2)
        r = y - np.polyval(c, x)
        return float(np.sqrt(np.mean(r ** 2)))

    NN = np.array([n_actual(n) for n in ns], dtype=float)
    X_raw = np.log10(NN[:, None] * np.ones((1, len(es))))
    X_eff = np.log10(NN[:, None] * ((1 - 2 * es_arr[None, :]) ** 2))
    neff_flag = (NN[:, None] * ((1 - 2 * es_arr[None, :]) ** 2)) < 100

    def collapse_stat(Am, seed_idx, drop_flag=False):
        cell = Am[:, :, seed_idx].mean(axis=2)
        xr, xe, y = X_raw.ravel(), X_eff.ravel(), cell.ravel()
        if drop_flag:
            keep = ~neff_flag.ravel()
            xr, xe, y = xr[keep], xe[keep], y[keep]
        r_raw, r_eff = rms_fit(xr, y), rms_fit(xe, y)
        return r_raw, r_eff, r_raw - r_eff

    collapse = {"definition": {
        "x_raw": "log10(n)", "x_eff": "log10(n*(1-2e)^2)", "fit": "one quadratic in x to all (n,e) cells of a model",
        "statistic": "RMS_raw minus RMS_eff (positive means the effective-size axis fits better)",
        "bootstrap": f"{N_BOOT} resamples of seeds (jointly across all cells), refit both axes",
        "supported": "eff residual smaller and CI excludes zero for both models",
        "low_information_cells": "n_eff < 100 (flagged, included in the primary fit as specified)"}, "models": {}}
    for m in ["LR", "NB"]:
        Am = A[m]
        r_raw, r_eff, stat = collapse_stat(Am, np.arange(S))
        bs = []
        for _ in range(N_BOOT):
            idx = rng.randint(0, S, S)
            bs.append(collapse_stat(Am, idx)[2])
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        r2 = collapse_stat(Am, np.arange(S), drop_flag=True)
        collapse["models"][m] = dict(RMS_raw=r_raw, RMS_eff=r_eff, statistic=stat, ci_low=lo, ci_high=hi,
                                     supported=bool(stat > 0 and lo > 0), n_seeds=S,
                                     sensitivity_excluding_flagged_cells=dict(RMS_raw=r2[0], RMS_eff=r2[1], statistic=r2[2]))
    collapse["supported_both_models"] = all(v["supported"] for v in collapse["models"].values())
    with open(_p(out, "collapse.json"), "w") as f:
        json.dump(collapse, f, indent=2)
    log("analysis written: paired_diff.csv, crossings.json, clean_baselines.csv, collapse.json, reference_nb_counts.csv")
    return A


def stage_hash_check(smoke=False):
    out = SCR if smoke else RES
    df, _, test_idx = load_split(out)
    h = test_label_hash(df.set_index("idx").loc[test_idx, "label"].values)
    with open(_p(out, "test_label_hash.txt")) as f:
        saved = f.readline().strip().split("= ")[-1]
    assert h == saved, "test labels changed during the run"
    with open(_p(out, "test_label_hash.txt"), "a") as f:
        f.write(f"re-checked after the full run: {h} (match: {h == saved})\n")
    log(f"test label hash check passed: {h[:16]}...")


# ---------------------------------------------------------------- figures
def stage_figures(smoke=False, ns=None, seeds=None, es=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = SCR if smoke else RES
    fig_dir = _p(SCR, "fig") if smoke else FIG
    os.makedirs(fig_dir, exist_ok=True)
    ns = NS if ns is None else ns
    seeds = SEEDS if seeds is None else seeds
    es = ES if es is None else es
    per = pd.read_csv(_p(out, "per_draw.csv"))
    base = pd.read_csv(_p(out, "clean_baselines.csv"))
    rng = np.random.RandomState(7)
    models = {"LR": ("LR (TF-IDF)", "#1f5fa8"), "NB": ("NB (TF-IDF)", "#c4572e")}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # accuracy vs n at three noise rates, both models with bootstrap bands and clean baseline
    show_e = [0.0, 0.15, 0.30]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    xs = np.array([n_actual(n) for n in ns])
    for ax, e in zip(axes, show_e):
        for m, (label, col) in models.items():
            mu, lo, hi = [], [], []
            for n in ns:
                v = per[(per["model"] == m) & (per["n"] == n_actual(n)) & np.isclose(per["e"], e)]["test_acc"].values
                mu.append(v.mean())
                l, h = bootstrap_ci(v, rng, n_boot=1000)
                lo.append(l)
                hi.append(h)
            ax.plot(xs, mu, marker="o", color=col, label=label)
            ax.fill_between(xs, lo, hi, color=col, alpha=0.2)
        maj_mu = [per[(per["model"] == "majority") & (per["n"] == n_actual(n)) & np.isclose(per["e"], e)]["test_acc"].mean()
                  for n in ns]
        ax.plot(xs, maj_mu, color="grey", ls=":", lw=1, label="majority-class floor")
        ax.set_xscale("log")
        ax.set_title(f"training label flip rate e = {e:.2f}")
        ax.set_xlabel("training set size n (log scale)")
        ax.set_xticks(xs)
        ax.set_xticklabels([str(x) for x in xs])
    axes[0].set_ylabel("test accuracy (clean labels)")
    axes[0].legend(frameon=False, loc="lower right", fontsize=8)
    fig.suptitle(f"Test accuracy vs training size; bands = 95% bootstrap over {len(seeds)} seeds", fontsize=11)
    fig.tight_layout()
    fig.savefig(_p(fig_dir, "accuracy_vs_n.png"), dpi=150)
    plt.close(fig)

    # accuracy vs effective size n(1-2e)^2, all cells, both models, quadratic fit per model
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m, (label, col) in models.items():
        xe, y, flag = [], [], []
        for n in ns:
            for e in es:
                v = per[(per["model"] == m) & (per["n"] == n_actual(n)) & np.isclose(per["e"], e)]["test_acc"].values
                xe.append(np.log10(n_actual(n) * (1 - 2 * e) ** 2))
                y.append(v.mean())
                flag.append(n_actual(n) * (1 - 2 * e) ** 2 < 100)
        xe, y, flag = np.array(xe), np.array(y), np.array(flag)
        ax.scatter(xe[~flag], y[~flag], color=col, label=f"{label} cells", s=28)
        ax.scatter(xe[flag], y[flag], facecolors="none", edgecolors=col, s=28, label=f"{label} n_eff<100 (flagged)")
        c = np.polyfit(xe, y, 2)
        grid = np.linspace(xe.min(), xe.max(), 200)
        ax.plot(grid, np.polyval(c, grid), color=col, lw=1, alpha=0.7)
    ax.set_xlabel("log10 effective size n(1-2e)^2")
    ax.set_ylabel("mean test accuracy over seeds")
    ax.set_title("Learning curves against effective size (one quadratic per model)")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(_p(fig_dir, "accuracy_vs_neff.png"), dpi=150)
    plt.close(fig)
    log(f"figures written to {fig_dir}")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["data", "grid", "control", "analyze", "figures", "hash", "all", "smoke"])
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--seeds", type=int, default=20, help="use seeds 0..k-1 (20 = full design)")
    args = ap.parse_args()
    ensure_dirs()
    seeds = list(range(args.seeds))
    t0 = time.time()
    if args.stage in ("data", "all"):
        stage_data()
    if args.stage in ("grid", "all"):
        per = stage_grid(seeds=seeds, procs=args.procs)
    if args.stage in ("control", "all"):
        if args.stage == "control":
            per = pd.read_csv(_p(RES, "per_draw_phaseA.csv"))
        stage_control(per, seeds=seeds, procs=args.procs)
    if args.stage in ("analyze", "all"):
        stage_analyze(seeds=seeds)
    if args.stage in ("figures", "all"):
        stage_figures(seeds=seeds)
    if args.stage in ("hash", "all"):
        stage_hash_check()
    log(f"stage {args.stage} finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
