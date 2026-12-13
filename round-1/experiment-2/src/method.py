#!/usr/bin/env python3
"""Class-conditional label noise vs. naive Bayes and logistic regression on Rotten Tomatoes.

Design (see README.md):
  * corpus: cornell-movie-review-data/rotten_tomatoes, train+validation+test concatenated (10,662 items)
  * one fixed stratified 20% test split (seed 0), test labels always clean
  * training sets: stratified 50/50 subsamples of the 8,529-item pool at n = 250, 1000, 4000, and all
  * label noise on training labels only, three arms: symmetric, asymmetric (1.5e / 0.5e),
    mirror_asymmetric (0.5e / 1.5e); e in {0.05, 0.10, 0.20, 0.30}; plus a clean (e = 0) arm
  * models: TF-IDF(1-2 grams) + logistic regression (C tuned), TF-IDF + multinomial NB (alpha tuned),
    and NB with fit_prior=False as a diagnostic; all tuned by the same 3-fold stratified inner CV on the
    (noisy) training labels, refit on the full training set
  * one job per (seed, n); each job writes results/raw/seed{SS}_n{NN}.json, so the run is resumable

Usage:
  python method.py --seeds 20 --workers 4 --out results/raw
  python method.py --seeds 2 --n-list 250 1000 --e-list 0.0 0.30 --out scratch/smoke   (smoke test)
"""
import argparse
import hashlib
import json
import os
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from multiprocessing import get_context

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- configuration (fixed by the plan)
DATASET_ID = "cornell-movie-review-data/rotten_tomatoes"
N_TOTAL = 10662
N_PER_CLASS = 5331
TEST_FRAC = 0.20
SPLIT_SEED = 0
N_LIST_DEFAULT = [250, 1000, 4000, None]          # None = all of the training pool (8,529 items)
E_LIST_DEFAULT = [0.05, 0.10, 0.20, 0.30]
ARMS = ["symmetric", "asymmetric", "mirror_asymmetric"]
# (flip multiplier for 1->0, flip multiplier for 0->1); the flip probability is multiplier * e
ARM_MULT = {"symmetric": (1.0, 1.0), "asymmetric": (1.5, 0.5), "mirror_asymmetric": (0.5, 1.5)}
C_GRID = [0.1, 0.3, 1, 3, 10, 30]
ALPHA_GRID = [0.01, 0.03, 0.1, 0.3, 1, 3]
INNER_FOLDS = 3
MODELS = ["LR", "NB", "NB_noprior"]

# globals filled in the parent before the worker pool is forked
POOL_TEXT = None
POOL_Y = None
TEST_TEXT = None
TEST_Y = None
TEST_LABEL_SHA256 = None


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def load_corpus():
    """Load the corpus from HuggingFace, check its counts, and return the pooled arrays."""
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID)
    texts, labels = [], []
    for split in ["train", "validation", "test"]:
        texts.extend(ds[split]["text"])
        labels.extend(ds[split]["label"])
    texts = np.asarray(texts, dtype=object)
    labels = np.asarray(labels, dtype=np.int64)
    assert len(texts) == N_TOTAL, f"expected {N_TOTAL} items, got {len(texts)}"
    assert int((labels == 1).sum()) == N_PER_CLASS and int((labels == 0).sum()) == N_PER_CLASS, \
        f"class counts differ: pos={(labels == 1).sum()} neg={(labels == 0).sum()}"
    return texts, labels


def make_split(texts, labels):
    """One fixed stratified 20% test split; the test labels are never noised."""
    idx = np.arange(len(texts))
    pool_idx, test_idx = train_test_split(idx, test_size=TEST_FRAC, stratify=labels, random_state=SPLIT_SEED)
    pool_idx = np.sort(pool_idx)
    test_idx = np.sort(test_idx)
    sha = hashlib.sha256(("\n".join(f"{i}:{labels[i]}" for i in test_idx)).encode()).hexdigest()
    return pool_idx, test_idx, sha


def flip_labels(y, arm, e, u):
    """Class-conditional flips of binary labels.

    u is one uniform draw per training item, shared across arms and noise levels (common random
    numbers), so that flip sets are nested in e and paired across arms.
    Returns noisy labels and the realised flip indicator.
    """
    if arm == "clean" or e == 0:
        return y.copy(), np.zeros(len(y), dtype=bool)
    f10, f01 = ARM_MULT[arm]
    p10, p01 = f10 * e, f01 * e
    assert max(p10, p01) < 0.5, f"flip probability >= 0.5 (arm={arm}, e={e})"
    thr = np.where(y == 1, p10, p01)
    mask = u < thr
    y_noisy = np.where(mask, 1 - y, y)
    return y_noisy, mask


def realised_rates(y, mask):
    return {
        "overall": float(mask.mean()),
        "pos_to_neg": float(mask[y == 1].mean()) if (y == 1).any() else float("nan"),
        "neg_to_pos": float(mask[y == 0].mean()) if (y == 0).any() else float("nan"),
        "n_flipped": int(mask.sum()),
    }


def draw_train(seed, n):
    """Training draw. n=None means the whole pool. For n given: stratified 50/50 without replacement."""
    if n is None:
        return np.arange(len(POOL_Y)), 0
    rng = np.random.default_rng(np.random.SeedSequence([seed, n, 17]))
    pos = np.flatnonzero(POOL_Y == 1)
    neg = np.flatnonzero(POOL_Y == 0)
    assert n % 2 == 0
    sel = np.concatenate([rng.choice(pos, n // 2, replace=False), rng.choice(neg, n // 2, replace=False)])
    rng.shuffle(sel)
    return sel, n


def noise_uniforms(seed, n_code, m):
    rng = np.random.default_rng(np.random.SeedSequence([seed, n_code, 99]))
    return rng.random(m)


def build(model):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, lowercase=True)
    if model == "LR":
        clf = LogisticRegression(max_iter=2000)
        grid = {"clf__C": C_GRID}
    elif model == "NB":
        clf = MultinomialNB(fit_prior=True)
        grid = {"clf__alpha": ALPHA_GRID}
    elif model == "NB_noprior":
        clf = MultinomialNB(fit_prior=False)
        grid = {"clf__alpha": ALPHA_GRID}
    else:
        raise ValueError(model)
    return Pipeline([("tfidf", vec), ("clf", clf)]), grid


def fit_eval(model, seed, x_tr, y_noisy):
    pipe, grid = build(model)
    cv = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed)
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="accuracy", refit=True, n_jobs=1)
    gs.fit(x_tr, y_noisy)
    pred = gs.predict(TEST_TEXT)
    acc = float((pred == TEST_Y).mean())
    best_key = list(grid.keys())[0]
    best_val = gs.best_params_[best_key]
    grid_vals = grid[best_key]
    edge = bool(best_val in (grid_vals[0], grid_vals[-1]))
    vocab = len(gs.best_estimator_.named_steps["tfidf"].vocabulary_)
    return {
        "best_param": best_key.split("__")[1],
        "best_value": float(best_val),
        "grid_edge_hit": edge,
        "cv_score": float(gs.best_score_),
        "test_acc": acc,
        "pred_pos_rate": float(pred.mean()),
        "vocab_size": int(vocab),
    }


def majority_floor(y_noisy):
    maj = int(y_noisy.mean() >= 0.5)
    return float((TEST_Y == maj).mean())


def run_job(job):
    seed, n, out_dir, e_list, arms = job
    n_label = "all" if n is None else str(n)
    path = os.path.join(out_dir, f"seed{seed:02d}_n{n_label}.json")
    if os.path.exists(path):
        return path, "skipped", 0.0
    t0 = time.time()
    tr_idx, n_code = draw_train(seed, n)
    x_tr_all = POOL_TEXT[tr_idx]
    y_tr = POOL_Y[tr_idx]
    u = noise_uniforms(seed, n_code, len(tr_idx))
    configs = [("clean", 0.0)] + [(a, e) for a in arms for e in e_list]
    records = []
    for arm, e in configs:
        ct0 = time.time()
        y_noisy, mask = flip_labels(y_tr, arm, e, u)
        rates = realised_rates(y_tr, mask)
        for model in MODELS:
            m0 = time.time()
            res = fit_eval(model, seed, x_tr_all, y_noisy)
            res.update({
                "seed": seed,
                "n_label": n_label,
                "n_train": int(len(tr_idx)),
                "arm": arm,
                "e": float(e),
                "model": model,
                "flip_overall": rates["overall"],
                "flip_pos_to_neg": rates["pos_to_neg"],
                "flip_neg_to_pos": rates["neg_to_pos"],
                "n_flipped": rates["n_flipped"],
                "train_label_pos_frac_noisy": float(y_noisy.mean()),
                "majority_floor_acc": majority_floor(y_noisy),
                "runtime_s": round(time.time() - m0, 3),
            })
            records.append(res)
        log(f"  seed={seed} n={n_label} arm={arm} e={e:.2f} done in {time.time() - ct0:.1f}s")
    out = {
        "seed": seed,
        "n_label": n_label,
        "n_train": int(len(tr_idx)),
        "n_code": int(n_code),
        "test_label_sha256": TEST_LABEL_SHA256,
        "n_test": int(len(TEST_Y)),
        "runtime_s": round(time.time() - t0, 2),
        "records": records,
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, path)
    return path, "done", time.time() - t0


def selfcheck(out_dir):
    """Unit checks on the flip function and the split (plan testing steps 1-2)."""
    checks = {}
    # 200,000 labels per class-balanced simulation: sampling SE of a rate near 0.45 is ~0.11 points,
    # so a tolerance of 0.6 points (about 4-5 SE) tests the rates without false failures
    NSIM = 200000
    y = np.concatenate([np.ones(NSIM // 2, dtype=np.int64), np.zeros(NSIM // 2, dtype=np.int64)])
    u = noise_uniforms(0, 200000, len(y))
    ok = True
    for arm in ARMS:
        for e in E_LIST_DEFAULT:
            _, mask = flip_labels(y, arm, e, u)
            r = realised_rates(y, mask)
            f10, f01 = ARM_MULT[arm]
            exp_pos, exp_neg = f10 * e, f01 * e
            within = abs(r["pos_to_neg"] - exp_pos) < 0.006 and abs(r["neg_to_pos"] - exp_neg) < 0.006
            overall_ok = abs(r["overall"] - e) < 0.006
            checks[f"{arm}_e{e:.2f}"] = {
                "realised": r, "expected_pos_to_neg": exp_pos, "expected_neg_to_pos": exp_neg,
                "within_0.5pt": bool(within), "overall_within_0.5pt_of_e": bool(overall_ok),
            }
            ok = ok and within and overall_ok
    # 50/50 training draw: the overall rate under asymmetric noise equals e in expectation
    tr_idx, _ = draw_train(0, 4000)
    yb = POOL_Y[tr_idx] if POOL_Y is not None else y[:4000]
    for arm in ["asymmetric", "mirror_asymmetric"]:
        ub = noise_uniforms(0, 4000, len(yb))
        _, mk = flip_labels(yb, arm, 0.30, ub)
        checks[f"training_draw_overall_{arm}_e0.30"] = float(mk.mean())
    checks["all_flip_probabilities_below_0.5"] = bool(max(max(a) * 0.30 for a in ARM_MULT.values()) < 0.5)
    checks["selfcheck_pass"] = bool(ok and checks["all_flip_probabilities_below_0.5"])
    with open(os.path.join(out_dir, "selfcheck.json"), "w") as f:
        json.dump(checks, f, indent=1)
    log(f"selfcheck pass={checks['selfcheck_pass']}")
    return checks["selfcheck_pass"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--n-list", nargs="+", default=None, help="integers, or 'all'")
    ap.add_argument("--e-list", nargs="+", type=float, default=None)
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "raw"))
    args = ap.parse_args()

    n_list = N_LIST_DEFAULT if args.n_list is None else [None if s == "all" else int(s) for s in args.n_list]
    e_list = E_LIST_DEFAULT if args.e_list is None else args.e_list
    arms = ARMS if args.arms is None else args.arms
    os.makedirs(args.out, exist_ok=True)

    global POOL_TEXT, POOL_Y, TEST_TEXT, TEST_Y, TEST_LABEL_SHA256
    texts, labels = load_corpus()
    pool_idx, test_idx, sha = make_split(texts, labels)
    POOL_TEXT, POOL_Y = texts[pool_idx], labels[pool_idx]
    TEST_TEXT, TEST_Y = texts[test_idx], labels[test_idx]
    TEST_LABEL_SHA256 = sha
    log(f"corpus {len(texts)} items; pool {len(POOL_Y)} (pos {int(POOL_Y.sum())}); "
        f"test {len(TEST_Y)} (pos {int(TEST_Y.sum())}); test-label sha256 {sha[:16]}")
    selfcheck(args.out)

    meta = {
        "dataset": DATASET_ID, "n_total": len(texts), "n_pool": int(len(POOL_Y)), "n_test": int(len(TEST_Y)),
        "test_label_sha256": sha, "seeds": args.seeds, "n_list": ["all" if n is None else n for n in n_list],
        "e_list": e_list, "arms": arms, "C_GRID": C_GRID, "ALPHA_GRID": ALPHA_GRID, "inner_folds": INNER_FOLDS,
        "split_seed": SPLIT_SEED, "test_frac": TEST_FRAC,
    }
    with open(os.path.join(args.out, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)

    jobs = [(s, n, args.out, e_list, arms) for n in n_list for s in range(args.seeds)]
    # largest jobs first for load balance
    jobs.sort(key=lambda j: -(10**9 if j[1] is None else j[1]))
    t0 = time.time()
    ctx = get_context("fork")
    with ctx.Pool(processes=args.workers) as pool:
        for path, status, dt in pool.imap_unordered(run_job, jobs):
            log(f"[{status}] {os.path.basename(path)} in {dt:.1f}s  (elapsed {(time.time() - t0) / 60:.1f} min)")
    log(f"all jobs finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
