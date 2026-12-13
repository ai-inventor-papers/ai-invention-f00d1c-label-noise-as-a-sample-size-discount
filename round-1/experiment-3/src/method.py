"""
Label noise, naive Bayes and logistic regression on sentence polarity.

Models compared on TF-IDF features (identical matrix per draw):
  LR            L2 logistic regression, C chosen by 3-fold inner CV on noisy labels
  NB            uncorrected multinomial NB, alpha chosen by the same inner CV
  EM-NB         multinomial NB with EM correction of symmetric label noise, the
                flip rate e estimated from noisy labels only (primary e0 = 0.1)
  EM-NB-e0=0.05 / EM-NB-e0=0.25   restarts of EM-NB (spread of e estimates)
  EM-NB-oracle  EM with e fixed to the true realised flip rate (reference only)

Every cell (seed, n, e) is one paired draw: the training subsample depends on
(seed, n) and the noise draw on (seed, n, e), identical across models.

Usage:
  python method.py selftest          synthetic check of the EM code
  python method.py run [--seeds 20]  full experiment, appends to results/raw_results.csv
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
import hashlib
import json
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import logsumexp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(HERE, "data", "sentence_polarity.csv")
RESULTS_DIR = os.path.join(HERE, "results")
RAW_CSV = os.path.join(RESULTS_DIR, "raw_results.csv")

SIZES = [250, 1000, 4000, "ALL"]
E_GRID = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
C_GRID = np.logspace(-2, 2, 9)
ALPHA_GRID = [0.01, 0.03, 0.1, 0.3, 1.0]
E_CLIP = (0.001, 0.499)
EM_MAX_ITER = 50
EM_TOL = 1e-6
E0_PRIMARY = 0.10
E0_RESTARTS = [0.05, 0.25]
COLUMNS = [
    "model", "seed", "n", "e_true", "e_realised", "e_hat", "test_acc",
    "chosen_hyperparam", "em_iters", "em_converged", "runtime_s",
]


# ---------------------------------------------------------------- EM-NB ----
def _mnb_log_params(X, q, alpha):
    """M-step for theta and pi given soft labels q (N x 2). X: CSR N x V."""
    W = np.asarray((X.T @ q).T)            # 2 x V expected counts
    V = X.shape[1]
    theta = (W + alpha) / (W.sum(axis=1, keepdims=True) + alpha * V)
    pi = q.mean(axis=0)
    return np.log(pi), np.log(theta)


def _log_joint(X, log_pi, log_theta):
    return log_pi[None, :] + np.asarray(X @ log_theta.T)   # N x 2


def em_nb_fit(X, yt, alpha, e0=E0_PRIMARY, fix_e=None, max_iter=EM_MAX_ITER, tol=EM_TOL):
    """EM for multinomial NB with symmetric label noise.

    Model: c_i ~ pi, x_i | c_i ~ Mult(theta_c), yt_i | c_i flips with prob e.
    E-step conditions on the observed noisy label yt_i (posterior over the true
    label). M-step: pi, theta by weighted MLE with Lidstone smoothing alpha; e is
    the exact MLE sum_i q_i(1 - yt_i) / N, clipped to E_CLIP.
    fix_e: if not None, e is held fixed (oracle reference).
    Returns dict with log_pi, log_theta, e, iters, converged, loglik_trace.
    """
    yt = np.asarray(yt).astype(int)
    N = X.shape[0]
    q = np.full((N, 2), 0.0)
    q[np.arange(N), yt] = 1.0 - e0
    q[np.arange(N), 1 - yt] = e0
    e = float(np.clip(e0 if fix_e is None else fix_e, *E_CLIP))
    prev_ll = -np.inf
    trace = []
    converged = False
    it = 0
    log_pi = log_theta = None
    for it in range(1, max_iter + 1):
        # M-step
        log_pi, log_theta = _mnb_log_params(X, q, alpha)
        if fix_e is None:
            e = float(np.clip(q[np.arange(N), 1 - yt].sum() / N, *E_CLIP))
        # observed-data log-likelihood p(yt | x) under the current parameters
        lj = _log_joint(X, log_pi, log_theta)
        log_flip = np.empty_like(lj)
        log_flip[np.arange(N), yt] = np.log1p(-e)
        log_flip[np.arange(N), 1 - yt] = np.log(e)
        ll = float(logsumexp(lj + log_flip, axis=1).sum())
        trace.append(ll)
        if np.isfinite(prev_ll) and abs(ll - prev_ll) <= tol * max(1.0, abs(prev_ll)):
            converged = True
            break
        prev_ll = ll
        # E-step conditioned on the observed noisy label
        logits = lj + log_flip
        q = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    return {
        "log_pi": log_pi, "log_theta": log_theta, "e": e,
        "iters": it, "converged": converged, "loglik_trace": trace,
    }


def em_nb_predict(model, X):
    lj = _log_joint(X, model["log_pi"], model["log_theta"])
    return lj.argmax(axis=1)


def em_nb_loglik_monotone(trace, tol=1e-8):
    d = np.diff(trace)
    scale = np.maximum(1.0, np.abs(trace[:-1]))
    return bool(np.all(d >= -tol * scale))


# --------------------------------------------------------- inner CV -------
def _folds(y, seed):
    return StratifiedKFold(n_splits=3, shuffle=True, random_state=seed).split(
        np.zeros(len(y)), y
    )


def cv_select_lr(X, y, seed):
    scores = []
    for C in C_GRID:
        acc = []
        for tr, va in _folds(y, seed):
            m = LogisticRegression(penalty="l2", solver="liblinear", C=C, max_iter=2000)
            m.fit(X[tr], y[tr])
            acc.append((m.predict(X[va]) == y[va]).mean())
        scores.append(np.mean(acc))
    return float(C_GRID[int(np.argmax(scores))])


def cv_select_nb(X, y, seed):
    scores = []
    for a in ALPHA_GRID:
        acc = []
        for tr, va in _folds(y, seed):
            m = MultinomialNB(alpha=a).fit(X[tr], y[tr])
            acc.append((m.predict(X[va]) == y[va]).mean())
        scores.append(np.mean(acc))
    return float(ALPHA_GRID[int(np.argmax(scores))])


def cv_select_em(X, y, seed, e0=E0_PRIMARY, fix_e=None):
    scores = []
    for a in ALPHA_GRID:
        acc = []
        for tr, va in _folds(y, seed):
            m = em_nb_fit(X[tr], y[tr], alpha=a, e0=e0, fix_e=fix_e)
            acc.append((em_nb_predict(m, X[va]) == y[va]).mean())
        scores.append(np.mean(acc))
    return float(ALPHA_GRID[int(np.argmax(scores))])


# ------------------------------------------------------------ data --------
def load_split():
    df = pd.read_csv(DATA_CSV)
    df["text"] = df["text"].astype(str)
    train_df, test_df = train_test_split(
        df, test_size=0.2, stratify=df["label"], random_state=0
    )
    return (
        train_df["text"].to_numpy(), train_df["label"].to_numpy().astype(int),
        test_df["text"].to_numpy(), test_df["label"].to_numpy().astype(int),
    )


def test_label_hash(y_test):
    return hashlib.sha256(np.asarray(y_test, dtype=np.int64).tobytes()).hexdigest()


def stratified_subsample(y_train, n, s, n_index):
    """Training subsample for (seed s, size index). ALL keeps every item; the seed only permutes order."""
    rng = np.random.default_rng(100000 + 1000 * s + n_index)
    idx_all = np.arange(len(y_train))
    if n == "ALL":
        return rng.permutation(idx_all)
    out = []
    classes = np.unique(y_train)
    fracs = np.array([np.mean(y_train == c) for c in classes])
    counts = np.floor(n * fracs).astype(int)
    # distribute remainder to the classes with largest fractional parts
    rem = n - counts.sum()
    order = np.argsort(-(n * fracs - counts))
    for j in order[:rem]:
        counts[j] += 1
    for c, k in zip(classes, counts):
        pool = idx_all[y_train == c]
        out.append(rng.choice(pool, size=k, replace=False))
    sub = np.concatenate(out)
    return rng.permutation(sub)


def noise_draw(y_clean, s, n_index, e_index, e):
    rng = np.random.default_rng(900000 + 100000 * s + 1000 * n_index + e_index)
    flips = rng.random(len(y_clean)) < e
    y_noisy = np.where(flips, 1 - y_clean, y_clean)
    return y_noisy.astype(int), float(flips.mean())


# -------------------------------------------------------------- cell ------
def run_draw_block(args):
    """All noise levels for one (seed, n). X_tr / y_clean are already the training subsample.
    Returns list of row dicts."""
    s, n, n_index, X_tr, y_clean, X_te, y_te = args
    rows = []
    n_eff = len(y_clean)
    for e_index, e in enumerate(E_GRID):
        t0 = time.time()
        y_noisy, e_real = noise_draw(y_clean, s, n_index, e_index, e)
        # --- LR
        C = cv_select_lr(X_tr, y_noisy, s)
        lr = LogisticRegression(penalty="l2", solver="liblinear", C=C, max_iter=2000)
        lr.fit(X_tr, y_noisy)
        acc_lr = float((lr.predict(X_te) == y_te).mean())
        rt = time.time() - t0
        rows.append(dict(model="LR", seed=s, n=n_eff, e_true=e, e_realised=e_real,
                         e_hat=np.nan, test_acc=acc_lr, chosen_hyperparam=f"C={C:.4g}",
                         em_iters=0, em_converged=True, runtime_s=round(rt, 3)))
        # --- uncorrected NB
        a = cv_select_nb(X_tr, y_noisy, s)
        nb = MultinomialNB(alpha=a).fit(X_tr, y_noisy)
        acc_nb = float((nb.predict(X_te) == y_te).mean())
        rows.append(dict(model="NB", seed=s, n=n_eff, e_true=e, e_realised=e_real,
                         e_hat=np.nan, test_acc=acc_nb, chosen_hyperparam=f"alpha={a}",
                         em_iters=0, em_converged=True, runtime_s=round(time.time() - t0, 3)))
        # --- EM-NB, primary e0
        a_em = cv_select_em(X_tr, y_noisy, s, e0=E0_PRIMARY)
        em = em_nb_fit(X_tr, y_noisy, alpha=a_em, e0=E0_PRIMARY)
        if not em_nb_loglik_monotone(em["loglik_trace"]):
            raise RuntimeError("EM observed-data log-likelihood decreased")
        acc_em = float((em_nb_predict(em, X_te) == y_te).mean())
        rows.append(dict(model="EM-NB", seed=s, n=n_eff, e_true=e, e_realised=e_real,
                         e_hat=em["e"], test_acc=acc_em, chosen_hyperparam=f"alpha={a_em}",
                         em_iters=em["iters"], em_converged=em["converged"],
                         runtime_s=round(time.time() - t0, 3)))
        # --- EM-NB restarts (same alpha as primary)
        for e0r in E0_RESTARTS:
            emr = em_nb_fit(X_tr, y_noisy, alpha=a_em, e0=e0r)
            acc_r = float((em_nb_predict(emr, X_te) == y_te).mean())
            rows.append(dict(model=f"EM-NB-e0={e0r:g}", seed=s, n=n_eff, e_true=e,
                             e_realised=e_real, e_hat=emr["e"], test_acc=acc_r,
                             chosen_hyperparam=f"alpha={a_em}", em_iters=emr["iters"],
                             em_converged=emr["converged"],
                             runtime_s=round(time.time() - t0, 3)))
        # --- oracle-e EM (reference only): e fixed at realised flip rate
        e_fix = max(e_real, E_CLIP[0])
        a_or = cv_select_em(X_tr, y_noisy, s, e0=e_fix, fix_e=e_fix)
        emo = em_nb_fit(X_tr, y_noisy, alpha=a_or, fix_e=e_fix)
        acc_o = float((em_nb_predict(emo, X_te) == y_te).mean())
        rows.append(dict(model="EM-NB-oracle-e", seed=s, n=n_eff, e_true=e, e_realised=e_real,
                         e_hat=e_fix, test_acc=acc_o, chosen_hyperparam=f"alpha={a_or}",
                         em_iters=emo["iters"], em_converged=emo["converged"],
                         runtime_s=round(time.time() - t0, 3)))
    return rows


# ------------------------------------------------------------ driver ------
def build_features(text_tr_sub, text_te):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X_tr = vec.fit_transform(text_tr_sub)
    X_te = vec.transform(text_te)
    return X_tr.tocsr(), X_te.tocsr(), X_tr.shape[1]


def _task_wrapper(task):
    args, V = make_args_global(task)
    return task, (run_draw_block(args), V)


# globals set in worker processes via initializer
_G = {}


def make_args_global(task):
    s, n, n_index = task
    y_tr = _G["y_tr"]
    text_tr = _G["text_tr"]
    text_te = _G["text_te"]
    y_te = _G["y_te"]
    if n == "ALL":
        sub = np.random.default_rng(100000 + 1000 * s + n_index).permutation(len(y_tr))
    else:
        sub = stratified_subsample(y_tr, n, s, n_index)
    Xtr, Xte, V = build_features(text_tr[sub], text_te)
    return (s, n, n_index, Xtr, y_tr[sub], Xte, y_te), V


def _init_worker(text_tr, y_tr, text_te, y_te):
    _G.update(text_tr=text_tr, y_tr=y_tr, text_te=text_te, y_te=y_te)


def run_parallel(n_seeds, workers, max_n_index=None):
    text_tr, y_tr, text_te, y_te = load_split()
    th = test_label_hash(y_te)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "test_label_hash.txt"), "w") as f:
        f.write(f"sha256_test_labels={th}\nn_test={len(y_te)}\n")
    done = set()
    if os.path.exists(RAW_CSV):
        prev = pd.read_csv(RAW_CSV)
        for s_, n_ in prev[["seed", "n"]].drop_duplicates().itertuples(index=False):
            done.add((int(s_), int(n_)))
    else:
        with open(RAW_CSV, "w", newline="") as f:
            csv.writer(f).writerow(COLUMNS)

    tasks = []
    for n_index, n in enumerate(SIZES):
        if max_n_index is not None and n_index > max_n_index:
            continue
        for s in range(n_seeds):
            n_key = len(y_tr) if n == "ALL" else n
            # resume key uses the realised training size; ALL is stored as its count
            if (s, n_key) in done:
                continue
            tasks.append((s, n, n_index))
    print(f"[run] pending tasks={len(tasks)} (of {n_seeds * len(SIZES)})", flush=True)
    t_start = time.time()
    with Pool(processes=workers, initializer=_init_worker,
              initargs=(text_tr, y_tr, text_te, y_te)) as pool:
        for k, (task, payload) in enumerate(pool.imap(_task_wrapper, tasks), 1):
            rows, V = payload
            s, n, _ = task
            with open(RAW_CSV, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=COLUMNS)
                for r in rows:
                    w.writerow(r)
            print(f"[run] {k}/{len(tasks)} seed={s} n={rows[0]['n']} vocab={V} "
                  f"elapsed={time.time() - t_start:.0f}s", flush=True)


# --------------------------------------------------------- self test ------
def synthetic_check(e_true=0.2, N=5000, V=500, seed=12345):
    """Recover e, pi, theta from a synthetic binary NB corpus with symmetric flips."""
    rng = np.random.default_rng(seed)
    pi = np.array([0.5, 0.5])
    theta = np.vstack([rng.dirichlet(np.full(V, 0.3)), rng.dirichlet(np.full(V, 0.3))])
    c = rng.choice(2, size=N, p=pi)
    L = 60
    rows = np.repeat(np.arange(N), L)
    cols = np.empty(N * L, dtype=int)
    for i in range(N):
        cols[i * L:(i + 1) * L] = rng.choice(V, size=L, p=theta[c[i]])
    X = sp.csr_matrix((np.ones(N * L), (rows, cols)), shape=(N, V))
    X.sum_duplicates()
    flips = rng.random(N) < e_true
    yt = np.where(flips, 1 - c, c)
    res = {}
    for e0 in [0.05, 0.1, 0.25]:
        m = em_nb_fit(X, yt, alpha=0.1, e0=e0)
        pi_hat = np.exp(m["log_pi"])
        th_hat = np.exp(m["log_theta"])
        # align labels (EM can converge to the label-swapped solution only if e0 is near 0.5)
        if np.abs(th_hat - theta).sum() > np.abs(th_hat[::-1] - theta).sum():
            th_hat = th_hat[::-1]
            pi_hat = pi_hat[::-1]
        res[str(e0)] = dict(
            e_hat=m["e"], e_err=abs(m["e"] - e_true),
            theta_l1=float(np.abs(th_hat - theta).sum(axis=1).mean()),
            pi_err=float(np.abs(pi_hat - pi).max()),
            iters=m["iters"], converged=m["converged"],
            monotone=em_nb_loglik_monotone(m["loglik_trace"]),
        )
    ok = all(v["e_err"] <= 0.02 and v["monotone"] for v in res.values())
    return ok, res


def selftest():
    ok, res = synthetic_check()
    out = {"pass": bool(ok), "details": res}
    print(json.dumps(out, indent=2))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "selftest.json"), "w") as f:
        json.dump(out, f, indent=2)
    return ok


# ------------------------------------------------------ export -----------
def _parse_hp(s):
    return float(s.split("=", 1)[1])


def export_outputs():
    """Writes method_out.json, full_method_out.json, mini_method_out.json and preview_method_out.json.

    Dataset 1, sentence_polarity_cells: one example per (seed, n, e) cell of results/raw_results.csv
    (560 examples), output = the clean test accuracy of each model as a JSON string.
    Dataset 2, sentence_polarity_test_predictions: one example per clean test snippet (2,133) for
    seed 0, n = ALL, e in {0, 0.20}. The predictions are re-derived from the same draws and the
    hyperparameters recorded in raw_results.csv, and must reproduce the recorded test accuracy.
    """
    raw = pd.read_csv(RAW_CSV)
    text_tr, y_tr, text_te, y_te = load_split()
    models = ["LR", "NB", "EM-NB", "EM-NB-oracle-e"]

    cells = []
    for (s, n, e), g in raw.groupby(["seed", "n", "e_true"], sort=True):
        g = g.set_index("model")
        accs = {m: float(g.loc[m, "test_acc"]) for m in models}
        cells.append({
            "input": f"sentence polarity, seed={s}, training items n={n}, label noise e={e:.2f}",
            "output": json.dumps({m: round(accs[m], 6) for m in models}),
            "metadata_fold": int(s),
            "metadata_n": int(n),
            "metadata_e_true": float(e),
            "metadata_e_realised": float(g.loc["LR", "e_realised"]),
            "metadata_e_hat_EM_NB": float(g.loc["EM-NB", "e_hat"]),
            "predict_LR": f"{accs['LR']:.6f}",
            "predict_NB": f"{accs['NB']:.6f}",
            "predict_EM_NB": f"{accs['EM-NB']:.6f}",
            "predict_EM_NB_oracle_e": f"{accs['EM-NB-oracle-e']:.6f}",
        })

    # re-derive per-snippet predictions for seed 0, n = ALL, e in {0, 0.20}
    s, n_index = 0, len(SIZES) - 1
    sub = np.random.default_rng(100000 + 1000 * s + n_index).permutation(len(y_tr))
    Xtr, Xte, V = build_features(text_tr[sub], text_te)
    y_clean = y_tr[sub]
    preds_examples = []
    for e_index, e in enumerate(E_GRID):
        if e not in (0.0, 0.20):
            continue
        y_noisy, e_real = noise_draw(y_clean, s, n_index, e_index, e)
        g = raw[(raw.seed == s) & (raw.n == len(y_clean)) & (np.isclose(raw.e_true, e))].set_index("model")
        C = _parse_hp(g.loc["LR", "chosen_hyperparam"])
        a_nb = _parse_hp(g.loc["NB", "chosen_hyperparam"])
        a_em = _parse_hp(g.loc["EM-NB", "chosen_hyperparam"])
        a_or = _parse_hp(g.loc["EM-NB-oracle-e", "chosen_hyperparam"])
        lr = LogisticRegression(penalty="l2", solver="liblinear", C=C, max_iter=2000).fit(Xtr, y_noisy)
        p_lr = lr.predict(Xte)
        p_nb = MultinomialNB(alpha=a_nb).fit(Xtr, y_noisy).predict(Xte)
        em = em_nb_fit(Xtr, y_noisy, alpha=a_em, e0=E0_PRIMARY)
        p_em = em_nb_predict(em, Xte)
        e_fix = max(e_real, E_CLIP[0])
        emo = em_nb_fit(Xtr, y_noisy, alpha=a_or, fix_e=e_fix)
        p_or = em_nb_predict(emo, Xte)
        recomputed = {"LR": (p_lr == y_te).mean(), "NB": (p_nb == y_te).mean(),
                      "EM-NB": (p_em == y_te).mean(), "EM-NB-oracle-e": (p_or == y_te).mean()}
        for m in models:
            rec = float(g.loc[m, "test_acc"])
            if abs(recomputed[m] - rec) > 1e-9:
                raise RuntimeError(f"re-derived accuracy for {m} at e={e} differs: "
                                   f"{recomputed[m]} vs recorded {rec}")
        for i in range(len(y_te)):
            preds_examples.append({
                "input": text_te[i],
                "output": "pos" if y_te[i] == 1 else "neg",
                "metadata_fold": 0,
                "metadata_n": int(len(y_clean)),
                "metadata_e_true": float(e),
                "metadata_e_realised": float(e_real),
                "predict_LR": "pos" if p_lr[i] == 1 else "neg",
                "predict_NB": "pos" if p_nb[i] == 1 else "neg",
                "predict_EM_NB": "pos" if p_em[i] == 1 else "neg",
                "predict_EM_NB_oracle_e": "pos" if p_or[i] == 1 else "neg",
            })

    datasets = [
        {"dataset": "sentence_polarity_cells", "examples": cells},
        {"dataset": "sentence_polarity_test_predictions", "examples": preds_examples},
    ]

    def subset(k):
        return [{"dataset": d["dataset"], "examples": d["examples"][:k]} for d in datasets]

    outputs = {
        "method_out.json": {"datasets": datasets},
        "full_method_out.json": {"datasets": datasets},
        "mini_method_out.json": {"datasets": subset(3)},
        "preview_method_out.json": {"datasets": subset(1)},
    }
    for name, obj in outputs.items():
        with open(os.path.join(HERE, name), "w") as f:
            json.dump(obj, f, indent=1)
        print(f"wrote {name}: " + ", ".join(f"{d['dataset']}={len(d['examples'])}" for d in obj["datasets"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["selftest", "run", "export"])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max_n_index", type=int, default=None)
    a = ap.parse_args()
    if a.mode == "selftest":
        raise SystemExit(0 if selftest() else 1)
    if a.mode == "export":
        export_outputs()
        raise SystemExit(0)
    run_parallel(a.seeds, a.workers, a.max_n_index)
