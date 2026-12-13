#!/usr/bin/env python3
"""Label-noise learning-curve study: logistic regression (TF-IDF) vs multinomial naive Bayes.

Question: does the LR-minus-NB crossover under asymmetric label noise move when the
logistic-regression C grid is widened from 30 to 100 (and checked at 300/1000)?

Protocol (rebuilt from the plan; see README.md):
  * Pool = Rotten Tomatoes train+validation+test (10,662 snippets, 5,331 per class).
  * Stratified 20% clean test set (TEST_SEED=0). Never noised.
  * Training subset: n in {250, 1000, 4000, all}. n=all is the full 8,529-item training pool;
    smaller n is a stratified 50/50 subsample drawn with the draw seed.
  * Noise on training labels only. Asymmetric: P(pos->neg)=1.5e, P(neg->pos)=0.5e.
    Mirror: P(pos->neg)=0.5e, P(neg->pos)=1.5e. Overall rate for balanced classes = e.
  * Inner 3-fold stratified CV on the (noisy) training labels, shuffled with the draw seed.
    The same folds, subset and flips are used for both models inside a draw (paired draws).
  * LR: TF-IDF(1,2)-grams + L2 logistic regression (lbfgs), C chosen by CV over the new grid,
    and separately by CV restricted to the old grid (C <= 30) from the same CV scores.
  * NB: TF-IDF(1,2)-grams + multinomial NB, alpha chosen by CV over NB_GRID.
  * Test accuracy on clean held-out labels.
  * Extra C-check (separate rows, model='LR_check'): for cells where >= 25% of draws pick
    C=100 under the new grid, the argmax is recomputed over new grid + [300, 1000].

Departure noted in README: the TF-IDF vocabulary and IDF are fitted once on the training
subset text (no labels used), not inside each CV fold. The CV folds themselves are unchanged.
"""
import argparse
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

TEST_SEED = 0
TEST_FRAC = 0.2
N_ALL = "all"
N_LIST_DEFAULT = [N_ALL, 4000, 1000, 250]  # run order: largest first
SEEDS_FULL = 20
LR_GRID_NEW = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
LR_GRID_OLD = [c for c in LR_GRID_NEW if c <= 30]
LR_CHECK_EXTRA = [300, 1000]
NB_GRID = [0.01, 0.03, 0.1, 0.3, 1, 3]
NOISE_GRID = [0.05, 0.10, 0.20, 0.30]
EXTRA_E = [0.02, 0.04, 0.06]
EXTRA_N = [4000, N_ALL]
ARM_CODE = {"clean": 0, "asym": 1, "mirror": 2}
CHECK_TRIGGER = 0.25


# ----------------------------------------------------------------------------- data

def load_pool():
    from datasets import load_dataset

    ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
    texts, labels, src = [], [], []
    for split in ("train", "validation", "test"):
        texts += list(ds[split]["text"])
        labels += list(ds[split]["label"])
        src += [split] * len(ds[split])
    return np.array(texts, dtype=object), np.array(labels, dtype=int), np.array(src)


def make_split(y):
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=TEST_FRAC, stratify=y, random_state=TEST_SEED)
    return np.sort(tr), np.sort(te)


def build_context():
    texts, y, src = load_pool()
    assert len(y) == 10662, len(y)
    assert int((y == 1).sum()) == 5331 and int((y == 0).sum()) == 5331, "pool not 5,331 per class"
    train_pool, test_idx = make_split(y)
    assert len(test_idx) == 2133, len(test_idx)
    assert len(set(train_pool) & set(test_idx)) == 0
    return {"texts": texts, "y": y, "src": src, "train_pool": train_pool, "test_idx": test_idx}


def write_split(ctx):
    RESULTS.mkdir(parents=True, exist_ok=True)
    y = ctx["y"]
    info = {
        "description": "Stratified 20% clean test split of the 10,662-item pool (TEST_SEED=0). "
                       "Pool order = HF train, validation, test concatenated.",
        "pool_size": int(len(y)),
        "pool_class_counts": {"pos": int((y == 1).sum()), "neg": int((y == 0).sum())},
        "test_size": int(len(ctx["test_idx"])),
        "test_class_counts": {"pos": int((y[ctx["test_idx"]] == 1).sum()),
                              "neg": int((y[ctx["test_idx"]] == 0).sum())},
        "train_pool_size": int(len(ctx["train_pool"])),
        "test_indices": [int(i) for i in ctx["test_idx"]],
    }
    with open(RESULTS / "split.json", "w") as f:
        json.dump(info, f)
    return info


def train_indices(n, seed, ctx):
    tp = ctx["train_pool"]
    if n == N_ALL:
        return tp
    y = ctx["y"]
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(n)]))
    half = n // 2
    pos = tp[y[tp] == 1]
    neg = tp[y[tp] == 0]
    sel = np.concatenate([rng.choice(pos, half, replace=False),
                          rng.choice(neg, n - half, replace=False)])
    return np.sort(sel)


def flip_rates(arm, e):
    """Return (P(pos->neg), P(neg->pos))."""
    if arm == "clean" or e == 0:
        return 0.0, 0.0
    if arm == "asym":
        return 1.5 * e, 0.5 * e
    if arm == "mirror":
        return 0.5 * e, 1.5 * e
    raise ValueError(arm)


def noisy_labels(y_clean, arm, e, n, seed):
    p_pn, p_np = flip_rates(arm, e)
    n_code = 0 if n == N_ALL else int(n)
    rng = np.random.default_rng(
        np.random.SeedSequence([seed, n_code, ARM_CODE[arm], int(round(e * 1000))]))
    u = rng.random(len(y_clean))
    flip = np.where(y_clean == 1, u < p_pn, u < p_np)
    return np.where(flip, 1 - y_clean, y_clean)


def realised_rates(y_clean, y_noisy):
    pos = y_clean == 1
    neg = ~pos
    return {
        "flip_pos_to_neg": float((y_noisy[pos] != y_clean[pos]).mean()),
        "flip_neg_to_pos": float((y_noisy[neg] != y_clean[neg]).mean()),
        "flip_overall": float((y_noisy != y_clean).mean()),
    }


# ----------------------------------------------------------------------- model helpers

def make_lr(c):
    return LogisticRegression(C=c, penalty="l2", solver=SOLVER[0], max_iter=2000)


def make_nb(a):
    return MultinomialNB(alpha=a)


SOLVER = ["lbfgs"]


def prepare(arm, e, n, seed, ctx):
    tr = train_indices(n, seed, ctx)
    y_clean = ctx["y"][tr]
    y_noisy = noisy_labels(y_clean, arm, e, n, seed)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=False)
    Xtr = vec.fit_transform(ctx["texts"][tr])  # unsupervised: training text only
    Xte = vec.transform(ctx["texts"][ctx["test_idx"]])
    yte = ctx["y"][ctx["test_idx"]]
    folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
                 .split(np.zeros(len(y_noisy)), y_noisy))
    return {"Xtr": Xtr, "Xte": Xte, "ytr": y_noisy, "yte": yte, "folds": folds,
            "y_clean": y_clean, "n_train": int(len(tr)), "rates": realised_rates(y_clean, y_noisy)}


def cv_means(make, grid, P):
    scores = np.zeros((len(grid), len(P["folds"])))
    for i, g in enumerate(grid):
        for j, (a, b) in enumerate(P["folds"]):
            m = make(g).fit(P["Xtr"][a], P["ytr"][a])
            scores[i, j] = accuracy_score(P["ytr"][b], m.predict(P["Xtr"][b]))
    return scores.mean(axis=1)


def pick(grid, means):
    """Argmax of CV mean; ties go to the smaller value (grid is ascending)."""
    m = float(np.max(means))
    idx = int(np.flatnonzero(means >= m - 1e-12)[0])
    return grid[idx], idx


def fit_test(make, g, P):
    """Return (clean test accuracy, share of clean test items predicted positive)."""
    m = make(g).fit(P["Xtr"], P["ytr"])
    pred = m.predict(P["Xte"])
    return float(accuracy_score(P["yte"], pred)), float(np.mean(pred == 1))


# ----------------------------------------------------------------------------- draws

def run_draw(arm, e, n, seed, ctx):
    t0 = time.time()
    with warnings.catch_warnings(record=True) as wlog:
        warnings.simplefilter("always", ConvergenceWarning)
        P = prepare(arm, e, n, seed, ctx)
        cv_new = cv_means(make_lr, LR_GRID_NEW, P)
        C_new, _ = pick(LR_GRID_NEW, cv_new)
        C_old, _ = pick(LR_GRID_OLD, cv_new[: len(LR_GRID_OLD)])
        acc_new, pos_new = fit_test(make_lr, C_new, P)
        acc_old, pos_old = (acc_new, pos_new) if C_old == C_new else fit_test(make_lr, C_old, P)
        cv_nb = cv_means(make_nb, NB_GRID, P)
        alpha, _ = pick(NB_GRID, cv_nb)
        acc_nb, pos_nb = fit_test(make_nb, alpha, P)
        n_conv = sum(1 for w in wlog if issubclass(w.category, ConvergenceWarning))
    base = {"arm": arm, "e": float(e), "n": n, "seed": int(seed), "n_train": P["n_train"],
            **P["rates"]}
    lr_row = {**base, "model": "LR", "C_old": C_old, "C_new": C_new,
              "test_acc_old": acc_old, "test_acc_new": acc_new,
              "pred_pos_frac_old": pos_old, "pred_pos_frac_new": pos_new,
              "cv_means_new": [round(float(x), 6) for x in cv_new],
              "edge_new_top": bool(C_new == LR_GRID_NEW[-1]),
              "edge_new_bottom": bool(C_new == LR_GRID_NEW[0]),
              "edge_old_top": bool(C_old == LR_GRID_OLD[-1]),
              "edge_old_bottom": bool(C_old == LR_GRID_OLD[0]),
              "n_convergence_warnings": n_conv}
    nb_row = {**base, "model": "NB", "alpha": alpha, "test_acc": acc_nb, "pred_pos_frac": pos_nb,
              "cv_means": [round(float(x), 6) for x in cv_nb],
              "edge_low": bool(alpha == NB_GRID[0]), "edge_high": bool(alpha == NB_GRID[-1])}
    for r in (lr_row, nb_row):
        r["seconds"] = round(time.time() - t0, 2)
    return [lr_row, nb_row]


def run_check(arm, e, n, seed, ctx, cv_new_means):
    """C-check: argmax over LR_GRID_NEW + [300, 1000], reusing the stored new-grid CV means."""
    t0 = time.time()
    with warnings.catch_warnings(record=True) as wlog:
        warnings.simplefilter("always", ConvergenceWarning)
        P = prepare(arm, e, n, seed, ctx)
        cv_extra = cv_means(make_lr, LR_CHECK_EXTRA, P)
        grid_all = LR_GRID_NEW + LR_CHECK_EXTRA
        means_all = np.concatenate([np.asarray(cv_new_means, dtype=float), cv_extra])
        C_chk, _ = pick(grid_all, means_all)
        acc_chk, pos_chk = fit_test(make_lr, C_chk, P)
        n_conv = sum(1 for w in wlog if issubclass(w.category, ConvergenceWarning))
    base = {"arm": arm, "e": float(e), "n": n, "seed": int(seed), "n_train": P["n_train"],
            **P["rates"]}
    return {**base, "model": "LR_check", "C_check": C_chk, "test_acc_check": acc_chk, "pred_pos_frac_check": pos_chk,
            "check_grid": grid_all, "edge_check_top": bool(C_chk == LR_CHECK_EXTRA[-1]),
            "n_convergence_warnings": n_conv, "seconds": round(time.time() - t0, 2)}


# ------------------------------------------------------------------------ orchestration

def read_done(out_path):
    done = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done.add((r["arm"], r["e"], str(r["n"]), r["seed"], r["model"]))
    return done


def append_rows(out_path, rows):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
        f.flush()
        os.fsync(f.fileno())


def cells_for(n, include_p2):
    cs = [("clean", 0.0)]
    cs += [("asym", e) for e in NOISE_GRID]
    cs += [("mirror", e) for e in NOISE_GRID]
    if include_p2 and n in EXTRA_N:
        cs += [("asym", e) for e in EXTRA_E]
    return cs


def parse_cells(spec):
    out = []
    for item in spec.split(","):
        arm, e = item.split(":")
        out.append((arm.strip(), float(e)))
    return out


def parse_n(spec):
    return [N_ALL if s == "all" else int(s) for s in spec.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS / "draws.jsonl"))
    ap.add_argument("--n", default=",".join(str(x) for x in N_LIST_DEFAULT))
    ap.add_argument("--seeds", type=int, default=SEEDS_FULL, help="seeds 0..S-1")
    ap.add_argument("--cells", default="", help="override cells, e.g. clean:0,asym:0.3")
    ap.add_argument("--priority2", type=int, default=1)
    ap.add_argument("--skip", default="", help="cells to drop, e.g. mirror:0.1 (applies to all n)")
    ap.add_argument("--check", type=int, default=1, help="run the C=1000 check on triggered cells")
    ap.add_argument("--n_jobs", type=int, default=2)
    ap.add_argument("--solver", default="lbfgs")
    args = ap.parse_args()

    SOLVER[0] = args.solver
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = HERE / out_path
    ctx = build_context()
    write_split(ctx)
    seeds = list(range(args.seeds))
    skip = set(parse_cells(args.skip)) if args.skip else set()
    override = parse_cells(args.cells) if args.cells else None
    done = read_done(out_path)

    for n in parse_n(args.n):
        cells = override if override is not None else cells_for(n, bool(args.priority2))
        for arm, e in cells:
            if (arm, round(e, 4)) in skip:
                continue
            todo = [s for s in seeds if (arm, float(e), str(n), s, "LR") not in done
                    or (arm, float(e), str(n), s, "NB") not in done]
            t_cell = time.time()
            if todo:
                res = Parallel(n_jobs=args.n_jobs)(
                    delayed(run_draw)(arm, e, n, s, ctx) for s in todo)
                rows = [r for pair in res for r in pair]
                append_rows(out_path, rows)
                done = read_done(out_path)
                print(f"[cell] n={n} arm={arm} e={e} draws={len(todo)} "
                      f"secs={time.time() - t_cell:.1f}", flush=True)
            # C=1000 check on triggered cells
            lr_rows = [r for r in _load_rows(out_path)
                       if r["arm"] == arm and r["e"] == float(e) and str(r["n"]) == str(n)
                       and r["model"] == "LR"]
            lr_rows = sorted(lr_rows, key=lambda r: r["seed"])
            if args.check and lr_rows:
                frac100 = np.mean([r["C_new"] == LR_GRID_NEW[-1] for r in lr_rows])
                check_done = {r["seed"] for r in _load_rows(out_path)
                              if r["model"] == "LR_check" and r["arm"] == arm
                              and r["e"] == float(e) and str(r["n"]) == str(n)}
                if frac100 >= CHECK_TRIGGER:
                    pending = [r for r in lr_rows if r["seed"] not in check_done]
                    if pending:
                        res = Parallel(n_jobs=args.n_jobs)(
                            delayed(run_check)(arm, e, n, r["seed"], ctx, r["cv_means_new"])
                            for r in pending)
                        append_rows(out_path, res)
                        print(f"[check] n={n} arm={arm} e={e} frac_C100={frac100:.2f} "
                              f"draws={len(pending)}", flush=True)
                else:
                    print(f"[check] n={n} arm={arm} e={e} not triggered "
                          f"(frac_C100={frac100:.2f})", flush=True)
            done = read_done(out_path)


def _load_rows(path):
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ------------------------------------------------------------------ method output files

DATASET_NAME = "rotten_tomatoes_label_noise"
MAJORITY_ACC = 1067 / 2133  # clean test set: 1,066 pos / 1,067 neg; majority = neg


def _acc(v):
    return None if v is None else f"{float(v):.6f}"


def build_examples(rows, selector):
    """One example per draw (arm, e, n, seed). Predictions are clean-test accuracies per model."""
    by_key = {}
    for r in rows:
        if not selector(r):
            continue
        key = (r["arm"], float(r["e"]), str(r["n"]), int(r["seed"]))
        by_key.setdefault(key, {})[r["model"]] = r
    examples = []
    for (arm, e, n, seed) in sorted(by_key, key=lambda k: (k[0], k[1], k[2], k[3])):
        m = by_key[(arm, e, n, seed)]
        lr, nb = m.get("LR"), m.get("NB")
        if lr is None or nb is None:
            continue
        cfg = {"arm": arm, "overall_noise_rate_e": e, "n_target": n, "seed": seed,
               "n_train": lr["n_train"]}
        ex = {
            "input": json.dumps(cfg, sort_keys=True),
            "output": f"{MAJORITY_ACC:.6f}",  # majority-class baseline on the clean test labels
            "metadata_arm": arm,
            "metadata_e": e,
            "metadata_n": n,
            "metadata_seed": seed,
            "metadata_n_train": lr["n_train"],
            "metadata_flip_pos_to_neg_realised": round(lr["flip_pos_to_neg"], 6),
            "metadata_flip_neg_to_pos_realised": round(lr["flip_neg_to_pos"], 6),
            "metadata_C_old": lr["C_old"],
            "metadata_C_new": lr["C_new"],
            "metadata_alpha_NB": nb["alpha"],
            "predict_LR_old": _acc(lr["test_acc_old"]),
            "predict_LR_new": _acc(lr["test_acc_new"]),
            "predict_NB": _acc(nb["test_acc"]),
        }
        chk = m.get("LR_check")
        if chk is not None:
            ex["metadata_C_check"] = chk["C_check"]
            ex["predict_LR_check"] = _acc(chk["test_acc_check"])
        examples.append(ex)
    return examples


def write_method_outputs(out_path):
    rows = _load_rows(out_path)
    sel = {
        "full_method_out.json": lambda r: True,
        "mini_method_out.json": lambda r: r["seed"] in (0, 1) and str(r["n"]) in ("250", "all"),
        "preview_method_out.json": lambda r: r["seed"] == 0 and str(r["n"]) == "250",
    }
    for name, selector in sel.items():
        payload = {"datasets": [{"dataset": DATASET_NAME,
                                 "examples": build_examples(rows, selector)}]}
        with open(HERE / name, "w") as f:
            json.dump(payload, f)
        print(f"[outputs] {name}: {len(payload['datasets'][0]['examples'])} examples", flush=True)


if __name__ == "__main__":
    main()
    write_method_outputs(RESULTS / "draws.jsonl")
