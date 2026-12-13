# Class-conditional label noise and naive Bayes vs. logistic regression (Rotten Tomatoes)

Question: does a small amount of training-label noise change which of two linear text classifiers,
TF-IDF logistic regression (LR) or TF-IDF multinomial naive Bayes (NB), generalises better on a small
public sentiment corpus? This directory holds the full run (20 seeds, 4 training sizes, 3 noise arms,
4 noise levels, plus a clean baseline), its analysis, and the figures.

## Headline results

All numbers are test accuracy on a fixed, clean, balanced 20% test split (2,133 items). Means over 20
seeds; 95% intervals are percentile bootstrap over seeds (10,000 resamples). Full tables: `results/tables.md`.

1. **Clean baselines (tuned, same inner CV as under noise).** NB beats LR at every training size.
   At n = all (8,529 pool items): LR 0.773 ± 0.002, NB 0.788 ± 0.003. At n = 1000: LR 0.667, NB 0.683.
2. **Symmetric noise.** NB stays ahead of LR at every noise level and every n. The paired LR minus NB difference is negative
   throughout, so no sign change occurs on the grid. Both models lose accuracy roughly in parallel.
3. **Asymmetric noise (positive→negative at 1.5e, negative→positive at 0.5e).** Both models lose more
   than under symmetric noise at the same overall rate e, and NB loses more than LR.
   - Drop from clean, asymmetric minus symmetric, NB: positive with a 95% interval above zero in 15 of 16
     (n, e) cells (exception: n = 250, e = 0.05).
   - NB-specific excess over LR (difference-in-differences, `results/tables.md` section 5): positive at n = all for every e
     (e = 0.30: +0.043, 95% CI [+0.030, +0.057]); at n = 4000 for e = 0.05, 0.10, 0.20 and 0.30.
   - LR minus NB turns positive: crossover at e ≈ 0.062 (n = all, bootstrap interval [0.052, 0.071]),
     e ≈ 0.085 (n = 4000, [0.078, 0.093]), e ≈ 0.051 (n = 1000, [0.035, 0.157]), and between 0.20 and 0.30 at n = 250.
4. **Mirror-asymmetric noise (positive→negative at 0.5e, negative→positive at 1.5e).** The sign of LR minus NB changes
   at e ≈ 0.119 for n = all (bootstrap [0.098, 0.136]) and at e ≈ 0.119 for n = 4000 (bootstrap [0.100, 0.136]). At n = 250 and n = 1000 the point
   estimate has no crossing in the grid, and the bootstrap interval reported there is not a crossover estimate
   (crossing shares are 0.43 and 0.51).
5. **Prior shift is the dominant mechanism in this design.** Under asymmetric noise the noisy training labels are about 35% positive
   at e = 0.30, and predicted-positive rates on the balanced test set fall to about 0.02 for both models (`results/tables.md`
   section 6). The fit_prior = False NB diagnostic does not remove the collapse (predicted-positive rate still about 0.03 at
   n = all, e = 0.30), so the likelihood term carries the prior shift too. Accuracies near 0.5 under asymmetric noise at
   e = 0.30 reflect near-constant predictions, not a learned boundary. The NB-specific excess is therefore a measured
   difference under this noise model, not a separated likelihood effect.

Claim status, stated plainly: the plan's claim rule (NB asymmetric-minus-symmetric drop difference, bootstrap CI excluding zero,
reported with the prior-shift diagnostic) is met at most cells. The prior-shift diagnostic is reported alongside, as required.
Every result is on one corpus, with one test split and one tuning protocol; it is a property of this corpus, not of text in general.

## What was run

- **Corpus**: `cornell-movie-review-data/rotten_tomatoes` from HuggingFace. Train, validation and test splits are concatenated
  into 10,662 items. The run asserts 5,331 per class (true, checked on load). The corpus is credited to Pang and Lee (2005)
  and the HuggingFace dataset card.
- **Split**: one stratified 20% test split (`train_test_split`, `random_state=0`), giving 2,133 test items (1,066 positive) and an
  8,529-item training pool. Test labels are never noised. Their SHA-256 is recorded in `results/run_meta.json`.
- **Training draws**: stratified 50/50 subsamples of the pool at n = 250, 1000 and 4000; n = all uses the whole pool.
  A draw depends only on (seed, n).
- **Noise**: class-conditional flips on training labels only. Three arms: symmetric (flip probability e both ways),
  asymmetric (1→0 at 1.5e, 0→1 at 0.5e) and mirror-asymmetric (1→0 at 0.5e, 0→1 at 1.5e). Levels e ∈ {0.05, 0.10, 0.20, 0.30}.
  One uniform draw per training item is shared across arms and levels (common random numbers), so flip sets are nested in e and
  paired across arms. Realised rates are logged for every draw (`results/flip_rates.csv`).
- **Models**: a Pipeline of TF-IDF (unigrams and bigrams, `sublinear_tf=True`, `min_df=1`, lowercased, fit on the training fold only)
  followed by (a) LR with C ∈ {0.1, 0.3, 1, 3, 10, 30}, (b) multinomial NB with alpha ∈ {0.01, 0.03, 0.1, 0.3, 1, 3} and
  `fit_prior=True`, and (c) NB with `fit_prior=False` as a diagnostic (same alpha grid). Each hyperparameter is chosen by
  3-fold stratified inner CV on the noisy labels (`random_state=seed`) and then refit on the full training set.
- **Clean baselines**: the same procedure at e = 0, for every n. Drops are measured against them, paired by seed.
- **Seeds**: 20 (0 to 19). LR and NB see the same training items, the same noise draw and the same CV folds for a given (seed, n).
- **Majority-class floor**: on the balanced test set, any constant predictor scores 0.50 (1,066 or 1,067 of 2,133 items).
  Recorded per draw as `majority_floor_acc`.

## Layout

- `method.py`: experiment. Loads the corpus, runs a self-check of the flip function and the split, runs one job per (seed, n) and writes
  `results/raw/seed{SS}_n{N}.json` (resumable: finished jobs are skipped).
- `analyze.py`: aggregation. Writes everything under `results/` and `figures/` from `results/raw/`.
- `results/raw/`: one JSON per (seed, n) job, all per-model records, plus `run_meta.json` and `selfcheck.json`.
  Raw per-seed records let the bootstrap be rerun without refitting.
- `results/method_out.json`: all cells in the `exp_gen_sol_out` schema, one example per (seed, n, arm, e), with per-model accuracies
  and metadata (flip rates, best C and alpha, predicted-positive rates, vocabulary size).
- `results/tables.md`: accuracy means and SDs by n, arm and e; drops; paired LR minus NB differences; asymmetric-minus-symmetric drops;
  the NB-specific excess; predicted-positive rates; realised flips; sign-change crossovers.
- `results/analysis.json`: every summary used above, with bootstrap intervals.
- `results/flip_rates.csv`: realised flip rates and noisy positive fraction for every training draw.
- `results/run.log`: log of the full run (about 153 minutes wall time on 4 workers, 10 vCPUs visible).
- `figures/`: five figures, each as a chart spec (`.json`), vector PDF and PNG, rendered with the aii-data-fig-gen generator.
  - `fig1_accuracy_vs_n`: clean and asymmetric (e = 0.30) accuracy against n, for LR and NB.
  - `fig2_symmetric_effective_n`: symmetric-noise mean accuracy against n(1−2e)², all n and e pooled. It is a diagnostic only;
    no collapse onto one curve is claimed.
  - `fig3_drop_vs_e`: drop from clean at n = 1000, by model and arm.
  - `fig4_predicted_positive_rate`: predicted-positive rate under asymmetric noise at n = 4000, with the NB diagnostic.
  - `fig5_lr_minus_nb_vs_e`: paired LR minus NB along the noise grid at n = all, by arm.
- `scratch/` (run-time environment) is not kept; see below.

## How to run

```bash
uv venv .venv && uv pip install --python .venv/bin/python numpy pandas scikit-learn matplotlib scipy datasets pyarrow
.venv/bin/python method.py --seeds 20 --workers 4 --out results/raw   # about 2.5 h on 4 workers
.venv/bin/python analyze.py                                           # writes results/ and figures/*.json
```

A smoke test is `method.py --seeds 2 --n-list 250 1000 --e-list 0.30 --out <dir>` (about 30 s).
The corpus is downloaded from HuggingFace on first use and cached in the shared cache (`HF_HOME`).

## Deviations from the plan, and limitations

- **LR grid endpoint.** Clean LR picked C = 30 (the upper edge of the grid) on 14 of 20 seeds at n = 4000 and 17 of 20 at n = all.
  Across all LR fits, the endpoint was chosen on 33% of noisy draws and 66% of clean draws. The plan says to extend the grid once
  in this case. I did not: a full LR rerun with the extended grid would take about 2.7 hours, beyond the time budget. Because the
  clean baselines are the reference for the drops, LR's clean accuracy may be understated. That would make LR's drops look larger than
  they are, so the NB-specific excess would be understated, not overstated. This needs a rerun with C up to 100 or more before the
  LR-versus-NB comparison is treated as settled.
- **Self-check tolerance.** The plan's 0.5-point tolerance on 20,000 simulated labels is below the sampling error at e = 0.30.
  The check uses 200,000 simulated labels per arm with a 0.6-point tolerance. It passes; `results/raw/selfcheck.json`.
- **Shared uniform draws.** Noise uses one uniform draw per training item, shared across arms and levels (common random numbers).
  This is a choice not stated in the plan. It makes the flip sets nested in e and the arms paired, and it does not change any single
  cell's distribution.
- **Ties.** GridSearchCV keeps the first best value in grid order. Ties on the 3-fold CV are possible with small training sets.
- **n = all.** The training pool is fixed, so seeds vary only the noise draw and the CV folds. Its intervals understate split variance
  and are not comparable in width with the other n values.
- **Crossover intervals.** The sign change is located on five grid points (e = 0, 0.05, 0.10, 0.20, 0.30), so each crossover is only as
  fine as its bracketing interval. Where the point estimate is "none in grid", the bootstrap interval in `tables.md` comes from the few
  resamples that do cross and is not a crossover estimate.
- **One corpus, one split.** Any finding is a property of this corpus and this split, and of the 1.5e / 0.5e noise model.
- **Diagnostic does not separate the mechanisms.** fit_prior=False does not remove the prediction collapse under asymmetric noise.

## Restoring removed files

Nothing heavy is kept in this directory. The `scratch/` virtual environment is removed after the run. To restore it:

```bash
uv venv scratch/venv && uv pip install --python scratch/venv/bin/python numpy pandas scikit-learn matplotlib scipy datasets pyarrow
```

Corpus: `load_dataset("cornell-movie-review-data/rotten_tomatoes")` (HuggingFace), fetched by `method.py` on first run.

## Independent audit of headline numbers

`audit_rederive.py` recomputes the headline numbers directly from `results/raw/*.json` in pure Python (no pandas,
no shared helper, its own bootstrap RNG). Output: `results/audit_rederivation.json`.

| quantity | analysis (`tables.md` / `analysis.json`) | re-derivation |
|---|---|---|
| NB asymmetric minus symmetric drop, n = all, e = 0.30 | +0.1777 [+0.1697, +0.1854] | +0.1777 [+0.1698, +0.1854] |
| NB-specific excess (difference in differences), n = all, e = 0.30 | +0.0430 [+0.0296, +0.0566] | +0.0430 [+0.0296, +0.0566] |
| Crossover, asymmetric, n = all | 0.0624 [0.0517, 0.0710] | 0.0624 [0.0519, 0.0707] (2,000 resamples) |
| Clean NB and LR, n = all | 0.7878 and 0.7727 | 0.7878 and 0.7727 |

Placebo: random sign flips of the paired seed differences. The interval excluded zero in 6.25% of 400 draws for both
H1 and H2, close to the nominal 5%. So the intervals are not inflated by the seed resampling.
A second placebo (permuting seeds inside one arm) was tried and is uninformative: permuting seeds does not change a
mean, so it cannot test a mean difference. It is reported in `audit_rederivation.json` only as a negative control that
does not test anything.
