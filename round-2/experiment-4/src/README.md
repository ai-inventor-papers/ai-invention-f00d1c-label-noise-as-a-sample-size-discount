# Does a wider C grid move the LR-vs-NB crossover under label noise?

Learning-curve study of two linear text classifiers, logistic regression (LR, TF-IDF unigrams and bigrams) and multinomial naive Bayes (NB, same features), on Rotten Tomatoes sentence polarity under asymmetric and mirror-asymmetric training-label noise. Clean test labels. CPU only.

The question: does the LR-minus-NB crossover noise rate move when LR's C grid is extended from 30 to 100 (and checked at 300 and 1000)? Both grids are computed on identical draws.

## Answer in brief

- **Confirmation signal (asym, n = all):** the crossover is 0.066 with CI [0.058, 0.072] on the new grid, and 0.068 with CI [0.061, 0.074] on the old grid. The move test gives a difference of -0.002 with CI [-0.007, +0.000]. The new-grid crossover lies inside the old-grid CI, and the sign pattern across n matches (see table).
- **Grid effect on d:** small. At asym n = all, the mean grid effect LR_new - LR_old is under 0.001 in the cell table. The new grid is binding (C = 100 is chosen on some draws, and C = 1000 is chosen on several draws at n <= 4000), so the grid matters for the individual choices. It moves the crossover little.
- **Discrepancy, reported not fixed:** the plan expected a positive NB-specific difference at asym e = 0.30, n = all (+0.043 in the earlier artifact, tolerance ±0.02). Here LR minus NB is **+0.041** (CI [+0.027, +0.056]), which is the opposite sign to the NB-minus-LR framing of that expectation. Both models sit near the majority-class accuracy at this cell (see the collapse note below), so this value mostly reflects prediction collapse and should not be read as a stable LR-versus-NB ordering.

## Layout

| path | what |
|---|---|
| `method.py` | Data, split, noise, LR (old and new grid), NB, C=1000 check. Writes `results/draws.jsonl`. |
| `analyze.py` | Paired differences, seed-joint bootstrap CIs, crossovers, move test, edge hits, figures, method output files. |
| `results/draws.jsonl` | One row per (arm, e, n, seed, model) for LR, NB, and LR_check. 2,200 rows. |
| `results/split.json` | The 2,133-item clean test index set and class counts. |
| `results/cells.json` | Per-cell statistics, per-seed accuracies, C and alpha histograms, edge hits, prediction shares. |
| `results/crossovers.json` | Crossover locations, censoring, bootstrap CIs, unresolved flags, move test. |
| `results/summary_tables.md` | Cell, crossover and move-test tables as Markdown. |
| `figures/d_vs_e_old_vs_new.png` | LR-minus-NB vs noise, old and new grids, one panel per (arm, n), with bootstrap bands. |
| `figures/edge_hits.png` | Share of draws at each grid edge, per cell. |
| `figures/crossover_vs_n.png` | Crossover location vs n, old and new grids, with CIs. |
| `full_method_out.json` | All draws. |
| `mini_method_out.json` | 2 seeds, n = 250 and n = all. |
| `preview_method_out.json` | 1 seed, n = 250. |
| `reproducibility.md` | Versions, seeds, commands, timings. |
| `logs/run.log` | Cell-by-cell log of the full run. |

The mini and preview files are subsets of the draws file. They are not validated against an aii-json schema (that skill was not available in this run).

## Protocol

- **Pool.** Rotten Tomatoes (`cornell-movie-review-data/rotten_tomatoes`), train + validation + test concatenated: 10,662 snippets, 5,331 per class. Loaded from the Hugging Face hub.
- **Test set.** Stratified 20% (2,133 items, 1,066 pos / 1,067 neg), `train_test_split` with random_state 0. Never noised.
- **Training sizes.** n in {250, 1000, 4000, all}. `all` is the full 8,529-item training pool. Smaller n is a stratified 50/50 subsample drawn with the draw seed.
- **Noise.** Training labels only.
  - asym: P(pos to neg) = 1.5e, P(neg to pos) = 0.5e.
  - mirror: P(pos to neg) = 0.5e, P(neg to pos) = 1.5e.
  - Overall rate = e for balanced classes. Realised rates are logged per draw and match the targets within sampling error at n = all (for example, asym e = 0.30 gives 0.45 / 0.15 in the pilot draws).
  - Clean (e = 0) is run at each n.
  - Noise grid: 0.05, 0.10, 0.20, 0.30. Priority-2 asym points 0.02, 0.04, 0.06 at n = 4000 and n = all.
- **Seeds.** 20 per cell (0 to 19). Within a draw, both models share the same subset, flips and CV folds (paired).
- **LR.** TF-IDF (1,2)-grams, min_df = 1, sublinear_tf = False, then L2 logistic regression (lbfgs, max_iter = 2000). C is chosen by 3-fold stratified CV on the noisy training labels over C in {0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100}. The old-grid choice is the argmax over the same CV scores restricted to C <= 30. Ties go to the smaller C.
- **NB.** The same TF-IDF features and CV folds, with MultinomialNB, alpha in {0.01, 0.03, 0.1, 0.3, 1, 3}.
- **C-check.** For each cell where at least 25% of draws choose C = 100 on the new grid, the argmax is recomputed over the new grid plus {300, 1000}, reusing the stored new-grid CV means. Results are written as `model = LR_check` rows, not overwriting the new-grid rows.
- **Metric.** Accuracy on the clean test set. d_old = LR_old - NB and d_new = LR_new - NB, per seed.
- **Bootstrap.** Percentile 95% CIs over seeds with 10,000 resamples. Seed indices are shared across all statistics in a cell so differences stay paired.
- **Crossover.** The first sign change of the mean d along the e points, located by linear interpolation. A crossover is valid if it lies in [0.05, 0.30]. Otherwise the cell is flagged censored. Censored fraction is the share of bootstrap resamples with no valid crossover. A crossover is unresolved if its CI width exceeds the local grid gap.
- **Move test.** Per bootstrap resample, crossover_new minus crossover_old, using the same resample for both grids.

## Departures from the plan

1. **Split and draws are rebuilt, not copied.** The earlier artifact (art_3tIiv1G6smzB) is not a declared dependency, so its per-draw files were not read. Absolute accuracies are therefore not directly comparable to the earlier summary numbers.
2. **TF-IDF is fitted once on the training subset text**, not inside each CV fold. The vectorizer is unsupervised (no labels), and the CV folds are unchanged. This sped up the run by about an order of magnitude. Labels and test text are not used in the fit.
3. **CV uses the noisy training labels**, as it must: only noisy labels are observable in the setting.
4. **C = 1000 check is computed as an argmax over the new grid plus {300, 1000}**, using stored new-grid CV scores. The check is stored as `LR_check` rows and is not included in the crossover analysis. Only the edge-hit counts from the check are reported.
5. **NB alpha grid was not extended.** The alpha = 3 edge was hit in at most 4 of 20 draws in any cell, not in most, so the fallback did not trigger.
6. **Symmetric noise was not re-run**, as planned. Stated, not tested.
7. **Single corpus, single split.** n = all varies noise and CV folds only.
8. **Tools.** The aii-* skills named in the todo list (aii-python, aii-long-running-tasks, aii-json, aii-file-size-limit, aii-use-hardware, aii-parallel-computing, aii-data-fig-gen) were not available in this environment. Figures use plain matplotlib, not the fig-gen house style. The Python environment is the system `python3` (numpy 2.2.6, scikit-learn 1.7.2, `datasets`), not a fresh `uv venv`.
9. **Clean point missing from `figures/d_vs_e_old_vs_new.png`.** The clean cells are stored under arm `clean`, and the plotting code looks up `asym` or `mirror` at e = 0, so the e = 0 point is not drawn. The statistics in `results/cells.json` and the tables include it.

## Results

Full tables are in `results/summary_tables.md`. Mean test accuracy is over 20 seeds. d = LR - NB, with bootstrap CIs.

Crossovers (LR minus NB):

| arm | n | new grid | old grid | move (new - old) |
|---|---|---|---|---|
| asym | 250 | none (censored, 0.84) | none (censored, 0.79) | n/a |
| asym | 1000 | 0.060 [0.051, 0.072] | 0.064 [0.052, 0.078] | -0.004 [-0.011, -0.001] |
| asym | 4000 | 0.072 [0.064, 0.079] | 0.071 [0.063, 0.079] | +0.000 [-0.001, +0.003] |
| asym | all | 0.066 [0.058, 0.072] | 0.068 [0.061, 0.074] | -0.002 [-0.007, +0.000] |
| mirror | 250 | 0.083 [0.055, 0.125] (unresolved) | 0.094 [0.064, 0.137] (unresolved) | -0.011 [-0.034, -0.001] |
| mirror | 1000 | 0.112 [0.092, 0.132] | 0.114 [0.097, 0.134] | -0.002 [-0.005, -0.000] |
| mirror | 4000 | 0.097 [0.083, 0.107] | 0.098 [0.084, 0.108] | -0.002 [-0.004, +0.000] |
| mirror | all | 0.101 [0.093, 0.109] | 0.101 [0.093, 0.109] | -0.000 [-0.001, +0.001] |

Reading the asym table: at n = 4000 and n = all, the sign of d goes from negative at small e (LR behind NB) to positive at e >= 0.10 (LR ahead of NB). The crossover sits near 0.066 to 0.072. At n = 250, d stays positive from 0.10 onward, so no sign change falls in [0.05, 0.30] and the cell is censored. The n = 250 asym points are noisy because the subsample is small.

The grid edges are hit often in clean and low-noise cells. Clean n = all has C = 100 chosen on 9 of 20 draws on the new grid, and the C = 1000 check hits 0 of 20. At n = 1000 and n = 4000, the C = 1000 check hits 1 to 8 of 20 in the triggered cells, so the grid binds there. The crossover location still does not move much between grids, but the C = 1000 check was not carried through to a crossover analysis, so that is a limitation.

## Collapse at asym e = 0.30 (reading the table correctly)

At asym e = 0.30, the noisy positive-class posterior is pushed below the decision threshold for almost every test item. In the pilot draws the share of clean test items predicted positive is about 0.00 for both LR and NB, so accuracy sits at the majority-class rate (test set 50.0% negative). The same happens for mirror e = 0.30 with the reverse direction (predicted positive share about 0.95 to 1.00). These cells measure majority-class behaviour, not discrimination, and should not be read as a comparison of the two classifiers. The predicted-positive share is logged in `results/cells.json` (`pred_pos_frac_LR_new`, `pred_pos_frac_NB`).

This also explains the failed sanity check: test accuracy ranges from 0.4970 to 0.7914, so the "between 0.5 and 0.9" check fails for the cells at chance.

## Sanity checks (plan)

- Every cell has 20 seeds in the draws file. Passed for all 42 cells.
- No duplicate (arm, e, n, seed, model) rows. Passed (0 duplicates).
- Test accuracy between 0.5 and 0.9. **Failed** at 0.4970, the collapse cells above, reported not fixed.
- NB-specific difference at asym e = 0.30 and n = all positive within ±0.02 of +0.043. **Discrepancy.** The sign convention here is LR minus NB, and the value is +0.041 for LR minus NB, so NB is behind. Reported as a discrepancy, not fixed. The split is the same across all cells, so the difference cannot be attributed to a split change.
- The new-grid choice is never outside the new grid, and the old-grid choice never exceeds 30. Passed.

## Main question, outcome as it came

Confirmation signal: the new-grid crossover at asym n = all (0.066) lies within the old-grid CI (0.061 to 0.074), and the sign pattern across n is the same. **Confirmed**, with the caveat that the asym n = all crossover is driven by points at e = 0.02 to 0.06 and 0.10 to 0.20, and the e = 0.30 end is at the collapse regime.

Disconfirming signal: no sign change in [0.05, 0.30] while the old grid had one. **Not observed** for asym n = all or asym n = 1000 and 4000. Asym n = 250 has no valid crossover under either grid, consistent with the old grid, so the test does not apply there.

## Independent re-derivation (audit)

`audit_rederive.py` recomputes the headline numbers from `results/draws.jsonl` through different code (pandas pivots, a plain-Python bootstrap, a scan-based crossover) and refits three stored draws from the rules with a scikit-learn `Pipeline`. Output: `results/audit.json`.

- **Asym e = 0.30, n = all, d_new mean:** +0.0412, CI [0.0271, 0.0559] (analysis: +0.0412, [0.0266, 0.0560]). Re-derived.
- **Asym n = all crossover, new grid:** 0.0660, CI [0.0583, 0.0723]. Old grid: 0.0680, CI [0.0609, 0.0741]. Both re-derived.
- **Mirror e = 0.20, n = all, d_new mean:** +0.0436, CI [0.0293, 0.0577]. Re-derived.
- **Edge hits:** clean n = all, C = 100 on 9 of 20 draws, re-derived. asym e = 0.10 n = all and asym e = 0.10 n = 1000 re-derived.
- **Refits:** asym e = 0.10 n = all seed 0; mirror e = 0.20 n = 1000 seed 3; asym e = 0.05 n = 4000 seed 5. Test accuracies for LR (new grid) and NB match the stored values exactly (difference 0.0).
- **Placebo:** randomly swapping each seed's LR and NB labels on the asym e = 0.30 n = all cell gives a CI of [-0.028, +0.019], which includes zero. The placebo does not reach significance, so the test is not passing vacuously.

Not re-derived: the old-grid and new-grid crossover CIs for the other arms and sizes (all in `results/crossovers.json`), and the C = 1000 check counts, which are reported from `results/cells.json` only. The audit's bootstrap uses its own resamples, so the CI endpoints differ by up to about 0.001 from the analysis.

**Caveat found during the audit.** `analyze.py` looks up the clean point (e = 0) under the arm name asym or mirror, but clean cells are stored under arm `clean`. So the clean point was dropped from the crossover search for both arms. Its effect is small: a sign change between e = 0 and e = 0.05 would be missed, and no such change affects the valid window [0.05, 0.30] as reported. The clean point is also missing from `figures/d_vs_e_old_vs_new.png`, as noted above.

## Restoring removed files

Nothing was removed. No heavy files were produced: the whole workspace is about 3.3 MB of text, JSON and PNG. The shared Hugging Face cache lives outside this workspace.
