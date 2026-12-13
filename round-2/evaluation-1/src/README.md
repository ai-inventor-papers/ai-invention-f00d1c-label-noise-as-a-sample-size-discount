# Does accuracy under symmetric label noise collapse onto n(1-2e)²?

A retrain-free re-analysis of the per-draw records from two existing sentiment studies on the Rotten Tomatoes
sentence-polarity corpus. It asks whether clean-test accuracy for L2 logistic regression (LR) and uncorrected
multinomial naive Bayes (NB), both on TF-IDF unigram and bigram features, collapses onto the effective size
x = n(1-2e)² when training size n and symmetric label-noise rate e vary together.

## Headline result

Spread ratio R = RMS(x) / RMS(raw n), with 4-knot monotone fits to 20 cell means per model, and 95% seed-level
percentile intervals from 2000 bootstrap resamples. The pre-set rule is "collapse supported" when the upper bound
is below 0.75.

| Draws | Model | R (point) | 95% CI | Pre-set rule |
|---|---|---|---|---|
| dep2 (3tIi, symmetric arm) | LR | 0.107 | [0.086, 0.173] | supported |
| dep2 (3tIi, symmetric arm) | NB | 0.118 | [0.098, 0.161] | supported |
| dep3 (aZ8, symmetric arm) | LR | 0.136 | [0.103, 0.204] | supported |
| dep3 (aZ8, symmetric arm) | NB | 0.130 | [0.108, 0.186] | supported |
| pooled (40 draws per cell) | LR | 0.098 | [0.082, 0.141] | supported |
| pooled (40 draws per cell) | NB | 0.101 | [0.088, 0.133] | supported |

Using nominal e instead of realised flip rates gives R between 0.092 and 0.125 (`analysis.json`, `R_nominal_e`).

Descriptive exponent comparators, R_p = RMS(n(1-2e)^p) / RMS_n. The point value is smallest at p = 2 in all six
fits (rank 1 of 4):

| Draws, model | p = 1 | p = 2 | p = 3 |
|---|---|---|---|
| dep2 LR | 0.499 | 0.107 | 0.345 |
| dep2 NB | 0.509 | 0.118 | 0.359 |
| dep3 LR | 0.446 | 0.136 | 0.491 |
| dep3 NB | 0.462 | 0.130 | 0.513 |

These comparators are not corrected for multiple comparison and are description only. The p = 0 comparator is exactly
1.0 in every resample. That is expected: quantile knots on log n coincide with the four fixed raw-n knots, so the two
fits are identical.

Clean-label NB at n = 250 is 0.611 (dep2) and 0.590 (dep3), a difference of 0.021. Both are reported and the test is
run on each artifact's draws separately, so the source dependence is visible. The per-artifact fits agree.

Paired LR minus NB at n = all (clean): −0.015 for dep2 and −0.008 for dep3. Under symmetric noise at e = 0.20:
−0.021 for dep2 and −0.021 for dep3 (seed-level bootstrap intervals in `results/analysis.json`).

## What this does and does not show

- The collapse is clear in the data. In `figures/fig2_effective_x.png`, the cell means from both artifacts and both
  models fall close to one curve when plotted against log10 x. The same points spread out against raw n
  (`figures/fig1_raw_n.png`). Points at similar x but different n and e sit close together, for example dep3 NB at
  (n = 1000, e = 0.10), x = 647, accuracy 64.4%, and (n = 4000, e = 0.30), x = 638, accuracy 65.0%.
- The fits are in-sample. Each model has 20 cell means, a 4-knot monotone curve and 16 residual degrees of freedom.
  The intervals reflect seed variation in a fixed design, not generalisation to other corpora. The claim is limited
  to this corpus.
- The comparator result (p = 2 best) is evidence that the squared term is preferred over these other exponents on
  this design. It is not a corrected test.
- LR edge hits: in dep2, LR's best C sat at the top of the grid (C = 30) for 17 of 20 seeds at n = all, clean, and 14
  of 20 at n = 4000, clean (`analysis.json`, `edge_hits_by_cell`). Excluding every cell with an edge hit leaves
  3 cells, too few for a 4-knot fit, so the edge sensitivity is reported as not estimable. dep3 stores no LR C value,
  so its edge hits cannot be checked.
- The two artifacts' LR curves sit about 1 to 2 points apart at mid x (see figure 2). This is a level offset.
  It does not change the collapse ratios.
- The e = 0 cells are each artifact's own clean draws (dep2 clean arm, dep3 e = 0 cells). Clean baselines from both
  are reported at every n.

## Neighbours (what was read in full, and what was not)

- **Angluin and Laird (1988), "Learning From Noisy Examples", Machine Learning 2:343–370.** Read in full from the
  open PDF saved by the fetch tool (text extracted with `pdftotext`). Theorem 2 gives a sample bound for minimising
  disagreements under classification noise rate η. The separation between correct and ε-bad hypotheses is
  ε(1 − 2η_b), where η_b is a known upper bound with η_b < 1/2. The text states that the sample size is polynomial in
  1/(1 − 2η_b). The explicit exponent sits in an equation that did not extract cleanly, so **the 1/(1 − 2η)² form in
  the plan is not confirmed from this reading**. The text also notes that Laird (1987) gave a better bound in which
  the dependence on ε is 1/ε rather than 1/ε².
- **Saerens, Latinne and Decaestecker (2002), "Adjusting the Outputs of a Classifier to New a Priori
  Probabilities", Neural Computation 14(1).** **Not read in full.** The open PDF link returned binary content, and
  the second saved PDF is a different Saerens paper ("Any Reasonable Cost Function Can Be Used for a Posteriori
  Probability Approximation"). No claim here rests on the adjustment formula. Its relation to training-label noise
  is therefore not checked, and the plan's note that it concerns test-time prior shift is also unchecked.
- **What the measured collapse adds beyond the analytic factor.** The analytic bound (if the 1/(1 − 2η)² form holds)
  only sets a sample-size scaling. The measured collapse is a finite-sample claim for two specific classifiers on one
  corpus: accuracy at a given noise level follows the same curve as accuracy at a rescaled n. It also shows that
  the squared exponent is preferred to other exponents here. It does not show that the bound is tight.

## Layout

- `eval.py`: full analysis. Reads `inputs/`, writes `results/` (`--quick` runs 50 resamples into `results/quick/`).
  Run time about 40 s.
- `make_figs.py`: builds the figure specs from `results/cell_summary.csv` and renders them with the aii-data-fig-gen
  generator.
- `inputs/dep2_3tIiv1G6smzB_full_method_out.json` and `inputs/dep3_aZ8if5rt4e7i_full_method_out.json`: copies of the
  declared dependency outputs. Only the rows used by the analysis are read: dep2 arms `clean` and `symmetric`; dep3
  `sentence_polarity_cells`, e in {0, 0.05, 0.10, 0.20, 0.30}. EM and oracle columns, the asymmetric arms and the
  mirror arm are excluded.
- `results/analysis.json`: all fits, knots, bootstrap intervals, comparators, edge hits, paired differences and config.
- `results/cell_summary.csv`: per artifact, model and cell: mean accuracy, bootstrap CI, realised flip rate, nominal and
  realised x, and LR edge hits.
- `results/boot_R.npz`: raw bootstrap distributions of each spread ratio (2000 values each), for re-checking intervals.
- `results/eval_out.json`: the cell summaries and fit results in the `exp_eval_sol_out` schema (validated; 126 examples).
- `figures/fig1_raw_n.{pdf,png}`, `figures/fig2_effective_x.{pdf,png}`, with specs in `figures/specs/`.

## Method details

- Cells: n in {250, 1000, 4000, 8529 ('all')} crossed with e in {0, 0.05, 0.10, 0.20, 0.30}, 20 cells. Seeds 0 to 19.
  e = 0 comes from the clean arm in dep2.
- Each cell's accuracy is the mean over seeds. Seed indices in each bootstrap resample are shared across cells.
- Fits: a monotone non-decreasing piecewise-linear function in log n or log x with 4 knot values, fitted by bounded
  least squares (`scipy.optimize.lsq_linear`). The knot values are v = M·θ with θ = [a, d1, d2, d3] and d ≥ 0.
- Raw-n knots: log 250, log 1000, log 4000, log 8529. x-knots: the 0, 1/3, 2/3 and 1 quantiles of the 20 log x values,
  recomputed in each resample. The positions used are stored in `analysis.json` (`knots_x_positions`).
- x uses the mean realised flip rate over the seeds in each resample (`flip` in the records). The nominal-e version is
  reported as a sensitivity.
- Pooled draws: the seeds of dep2 and dep3 are concatenated per cell (40 draws per cell). The two artifacts use
  different train/test splits, so the pooled draws are not paired.
- Seeds: `np.random.default_rng(20261213)`.

## Restoring removed files

Nothing was removed. The inputs are small text copies, and `results/boot_R.npz` can be regenerated with
`python3 eval.py`. To rebuild the inputs, copy `full_method_out.json` from the two declared dependency workspaces
(`iter_1/gen_art/gen_art_experiment_2` for dep2, `iter_1/gen_art/gen_art_experiment_3` for dep3).

## Run order

```bash
python3 eval.py           # results/
python3 make_figs.py      # figures/ (requires the aii-data-fig-gen skill at its standard path)
```

No API keys, no LLM calls and no network access are needed by the analysis.
