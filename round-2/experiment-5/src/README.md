# Where small label noise flips the winner

CPU-only study. On the Rotten Tomatoes sentence-polarity corpus (Pang and Lee, 2005), we ask at what overall rate of small, asymmetric training-label noise logistic regression on TF-IDF uni+bigram features overtakes multinomial naive Bayes on clean test accuracy, and whether naive Bayes' extra penalty is a shift in class prior or corruption of its per-word likelihoods.

## Design

- **Data.** `cornell-movie-review-data/rotten_tomatoes`, train+validation+test concatenated into 10,662 snippets (5,331 per class; the count check passes).
- **Split.** `StratifiedShuffleSplit(test_size=0.2, random_state=20260101)`: pool 8,529 (4,265 pos / 4,264 neg), clean test 2,133. Indices in `results/split.json`. Test labels are never noised.
- **Seeds.** 20 seeds (0-19). Per seed, class permutations come from `default_rng(1000+s)`; a balanced training draw of size n is the first n/2 positives and n/2 negatives of that permutation. Flip uniforms come from `default_rng(5000+s)`.
- **Arm A (asymmetric noise, training labels only).** Positives flip with probability min(1.5e, 1), negatives with 0.5e, so the overall rate is e. e in {0, .01, .02, .03, .04, .05, .06, .08, .10, .30}. Flip sets are nested across e, and both models see identical noisy labels.
- **Arm B (prior-only control).** Clean labels, positive share p = 0.5 - 0.5e (p = 0.45 at e = 0.10, p = 0.35 at e = 0.30), at n = 4000 and 6000. n = all is infeasible for Arm B (it needs 5,544 negatives; the pool has 4,264), so it is logged and not run.
- **Models.** TF-IDF (1,2)-grams, fit on each draw's training texts only (no labels). LR: liblinear L2, C in logspace(-2, 2, 13). MNB: alpha in {0.01, 0.03, 0.1, 0.3, 1, 3}. Both are chosen by 3-fold stratified inner CV on the noisy labels, with ties going to the smaller value. Each model is then refit on all training items and scored on the clean test set.
- **Analysis.** Paired differences LR minus NB on identical draws. 10,000 seed-bootstrap resamples (one index matrix shared by all cells) for 95% intervals. Sign-change location by linear interpolation on the 9-point e grid, with a censoring flag and the fraction of resamples without a crossing. C capped at 30 as a sensitivity check. NB-specific excess and the pre-set mechanism rule f = Arm B excess / asymmetric excess at e = 0.30.

## Results (full run, 20 seeds, 1,080 draw records)

Sign change (LR overtakes NB), mean over seeds with 95% bootstrap interval:

| n | crossover e | 95% CI | resamples with no crossing | cap at C<=30 |
|---|---|---|---|---|
| 250 | 0.035 | [0.006, 0.074] | 0.1% | 0.038 [0.007, 0.088] |
| 1000 | 0.041 | [0.028, 0.054] | 0% | 0.042 [0.027, 0.055] |
| 4000 | 0.050 | [0.028, 0.056] | 0% | 0.047 [0.029, 0.056] |
| 6000 | 0.035 | [0.016, 0.043] | 0% | 0.036 [0.018, 0.043] |
| all (8,529) | censored (LR already ahead at e = 0) | - | 93% | censored |

- **Clean labels (e = 0).** NB is ahead at n = 250, 1000, 4000 and 6000 (mean LR minus NB between -0.005 and -0.011). **At n = all, LR is ahead on clean labels** (+0.0026, interval [0.0017, 0.0034]). This contradicts the prior-work expectation that NB leads on clean labels at every n, so it is reported as a finding and not dismissed. It is also tied to the C grid: LR picks C = 100 (the upper edge) on 15 of 20 seeds at clean n = all. The capped analysis is also censored there, so the sign at n = all is not established by this design.
- **Mechanism.** Asymmetric excess at e = 0.30: 0.042 [0.027, 0.057] at n = 4000 and 0.054 [0.042, 0.066] at n = 6000. Prior-only excess at p = 0.35: 0.056 [0.052, 0.060] and 0.054 [0.051, 0.057]. The ratio f is 1.34 [0.99, 2.05] at n = 4000 and 1.00 [0.81, 1.29] at n = 6000. Both fall in the pre-set **marginal-shift** band (f >= 0.5). Here the class-share shift alone reproduces the whole NB penalty, so the data do not point to corrupted per-word likelihoods. The rule is applied to point estimates. The f intervals are wide because the excess is a difference of small quantities.
- **Realised flip rates.** At e = 0.10 the overall rate is 0.100-0.101 on average, positives 0.151 against the 0.15 target, negatives 0.050 against the 0.05 target.

## Checks and caveats

- Dataset count check passes (10,662 rows; 5,331 per class). Split is 8,529 / 2,133. No NaN results. 0 unit errors. The Arm B share check is exact on all 80 draws.
- The flip tolerance check (overall within 0.01 of 0.10) passes for 19 of 20 seeds at n = 4000. The observed SD is 0.0049 against a binomial expectation of 0.0047, so the 0.01 tolerance is close to 2 SDs. The per-class check (0.02) passes for 19 of 20 positive-class and 20 of 20 negative-class seeds.
- Edge hits are common and affect the reading. LR at C = 1e-2 (lower edge): 12 of 20 seeds at n = 250 and e = 0.30, 5 of 20 at n = all and e = 0.30. LR at C = 100 (upper edge): 15 of 20 at clean n = all. The capped-at-30 sensitivity moves the n = 250 crossover and its CI, but does not change the n = 1000-6000 values much. It does not rescue a sign at n = all.
- One corpus and one fixed test split. The n = all cell varies only noise and CV folds. Results describe this corpus only. The symmetric-noise negative result is not re-run.
- Accuracy here is a single 2,133-item test split. The intervals are over training draws, so they do not include the test-split sampling error.

## Layout

| Path | What it is |
|---|---|
| `method.py` | Complete pipeline: data, draws, noise, models, resumable unit runner, analysis, figures. |
| `pyproject.toml` | Pinned versions of the packages the full run used (Python 3.12.14). |
| `results/audit_rederive.py`, `results/audit_rederive.json` | Independent re-derivation of the headline numbers from raw records, with placebo and sign-flip checks (see `reproducibility.md`, section 6). |
| `full_method_out.json` | Full run: 1,080 per-draw records (as `datasets` examples), analysis tables, sign changes, excess, mechanism rule, edge hits, checks, deviations. |
| `mini_method_out.json` | Mini run: seeds 0-1, n = 250 and 1000, full e grid, Arm A only (a timing and code-path check). |
| `preview_method_out.json` | Preview run: seed 0, n = 250, e = 0 and 0.10. |
| `reproducibility.md` | Step-by-step rerun instructions. |
| `results/split.json` | Pool and test indices and class counts. |
| `results/full_units.jsonl` | Raw per-unit records of the full run (one line per arm, n, seed). |
| `results/mini_units.jsonl`, `results/preview_units.jsonl` | Raw records of the mini and preview runs. |
| `results/full_run.log` | Log of the full run. |
| `results/figures/fig1_accuracy_vs_noise.png` | LR and NB accuracy against e per n, with bootstrap bands. |
| `results/figures/fig2_paired_difference_vs_noise.png` | Paired difference against e per n, with zero line, crossover and CI. |
| `results/figures/fig3_armB_vs_asymmetric_excess.png` | Prior-only control against asymmetric excess at matched n. |
| `results/figure_data.json` | The raw values behind the three figures. |
| `results/mini_figure_data.json`, `results/preview_figure_data.json` | Analysis inputs for the mini and preview runs. |

## How to run

```
uv run --no-project python method.py --mode preview          # seconds
uv run --no-project python method.py --mode mini             # about 15 s
uv run --no-project python method.py --mode full --workers 2 # about 12 min on 2 vCPUs
uv run --no-project python method.py --mode full --analyze-only
```

The dataset is fetched through the Hugging Face cache. No external file is needed. No workspace-level venv is created, so there is nothing to restore.

## Deviations from the plan (all logged in `full_method_out.json` under `config.deviations_and_choices`)

- Test accuracy is stored for every LR C and NB alpha grid point. It is used only by the capped-at-30 sensitivity analysis and the edge diagnostics, never for selection. The plan's "no refitting" wording cannot yield a capped test accuracy without it.
- Training subsets are nested prefixes of a per-seed permutation, and flip uniforms are shared across n and e. This is a coupling choice, not a change to the spec's marginal distributions.
- Arm B at n = all is not run. The plan already anticipated this.
- The aii-* skills named in the task (aii-python, aii-json, aii-data-fig-gen, and others) were not registered in this session. The JSON layout follows the common `datasets`/`examples` convention as a best effort, and the figures use a fixed matplotlib style defined in `method.py`.

## Restoring removed files

No files were removed. Nothing is marked `delete` in `.aii/manifest.yaml`, and there are no heavy cache directories or checkpoints. Every output file is small and is kept in place.
