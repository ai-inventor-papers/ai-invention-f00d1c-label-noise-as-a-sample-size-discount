# Label noise and which text classifier wins (Rotten Tomatoes, CPU only)

## Question

Does symmetric training-label noise move the training-set size at which
L2 logistic regression (LR, TF-IDF uni+bigrams) overtakes multinomial naive
Bayes (NB, TF-IDF uni+bigrams) on sentence-level sentiment? Also tested: whether
both learning curves collapse when plotted against effective size
n(1-2e)^2. Scope: one corpus (Rotten Tomatoes snippets), linear models, uniform
symmetric flips on training labels only.

## Status of this run (read first): INCOMPLETE, no effect estimates

**No experimental results were produced.** The study code is complete and was
smoke-tested, but the full grid did not finish within the time budget, so the
analysis, figures and collapse test were never run. The files in `results/` are
only the data split, the test-label hash, the pooled corpus and the clean-label
prediction arrays for the seeds that finished. No crossing, paired difference,
collapse statistic or figure in this folder should be read as a result.

What happened:
- The planned 20-seed run completed 48 of 80 (n, seed) jobs, then was stopped: at the rate observed, the n = ALL cells could not finish in time. Its per-draw rows were only written when the whole grid completed, so those 48 jobs' metrics were lost when it was stopped. The log is kept in `results/run_aborted_20seed.log`.
- A 3-seed rerun (seeds 0–2) was started. Its n = 250, 1000 and 4000 jobs finished, and the n = ALL jobs were still running at 13:29 (seven noise rates each). It was stopped at about 13:33 because the control stage and analysis could not follow in time. Nothing from it was written to a per-draw file.

To finish: `uv run method.py --stage all --seeds 20` on an unloaded machine; allow several hours,
since n = ALL with C = 100 takes roughly 2–3 minutes per fit. Smoke-test timings are in the run log.

## Layout

- `method.py` — full pipeline: data, grid (LR, NB, NB_counts, majority), control (LR_fixedC), analysis, figures. Run with `--stage all --seeds 3`.
- `results/pool.csv` — the 10662 pooled reviews (idx, text, label). Text file, kept.
- `results/test_idx.json`, `results/train_pool_idx.json` — the fixed stratified split (test 2133, train pool 8529, random_state 0).
- `results/test_label_hash.txt` — SHA-256 of the clean test labels, checked again after the run.
- `results/per_draw.csv` — one row per (n, seed, e, model), the raw material for every number.
- `results/paired_diff.csv` — mean paired difference LR − NB per (n, e) with bootstrap CIs.
- `results/crossings.json` — noise rate at which the sign of LR − NB changes, per n, with CI or censoring status; also the LR_fixedC − NB control.
- `results/clean_baselines.csv` — clean-label (e = 0) accuracy per n: LR, NB, LR_fixedC, NB_counts, majority, plus a paired item-level bootstrap of LR − NB.
- `results/reference_nb_counts.csv` — count-feature NB next to TF-IDF NB (reference only).
- `results/collapse.json` — RMS residuals under the raw and effective axes, with seed-level bootstrap CI, for each model.
- `results/clean_correct_n*_seed*.npz` — per-item clean-label correctness for LR and NB (input to the item-level bootstrap).
- `results/c_fixed.json` — the per-n fixed C used by the LR_fixedC control.
- `results/run.log` — full log of the run that produced these files.
- `figures/accuracy_vs_n.png`, `figures/accuracy_vs_neff.png` — see the figure notes below.
- `scratch/` — intermediate copies of the split and pool (regenerable). Not part of the results.

## How to run

```
uv venv && uv pip install scikit-learn numpy pandas scipy matplotlib datasets
uv run method.py --stage all --seeds 3 --procs 6
```

Stages can be run separately: `data`, `grid`, `control`, `analyze`, `figures`, `hash`.
Versions used: scikit-learn 1.7.2, numpy 2.2.6, pandas 2.3.3, datasets 5.0.1 (system Python on Linux).

## Design (what was implemented)

- Data: `cornell-movie-review-data/rotten_tomatoes`, train + validation + test pooled to 10662 rows, 5331 per class (asserted). Stratified 80/20 split, random_state 0: 8529 training pool, 2133 test. Test labels are never noised.
- Training sizes: n = 250, 1000, 4000 and ALL (8529). Subsets are stratified draws with `RandomState(seed)`.
- Noise: uniform symmetric binary flips. One uniform draw per training item per seed (`RandomState(1000+seed)`); item flips at e iff u < e. Flip sets are nested across e (common random numbers).
- Features: TF-IDF uni+bigrams (and count uni+bigrams for the reference NB), fit on the training subset texts only. Labels are not used.
- Tuning: LR chooses C from logspace(-2, 2, 5) and NB chooses alpha from [0.01, 0.1, 0.3, 1, 3] by 3-fold stratified inner CV on the noisy labels; ties go to the smaller value; refit on the full noisy subset.
- LR_fixedC control: C fixed to the per-n median (in log space, rounded to the grid) of the clean-label choices, no inner CV.
- Majority floor: `DummyClassifier(most_frequent)` on the noisy labels.
- Paired difference d = acc_LR − acc_NB on the same subset, flip mask and inner folds.
- Crossing: first zero of the mean d along the noise grid, by linear interpolation. If the sign at e = 0 equals the sign at e = 0.30, the crossing is **censored** and no value is reported. The plan's extra branch "already crossed at e = 0" has no operational definition distinct from this sign rule, so it was not used. CIs: seeds resampled jointly across all e, 2000 resamples; the censored fraction is reported.
- Collapse: one quadratic in log10 n (raw) and one in log10 n(1−2e)² (effective), fit to all 28 (n, e) cells of each model. Statistic = RMS_raw − RMS_eff, with a 2000-resample seed bootstrap CI. Cells with n_eff < 100 are flagged, kept in the primary fit as the plan says, and a sensitivity fit without them is also reported.

## Departures from the plan

1. **3 seeds instead of 20.** Forced by the time budget (see Status). All CIs and the collapse test are based on 3 seeds.
2. **Figure library.** The aii-data-fig-gen, aii-json, aii-python and aii-long-running-tasks skills named in the todo list were not available in this session. Figures are drawn with plain matplotlib (default fonts, white background). The standard house style could not be applied.
3. **Platform.** Linux with 10 CPUs (the plan assumed macOS with an MPS device). No GPU is used; all fitting is scikit-learn on CPU. The device line is not needed.
4. **Noise grid** kept at seven levels as planned.
5. **"Already crossed at e = 0"** branch not implemented as a separate status (see Design).
6. **Shared cache.** The plan's shared-cache folder did not exist here; the Hugging Face cache sits at the default location outside the workspace.
7. **Aborted 20-seed run.** Its log is kept at `results/run_aborted_20seed.log` for transparency. Its results are not used.

## Restoring removed files

Nothing in this workspace was marked for deletion. The dataset can be rebuilt with
`uv run python -c "from datasets import load_dataset; load_dataset('cornell-movie-review-data/rotten_tomatoes')"`
and `uv run method.py --stage data` regenerates `results/pool.csv` and the splits.

## Output files (partial, one cell)

`full_method_out.json`, `mini_method_out.json` and `preview_method_out.json` hold real predictions
from `make_outputs.py`: the clean-label (noise rate 0) cell at n = 250, seed 0, for LR (C = 100) and NB
(alpha = 0.3), on all 2133 fixed test items. Clean accuracy: LR 0.6160, NB 0.6151. This is one
cell of the planned grid and is not a study result. It does not test any noise effect.

## Restoring removed files

- `scratch/` (regenerable): `uv run method.py --stage data` rebuilds the pooled corpus and the split.
- `__pycache__/` (regenerable): created automatically on the next Python run; `uv run method.py --stage data` recreates it.
