# Label noise, naive Bayes and logistic regression on sentence polarity

**Question.** Does a small amount of symmetric label noise change which of two simple text
classifiers, logistic regression (LR) on TF-IDF or multinomial naive Bayes (NB), generalises
better on a small public sentiment dataset? Also tested: whether an EM correction for NB, with the
noise rate estimated from noisy labels only, recovers the accuracy that noise costs.

**Answer in one paragraph.** On this corpus LR never overtakes NB, at any noise rate
(0 to 0.30) or training size (250 to 8,529), so no sign change of the paired difference exists on the
grid. The EM noise estimator fails: it returns the lower clip (0.001) in every cell, so the
"EM-corrected" NB is numerically the uncorrected NB. An oracle EM that is given the true flip rate
does beat NB at e >= 0.20 for n >= 1,000, which shows the correction has value if the noise rate were
known. The noise-rate estimate from noisy labels alone is not usable here. Full numbers are in
`results/summary.md`.

## Data

- Source: Pang and Lee (2005) sentence polarity, distributed on Hugging Face as
  `cornell-movie-review-data/rotten_tomatoes`. The train, validation and test splits were pooled to
  10,662 snippets (5,331 per class). The Hugging Face dataset card lists the license as "unknown";
  the original release is Pang and Lee's sentence-polarity data. Check the terms before reuse.
- Cleaned copy: `data/sentence_polarity.csv`; SHA-256 in `data/sentence_polarity.csv.sha256`.
- Fixed split: `sklearn.model_selection.train_test_split(test_size=0.2, stratify=y, random_state=0)`.
  Train has 8,529 items, test has 2,133. The test set is identical in every cell and never noised.
  Its label hash is in `results/test_label_hash.txt`.

## Draw definitions (verbatim from the plan)

- Seeds s in 0..19. Sizes n in [250, 1000, 4000, ALL], where ALL means all training items (8,529).
- Training subsample for (s, n): stratified sample of n items from the training split with
  `rng_sub = numpy.random.default_rng(100000 + 1000*s + n_index)`, where `n_index` indexes the size
  list. For ALL, use every training item; the seed only changes the order.
- Noise draw for (s, n, e): `rng_noise = numpy.random.default_rng(900000 + 100000*s + 1000*n_index + e_index)`,
  where `e_index` indexes the noise grid. Each training label is flipped independently with probability
  e, and a flip sends it to the other class (binary symmetric noise). The realised flip rate is recorded.
- Noise grid e in {0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30}. Every (s, n, e) cell gives one paired draw
  shared by all models.

## Models

Features: `TfidfVectorizer(ngram_range=(1,2), min_df=2, sublinear_tf=True)`, fitted on the training
subsample of each (s, n) only. The same matrix is used for all models.

- **LR**: L2 logistic regression, liblinear, C in logspace(-2, 2, 9), chosen by 3-fold stratified
  inner CV on the noisy training labels, then refit on the full draw.
- **NB**: uncorrected `MultinomialNB`, alpha in {0.01, 0.03, 0.1, 0.3, 1.0}, same inner CV.
- **EM-NB** (new): multinomial NB with EM correction for symmetric label noise.
  - E-step conditions on the observed noisy label: q_i(c) is proportional to
    pi_c * prod_v theta_cv^{X_iv} * p(yt_i | c), with p(yt_i | c) = 1-e if c = yt_i, else e.
  - M-step: pi and theta by weighted MLE with Lidstone smoothing alpha; e = sum_i q_i(1-yt_i) / N,
    clipped to [0.001, 0.499].
  - Initialisation q_i(c) = 1-e0 if c = yt_i else e0, with e0 = 0.1 (primary), restarts e0 = 0.05 and 0.25.
  - Convergence: relative change of the observed-data log-likelihood p(yt | x) below 1e-6, or 50 iterations.
  - Prediction uses pi and theta only (argmax), not e.
  - alpha chosen by inner 3-fold CV on noisy labels, each inner fold running the full EM.
- **EM-NB-oracle-e** (reference only): as EM-NB, but e is fixed to the true realised flip rate
  (floored at 0.001). Alpha is chosen by the same inner CV. Never used for selection.
- **Clean ceiling**: the e = 0 rows of LR and NB, with the same inner-CV protocol.

## Layout

- `method.py`: data, draws, all models, EM, synthetic self-test, parallel driver (resumable).
  `python method.py selftest`, then `python method.py run --seeds 20 --workers 2`.
- `analyze.py`: regenerates every table and figure from `results/raw_results.csv`.
  `uv run --with numpy --with pandas --with matplotlib --with tabulate python analyze.py`.
- `data/sentence_polarity.csv` and `.sha256`: cleaned corpus.
- `results/raw_results.csv`: one row per (model, seed, n, e); 3,360 rows = 560 cells x 6 models.
- `results/selftest.json`: synthetic EM check (N=5000, V=500, e=0.2): recovers e to 0.002 from e0 in
  {0.05, 0.1, 0.25}, and the observed-data likelihood is non-decreasing.
- `results/paired_differences.csv`: paired contrasts per (n, e), mean and 95% bootstrap CI over seeds.
- `results/sign_change.csv`: sign-change noise rate per n with interpolation and seed-bootstrap CI.
- `results/accuracy_by_cell.csv`, `results/estimator_quality.csv`, `results/restart_spread.csv`.
- `results/summary.md`: main tables, sign-change table, estimator quality, departures.
- `figures/`: accuracy against n by noise rate; collapse test against n(1-2e)^2; estimated against
  realised e; EM convergence.
- `logs/run.log`: run log.

Runtime: the full run took about 8 minutes on 2 workers (CPU only, no GPU).

## Results (clean test accuracy, mean over 20 seeds; bootstrap 95% CI in summary.md)

| n | e | LR | NB | EM-NB (e estimated) | EM-NB (oracle e) |
|---|---|---|---|---|---|
| 250 | 0.00 | 0.585 | 0.590 | 0.588 | 0.588 |
| 250 | 0.20 | 0.543 | 0.554 | 0.554 | 0.555 |
| 1,000 | 0.00 | 0.658 | 0.669 | 0.668 | 0.668 |
| 1,000 | 0.20 | 0.602 | 0.609 | 0.609 | 0.616 |
| 4,000 | 0.00 | 0.736 | 0.753 | 0.753 | 0.753 |
| 4,000 | 0.20 | 0.680 | 0.700 | 0.700 | 0.709 |
| ALL (8,529) | 0.00 | 0.772 | 0.780 | 0.780 | 0.780 |
| ALL (8,529) | 0.20 | 0.718 | 0.738 | 0.738 | 0.743 |

- **LR minus NB** is negative in every cell (per-seed sign positive in at most 45% of seeds).
  At e = 0 it is -0.005 at n = 250 and -0.008 at ALL; at e = 0.20 it is -0.012 at n = 250 and -0.021
  at ALL. The gap widens with n. The sign-change noise rate is undefined on this grid (no crossing),
  and `results/sign_change.csv` says so.
- **EM-NB minus NB** is zero within about 0.001 in every cell (CIs straddle 0 apart from tiny offsets).
- **EM-NB oracle minus NB** is positive with a CI above zero at e = 0.20 for n = 1,000 (+0.007, CI [+0.003, +0.010]),
  4,000 (+0.009, CI [+0.006, +0.012]) and ALL (+0.005, CI [+0.002, +0.008]), and at e = 0.30 for those sizes.
  At e = 0.25 the CI includes zero for n = 1,000 and ALL. At e <= 0.15 it is zero within noise.
- **Estimator quality.** e_hat is 0.001 in 100% of EM runs, at every n and every e. The realised
  e_hat-minus-e_realised error is therefore -e at every noise level. The plan's confirmation signal (b),
  e_hat within 0.02 of the realised rate at n >= 1,000, **fails**. The three restarts also return
  0.001 in every draw, so their agreement is trivial and carries no information about identifiability.
- EM converged in 100% of runs, median 7 to 14 iterations.
- **Collapse test (qualitative only).** `figures/accuracy_vs_effective_n.png` plots accuracy against
  n(1-2e)^2. NB and EM-NB fall close to one curve. LR sits lower. No formal collapse test was run,
  so this is a visual observation and not a finding.
- **Synthetic check** passes (see Layout). The plan's fallback E says: if the oracle EM does not beat
  NB at e >= 0.10 and n >= 1,000, rerun the synthetic check. That condition holds at e = 0.10 and 0.15,
  so the synthetic check was rerun (it passes, and the rerun is the one in `results/selftest.json`).
  The oracle result at e = 0.10 and 0.15 is therefore reported as a real null on this corpus, not as a
  code fault. The synthetic check does not test real text, so this is a partial answer.

## Confirmation signals (plan testing_plan, step 5)

| Signal | Expected | Outcome |
|---|---|---|
| (a) oracle-e EM beats uncorrected NB at e >= 0.10, n >= 1000 | pass | Partial: CI excludes 0 at e = 0.20 and 0.30 for n >= 1,000 (and at 0.25 for n = 4,000); not at e = 0.10 or 0.15 |
| (b) e_hat within 0.02 of realised at n >= 1,000, e0 = 0.1 | pass | **Fail**: e_hat = 0.001 everywhere |
| (b') three e0 restarts agree within 0.02 | pass | Trivially yes (all 0.001), uninformative |
| (c) EM converges for >= 95% of draws | pass | Pass (100%) |
| (d) clean rows give expected ordering at n = 4000 and ALL | expected ordering not stated in the plan | NB is at or above LR at e = 0 at every n (4,000: 0.753 vs 0.736; ALL: 0.780 vs 0.772). Recorded as a finding; the plan does not state the direction, so this is not scored as pass or fail. |

Signal (b) failed, so the plan says the identifiability caveat becomes the headline. This is that headline.

## Interpretation and limits

- The EM collapse to e = 0.001 is the identifiability problem named in the plan. The E-step
  conditions on the observed label and the MLE for e is exact, and the synthetic check with
  well-separated class-conditional word distributions recovers e (0.198 for e = 0.2). The likely
  reason on real text is that the TF-IDF NB model is misspecified and overconfident, so the likelihood
  prefers the labels as given. This was not tested further (no variant of the model was tried).
- Because the noise estimate is pinned at 0.001, alpha selection by CV on noisy labels also favours
  uncorrected fits. The plan names this bias; it is not separated from the collapse here.
- Clean-label accuracy at n = 250 is 0.585 to 0.590, below the rough 65 to 80% band in the plan. That band
  was a sanity range for the full corpus. The learning curve here is consistent with small n on this
  corpus. No change was made.
- Single corpus (sentence polarity). Generality beyond it is not established.
- The sign change is measured on a coarse grid and CIs are by seed bootstrap. Because LR never crosses
  NB, interpolation is not needed here.

## Departures from the plan

Each departure is listed with its cost.

- **(a) Symmetric flip model.** The flip matrix is one parameter e. Cost: if the true noise were
  asymmetric, the estimate would be biased. Asymmetric noise was not tested.
- **(b) E-step conditions on the observed label**, p(true | x, observed). Cost: none beyond the stated model.
- **(c) Clean ceiling** is the e = 0 rows, and the oracle-e EM is a separate reference row that is never
  used for selection. Cost: the oracle is a bound, not a fair competitor.
- **(d) Extra noise levels** 0.15 and 0.25 are included. Cost: about 40% more compute.
- **(e) Identifiability.** Mitigations were applied (clip bounds, three restarts, agreement reported).
  The estimator still failed (see results). Cost: the realistic EM-NB result is effectively NB, and the
  corrected model's advantage is only shown with the oracle.
- **(f) Single corpus.**
- **Count of ALL is 8,529**, not the 8,530 quoted in the plan (the stratified split gives 8,529 training items).
- **Test set is 2,133 items**, not the 2,132 in the plan's text.
- **Restart alpha.** EM restarts (e0 = 0.05, 0.25) reuse the alpha chosen for the primary e0 = 0.1 run.
  Cost: the restarts are not independently tuned.
- **Oracle inner CV.** The oracle-e EM also chooses alpha by inner CV on noisy labels, as the primary
  EM does. Cost: none to the reference's interpretation.
- **Optional ablation (NB on binary counts) was not run.**
- **Compute.** A smoke run (seed 0, n = 250) was done before the full run; the full run resumed from
  it. Determinism across two separate runs (the plan's draw check) was not tested.
- **Draw checks** run: the cell-mean realised flip rate at ALL is within 0.01 of e for every e
  (e.g. 0.201 at e = 0.20, from `results/accuracy_by_cell.csv` and `results/estimator_quality.csv`); the
  test-label hash is written once per run to `results/test_label_hash.txt`, and the test set is never noised;
  vocabulary size grows with n (751 at n = 250, 24,095 at ALL), confirming TF-IDF is fitted on the training
  subsample only. The test-label hash was not compared across separate runs.

## Restoring removed files

Nothing was removed. The raw Hugging Face download was deleted from `scratch/` to keep the workspace
clean; `data/sentence_polarity.csv` is the cleaned copy, with its SHA-256 recorded. To rebuild it:

```
uv run --with huggingface_hub --with pandas python -c "
from huggingface_hub import snapshot_download; import pandas as pd
p = snapshot_download(repo_id='cornell-movie-review-data/rotten_tomatoes', repo_type='dataset', local_dir='scratch/rt')
df = pd.concat([pd.read_parquet(f'{p}/{s}.parquet') for s in ['train','validation','test']], ignore_index=True)
df[['text','label']].to_csv('data/sentence_polarity.csv', index=False)"
sha256sum data/sentence_polarity.csv   # expect dd0374ce9e33d732ba576529effe751132f094c1e6751b7ddf4efe29c87303a4
```
