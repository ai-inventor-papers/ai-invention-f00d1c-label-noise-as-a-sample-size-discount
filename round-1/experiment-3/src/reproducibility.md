# Reproducing the label-noise NB vs LR results

## 1. Getting the artifact
The workspace is published as one folder of a public GitHub repository. Clone the repository,
then `cd` into this folder (the folder that contains `method.py`).

## 2. System, Python and pinned packages
- CPU only. No GPU is used. The run was on an Apple-silicon virtual machine (2 vCPUs shared, 16 GB RAM).
- Python 3.12 (the run used CPython 3.12.14). Any Linux or macOS machine with uv should work.
- `uv` (https://docs.astral.sh/uv/) manages the environment.
- Pinned versions, as used for every result in this folder (`pyproject.toml` lists the same):
  numpy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, scipy 1.16.3, matplotlib 3.10.7,
  tabulate 0.10.0, huggingface_hub 1.1.4, pyarrow 25.0.0.
  scikit-learn must be 1.7.x: version 1.10 removed the `penalty=` argument that `method.py` uses.
- Set up the environment with `uv sync` (it creates `.venv` from `pyproject.toml`), or pass the
  pins explicitly as in section 4.

## 3. Data and keys
- Dataset: `cornell-movie-review-data/rotten_tomatoes` on Hugging Face (public, no key).
  Pooled train, validation and test splits: 10,662 snippets (5,331 per class).
- The cleaned copy `data/sentence_polarity.csv` is in the repository. Check it with
  `sha256sum -c data/sentence_polarity.csv.sha256`.
- To rebuild the copy, see README.md, "Restoring removed files".
- No API keys or environment variables are needed. No LLM calls are made.
- The user uploads folder was not used. No private input is needed.

## 4. Commands, in order
Run from this folder. `P` is the pinned package list.
```
P="--with numpy==2.2.6 --with pandas==2.3.3 --with scikit-learn==1.7.2 --with scipy==1.16.3 --with matplotlib==3.10.7 --with tabulate==0.10.0"
uv run $P python method.py selftest        # synthetic EM check, writes results/selftest.json
uv run $P python method.py run --seeds 20 --workers 2   # full experiment -> results/raw_results.csv
uv run $P python analyze.py                # tables, figures, results/summary.md
uv run $P python method.py export          # method_out.json, full/mini/preview JSON; re-checks predictions
python3 audit_rederive.py                  # independent re-derivation of headline numbers (csv module only)
```
- Seeds 0 to 19. Sizes 250, 1000, 4000 and ALL (= 8,529 training items). Noise grid
  0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30.
- `method.py run` is resumable: it skips (seed, n) pairs already in `results/raw_results.csv`.
  To rerun from scratch, delete `results/raw_results.csv` first.
- Runtime: about 8 minutes for the full run on 2 workers. The self-test takes about 5 seconds.
- The results in this folder come from one clean run of the pinned command above (the earlier run used an
  unpinned environment, which resolved to a scikit-learn version that rejects `penalty=`; those results were
  discarded and regenerated).

## 5. What a reader should get
- `results/raw_results.csv`: 3,360 rows (560 cells x 6 models).
- `results/paired_differences.csv`, `results/sign_change.csv`, `results/estimator_quality.csv`,
  `results/accuracy_by_cell.csv`, `results/restart_spread.csv`: derived tables.
- `results/summary.md`: main tables and the departures from the plan.
- `figures/*.png`: four figures.
- `method_out.json` (same content as `full_method_out.json`), `mini_method_out.json`,
  `preview_method_out.json`. Format: `datasets` groups with `input`, `output`, `metadata_*` and
  `predict_*` fields.
  - `sentence_polarity_cells`: 560 examples, one per (seed, n, e) cell, with the clean test accuracy of each model.
  - `sentence_polarity_test_predictions`: 4,266 examples, one per clean test snippet for seed 0, training
    size ALL, e in {0, 0.20}, with each model's predicted label. `export` re-derives these from the same draws
    and fails if any accuracy differs from `raw_results.csv`.
- Headline numbers to check (mean over 20 seeds, clean test accuracy):
  - LR minus NB at n = 8,529, e = 0.20: -0.0205 (95% CI [-0.024, -0.018]).
  - EM-NB (oracle e) minus NB at n = 4,000, e = 0.20: +0.0091 (CI [+0.006, +0.012]).
  - EM-NB estimate of e: 0.001 in all 560 cells.
- `audit_rederive.py` prints these from the csv with a separate bootstrap, and a placebo (random label
  swap) whose CI must cover zero.

## 6. Where these appear in the report
`results/summary.md` and the README sections "Results" and "Confirmation signals".

## Paths
Every path in this folder is relative to the workspace; scripts anchor paths on `Path(__file__)`.
No absolute server paths are used.
