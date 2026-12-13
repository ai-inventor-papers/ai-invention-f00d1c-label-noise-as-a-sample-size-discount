# Reproducing the results

This folder is one artifact of a public repository. Start from a clone of that repository and `cd` into this folder.
All paths below are relative to this folder.

## 1. Environment

- Python 3.12 (the run used 3.12; `pyproject.toml` requires `>=3.12`).
- Ubuntu 22.04 or later, or macOS with a compatible Python. No GPU is used; everything runs on CPU.
- Hardware used for the run: 10 vCPUs visible to a WSL2 Linux guest, 53 GB RAM. The run used 4 worker processes
  and took 152.6 minutes wall time for all 80 jobs.
- Create the environment and install the pinned dependencies:

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e .
```

`pyproject.toml` pins every package to the version resolved at install time: numpy 2.5.5, scikit-learn 1.10.0, pandas 3.1.2,
scipy 1.18.1, matplotlib 3.11.2, datasets 5.2.0, pyarrow 26.0.1 (full list in the file). numpy and scikit-learn were
checked against the versions used by the run. The other pins came from a fresh install on the same index, because the
original environment was removed after the run; they were not compared with the run's own versions.

## 2. Data and credentials

- The corpus is `cornell-movie-review-data/rotten_tomatoes` on HuggingFace. `method.py` downloads it on first use with
  `datasets.load_dataset`. It needs internet access once; the HuggingFace cache is then reused.
- Environment variables: none are required. If you set `HF_HOME`, the run used the cache directory named by that variable;
  no values are stored in this repository.
- No API keys, no LLM calls, no other downloads.
- The corpus is not redistributed here; it is loaded from HuggingFace under its research-use licence. Cite Pang and Lee (2005)
  and the HuggingFace dataset card.

## 3. Commands, in order

```bash
.venv/bin/python method.py --seeds 2 --n-list 250 1000 --e-list 0.30 --out scratch/smoke   # smoke test, about 30 s
.venv/bin/python method.py --seeds 20 --workers 4 --out results/raw                         # full run, about 2.5 h
.venv/bin/python analyze.py                                                                  # tables, method_out.json, figures
.venv/bin/python audit_rederive.py                                                           # independent re-derivation
```

Configuration is fixed in `method.py` (constants at the top): corpus counts 10,662 with 5,331 per class; one stratified
20% test split with `random_state=0`; seeds 0 to 19; training sizes 250, 1000, 4000 and all (8,529 pool items); noise
levels 0.05, 0.10, 0.20, 0.30; arms symmetric, asymmetric (1.5e and 0.5e), mirror_asymmetric (0.5e and 1.5e), plus a clean
baseline; C grid 0.1 to 30; alpha grid 0.01 to 3; 3-fold stratified inner CV; 10,000 bootstrap resamples over seeds.
The figure specs in `figures/*.json` were rendered with the aii-data-fig-gen generator
(`chart_gen.py --spec <file> --out <stem>`); that generator is an external skill and is not part of this repository.

## 4. Expected outputs

- `results/raw/seed*_n*.json`: one file per (seed, n), with the per-model records. Re-running `analyze.py` from these alone
  reproduces every table without refitting.
- `results/tables.md`: section 1 has the accuracy table; section 3 has the paired LR minus NB differences; sections 4 and 5
  have the asymmetric minus symmetric drops and the NB-specific excess; section 8 has the crossovers.
- `results/analysis.json`: the same numbers in machine-readable form.
- `full_method_out.json` (all 1,040 examples; the same content is in `results/method_out.json`), `mini_method_out.json` (first 3
  examples) and `preview_method_out.json` (mini with strings cut to 200 characters). `analyze.py` writes all of them.
  The aii-json skill's own validator and formatter refuse workspace paths in this sandbox, so the schema was checked with
  the same schema file through `jsonschema` (0 violations).
- `results/flip_rates.csv`: realised flip rates for every training draw.
- `figures/*.pdf` and `figures/*.png`: the five figures.
- `results/audit_rederivation.json`: independent re-derivation and placebo output.

Key numbers, for checking against a rerun (in the paper, these appear in the results section and in the README headline):
clean NB 0.7878 and LR 0.7727 at n = all; NB asymmetric minus symmetric drop at n = all, e = 0.30: +0.1777 [+0.1697, +0.1854];
NB-specific excess at n = all, e = 0.30: +0.0430 [+0.0296, +0.0566]; asymmetric crossover at n = all: 0.0624 [0.0517, 0.0710].

## 5. Known issues a reader should check first

- LR's inner CV selected the top of the C grid (C = 30) for 14 of 20 seeds at n = 4000 and 17 of 20 at n = all on the clean labels.
  The grid was not extended (see the README). A rerun with C up to 100 or more is the first thing to do before comparing LR
  against NB.
- The fit_prior=False diagnostic does not remove the prediction collapse under asymmetric noise.

## Restoring removed files

The `.venv` directory was removed after the run. Restore it with the commands in section 1.
