# Reproducibility

This folder is one artifact of a public repository. Start from a clone of that repository and `cd` into this folder. Every path below is relative to this folder.

## 1. Getting the artifact

```
git clone <repository-url>
cd <repository>/<this-artifact-folder>
```

Files: `method.py` (experiment), `analyze.py` (analysis, tables, figures, method output files), `audit_rederive.py` (independent re-derivation), `pyproject.toml` (pinned dependencies), `results/`, `figures/`, `logs/`, `full_method_out.json`, `mini_method_out.json`, `preview_method_out.json`, `README.md`.

## 2. System and Python

- Tested on Linux (Ubuntu-compatible; the run was made on WSL2 Linux with 10 cores; the machine was shared with other jobs).
- Python 3.12.14. `pyproject.toml` pins `requires-python = "==3.12.*"`.
- The run used the system interpreter, not a `.venv`. A `.venv` was not created, so there is no `pip freeze` file beyond the pins below.

Create an environment and install the pins:

```
python3.12 -m venv .venv
. .venv/bin/activate
pip install -e .
```

Pinned versions actually used (from the system interpreter that produced the results):

| package | version |
|---|---|
| numpy | 2.2.6 |
| scikit-learn | 1.7.2 |
| datasets | 5.0.1 |
| joblib | 1.5.2 |
| matplotlib | 3.10.7 |
| pandas | 2.3.3 |

scipy 1.16.3 was also present as a scikit-learn dependency; it is not imported by these scripts.

## 3. Data, downloads, environment variables

- **Dataset (public):** `cornell-movie-review-data/rotten_tomatoes` from the Hugging Face hub. `method.py` loads it with `datasets.load_dataset`. The first run downloads it; later runs use the Hugging Face cache.
- **Environment variables:** none are required. The run used the Hugging Face cache location that the execution environment sets (`HF_HOME` and related variables). Optional: set `HF_HOME` to any writable directory to control where the dataset is cached.
- **API keys:** none. No LLM calls are made.
- **Private inputs:** none. No user-supplied files were used. A reader does not need any additional copy of data.
- **Other artifacts:** none are read. The earlier artifact `art_3tIiv1G6smzB` was not used; its split and draws were rebuilt from the dataset.

## 4. Commands, in order

Seeds and configuration are fixed in `method.py`:

- Test split: stratified 20% with `random_state=0`.
- Draws: seeds 0 to 19. Training sizes n in {all, 4000, 1000, 250}.
- Noise arms: clean (e = 0), asym and mirror at e in {0.05, 0.10, 0.20, 0.30}, plus asym at e in {0.02, 0.04, 0.06} for n in {4000, all}.
- LR grid (new): C in {0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100}. Old-grid choice: C at most 30 from the same CV scores.
- NB grid: alpha in {0.01, 0.03, 0.1, 0.3, 1, 3}.
- Bootstrap: 10,000 resamples, seed `20260101` (analysis); audit uses Python's `random.Random(7)`.

```
# 1. Full sweep: 42 cells, 20 seeds each, 2,200 rows. About 40 minutes on the shared machine.
uv run method.py   # sweep (resumable) then writes the three method output files
# equivalent direct form: python method.py --out results/draws.jsonl --n all,4000,1000,250 --seeds 20 --priority2 1 --check 1 --n_jobs 2

# 2. Analysis, tables, figures, method output files
python analyze.py

# 3. Independent re-derivation and placebo (about 2 minutes, refits three draws)
python audit_rederive.py
```

Optional smoke test before the sweep: `python method.py --out results/smoke.jsonl --n 250 --seeds 1 --cells clean:0,asym:0.3 --check 0 --n_jobs 1` (about 15 seconds). The pilot and timing runs were done the same way with `--n all` and small `--seeds`. Their rows are not separate in the final file: the pilot rows are the first seeds of the final sweep.

Hardware used: CPU only, 2 workers. No GPU. Runtime: sweep about 40 minutes, analysis about 1 minute, audit about 2 minutes.

## 5. Outputs and where they are used

| file | content |
|---|---|
| `results/draws.jsonl` | One row per (arm, e, n, seed, model). Source of all numbers. |
| `results/split.json` | The test index set and class counts. |
| `results/cells.json` | Cell statistics, bootstrap CIs, edge hits, prediction shares, per-seed accuracies. |
| `results/crossovers.json` | Crossover locations, censoring, CIs, unresolved flags, move test. |
| `results/summary_tables.md` | The three Markdown tables (cells, crossovers, move test). |
| `results/audit.json` | Independent re-derivation: headline numbers, placebo, and three refits. |
| `figures/d_vs_e_old_vs_new.png` | LR-minus-NB difference vs noise, old and new grids, with bands. |
| `figures/edge_hits.png` | Grid edge hits per cell. |
| `figures/crossover_vs_n.png` | Crossover location vs n, both grids, with CIs. |
| `full_method_out.json` | All 840 draws, grouped under one dataset (`rotten_tomatoes_label_noise`), one example per draw. |
| `mini_method_out.json` | 2 seeds, n = 250 and n = all. |
| `preview_method_out.json` | 1 seed, n = 250. |
| `logs/run.log` | Cell-by-cell log of the sweep. |

The three method output files are written by `method.py` (function `write_method_outputs`) in the datasets-grouped layout: `{"datasets": [{"dataset": ..., "examples": [...]}]}`. Each example is one draw (arm, e, n, seed). Its `input` is the draw configuration as JSON, its `output` is the majority-class baseline accuracy on the clean test labels (0.500469), and `predict_LR_old`, `predict_LR_new`, `predict_NB` and, where run, `predict_LR_check` are clean-test accuracies. The per-test-item predictions were not stored, because the full sweep would be too large for one file. Validation was a structural check (keys, types, grouping), not an aii-json schema run, because that tool was not available.

Where the numbers appear: `README.md` (answer, tables, departures, audit). The paper-facing numbers are the crossover table and the paired difference table in `results/summary_tables.md`.

## 6. Notes on re-running

- The full sweep resumes from `results/draws.jsonl`: cells already complete are skipped. To regenerate from scratch, remove `results/draws.jsonl` first.
- Outputs depend on the scikit-learn and numpy versions above; LR solver convergence and TF-IDF tie-breaking can differ on other versions, which would change individual draws slightly.
- Removed files: none. Heavy files: none. The whole folder is about 1.2 MB of text, JSON and PNG.
