# Reproducing this workspace

Status: the study code is complete, but the experiment did NOT finish. No effect estimates, crossings or collapse statistics were produced. See README.md, "Status of this run".

1. Get the artifact: clone the public repository and `cd` into this folder.
2. Python 3.10+; `uv venv && uv pip install -e .` (versions pinned in pyproject.toml; these are the versions used).
3. Downloads: the Hugging Face dataset `cornell-movie-review-data/rotten_tomatoes` is fetched on first use. No API keys or environment variables are needed.
4. Commands actually run:
   - `uv run method.py --stage data` (writes results/pool.csv, the split, the test-label hash; ~6 s)
   - `uv run method.py --stage all --seeds 3 --procs 6` on 10 CPUs (Linux, no GPU). Stopped before completion.
   - A smoke test: `method.py` stage_grid with seed 0 at n=250 and n=8529, e in {0, 0.3}; ~5 min.
   - A 20-seed run was aborted after 48 of 80 jobs (log: scratch/run_aborted_20seed.log).
5. Expected outputs when the full run completes: results/per_draw.csv, paired_diff.csv, crossings.json, collapse.json, clean_baselines.csv and figures/. None exist yet.
