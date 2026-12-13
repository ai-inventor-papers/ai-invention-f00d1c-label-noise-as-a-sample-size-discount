# Reproducibility

This folder is one artifact of a public repository. Start from a clone of that repository and `cd` into this folder. Every path below is relative to this folder. The code anchors all paths on `Path(__file__)`-equivalent `os.path.abspath(__file__)`, so it runs from any clone location.

## 1. Platform and Python

- Tested on Linux (WSL2 kernel 6.18, Ubuntu-style userland, x86_64). Any Ubuntu 22.04 or 24.04 machine with `uv` should behave the same.
- Python 3.12.14 (`requires-python = "==3.12.*"` in `pyproject.toml`).
- No GPU. No system packages beyond `uv` and Python. No Docker.

## 2. Environment and pinned versions

The pins in `pyproject.toml` are the versions the full run used:

| package | version |
|---|---|
| numpy | 2.2.6 |
| scikit-learn | 1.7.2 |
| scipy | 1.16.3 |
| pandas | 2.3.3 |
| matplotlib | 3.10.7 |
| datasets | 5.0.1 |

The run did not create a `.venv`. It used `uv run --no-project`, which picks the interpreter that already had these packages. A clean reader should either run that command in an environment with the pinned versions, or create one with `uv venv --python 3.12 && uv pip install -r <(uv pip compile pyproject.toml)` and then use `uv run --no-project` in that venv. I did not test the second route.

## 3. Data and credentials

- Data: `cornell-movie-review-data/rotten_tomatoes` from the Hugging Face Hub (public, no login needed). The first run downloads it into the Hugging Face cache (`HF_HOME` or `~/.cache/huggingface`). Fallback id `rotten_tomatoes` is tried automatically.
- Environment variables: none required. The execution environment had a Hugging Face token variable set, but this public dataset does not need one.
- No inputs from other artifacts and no user-uploaded files. Nothing is private.

## 4. Commands, in order

Run from this folder.

```
uv run --no-project python method.py --mode preview            # 1 seed, n=250, e in {0, 0.10}; about 8 s
uv run --no-project python method.py --mode mini --workers 2   # 2 seeds, n=250 and 1000, full e grid; about 15 s
uv run --no-project python method.py --mode full --workers 2   # 20 seeds, 140 units; about 12 min
uv run --no-project python results/audit_rederive.py           # independent re-derivation of headline numbers; seconds
```

Hardware for the reported run: 2 worker processes on a 10-core WSL2 guest (the plan's 2-vCPU budget), about 53 GB RAM, no GPU. Full run wall time was 702 s.

Settings, all fixed in `method.py`:
- Split: `StratifiedShuffleSplit(test_size=0.2, random_state=20260101)` → pool 8,529 (4,265 / 4,264), test 2,133.
- Seeds: 0-19. Class permutations `default_rng(1000+s)`; flip uniforms `default_rng(5000+s)`.
- Inner CV: `StratifiedKFold(3, shuffle=True, random_state=s)` on noisy labels.
- LR: liblinear, L2, C in `logspace(-2, 2, 13)`. NB: alpha in {0.01, 0.03, 0.1, 0.3, 1, 3}.
- Bootstrap: `default_rng(20260102)`, 10,000 resamples over seeds.
- The audit uses its own RNG (`default_rng(7)`, 20,000 sign flips).

Resumability: rerunning `--mode full` skips units already in `results/full_units.jsonl`. `--analyze-only` regenerates the JSON, tables and figures from saved units in about 5 s.

## 5. What a reader should get, and where it appears

| output | content | where it is used |
|---|---|---|
| `full_method_out.json` | 1,080 draw records; accuracy and paired-difference tables; sign-change estimates with CIs and censoring flags; capped-at-30 sensitivity; NB-specific excess; mechanism rule; edge hits; checks; deviations | README "Results" table; all headline numbers |
| `mini_method_out.json`, `preview_method_out.json` | 2-seed and 1-seed code-path runs | smoke tests only |
| `results/figures/fig1..fig3*.png` | accuracy vs noise; paired difference with crossover markers; prior-only vs asymmetric excess | README |
| `results/figure_data.json` | raw values behind the three figures | check figures |
| `results/split.json` | split indices and class counts | dataset check |
| `results/full_units.jsonl` | raw per-unit records (the source of every number) | audit |
| `results/audit_rederive.json` | independent re-derivation and placebo results | this document, section 6 |

Headline numbers (full run, 20 seeds):
- Crossover (LR overtakes NB) at n = 250, 1000, 4000, 6000: e = 0.035, 0.041, 0.050, 0.035.
- n = all: no crossover in the grid. LR is ahead on clean labels (mean +0.0026).
- Mechanism ratio f at e = 0.30: 1.34 at n = 4000 and 1.00 at n = 6000. Both fall in the marginal-shift band.

## 6. Audit: how the headline numbers were checked

`results/audit_rederive.py` re-reads `results/full_units.jsonl` line by line with pandas, not the analysis fields, and recomputes:
- every mean paired difference used in the sign-change search: the crossover values match the main analysis to four decimals at every n, and n = all is again censored;
- the mechanism ratio f at n = 4000 (1.341) and 6000 (0.997): match;
- the clean sign at n = all: match.

Significance checks use a sign-flip randomisation test on seed-level paired differences. Observed p-values: n = 4000 at e = 0.10: p = 0.00005; e = 0.30: p = 0.0002; n = all at e = 0: p = 0.0003.

Placebos:
- Same-draw LR minus LR: the difference is exactly zero in every cell. Pass.
- Cross-seed LR minus LR (seed s minus seed s+1, cyclic): mean is zero by construction, so p = 1.0. This checks only that the test does not reject a zero-mean input. It is not a power test, and the rejections above are the real evidence.

The bootstrap CIs in `full_method_out.json` come from the main analysis. The audit did not recompute them. Their point estimates were verified.

## 7. Known limits

- One corpus and one fixed test split. The n = all cell varies only noise and CV folds.
- The n = all sign and the C = 100 upper edge: LR picks C = 100 on 15 of 20 seeds at clean n = all. The sign is therefore conditional on this grid. The capped-at-30 analysis is also censored there.
- Several cells have LR at the lower edge (C = 0.01) at e = 0.30. These are reported in `edge_hits`.
- The flip-rate tolerance check passes 19 of 20 seeds, not all 20, at the plan's 0.01 threshold. The observed SD is close to binomial (0.0049 vs 0.0047).
