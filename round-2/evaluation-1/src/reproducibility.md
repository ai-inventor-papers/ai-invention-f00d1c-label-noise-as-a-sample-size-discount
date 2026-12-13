# Reproducing the sample-size collapse test under noise

## 1. Getting this artifact

The workspace is published as one folder of a public GitHub repository. Clone the repository, then `cd` into the folder
that contains `eval.py`, `pyproject.toml` and `inputs/`. Every path below is relative to that folder.

## 2. System, Python and packages

- Ubuntu 22.04 or later, or macOS. No GPU, no network access and no API keys are needed.
- Python 3.12 (the run used CPython 3.12.14; `pyproject.toml` requires `==3.12.*`).
- Pinned packages, in `pyproject.toml`: numpy 2.2.6, scipy 1.16.3, matplotlib 3.10.7, jsonschema 4.25.1.
  jsonschema is used only to check `results/eval_out.json` against the output schema.

Create the environment with `uv`:

```bash
uv venv .venv --python 3.12
VIRTUAL_ENV=.venv uv pip install numpy==2.2.6 scipy==1.16.3 matplotlib==3.10.7 jsonschema==4.25.1
```

Note on how the run was made: the analysis ran with the system interpreter (`/usr/local/bin/python3`, CPython 3.12.14)
that already had these versions. A separate pinned venv was then built with the commands above, and `eval.py`
was re-run there. Its full output matched the original run (for example, the dep3 NB spread-ratio upper bound is
0.18644 in both). No `.venv` directory is kept in the repository.

## 3. Data, inputs and credentials

- Input files, copied into `inputs/` (already in the repository, small text files):
  - `inputs/dep2_3tIiv1G6smzB_full_method_out.json`: the per-draw records of the study "Label noise and two sentiment
    classifiers" (declared dependency art_3tIiv1G6smzB). Only the `clean` and `symmetric` arms are used.
  - `inputs/dep3_aZ8if5rt4e7i_full_method_out.json`: the per-draw records of the study "Label Noise Flips the NB vs LR
    Ranking?" (declared dependency art_aZ8if5rt4e7i). Only the `sentence_polarity_cells` records are used.
- To rebuild these copies, take `full_method_out.json` from the two dependency workspaces (the `iter_1` experiment
  folders named `gen_art_experiment_2` and `gen_art_experiment_3` in the run's workspace; a reader who has the published
  repositories of those two artifacts can copy from them).
- The underlying corpus is the Rotten Tomatoes sentence-polarity data (Pang and Lee 2005). It is not needed here, since
  the analysis uses the recorded accuracies, not the raw text.
- Environment variables: none. No credentials.
- The user uploads folder was not used. No private input is needed.

## 4. Commands, in order

Run from the workspace folder, with the pinned environment active (`.venv/bin/python` below).

```bash
.venv/bin/python eval.py --quick                 # smoke test: 50 bootstrap resamples, writes results/quick/ (about 3 s)
.venv/bin/python eval.py                         # full: 2000 resamples, seed 20261213, writes results/ (about 40 s)
.venv/bin/python make_figs.py                    # figure specs and renders (needs the aii-data-fig-gen generator)
.venv/bin/python audit_rederive.py               # independent re-derivation of headline numbers and a placebo check
```

`make_figs.py` calls the figure generator at `/ai-inventor/.claude/skills/aii-data-fig-gen/scripts/chart_gen.py`, which is
part of the AI Inventor environment and is not in this repository. Without it, the CSV and JSON results are unaffected.
The PNG and PDF figures can be re-drawn from `figures/specs/*.json`.

Settings (fixed in `eval.py`): cells n in {250, 1000, 4000, 8529} crossed with e in {0, 0.05, 0.10, 0.20, 0.30};
seeds 0 to 19; 4 knots; quantile knot positions 0, 1/3, 2/3, 1 of the log-x values; pre-set collapse threshold 0.75
on the upper bound of the 95% percentile interval; comparators p in {0, 1, 2, 3}.

Runtime on the CPU used: about 3 s for the quick run, about 40 s for the full run and about 5 s for the audit.

## 5. Expected outputs and where the numbers are

- `results/analysis.json`: every fit, knot position, bootstrap interval, comparator, edge-hit count and paired
  difference, plus the configuration.
- `results/cell_summary.csv`: per artifact, model and cell: mean accuracy, bootstrap interval, realised flip rate,
  x (nominal and realised), LR edge hits.
- `results/boot_R.npz`: raw bootstrap distributions of each spread ratio.
- `eval_out.json` (in `results/`), and `full_eval_out.json`, `mini_eval_out.json`, `preview_eval_out.json` in the workspace root:
  the same results in the `exp_eval_sol_out` schema. The full file has 126 examples. `eval_out.json` is the file
  `eval.py` writes; the other three come from the aii-json formatter.
- `results/audit_rederivation.json`: the independent re-derivation and the placebo check.
- `figures/fig1_raw_n.{pdf,png}` and `figures/fig2_effective_x.{pdf,png}`.

Headline numbers a reader should get (spread ratio R = RMS(x)/RMS(raw n), point estimate, 95% interval from 2000 resamples):

| Draws | LR | NB |
|---|---|---|
| dep2 (3tIi, symmetric arm) | 0.107 [0.086, 0.173] | 0.118 [0.098, 0.161] |
| dep3 (aZ8, symmetric arm) | 0.136 [0.103, 0.204] | 0.130 [0.108, 0.186] |
| pooled (40 draws per cell) | 0.098 [0.082, 0.141] | 0.101 [0.088, 0.133] |

Clean NB at n = 250 is 0.611 (dep2) and 0.590 (dep3). p = 2 has the smallest point R of the four exponents in all six fits.

## 6. Audit

- `audit_rederive.py` parses the raw JSON with its own code, fits each curve by SLSQP on the sorted knot values, and
  recomputes the six headline ratios and the comparators at p = 1 and p = 3. Agreement with `eval.py` is to about 1e-10.
- The bootstrap intervals are not re-derived there. They come from `eval.py` alone.
- Placebo: accuracy is permuted across the 20 cells (200 permutations per artifact). The point R is then 1.0 in the
  median, and the pre-set rule (R < 0.75) passes in 0 of 200 permutations for both artifacts. The rule therefore does not
  pass on shuffled input.

## 7. Neighbour checks

- Angluin and Laird (1988), "Learning From Noisy Examples": read in full from an open PDF (text extracted with
  `pdftotext`). Theorem 2 separates correct and bad hypotheses by ε(1 − 2η_b). The sample size is polynomial in
  1/(1 − 2η_b). The explicit exponent is not confirmed from the extracted text.
- Saerens, Latinne and Decaestecker (2002), "Adjusting the Outputs of a Classifier to New a Priori Probabilities":
  not read in full. No claim relies on it.

## Restoring removed files

Nothing was removed from this workspace. The inputs in `inputs/` and the result files can be regenerated with the
commands in section 4 from the two dependency workspaces.
