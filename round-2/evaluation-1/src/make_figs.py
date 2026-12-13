#!/usr/bin/env python3
"""Write figure specs from results/cell_summary.csv and render them with the aii-data-fig-gen generator.
Inputs : results/cell_summary.csv  (written by eval.py)
Outputs: figures/specs/*.json, figures/fig1_raw_n.{pdf,png}, figures/fig2_effective_x.{pdf,png}
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

WS = Path(__file__).resolve().parent
GEN = Path("/ai-inventor/.claude/skills/aii-data-fig-gen/scripts/chart_gen.py")
rows = list(csv.DictReader(open(WS / "results" / "cell_summary.csv")))
ART = {"dep2_3tIi": "dep2", "dep3_aZ8": "dep3"}
SERIES = [("LR", "dep2_3tIi"), ("NB", "dep2_3tIi"), ("LR", "dep3_aZ8"), ("NB", "dep3_aZ8")]


def series_for(xkey):
    out = []
    for model, art in SERIES:
        pts = [r for r in rows if r["model"] == model and r["artifact"] == art]
        pts.sort(key=lambda r: (float(r["n"]), float(r["e"])))
        import math
        xs = [round(math.log10(float(r[xkey])), 4) for r in pts]
        ys = [round(100 * float(r["mean_acc"]), 3) for r in pts]
        out.append({"label": f"{model} ({ART[art]})", "x": xs, "values": ys})
    return out


specs = {
    "fig1_raw_n": {
        "type": "scatter", "title": "Accuracy against training size (raw n)",
        "xlabel": "log10 training size n", "ylabel": "Clean test accuracy (%)",
        "aspect": "4:3", "fit": False, "series": series_for("n"),
    },
    "fig2_effective_x": {
        "type": "scatter", "title": "Accuracy against effective size x = n(1-2e)^2",
        "xlabel": "log10 effective size x (realised flip rate)", "ylabel": "Clean test accuracy (%)",
        "aspect": "4:3", "fit": False, "series": series_for("x_realised"),
    },
}
(WS / "figures" / "specs").mkdir(parents=True, exist_ok=True)
for stem, spec in specs.items():
    sp = WS / "figures" / "specs" / f"{stem}.json"
    json.dump(spec, open(sp, "w"), indent=1)
    cmd = [sys.executable, str(GEN), "--spec", str(sp), "--out", str(WS / "figures" / stem)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(stem, "rc=", r.returncode, r.stdout.strip()[-300:], r.stderr.strip()[-600:])
