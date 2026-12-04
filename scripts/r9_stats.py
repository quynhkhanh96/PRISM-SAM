"""
R9 statistics (R7 layer) on the per-instance files for the scaling experiment.

    python scripts/r9_stats.py [--n_boot 10000] [--mode crossed|nested]
    -> <results_root>/analysis/R9/r9_stats.md, r9_stats.json

Method: prismsam/r7.py (agreed Dec 4): crossed bootstrap + seed-level paired t,
union CI, p = max, Holm within PR and within CE, verdicts with δ = 20 % of the main
gain. --mode nested reproduces the pre-Dec-4 numbers (regression check only).

Comparisons: adjacent N (larger − smaller), N=400 − N=100, and per N the
fraction of the main gain recovered, (N − SAM1) / (main − SAM1) (descriptive,
not Holm-corrected).

This module also re-exports the shared engine under its old names (PR_METRICS,
CE_METRICS, load_pr, load_ce, build_family, bootstrap, holm, analyse, fmt_num), so
c1_stats.py and ovis_tok0_table.py keep working.
"""

import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from build_fewshot_r9 import NS, N_REUSED  # noqa: E402
from r9_table import exp_name  # noqa: E402
from prismsam import paths  # noqa: E402

from prismsam.r7 import (SEEDS, N_BOOT, MODES, METHOD_NOTE, TABLE_HEADER,  # noqa: E402,F401
                         PR_METRICS, CE_METRICS, load_pr, load_ce, build_family, metric_values,
                         bootstrap, holm, analyse, fmt_num, table_line)


# --------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=N_BOOT)
    ap.add_argument("--mode", choices=MODES, default="crossed")
    ap.add_argument("--rng_seed", type=int, default=0)
    ap.add_argument("--no_ce", action="store_true")
    args = ap.parse_args()

    R = paths.get("results_root")
    results = os.path.join(R, "results")
    out_dir = os.path.join(R, "analysis", "R9")
    os.makedirs(out_dir, exist_ok=True)

    methods = [("SAM1", "zs__sam1")] + [(f"N={N}", exp_name(N)) for N in NS]
    ns = [f"N={N}" for N in NS]
    comparisons = [(ns[i + 1], ns[i]) for i in range(len(ns) - 1)] + [(ns[-1], f"N={N_REUSED}")]

    rng = np.random.default_rng(args.rng_seed)
    fams = [("PR", PR_METRICS, load_pr, "is_occluded")]
    if not args.no_ce:
        fams.append(("CE", CE_METRICS, load_ce, "occ"))
    all_rows, all_rec, points, gains = [], [], {}, {}
    for name, metrics, loader, occ_col in fams:
        fam = build_family(results, methods, metrics, loader, occ_col)
        rows, rec, pt, g = analyse(name, fam, methods, metrics, comparisons, args.n_boot, rng,
                                   mode=args.mode)
        all_rows += rows
        all_rec += rec
        points[name], gains[name] = pt, g

    with open(os.path.join(out_dir, "r9_stats.json"), "w") as f:
        json.dump({"n_boot": args.n_boot, "rng_seed": args.rng_seed, "mode": args.mode,
                   "methods": dict(methods),
                   "comparisons": comparisons, "points": points, "main_gain": gains,
                   "comparisons_rows": all_rows, "gain_recovered": all_rec}, f, indent=2)

    lines = [f"# R9 — R7 statistics (mode = {args.mode})", "",
             f"n_boot = {args.n_boot}. Δ = larger N − smaller N. '% gain' = Δ (and its CI) in units "
             "of the main gain over SAM1 (N=100 − SAM1), positive = larger N better. Seeds = seeds "
             "where the larger N is better.", "", METHOD_NOTE, ""]
    for name, metrics, *_ in fams:
        lines += [f"## {name}: adjacent comparisons", ""] + TABLE_HEADER
        for r in [r for r in all_rows if r["family"] == name]:
            lines.append(table_line(r))
        lines += ["", f"## {name}: fraction of the main gain recovered, (N − SAM1) / (N=100 − SAM1)", "",
                  "| metric | " + " | ".join(ns) + " |", "|---|" + "---|" * len(ns)]
        for key, label, *_ in metrics:
            cells = []
            for m in ns:
                r = next(x for x in all_rec if x["family"] == name and x["method"] == m and x["metric"] == key)
                cells.append(f"{r['frac_est']:.2f} [{r['frac_lo']:.2f}, {r['frac_hi']:.2f}]")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["Reading rule: 'saturated between N and 2N' only if the verdict of 2N − N is "
              "'equivalent' (90 % CI within ±δ); 'inconclusive' is not saturation."]
    md = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "r9_stats.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()