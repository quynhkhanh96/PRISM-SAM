"""
Review 2, C1 statistics (R7 layer) on the per-instance files: shared engine
prismsam/r7.py via scripts/r9_stats.py (crossed bootstrap + seed-level paired t,
union CI, Holm within PR and within CE; --mode nested = pre-Dec-4 numbers).

    python scripts/c1_stats.py [--n_boot 10000] [--mode crossed|nested]
    -> <results_root>/analysis/C1/c1_stats.md, c1_stats.json

Comparisons (a − b), all expressed as % of the main gain over SAM1
(main − SAM1, point estimate), positive = a better (VarIoU/P: lower is better):
  b2 − a′     label carries identity across gaps vs not; both SAM1-correct cases
  main − b2   contains SAM1 failures vs not; both carry the identity signal
  main − a′   both factors (headline)
plus the fraction of the main gain recovered by each control,
(set − SAM1) / (main − SAM1), ratio per replicate (descriptive, not Holm-corrected).
Equivalence-type readings ("≈ main") only from the width of the % gain CI,
never from p > 0.05.
"""

import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import numpy as np  # noqa: E402

import r9_stats as S  # noqa: E402  (shared R7 implementation)
from build_fewshot_c1 import SETS  # noqa: E402
from c1_table import COMPARISONS, SHORT, exp_name  # noqa: E402
from prismsam import paths  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=S.N_BOOT)
    ap.add_argument("--mode", choices=S.MODES, default="crossed")
    ap.add_argument("--rng_seed", type=int, default=0)
    ap.add_argument("--no_ce", action="store_true")
    args = ap.parse_args()

    R = paths.get("results_root")
    results = os.path.join(R, "results")
    out_dir = os.path.join(R, "analysis", "C1")
    os.makedirs(out_dir, exist_ok=True)

    methods = [("SAM1", "zs__sam1")] + [(SHORT[s], exp_name(s)) for s, _ in SETS]
    sets = [SHORT[s] for s, _ in SETS]

    rng = np.random.default_rng(args.rng_seed)
    fams = [("PR", S.PR_METRICS, S.load_pr, "is_occluded")]
    if not args.no_ce:
        fams.append(("CE", S.CE_METRICS, S.load_ce, "occ"))
    all_rows, all_rec, points, gains = [], [], {}, {}
    for name, metrics, loader, occ_col in fams:
        fam = S.build_family(results, methods, metrics, loader, occ_col)
        rows, rec, pt, g = S.analyse(name, fam, methods, metrics, COMPARISONS, args.n_boot, rng,
                                     main="main", zs="SAM1", mode=args.mode)
        all_rows += rows
        all_rec += rec
        points[name], gains[name] = pt, g

    with open(os.path.join(out_dir, "c1_stats.json"), "w") as f:
        json.dump({"n_boot": args.n_boot, "rng_seed": args.rng_seed, "mode": args.mode,
                   "methods": dict(methods),
                   "comparisons": COMPARISONS, "points": points, "main_gain": gains,
                   "comparisons_rows": all_rows, "gain_recovered": all_rec}, f, indent=2)

    lines = [f"# C1 — R7 statistics (mode = {args.mode})", "",
             f"n_boot = {args.n_boot}. '% gain' = Δ (and its CI) in units of the main gain over SAM1 "
             "(main − SAM1), positive = first set better. Seeds = seeds where the first set is better.",
             "", S.METHOD_NOTE, "",
             "Sets: a′ = single-component, SAM1 correct; b2 = multi-component, SAM1 correct; "
             "main = multi-component, SAM1 fails. Labels always full instance masks.", ""]
    for name, metrics, *_ in fams:
        lines += [f"## {name}: comparisons", ""] + S.TABLE_HEADER
        for r in [r for r in all_rows if r["family"] == name]:
            lines.append(S.table_line(r))
        lines += ["", f"## {name}: fraction of the main gain recovered, (set − SAM1) / (main − SAM1)", "",
                  "| metric | " + " | ".join(sets) + " |", "|---|" + "---|" * len(sets)]
        for key, label, *_ in metrics:
            cells = []
            for m in sets:
                r = next(x for x in all_rec if x["family"] == name and x["method"] == m and x["metric"] == key)
                cells.append(f"{r['frac_est']:.2f} [{r['frac_lo']:.2f}, {r['frac_hi']:.2f}]")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["Reading rule (plan, Dec 1): b2 − a′ answers C1 (generic supervised FT vs identity); "
              "main − b2 = value of hard-case mining; a large a′ fraction (RPR close to main) weakens "
              "the 'information about the occluded instance' story. Sets differ in other properties "
              "too (c1_composition.md)."]
    md = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "c1_stats.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
