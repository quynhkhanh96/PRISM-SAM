"""
R3 statistics (R7 layer): mining-criterion sensitivity on OCHuman, seeds 0-4.

    python scripts/r3_stats.py [--n_boot 10000] [--mode crossed|nested]
    -> <results_root>/analysis/R3/r3_stats.md, r3_stats.json

Comparisons as in R3_och_notes.md: each criterion − main, the area effect at τ=0.5,
and the τ effect at area 150. Holm within PR and within CE. The claim "the mining
criterion barely matters" is an equivalence claim: read the verdict column
(equivalent = 90 % CI within ±δ, δ = 20 % of the main gain), not p > 0.05.
"""

import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

from r3_table import spec  # noqa: E402
from prismsam import paths  # noqa: E402
from prismsam import r7 as R7  # noqa: E402


def short(label):
    if label.startswith("SAM1"):
        return "SAM1"
    if "(main)" in label:
        return "main"
    return label.replace("τ=", "τ").replace(", area ", "/a")       # e.g. τ0.5/a150


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=R7.N_BOOT)
    ap.add_argument("--mode", choices=R7.MODES, default="crossed")
    ap.add_argument("--rng_seed", type=int, default=0)
    ap.add_argument("--no_ce", action="store_true")
    args = ap.parse_args()

    R = paths.get("results_root")
    methods = [(short(label), exp) for label, exp in spec()]
    names = [m for m, _ in methods]
    need = ["τ0.5/a0", "τ0.5/a150", "τ0.25/a150"]
    if any(n not in names for n in need):
        sys.exit(f"unexpected R3 rows: {names}")
    comparisons = [("τ0.5/a0", "main"), ("τ0.5/a150", "main"), ("τ0.25/a150", "main"),
                   ("τ0.5/a150", "τ0.5/a0"), ("τ0.25/a150", "τ0.5/a150")]

    fams = [("PR", R7.PR_METRICS, R7.loader("pr"), "is_occluded")]
    if not args.no_ce:
        fams.append(("CE", R7.CE_METRICS, R7.loader("ce"), "occ"))
    R7.run_families(os.path.join(R, "analysis", "R3"), "r3_stats", "R3 mining criterion (OCHuman)",
                    "main = (τ 0.35, area 0). δ and '% gain' in units of main − SAM1. Seeds = seeds "
                    "where the first row is better.",
                    methods, comparisons, fams, args.n_boot, args.rng_seed, args.mode,
                    main="main", zs="SAM1", results=os.path.join(R, "results"))


if __name__ == "__main__":
    main()
