"""
R1/R5 statistics (R7 layer): the site-study comparisons that the framing depends on
(conditions to lock, framing_after_R1R5.md / framing_v2.md), OCHuman, seeds 0-4.

    python scripts/r1_stats.py [--n_boot 10000] [--mode crossed|nested]
    -> <results_root>/analysis/R1/r1_stats.md, r1_stats.json

Families (declared here, before reading results): PR = LOCK × 7 PR metrics;
CE = LOCK × the extended CE metrics (click 1, S(5), paired worsened rate).
Holm within each family. '% gain' and δ use PRISM-SAM − SAM1 on the same metric.

LOCK (edit only before looking at the results):
  tok0 vs PRISM-SAM (NI)  "retraining only the readout recovers the missing pieces as well
                          as adapting the TWT" -> non-inferiority, not equivalence
  nontwt-full − twt-full  readout full-rank vs TWT full-rank
  enc-lora − nontwt-lora  representation side vs readout side at ~95K params
  PRISM-SAM − enc-lora    the two co-frontier ~10^5 variants (PR + CE)
  PRISM-SAM − tok         "mask tokens alone (1K) reduce prompt variance the most"
"""

import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

from r1_table import rows_spec  # noqa: E402
from prismsam import paths  # noqa: E402
from prismsam import r7 as R7  # noqa: E402

SHORT = {"SAM1 zero-shot": "SAM1", "PRISM-SAM (twt-lora, main)": "PRISM-SAM",
         "dec-full (existing)": "dec-full", "nontwt-full-tok0": "tok0"}
LOCK = [("tok0", "PRISM-SAM", "noninferior"),
        ("nontwt-full", "twt-full"),
        ("enc-lora", "nontwt-lora"),
        ("PRISM-SAM", "enc-lora"),
        ("PRISM-SAM", "tok")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=R7.N_BOOT)
    ap.add_argument("--mode", choices=R7.MODES, default="crossed")
    ap.add_argument("--rng_seed", type=int, default=0)
    ap.add_argument("--no_ce", action="store_true")
    args = ap.parse_args()

    R = paths.get("results_root")
    with open(os.path.join(R, "analysis", "R1", "lr_sweep_s10.json")) as f:
        selected = json.load(f)["selected"]
    methods = [(SHORT.get(label, label), exp) for label, exp, *_ in rows_spec(selected)]
    names = [m for m, _ in methods]
    for c in LOCK:
        for m in c[:2]:
            if m not in names:
                sys.exit(f"{m} not in the R1 rows ({names}): check lr_sweep_s10.json")

    fams = [("PR", R7.PR_METRICS, R7.loader("pr"), "is_occluded")]
    if not args.no_ce:
        fams.append(("CE", R7.CE_METRICS_EXT, R7.loader("ce"), "occ"))
    R7.run_families(os.path.join(R, "analysis", "R1"), "r1_stats", "R1/R5 site study",
                    "δ and '% gain' in units of PRISM-SAM − SAM1. Seeds = seeds where the first "
                    "method is better. (NI) = non-inferiority claim (first not worse by ≥ δ).",
                    methods, LOCK, fams, args.n_boot, args.rng_seed, args.mode,
                    main="PRISM-SAM", zs="SAM1", results=os.path.join(R, "results"))


if __name__ == "__main__":
    main()
