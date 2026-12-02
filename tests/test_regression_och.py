"""
Regression check (mandatory Batch-0 sanity check, R7 spec):
aggregates recomputed from a per-instance file must reproduce the numbers in
the pre-revision eval log to rounding (logs print 5 decimals).

    python tests/test_regression_och.py \
        --instances <out_dir>/pr__och-test_s0.instances.parquet \
        --legacy_log <old_run_dir>/eval_logs_seed0.txt

Exit code 0 = all metrics match; 1 = mismatch (table printed either way).
Tolerances: 1e-5 for continuous metrics, 1e-3 for the discrete component-level
metrics (RPR, FragmentIoU; see TOL_DISCRETE), exact for counts.
--tol_discrete per_instance (small eval sets, OVIS): discrete 1/n, continuous 0.05/n
(n = InstanceCount; see PER_INSTANCE_CONT).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from prismsam.records import aggregate_pr, parse_legacy_log  # noqa: E402

TOL = 1e-5  # 5-decimal printing => max rounding error 5e-6
# Component-level metrics are discrete per instance (a GT component is matched
# or not at IoU >= tau; components below 150 px are dropped). Cross-GPU
# numerical noise (A40 vs A100, Nov 19 2026) flips a few instances: one flip of
# a 2-component instance moves RPR by 0.5/3819 ~ 1.3e-4. Observed max 4.0e-4.
# 1e-3 (~7 flips) is still ~3x below the seed std of these metrics (~3e-3).
TOL_DISCRETE = 1e-3
DISCRETE = ("RemotePartRecall", "FragmentIoU")
# OVIS batch 0 (Dec 2, 2026): SAM1 zero-shot -- no checkpoint involved -- differs from the
# Aug 2026 logs by 1e-5 .. 1.8e-4 on continuous metrics (PRISM-SAM up to 2.3e-4), no
# discrete failure. Cause: numerical noise between runs (GPU / library versions) flips the
# best-of-4 mask of a few prompts; on 57-110 instances one flip that changes an instance's
# IoU by ~0.02 moves the mean by 0.02/n ~ 2e-4 (on OCHuman, n = 3,819, it stays < 1e-5).
# Per-instance tolerance for continuous metrics: one instance changing by 0.05 -> 0.05/n
# (4.5e-4 .. 8.8e-4), still >= 4x below the seed std of every OVIS metric except VarIoU/P,
# whose observed diffs are <= 4e-5. Set after seeing the Dec 2 diffs; justified by the
# zero-shot rows, not tuned to make a checkpoint pass.
PER_INSTANCE_CONT = 0.05


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", required=True)
    ap.add_argument("--legacy_log", required=True)
    ap.add_argument("--tol_discrete", default=str(TOL_DISCRETE),
                    help="tolerance for RPR / FragmentIoU, or 'per_instance': 1/InstanceCount "
                         "(= two component flips on 2-component instances; for the small OVIS "
                         "eval sets, 57-110 instances, where one flip already moves RPR by ~5e-3)")
    args = ap.parse_args()

    inst = pd.read_parquet(args.instances)
    if inst["instance_id"].duplicated().any():
        print("FAIL duplicated instance_id in file")
        sys.exit(1)
    new = aggregate_pr(inst)
    old = parse_legacy_log(args.legacy_log)
    per_inst = args.tol_discrete == "per_instance"
    tol_discrete = max(TOL_DISCRETE, 1.0 / len(inst)) if per_inst else float(args.tol_discrete)
    tol_cont = max(TOL, PER_INSTANCE_CONT / len(inst)) if per_inst else TOL

    ok = True
    print(f"{'metric':28s} {'legacy':>10s} {'new':>10s} {'|diff|':>10s}")
    for k, v_old in old.items():
        if k not in new:
            print(f"{k:28s} {v_old:10.5f} {'(absent)':>10s}")
            continue
        v_new = new[k]
        d = abs(v_new - v_old)
        exact = k.endswith("Count")
        tol = tol_discrete if k.startswith(DISCRETE) else tol_cont
        good = (d == 0) if exact else (d <= tol)
        ok &= good
        tag = "OK" if good else "FAIL"
        if good and not exact and d > TOL:
            tag = "OK (within per-instance tolerance)" if per_inst else "OK (discrete, cross-GPU)"
        print(f"{k:28s} {v_old:10.5f} {v_new:10.5f} {d:10.2e} {tag}")
    missing = set(new) - set(old)
    if missing:
        print(f"(not in legacy log: {sorted(missing)})")
    if per_inst:
        print(f"tolerances (n={len(inst)}): discrete {tol_discrete:.1e}, continuous {tol_cont:.1e}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()