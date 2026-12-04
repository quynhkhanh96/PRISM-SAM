"""
R7 statistics for the MAIN tables (families declared here, before reading results).

    python scripts/main_stats.py [--n_boot 10000] [--mode crossed|nested]
           [--sam2l zs__sam2.1-l] [--prism_sam2 <exp_name>]   (defaults: batch0_sam2.py names)
    -> <results_root>/analysis/R7/main_stats.md, main_stats.json

Families (Holm within each):
  T1      OCHuman PR: PRISM-SAM − SAM1, PRISM-SAM − SAM2.1-L × 7 metrics (14).
          δ / % gain: PRISM-SAM − SAM1.
  T2-head OVIS headline: PRISM-SAM − SAM2.1-L on VarIoU/P, one row per category (5).
          Claim "wins or ties in every category" -> verdict win / equivalent per row
          (equivalent = 90 % CI within ±δ, δ = 20 % of that category's PRISM-SAM − SAM1 gain).
  T2-full OVIS appendix: per category, PRISM-SAM − SAM1 and − SAM2.1-L × 7 metrics (70).
  T3      PRISM-SAM2 − SAM2.1-L, OCHuman PR × 7 (δ: PRISM-SAM2 − SAM2.1-L, its own base).
  T4      OCHuman CE: PRISM-SAM − SAM1 and − SAM2.1-L × extended CE metrics
          (click-1 = S(1), S(5) = 1 − %censored, paired worsened rate), plus the
          gap-closing ratio (PRISM-SAM − SAM1) / (SAM2.1-L − SAM1) on click-1 success
          (descriptive CI, not Holm-corrected; the headline ~88–91 % number).

A method whose files are missing is skipped and listed under "Missing"; the family is then
marked partial. SAM2.1-L and PRISM-SAM2 files come from scripts/batch0_sam2.py.

CE of zero-shot models is deterministic (the click sequence ignores the eval prompts): if
s{s} has no CE file but s0 has, s0 is reused for every seed (stated in the report).
"""

import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import numpy as np  # noqa: E402

from batch0_ovis import prism_exp_name  # noqa: E402
from batch0_sam2 import PRISM_SAM2, ZS as SAM2L  # noqa: E402
from r1_table import MAIN  # noqa: E402
from prismsam import paths  # noqa: E402
from prismsam import r7 as R7  # noqa: E402
from prismsam.datasets import ovis  # noqa: E402

SAM1 = "zs__sam1"
VARIOU = [m for m in R7.PR_METRICS if m[0] == "VarIoU_per_prompt"]
GAP_KEYS = ["ce_c1_rpr1_full", "ce_c1_rpr1_occ", "ce_c1_iou90_full", "ce_c1_iou90_occ"]
# Numbers already in the paper (OCHuman Table 1): the per-instance files must reproduce them.
REPORTED_T1 = {"PRISM-SAM": {"MeanIoU_per_prompt": .8111, "VarIoU_per_prompt": .0093,
                             "RemotePartRecall@0.50": .8440, "FragmentIoU": .7530,
                             "OccludedInstanceF1": .9072, "mIoU": .8627, "Dice": .9221},
               "SAM2.1-L": {"MeanIoU_per_prompt": .7866, "VarIoU_per_prompt": .0262,
                            "RemotePartRecall@0.50": .8432, "FragmentIoU": .7595,
                            "OccludedInstanceF1": .9145, "mIoU": .8790, "Dice": .9312}}
REUSED_S0 = []


def ce_loader(data="och"):
    def load(results, exp, s):
        d = R7.load_ce(results, exp, s, data=data)
        if d is None and exp.startswith("zs__") and s != 0:
            d = R7.load_ce(results, exp, 0, data=data)
            if d is not None and exp not in REUSED_S0:
                REUSED_S0.append(exp)
        return d
    return load


def try_family(results, methods, metrics, load, occ_col, missing, tag):
    try:
        return R7.build_family(results, methods, metrics, load, occ_col)
    except FileNotFoundError as e:
        missing.append(f"{tag}: {e}")
        return None


def available(results, exp, kind, data="och"):
    d = os.path.join(results, exp, "s0", "eval")
    f = f"{kind}__{data}-test_s0." + ("instances.parquet" if kind == "pr" else "jsonl")
    return os.path.exists(os.path.join(d, f))


def usable(results, methods, comps, kind, data, missing, tag):
    """Drop methods without files (s0 probe) and the comparisons that need them.
    Returns (methods, comps, partial_note)."""
    ok = [(m, e) for m, e in methods if available(results, e, kind, data)]
    names = {m for m, _ in ok}
    gone = [f"{m} (`{e}`)" for m, e in methods if m not in names]
    keep = [c for c in comps if c[0] in names and c[1] in names]
    note = ""
    if gone:
        missing.append(f"{tag}: no files for " + ", ".join(gone))
        note = ("**Partial family** (declared %d comparisons × metrics, run on %d): rerun when %s "
                "is dumped; Holm and verdicts change with the family size." %
                (len(comps), len(keep), ", ".join(gone)))
    return ok, keep, note


def holm_rows(rows, key="p_test"):
    for r, padj in zip(rows, R7.holm([r[key] for r in rows])):
        r["p_holm"] = float(padj)
        r["verdict"] = R7.label(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=R7.N_BOOT)
    ap.add_argument("--mode", choices=R7.MODES, default="crossed")
    ap.add_argument("--rng_seed", type=int, default=0)
    ap.add_argument("--sam2l", default=SAM2L, help="exp name of SAM2.1-L zero-shot")
    ap.add_argument("--prism_sam2", default=PRISM_SAM2, help="exp name of PRISM-SAM2")
    args = ap.parse_args()

    R = paths.get("results_root")
    results = os.path.join(R, "results")
    out_dir = os.path.join(R, "analysis", "R7")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(args.rng_seed)
    kw = dict(mode=args.mode)
    out, missing, L = {}, [], []

    def section(title, rows, note=""):
        L.extend([f"## {title}", ""] + ([note, ""] if note else []) + R7.TABLE_HEADER
                 + [R7.table_line(r) for r in rows] + [""])

    # ------------------------------------------------------------- T1
    m1, c1, p1 = usable(results, [("PRISM-SAM", MAIN), ("SAM1", SAM1), ("SAM2.1-L", args.sam2l)],
                        [("PRISM-SAM", "SAM1"), ("PRISM-SAM", "SAM2.1-L")], "pr", "och", missing, "T1")
    fam = try_family(results, m1, R7.PR_METRICS, R7.loader("pr"), "is_occluded", missing, "T1") \
        if c1 else None
    if fam is not None:
        rows, rec, pt, _ = R7.analyse("T1", fam, m1, R7.PR_METRICS, c1,
                                      args.n_boot, rng, main="PRISM-SAM", zs="SAM1", **kw)
        out["T1"] = rows
        chk = []
        for m, ref in ((m, r) for m, r in REPORTED_T1.items() if m in pt):
            for j, (key, lab, *_r) in enumerate(R7.PR_METRICS):
                v = pt[m][j]
                if abs(v - ref[key]) > 5e-4:
                    chk.append(f"{m} {lab}: recomputed {v:.4f} vs reported {ref[key]:.4f}")
        section("T1 — OCHuman, prompt robustness", rows,
                (p1 + "\n\n" if p1 else "") +
                "Reproduction check vs the paper: " + ("OK" if not chk else "DIFF — " + "; ".join(chk)))

    # ------------------------------------------------------------- T2 (OVIS)
    head, full, partial_t2 = [], [], False
    for cat in ovis.CHOSEN:
        dn = ovis.data_name(cat)
        m2, c2, p2 = usable(results, [("PRISM-SAM", prism_exp_name(cat)), ("SAM1", SAM1),
                                      ("SAM2.1-L", args.sam2l)],
                            [("PRISM-SAM", "SAM1"), ("PRISM-SAM", "SAM2.1-L")], "pr", dn, missing,
                            f"T2 {cat}")
        partial_t2 = partial_t2 or bool(p2)
        fam = try_family(results, m2, R7.PR_METRICS, R7.loader("pr", dn), "is_occluded", missing,
                         f"T2 {cat}") if c2 else None
        if fam is None:
            continue
        rows, *_ = R7.analyse("T2-full", fam, m2, R7.PR_METRICS, c2,
                              args.n_boot, rng, main="PRISM-SAM", zs="SAM1", **kw)
        for r in rows:
            r["cat"] = cat
            r["a"] = f"{cat}: PRISM-SAM"
        full += rows
        head += [dict(r, family="T2-head") for r in rows
                 if r["metric"] == "VarIoU_per_prompt" and r["b"] == "SAM2.1-L"]
    pnote = ("**Partial family**: some methods missing (see Missing); rerun when dumped." if partial_t2 else "")
    if head:
        holm_rows(head)
        out["T2-head"] = head
        section("T2-head — OVIS headline: VarIoU/P, PRISM-SAM − SAM2.1-L (Holm over 5 categories)", head,
                "Claim 'wins or ties in every category' needs verdict win or equivalent in every row.")
    if full:
        holm_rows(full)
        out["T2-full"] = full
        section("T2-full — OVIS, all metrics (Holm over the whole table)", full, pnote)

    # ------------------------------------------------------------- T3
    if args.prism_sam2:
        m3 = [("PRISM-SAM2", args.prism_sam2), ("SAM2.1-L", args.sam2l)]
        fam = try_family(results, m3, R7.PR_METRICS, R7.loader("pr"), "is_occluded", missing, "T3")
        if fam is not None:
            rows, *_ = R7.analyse("T3", fam, m3, R7.PR_METRICS, [("PRISM-SAM2", "SAM2.1-L")],
                                  args.n_boot, rng, main="PRISM-SAM2", zs="SAM2.1-L", **kw)
            out["T3"] = rows
            section("T3 — PRISM-SAM2 vs SAM2.1-L, OCHuman", rows,
                    "δ and % gain in units of PRISM-SAM2 − SAM2.1-L (its own zero-shot base).")
    else:
        missing.append("T3: --prism_sam2 not given")

    # ------------------------------------------------------------- T4 (CE)
    m4, c4, p4 = usable(results, [("PRISM-SAM", MAIN), ("SAM1", SAM1), ("SAM2.1-L", args.sam2l)],
                        [("PRISM-SAM", "SAM1"), ("PRISM-SAM", "SAM2.1-L")], "ce", "och", missing, "T4")
    fam = try_family(results, m4, R7.CE_METRICS_EXT, ce_loader("och"), "occ", missing, "T4") \
        if c4 else None
    if fam is not None:
        rows, *_ = R7.analyse("T4", fam, m4, R7.CE_METRICS_EXT, c4,
                              args.n_boot, rng, main="PRISM-SAM", zs="SAM1", **kw)
        out["T4"] = rows
        note = ("Zero-shot CE reused from s0 for all seeds (deterministic): " + ", ".join(REUSED_S0)
                if REUSED_S0 else "")
        section("T4 — OCHuman click efficiency", rows, "\n\n".join(x for x in (p4, note) if x))
    if fam is not None and len(m4) == 3:
        point, reps, per_seed = R7.bootstrap(fam, m4, R7.CE_METRICS_EXT, args.n_boot, rng, mode=args.mode)
        keys = [k for k, *_r in R7.CE_METRICS_EXT]
        gap = []
        L += ["## T4 — gap closed on click-1 success, (PRISM-SAM − SAM1) / (SAM2.1-L − SAM1)", "",
              "| metric | SAM1 | PRISM-SAM | SAM2.1-L | gap closed [95% CI] |", "|---|---|---|---|---|"]
        for k in GAP_KEYS:
            j = keys.index(k)
            with np.errstate(invalid="ignore", divide="ignore"):
                f = lambda v: (v["PRISM-SAM"][..., j] - v["SAM1"][..., j]) / (v["SAM2.1-L"][..., j] - v["SAM1"][..., j])  # noqa: E731
                c = R7.contrast(float(f(point)), f(reps), f(per_seed))
            gap.append({"metric": k, **c})
            lab = R7.CE_METRICS_EXT[j][1]
            L.append(f"| {lab} | {point['SAM1'][j]:.1f} | {point['PRISM-SAM'][j]:.1f} | "
                     f"{point['SAM2.1-L'][j]:.1f} | {100 * c['est']:.1f} % "
                     f"[{100 * c['lo']:.1f}, {100 * c['hi']:.1f}] |")
        L.append("")
        out["T4-gap"] = gap

    head_md = [f"# Main tables — R7 statistics (mode = {args.mode})", "",
               f"n_boot = {args.n_boot}, rng_seed = {args.rng_seed}. SAM2.1-L = `{args.sam2l}`, "
               f"PRISM-SAM2 = `{args.prism_sam2}`.", "", R7.METHOD_NOTE, ""]
    if missing:
        head_md += ["## Missing (tables or comparisons skipped)", ""] + [f"- {m}" for m in missing] + [""]
    md = "\n".join(head_md + L) + "\n"
    with open(os.path.join(out_dir, "main_stats.json"), "w") as f:
        json.dump({"n_boot": args.n_boot, "rng_seed": args.rng_seed, "mode": args.mode,
                   "sam2l": args.sam2l, "prism_sam2": args.prism_sam2, "missing": missing,
                   "reused_s0": REUSED_S0, "tables": out}, f, indent=2)
    with open(os.path.join(out_dir, "main_stats.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()