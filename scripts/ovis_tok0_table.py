"""
tok0 on OVIS — table, paired hierarchical bootstrap and pre-registered reading.

    python scripts/ovis_tok0_table.py [--n_boot 10000] [--mode crossed|nested]
    -> <results_root>/analysis/tok0_ovis/{tok0_ovis.md, tok0_ovis.json, tok0_ovis_per_seed.csv}

Methods per category: SAM1 zero-shot, PRISM-SAM (pre-revision OVIS checkpoints, re-dumped by
batch0_ovis.py), tok0 (run_ovis_tok0.py). Pairing: train seed s evaluated on test seed s; SAM1 on
test seed s (same instances, same prompts).

Statistics = the shared R7 engine (prismsam/r7.py via scripts/r9_stats.py, agreed Dec 4): crossed
bootstrap + seed-level paired t, union CI, p = max (--mode nested = pre-Dec-4 numbers). Holm is applied over the
WHOLE OVIS table (all categories x comparisons x PR metrics); the per-category Holm is also stored.
'% gain' = Δ in units of PRISM-SAM's gain over SAM1 in that category (positive = first method
better; VarIoU/P: lower is better). Where PRISM-SAM's own gain is not significant the ratio is
reported but flagged: it is not interpretable.

Pooled row ("all 5"): per replicate, the category means are averaged with equal weight
(categories are independent data, each resampled seeds -> instances).

Pre-registered reading (Dec 2, before any OVIS tok0 result), per category and metric, on
RPR@.50, VarIoU/P, MeanIoU/P (Holm over the table, alpha 0.05):
  tok0 − PRISM-SAM significantly > 0           -> "tok0 > PRISM-SAM"
  not significant, tok0 − SAM1 significant > 0  -> "≈ PRISM-SAM (both > SAM1)"
  tok0 − PRISM-SAM significantly < 0, tok0 − SAM1 significant > 0 -> "partial"
  tok0 − PRISM-SAM significantly < 0, tok0 − SAM1 n.s.            -> "≈ SAM1"
  otherwise                                     -> "inconclusive"
Claim "the readout alone suffices" holds on OVIS if the first two outcomes dominate on RPR and
VarIoU/P in most categories; "partial" -> OVIS reported as partial, strong claim OCHuman-only;
"≈ SAM1" -> OCHuman-only + Limitations. Small eval sets (57-110 instances) -> wide CIs:
"inconclusive" must be reported as such, never as "≈".
"""

import argparse
import csv
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import r9_stats as S  # noqa: E402  (shared R7 implementation)
from prismsam import r7 as R7  # noqa: E402
from batch0_ovis import prism_exp_name  # noqa: E402
from run_ovis_tok0 import exp_name as tok0_exp_name, selected_lr  # noqa: E402
from prismsam import paths  # noqa: E402
from prismsam.datasets import ovis  # noqa: E402
from prismsam.records import aggregate_pr  # noqa: E402

SEEDS = S.SEEDS
COMPARISONS = [("tok0", "PRISM-SAM"), ("tok0", "SAM1"), ("PRISM-SAM", "SAM1")]
KEY_METRICS = ["RemotePartRecall@0.50", "VarIoU_per_prompt", "MeanIoU_per_prompt"]
ALPHA = 0.05


def loader_for(data):
    def load(results, exp, s):
        p = os.path.join(results, exp, f"s{s}", "eval", f"pr__{data}-test_s{s}.instances.parquet")
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        df = pd.read_parquet(p).set_index("instance_id")
        if df.index.duplicated().any():
            raise ValueError(f"duplicate instance_id in {p}")
        return df
    return load


def verdict(rows, cat, metric):
    def get(a, b):
        return next(r for r in rows if r["cat"] == cat and r["metric"] == metric
                    and r["a"] == a and r["b"] == b)

    hi = next(m[3] for m in S.PR_METRICS if m[0] == metric)

    def sig_better(r):       # first method significantly better
        good = r["delta"] > 0 if hi else r["delta"] < 0
        return r["p_holm_table"] < ALPHA and good

    def sig_worse(r):
        bad = r["delta"] < 0 if hi else r["delta"] > 0
        return r["p_holm_table"] < ALPHA and bad

    tp, ts, ps = get("tok0", "PRISM-SAM"), get("tok0", "SAM1"), get("PRISM-SAM", "SAM1")
    if sig_better(tp):
        v = "tok0 > PRISM-SAM"
    elif not sig_worse(tp) and sig_better(ts):
        v = "≈ PRISM-SAM (both > SAM1)"
    elif sig_worse(tp) and sig_better(ts):
        v = "partial"
    elif sig_worse(tp) and not sig_better(ts):
        v = "≈ SAM1"
    else:
        v = "inconclusive"
    note = "" if sig_better(ps) else " ‡"
    return v + note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=S.N_BOOT)
    ap.add_argument("--mode", choices=S.MODES, default="crossed")
    ap.add_argument("--rng_seed", type=int, default=0)
    ap.add_argument("--categories", default=",".join(ovis.CHOSEN))
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--total_steps", type=int, default=5000)
    args = ap.parse_args()
    cats = args.categories.split(",")

    R = paths.get("results_root")
    results = os.path.join(R, "results")
    out_dir = os.path.join(R, "analysis", "tok0_ovis")
    os.makedirs(out_dir, exist_ok=True)
    lr = args.lr if args.lr is not None else selected_lr(R)
    metrics = S.PR_METRICS
    keys = [m[0] for m in metrics]
    sign = np.array([1.0 if m[3] else -1.0 for m in metrics])
    rng = np.random.default_rng(args.rng_seed)

    all_rows, all_rec, per_seed_rows, desc, pooled_reps, pooled_pt = [], [], [], {}, {}, {}
    pooled_seed = {}
    exps = {}
    for cat in cats:
        d = ovis.data_name(cat)
        methods = [("SAM1", "zs__sam1"), ("PRISM-SAM", prism_exp_name(cat)),
                   ("tok0", tok0_exp_name(cat, lr, args.total_steps))]
        exps[cat] = dict(methods)
        load = loader_for(d)
        # descriptive: mean ± std (ddof 0, as in the pre-revision OVIS table) and per seed
        desc[cat] = {}
        for m, e in methods:
            agg = [aggregate_pr(load(results, e, s).reset_index()) for s in SEEDS]
            desc[cat][m] = {k: (float(np.mean([a[k] for a in agg])), float(np.std([a[k] for a in agg])))
                            for k in keys}
            for s, a in zip(SEEDS, agg):
                per_seed_rows.append({"category": cat, "method": m, "seed": s, **{k: a[k] for k in keys}})
        fam = S.build_family(results, methods, metrics, load, "is_occluded")
        rows, rec, pt, gain = S.analyse("PR", fam, methods, metrics, COMPARISONS, args.n_boot, rng,
                                        main="PRISM-SAM", zs="SAM1", mode=args.mode)
        for r in rows:
            r["cat"] = cat
            r["p_holm_cat"] = r.pop("p_holm")
        for r in rec:
            r["cat"] = cat
        all_rows += rows
        all_rec += rec
        # pooled (equal weight over categories): rerun the bootstrap draws for this category
        point, reps, per_seed = S.bootstrap(fam, methods, metrics, args.n_boot, rng, mode=args.mode)
        for m in point:
            pooled_reps.setdefault(m, []).append(reps[m])
            pooled_pt.setdefault(m, []).append(point[m])
            pooled_seed.setdefault(m, []).append(per_seed[m])

    for r, padj in zip(all_rows, S.holm([r["p"] for r in all_rows])):
        r["p_holm_table"] = float(padj)
        r["verdict_cat"] = r.pop("verdict")                  # Holm within the category
        r["verdict_table"] = R7.label({**r, "p_holm": r["p_holm_table"]})

    # pooled comparisons (descriptive, own Holm over the pooled rows)
    P = {m: np.mean(v, axis=0) for m, v in pooled_reps.items()}
    Ppt = {m: np.mean(v, axis=0) for m, v in pooled_pt.items()}
    # per-seed pooled values: mean over categories at the same seed index (categories are
    # different models and instances; the seed index only pairs methods within a category)
    Pseed = {m: np.mean(v, axis=0) for m, v in pooled_seed.items()}
    pgain = sign * (Ppt["PRISM-SAM"] - Ppt["SAM1"])
    hib = [m[3] for m in metrics]
    pooled = []
    for a, b in COMPARISONS:
        d_rep = P[a] - P[b]
        d_seed = Pseed[a] - Pseed[b]
        for j, key in enumerate(keys):
            c = R7.contrast(Ppt[a][j] - Ppt[b][j], d_rep[:, j], d_seed[:, j],
                            margin=R7.DELTA_FRAC * abs(pgain[j]), higher_is_better=hib[j])
            pct = sorted([sign[j] * c["lo"] / pgain[j] * 100, sign[j] * c["hi"] / pgain[j] * 100])
            pooled.append({"a": a, "b": b, "metric": key, "higher_is_better": hib[j],
                           "delta": float(Ppt[a][j] - Ppt[b][j]),
                           **{k: v for k, v in c.items() if k != "est"},
                           "pct_gain_est": float(sign[j] * (Ppt[a][j] - Ppt[b][j]) / pgain[j] * 100),
                           "pct_gain_lo": float(pct[0]), "pct_gain_hi": float(pct[1])})
    for r, padj in zip(pooled, S.holm([r["p"] for r in pooled])):
        r["p_holm"] = float(padj)
        r["verdict"] = R7.label(r)
    frac_pooled = {}
    den = sign * (P["PRISM-SAM"] - P["SAM1"])
    num = sign * (P["tok0"] - P["SAM1"])
    den_s = sign * (Pseed["PRISM-SAM"] - Pseed["SAM1"])
    num_s = sign * (Pseed["tok0"] - Pseed["SAM1"])
    for j, key in enumerate(keys):
        est = float(sign[j] * (Ppt["tok0"][j] - Ppt["SAM1"][j]) / pgain[j])
        with np.errstate(invalid="ignore", divide="ignore"):
            c = R7.contrast(est, num[:, j] / den[:, j], num_s[:, j] / den_s[:, j])
        frac_pooled[key] = (est, c["lo"], c["hi"])

    # ----------------------------------------------------------- write
    with open(os.path.join(out_dir, "tok0_ovis_per_seed.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed_rows[0]))
        w.writeheader()
        w.writerows(per_seed_rows)
    with open(os.path.join(out_dir, "tok0_ovis.json"), "w") as f:
        json.dump({"n_boot": args.n_boot, "rng_seed": args.rng_seed, "mode": args.mode, "lr": lr,
                   "experiments": exps,
                   "descriptive": desc, "comparisons": all_rows, "gain_recovered": all_rec,
                   "pooled": pooled, "pooled_frac_gain": frac_pooled}, f, indent=2)

    def sanity_line(cat):
        p = os.path.join(R, "analysis", "R2", f"sanity_tok0_{ovis.data_name(cat)}", "summary.json")
        if not os.path.exists(p):
            return "not run"
        with open(p) as f:
            sm = json.load(f)
        return sm["overall"] + " (" + ", ".join(f"s{k} {v['verdict']}" for k, v in sm["seeds"].items()) + ")"

    labels = {m[0]: m[1] for m in metrics}
    L = ["# tok0 on OVIS — readout-only adaptation vs PRISM-SAM vs SAM1", "",
         f"tok0 = nontwt-full-tok0 (readout only; encoder, TWT and every TWT input frozen), "
         f"OCHuman recipe (lr {lr:g}, 5000 steps, K=3), PRISM-SAM OVIS training sets. "
         f"n_boot = {args.n_boot}, mode = {args.mode}. Holm over the whole table. ‡ = PRISM-SAM − SAM1 not significant "
         "for this metric/category (ratio to its gain not interpretable).", "",
         "Sanity (tok0 TWT bit-identical to SAM1): " +
         "; ".join(f"{c} {sanity_line(c)}" for c in cats), "",
         "## Mean ± std over seeds (ddof 0)", "",
         "| category | method | " + " | ".join(labels[k] for k in keys) + " |",
         "|---|---|" + "---|" * len(keys)]
    for cat in cats:
        for m in ["SAM1", "PRISM-SAM", "tok0"]:
            cells = []
            for k in keys:
                mu, sd = desc[cat][m][k]
                dec = 4 if k == "VarIoU_per_prompt" else 3
                cells.append(f"{mu:.{dec}f} ± {sd:.{dec}f}")
            L.append(f"| {cat} | {m} | " + " | ".join(cells) + " |")
    L += ["", "## Pre-registered verdicts (key metrics)", "",
          "| category | " + " | ".join(labels[k] for k in KEY_METRICS) + " |",
          "|---|" + "---|" * len(KEY_METRICS)]
    for cat in cats:
        L.append(f"| {cat} | " + " | ".join(verdict(all_rows, cat, k) for k in KEY_METRICS) + " |")
    L += ["", "## Comparisons (Δ = first − second)", "",
          S.METHOD_NOTE, "",
          "| category | comparison | metric | Δ [95% CI] | % PRISM-SAM gain [CI] | p_boot | p_t | p_Holm table | verdict (table) | seeds |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in all_rows:
        star = " **" if r["p_holm_table"] < ALPHA else ""
        L.append(f"| {r['cat']} | {r['a']} − {r['b']} | {r['label']} | {S.fmt_num(r['delta'], r['metric'])} "
                 f"[{S.fmt_num(r['lo'], r['metric'])}, {S.fmt_num(r['hi'], r['metric'])}] | "
                 f"{r['pct_gain_est']:+.1f} [{r['pct_gain_lo']:+.1f}, {r['pct_gain_hi']:+.1f}] | "
                 f"{r['p_boot']:.4f} | {r['p_t']:.4f} | {r['p_holm_table']:.4f}{star} | {r['verdict_table']} | "
                 f"{r['seeds_won']}/{r['n_seeds']} |")
    L += ["", "## Fraction of PRISM-SAM's gain recovered by tok0, (tok0 − SAM1) / (PRISM-SAM − SAM1)", "",
          "| category | " + " | ".join(labels[k] for k in keys) + " |", "|---|" + "---|" * len(keys)]
    for cat in cats:
        cells = []
        for k in keys:
            r = next(x for x in all_rec if x["cat"] == cat and x["method"] == "tok0" and x["metric"] == k)
            cells.append(f"{r['frac_est']:.2f} [{r['frac_lo']:.2f}, {r['frac_hi']:.2f}]")
        L.append(f"| {cat} | " + " | ".join(cells) + " |")
    L.append("| **all 5 (equal weight)** | " + " | ".join(
        f"{frac_pooled[k][0]:.2f} [{frac_pooled[k][1]:.2f}, {frac_pooled[k][2]:.2f}]" for k in keys) + " |")
    L += ["", "## Pooled over the 5 categories (equal weight; Holm over these rows)", "",
          "| comparison | metric | Δ [95% CI] | % PRISM-SAM gain [CI] | p_Holm | verdict |", "|---|---|---|---|---|---|"]
    for r in pooled:
        star = " **" if r["p_holm"] < ALPHA else ""
        L.append(f"| {r['a']} − {r['b']} | {labels[r['metric']]} | {S.fmt_num(r['delta'], r['metric'])} "
                 f"[{S.fmt_num(r['lo'], r['metric'])}, {S.fmt_num(r['hi'], r['metric'])}] | "
                 f"{r['pct_gain_est']:+.1f} [{r['pct_gain_lo']:+.1f}, {r['pct_gain_hi']:+.1f}] | "
                 f"{r['p_holm']:.4f}{star} | {r['verdict']} |")
    L += ["", "Reading rule: see the module docstring (pre-registered Dec 2). Turtle: 5 eval videos, "
          "lowest occlusion incidence — lower confidence. The pre-registered '≈' verdicts above read "
          "'not significantly different' as ≈; under the Dec 4 rule a claim of equivalence needs the "
          "'verdict' column = equivalent (90 % CI within ±δ)."]
    md = "\n".join(L) + "\n"
    with open(os.path.join(out_dir, "tok0_ovis.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
