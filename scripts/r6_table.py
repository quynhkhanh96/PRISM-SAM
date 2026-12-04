"""
R6 table, statistics and figure candidates.

    python scripts/r6_table.py                # n_boot = 2000
    python scripts/r6_table.py --n_boot 0     # point estimates only

Inputs per model (SAM1, PRISM-SAM, tok0) and seed:
  r6__och-test_s{s}.prompts.parquet    (eval_r6.py)   mask outcome per prompt
  attn__och-test_s{s}.prompts.parquet  (eval_attn.py) A_enrich per prompt (R2 source)

Unit: (instance, prompt) with >= 1 remote component and A_enrich defined.
Threshold for "high" attention: median of SAM1's per-prompt A_enrich pooled over
seeds 0-4, the SAME number for every model (decision Nov 30).

Outputs in <results_root>/analysis/R6/:
  r6_prompts.parquet       merged per-prompt table (all models, seeds)
  r6_per_seed.csv          per (model, seed) statistics
  r6_bootstrap.json        CIs (paired hierarchical bootstrap: seeds, then
                           instances; all prompts of an instance move together)
  r6_table.md              tables + consistency checks
  r6_candidates.csv        figure candidates (seed 0, criteria in prismsam/r6.py)

Statistics
  P(miss | A high), P(miss | A low), difference low - high, 2x2 cell fractions
      for each model, with that model's own A (tok0's A == SAM1's).
  Transition SAM1 -> target (tok0, PRISM-SAM), on prompts SAM1 misses:
      P(target recovers all remote | SAM1 A high), P(... | SAM1 A low), difference.
  Robustness: same P(miss | A) split by number of remote components (1 vs >= 2).
"""

import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from prismsam import paths  # noqa: E402
from prismsam import r6  # noqa: E402
from prismsam.attention import N_TOKENS  # noqa: E402
from prismsam.bootstrap import hierarchical_bootstrap  # noqa: E402
from prismsam.r2 import experiments  # noqa: E402

ATTN_COLS = ["instance_id", "prompt_id", "enrich_remote", "n_remote", "frac__remote",
             "click_on_valid_component"]
NAMES = {"sam1": "SAM1", "prism": "PRISM-SAM", "tok0": "tok0 (readout-only)"}


def load(R, seeds):
    by_label = {e["label"]: e for e in experiments(R, include_ablation=False)}
    frames, checks, missing = [], [], []
    for key, label in r6.LABELS.items():
        exp_dir = os.path.join(R, "results", by_label[label]["exp_name"])
        for s in seeds:
            rp, ap = r6.r6_stem(exp_dir, s) + ".prompts.parquet", r6.attn_prompts_path(exp_dir, s)
            if not (os.path.exists(rp) and os.path.exists(ap)):
                missing.append(f"{key} s{s}")
                continue
            d = pd.read_parquet(rp).merge(pd.read_parquet(ap, columns=ATTN_COLS),
                                          on=["instance_id", "prompt_id"], how="inner", validate="1:1")
            d["model"], d["seed"] = key, s
            frames.append(d)
            with open(r6.r6_stem(exp_dir, s) + ".summary.json") as f:
                checks.append({"model": key, "seed": s, **json.load(f)["consistency"]})
    if not frames:
        sys.exit("no R6 files — run scripts/run_r6.py first")
    df = pd.concat(frames, ignore_index=True)
    # tok0's attention is SAM1's by construction (R2 sanity PASS_EXACT); separate eval runs
    # differ only by cross-GPU noise (seed 2, <= 0.6 % relative). Use SAM1's values for tok0
    # so threshold flips from noise cannot occur; the noise is reported in the checks.
    key = ["seed", "instance_id", "prompt_id"]
    s1 = df[df["model"] == "sam1"].set_index(key)["enrich_remote"]
    t0 = df["model"] == "tok0"
    tok_A = df.loc[t0, key].merge(s1.rename("A_sam1").reset_index(), on=key, how="left")["A_sam1"].to_numpy()
    noise = np.nanmax(np.abs(df.loc[t0, "enrich_remote"].to_numpy() - tok_A)) if t0.any() else 0.0
    df.loc[t0, "enrich_remote"] = tok_A
    checks.append({"model": "tok0 vs sam1", "seed": "all", "attn": None, "pr": None,
                   "note": f"tok0 A replaced by SAM1 A; max |diff| before replacement = {noise:.3g}"})
    df["valid"] = (df["n_remote_eval"] >= 1) & df["enrich_remote"].notna()
    return df, checks, missing


def counts_per_instance(d, high_col, out_col):
    """per instance: n_high, n_high_out, n_low, n_low_out (out_col boolean)."""
    g = d.assign(h=d[high_col].astype(bool), o=d[out_col].astype(bool))
    agg = g.groupby("instance_id").apply(lambda x: pd.Series({
        "nh": int(x["h"].sum()), "nho": int((x["h"] & x["o"]).sum()),
        "nl": int((~x["h"]).sum()), "nlo": int((~x["h"] & x["o"]).sum())}), include_groups=False)
    out = {k: agg[k].to_numpy(float) for k in ["nh", "nho", "nl", "nlo"]}
    out["id"] = agg.index.to_numpy()                  # instance ids (crossed bootstrap)
    return out


def ratio(a, b):
    sa, sb = float(np.sum(a)), float(np.sum(b))
    return sa / sb if sb > 0 else float("nan")


STATS = {
    "p_high": lambda t: ratio(t["nho"], t["nh"]),
    "p_low": lambda t: ratio(t["nlo"], t["nl"]),
    "diff_low_minus_high": lambda t: ratio(t["nlo"], t["nl"]) - ratio(t["nho"], t["nh"]),
}


def boot(tables, n_boot, base_seed):
    return {k: hierarchical_bootstrap(tables, f, n_boot=n_boot, rng_seed=base_seed + i)
            for i, (k, f) in enumerate(STATS.items())}


def fmt(b, dec=3, signed=False):
    if b is None or np.isnan(b["est"]):
        return "—"
    f = f"{{:{'+' if signed else ''}.{dec}f}}"
    if np.isnan(b["lo"]):
        return f.format(b["est"])
    return f"{f.format(b['est'])} [{f.format(b['lo'])}, {f.format(b['hi'])}]"


def candidates(df, thr_hi, thr_lo):
    """Figure candidates on FIG_SEED; criteria fixed in prismsam/r6.py."""
    s0 = df[(df["seed"] == r6.FIG_SEED) & df["valid"]]
    w = {m: s0[s0["model"] == m].set_index(["instance_id", "prompt_id"]) for m in r6.LABELS}
    keys = w["sam1"].index.intersection(w["prism"].index).intersection(w["tok0"].index)
    t = pd.DataFrame(index=keys)
    for m in r6.LABELS:
        t[f"A_{m}"] = w[m].loc[keys, "enrich_remote"]
        t[f"miss_{m}"] = w[m].loc[keys, "miss"].astype(bool)
        t[f"recall_{m}"] = w[m].loc[keys, "remote_recall"]
        t[f"iou_{m}"] = w[m].loc[keys, "iou"]
    base = w["sam1"].loc[keys]
    t["n_remote"] = base["n_remote_eval"]
    t["remote_tokens"] = (base["frac__remote"] * N_TOKENS).round().astype(int)
    elig = (base["click_on_valid_component"].astype(bool) & (t["remote_tokens"] >= r6.FIG_MIN_REMOTE_TOKENS)
            & (t["n_remote"] <= r6.FIG_MAX_N_REMOTE))
    types = {
        "type1": elig & (t["A_sam1"] >= thr_hi) & t["miss_sam1"] & ~t["miss_tok0"],
        "type2": elig & (t["A_prism"] >= thr_hi) & t["miss_prism"],
        "type3": elig & (t["A_sam1"] <= thr_lo) & t["miss_sam1"] & ~t["miss_tok0"],
    }
    rng = np.random.default_rng(r6.FIG_RNG)
    used, out, pool = set(), [], {"eligible_prompts": int(elig.sum())}
    for name, mask in types.items():
        sub = t[mask].reset_index()
        pool[name] = {"prompts": int(len(sub)), "instances": int(sub["instance_id"].nunique())}
        sub = sub.iloc[rng.permutation(len(sub))]
        picked = 0
        for _, r in sub.iterrows():
            if r["instance_id"] in used:
                continue
            used.add(r["instance_id"])
            out.append({"type": name, "protocol": "v1", "draw": picked, **r.to_dict()})
            picked += 1
            if picked == r6.FIG_N_DRAW:
                break
    # protocol v2 (see prismsam/r6.py): appended, v1 draws unchanged
    rng2 = np.random.default_rng(r6.FIG_V2_RNG)
    for name in r6.FIG_V2_TYPES:
        sub = t[types[name] & (t["n_remote"] == r6.FIG_V2_N_REMOTE)].reset_index()
        pool[f"{name}_v2"] = {"prompts": int(len(sub)), "instances": int(sub["instance_id"].nunique())}
        sub = sub.iloc[rng2.permutation(len(sub))]
        picked = 0
        for _, r in sub.iterrows():
            if r["instance_id"] in used:
                continue
            used.add(r["instance_id"])
            out.append({"type": name, "protocol": "v2", "draw": picked, **r.to_dict()})
            picked += 1
            if picked == r6.FIG_N_DRAW:
                break
    return pd.DataFrame(out), pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    R = paths.get("results_root")
    out_dir = os.path.join(R, "analysis", "R6")
    os.makedirs(out_dir, exist_ok=True)

    df, checks, missing = load(R, seeds)
    sam_valid = df[(df["model"] == "sam1") & df["valid"]]["enrich_remote"]
    thr = float(sam_valid.median())
    thr_hi, thr_lo = (float(sam_valid.quantile(q)) for q in (r6.FIG_HIGH_Q, r6.FIG_LOW_Q))
    df["A_high"] = df["enrich_remote"] >= thr
    df.to_parquet(os.path.join(out_dir, "r6_prompts.parquet"), index=False)
    v = df[df["valid"]].copy()
    v["miss"] = v["miss"].astype(bool)

    # ---- per model: P(miss | A) -------------------------------------------------
    per_seed, boots = [], {}
    for i, m in enumerate(r6.LABELS):
        tabs = []
        for s in seeds:
            d = v[(v["model"] == m) & (v["seed"] == s)]
            if not len(d):
                continue
            h, ms = d["A_high"], d["miss"]
            per_seed.append({"model": m, "seed": s, "n_prompts": len(d), "n_instances": d["instance_id"].nunique(),
                             "frac_high": h.mean(), "p_miss": ms.mean(),
                             "p_miss_high": ms[h].mean(), "p_miss_low": ms[~h].mean(),
                             "cell_high_miss": (h & ms).mean(), "cell_high_hit": (h & ~ms).mean(),
                             "cell_low_miss": (~h & ms).mean(), "cell_low_hit": (~h & ~ms).mean(),
                             "p_miss_high_nrem1": ms[h & (d["n_remote_eval"] == 1)].mean(),
                             "p_miss_low_nrem1": ms[~h & (d["n_remote_eval"] == 1)].mean(),
                             "p_miss_high_nrem2p": ms[h & (d["n_remote_eval"] >= 2)].mean(),
                             "p_miss_low_nrem2p": ms[~h & (d["n_remote_eval"] >= 2)].mean()})
            tabs.append(counts_per_instance(d, "A_high", "miss"))
        boots[f"miss|A::{m}"] = boot(tabs, args.n_boot, 100 * i)

    # ---- transitions SAM1 -> target on SAM1 misses ------------------------------
    sam = v[v["model"] == "sam1"][["seed", "instance_id", "prompt_id", "A_high", "miss"]]
    trans_rows = []
    for j, tgt in enumerate(["tok0", "prism"]):
        tg = v[v["model"] == tgt][["seed", "instance_id", "prompt_id", "miss"]]
        jn = sam.merge(tg, on=["seed", "instance_id", "prompt_id"], suffixes=("_sam1", "_t"))
        jn = jn[jn["miss_sam1"]].assign(fixed=lambda x: ~x["miss_t"])
        tabs = []
        for s in seeds:
            d = jn[jn["seed"] == s]
            if not len(d):
                continue
            h = d["A_high"]
            trans_rows.append({"target": tgt, "seed": s, "n_sam1_miss": len(d), "frac_high": h.mean(),
                               "p_fix": d["fixed"].mean(), "p_fix_high": d["fixed"][h].mean(),
                               "p_fix_low": d["fixed"][~h].mean()})
            tabs.append(counts_per_instance(d, "A_high", "fixed"))
        boots[f"fix|A_sam1::{tgt}"] = boot(tabs, args.n_boot, 1000 + 100 * j)

    ps = pd.DataFrame(per_seed)
    tr = pd.DataFrame(trans_rows)
    ps.to_csv(os.path.join(out_dir, "r6_per_seed.csv"), index=False)
    tr.to_csv(os.path.join(out_dir, "r6_transitions_per_seed.csv"), index=False)
    with open(os.path.join(out_dir, "r6_bootstrap.json"), "w") as f:
        json.dump({"n_boot": args.n_boot, "threshold_median_sam1": thr,
                   "fig_thr_high": thr_hi, "fig_thr_low": thr_lo, "results": boots}, f, indent=1)

    cand, pool = candidates(df, thr_hi, thr_lo)
    cand.to_csv(os.path.join(out_dir, "r6_candidates.csv"), index=False)

    def ms(sub, col, dec=3):
        x = sub[col].to_numpy(float)
        return f"{np.nanmean(x):.{dec}f} ± {np.nanstd(x, ddof=1):.{dec}f}" if len(x) > 1 else f"{np.nanmean(x):.{dec}f}"

    L = ["# R6 — attention-to-mask gap (OCHuman PR prompts, per (instance, prompt))", "",
         f"Seeds {seeds}. Unit: prompts with >= 1 remote component and A_enrich defined. "
         f"\"High\" A = A_enrich >= {thr:.3f} (median of SAM1, pooled over seeds; same threshold "
         f"for every model). Miss = >= 1 remote component not hit at IoU >= {r6.TAU} by the "
         f"best-of-4 mask of that prompt. Mean ± std over seeds (ddof=1). CIs: union of the "
         f"crossed bootstrap (seeds + shared instance draw) and seed-level t CIs, n_boot={args.n_boot}.", "",
         "## P(miss | attention)", "",
         "| Model | n prompts / seed | frac A high | P(miss) | P(miss \\| A high) [CI] | "
         "P(miss \\| A low) [CI] | low − high [CI] |", "|---|---|---|---|---|---|---|"]
    for m in r6.LABELS:
        sub, b = ps[ps["model"] == m], boots[f"miss|A::{m}"]
        L.append(f"| {NAMES[m]} | {sub['n_prompts'].mean():.0f} | {ms(sub, 'frac_high')} | {ms(sub, 'p_miss')} | "
                 f"{fmt(b['p_high'])} | {fmt(b['p_low'])} | {fmt(b['diff_low_minus_high'], signed=True)} |")
    L += ["", "tok0's attention is SAM1's (bit-identical): its A column equals SAM1's, only the mask differs.", "",
          "## 2×2 cell fractions (mean over seeds)", "",
          "| Model | A high & miss | A high & hit | A low & miss | A low & hit |", "|---|---|---|---|---|"]
    for m in r6.LABELS:
        sub = ps[ps["model"] == m]
        L.append(f"| {NAMES[m]} | " + " | ".join(f"{sub[c].mean():.3f}" for c in
                 ["cell_high_miss", "cell_high_hit", "cell_low_miss", "cell_low_hit"]) + " |")
    L += ["", "## Transition: prompts SAM1 misses → recovered by the adapted model, by SAM1's attention", "",
          "| Target | SAM1 misses / seed | P(recovered) | P(rec. \\| SAM1 A high) [CI] | "
          "P(rec. \\| SAM1 A low) [CI] | low − high [CI] |", "|---|---|---|---|---|---|"]
    for tgt in ["tok0", "prism"]:
        sub, b = tr[tr["target"] == tgt], boots[f"fix|A_sam1::{tgt}"]
        L.append(f"| {NAMES[tgt]} | {sub['n_sam1_miss'].mean():.0f} | {ms(sub, 'p_fix')} | {fmt(b['p_high'])} | "
                 f"{fmt(b['p_low'])} | {fmt(b['diff_low_minus_high'], signed=True)} |")
    L += ["", "## Robustness: P(miss | A) by number of remote components (mean over seeds)", "",
          "| Model | 1 remote: high / low | ≥2 remote: high / low |", "|---|---|---|"]
    for m in r6.LABELS:
        sub = ps[ps["model"] == m]
        L.append(f"| {NAMES[m]} | {sub['p_miss_high_nrem1'].mean():.3f} / {sub['p_miss_low_nrem1'].mean():.3f} | "
                 f"{sub['p_miss_high_nrem2p'].mean():.3f} / {sub['p_miss_low_nrem2p'].mean():.3f} |")
    L += ["", "## Figure candidates (seed 0)", "",
          f"Eligible: click on a valid component, remote union >= {r6.FIG_MIN_REMOTE_TOKENS} grid tokens, "
          f"n_remote <= {r6.FIG_MAX_N_REMOTE}. High = A >= SAM1 Q{int(r6.FIG_HIGH_Q*100)} ({thr_hi:.3f}); "
          f"low = A <= SAM1 Q{int(r6.FIG_LOW_Q*100)} ({thr_lo:.3f}). {r6.FIG_N_DRAW} random draws per type "
          f"(rng {r6.FIG_RNG}), one prompt per instance, instances distinct across types.", "",
          f"- eligible prompts: {pool['eligible_prompts']}"]
    for k in ["type1", "type2", "type3"]:
        L.append(f"- {k} (v1): pool {pool[k]['prompts']} prompts / {pool[k]['instances']} instances; "
                 f"drawn {int(((cand['type'] == k) & (cand['protocol'] == 'v1')).sum()) if len(cand) else 0}")
    for k in r6.FIG_V2_TYPES:
        L.append(f"- {k} (v2, n_remote = {r6.FIG_V2_N_REMOTE}): pool {pool[k + '_v2']['prompts']} prompts / "
                 f"{pool[k + '_v2']['instances']} instances; drawn "
                 f"{int(((cand['type'] == k) & (cand['protocol'] == 'v2')).sum()) if len(cand) else 0}")
    L += ["", "## Consistency checks", ""]
    for c in checks:
        if "note" in c:
            L.append(f"- {c['model']}: {c['note']}")
            continue
        a, p = c.get("attn"), c.get("pr")
        L.append(f"- {c['model']} s{c['seed']}: attn "
                 + ("missing" if a is None else f"unpaired {a['n_unpaired']}, max|ΔA| {a['max_abs_dE']:.2g}, "
                    f"|ΔA|>1e-4: {a['n_dE_gt_1e-4']}, NaN-pattern {a['n_nan_pattern_mismatch']}, "
                    f"n_remote {a['n_remote_mismatch']}")
                 + "; PR " + ("missing" if p is None else f"max|ΔIoU| {p['max_abs_diou']:.2g}, "
                              f"best-idx mismatch {p['n_best_idx_mismatch']}"))
    if missing:
        L.append("- missing files: " + ", ".join(missing))
    md = "\n".join(L) + "\n"
    with open(os.path.join(out_dir, "r6_table.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
