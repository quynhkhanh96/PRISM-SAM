"""
Shared R7 statistics (method agreed Dec 4, 2026; see project doc claude/R7_stats_method.md).

Replaces the engine that lived in scripts/r9_stats.py (also used by c1_stats.py and
ovis_tok0_table.py). Same data structures and function names, so callers change
little.

Design (OCHuman / OVIS test files: the SAME instances in every seed, prompts differ
by seed -> seeds and instances are CROSSED; within a seed all methods share
instances and prompts, and all trained variants share the few-shot file -> paired):

  * point estimate = mean over seeds of the per-seed metric (unchanged);
  * test 1: CROSSED bootstrap — each replicate draws seeds with replacement and ONE
    instance draw shared by all seeds and all methods (shared replicates);
  * test 2: seed-level paired t-test on the per-seed differences (df = S - 1);
  * reported: p = max(p_boot, p_t); CI = union of the two CIs (95 % and 90 %);
  * Holm within the family; labels with an equivalence margin
    delta = DELTA_FRAC * |main gain over the zero-shot reference| on the same metric.

mode="nested" runs the pre-Dec-4 algorithm, copied VERBATIM from the old
scripts/r9_stats.py, for the regression check only (same rng -> same numbers).
"""

import json
import os

import numpy as np
import pandas as pd
from scipy import stats as sps

SEEDS = [0, 1, 2, 3, 4]
N_BOOT = 10_000
ALPHA = 0.05
DELTA_FRAC = 0.20
MODES = ("crossed", "nested")

# (key, label, source column, higher_is_better, subset)  subset: None | "occ"
PR_METRICS = [("MeanIoU_per_prompt", "MeanIoU/P", "mean_iou_pp", True, None),
              ("VarIoU_per_prompt", "VarIoU/P", "var_iou_pp", False, None),
              ("RemotePartRecall@0.50", "RPR@.50", "rpr", True, None),
              ("FragmentIoU", "FragIoU", "fragment_iou", True, None),
              ("OccludedInstanceF1", "OccF1", "occ_dice", True, "occ"),
              ("mIoU", "mIoU", "iou", True, None),
              ("Dice", "Dice", "dice", True, None)]
# CE family used by R9 / C1 so far (click 1). Kept unchanged so those families keep
# their declared size.
CE_METRICS = [("ce_c1_rpr1_full", "CE c1 RPR=1 full %", "c1_rpr1", True, None),
              ("ce_c1_rpr1_occ", "CE c1 RPR=1 occ %", "c1_rpr1", True, "occ"),
              ("ce_c1_iou90_full", "CE c1 IoU≥.9 full %", "c1_iou90", True, None)]
# Extended CE family (main CE table, R1): S(k_max) = 100 - %censored, and the PAIRED
# worsened rate (IoU at last click < IoU at click 1 - 1 pt, over all instances of the
# subset; post_click1_trend uses each method's own censored instances instead).
CE_METRICS_EXT = CE_METRICS + [
    ("ce_c1_iou90_occ", "CE c1 IoU≥.9 occ %", "c1_iou90", True, "occ"),
    ("ce_s5_rpr1_full", "CE S(5) RPR=1 full %", "s5_rpr1", True, None),
    ("ce_s5_iou90_full", "CE S(5) IoU≥.9 full %", "s5_iou90", True, None),
    ("ce_worse_full", "CE worsened full %", "worse", False, None),
    ("ce_worse_occ", "CE worsened occ %", "worse", False, "occ")]


# ------------------------------------------------------------------ loading

def load_pr(results, exp, s, data="och"):
    p = os.path.join(results, exp, f"s{s}", "eval", f"pr__{data}-test_s{s}.instances.parquet")
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    df = pd.read_parquet(p).set_index("instance_id")
    if df.index.duplicated().any():
        raise ValueError(f"duplicate instance_id in {p}")
    return df


def ce_row(r, k_max=5, tol=0.01):
    """One ce__*.jsonl record -> CE quantities (%, 0/100). Same thresholds as
    ce_metrics.single_click_success_rate / summarize (noc = first click reaching
    the target; the loop may stop early)."""
    ious, rprs = r["iou_per_click"], r.get("rpr_per_click") or []
    return {"instance_id": r["instance_id"],
            "c1_iou90": float(len(ious) >= 1 and ious[0] >= 0.90) * 100.0,
            "c1_rpr1": float(len(rprs) >= 1 and rprs[0] >= 1.0) * 100.0,
            "s5_iou90": float(any(v >= 0.90 for v in ious[:k_max])) * 100.0,
            "s5_rpr1": float(any(v >= 1.0 for v in rprs[:k_max])) * 100.0,
            "worse": float(len(ious) >= 2 and ious[-1] - ious[0] < -tol) * 100.0,
            "occ": r["num_gt_components"] >= 2}


def load_ce(results, exp, s, data="och"):
    p = os.path.join(results, exp, f"s{s}", "eval", f"ce__{data}-test_s{s}.jsonl")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        rows = [ce_row(json.loads(line)) for line in f if line.strip()]
    df = pd.DataFrame(rows).set_index("instance_id")
    if df.index.duplicated().any():
        raise ValueError(f"duplicate instance_id in {p}")
    return df


def loader(kind, data="och"):
    """kind 'pr' | 'ce' -> loader(results, exp, s) bound to a dataset tag."""
    f = load_pr if kind == "pr" else load_ce
    return lambda results, exp, s: f(results, exp, s, data=data)


# ------------------------------------------------------------------ family

def build_family(results, methods, metrics, loader, occ_col, seeds=SEEDS):
    """-> per seed: {"n", "occ": bool[n], "ids": index[n], "M": {method: float[n, J]}}.
    Row order within a seed = the first method's file order (as before, so the legacy
    nested mode reproduces old numbers). Checks: identical instance sets across methods
    (pairing) AND across seeds (crossed design), identical occlusion flags."""
    out, ref_ids = [], None
    for s in seeds:
        dfs = {m: loader(results, e, s) for m, e in methods}
        missing = [m for m, d in dfs.items() if d is None]
        if missing:
            raise FileNotFoundError(f"s{s}: missing files for {missing}")
        ref_m = methods[0][0]
        order = dfs[ref_m].index
        for m, d in dfs.items():
            if set(d.index) != set(order):
                raise ValueError(f"s{s}: instance set of {m} differs from {ref_m} "
                                 f"({len(set(d.index) ^ set(order))} ids) — pairing broken")
        if ref_ids is None:
            ref_ids = set(order)
        elif set(order) != ref_ids:
            raise ValueError(f"s{s}: instance set differs from seed {seeds[0]} "
                             "— the crossed bootstrap needs the same test instances in every seed")
        occ = dfs[ref_m].loc[order, occ_col].to_numpy(bool)
        for m, d in dfs.items():
            if not np.array_equal(d.loc[order, occ_col].to_numpy(bool), occ):
                raise ValueError(f"s{s}: occlusion flag of {m} differs from {ref_m}")
        M = {m: np.column_stack([d.loc[order, col].to_numpy(float) for _, _, col, _, _ in metrics])
             for m, d in dfs.items()}
        out.append({"n": len(order), "occ": occ, "ids": order, "M": M})
    return out


def metric_values(mat, occ, metrics):
    """mat: (n, n_metrics) rows of one (resampled) seed -> vector of metric values."""
    v = np.empty(len(metrics))
    for j, (_, _, _, _, subset) in enumerate(metrics):
        col = mat[:, j] if subset is None else mat[occ, j]
        v[j] = col.mean() if len(col) else np.nan
    return v


# ---------------------------------------------------------------- bootstrap

def _bootstrap_nested(family, methods, metrics, n_boot, rng):
    """VERBATIM copy of bootstrap() from the pre-Dec-4 scripts/r9_stats.py."""
    names = [m for m, _ in methods]
    per_seed = {m: np.array([metric_values(fs["M"][m], fs["occ"], metrics) for fs in family])
                for m in names}
    point = {m: per_seed[m].mean(0) for m in names}
    reps = {m: np.empty((n_boot, len(metrics))) for m in names}
    S = len(family)
    for b in range(n_boot):
        draws = []
        for s in rng.integers(0, S, size=S):
            idx = rng.integers(0, family[s]["n"], size=family[s]["n"])
            draws.append((s, idx))
        for m in names:
            reps[m][b] = np.mean([metric_values(family[s]["M"][m][idx], family[s]["occ"][idx], metrics)
                                  for s, idx in draws], axis=0)
    return point, reps, per_seed


def _aligned(family, names, metrics):
    """Matrices in one instance order for all seeds (seed 0 order); values outside a
    metric's subset set to 0 (they get weight 0) so NaN in e.g. occ_dice is harmless."""
    ref = family[0]["ids"]
    occ = family[0]["occ"]
    sub = np.array([s == "occ" for *_, s in metrics])
    A = {m: [] for m in names}
    for fs in family:
        pos = pd.Index(fs["ids"]).get_indexer(ref)
        if not np.array_equal(fs["occ"][pos], occ):
            raise ValueError("occlusion flag differs across seeds for the same instance")
        for m in names:
            X = fs["M"][m][pos].copy()
            X[:, sub] = np.where(occ[:, None], X[:, sub], 0.0)
            if np.isnan(X).any():
                raise ValueError(f"{m}: NaN inside a metric's subset")
            A[m].append(X)
    return {m: np.stack(v) for m, v in A.items()}, occ, sub      # (S, n, J)


def _bootstrap_crossed(family, methods, metrics, n_boot, rng, chunk=250):
    names = [m for m, _ in methods]
    per_seed = {m: np.array([metric_values(fs["M"][m], fs["occ"], metrics) for fs in family])
                for m in names}
    point = {m: per_seed[m].mean(0) for m in names}
    A, occ, sub = _aligned(family, names, metrics)
    S, n, J = A[names[0]].shape
    reps = {m: np.empty((n_boot, J)) for m in names}
    occf = occ.astype(float)
    for start in range(0, n_boot, chunk):
        b = min(chunk, n_boot - start)
        ws = rng.multinomial(S, np.full(S, 1 / S), size=b).astype(float)       # (b, S)
        wi = rng.multinomial(n, np.full(n, 1 / n), size=b).astype(float)       # (b, n)
        den_all = wi.sum(1, keepdims=True)                                      # = n
        den_occ = (wi * occf).sum(1, keepdims=True)
        den = np.where(sub[None, :], den_occ, den_all)                          # (b, J)
        with np.errstate(invalid="ignore", divide="ignore"):
            for m in names:
                v = np.einsum("bi,sij->bsj", wi, A[m]) / den[:, None, :]        # per-seed values
                reps[m][start:start + b] = np.einsum("bs,bsj->bj", ws, v) / S
    return point, reps, per_seed


def bootstrap(family, methods, metrics, n_boot, rng, mode="crossed"):
    """-> point: {method: [J]}, reps: {method: [n_boot, J]}, per_seed: {method: [S, J]}."""
    if mode == "crossed":
        return _bootstrap_crossed(family, methods, metrics, n_boot, rng)
    if mode == "nested":
        return _bootstrap_nested(family, methods, metrics, n_boot, rng)
    raise ValueError(mode)


# ---------------------------------------------------------------- inference

def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def contrast(est, rep, seed_vals, margin=None, higher_is_better=True):
    """Inference for one contrast.
    est: point estimate; rep: bootstrap replicates of the contrast; seed_vals: the
    contrast computed per seed (paired by seed). margin: equivalence margin (> 0) in
    the contrast's units, or None. Returns CI / p of both tests and their union."""
    r = np.asarray(rep, float)
    r = r[np.isfinite(r)]
    d = np.asarray(seed_vals, float)
    d = d[np.isfinite(d)]
    S = len(d)
    out = {"n_rep": int(len(r)), "n_seeds": int(S)}
    b95 = np.quantile(r, [0.025, 0.975]) if len(r) else (np.nan, np.nan)
    b90 = np.quantile(r, [0.05, 0.95]) if len(r) else (np.nan, np.nan)
    p_boot = min(1.0, 2 * min(np.mean(r <= 0), np.mean(r >= 0))) if len(r) else np.nan
    m, se = (d.mean(), d.std(ddof=1) / np.sqrt(S)) if S > 1 else (np.nan, np.nan)
    if S > 1 and se > 0:
        t = sps.t(S - 1)
        t95 = (m - t.ppf(.975) * se, m + t.ppf(.975) * se)
        t90 = (m - t.ppf(.95) * se, m + t.ppf(.95) * se)
        p_t = float(2 * t.sf(abs(m / se)))
    elif S > 1:                                # identical per-seed values
        t95 = t90 = (m, m)
        p_t = 1.0 if m == 0 else 0.0
    else:
        t95 = t90 = (np.nan, np.nan)
        p_t = np.nan
    out.update(est=float(est),
               lo=float(np.nanmin([b95[0], t95[0]])), hi=float(np.nanmax([b95[1], t95[1]])),
               lo90=float(np.nanmin([b90[0], t90[0]])), hi90=float(np.nanmax([b90[1], t90[1]])),
               boot_lo=float(b95[0]), boot_hi=float(b95[1]), t_lo=float(t95[0]), t_hi=float(t95[1]),
               p_boot=float(p_boot), p_t=float(p_t), p=float(np.nanmax([p_boot, p_t])))
    if margin is not None and np.isfinite(margin) and margin > 0:
        pl_b = np.mean(r <= -margin)            # H0: contrast <= -margin
        pu_b = np.mean(r >= margin)             # H0: contrast >= +margin
        if S > 1 and se > 0:
            t = sps.t(S - 1)
            pl_t, pu_t = float(t.sf((m + margin) / se)), float(t.cdf((m - margin) / se))
        else:
            pl_t, pu_t = float(m <= -margin), float(m >= margin)
        p_low, p_up = max(pl_b, pl_t), max(pu_b, pu_t)
        out.update(margin=float(margin), p_tost=float(max(p_low, p_up)),
                   p_noninf=float(p_low if higher_is_better else p_up))
    else:
        out.update(margin=float("nan"), p_tost=float("nan"), p_noninf=float("nan"))
    return out


def label(row, alpha=ALPHA):
    """Verdict for one row after Holm (row['p_holm']); 'first method' = row['a'].
    claim 'noninferior': only the non-inferiority test (first not worse by >= margin)."""
    hi = row["higher_is_better"]
    margin = row.get("margin", float("nan"))
    if row.get("claim") == "noninferior":           # p_holm is then Holm over p_noninf
        if not np.isfinite(margin):
            return "no margin"
        return "non-inferior" if row["p_holm"] < alpha else "non-inferiority not shown"
    within = np.isfinite(margin) and -margin <= row["lo90"] and row["hi90"] <= margin
    if row["p_holm"] < alpha:
        if within:
            return "small difference"
        better = row["delta"] > 0 if hi else row["delta"] < 0
        return "win" if better else "loss"
    return "equivalent" if within else "inconclusive"


def analyse(family_name, family, methods, metrics, comparisons, n_boot, rng,
            main="N=100", zs="SAM1", mode="crossed", delta_frac=DELTA_FRAC):
    """comparisons: (a, b) or (a, b, claim) with claim in {'two-sided', 'noninferior'}.
    '% of main gain' and the margin use main − zs on the same metric (signed so that
    positive = better). Returns rows (Holm within this call), gain-recovered rows,
    points, gains."""
    point, reps, per_seed = bootstrap(family, methods, metrics, n_boot, rng, mode=mode)
    sign = np.array([1.0 if hi else -1.0 for _, _, _, hi, _ in metrics])
    gain = sign * (point[main] - point[zs])

    rows = []
    for comp in comparisons:
        a, b = comp[0], comp[1]
        claim = comp[2] if len(comp) > 2 else "two-sided"
        d_pt = point[a] - point[b]
        d_rep = reps[a] - reps[b]
        d_seed = per_seed[a] - per_seed[b]
        for j, (key, lab, _, hi, _) in enumerate(metrics):
            c = contrast(d_pt[j], d_rep[:, j], d_seed[:, j], margin=delta_frac * abs(gain[j]),
                         higher_is_better=hi)
            pct = sorted([sign[j] * c["lo"] / gain[j] * 100, sign[j] * c["hi"] / gain[j] * 100])
            won = int(np.sum(d_seed[:, j] > 0) if hi else np.sum(d_seed[:, j] < 0))
            rows.append({"family": family_name, "a": a, "b": b, "claim": claim, "metric": key,
                         "label": lab, "higher_is_better": bool(hi), "delta": float(d_pt[j]),
                         **{k: v for k, v in c.items() if k != "est"},
                         "pct_gain_est": float(sign[j] * d_pt[j] / gain[j] * 100),
                         "pct_gain_lo": float(pct[0]), "pct_gain_hi": float(pct[1]),
                         "seeds_won": won, "mode": mode})
    # Holm over the test each row makes: two-sided p, or the non-inferiority p for (NI) rows
    for r in rows:
        r["p_test"] = r["p_noninf"] if r["claim"] == "noninferior" else r["p"]
    for r, padj in zip(rows, holm([r["p_test"] for r in rows])):
        r["p_holm"] = float(padj)
        r["verdict"] = label(r)

    rec = []                                                   # fraction of main gain recovered
    den = sign * (reps[main] - reps[zs])
    den_s = sign * (per_seed[main] - per_seed[zs])
    for m, _ in methods:
        if m == zs:
            continue
        num = sign * (reps[m] - reps[zs])
        num_s = sign * (per_seed[m] - per_seed[zs])
        with np.errstate(invalid="ignore", divide="ignore"):
            frac, frac_s = num / den, num_s / den_s
        for j, (key, lab, *_rest) in enumerate(metrics):
            est = float(sign[j] * (point[m][j] - point[zs][j]) / gain[j])
            c = contrast(est, frac[:, j], frac_s[:, j])
            rec.append({"family": family_name, "method": m, "metric": key, "label": lab,
                        "value": float(point[m][j]), "frac_est": est,
                        "frac_lo": c["lo"], "frac_hi": c["hi"],
                        "frac_boot_lo": c["boot_lo"], "frac_boot_hi": c["boot_hi"]})
    return rows, rec, {m: point[m].tolist() for m in point}, {k: float(g) for k, g in
                                                             zip([x[0] for x in metrics], gain)}


# ---------------------------------------------------------------- reporting

def fmt_num(x, key):
    dec = 5 if key == "VarIoU_per_prompt" else (2 if key.startswith("ce_") else 4)
    return f"{x:+.{dec}f}"


TABLE_HEADER = ["| comparison | metric | Δ [95% CI] | % gain [CI] | p_boot | p_t | p_Holm | verdict | seeds |",
                "|---|---|---|---|---|---|---|---|---|"]


def table_line(r):
    star = " **" if r["p_holm"] < ALPHA else ""
    ni = " (NI)" if r.get("claim") == "noninferior" else ""
    return (f"| {r['a']} − {r['b']}{ni} | {r['label']} | {fmt_num(r['delta'], r['metric'])} "
            f"[{fmt_num(r['lo'], r['metric'])}, {fmt_num(r['hi'], r['metric'])}] | "
            f"{r['pct_gain_est']:+.1f} [{r['pct_gain_lo']:+.1f}, {r['pct_gain_hi']:+.1f}] | "
            f"{r['p_boot']:.4f} | {r['p_t']:.4f} | {r['p_holm']:.4f}{star} | {r['verdict']} | "
            f"{r['seeds_won']}/{r['n_seeds']} |")


METHOD_NOTE = ("Method (R7, Dec 4): crossed bootstrap (seeds and instances resampled, one instance "
               "draw shared by all seeds and methods) AND seed-level paired t-test (df = 4); "
               "CI = union of the two 95 % CIs, p = max of the two p-values; Holm within the family. "
               "(NI) rows: Holm over the non-inferiority p. Verdicts: win/loss = Holm-significant; small difference = significant but the union "
               "90 % CI lies within ±δ; equivalent = not significant and the 90 % CI within ±δ; "
               "inconclusive otherwise; (NI) rows test non-inferiority only. δ = 20 % of the main "
               "gain over the zero-shot reference on the same metric.")


def run_families(out_dir, stem, title, intro, methods, comparisons, fams, n_boot, rng_seed, mode,
                 main, zs, results, rec_methods=None):
    """Shared driver for the *_stats.py scripts. fams: [(name, metrics, loader, occ_col)].
    Writes <out_dir>/<stem>.json and .md, returns (rows, rec)."""
    rng = np.random.default_rng(rng_seed)
    all_rows, all_rec, points, gains = [], [], {}, {}
    for name, metrics, load, occ_col in fams:
        fam = build_family(results, methods, metrics, load, occ_col)
        rows, rec, pt, g = analyse(name, fam, methods, metrics, comparisons, n_boot, rng,
                                   main=main, zs=zs, mode=mode)
        all_rows += rows
        all_rec += rec
        points[name], gains[name] = pt, g
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{stem}.json"), "w") as f:
        json.dump({"n_boot": n_boot, "rng_seed": rng_seed, "mode": mode, "methods": dict(methods),
                   "comparisons": [list(c) for c in comparisons], "points": points, "main_gain": gains,
                   "comparisons_rows": all_rows, "gain_recovered": all_rec}, f, indent=2)
    rec_methods = rec_methods or [m for m, _ in methods if m != zs]
    lines = [f"# {title} — R7 statistics (mode = {mode})", "", f"n_boot = {n_boot}. " + intro, "",
             METHOD_NOTE, ""]
    for name, metrics, *_ in fams:
        lines += [f"## {name}: comparisons (Δ = first − second)", ""] + TABLE_HEADER
        lines += [table_line(r) for r in all_rows if r["family"] == name]
        lines += ["", f"## {name}: fraction of the main gain recovered, (method − {zs}) / ({main} − {zs})",
                  "", "| metric | " + " | ".join(rec_methods) + " |", "|---|" + "---|" * len(rec_methods)]
        for key, lab, *_ in metrics:
            cells = []
            for m in rec_methods:
                r = next(x for x in all_rec if x["family"] == name and x["method"] == m and x["metric"] == key)
                cells.append(f"{r['frac_est']:.2f} [{r['frac_lo']:.2f}, {r['frac_hi']:.2f}]")
            lines.append(f"| {lab} | " + " | ".join(cells) + " |")
        lines.append("")
    md = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, f"{stem}.md"), "w") as f:
        f.write(md)
    print(md)
    return all_rows, all_rec
