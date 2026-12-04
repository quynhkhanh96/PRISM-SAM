"""
Bootstrap for per-seed statistics of arbitrary form (Spearman rho, ratios of
counts, mean differences) — used by R2 and R6. Comparisons of the standard PR /
CE metrics use prismsam/r7.py instead.

Default (R7, agreed Dec 4): CROSSED bootstrap — seeds drawn with replacement and
ONE draw of instance ids shared by all seeds (test instances are the same in every
seed), plus a seed-level t-interval on the per-seed statistics; the reported CI is
the union of the two. Each table must then carry an "id" array (instance_id). A
seed whose table lacks a drawn id simply skips it (R2 keeps only instances with
enrichment defined in that seed).

mode="nested": the pre-Dec-4 algorithm (seeds, then instances independently within
each drawn seed), kept verbatim for regression checks.

Pairing is the caller's job: each per-seed table must already hold, row by row,
the paired values of the methods being compared (same instance, same prompts),
e.g. columns E_variant and E_sam1. Resampling rows then resamples pairs.
"""

import numpy as np
from scipy.stats import rankdata


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    rx, ry = rankdata(x), rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def hierarchical_bootstrap(seed_tables, stat, n_boot=2000, rng_seed=0, alpha=0.05, mode="crossed"):
    """
    seed_tables: list (one per seed) of dict column -> 1-D np.ndarray (equal lengths);
                 mode="crossed" needs an "id" column (instance ids).
    stat:        f(dict) -> float, computed on one seed's (resampled) table
    Returns dict: est (mean over seeds of stat), lo, hi (CI; crossed: union of the
                  bootstrap percentile CI and the seed-level t CI), se, n_boot, n_nan,
                  per_seed; crossed also boot_lo/hi, t_lo/hi, p_boot, p_t, p (= max).
    """
    if mode == "crossed":
        return _crossed(seed_tables, stat, n_boot, rng_seed, alpha)
    if mode != "nested":
        raise ValueError(mode)
    per_seed = [stat(t) for t in seed_tables]
    est = float(np.nanmean(per_seed)) if not np.all(np.isnan(per_seed)) else float("nan")
    if n_boot <= 0:
        return {"est": est, "lo": float("nan"), "hi": float("nan"), "se": float("nan"),
                "n_boot": 0, "n_nan": 0, "per_seed": [float(v) for v in per_seed]}
    rng = np.random.default_rng(rng_seed)
    S = len(seed_tables)
    lens = [len(next(iter(t.values()))) for t in seed_tables]
    reps = np.empty(n_boot)
    for b in range(n_boot):
        vals = []
        for s in rng.integers(0, S, size=S):
            idx = rng.integers(0, lens[s], size=lens[s])
            vals.append(stat({k: v[idx] for k, v in seed_tables[s].items()}))
        reps[b] = np.mean(vals)
    ok = reps[~np.isnan(reps)]
    lo, hi = (np.quantile(ok, [alpha / 2, 1 - alpha / 2]) if len(ok) else (np.nan, np.nan))
    return {"est": est, "lo": float(lo), "hi": float(hi),
            "se": float(ok.std(ddof=1)) if len(ok) > 1 else float("nan"),
            "n_boot": int(n_boot), "n_nan": int(n_boot - len(ok)),
            "per_seed": [float(v) for v in per_seed]}

def _crossed(seed_tables, stat, n_boot, rng_seed, alpha):
    from scipy import stats as sps
    per_seed = np.array([stat(t) for t in seed_tables], float)
    est = float(np.nanmean(per_seed)) if not np.all(np.isnan(per_seed)) else float("nan")
    out = {"est": est, "per_seed": [float(v) for v in per_seed], "mode": "crossed"}
    d = per_seed[~np.isnan(per_seed)]
    S_ok = len(d)
    if S_ok > 1:
        se_t = d.std(ddof=1) / np.sqrt(S_ok)
        q = sps.t(S_ok - 1).ppf(1 - alpha / 2)
        t_lo, t_hi = d.mean() - q * se_t, d.mean() + q * se_t
        p_t = float(2 * sps.t(S_ok - 1).sf(abs(d.mean() / se_t))) if se_t > 0 else float(d.mean() == 0)
    else:
        t_lo = t_hi = p_t = float("nan")
    if n_boot <= 0:
        out.update(lo=float("nan"), hi=float("nan"), se=float("nan"), n_boot=0, n_nan=0,
                   t_lo=float(t_lo), t_hi=float(t_hi), p_t=p_t)
        return out
    for t in seed_tables:
        if "id" not in t:
            raise ValueError("crossed bootstrap: every seed table needs an 'id' array (instance ids)")
    pool = np.unique(np.concatenate([np.asarray(t["id"]) for t in seed_tables]))
    pos = [np.full(len(pool), -1) for _ in seed_tables]
    for k, t in enumerate(seed_tables):
        ids = np.asarray(t["id"])
        if len(np.unique(ids)) != len(ids):
            raise ValueError("crossed bootstrap: duplicate ids within a seed table")
        where = np.searchsorted(pool, ids)
        pos[k][where] = np.arange(len(ids))
    rng = np.random.default_rng(rng_seed)
    S = len(seed_tables)
    reps = np.empty(n_boot)
    for b in range(n_boot):
        draw = rng.integers(0, len(pool), size=len(pool))
        vals = []
        for s in rng.integers(0, S, size=S):
            rows = pos[s][draw]
            rows = rows[rows >= 0]
            vals.append(stat({k: v[rows] for k, v in seed_tables[s].items()}))
        reps[b] = np.nanmean(vals) if not np.all(np.isnan(vals)) else np.nan
    ok = reps[~np.isnan(reps)]
    b_lo, b_hi = (np.quantile(ok, [alpha / 2, 1 - alpha / 2]) if len(ok) else (np.nan, np.nan))
    p_boot = float(min(1.0, 2 * min(np.mean(ok <= 0), np.mean(ok >= 0)))) if len(ok) else float("nan")
    out.update(lo=float(np.nanmin([b_lo, t_lo])), hi=float(np.nanmax([b_hi, t_hi])),
               boot_lo=float(b_lo), boot_hi=float(b_hi), t_lo=float(t_lo), t_hi=float(t_hi),
               p_boot=p_boot, p_t=p_t, p=float(np.nanmax([p_boot, p_t])),
               se=float(ok.std(ddof=1)) if len(ok) > 1 else float("nan"),
               n_boot=int(n_boot), n_nan=int(n_boot - len(ok)))
    return out
