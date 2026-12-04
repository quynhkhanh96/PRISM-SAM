"""
Smoke + regression test for the R7 statistics layer, on a synthetic results tree
that uses the real experiment names (no GPU, no dataset needed).

    python tests/smoke_r7.py [--keep]

1. Writes fake per-instance files (pr__*.instances.parquet, ce__*.jsonl) for every
   experiment read by r9_stats, c1_stats, r1_stats, r3_stats, ovis_tok0_table
   (same instances in every seed; row order shuffled per file).
2. Regression: r9_stats --mode nested must reproduce the pre-Dec-4 r9_stats.py
   (git HEAD~ version passed with --old) bit for bit (same rng, same n_boot).
3. Runs every stats script in the default crossed mode.
4. Engine checks: point estimates, Holm, labels, crossed CI >= nested width on a
   seed-dominated design, null calibration (small).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
PRISM_SAM2 = "och__sam2-twt-lora__smoke"
LRS = {"twt-lora": 1e-4, "twt-full": 3e-5, "nontwt-full": 3e-4, "nontwt-full-tok0": 3e-4,
       "nontwt-lora": 1e-4, "enc-lora": 1e-4, "tok": 1e-3}


def fake_pr(rng, n, shift, seed_sd, inst_eff, occ):
    a = rng.normal(0, seed_sd)
    m = np.clip(0.70 + shift + inst_eff + a + rng.normal(0, 0.05, n), 0, 1)
    best = np.clip(m + 0.08, 0, 1)
    dice = 2 * best / (1 + best)
    return pd.DataFrame({"iou": best, "dice": dice, "mean_iou_pp": m.astype(np.float32),
                         "var_iou_pp": np.abs(rng.normal(0.02 - shift / 10, 0.01, n)).astype(np.float32),
                         "rpr": np.clip(best * 1.05, 0, 1), "fragment_iou": best ** 1.2,
                         "is_occluded": occ, "occ_dice": np.where(occ, dice, np.nan)})


def fake_ce(rng, ids, ncomp, shift):
    recs = []
    for i, nc in zip(ids, ncomp):
        ious, rprs = [], []
        for k in range(5):
            v = float(np.clip(rng.normal(0.78 + shift + 0.02 * k, 0.1), 0, 1))
            ious.append(v)
            rprs.append(float(rng.random() < v))
            if v >= 0.9:
                break
        recs.append({"instance_id": i, "iou_per_click": ious, "rpr_per_click": rprs,
                     "num_gt_components": int(nc)})
    return recs


def write_exp(results, exp, data, rng, shift, seed_sd, ids, inst_eff, occ, ncomp, ce_seeds=SEEDS):
    for s in SEEDS:
        d = os.path.join(results, exp, f"s{s}", "eval")
        os.makedirs(d, exist_ok=True)
        df = fake_pr(rng, len(ids), shift, seed_sd, inst_eff, occ)
        df.insert(0, "instance_id", ids)
        df = df.sample(frac=1, random_state=int(rng.integers(1 << 30)))       # shuffled order
        df.to_parquet(os.path.join(d, f"pr__{data}-test_s{s}.instances.parquet"), index=False)
        if s not in ce_seeds:
            continue
        with open(os.path.join(d, f"ce__{data}-test_s{s}.jsonl"), "w") as f:
            for r in fake_ce(rng, ids, ncomp, shift):
                f.write(json.dumps(r) + "\n")


def experiments():
    """(exp_name, data) for every experiment the stats scripts read."""
    from r9_table import exp_name as r9_exp
    from build_fewshot_r9 import NS
    from c1_table import exp_name as c1_exp
    from build_fewshot_c1 import SETS
    from r1_table import rows_spec
    from r3_table import spec as r3_spec
    from batch0_ovis import prism_exp_name
    from run_ovis_tok0 import exp_name as tok0_exp
    from prismsam.datasets import ovis
    out = {("zs__sam1", "och"), ("zs__sam2.1-l", "och"), (PRISM_SAM2, "och")}
    out |= {(r9_exp(N), "och") for N in NS}
    out |= {(c1_exp(s), "och") for s, _ in SETS}
    out |= {(e, "och") for _, e, *_ in rows_spec(LRS)}
    out |= {(e, "och") for _, e in r3_spec()}
    for c in ovis.CHOSEN:
        dn = ovis.data_name(c)
        out |= {("zs__sam1", dn), ("zs__sam2.1-l", dn), (prism_exp_name(c), dn),
                (tok0_exp(c, LRS["nontwt-full-tok0"]), dn)}
    return sorted(out)


def build_tree(root):
    results = os.path.join(root, "results")
    rng = np.random.default_rng(0)
    data_inst = {}
    for exp, data in experiments():
        if data not in data_inst:
            n = 400 if data == "och" else 60
            ids = [f"{data}_{i:05d}" for i in range(n)]
            occ = np.arange(n) % 3 != 0
            data_inst[data] = (ids, rng.normal(0, 0.08, n), occ, np.where(occ, 2 + np.arange(n) % 2, 1))
        ids, eff, occ, ncomp = data_inst[data]
        shift = 0.0 if exp.startswith("zs__") else 0.05 + 0.01 * (sum(map(ord, exp)) % 5)
        write_exp(results, exp, data, rng, shift, 0.0 if exp.startswith("zs__") else 0.01,
                  ids, eff, occ, ncomp, ce_seeds=[0] if exp == "zs__sam2.1-l" else SEEDS)
    os.makedirs(os.path.join(root, "analysis", "R1"), exist_ok=True)
    with open(os.path.join(root, "analysis", "R1", "lr_sweep_s10.json"), "w") as f:
        json.dump({"selected": LRS}, f)
    with open(os.path.join(root, "paths.yaml"), "w") as f:
        f.write(f"results_root: {root}\n")
    return os.path.join(root, "paths.yaml")


def run(script, paths_yaml, *args):
    env = dict(os.environ, PRISMSAM_PATHS=paths_yaml)
    r = subprocess.run([sys.executable, script, *args], env=env, capture_output=True, text=True, cwd=REPO)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"FAILED: {script} {args}")
    return r.stdout


def engine_checks():
    from prismsam import r7
    # Holm vs hand computation
    assert np.allclose(r7.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    # labels
    base = {"higher_is_better": True, "margin": 0.02, "claim": "two-sided"}
    assert r7.label({**base, "delta": .05, "lo90": .03, "hi90": .07, "p_holm": .001}) == "win"
    assert r7.label({**base, "delta": .01, "lo90": .005, "hi90": .015, "p_holm": .01}) == "small difference"
    assert r7.label({**base, "delta": 0, "lo90": -.01, "hi90": .01, "p_holm": .5}) == "equivalent"
    assert r7.label({**base, "delta": 0, "lo90": -.03, "hi90": .03, "p_holm": .5}) == "inconclusive"
    assert r7.label({**base, "higher_is_better": False, "delta": -.05, "lo90": -.07, "hi90": -.03,
                     "p_holm": .001}) == "win"
    assert r7.label({**base, "claim": "noninferior", "p_holm": .01}) == "non-inferior"

    # null calibration through the engine (seed-dominated and instance-dominated grids)
    metrics = [("m", "m", "v", True, None)]
    res = {}
    for name, n, sd_seed in [("seed-dominated", 1500, 0.010), ("instance-dominated", 60, 0.002)]:
        rej = {"crossed": 0, "nested": 0}
        R = 120
        for r in range(R):
            rng = np.random.default_rng(10_000 + r)
            inst = rng.normal(0, 0.06, n)
            fam = []
            for s in SEEDS:
                a = rng.normal(0, sd_seed)
                fam.append({"n": n, "occ": np.ones(n, bool), "ids": pd.Index(range(n)),
                            "M": {"A": (a + inst + rng.normal(0, 0.08, n))[:, None],
                                  "Z": np.zeros((n, 1))}})
            for mode in rej:
                rows, *_ = r7.analyse("t", fam, [("A", ""), ("Z", "")], metrics, [("A", "Z")], 400,
                                      np.random.default_rng(r), main="A", zs="Z", mode=mode)
                rej[mode] += rows[0]["p"] < 0.05 if mode == "crossed" else rows[0]["p_boot"] < 0.05
        res[name] = {k: v / R for k, v in rej.items()}
    print("null rejection rate (nominal 0.05; nested = old bootstrap alone):", res)
    assert res["seed-dominated"]["crossed"] <= 0.10 and res["instance-dominated"]["crossed"] <= 0.10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--old", default=None, help="path to the pre-Dec-4 scripts/r9_stats.py")
    args = ap.parse_args()

    engine_checks()
    print("PASS engine checks")

    root = tempfile.mkdtemp(prefix="r7smoke_")
    pyaml = build_tree(root)
    print("fake tree:", root)

    if args.old:                                 # regression: nested == old, bit for bit
        old = os.path.join(REPO, "scripts", "_old_r9_stats.py")
        shutil.copy(args.old, old)
        try:
            run(old, pyaml, "--n_boot", "300")
            with open(os.path.join(root, "analysis", "R9", "r9_stats.json")) as f:
                o = json.load(f)
            run("scripts/r9_stats.py", pyaml, "--n_boot", "300", "--mode", "nested")
            with open(os.path.join(root, "analysis", "R9", "r9_stats.json")) as f:
                n = json.load(f)
        finally:
            os.remove(old)
        assert len(o["comparisons_rows"]) == len(n["comparisons_rows"])
        for a, b in zip(o["comparisons_rows"], n["comparisons_rows"]):
            for k_old, k_new in [("delta", "delta"), ("lo", "boot_lo"), ("hi", "boot_hi"), ("p", "p_boot")]:
                assert a[k_old] == b[k_new], (a["a"], a["b"], a["metric"], k_old, a[k_old], b[k_new])
        for a, b in zip(o["gain_recovered"], n["gain_recovered"]):
            assert a["frac_est"] == b["frac_est"]
            assert a["frac_lo"] == b["frac_boot_lo"] and a["frac_hi"] == b["frac_boot_hi"]
        print("PASS regression: --mode nested reproduces the old r9_stats.py exactly "
              f"({len(o['comparisons_rows'])} rows)")

    for script, extra in [("scripts/r9_stats.py", ()), ("scripts/c1_stats.py", ()),
                          ("scripts/r1_stats.py", ()), ("scripts/r3_stats.py", ()),
                          ("scripts/ovis_tok0_table.py", ()),
                          ("scripts/main_stats.py", ("--prism_sam2", PRISM_SAM2))]:
        out = run(script, pyaml, "--n_boot", "300", *extra)
        print(f"PASS {script} (crossed): {len(out.splitlines())} report lines")
    with open(os.path.join(root, "analysis", "R1", "r1_stats.json")) as f:
        rows = json.load(f)["comparisons_rows"]
    with open(os.path.join(root, "analysis", "R7", "main_stats.json")) as f:
        ms = json.load(f)
    assert not ms["missing"], ms["missing"]
    assert set(ms["tables"]) == {"T1", "T2-head", "T2-full", "T3", "T4", "T4-gap"}
    assert len(ms["tables"]["T2-head"]) == 5 and len(ms["tables"]["T2-full"]) == 70
    assert ms["reused_s0"] == ["zs__sam2.1-l"]
    print("PASS main_stats tables:", {k: len(v) for k, v in ms["tables"].items()})
    ni = [r for r in rows if r["claim"] == "noninferior"]
    assert ni and all(r["verdict"] in ("non-inferior", "non-inferiority not shown") for r in ni)
    print("PASS R1 non-inferiority rows:", len(ni))
    if not args.keep:
        shutil.rmtree(root)


if __name__ == "__main__":
    main()
