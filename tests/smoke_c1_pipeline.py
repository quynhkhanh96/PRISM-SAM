"""
C1 pipeline smoke test on SYNTHETIC data (CPU, no SAM, no images): fake OCHuman
json + fake full-pool scan + fake eval files -> build_fewshot_c1 (dry + real,
idempotent rerun), run_c1 --dry_run, c1_table, c1_stats. Checks plumbing,
selection rules, disjointness and exit codes only — numbers are meaningless.

    python tests/smoke_c1_pipeline.py
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
SEEDS = [0, 1, 2, 3, 4]
POOL = 600


def run(env, *cmd, expect=0):
    p = subprocess.run([sys.executable, *cmd], cwd=REPO, env=env, capture_output=True, text=True)
    if p.returncode != expect:
        print(p.stdout[-3000:], p.stderr[-3000:])
        raise AssertionError(f"{cmd}: exit {p.returncode}, expected {expect}")
    return p.stdout


def fake_comps(rng, kind):
    big = int(rng.integers(400, 5000))
    if kind == "A_ok":
        comps = [(big, 0.9)] + ([(60, 0.6)] if rng.random() < 0.3 else [])
    elif kind == "A_fail":
        comps = [(big, 0.1)]
    elif kind == "C_ok":
        comps = [(big, 0.9)] + [(int(rng.integers(150, 900)), 0.7) for _ in range(rng.integers(1, 4))]
    else:  # C_fail
        comps = [(big, 0.9)] + [(int(rng.integers(150, 900)), 0.05) for _ in range(rng.integers(1, 4))]
    return [{"area": a, "iou_p0": i, "iou_p150": i if a >= 150 else 0.0} for a, i in comps]


def main():
    rng = np.random.default_rng(0)
    tmp = tempfile.mkdtemp(prefix="c1smoke_")
    och_root, R = os.path.join(tmp, "och"), os.path.join(tmp, "res")
    os.makedirs(och_root)
    lp = os.path.join(tmp, "local_paths.yaml")
    with open(lp, "w") as f:
        yaml.safe_dump({"ochuman_root": och_root, "sam_ckpt_dir": tmp, "results_root": R}, f)
    env = dict(os.environ, PRISMSAM_PATHS=lp)
    os.environ["PRISMSAM_PATHS"] = lp

    # ---- fake OCHuman: one annotation per image
    images = [{"image_id": f"{i:06d}", "height": 100, "width": 100,
               "annotations": [{"bbox": [i, 0, 10, 10], "segms": {"outer": [[0, 0, 5, 0, 5, 5]], "inner": []}}]}
              for i in range(POOL)]
    with open(os.path.join(och_root, "ochuman.json"), "w") as f:
        json.dump({"images": images}, f)
    with open(os.path.join(och_root, "ochuman_coco_format_val_range_0.00_1.00.json"), "w") as f:
        json.dump({"images": [{"file_name": im["image_id"] + ".jpg"} for im in images]}, f)

    from prismsam import mining
    from prismsam.datasets import och
    train = och.train_pool_records(och_root)
    kinds = rng.choice(["A_ok", "A_fail", "C_ok", "C_fail"], size=POOL, p=[0.3, 0.05, 0.25, 0.4])
    comps = [fake_comps(rng, k) for k in kinds]
    bench = os.path.join(R, "benchmarks", "och", "train")
    for s in SEEDS:
        order = np.random.default_rng(100 + s).permutation(POOL)
        rows = []
        for o, di in enumerate(order):
            r = {"seed": s, "order": o, "data_idx": int(di),
                 "instance_id": f"och:{train[di]['image_id']}:0", "point": [1, 1], "best_iou": 0.7,
                 "best_mask_idx": 0, "n_pred_comps": {"0": 1, "150": 1}, "comps": comps[di]}
            r["failure_mode"] = "A" if mining.n_components(r) == 1 else "C"
            rows.append(r)
        d = os.path.join(bench, "scan", f"s{s}")
        os.makedirs(d)
        with open(os.path.join(d, "scan.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        with open(os.path.join(d, "scan_meta.json"), "w") as f:
            json.dump({"complete_pool": True, "contiguous": True, "n_records": POOL, "pool_size": POOL}, f)
        main_rows = [r for r in rows if mining.is_selected(r, 0.35, 0)][:100]   # "existing" main set
        d = os.path.join(bench, "tau035", f"s{s}")
        os.makedirs(d)
        with open(os.path.join(d, "fewshot_N100.json"), "w") as f:
            json.dump([dict(train[r["data_idx"]], failure_mode="C") for r in main_rows], f)

    # ---- builder: dry run writes nothing; real run writes; rerun is idempotent
    run(env, "scripts/build_fewshot_c1.py", "--dry_run")
    assert not os.path.exists(os.path.join(bench, "tau035-easy"))
    run(env, "scripts/build_fewshot_c1.py")
    out = run(env, "scripts/build_fewshot_c1.py")
    assert "ok (exists)" in out
    for s in SEEDS:
        main_ids = {r["bbox"][0] for r in json.load(open(os.path.join(bench, "tau035", f"s{s}", "fewshot_N100.json")))}
        for sub, want in (("easy", "C_ok"), ("single", "A_ok")):
            recs = json.load(open(os.path.join(bench, f"tau035-{sub}", f"s{s}", "fewshot_N100.json")))
            ids = [r["bbox"][0] for r in recs]
            assert len(recs) == 100 and not set(ids) & main_ids, (s, sub)
            assert all(kinds[i] == want for i in ids), (s, sub)
            meta = json.load(open(os.path.join(bench, f"tau035-{sub}", f"s{s}", "mining_meta.json")))
            assert meta["visit_orders"] == sorted(meta["visit_orders"])      # first-N prefix order
    assert os.path.exists(os.path.join(R, "analysis", "C1", "c1_composition.md"))

    # ---- builder must refuse when the main set is not reproduced
    p = os.path.join(bench, "tau035", "s0", "fewshot_N100.json")
    orig = open(p).read()
    recs = json.loads(orig)
    json.dump(recs[::-1], open(p, "w"))
    run(env, "scripts/build_fewshot_c1.py", "--dry_run", expect=2)
    open(p, "w").write(orig)

    out = run(env, "scripts/run_c1.py", "--dry_run")
    assert "10 jobs" in out, out

    # ---- fake eval files -> table + stats
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    from c1_table import exp_name
    exps = {"zs__sam1": 0.0, exp_name("single"): 0.02, exp_name("easy"): 0.08, exp_name("hard"): 0.1}
    ids = [f"och:test:{i}" for i in range(60)]
    occ = np.arange(60) % 2 == 0
    for e, shift in exps.items():
        for s in SEEDS:
            d = os.path.join(R, "results", e, f"s{s}", "eval")
            os.makedirs(d)
            base = np.clip(0.6 + shift + rng.normal(0, 0.05, 60), 0, 1)
            pd.DataFrame({"instance_id": ids, "is_occluded": occ, "mean_iou_pp": base,
                          "var_iou_pp": 0.04 - shift / 4 + rng.uniform(0, 0.005, 60), "rpr": base,
                          "fragment_iou": base, "occ_dice": np.where(occ, base, np.nan),
                          "iou": base, "dice": base}).to_parquet(os.path.join(d, f"pr__och-test_s{s}.instances.parquet"))
            agg = {"MeanIoU_per_prompt": float(base.mean()), "VarIoU_per_prompt": 0.04 - shift / 4,
                   "RemotePartRecall@0.50": float(base.mean()), "FragmentIoU": float(base.mean()),
                   "OccludedInstanceF1": float(base[occ].mean()), "mIoU": float(base.mean()),
                   "Dice": float(base.mean())}
            json.dump({"aggregate": agg}, open(os.path.join(d, f"pr__och-test_s{s}.summary.json"), "w"))
            with open(os.path.join(d, f"ce__och-test_s{s}.jsonl"), "w") as f:
                for i, b in zip(ids, base):
                    f.write(json.dumps({"instance_id": i, "iou_per_click": [float(b)],
                                        "rpr_per_click": [float(b > 0.65)],
                                        "num_gt_components": 2 if i.endswith(("0", "2", "4", "6", "8")) else 1}) + "\n")
            c1 = {"click1": {"pct_rpr_hit_on_click1": 50 + 100 * shift, "pct_iou_hit_on_click1": 30.0}}
            json.dump({"summary": {"full": c1, "occluded": c1}},
                      open(os.path.join(d, f"ce__och-test_s{s}.summary.json"), "w"))
    run(env, "scripts/c1_table.py")
    out = run(env, "scripts/c1_stats.py", "--n_boot", "200")
    assert "b2 − a′" in out and "main − b2" in out
    print(out[:1500])
    print(f"C1 smoke test OK ({tmp})")


if __name__ == "__main__":
    main()
