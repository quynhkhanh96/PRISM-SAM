"""
Batch 0 — OVIS (5 categories): register the pre-revision OVIS runs under canonical
names and dump per-instance PR results for SAM1 zero-shot and PRISM-SAM (no training).
Needed before any paired comparison on OVIS (tok0, R7).

    python scripts/batch0_ovis.py --dry_run
    python scripts/batch0_ovis.py --gpus 0,1,2
    python scripts/batch0_ovis.py --gpus 0 --categories Dog --seeds 0

local_paths.yaml keys used:
    ovis_root                 contains annotations_*.json, train/, valid/, test/
    legacy_ovis_code_dir      pre-revision EDA-OVIS folder: ovis_fewshot_{cat}_train_seed{s}.json,
                              ovis_eval_sets_test/{cat}_seed{s}.json, ovis_aggregated_results.json
    legacy_ovis_results_dir   pre-revision result_dir (/data/khanhdtq/PRISM-SAM): holds
                              OVIS_fss-v1.0_eval-prompt-v2.0_metric-v2.0/OVIS-{cat}-...-fss{s}-fixedsched/
                              and OVIS_{cat}_fss-v1.0_eval-prompt-v2.0_metric-v2.0/sam1/

Steps (idempotent):
  1. benchmarks  copy (md5-checked, never overwritten)
                   ovis_eval_sets_test/{cat}_seed{s}.json  -> benchmarks/ovis-{cat}/test/test_s{s}.json
                   ovis_fewshot_{cat}_train_seed{s}.json   -> benchmarks/ovis-{cat}/train/tau050a150/s{s}/fewshot_N100.json
                 (OVIS mining criterion: tau 0.5, components >= 150 px -> bench tag 050a150)
  2. register    results/ovis-{cat}__twt-lora-scfull-qkvo-r8a8__tok1__lr1e-4__tau050a150-N100__steps5000/
                 config.json (with a "legacy" block) + s{s}/ckpt/final.pth -> symlink to the old final.pth.
                 SAM1 zero-shot goes into the existing results/zs__sam1/ (from batch0_och.py) as
                 s{s}/eval/pr__ovis-{cat}-test_s{s}.*
  3. evaluate    eval_pr.py, then tests/test_regression_och.py --tol_discrete per_instance against the
                 old eval log (fallback: the per-seed values in ovis_aggregated_results.json)
  4. summary     analysis/batch0/ovis_summary.csv, registry.csv rows

Pre-revision OVIS recipe (train_ovis.py + README launch lines): LoRA scope full / qkvo / r8 / alpha 8,
K = 3 prompts per instance, 2 instances per batch, 100 epochs over N = 100 (= 5000 steps), lr 1e-4.
"""

import argparse
import csv
import json
import os
import queue
import subprocess
import sys
import threading

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

from batch0_och import copy_checked, write_config  # noqa: E402
from prismsam import paths  # noqa: E402
from prismsam.config import resolve_config  # noqa: E402
from prismsam.datasets import ovis  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
VERSIONS = "fss-v1.0_eval-prompt-v2.0_metric-v2.0"
OLD_PRISM = ("OVIS_" + VERSIONS + "/OVIS-{cat}-scopefull-projqkvo-r8-alpha8-hypermlpFalse-"
             "focal1.0-dice1.0-inst2-K3-ep100-shots100-fss{seed}-fixedsched")
OLD_SAM1 = "OVIS_{cat}_" + VERSIONS + "/sam1"
REF_KEYS = {"zs__sam1": "SAM1", "prism": "PRISM-SAM1 Vanilla"}   # ovis_aggregated_results.json
BENCH = {"tau": 0.5, "mine_area": 150, "N": 100}
PRISM_ADAPT = {"site": "twt", "param": "lora", "tok": True,
               "lora": {"rank": 8, "alpha": 8, "dropout": 0.05, "scope": "full", "proj": "qkvo"}}


def prism_config(cat, model_type="vit_l"):
    return resolve_config({"data": ovis.data_name(cat), "backbone": "sam1", "model_type": model_type,
                           "adapt": PRISM_ADAPT, "train": {"lr": 1e-4, "total_steps": 5000},
                           "benchmark": dict(BENCH)})


def prism_exp_name(cat):
    return prism_config(cat)["exp_name"]


def ref_log_from_json(ref_json, cat, key, seed, out_path):
    """Write the per-seed reference values of ovis_aggregated_results.json as a legacy-style
    log (5 decimals, as printed by the old scripts). Returns out_path or None."""
    if not os.path.exists(ref_json):
        return None
    with open(ref_json) as f:
        ref = json.load(f)
    block = ref.get(cat, {}).get(key)
    if not block:
        return None
    lines = [f"category: {cat}"]
    for metric, v in block.items():
        if seed not in v["seeds_present"]:
            return None
        lines.append(f"{metric}: {v['values'][v['seeds_present'].index(seed)]:.5f}")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--categories", default=",".join(ovis.CHOSEN))
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--only", choices=["zs", "prism"], default=None)
    ap.add_argument("--model_type", default="vit_l")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    cats = args.categories.split(",")
    for c in cats:
        ovis.data_name(c)                                  # validates
    dry = args.dry_run

    CODE = paths.get("legacy_ovis_code_dir")
    OLD = paths.get("legacy_ovis_results_dir")
    R = paths.get("results_root")
    results = os.path.join(R, "results")
    ref_json = os.path.join(CODE, "ovis_aggregated_results.json")
    ref_dir = os.path.join(R, "analysis", "batch0", "ovis_ref_logs")

    # ---------------------------------------------------------- 1. benchmarks
    print("[1] benchmarks")
    tag = "050a150"
    for cat in cats:
        d = ovis.data_name(cat)
        for s in seeds:
            st = copy_checked(f"{CODE}/ovis_eval_sets_test/{cat}_seed{s}.json",
                              f"{R}/benchmarks/{d}/test/test_s{s}.json", dry)
            sf = copy_checked(f"{CODE}/ovis_fewshot_{cat}_train_seed{s}.json",
                              f"{R}/benchmarks/{d}/train/tau{tag}/s{s}/fewshot_N100.json", dry)
            print(f"  {d} s{s}: test {st}; fewshot {sf}")

    # ----------------------------------------------------------- 2. register
    print("[2] register")
    jobs, registry_rows = [], []
    zs_dir = os.path.join(results, "zs__sam1")
    if args.only in (None, "zs") and not os.path.exists(os.path.join(zs_dir, "config.json")):
        sys.exit(f"{zs_dir}/config.json missing: run scripts/batch0_och.py first "
                 f"(SAM1 zero-shot results of every dataset live in that folder)")
    for cat in cats:
        d = ovis.data_name(cat)
        if args.only in (None, "prism"):
            cfg = prism_config(cat, args.model_type)
            old_tmpl = f"{OLD}/{OLD_PRISM}".replace("{cat}", cat)
            cfg["legacy"] = {"run_dir": old_tmpl, "note": "pre-revision OVIS checkpoint, re-registered"}
            name = cfg["exp_name"]
            exp_dir = os.path.join(results, name)
            present = [s for s in seeds if os.path.exists(f"{old_tmpl.format(seed=s)}/final.pth")]
            if not present:
                print(f"  SKIP {name}: no legacy checkpoint found ({old_tmpl})")
            else:
                write_config(exp_dir, cfg, dry)
                registry_rows.append((name, os.path.basename(old_tmpl), "OVIS;tok0-OVIS;R7"))
                for s in present:
                    old_dir = old_tmpl.format(seed=s)
                    link = os.path.join(exp_dir, f"s{s}", "ckpt", "final.pth")
                    if not os.path.lexists(link) and not dry:
                        os.makedirs(os.path.dirname(link), exist_ok=True)
                        os.symlink(f"{old_dir}/final.pth", link)
                    jobs.append(("prism", cat, name, s, f"{old_dir}/eval_logs_seed{s}.txt"))
                missing = sorted(set(seeds) - set(present))
                print(f"  {name}  <-  {os.path.basename(old_tmpl)}"
                      + (f"  (MISSING seeds {missing})" if missing else ""))
        if args.only in (None, "zs"):
            for s in seeds:
                jobs.append(("zs__sam1", cat, "zs__sam1", s,
                             f"{OLD}/{OLD_SAM1.format(cat=cat)}/eval_logs_evalseed{s}.txt"))

    if dry:
        print(f"[dry run] {len(jobs)} eval jobs:")
        for j in jobs:
            print("  ", j[0], j[1], f"s{j[3]}", "log ok" if os.path.exists(j[4]) else "NO LOG (json fallback)")
        return

    # ----------------------------------------------------------- 3. evaluate
    print(f"[3] evaluate: {len(jobs)} jobs on GPUs {args.gpus}")
    logdir = os.path.join(R, "analysis", "batch0", "logs")
    os.makedirs(logdir, exist_ok=True)
    q = queue.Queue()
    for j in jobs:
        q.put(j)
    status, lock = {}, threading.Lock()

    def worker(gpu):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
        while True:
            try:
                job = q.get_nowait()
            except queue.Empty:
                return
            try:
                run_job(gpu, env, *job)
            except Exception as e:                  # a crashed job must never look like a pass
                with lock:
                    status[(job[2], ovis.data_name(job[1]), job[3])] = f"ERROR {type(e).__name__}: {e}"
                    print(f"  [gpu {gpu}] {job[2]} {job[1]} s{job[3]}: ERROR {e}")

    def run_job(gpu, env, kind, cat, name, s, old_log):
        d = ovis.data_name(cat)
        exp_dir = os.path.join(results, name)
        inst = os.path.join(exp_dir, f"s{s}", "eval", f"pr__{d}-test_s{s}.instances.parquet")
        log_path = os.path.join(logdir, f"{name}__{d}__s{s}.log")
        with open(log_path, "a") as lf:
            rc_eval = 0
            if not os.path.exists(inst):
                cmd = [sys.executable, os.path.join(REPO, "scripts", "eval_pr.py"),
                       "--exp_dir", exp_dir, "--test_seed", str(s), "--device", args.device]
                cmd += ["--data", d] if kind == "zs__sam1" else ["--train_seed", str(s)]
                rc_eval = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
            src = "log"
            if not os.path.exists(old_log):
                src = "json"
                old_log = ref_log_from_json(ref_json, cat, REF_KEYS[kind], s,
                                            os.path.join(ref_dir, f"{kind}__{cat}__s{s}.txt"))
            if rc_eval != 0:
                res = "EVAL_FAILED"
            elif old_log is None:
                res = "NO_REFERENCE"
            else:
                rc = subprocess.call([sys.executable,
                                      os.path.join(REPO, "tests", "test_regression_och.py"),
                                      "--instances", inst, "--legacy_log", old_log,
                                      "--tol_discrete", "per_instance"],
                                     stdout=lf, stderr=subprocess.STDOUT)
                res = ("PASS" if rc == 0 else "REGRESSION_FAIL") + f" ({src})"
        with lock:
            status[(name, d, s)] = res
            print(f"  [gpu {gpu}] {name} {d} s{s}: {res}")

    threads = [threading.Thread(target=worker, args=(g,)) for g in args.gpus.split(",")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # ------------------------------------------------------------ 4. summary
    out = os.path.join(R, "analysis", "batch0", "ovis_summary.csv")
    write_header = not os.path.exists(out)
    with open(out, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["exp_name", "data", "seed", "status"])
        for (name, d, s), res in sorted(status.items()):
            w.writerow([name, d, s, res])

    reg = os.path.join(R, "registry.csv")
    existing = set()
    if os.path.exists(reg):
        with open(reg) as f:
            existing = {row["exp_name"] for row in csv.DictReader(f)}
    new_file = not os.path.exists(reg)
    with open(reg, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["exp_name", "legacy_name", "r_items", "status", "notes"])
        for name, old, r_items in registry_rows:
            if name not in existing:
                w.writerow([name, old, r_items, "legacy-registered", "batch0 OVIS per-instance dump"])

    bad = {k: v for k, v in status.items() if not v.startswith("PASS")}
    print(f"[4] summary -> {out}; {len(status) - len(bad)}/{len(jobs)} PASS")
    if len(status) != len(jobs):
        print(f"  {len(jobs) - len(status)} job(s) produced no status")
        sys.exit(1)
    for (name, d, s), v in sorted(bad.items()):
        print(f"  {v}: {name} {d} s{s}  (log: analysis/batch0/logs/{name}__{d}__s{s}.log)")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
