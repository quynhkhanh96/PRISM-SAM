"""
Batch 0 — SAM2.1-L: register SAM2.1-L zero-shot and the pre-revision PRISM-SAM2 runs
(Concern 2) under canonical names and dump per-instance results (no training).
Needed by scripts/main_stats.py (T1 / T2 vs SAM2.1-L, T3 PRISM-SAM2, T4 CE gap-closing).

    python scripts/batch0_sam2.py --dry_run
    python scripts/batch0_sam2.py --gpus 0,1
    python scripts/batch0_sam2.py --gpus 0 --only zs --seeds 0          # quick check

local_paths.yaml keys used:
    sam2_ckpt_dir            sam2.1_hiera_large.pt
    legacy_och_sam2_dir      pre-revision result_dir_sam2 of test_sam2.py:
                             .../PRISM-SAM/OCHuman_SAM2_fss-v2.0_eval-prompt-v2.0_oracle-v1.0_metric-v2.0
                             (holds OCH-SAM2-...-fss{s}-fixedsched/{final.pth, eval_logs_seed{s}.txt})
    legacy_sam2_fewshot_dir  (optional) Concern-2 sam2_fewshot_data/ (ochuman_few-shot_sam2_seed{s}.json),
                             copied to benchmarks/ for provenance only
    legacy_ce_dir            (optional) folder with noc_sam2.jsonl (eval_sam2_noc.py, OCHuman)
    legacy_ovis_code_dir     (optional) ovis_aggregated_results.json, OVIS reference values
    ochuman_root, ovis_root, results_root

Steps (idempotent, like batch0_och.py / batch0_ovis.py):
  1. register  results/zs__sam2.1-l/config.json  (backbone sam2.1, adapt null; OCHuman and
               OVIS results of SAM2.1-L live in this one folder, as for zs__sam1)
               results/<PRISM_SAM2>/config.json + s{s}/ckpt/final.pth -> symlink to the old final.pth
               (or s{s}/ckpt/final.pth.link, a one-line pointer file, on drives without symlinks)
  2. evaluate  eval_pr.py: SAM2.1-L on OCHuman s0-4 and OVIS 5 categories x s0-4;
               PRISM-SAM2 on OCHuman s0-4; eval_ce.py: SAM2.1-L on OCHuman (deterministic, s0)
  3. regress   PRISM-SAM2 PR  -> tests/test_regression_och.py vs eval_logs_seed{s}.txt
               SAM2.1-L CE    -> tests/test_regression_ce.py vs noc_sam2.jsonl
               SAM2.1-L OVIS  -> ovis_aggregated_results.json ('SAM2.1-L' block), if present
               SAM2.1-L OCHuman PR has no per-seed legacy log: its 5-seed mean is checked by
               main_stats.py (T1 'Reproduction check' vs the paper's 0.8790 / 0.0262 / ...)
  4. summary   analysis/batch0/sam2_summary.csv, registry.csv rows

Model code: third_party/sam2 is the Concern-2 sam2 package copied verbatim; the build /
load / predict calls are those of test_sam2_zeroshot.py, test_sam2.py (PRISMSAM2Inference)
and eval_sam2_noc.py. PRISM-SAM2 checkpoints are full state_dicts of the LoRA-injected
model (train_sam2.py: torch.save(model.model.state_dict())); they load strictly into
build_model(backbone='sam2.1', adapt=legacy_adapt_cfg('lora')), which applies the same
LoRA sites as lora_compat.inject_lora.
"""

import argparse
import csv
import os
import queue
import subprocess
import sys
import threading

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

from batch0_och import copy_checked, write_config  # noqa: E402
from batch0_ovis import ref_log_from_json  # noqa: E402
from prismsam import paths  # noqa: E402
from prismsam.config import resolve_config  # noqa: E402
from prismsam.datasets import ovis  # noqa: E402
from prismsam.models import legacy_adapt_cfg, link_ckpt  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
ZS = "zs__sam2.1-l"
OLD_PRISM2 = ("OCH-SAM2-scopefull-projqkvo-r8-alpha8-hypermlpFalse-focal1.0-dice1.0-"
              "inst2-K3-ep100-shots100-fss{seed}-fixedsched")
# PRISM-SAM2 = the PRISM-SAM recipe on SAM2.1-L, trained on hard cases mined from SAM2.1-L's own
# failures (create_benchmark_sam2.py: tau 0.35, area 0, N=100). exp_name given explicitly: the
# default naming has no backbone field and would collide with PRISM-SAM.
PRISM2_RAW = {"exp_name": "och-sam2.1l__twt-lora-scfull-qkvo-r8a8__tok1__lr1e-4__tau035sam2-N100__steps5000",
              "data": "och", "backbone": "sam2.1", "model_type": "hiera_l",
              "adapt": legacy_adapt_cfg("lora", "full", "qkvo", 8, 8),
              "train": {"lr": 1e-4, "total_steps": 5000},
              "benchmark": {"tau": 0.35, "N": 100,
                            "fewshot": "{results_root}/benchmarks/och/train/tau035-sam2.1l/s{seed}/fewshot_N100.json"}}
PRISM_SAM2 = PRISM2_RAW["exp_name"]
OVIS_REF_KEY = "SAM2.1-L"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--categories", default=",".join(ovis.CHOSEN))
    ap.add_argument("--only", choices=["zs", "prism"], default=None)
    ap.add_argument("--no_ovis", action="store_true")
    ap.add_argument("--no_ce", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    cats = [] if args.no_ovis else args.categories.split(",")
    dry = args.dry_run

    R = paths.get("results_root")
    results = os.path.join(R, "results")
    paths.sam2_checkpoint()                                  # fails early if sam2_ckpt_dir is missing

    def opt(key):
        try:
            return paths.get(key)
        except KeyError:
            return None

    if not dry:                                              # fail early on a broken SAM2 env
        try:
            import prismsam  # noqa: F401  (puts third_party/ on sys.path)
            import sam2.build_sam  # noqa: F401
        except Exception as e:  # noqa: BLE001
            sys.exit(f"cannot import third_party/sam2 in this environment: {e!r}\n"
                     "SAM2 needs hydra-core and iopath (pip install hydra-core iopath); "
                     "use the environment that ran test_sam2.py if torch is too old.")

    # ----------------------------------------------------------- 1. register
    print("[1] register")
    jobs, registry_rows = [], []        # (kind, name, data, seed, train_seed, ref, ref_kind)
    if args.only in (None, "zs"):
        zs_cfg = {"exp_name": ZS, "data": "och", "backbone": "sam2.1", "model_type": "hiera_l",
                  "adapt": None, "legacy": {"note": "zero-shot SAM2.1-L; build/load/predict as "
                                                    "test_sam2_zeroshot.py / eval_sam2_noc.py"}}
        write_config(os.path.join(results, ZS), zs_cfg, dry)
        registry_rows.append((ZS, "SAM2.1-L zero-shot", "baseline;R7"))
        for s in seeds:
            jobs.append(("pr", ZS, "och", s, -1, None, None))
        ref_json = os.path.join(opt("legacy_ovis_code_dir") or "", "ovis_aggregated_results.json")
        for cat in cats:
            d = ovis.data_name(cat)
            for s in seeds:
                ref = os.path.join(R, "analysis", "batch0", "ovis_ref_logs", f"{ZS}__{d}__s{s}.txt")
                ref = ref_log_from_json(ref_json, cat, OVIS_REF_KEY, s, ref) if not dry else None
                jobs.append(("pr", ZS, d, s, -1, ref, "och_log_per_instance"))
        if not args.no_ce:
            ce_ref = os.path.join(opt("legacy_ce_dir") or "", "noc_sam2.jsonl")
            jobs.append(("ce", ZS, "och", 0, -1, ce_ref if os.path.exists(ce_ref) else None, "ce"))
        print(f"  {ZS}")

    if args.only in (None, "prism"):
        L2 = paths.get("legacy_och_sam2_dir")
        cfg = resolve_config(PRISM2_RAW)
        cfg["legacy"] = {"run_dir": f"{L2}/{OLD_PRISM2}", "note": "pre-revision PRISM-SAM2 (Concern 2)"}
        exp_dir = os.path.join(results, PRISM_SAM2)
        present = [s for s in seeds if os.path.exists(f"{L2}/{OLD_PRISM2.format(seed=s)}/final.pth")]
        if not present:
            print(f"  SKIP {PRISM_SAM2}: no checkpoint under {L2}/{OLD_PRISM2}")
        else:
            write_config(exp_dir, cfg, dry)
            registry_rows.append((PRISM_SAM2, OLD_PRISM2, "PRISM-SAM2;R7"))
            fs = opt("legacy_sam2_fewshot_dir")
            for s in present:
                old = f"{L2}/{OLD_PRISM2.format(seed=s)}"
                if not dry:                  # symlink, or final.pth.link where symlinks are refused
                    link_ckpt(f"{old}/final.pth", os.path.join(exp_dir, f"s{s}", "ckpt", "final.pth"))
                if fs:
                    print(f"  s{s} few-shot: " + copy_checked(
                        f"{fs}/ochuman_few-shot_sam2_seed{s}.json",
                        f"{R}/benchmarks/och/train/tau035-sam2.1l/s{s}/fewshot_N100.json", dry))
                jobs.append(("pr", PRISM_SAM2, "och", s, s, f"{old}/eval_logs_seed{s}.txt", "och_log"))
            print(f"  {PRISM_SAM2}  <-  {OLD_PRISM2}  (seeds {present})")

    if dry:
        print(f"[dry run] {len(jobs)} jobs:")
        for j in jobs:
            print("  ", j)
        return

    # ----------------------------------------------------------- 2-3. evaluate + regress
    print(f"[2] evaluate: {len(jobs)} jobs on GPUs {args.gpus}")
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
                kind, name, data, s, ts, ref, ref_kind = q.get_nowait()
            except queue.Empty:
                return
            exp_dir = os.path.join(results, name)
            sdir = os.path.join(exp_dir, f"s{s}", "eval")
            if kind == "pr":
                out = os.path.join(sdir, f"pr__{data}-test_s{s}.instances.parquet")
                cmd = [sys.executable, os.path.join(REPO, "scripts", "eval_pr.py"), "--exp_dir", exp_dir,
                       "--test_seed", str(s), "--device", args.device]
                if ts >= 0:
                    cmd += ["--train_seed", str(ts)]
                else:
                    cmd += ["--data", data]
            else:
                out = os.path.join(sdir, f"ce__{data}-test_s{s}.jsonl")
                cmd = [sys.executable, os.path.join(REPO, "scripts", "eval_ce.py"), "--exp_dir", exp_dir,
                       "--test_seed", str(s), "--device", args.device]
            log_path = os.path.join(logdir, f"{name}__{kind}__{data}__s{s}.log")
            with open(log_path, "a") as lf:
                rc = 0 if os.path.exists(out) else subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                                                   env=env)
                if rc != 0:
                    res = "EVAL_FAILED"
                elif not ref or not os.path.exists(ref):
                    res = "DONE (no legacy reference)"
                else:
                    if ref_kind == "ce":
                        t = [os.path.join(REPO, "tests", "test_regression_ce.py"), "--new", out, "--legacy", ref]
                    else:
                        t = [os.path.join(REPO, "tests", "test_regression_och.py"), "--instances", out,
                             "--legacy_log", ref]
                        if ref_kind == "och_log_per_instance":
                            t += ["--tol_discrete", "per_instance"]
                    rc = subprocess.call([sys.executable] + t, stdout=lf, stderr=subprocess.STDOUT)
                    res = "PASS" if rc == 0 else "REGRESSION_FAIL"
            with lock:
                status[(name, kind, data, s)] = res
                print(f"  [gpu {gpu}] {name} {kind} {data} s{s}: {res}", flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in args.gpus.split(",")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # ------------------------------------------------------------ 4. summary
    out = os.path.join(R, "analysis", "batch0", "sam2_summary.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["exp_name", "kind", "data", "seed", "status"])
        for k, res in sorted(status.items()):
            w.writerow([*k, res])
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
                w.writerow([name, old, r_items, "legacy-registered", "batch0_sam2 per-instance dump"])
    bad = {k: v for k, v in status.items() if v in ("EVAL_FAILED", "REGRESSION_FAIL")}
    print(f"[4] summary -> {out}; {len(status) - len(bad)}/{len(status)} without failure")
    for (name, kind, data, s), v in sorted(bad.items()):
        print(f"  {v}: {name} {kind} {data} s{s}  (log: analysis/batch0/logs/{name}__{kind}__{data}__s{s}.log)")
    print(f"next: python scripts/main_stats.py --prism_sam2 {PRISM_SAM2}")


if __name__ == "__main__":
    main()