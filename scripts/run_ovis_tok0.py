"""
tok0 on OVIS (framing check, Dec 2026): does "retraining only the readout, with the
image encoder, the TWT and every TWT input frozen" also hold on OVIS?

    python scripts/batch0_ovis.py --gpus 0,1,2          # first: benchmarks + SAM1 / PRISM-SAM dumps
    python scripts/run_ovis_tok0.py --dry_run
    python scripts/run_ovis_tok0.py --gpus 0,1,2         # train -> PR, 5 categories x 5 seeds
    python scripts/run_ovis_tok0.py --gpus 0 --sanity_only
    python scripts/ovis_tok0_table.py

Recipe = OCHuman tok0 recipe, nothing re-tuned on OVIS (same choice as PRISM-SAM on OVIS,
which uses the OCHuman lr 1e-4): variant nontwt-full-tok0, lr = the OCHuman pilot-sweep
selection (analysis/R1/lr_sweep_s10.json, 3e-4), 5000 steps (N=100, batch 2 -> 100 epochs),
K=3; training sets = the PRISM-SAM OVIS sets (tau 0.5, area 150; batch0_ovis.py step 1);
evaluation = the PRISM-SAM OVIS test files (train seed s on test seed s).

Sanity (after training): scripts/r2_sanity_tok0.py on train seed 0 of every category —
attention and every TWT tensor must be bit-identical to SAM1 on the OVIS test prompts.

Idempotent (skips finished stages). Exits 1 on any failed job.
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

import yaml  # noqa: E402

from prismsam import paths  # noqa: E402
from prismsam.config import fewshot_path, resolve_config  # noqa: E402
from prismsam.datasets import ovis  # noqa: E402

VARIANT = "nontwt-full-tok0"
SEEDS = [0, 1, 2, 3, 4]
BENCH = {"tau": 0.5, "mine_area": 150, "N": 100}


def selected_lr(results_root):
    p = os.path.join(results_root, "analysis", "R1", "lr_sweep_s10.json")
    with open(p) as f:
        lr = json.load(f)["selected"][VARIANT]
    if lr is None:
        sys.exit(f"{VARIANT}: no selected LR in {p}")
    return float(lr)


def raw_config(cat, lr, total_steps=5000, model_type="vit_l"):
    return {"data": ovis.data_name(cat), "backbone": "sam1", "model_type": model_type,
            "variant": VARIANT, "train": {"lr": lr, "total_steps": total_steps},
            "benchmark": dict(BENCH)}


def exp_name(cat, lr, total_steps=5000):
    return resolve_config(raw_config(cat, lr, total_steps))["exp_name"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--categories", default=",".join(ovis.CHOSEN))
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--lr", type=float, default=None, help="default: OCHuman pilot-sweep selection")
    ap.add_argument("--total_steps", type=int, default=5000, help="5000 = PRISM-SAM recipe")
    ap.add_argument("--model_type", default="vit_l", help="vit_b only for CPU smoke tests")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no_sanity", action="store_true")
    ap.add_argument("--sanity_only", action="store_true")
    ap.add_argument("--sanity_seed", type=int, default=0)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    cats = args.categories.split(",")

    R = paths.get("results_root")
    results = os.path.join(R, "results")
    lr = args.lr if args.lr is not None else selected_lr(R)
    gen_dir = os.path.join(REPO, "configs", "generated")
    logdir = os.path.join(R, "analysis", "tok0_ovis", "logs")

    jobs = []
    for cat in cats:
        raw = raw_config(cat, lr, args.total_steps, args.model_type)
        cfg = resolve_config(raw)
        name = cfg["exp_name"]
        ypath = os.path.join(gen_dir, f"{name}.yaml")
        missing = [s for s in seeds if not os.path.exists(fewshot_path(cfg, s))]
        print(f"  {cat} -> {name}" + (f"  MISSING few-shot for seeds {missing}" if missing else ""))
        if missing and not args.dry_run:
            sys.exit("run scripts/batch0_ovis.py first (step 1 copies the OVIS few-shot / test files)")
        if not args.dry_run:
            os.makedirs(gen_dir, exist_ok=True)
            with open(ypath, "w") as f:
                yaml.safe_dump(raw, f, sort_keys=False)
        jobs += [(cat, name, ypath, s) for s in seeds]
    print(f"lr = {lr:g}")
    if args.dry_run:
        print(f"[dry run] {len(jobs)} jobs (train + PR); sanity on seed {args.sanity_seed} "
              f"of {len(cats)} categories")
        return

    os.makedirs(logdir, exist_ok=True)
    status, lock = {}, threading.Lock()

    def run_queue(items, fn):
        q = queue.Queue()
        for it in items:
            q.put(it)

        def worker(gpu):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
            while True:
                try:
                    it = q.get_nowait()
                except queue.Empty:
                    return
                try:
                    key, res = fn(it, env)
                except Exception as e:              # a crashed job must never look like a success
                    key, res = (str(it), f"ERROR {type(e).__name__}: {e}")
                with lock:
                    status[key] = res
                    print(f"  [gpu {gpu}] {key}: {res}")

        threads = [threading.Thread(target=worker, args=(g,)) for g in args.gpus.split(",")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def train_eval(it, env):
        cat, name, ypath, s = it
        d = ovis.data_name(cat)
        exp_dir = os.path.join(results, name)
        sdir = os.path.join(exp_dir, f"s{s}")
        res = "ok"
        with open(os.path.join(logdir, f"{name}__s{s}.log"), "a") as lf:
            def call(cmd):
                return subprocess.call([sys.executable] + cmd, stdout=lf,
                                       stderr=subprocess.STDOUT, env=env)
            if not os.path.exists(os.path.join(sdir, "ckpt", "final.pth")):
                if call([os.path.join(REPO, "scripts", "train.py"), "--config", ypath,
                         "--seed", str(s), "--device", args.device]) != 0:
                    res = "TRAIN_FAILED"
            if res == "ok" and not os.path.exists(
                    os.path.join(sdir, "eval", f"pr__{d}-test_s{s}.summary.json")):
                if call([os.path.join(REPO, "scripts", "eval_pr.py"), "--exp_dir", exp_dir,
                         "--train_seed", str(s), "--test_seed", str(s),
                         "--device", args.device]) != 0:
                    res = "PR_FAILED"
        return (name, f"s{s}"), res

    def sanity(it, env):
        cat, name = it
        d = ovis.data_name(cat)
        out_dir = os.path.join(R, "analysis", "R2", f"sanity_tok0_{d}")
        with open(os.path.join(logdir, f"{name}__sanity.log"), "a") as lf:
            rc = subprocess.call([sys.executable, os.path.join(REPO, "scripts", "r2_sanity_tok0.py"),
                                  "--exp_dir", os.path.join(results, name),
                                  "--seeds", str(args.sanity_seed), "--out_dir", out_dir,
                                  "--device", args.device],
                                 stdout=lf, stderr=subprocess.STDOUT, env=env)
        res = "SANITY_FAILED"
        sp = os.path.join(out_dir, "summary.json")
        if rc == 0 and os.path.exists(sp):
            with open(sp) as f:
                sm = json.load(f)
            res = "ok" if sm["overall"] == "PASS" else "SANITY_" + sm["overall"]
            res += " (" + ", ".join(f"s{k}: {v['verdict']}" for k, v in sm["seeds"].items()) + ")"
        return (name, "sanity"), res

    if not args.sanity_only:
        print(f"[train + PR] {len(jobs)} jobs on GPUs {args.gpus}")
        run_queue(jobs, train_eval)
    if not args.no_sanity:
        names = sorted({(cat, name) for cat, name, _, _ in jobs})
        ready = [(c, n) for c, n in names if os.path.exists(
            os.path.join(results, n, f"s{args.sanity_seed}", "ckpt", "final.pth"))]
        print(f"[sanity] tok0 == SAM1 inside the TWT, seed {args.sanity_seed}, {len(ready)} categories")
        run_queue(ready, sanity)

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
        for name in sorted({j[1] for j in jobs} - existing):
            w.writerow([name, "", "framing;tok0-OVIS;R7", "trained",
                        "readout-only sufficiency check on OVIS (OCHuman recipe)"])

    bad = {k: v for k, v in status.items() if not v.startswith("ok")}
    expected = (0 if args.sanity_only else len(jobs)) + (0 if args.no_sanity else len(cats))
    print(f"done: {len(status) - len(bad)}/{expected} ok")
    for k, v in sorted(bad.items()):
        print(f"  {v}: {k} (logs: analysis/tok0_ovis/logs/)")
    if bad or len(status) != expected:
        sys.exit(1)


if __name__ == "__main__":
    main()
