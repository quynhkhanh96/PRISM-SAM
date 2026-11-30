"""
R6 runs: eval_r6.py for SAM1, PRISM-SAM, tok0 x seeds 0-4 over GPUs.

    python scripts/run_r6.py --dry_run
    python scripts/run_r6.py --gpus 0,1,2
    python scripts/r6_table.py            # afterwards

Experiment names resolved through prismsam/r2.py (same folders as R2 / PR).
Idempotent: a finished r6 summary is not recomputed. Exits 1 if any job fails.
Logs: <results_root>/analysis/R6/logs/.
"""

import argparse
import os
import queue
import subprocess
import sys
import threading

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from prismsam import paths  # noqa: E402
from prismsam import r6  # noqa: E402
from prismsam.r2 import experiments  # noqa: E402


def r6_experiments(R):
    by_label = {e["label"]: e for e in experiments(R, include_ablation=False)}
    return {k: by_label[v] for k, v in r6.LABELS.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    R = paths.get("results_root")
    results = os.path.join(R, "results")
    logdir = os.path.join(R, "analysis", "R6", "logs")
    jobs = []
    for key, e in r6_experiments(R).items():
        exp_dir = os.path.join(results, e["exp_name"])
        zs = e["variant"] is None
        for s in [int(x) for x in args.seeds.split(",")]:
            if os.path.exists(r6.r6_stem(exp_dir, s) + ".summary.json"):
                continue
            cmd = [sys.executable, os.path.join(REPO, "scripts", "eval_r6.py"),
                   "--exp_dir", exp_dir, "--test_seed", str(s), "--device", args.device]
            if not zs:
                cmd += ["--train_seed", str(s)]
            jobs.append((f"{key}__s{s}", cmd))

    if args.dry_run:
        for name, cmd in jobs:
            print(" ", name, " ".join(cmd[2:]))
        print(f"{len(jobs)} jobs")
        return

    os.makedirs(logdir, exist_ok=True)
    q = queue.Queue()
    for j in jobs:
        q.put(j)
    status, lock = {}, threading.Lock()

    def worker(gpu):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
        while True:
            try:
                name, cmd = q.get_nowait()
            except queue.Empty:
                return
            log = os.path.join(logdir, name + ".log")
            with open(log, "a") as lf:
                rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
            with lock:
                status[name] = "OK" if rc == 0 else f"FAILED (see {log})"
                print(f"  [gpu {gpu}] {name}: {status[name]}")

    print(f"{len(jobs)} jobs on GPUs {args.gpus}")
    threads = [threading.Thread(target=worker, args=(g,)) for g in args.gpus.split(",")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    bad = [k for k, v in status.items() if v != "OK"]
    print(f"done: {len(status) - len(bad)}/{len(status)} ok")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
