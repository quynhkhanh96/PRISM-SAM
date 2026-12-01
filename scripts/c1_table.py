"""
Review 2, C1 first read (descriptive): PRISM-SAM trained on N=100 instances of
each type — (a') single-component / SAM1 correct, (b2) multi-component / SAM1
correct, main (multi-component / SAM1 fails) — OCHuman PR (primary) + CE
(secondary), mean ± std over seeds 0-4 and paired per-seed differences.

    python scripts/c1_table.py
    -> <results_root>/analysis/C1/c1_table.md, c1_per_seed.csv

Pairing: within a seed s every row is evaluated on test file s (same instances,
same prompts); training sets differ only in the type of instance (same N, same
recipe, labels always full instance masks). CIs / significance: c1_stats.py.
"""

import csv
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import numpy as np  # noqa: E402

import r1_table as T  # noqa: E402  (load, load_ce_detail, fmt, PR, CE, CE_DETAIL, MAIN)
from build_fewshot_c1 import SETS, raw_config  # noqa: E402
from prismsam import paths  # noqa: E402
from prismsam.config import resolve_config  # noqa: E402

SEEDS = T.SEEDS
SHORT = {"single": "a′", "easy": "b2", "hard": "main"}
# (a, b): a − b. b2 − a′ = identity signal; main − b2 = SAM1 failures; main − a′ = both
COMPARISONS = [("b2", "a′"), ("main", "b2"), ("main", "a′")]


def exp_name(subset):
    name = resolve_config(raw_config(subset))["exp_name"]
    if subset == "hard" and name != T.MAIN:
        raise RuntimeError(f"main resolves to {name}, expected {T.MAIN}")
    return name


def spec():
    """[(short label, long label, exp_name)]"""
    return [("SAM1", "SAM1 zero-shot", "zs__sam1")] + \
        [(SHORT[s], label, exp_name(s)) for s, label in SETS]


def main():
    R = paths.get("results_root")
    results = os.path.join(R, "results")
    out_dir = os.path.join(R, "analysis", "C1")
    os.makedirs(out_dir, exist_ok=True)
    sp = spec()
    data = {short: {s: T.load(results, exp, s) for s in SEEDS} for short, _, exp in sp}
    cols = [(k, n, hi) for k, n, hi in T.PR] + [(n, n, hi) for _, _, n, hi in T.CE]

    lines = ["# C1 — training-instance type, OCHuman (PR primary, CE secondary)", "",
             "PRISM-SAM recipe unchanged (twt-lora r8a8, lr 1e-4, 5000 steps, N=100). Labels are "
             "always full instance masks; only the type of training instance changes. Mean ± std "
             "over seeds 0–4 (sample std). Descriptive only.", "",
             "| training set | " + " | ".join(n for _, n, _ in cols) + " |",
             "|---|" + "---|" * len(cols)]
    for short, label, _ in sp:
        cells = [T.fmt([data[short][s][k] for s in SEEDS if k in data[short][s]], k) for k, _, _ in cols]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    lines += ["", "## Paired by seed", "",
              "Cell = mean paired difference [seeds where the first set is better / seeds available]. "
              "VarIoU/P: lower is better. b2 − a′: identity signal in the label (both SAM1-correct); "
              "main − b2: containing SAM1 failures (both carry the identity signal); main − a′: both.", "",
              "| comparison | " + " | ".join(n for _, n, _ in cols) + " |", "|---|" + "---|" * len(cols)]
    for a, b in COMPARISONS:
        cells = []
        for k, _, hi in cols:
            pr = [(data[a][s][k], data[b][s][k]) for s in SEEDS if k in data[a][s] and k in data[b][s]]
            if not pr:
                cells.append("—")
                continue
            d = np.array([x - y for x, y in pr])
            won = int(np.sum(d > 0) if hi else np.sum(d < 0))
            dec = 5 if k == "VarIoU_per_prompt" else (1 if k.startswith("CE") else 4)
            cells.append(f"{d.mean():+.{dec}f} [{won}/{len(d)}]")
        lines.append(f"| {a} − {b} | " + " | ".join(cells) + " |")

    lines += ["", "## Click efficiency detail", "",
              "| training set | " + " | ".join(n for _, _, n, _ in T.CE_DETAIL) + " |",
              "|---|" + "---|" * len(T.CE_DETAIL)]
    for short, label, exp in sp:
        det = [d for d in (T.load_ce_detail(results, exp, s) for s in SEEDS) if d is not None]
        cells = []
        for _, _, name, dec in T.CE_DETAIL:
            v = np.array([d[name] for d in det if d.get(name) is not None], dtype=float)
            cells.append("—" if not len(v) else
                         f"{v.mean():.{dec}f} ± {(v.std(ddof=1) if len(v) > 1 else float('nan')):.{dec}f}"
                         + ("" if len(v) == len(SEEDS) else f" (n={len(v)})"))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    missing = [(l, s) for l, _, _ in sp for s in SEEDS if "MeanIoU_per_prompt" not in data[l][s]]
    if missing:
        lines += ["", "Missing PR results: " + ", ".join(f"{l} s{s}" for l, s in missing)]
    lines += ["", "Training-set composition: c1_composition.md (same folder). CIs: c1_stats.md."]
    md = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "c1_table.md"), "w") as f:
        f.write(md)
    print(md)
    with open(os.path.join(out_dir, "c1_per_seed.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "exp_name", "seed"] + [n for _, n, _ in cols])
        for short, _, exp in sp:
            for s in SEEDS:
                w.writerow([short, exp, s] + [data[short][s].get(k, "") for k, _, _ in cols])


if __name__ == "__main__":
    main()
