"""
Review 2, C1: data-composition controls on OCHuman (agreed Dec 1). Derives the
training sets from the full-pool scan (scripts/mine_och.py); no new mining.

    python scripts/build_fewshot_c1.py --dry_run     # checks + composition only
    python scripts/build_fewshot_c1.py

Labels are always the full instance mask; only the type of training instance
changes (prismsam/mining.py, Section 3). Criterion for "SAM1 fails" = the main
one, (tau 0.35, area 0), on SAM1's single click of the scan.

  set     subset   eligibility          SAM1 on the scan click   label joins pieces?
  (a')    single   failure mode A       correct (RPR = 1)        no
  (b2)    easy     failure mode C       correct (RPR = 1)        yes
  main    hard     failure mode C       fails   (RPR < 1)        yes   (existing)

Rule (= main sets): first N instances of the subset in the seed's visiting order.

Checks (abort before writing anything):
  - the main rule still reproduces the existing fewshot_N100.json (exit 2);
  - every subset has >= N instances in the pool for every seed (exit 3);
  - (a') / (b2) are disjoint from the main set of the same seed, and mode A ==
    exactly one GT component >= 150 px on every scanned record (exit 4).

Writes
  <R>/benchmarks/och/train/tau035-{single,easy}/s{s}/fewshot_N100.json  (never overwritten)
  <R>/benchmarks/och/train/tau035-{single,easy}/s{s}/mining_meta.json
  <R>/analysis/C1/c1_mining_check.json
  <R>/analysis/C1/c1_composition.csv / .md   per set x seed (main included), + pool counts
"""

import argparse
import csv
import itertools
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import numpy as np  # noqa: E402

from build_fewshot_och import MAIN, describe, fewshot_text, git_hash, load_scan  # noqa: E402
from prismsam import mining, paths  # noqa: E402
from prismsam.config import fewshot_path, resolve_config  # noqa: E402
from prismsam.datasets import och  # noqa: E402

N = 100
SEEDS = [0, 1, 2, 3, 4]
# (subset, label used in tables); main = existing pre-revision sets
SETS = [("single", "(a′) single-component, SAM1 correct"),
        ("easy", "(b2) multi-component, SAM1 correct"),
        ("hard", "main: multi-component, SAM1 fails")]
NEW = [s for s, _ in SETS if s != "hard"]


def raw_config(subset):
    b = {"tau": MAIN[0], "N": N}
    if subset != "hard":
        b["subset"] = subset
    return {"data": "och", "backbone": "sam1", "model_type": "vit_l", "variant": "twt-lora",
            "train": {"lr": 1e-4, "total_steps": 5000}, "benchmark": b}


def select_subset(rows, subset, n):
    sel = [r for r in rows if mining.is_selected_subset(r, *MAIN, subset=subset)]
    return sel[:n], sel


def gt_area(r):
    return sum(c["area"] for c in r["comps"])


def describe_c1(chosen, main_ids):
    """describe() of build_fewshot_och (criterion = main) + C1-specific descriptors."""
    d = describe(chosen, MAIN, main_ids)
    areas = np.array([gt_area(r) for r in chosen], float)
    largest = np.array([max(c["area"] for c in r["comps"]) for r in chosen], float)
    d.update({
        "mean_gt_area_px": float(areas.mean()),
        "median_gt_area_px": float(np.median(areas)),
        # share of the instance outside its largest component (the one the scan
        # click is sampled from): how much the label extends beyond the clicked piece
        "mean_frac_area_outside_largest": float(np.mean(1.0 - largest / areas)),
        "frac_any_comp_lt150px": float(np.mean([any(c["area"] < 150 for c in r["comps"])
                                                for r in chosen])),
        # verbatim classifier quirk: mode C with < 2 components >= 150 px (0 expected)
        "frac_modeC_lt2_comps_ge150": float(np.mean([r["failure_mode"] == "C" and mining.n_components(r) < 2
                                                     for r in chosen])),
    })
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]

    R = paths.get("results_root")
    bench = os.path.join(R, "benchmarks", "och", "train")
    scan_dir = os.path.join(bench, "scan")
    out = os.path.join(R, "analysis", "C1")
    os.makedirs(out, exist_ok=True)
    train_data = och.train_pool_records(paths.get("ochuman_root"))
    idx = och.OchumanIndex.from_root(paths.get("ochuman_root"))
    main_cfg = resolve_config(raw_config("hard"))
    cfgs = {s: resolve_config(raw_config(s)) for s in NEW}

    check, comp_rows, pool_rows, to_write, short, bad = {}, [], [], [], [], []
    ids_by = {}
    for s in seeds:
        rows, meta = load_scan(scan_dir, s)

        # mode A must mean exactly one GT component >= 150 px (verbatim classifier)
        mism = [r["order"] for r in rows if (r["failure_mode"] == "A") != (mining.n_components(r) == 1)]
        if mism:
            bad.append(f"s{s}: failure_mode A != (one component >= 150 px) at orders {mism[:10]}")

        # ---- main rule must still reproduce the existing set
        main_chosen, _ = select_subset(rows, "hard", N)
        with open(fewshot_path(main_cfg, s)) as f:
            old_ids = [idx.instance_id(r) for r in json.load(f)]
        new_ids = [r["instance_id"] for r in main_chosen]
        check[s] = {"main_reproduced": old_ids == new_ids,
                    "n_common": len(set(old_ids) & set(new_ids))}
        main_ids = set(old_ids)

        n_rows = len(rows)
        eligible = {"A": sum(r["failure_mode"] == "A" for r in rows),
                    "C": sum(r["failure_mode"] == "C" for r in rows)}
        for subset, _ in SETS:
            chosen, sel_all = select_subset(rows, subset, N)
            ids_by[(s, subset)] = [r["instance_id"] for r in chosen]
            if len(chosen) < N:
                short.append((s, subset, len(sel_all)))
            if subset != "hard" and set(ids_by[(s, subset)]) & main_ids:
                bad.append(f"s{s} {subset}: shares instances with the main set")
            attempts = (chosen[-1]["order"] + 1) if chosen else n_rows
            elig = eligible["A" if subset == "single" else "C"]
            pool_rows.append({"seed": s, "subset": subset, "pool_instances": n_rows,
                              "pool_eligible": elig, "pool_selected": len(sel_all),
                              "selected_per_eligible": len(sel_all) / elig if elig else float("nan"),
                              "attempts_to_N": attempts,
                              "pool_modeC_lt2_comps_ge150": sum(r["failure_mode"] == "C" and mining.n_components(r) < 2
                                                                for r in sel_all)})
            comp_rows.append({"seed": s, "subset": subset, **describe_c1(chosen, main_ids),
                              "attempts_to_N": attempts})
            check[s][f"{subset}_pool"] = len(sel_all)
            if subset == "hard":
                continue
            p = fewshot_path(cfgs[subset], s)
            to_write.append((p, fewshot_text(train_data, chosen), {
                "set": subset, "criterion_sam1": {"tau": MAIN[0], "min_component_area": MAIN[1]},
                "eligibility": "failure mode A" if subset == "single" else "failure mode C",
                "sam1_verdict": "correct (RPR = 1)", "seed": s, "N": len(chosen),
                "attempts_to_N": attempts, "pool_selected": len(sel_all), "pool_eligible": elig,
                "pool_instances": n_rows, "visit_orders": [r["order"] for r in chosen],
                "instance_ids": ids_by[(s, subset)], "scan_meta": meta, "git": git_hash(),
                "rule": "first N in visiting order with mining.is_selected_subset(rec, 0.35, 0, subset)",
            }))
        print(f"s{s}: main reproduced {check[s]['main_reproduced']} "
              f"(common {check[s]['n_common']}/{N}); pool single {check[s]['single_pool']}, "
              f"easy {check[s]['easy_pool']}, hard {check[s]['hard_pool']}")

    # ---- cross-seed overlap per set (10 seed pairs)
    ov = {}
    for subset, _ in SETS:
        o = [len(set(ids_by[(a, subset)]) & set(ids_by[(b, subset)]))
             for a, b in itertools.combinations(seeds, 2)]
        ov[subset] = (float(np.mean(o)), min(o), max(o)) if o else (float("nan"), 0, 0)

    with open(os.path.join(out, "c1_mining_check.json"), "w") as f:
        json.dump({"per_seed": check, "problems": bad, "short": short}, f, indent=2)
    for name, rows_ in [("c1_composition.csv", comp_rows), ("c1_pool.csv", pool_rows)]:
        with open(os.path.join(out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_[0]))
            w.writeheader()
            w.writerows(rows_)

    def cell(v, fmt=".3g"):
        v = np.array(v, dtype=float)
        return f"{np.nanmean(v):{fmt}} ({np.nanmin(v):{fmt}}–{np.nanmax(v):{fmt}})"

    keys = [k for k in comp_rows[0] if k not in ("seed", "subset")]
    lines = [f"# C1 — OCHuman training sets by instance type (N={N})", "",
             "Mean over seeds (min–max). All labels = full instance masks. SAM1 verdict on the "
             "scan's single click under the main criterion (τ=0.35, area 0); 'eval' descriptors "
             "use (0.5, 150) = RPR@0.50 as evaluated. overlap_with_main = instances shared with "
             "the seed's main set (0 by construction for the controls).", "",
             "| set | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for subset, label in SETS:
        sub = [r for r in comp_rows if r["subset"] == subset]
        lines.append(f"| {label} | " + " | ".join(cell([r[k] for r in sub]) for k in keys) + " |")
    lines += ["", "## Pool (whole OCHuman train scan, no early stop)", "",
              "| set | eligible | selected | selected / eligible | selected mode C with < 2 comps ≥150 px |",
              "|---|---|---|---|---|"]
    for subset, label in SETS:
        sub = [r for r in pool_rows if r["subset"] == subset]
        lines.append(f"| {label} | {cell([r['pool_eligible'] for r in sub], '.0f')} | "
                     f"{cell([r['pool_selected'] for r in sub], '.0f')} | "
                     f"{cell([r['selected_per_eligible'] for r in sub])} | "
                     f"{cell([r['pool_modeC_lt2_comps_ge150'] for r in sub], '.0f')} |")
    lines += ["", "## Cross-seed overlap (instances shared by two seeds' sets, 10 pairs)", "",
              "| set | mean | min | max |", "|---|---|---|---|"]
    lines += [f"| {label} | {ov[s][0]:.1f} | {ov[s][1]} | {ov[s][2]} |" for s, label in SETS]
    lines += ["", "Reading notes: (a′) may contain components < 150 px besides its single large one "
              "(frac_any_comp_lt150px); the number of components is not a measure of occlusion "
              "degree. Sets are selected by different criteria and can differ in other properties "
              "(size, SAM1 IoU) — see the table."]
    md = "\n".join(lines) + "\n"
    with open(os.path.join(out, "c1_composition.md"), "w") as f:
        f.write(md)
    print(md)

    if not all(c["main_reproduced"] for c in check.values()):
        print("!! main rule does NOT reproduce the existing fewshot_N100.json — nothing written "
              "(see c1_mining_check.json).")
        sys.exit(2)
    if short:
        print(f"!! pool smaller than N={N} for (seed, set, pool) {short} — nothing written.")
        sys.exit(3)
    if bad:
        print("!! consistency problems — nothing written:\n  " + "\n  ".join(bad))
        sys.exit(4)
    if args.dry_run:
        print("[dry run] no few-shot file written")
        return
    for p, text, meta in to_write:
        if os.path.exists(p):
            with open(p) as f:
                if f.read() != text:
                    raise RuntimeError(f"{p} exists with different content")
            print(f"ok (exists) {p}")
            continue
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(text)
        with open(os.path.join(os.path.dirname(p), "mining_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
