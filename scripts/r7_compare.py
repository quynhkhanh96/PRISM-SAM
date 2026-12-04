"""
Compare two R7 result JSONs (r9_stats.json, c1_stats.json, r1_stats.json, r3_stats.json,
tok0_ovis.json).

  legacy: new --mode nested output must equal the old (pre-Dec-4) output exactly
      python scripts/r7_compare.py legacy OLD.json NEW_NESTED.json
  flips:  verdict-flip table, old (nested, bootstrap only) vs new (crossed + seed-t)
      python scripts/r7_compare.py flips OLD.json NEW.json [--out flips.md]

Old significance = old p_Holm < 0.05 (old JSONs have no verdict). Rows are matched on
(category, family, a, b, metric).
"""

import argparse
import json
import sys


def rows(path):
    with open(path) as f:
        d = json.load(f)
    rs = d.get("comparisons_rows") or d.get("comparisons") or []
    return d, {(r.get("cat", ""), r.get("family", "PR"), r["a"], r["b"], r["metric"]): r for r in rs}


def p_holm(r):
    return r.get("p_holm_table", r.get("p_holm"))


def legacy(old_path, new_path):
    _, o = rows(old_path)
    _, n = rows(new_path)
    if set(o) != set(n):
        sys.exit(f"row sets differ: {len(set(o) ^ set(n))} keys")
    bad = []
    for k, a in o.items():
        b = n[k]
        for ko, kn in [("delta", "delta"), ("lo", "boot_lo"), ("hi", "boot_hi"), ("p", "p_boot")]:
            if a[ko] != b[kn]:
                bad.append((k, ko, a[ko], b[kn]))
    if bad:
        for x in bad[:20]:
            print("MISMATCH", x)
        sys.exit(f"{len(bad)} mismatches — the new nested mode does not reproduce the old run "
                 "(same n_boot and rng_seed?)")
    print(f"OK: {len(o)} rows identical (delta, CI, bootstrap p)")


def flips(old_path, new_path, out):
    _, o = rows(old_path)
    _, n = rows(new_path)
    L = [f"# Verdict flips: {old_path} -> {new_path}", "",
         "old = nested bootstrap, significant if p_Holm < 0.05; new = crossed + seed-t (verdict).", "",
         "| cat | family | comparison | metric | old Δ [CI] | old p_Holm | new [CI] | new p_Holm | new verdict | flip |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    n_flip = 0
    for k in sorted(set(o) & set(n), key=str):
        a, b = o[k], n[k]
        old_sig = p_holm(a) < 0.05
        v = b.get("verdict_table", b.get("verdict"))
        new_sig = v in ("win", "loss", "small difference", "non-inferior")
        flip = "**yes**" if old_sig != new_sig else ""
        n_flip += old_sig != new_sig
        L.append(f"| {k[0]} | {k[1]} | {k[2]} − {k[3]} | {a.get('label', k[4])} | "
                 f"{a['delta']:+.5g} [{a['lo']:+.5g}, {a['hi']:+.5g}] | {p_holm(a):.4f} | "
                 f"[{b['lo']:+.5g}, {b['hi']:+.5g}] | {p_holm(b):.4f} | {v} | {flip} |")
    L += ["", f"{n_flip} significance flips out of {len(set(o) & set(n))} rows."]
    md = "\n".join(L) + "\n"
    if out:
        with open(out, "w") as f:
            f.write(md)
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["legacy", "flips"])
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    legacy(a.old, a.new) if a.cmd == "legacy" else flips(a.old, a.new, a.out)


if __name__ == "__main__":
    main()
