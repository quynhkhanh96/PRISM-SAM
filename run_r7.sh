#!/usr/bin/env bash
# R7 re-run (Dec 4 method). Run from the repo root of prism-sam, AFTER `git apply r7_revision.patch`.
#   bash run_r7.sh > r7_run.log 2>&1      (watch: tail -f r7_run.log)
# Stops at the first failure (set -e). Safe to re-run: the backup is only made once.
set -euo pipefail

RR=$(python -c "import yaml; print(yaml.safe_load(open('local_paths.yaml'))['results_root'])")
A="$RR/analysis"
B="$A/_backup_pre_r7"                       # old (nested) results, kept for comparison
echo "results_root = $RR"

# ---------------------------------------------------------------- 1. backup (once)
if [ ! -d "$B" ]; then
  mkdir -p "$B"
  for d in R9 C1 tok0_ovis R3 R2 R6; do
    [ -d "$A/$d" ] && cp -r "$A/$d" "$B/" && echo "backed up $d"
  done
else
  echo "backup already exists: $B (not overwritten)"
fi
for f in R9/r9_stats.json C1/c1_stats.json tok0_ovis/tok0_ovis.json; do
  [ -f "$B/$f" ] && python -c "import json,sys; d=json.load(open('$B/$f')); print('$f: n_boot', d.get('n_boot'), 'rng_seed', d.get('rng_seed'))"
done

# ---------------------------------------------------------------- 2. smoke test (temp dir, no real data touched)
[ -f /tmp/old_r9_stats.py ] || { echo "missing /tmp/old_r9_stats.py (git show HEAD:scripts/r9_stats.py > /tmp/old_r9_stats.py BEFORE applying the patch)"; exit 1; }
python tests/smoke_r7.py --old /tmp/old_r9_stats.py

# ---------------------------------------------------------------- 3. legacy check on the real files
# new --mode nested must reproduce the old JSONs exactly (same n_boot / rng_seed as printed above)
NB=${LEGACY_NBOOT:-2000}
python scripts/r9_stats.py --mode nested --n_boot "$NB" > /dev/null
python scripts/r7_compare.py legacy "$B/R9/r9_stats.json" "$A/R9/r9_stats.json"
python scripts/c1_stats.py --mode nested --n_boot "$NB" > /dev/null
python scripts/r7_compare.py legacy "$B/C1/c1_stats.json" "$A/C1/c1_stats.json"
python scripts/ovis_tok0_table.py --mode nested --n_boot "$NB" > /dev/null
python scripts/r7_compare.py legacy "$B/tok0_ovis/tok0_ovis.json" "$A/tok0_ovis/tok0_ovis.json"
echo "LEGACY CHECK PASSED"

# ---------------------------------------------------------------- 4. new method (crossed + seed-t, B = 10,000)
python scripts/r9_stats.py > /dev/null;          echo "R9 done"
python scripts/c1_stats.py > /dev/null;          echo "C1 done"
python scripts/ovis_tok0_table.py > /dev/null;   echo "tok0-OVIS done"
python scripts/r1_stats.py > /dev/null;          echo "R1 done"
python scripts/r3_stats.py > /dev/null;          echo "R3 done"
python scripts/r2_table.py > /dev/null;          echo "R2 done"
python scripts/r6_table.py > /dev/null;          echo "R6 done"

# ---------------------------------------------------------------- 5. verdict flips (old nested vs new)
python scripts/r7_compare.py flips "$B/R9/r9_stats.json" "$A/R9/r9_stats.json" --out "$A/R9/r7_flips.md" | tail -1
python scripts/r7_compare.py flips "$B/C1/c1_stats.json" "$A/C1/c1_stats.json" --out "$A/C1/r7_flips.md" | tail -1
python scripts/r7_compare.py flips "$B/tok0_ovis/tok0_ovis.json" "$A/tok0_ovis/tok0_ovis.json" --out "$A/tok0_ovis/r7_flips.md" | tail -1

# ---------------------------------------------------------------- 6. collect the reports
OUT="$A/r7_reports_$(date +%Y%m%d)"
mkdir -p "$OUT"
cp "$A/R9/r9_stats.md"            "$OUT/r9_stats.md"
cp "$A/R9/r7_flips.md"            "$OUT/r9_flips.md"
cp "$A/C1/c1_stats.md"            "$OUT/c1_stats.md"
cp "$A/C1/r7_flips.md"            "$OUT/c1_flips.md"
cp "$A/tok0_ovis/tok0_ovis.md"    "$OUT/tok0_ovis.md"
cp "$A/tok0_ovis/r7_flips.md"     "$OUT/tok0_flips.md"
cp "$A/R1/r1_stats.md"            "$OUT/r1_stats.md"
cp "$A/R3/r3_stats.md"            "$OUT/r3_stats.md"
cp "$A/R2/r2_table.md"            "$OUT/r2_table.md"
cp "$A/R6/r6_table.md"            "$OUT/r6_table.md"
python -c "import shutil, sys; shutil.make_archive(sys.argv[1], 'zip', sys.argv[1])" "$OUT"
echo "ALL DONE. Send me: $OUT.zip"
