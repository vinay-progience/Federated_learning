#!/usr/bin/env bash
# PoC check: do the hospitals' job logs of NOISY runs contain exact facts about their patients?
# Scans every job log in the hospitals' kits (containers) and the saved PoC-mode logs. A noisy run is one whose log has "noise added".
# usage: bash check_log_leaks.sh
K=$(ls -d /tmp/age-dry/ws/age-split-drug-outcome/prod_00 2>/dev/null)
P=~/hospital-fl/age_split/runs/poc_2026-12-08
FACTS='GI bleeds|patients, ages|gradient size|[0-9],[0-9]{3} patients|in the cohort|with GI hemorrhage'
noisy=0; plain=0; leaky=0
for f in $K/site-*/*/log.txt $P/*/site-*_job.log; do
  [ -f "$f" ] || continue
  if grep -q "noise added to every number" "$f"; then
    noisy=$((noisy + 1)); n=$(grep -c -E "$FACTS" "$f")
    [ "$n" -gt 0 ] && { leaky=$((leaky + 1)); echo "LEAK in $f ($(grep -m1 -o "^[0-9-]* [0-9:]*" "$f")):"; grep -E "$FACTS" "$f" | grep -o "\[PRIVATE\].*" | cut -c1-160 | head -3; }
  elif grep -q "NO NOISE" "$f"; then plain=$((plain + 1)); fi
done
echo "noisy hospital job logs scanned: $noisy, with exact patient facts: $leaky"
echo "(no-noise baseline logs, where exact facts are printed on purpose: $plain)"
echo "every distinct [PRIVATE] line shape in noisy logs (numbers replaced by #):"
for f in $K/site-*/*/log.txt $P/*/site-*_job.log; do grep -q "noise added to every number" "$f" 2>/dev/null && grep -o "\[PRIVATE\].*" "$f"; done \
  | sed -E 's/[0-9][0-9.,]*/#/g; s/site-#/site-N/g; s/\((young|middle|old)\)/(GROUP)/; s/\((young|middle|old) patients\)/(GROUP patients)/' | cut -c1-170 | sort | uniq -c | sort -rn
