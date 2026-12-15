#!/usr/bin/env bash
# Run the PRIVATE step several times with different random noise (fixed seeds 1..N, so this is repeatable), then summarise.
# Shows whether the remaining errors are random noise (they change run to run) or built in (same direction every run).
# usage: bash tools/repeat_private.sh [runs=5] [noise=3] [early_stop_threshold=0.02] [average_last=3]  (run bash tools/run_private.sh once first: it builds the three age-based hospitals)
# Each run takes about as long as the private run of tools/run_private.sh. Logs: /tmp/age_split_private_s<N>.log
set -e -o pipefail
source ~/hospital-fl/env/flare-main/bin/activate
cd "$(dirname "$0")/.."
RUNS="${1:-5}"
NOISE="${2:-3}"
STOP="${3:-0.02}"   # early-stop threshold; 0 = never stop early (always 12 rounds)
AVG="${4:-3}"       # save the average of the last N rounds (1 = off, to compare with the earlier results)
DATA="$HOME/hospital-fl/data/omop_age_split"
[ -f "$DATA/site-1.duckdb" ] || { echo "no hospitals found in $DATA: run 'bash tools/run_private.sh' first"; exit 1; }

echo "Running the private step $RUNS times (noise multiplier $NOISE, up to 12 rounds each, seeds 1..$RUNS). One line per run:"
NAMES=""
for s in $(seq 1 "$RUNS"); do
  name="age_split_private_s$s"
  python -u run_private_job.py --data_root "$DATA" --name "$name" --noise "$NOISE" --num_rounds 12 --stop_below "$STOP" --patience 3 --average_last "$AVG" --seed "$s" \
    > "/tmp/$name.log" 2>&1 || { echo "run $s failed; see /tmp/$name.log"; tail -n 15 "/tmp/$name.log"; exit 1; }
  rounds=$(grep -o "Round [0-9]* started" "/tmp/$name.log" | sort -u | wc -l)
  eps=$(grep -o "FINISHED site-1.*" "/tmp/$name.log" | head -1 || true)
  echo "  run $s (seed $s): $rounds rounds. ${eps:-privacy line not found}"
  NAMES="$NAMES $name"
done

echo; echo "=============================================================================="
echo "SUMMARY: is the remaining error random or built in?"
echo "=============================================================================="
python tools/summarize_repeats.py --data_root "$DATA" --names $NAMES
