#!/usr/bin/env bash
# One model, three age-based hospitals, with and without privacy noise, then a grade against the exact answer and the planted truth.
# usage: bash tools/run_private.sh [source_data_folder] [noise]
#   source_data_folder: where site-*.duckdb to re-deal live (default: the planted-truth data, so the answer is known)
#   noise: noise multiplier for the private run (default 3; bigger = more privacy, less accuracy)
# Early stopping: a run ends when no number changes by more than the threshold for 3 rounds in a row.
#   plain run: threshold 0.001, at most 30 rounds.
#   private run: threshold 0.02 (noise keeps the numbers wobbling, so 0.001 would never be reached), at most 12 rounds (this also caps the privacy cost).
# The full NVFlare logs are kept in /tmp/age_split_plain.log and /tmp/age_split_private.log.
set -e -o pipefail
source ~/hospital-fl/env/flare-main/bin/activate
cd "$(dirname "$0")/.."
SOURCE="${1:-$HOME/hospital-fl/data/omop_planted}"
NOISE="${2:-3}"
DATA="$HOME/hospital-fl/data/omop_age_split"

cat <<EOF
WHAT THIS DOES (synthetic data, not medical advice)
  ONE model is trained by THREE hospitals. Patients are dealt out by age: site-1 young, site-2 middle, site-3 old.
  Each round: the server sends the same model numbers to all three; each hospital tests them on its own patients, hides each patient's
  influence behind random noise, and sends back only that noisy report; the server averages the three and corrects the numbers.
  Training stops early once the numbers barely move for 3 rounds in a row.
  We run it twice on the same hospitals: PLAIN (no noise) and PRIVATE (noise multiplier $NOISE), then compare.
EOF

echo; echo "=============================================================================="
echo "STEP 1: deal the patients to three hospitals by age"
echo "=============================================================================="
python split_by_age.py --source "$SOURCE" --out "$DATA"

echo; echo "=============================================================================="
echo "STEP 2: PLAIN run (no noise): shows what federation alone gives"
echo "=============================================================================="
python -u run_private_job.py --data_root "$DATA" --name age_split_plain --noise 0 --num_rounds 30 --stop_below 0.001 --patience 3 --average_last 1 2>&1 \
  | tee /tmp/age_split_plain.log | python -u tools/narrate_private.py

echo; echo "=============================================================================="
echo "STEP 3: PRIVATE run (noise multiplier $NOISE): same hospitals, but every report is noisy"
echo "=============================================================================="
python -u run_private_job.py --data_root "$DATA" --name age_split_private --noise "$NOISE" --num_rounds 12 --stop_below 0.02 --patience 3 --average_last 3 2>&1 \
  | tee /tmp/age_split_private.log | python -u tools/narrate_private.py

echo; echo "=============================================================================="
echo "STEP 4: GRADE: how close are both runs to the exact answer (and to the planted truth)?"
echo "=============================================================================="
python tools/check_private.py --data_root "$DATA"
