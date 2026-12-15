#!/usr/bin/env bash
# PoC check: what happens when one hospital disappears in the middle of a job?
# Starts a private job, stops site-2 after a few rounds, watches the server, starts site-2 again, watches again, then reports.
# Every step has a time limit, and progress is printed as it happens (with the time since the start).
# Needs the four containers running (setup_containers.sh).
# usage: bash test_dropout.sh [seconds_before_stop=25] [watch_seconds=150] [restart=yes]   (restart=no: site-2 never comes back)
source ~/hospital-fl/env/flare-main/bin/activate
REPO=~/hospital-fl/age_split; W=/tmp/age-dry; IMG=hospital-fl-age:0.1; NET=flnet-age; K=$(ls -d $W/ws/age-split-drug-outcome/prod_00)
SITE="--script /opt/hospital-fl/age_split/private_client.py --site_code_dir /opt/hospital-fl/omop_drug_outcome --site_here /opt/hospital-fl/age_split --cdm /data/cdm.duckdb"
BEFORE=${1:-25}; WATCH=${2:-150}; RESTART=${3:-yes}; LIMIT=$((BEFORE + 2 * WATCH + 60)); OUT=/tmp/age_dropout_admin.log; T0=$SECONDS
say() { echo "[t=$((SECONDS - T0))s] $*"; }
srv() { timeout 20 docker exec fl-age-server bash -c "$1" 2>/dev/null; }
job_log='ls -t /workspace/kit/*/log.txt 2>/dev/null | grep -v "^/workspace/kit/log.txt" | head -1'
last_round() { srv "f=\$($job_log); [ -n \"\$f\" ] && grep -o 'EARLY-STOP round [0-9]*' \$f | tail -1"; }

say "submitting a private job (noise 3, 12 rounds); the admin gives up after ${LIMIT}s"
timeout -k 20 $LIMIT docker run --rm --init --name fl-age-admin --network $NET -u $(id -u):$(id -g) -e HOME=/tmp --tmpfs /opt/hospital-fl \
  -v $REPO:/job -v $K/admin@ourorg.in:/workspace/admin -w /job $IMG \
  python run_private_job.py --env prod --kit /workspace/admin --username admin@ourorg.in $SITE \
  --name age-dropout --noise 3 --num_rounds 12 --stop_below 0.02 --average_last 3 > $OUT 2>&1 &
ADMIN_PID=$!
sleep $BEFORE
say "before the stop: last finished round on the server = '$(last_round)'"
timeout 30 docker stop fl-age-site-2 >/dev/null && say "site-2 STOPPED (its container is shut down mid-job)"
for i in $(seq 1 $((WATCH / 30))); do sleep 30; say "site-2 down: last finished round = '$(last_round)'; admin still waiting: $(kill -0 $ADMIN_PID 2>/dev/null && echo yes || echo no)"; done
say "server's view of site-2: $(srv "grep -h -i -E 'site-2' /workspace/kit/log.txt | grep -i -E 'dead|lost|disconnect|timeout|heartbeat|not respond' | tail -1 | cut -c1-200")"
if [ "$RESTART" = yes ]; then timeout 60 docker start fl-age-site-2 >/dev/null && say "site-2 STARTED again"; else say "site-2 stays DOWN (restart=no)"; fi
for i in $(seq 1 $((WATCH / 30))); do sleep 30; say "site-2 $([ "$RESTART" = yes ] && echo back || echo "still down"): last finished round = '$(last_round)'; admin still waiting: $(kill -0 $ADMIN_PID 2>/dev/null && echo yes || echo no)"; done
if kill -0 $ADMIN_PID 2>/dev/null; then say "job still not finished; waiting for the admin's time limit"; fi
wait $ADMIN_PID; RC=$?
say "admin finished, exit code $RC (124 = gave up after ${LIMIT}s)"
echo "--- admin output:"; grep -E "Job status|Completed|Failed|Status |Error|error" $OUT | tail -5
echo "--- server job log (rounds, errors, aborts):"
srv "f=\$($job_log); [ -n \"\$f\" ] && grep -E 'EARLY-STOP|AVERAGING|ERROR|abort|Abort|timeout|Finished' \$f | sed 's/\[identity[^]]*\] - //' | cut -c1-200 | tail -12 || echo 'server job folder already removed (job ended)'"
echo "--- jobs the server knows about now:"
srv "ls -t /workspace/kit | head -5"
