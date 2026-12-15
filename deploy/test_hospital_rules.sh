#!/usr/bin/env bash
# PoC check: the hospital-local privacy rules (FL_MIN_NOISE, FL_MAX_EPSILON) inside the containers.
# Needs B1-B4 of README.md done (image built, kits provisioned, strict policy, data in /tmp/age-dry/data-N).
# Each test recreates all four containers (fresh server state), sets the rule on all three hospitals, submits one job and reports
# the job status and each hospital's refusal line.   usage: bash test_hospital_rules.sh
source ~/hospital-fl/env/flare-main/bin/activate
REPO=~/hospital-fl/age_split; W=/tmp/age-dry; IMG=hospital-fl-age:0.1; NET=flnet-age
K=$(ls -d $W/ws/age-split-drug-outcome/prod_00); cd $REPO
SITE="--script /opt/hospital-fl/age_split/private_client.py --site_code_dir /opt/hospital-fl/omop_drug_outcome --site_here /opt/hospital-fl/age_split --cdm /data/cdm.duckdb"
ADMIN="docker run --rm --network $NET -u $(id -u):$(id -g) -e HOME=/tmp --tmpfs /opt/hospital-fl -v $REPO:/job -v $K/admin@ourorg.in:/workspace/admin -w /job $IMG"

start() {  # $@ = extra docker -e options for the hospitals
  docker rm -f fl-age-server fl-age-site-1 fl-age-site-2 fl-age-site-3 >/dev/null 2>&1
  docker run -d --name fl-age-server --network $NET -v $K/fl-age-server:/workspace/kit $IMG bash /workspace/kit/startup/sub_start.sh --foreground >/dev/null
  for n in 1 2 3; do
    docker run -d --name fl-age-site-$n --network $NET -e FL_SITE_CDM=/data/cdm.duckdb "$@" \
      -v $K/site-$n:/workspace/kit -v $W/data-$n:/data:ro $IMG bash /workspace/kit/startup/sub_start.sh --foreground >/dev/null
  done
  for i in $(seq 1 30); do [ "$(docker logs fl-age-server 2>&1 | grep -c 'New client .* joined')" -ge 3 ] && return; sleep 2; done
  echo "  WARNING: not all hospitals joined"
}
submit() {  # $1 = job name, rest = job options; gives up after 180 s
  timeout 180 $ADMIN python run_private_job.py --env prod --kit /workspace/admin --username admin@ourorg.in $SITE --name "$@" 2>&1 \
    | grep -E "Job status: FINISHED|Completed|Failed|Status " | tail -2 | sed 's/^/  admin: /'
  [ "${PIPESTATUS[0]}" = 124 ] && echo "  admin: gave up after 180 s (job still waiting)"
}
refusals() {  # reads only the newest job log at each hospital (the mounted kits keep older jobs' logs)
  for n in 1 2 3; do
    log=$(docker exec fl-age-site-$n bash -c 'ls -t /workspace/kit/*/log.txt | head -1')
    line=$(docker exec fl-age-site-$n grep -h "REFUSED" "$log" | grep -o "REFUSED.*" | head -1 | cut -c1-150)
    leak=$(docker exec fl-age-site-$n grep -c -E "GI bleeds|patients, ages|gradient size" "$log")
    echo "  site-$n: ${line:-no refusal (job allowed)} | lines with exact patient facts: $leak"
  done
}

echo "TEST 1: hospitals require noise >= 2; job asks for noise 1  (expect: refused)"
start -e FL_MIN_NOISE=2; submit rules-t1 --noise 1 --num_rounds 12 --stop_below 0.02 --average_last 3; refusals
echo; echo "TEST 2: hospitals allow epsilon <= 5; job plans epsilon 6.21 (noise 3, 12 rounds)  (expect: refused)"
start -e FL_MAX_EPSILON=5; submit rules-t2 --noise 3 --num_rounds 12 --stop_below 0.02 --average_last 3; refusals
echo; echo "TEST 3: hospitals allow epsilon <= 8; job asks for no noise  (expect: refused)"
start -e FL_MAX_EPSILON=8; submit rules-t3 --noise 0 --num_rounds 30 --stop_below 0.001 --average_last 1; refusals
echo; echo "TEST 4 (control): noise >= 2 and epsilon <= 8; job asks for noise 3, 12 rounds (epsilon 6.21) and a fixed seed  (expect: runs)"
start -e FL_MIN_NOISE=2 -e FL_MAX_EPSILON=8; submit rules-t4 --noise 3 --num_rounds 12 --stop_below 0.02 --average_last 3 --seed 7; refusals
docker exec fl-age-site-1 bash -c 'grep -rh "FINISHED site-1" /workspace --include=log*.txt' | grep -o "FINISHED.*" | head -1 | sed 's/^/  site-1: /'
