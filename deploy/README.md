# Age-split study: PoC and container dry run (manual commands)

One shared model, three hospitals split by age (site-1 young, site-2 middle, site-3 old), privacy noise on every report.
Everything below is typed by you, one step at a time, in WSL. Synthetic data only. Nothing here has been run yet, so read the
"If it fails" notes at the end.

## 0. Before anything: the three hospitals' data must exist

```bash
cd ~/hospital-fl/age_split && source ~/hospital-fl/env/flare-main/bin/activate
python split_by_age.py        # writes ~/hospital-fl/data/omop_age_split/site-1..3.duckdb (needs omop_planted from gen_planted.py)
```

## A. PoC mode (no Docker): real server, three real hospital processes and an admin, all on this machine

```bash
cd ~/hospital-fl/age_split && source ~/hospital-fl/env/flare-main/bin/activate
python run_private_job.py --env poc --name age_poc_private --noise 3 --num_rounds 12 --stop_below 0.02 --average_last 3
```
What it does: NVFlare starts the processes, submits the job, waits, stops everything, and prints where the log files are plus the key
lines (`[PRIVATE]` from each hospital, `EARLY-STOP` and `AVERAGING` from the server). PoC needs ports 8002/8003 free on this machine,
so stop any older containers first (`docker ps`).
Differences from the simulator: separate processes, real connections, the job's server code is shipped like in a real run, logs are files.

## B. Container dry run (the real topology on one machine)

Variables used in every step (paste once per terminal):
```bash
REPO=~/hospital-fl/age_split; W=/tmp/age-dry; IMG=hospital-fl-age:0.1; NET=flnet-age; DATA=~/hospital-fl/data/omop_age_split
source ~/hospital-fl/env/flare-main/bin/activate; cd $REPO
```

**B1. Build the image** (a lean one: numpy, duckdb, NVFlare, no PyTorch; the hospital code is baked in, no data and no keys).
```bash
docker build -f deploy/Dockerfile -t $IMG .
```

**B2. Provision**: creates the certificates and one startup kit per participant (server, 3 hospitals, 4 admins).
```bash
rm -rf $W && mkdir -p $W
nvflare provision -p deploy/project.yml -w $W/ws
K=$(ls -d $W/ws/age-split-drug-outcome/prod_00); echo $K; ls $K
```

**B3. Strict site policy** (each hospital's own rules): hospitals refuse any code shipped by a job and may only run their reviewed copy;
every site approves our server class by name.
```bash
for n in 1 2 3; do cp deploy/site_policies/authorization.json $K/site-$n/local/authorization.json; done
cat deploy/approved_classes.txt > $W/all_classes.txt
for s in fl-age-server site-1 site-2 site-3; do python deploy/site_policies/approve_class.py $K/$s/local/resources.json.default --file $W/all_classes.txt; done
```
(Both lists go in ONE call: the helper rewrites `local/resources.json` from the default each time.)

**B4. Give each hospital only its own patients** (read-only inside its container).
```bash
for n in 1 2 3; do mkdir -p $W/data-$n; cp $DATA/site-$n.duckdb $W/data-$n/cdm.duckdb; done
chmod -R a+rwX $W
```

**B5. Network and containers.** The server container's name must be `fl-age-server` (it is the server's address on the network).
Hospitals publish no ports: they only connect out.
```bash
docker network create $NET
docker run -d --name fl-age-server --network $NET -v $K/fl-age-server:/workspace/kit $IMG bash /workspace/kit/startup/sub_start.sh --foreground
for n in 1 2 3; do
  docker run -d --name fl-age-site-$n --network $NET -e FL_SITE_CDM=/data/cdm.duckdb \
    -v $K/site-$n:/workspace/kit -v $W/data-$n:/data:ro $IMG bash /workspace/kit/startup/sub_start.sh --foreground
done
sleep 20; docker logs fl-age-server 2>&1 | grep -i -E "joined|registered"      # expect 3 hospitals
docker ps --format '{{.Names}}  {{.Status}}'
```

**B6. Submit the PLAIN job** (no noise) from an admin container. `--tmpfs /opt/hospital-fl` hides the image's code from the admin, so the job
cannot ship it; the hospitals run their own copy at the paths given by `--script`, `--site_code_dir`, `--site_here`.
```bash
ADMIN="docker run --rm --network $NET -u $(id -u):$(id -g) -e HOME=/tmp --tmpfs /opt/hospital-fl -v $REPO:/job -v $K/admin@ourorg.in:/workspace/admin -w /job $IMG"
SITE="--script /opt/hospital-fl/age_split/private_client.py --site_code_dir /opt/hospital-fl/omop_drug_outcome --site_here /opt/hospital-fl/age_split --cdm /data/cdm.duckdb"
$ADMIN python run_private_job.py --env prod --kit /workspace/admin --username admin@ourorg.in $SITE \
  --name age-plain --noise 0 --num_rounds 30 --stop_below 0.001 --average_last 1 2>&1 | tail -15
```

**B7. Submit the PRIVATE job** (noise multiplier 3, up to 12 rounds, average of the last 3).
```bash
$ADMIN python run_private_job.py --env prod --kit /workspace/admin --username admin@ourorg.in $SITE \
  --name age-private --noise 3 --num_rounds 12 --stop_below 0.02 --average_last 3 2>&1 | tail -15
```

**B8. Look at what happened.** The hospitals' `[PRIVATE]` lines and the server's `EARLY-STOP`/`AVERAGING` lines are in the job logs:
```bash
for c in fl-age-site-1 fl-age-site-2 fl-age-site-3 fl-age-server; do echo "== $c"; docker exec $c bash -c 'find /workspace -name "log*.txt" | head -5'; done
docker exec fl-age-site-1 bash -c 'grep -rh "\[PRIVATE\]" /workspace --include="log*.txt" | cut -c1-230 | tail -20'
docker exec fl-age-server bash -c 'grep -rh -E "EARLY-STOP|AVERAGING" /workspace --include="log*.txt" | cut -c1-200 | tail -20'
```

**B9. Grade the result** like the simulator run. Find the two saved model files on the server, copy them out, and use the grader:
```bash
docker exec fl-age-server bash -c 'find /workspace -name weights.npy -printf "%T+ %p\n" | sort'    # oldest = plain, newest = private
docker cp fl-age-server:<path of the OLDER weights.npy>  $W/plain.npy
docker cp fl-age-server:<path of the NEWER weights.npy>  $W/private.npy
cd $REPO && python tools/check_private.py   # grading script: kept in the main project, not in this folder --plain_file $W/plain.npy --private_file $W/private.npy
```
Expect numbers similar to the simulator's (the noise is random, so not identical). A big difference would mean something in the containers differs.

**B10. Check hospitals only connect outward** (no listening port other than loopback; 0 means good).
```bash
for c in fl-age-site-1 fl-age-site-2 fl-age-site-3; do
  bad=$(docker exec $c bash -c 'awk "NR>1 && \$4==\"0A\" {print \$2}" /proc/net/tcp /proc/net/tcp6' | grep -v -E '^(0100007F|0B00007F|00000000000000000000000001000000):' | wc -l)
  echo "$c: non-loopback listeners = $bad"
done
```

**B11. Clean up.**
```bash
docker rm -f fl-age-server fl-age-site-1 fl-age-site-2 fl-age-site-3; docker network rm $NET; rm -rf $W
```

## If it fails (what I expect could go wrong; I have not run any of this)

| Symptom | Likely cause | Fix |
|---|---|---|
| Job refused, message about a class not in the allow list | The server or a site does not approve a class the job uses | Add the class named in the message to `deploy/approved_classes.txt`, redo B3 and recreate the containers |
| Server refuses the job's code (BYOC) | The server's policy blocks shipped code; the server must accept `early_stop_lr.py` | Put the server's own `local/authorization.json` back to the default; only the hospitals are strict |
| `No module named torch` in the admin or a hospital | Something in NVFlare's recipe imports torch | Add `torch==2.15.0+cpu` and the extra index line from the main `requirements.txt` to `deploy/requirements.txt`, rebuild |
| Hospital error "database does not exist" | `FL_SITE_CDM` or the mount is wrong | `docker exec fl-age-site-1 ls -l /data`; the file must be `/data/cdm.duckdb` |
| Fewer than 3 hospitals joined | Containers started before the server was ready, or a kit was not mounted | `docker logs fl-age-site-1`; `docker restart fl-age-site-1` |
| PoC: ports in use | Old containers or a previous PoC still running | `docker ps`; `docker rm -f` the old ones |
