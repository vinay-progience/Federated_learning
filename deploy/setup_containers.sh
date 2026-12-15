#!/usr/bin/env bash
# Rebuild the container federation from scratch (README.md steps B2-B5): provision, strict hospital policy, per-hospital data, network,
# server + 3 hospital containers. Needed after every WSL restart (it wipes /tmp/age-dry). The image (B1) must already exist.
# usage: bash setup_containers.sh        (then the jobs of README.md B6/B7, or test_hospital_rules.sh / test_dropout.sh)
set -e
source ~/hospital-fl/env/flare-main/bin/activate
REPO=~/hospital-fl/age_split; W=/tmp/age-dry; IMG=hospital-fl-age:0.1; NET=flnet-age; DATA=~/hospital-fl/data/omop_age_split
cd $REPO
docker image inspect $IMG >/dev/null 2>&1 || { echo "image $IMG missing: run README.md step B1 first"; exit 1; }
docker rm -f fl-age-server fl-age-site-1 fl-age-site-2 fl-age-site-3 >/dev/null 2>&1 || true
# B2 provision (the old folder may be root-owned skeletons that Docker recreated after a restart, so remove it through a container)
docker run --rm -u 0 -v /tmp:/host-tmp $IMG rm -rf /host-tmp/age-dry 2>/dev/null || rm -rf $W
mkdir -p $W && nvflare provision -p deploy/project.yml -w $W/ws >/dev/null
K=$(ls -d $W/ws/age-split-drug-outcome/prod_00); echo "kits: $K"
# B3 strict hospital policy + approved classes (both lists in ONE call: the helper rewrites resources.json each time)
for n in 1 2 3; do cp deploy/site_policies/authorization.json $K/site-$n/local/authorization.json; done
cat deploy/approved_classes.txt > $W/all_classes.txt
for s in fl-age-server site-1 site-2 site-3; do python deploy/site_policies/approve_class.py $K/$s/local/resources.json.default --file $W/all_classes.txt >/dev/null; done
# B4 each hospital gets only its own patients
for n in 1 2 3; do mkdir -p $W/data-$n; cp $DATA/site-$n.duckdb $W/data-$n/cdm.duckdb; done
chmod -R a+rwX $W
# B5 network and containers
docker network inspect $NET >/dev/null 2>&1 || docker network create $NET >/dev/null
docker run -d --name fl-age-server --network $NET -v $K/fl-age-server:/workspace/kit $IMG bash /workspace/kit/startup/sub_start.sh --foreground >/dev/null
for n in 1 2 3; do
  docker run -d --name fl-age-site-$n --network $NET -e FL_SITE_CDM=/data/cdm.duckdb \
    -v $K/site-$n:/workspace/kit -v $W/data-$n:/data:ro $IMG bash /workspace/kit/startup/sub_start.sh --foreground >/dev/null
done
for i in $(seq 1 30); do [ "$(docker logs fl-age-server 2>&1 | grep -c 'New client .* joined')" -ge 3 ] && break; sleep 2; done
echo "hospitals joined: $(docker logs fl-age-server 2>&1 | grep -c 'New client .* joined') of 3"
docker ps --format '{{.Names}}  {{.Status}}' | grep fl-age
