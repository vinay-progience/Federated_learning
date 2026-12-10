# Site policy template (for each hospital's IT team)

Copy `authorization.json` to `<your startup kit>/local/authorization.json` before starting the client.
It overrides `authorization.json.default`. Your hospital owns this file; we cannot change it remotely.

What this version does, compared with NVFlare's default:

| Who | Default | This template |
|---|---|---|
| project_admin (the study team) | can do anything on your client | may submit and manage jobs, **cannot** run shell commands, restart your client, or send new code (`byoc: none`) |
| org_admin (your own IT lead) | manage your site | same: can view, stop/restart your client and run shell commands on it |
| lead | can submit jobs and send code | view only |

`byoc: none` means your client only runs code already inside the reviewed Docker image (the reviewed client and model files).
A job that tries to ship different code is refused. To approve a new version, review and install the new image.

Second control: NVFlare only builds classes on the site's `class_allow_list` (in `local/resources.json`). Our model class `the model classes`
is not on NVFlare's default list, so each site must approve it after reviewing `model.py`:
`python approve_class.py <kit>/local/resources.json.default the model classes` (also needed on the server).

Verified in `deploy/dry_run_containers.sh strict` (server and two hospitals as separate containers):
- A job that ships its own code is refused by both hospitals (`BYOC not permitted`).
- A job submitted with `--script /opt/hospital-fl/client.py` ships no code (0 `.py` files in the job) and completes,
  running each hospital's own reviewed copy of `client.py` and `model.py`.
- The list in `approved_classes.txt` is what FedAvg needed. FedProx may need more classes: test it before relying on it.

Hospitals must keep `client.py` and `model.py` at the same version as the server's `model.py`; the job only names them.

Optional: NVFlare also reads `local/privacy.json` (see `privacy.json.sample` in your kit) to add result filters.
Our differential privacy already runs inside `client.py`, so no extra filter is required.
