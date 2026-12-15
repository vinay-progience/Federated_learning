"""Start the ONE-model, three-hospital study (young / middle / old patients) with privacy noise on every report, early stopping and
averaging of the last rounds. Three ways to run it (--env):
  sim   NVFlare simulator: everything in one process (what tools/run_private.sh uses).
  poc   NVFlare "proof of concept": a real server, three real hospital processes and an admin, all on this machine, talking over real
        connections. Slower to start; logs go to files (this script prints where, and shows the key lines).
  prod  A real federation (for example the containers in deploy/README.md): needs the admin's startup kit (--kit). The job then ships NO
        hospital code: each hospital runs its own pre-installed copy (--script, --site_code_dir, --site_here).
The server is NVFlare's federated Newton-Raphson logistic regression plus the stop rule and averaging in early_stop_lr.py; the hospital
side is private_client.py.
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE
sys.path[:0] = [str(CODE), str(HERE)]
from causal import columns  # noqa: E402
from early_stop_lr import EarlyStopFedAvgLR  # noqa: E402

from nvflare import FedJob  # noqa: E402
from nvflare.app_common.widgets.metrics_artifact_writer import MetricsArtifactWriter  # noqa: E402
from nvflare.app_common.workflows.lr.np_persistor import LRModelPersistor  # noqa: E402
from nvflare.client.config import ExchangeFormat, TransferType  # noqa: E402
from nvflare.job_config.script_runner import FrameworkType, ScriptRunner  # noqa: E402
from nvflare.recipe import PocEnv, ProdEnv, SimEnv  # noqa: E402
from nvflare.recipe.spec import Recipe  # noqa: E402


class EarlyStopLrRecipe(Recipe):
    """NVFlare's FedAvgLrRecipe, with the server replaced by EarlyStopFedAvgLR."""

    def __init__(self, *, name, min_clients, num_rounds, num_features, train_script, train_args, stop_below, patience, average_last):
        job = FedJob(name=name, min_clients=min_clients)
        persistor_id = job.to_server(LRModelPersistor(n_features=num_features, source_ckpt_file_full_name=None), id="lr_persistor")
        job.to_server(MetricsArtifactWriter(), id="metrics_artifact_writer")
        job.to(EarlyStopFedAvgLR(num_clients=min_clients, damping_factor=0.8, n_features=num_features, num_rounds=num_rounds,
                                 persistor_id=persistor_id, stop_below=stop_below, patience=patience, average_last=average_last), "server")
        # One app per hospital (not to_clients): a shared app would also carry the server's early_stop_lr.py to the hospitals,
        # which marks the whole job "BYOC" and strict hospitals (byoc: none) refuse it.
        for i in range(1, min_clients + 1):
            job.to(ScriptRunner(script=train_script, script_args=train_args, launch_external_process=False, command="python3 -u",
                                framework=FrameworkType.RAW, server_expected_format=ExchangeFormat.RAW,
                                params_transfer_type=TransferType.FULL, memory_gc_rounds=0, cuda_empty_cache=False), f"site-{i}")
        Recipe.__init__(self, job)


def show_poc_logs(env) -> None:
    """In PoC mode the logs are files; print where they are and the lines that tell the story."""
    logs = sorted(Path(env.poc_workspace).rglob("log.txt"))
    print(f"\nPoC logs are under {env.poc_workspace} ({len(logs)} log files). Key lines:")
    shown = 0
    for f in logs:
        for line in f.read_text(errors="replace").splitlines():
            if any(k in line for k in ("[PRIVATE]", "EARLY-STOP", "AVERAGING")) and shown < 300:
                print(f"  {f.parent.name}: {line[line.index('[PRIVATE]'):] if '[PRIVATE]' in line else line.split(' - ', 2)[-1]}")
                shown += 1


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--env", choices=["sim", "poc", "prod"], default="sim")
ap.add_argument("--kit", help="prod only: the admin's startup kit folder")
ap.add_argument("--username", default="admin@nvidia.com", help="poc/prod: admin user name (the PoC default is admin@nvidia.com)")
ap.add_argument("--data_root", default=str(Path.home() / "hospital-fl/data/omop_age_split"), help="folder with site-1..3.duckdb (split_by_age.py)")
ap.add_argument("--cdm", help="each hospital's database; default <data_root>/<site>.duckdb. In prod a hospital's own FL_SITE_CDM overrides it")
ap.add_argument("--script", default=str(HERE / "private_client.py"), help="hospital-side client; an absolute path that exists only on the hospitals ships no code")
ap.add_argument("--site_code_dir", default=str(CODE), help="where the HOSPITAL keeps client.py, cohort.py, causal.py (this folder)")
ap.add_argument("--site_here", default=str(HERE), help="where the HOSPITAL keeps dp_report.py")
ap.add_argument("--name", default="age_split_private", help="job name; its weights end up under /tmp/nvflare/simulation/<name> in sim mode")
ap.add_argument("--num_rounds", type=int, default=30, help="the most rounds allowed")
ap.add_argument("--stop_below", type=float, default=0.001, help="a round is 'quiet' when no number changed by more than this")
ap.add_argument("--patience", type=int, default=3, help="stop after this many quiet rounds in a row")
ap.add_argument("--average_last", type=int, default=3, help="save the average of the last N rounds' numbers (1 = off); free of privacy cost")
ap.add_argument("--noise", type=float, default=3.0, help="noise multiplier; 0 = no privacy (baseline run)")
ap.add_argument("--ridge", type=float, default=3.0)
ap.add_argument("--delta", type=float, default=1e-5)
ap.add_argument("--age_center", type=float, default=2.5)
ap.add_argument("--age_half", type=float, default=3.0)
ap.add_argument("--max_epsilon", type=float, default=0.0)
ap.add_argument("--seed", type=int, default=None)
a = ap.parse_args()
if a.env == "prod" and not a.kit:
    raise SystemExit("--env prod needs --kit <admin startup kit folder>")

cdm = a.cdm or f"{a.data_root}/{{SITE_NAME}}.duckdb"
train_args = (f"--cdm {cdm} --code_dir {a.site_code_dir} --here {a.site_here} --num_rounds {a.num_rounds} --noise {a.noise} "
              f"--ridge {a.ridge} --delta {a.delta} --age_center {a.age_center} --age_half {a.age_half} --max_epsilon {a.max_epsilon}"
              + (f" --seed {a.seed}" if a.seed is not None else ""))
recipe = EarlyStopLrRecipe(name=a.name, min_clients=3, num_rounds=a.num_rounds, num_features=len(columns("interaction")),
                           train_script=a.script, train_args=train_args, stop_below=a.stop_below, patience=a.patience, average_last=a.average_last)
env = {"sim": lambda: SimEnv(num_clients=3, clients=["site-1", "site-2", "site-3"]),
       "poc": lambda: PocEnv(num_clients=3, username=a.username),
       "prod": lambda: ProdEnv(startup_kit_location=a.kit, username=a.username)}[a.env]()
result, status = None, None
try:
    run = recipe.execute(env)
    result = run.get_result(clean_up=a.env == "sim")
    status = run.get_status()
    print("result location =", result)
finally:
    if a.env == "poc":  # leave no server or hospital processes running (they would block the next PoC run's ports); keep the logs
        env.stop(clean_up=False)
        show_poc_logs(env)
if result and status and "COMPLETED" not in str(status):
    # A failed job's download can still hold a weights.npy from its last finished round (seen when a hospital dropped out): it is a
    # partial model and must not be used or reported as a result.
    print(f"\nNO RESULTS REPORT: the job ended as {status}. Any weights.npy in {result} is a PARTIAL model from an unfinished job: do not use it.")
elif result:  # the end-of-run report: final model, standard errors, and the gradient and Hessian the server received (results_report.py)
    from results_report import report  # noqa: E402

    report(result, noise=a.noise, ridge=a.ridge, delta=a.delta, age_center=a.age_center, age_half=a.age_half,
           data_root=a.data_root if a.env in ("sim", "poc") else None)  # section F needs the patients: only where they are on this machine
