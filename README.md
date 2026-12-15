# Federated_learning

# Age-split private federated study (synthetic data)

One shared logistic-regression model trained across three hospitals, each holding one age group
(young, middle, old), with differential-privacy noise on every hospital's report, early stopping and
averaging of the last rounds. The question is the one from the OMOP drug study: does celecoxib or
diclofenac change the chance of a GI bleed, and does a prior ulcer change that?

Synthetic data only. Not clinical evidence.

## Files

| File | Role |
|---|---|
| `run_private_job.py` | Launcher. Builds the NVIDIA FLARE job and runs it: `--env sim` (one process), `poc` (real processes), `prod` (containers). Prints the report at the end. |
| `early_stop_lr.py` | Server side: combines the hospitals' replies, stops early, averages the last rounds. |
| `private_client.py` | Hospital side: applies the hospital's rules, adds noise, sends back only summary numbers. |
| `dp_report.py` | The privacy maths (noise size, epsilon cost). Used by the hospital and by the report. |
| `results_report.py` | End-of-run report: estimates, standard errors, intervals, validation. |
| `split_by_age.py` | Deals the patients into three hospitals by age. Run once before the job. |
| `gen_planted.py` | Generates the synthetic patients with a known answer. Run once, before `split_by_age.py`. |
| `cohort.py`, `causal.py`, `client.py` | Shared study rules and model design, from the OMOP drug study. |
| `deploy/` | Docker image, container project settings, hospital approval lists and container test scripts. See `deploy/README.md`. |
| `tools/` | Helpers for checking runs: `run_private.sh` (plain + private run, then grading), `repeat_private.sh` (same run with several noise seeds), `check_private.py`, `summarize_repeats.py`, `grading.py`, `leakage_test.py`, `narrate_private.py` (readable log). |
| `runs/` | Saved results of earlier PoC, container, leakage and dropout runs (local only, not on GitHub). |

## Run it

Needs Python 3.12 and NVIDIA FLARE (pinned commit `b5f568f`), plus `numpy`, `duckdb` and `scikit-learn`.
Inside `~/hospital-fl` this is the environment `env/flare-main`:

```bash
source ~/hospital-fl/env/flare-main/bin/activate
cd ~/hospital-fl/age_split
python gen_planted.py                     # 1. make the synthetic patients (about 60,000) -> ~/hospital-fl/data/omop_planted
python split_by_age.py                    # 2. deal them into three hospitals by age   -> ~/hospital-fl/data/omop_age_split
python run_private_job.py --env sim --name age_split_private --noise 3 --num_rounds 12 --stop_below 0.02 --average_last 3
```

Use `--env poc` for real separate processes on this machine, or follow `deploy/README.md` for containers.
The plain (no-noise) baseline is `--noise 0 --num_rounds 30 --stop_below 0.001 --average_last 1`.

Or run everything at once (plain run, private run, grading): `bash tools/run_private.sh`.

Generated data is stored in `~/hospital-fl/data/`, not in this folder (see `.gitignore`).
