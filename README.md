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

## Run it

Needs Python 3.12 and NVIDIA FLARE (pinned commit `b5f568f`), plus `numpy`, `duckdb` and `scikit-learn`.

```bash
python gen_planted.py                     # 1. make the synthetic patients (about 60,000) -> ~/.cache/hospital-fl/omop_planted
python split_by_age.py                    # 2. deal them into three hospitals by age   -> ~/.cache/hospital-fl/omop_age_split
python run_private_job.py --env sim --name age_split_private --noise 3 --num_rounds 12 --stop_below 0.02 --average_last 3
```

Use `--env poc` for real separate processes on this machine, or follow `deploy/README.md` for containers.
The plain (no-noise) baseline is `--noise 0 --num_rounds 30 --stop_below 0.001 --average_last 1`.

Generated data and run outputs are not stored in this folder (see `.gitignore`).
