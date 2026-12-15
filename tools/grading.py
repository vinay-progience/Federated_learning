"""Shared helpers for grading the age-split runs (used by tools/check_private.py and tools/summarize_repeats.py).
SIMULATION ONLY: they pool all hospitals' patients, which a real federation cannot do."""

import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent.parent  # age_split/: client.py, cohort.py, causal.py, dp_report.py
sys.path.insert(0, str(CODE))
from causal import columns, design  # noqa: E402
from client import newton_raphson_terms  # noqa: E402
from cohort import load_cohort  # noqa: E402

from nvflare.recipe.sim_env import WORKSPACE_ROOT  # noqa: E402

MODEL, GROUPS = "interaction", ("young", "middle", "old")
NAMES = ("intercept",) + columns(MODEL)


def weights(name):
    """The final numbers a finished run saved."""
    return np.load(f"{WORKSPACE_ROOT}/{name}/server/simulate_job/models/weights.npy").astype(float).ravel()


def load_sites(root):
    """Each age-group hospital's (design matrix, outcome), read from its own database."""
    sites = [load_cohort(p) for p in sorted(Path(root).glob("site-*.duckdb"))]
    return [design(f, MODEL) for f, _ in sites], [y for _, y in sites]


def exact_fit(x, y):
    """Pooled logistic regression by plain Newton-Raphson (the answer federation is trying to reproduce) and each number's standard error."""
    live = np.r_[True, x.std(axis=0) > 0]
    theta = np.zeros((x.shape[1] + 1, 1))
    for _ in range(100):
        t = newton_raphson_terms(theta, x, y)
        step = np.linalg.solve(t["hessian"][np.ix_(live, live)], t["gradient"][live])
        theta[live] += step
        if np.abs(step).max() < 1e-10:
            break
    h = newton_raphson_terms(theta, x, y)["hessian"]
    se = np.zeros(len(theta))
    se[live] = np.sqrt(np.diag(np.linalg.inv(h[np.ix_(live, live)])))
    return theta.ravel(), se


def predict(theta, x):
    return 1 / (1 + np.exp(-(np.column_stack((np.ones(len(x)), x)) @ theta)))


def to_raw_age(theta, age_center):
    """The hospitals measured age from a public centre c, so their intercept and drug number refer to a 65-year-old.
    Convert back to plain age so every column is comparable: intercept = b0' - b_age*c ; celecoxib = b_cel' - b_cel_x_age*c (slopes unchanged)."""
    t = theta.copy()
    t[NAMES.index("intercept")] -= theta[NAMES.index("age_decades")] * age_center
    t[NAMES.index("celecoxib")] -= theta[NAMES.index("celecoxib_x_age_decades")] * age_center
    return t
