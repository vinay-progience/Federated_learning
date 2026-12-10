"""hospital-fl: turn the OMOP drug-outcome study into drug-comparison answers.

Three federated models, all fitted with the same unchanged Newton-Raphson server:
  * "main"         the original study: GI hemorrhage ~ celecoxib + covariates (adjusted average effect).
  * "interaction"  adds celecoxib x effect-modifier terms, so the drug effect may differ for, e.g., prior peptic ulcer
                   ("is celecoxib safer than diclofenac for patients WITH a prior ulcer?").
  * "propensity"   celecoxib ~ covariates: how likely a patient like this was to get celecoxib. Used to check that
                   both drugs were actually given to similar patients (overlap); without overlap we must not compare.

Assumptions (state them with every answer): no unmeasured confounding, correctly specified logistic models,
and positivity (overlap). Estimates are associations under those assumptions, not proof of causation.
"""

import numpy as np
from cohort import FEATURES

TREATMENT = "celecoxib"  # 1 = celecoxib, 0 = diclofenac
T = FEATURES.index(TREATMENT)
EFFECT_MODIFIERS = ("peptic_ulcer", "aspirin", "age_decades")  # pre-specified, not chosen after looking at results
OVERLAP = (0.05, 0.95)  # abstain if the chance of getting celecoxib is outside this range


def columns(model: str) -> tuple[str, ...]:
    """Column names of the design (without the intercept) for each model."""
    if model == "main":
        return FEATURES
    if model == "interaction":
        return FEATURES + tuple(f"{TREATMENT}_x_{m}" for m in EFFECT_MODIFIERS)
    if model == "propensity":
        return tuple(f for f in FEATURES if f != TREATMENT)
    raise ValueError(model)


def design(features: np.ndarray, model: str) -> np.ndarray:
    """Covariate matrix for a model (intercept is added by the Newton-Raphson terms)."""
    if model == "main":
        return features
    if model == "interaction":
        t = features[:, [T]]
        return np.column_stack([features] + [t * features[:, [FEATURES.index(m)]] for m in EFFECT_MODIFIERS])
    if model == "propensity":
        return np.delete(features, T, axis=1)
    raise ValueError(model)


def target(features: np.ndarray, labels: np.ndarray, model: str) -> np.ndarray:
    """What the model predicts: the outcome, or (propensity) which drug was started."""
    return features[:, [T]] if model == "propensity" else labels


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def with_drug(patient: np.ndarray, celecoxib: int, model: str) -> np.ndarray:
    """The patient's design row with the drug set to celecoxib (1) or diclofenac (0); interactions follow."""
    p = patient.astype(float).copy()
    p[T] = celecoxib
    return np.concatenate(([1.0], design(p[None, :], model)[0]))


def risk_difference(theta: np.ndarray, cov: np.ndarray, patient: np.ndarray, model: str = "interaction"):
    """Predicted 1-year GI-bleed risk under each drug, and celecoxib-minus-diclofenac difference with 95% CI (delta method)."""
    th = theta.ravel()
    x1, x0 = with_drug(patient, 1, model), with_drug(patient, 0, model)
    r1, r0 = sigmoid(x1 @ th), sigmoid(x0 @ th)
    grad = r1 * (1 - r1) * x1 - r0 * (1 - r0) * x0
    se = float(np.sqrt(grad @ cov @ grad))
    d = r1 - r0
    return {"risk_celecoxib": r1, "risk_diclofenac": r0, "difference": d, "ci": (d - 1.96 * se, d + 1.96 * se)}


def recommend(theta, cov, ps_theta, patient: np.ndarray, support: dict | None = None) -> dict:
    """Decision rule: abstain outside the data (feature range or drug overlap); name a drug only if the CI excludes 0.

    support: {feature: (low, high)} range the model was trained on, e.g. 1st-99th percentile of age_decades.
    """
    ps = float(sigmoid(np.concatenate(([1.0], design(patient[None, :].astype(float), "propensity")[0])) @ ps_theta.ravel()))
    out = risk_difference(theta, cov, patient) | {"p_celecoxib_given_profile": ps}
    lo, hi = out["ci"]
    outside = [f for f, (a, b) in (support or {}).items() if not a <= patient[FEATURES.index(f)] <= b]
    if outside:
        out["answer"] = f"ABSTAIN: {', '.join(outside)} outside the range the model was trained on"
    elif not OVERLAP[0] <= ps <= OVERLAP[1]:
        out["answer"] = "ABSTAIN: patients like this almost always got one drug, so the data cannot compare them"
    elif hi < 0:
        out["answer"] = "celecoxib had LOWER estimated bleeding risk for this profile"
    elif lo > 0:
        out["answer"] = "diclofenac had LOWER estimated bleeding risk for this profile"
    else:
        out["answer"] = "NO CLEAR DIFFERENCE: the 95% interval includes zero"
    return out
