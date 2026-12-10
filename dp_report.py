"""The privacy step, kept separate so it can be tested alone (python dp_report.py runs the self-check).

What a hospital sends each round is two things computed from its patients: a gradient (how wrong the server's numbers are) and a
Hessian (how sure the hospital is). Before sending, we hide each patient's influence in them:
  1. SENSITIVITY: the most ONE patient can change what we send. We bound it from public facts (age is clipped to a public range, every
     other input is 0/1, and a prediction error is at most 1), never from the hospital's own data.
  2. NOISE: random Gaussian noise, scaled to that sensitivity, is added to every number. noise_multiplier is the dial: bigger = more
     privacy, less accuracy.
  3. REPAIR (free, it only reuses the noisy numbers): symmetrise the Hessian and remove negative curvature so the server can use it.
  4. RIDGE (public, adds no privacy cost): a small pull toward 0 on every coefficient except the intercept, so that rare inputs
     cannot be thrown around by noise.
Privacy cost is counted per hospital with zCDP: each noisy release costs rho = 1 / (2 * noise_multiplier^2); after T releases
epsilon = rho_total + 2 * sqrt(rho_total * ln(1/delta)).
Privacy unit: one patient (every patient is in exactly one hospital here). Adjacent data: one patient added or removed.
"""

import math

import numpy as np


def privacy_spent(releases: int, noise_multiplier: float, delta: float) -> float:
    """Epsilon (at this delta) after `releases` noisy reports from one hospital; infinity when there is no noise."""
    if noise_multiplier <= 0:
        return math.inf
    rho = releases / (2.0 * noise_multiplier**2)
    return rho + 2.0 * math.sqrt(rho * math.log(1.0 / delta))


def sensitivity(n_binary: int, n_age_columns: int, age_max: float) -> float:
    """Most that adding or removing ONE patient can change (gradient, Hessian) together, as one combined length (L2).

    One patient's input row x has length at most C, where C^2 = 1 (intercept) + n_age_columns * age_max^2 + n_binary.
    Gradient change = x * (y - p), at most C because |y - p| <= 1.
    Hessian change = p(1 - p) * x x^T, at most C^2 / 4 because p(1 - p) <= 1/4.
    """
    c2 = 1.0 + n_age_columns * age_max**2 + n_binary
    return math.sqrt(c2 + (0.25 * c2) ** 2)


def private_report(terms: dict, theta: np.ndarray, ridge: float, noise_multiplier: float, sens: float, rng) -> tuple[dict, float]:
    """Turn a hospital's exact (gradient, hessian) into the report it is allowed to send. Returns (report, noise size per number)."""
    gradient, hessian = terms["gradient"], terms["hessian"]
    noise_size = noise_multiplier * sens
    if noise_size > 0:
        gradient = gradient + rng.normal(0.0, noise_size, gradient.shape)
        z = rng.normal(0.0, noise_size, hessian.shape)
        hessian = hessian + (z + z.T) / 2.0  # symmetric again
        values, vectors = np.linalg.eigh(hessian)
        hessian = (vectors * np.clip(values, 0.0, None)) @ vectors.T  # no negative curvature
    pull = np.full(len(gradient), float(ridge))
    pull[0] = 0.0  # never pull the intercept
    gradient = gradient - pull[:, None] * theta
    hessian = hessian + np.diag(pull)
    return {"gradient": gradient, "hessian": hessian}, noise_size


if __name__ == "__main__":  # self-check: python dp_report.py
    rng = np.random.default_rng(0)
    x = np.column_stack((np.ones(500), rng.integers(0, 2, (500, 3))))
    y = rng.integers(0, 2, 500).astype(float)
    theta = np.zeros(4)
    p = 1 / (1 + np.exp(-x @ theta))
    exact = {"gradient": (x.T @ (y - p))[:, None], "hessian": (x * (p * (1 - p))[:, None]).T @ x}
    theta = theta[:, None]

    same, size = private_report(exact, theta, ridge=0.0, noise_multiplier=0.0, sens=5.0, rng=rng)
    assert size == 0 and np.allclose(same["gradient"], exact["gradient"]) and np.allclose(same["hessian"], exact["hessian"]), "no noise must change nothing"

    noisy, size = private_report(exact, theta, ridge=10.0, noise_multiplier=3.0, sens=5.0, rng=rng)
    assert size == 15.0
    assert np.allclose(noisy["hessian"], noisy["hessian"].T), "Hessian must stay symmetric"
    assert np.linalg.eigvalsh(noisy["hessian"][1:, 1:]).min() >= 10.0 - 1e-9, "ridge must keep every non-intercept direction solvable"
    assert not np.allclose(noisy["gradient"], exact["gradient"]), "noise must change the gradient"

    spent = [privacy_spent(t, 3.0, 1e-5) for t in (1, 5, 12)]
    assert spent[0] < spent[1] < spent[2], "more releases must cost more privacy"
    assert privacy_spent(12, 6.0, 1e-5) < privacy_spent(12, 3.0, 1e-5), "more noise must cost less privacy"
    assert math.isinf(privacy_spent(12, 0.0, 1e-5))
    assert abs(sensitivity(0, 0, 0.0) - math.sqrt(1 + 0.0625)) < 1e-12  # C^2 = 1 -> sqrt(1 + (1/4)^2)
    print("dp_report self-check passed. Example: 12 rounds, noise 3 ->", f"epsilon {privacy_spent(12, 3.0, 1e-5):.2f} at delta 1e-5")
