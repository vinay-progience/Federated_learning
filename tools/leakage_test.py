"""What happens to the age-split model if there is DATA LEAKAGE: information that would not be known at the moment of prediction gets into
the training data (conceptual guide, section 4, "Feature engineering and leakage").

The leaked field here is "had a stomach scope (endoscopy) in the year AFTER the drug was started". Bleeds are usually found by a scope, so this
field is strongly tied to the outcome, but it lies in the future: when a doctor chooses between the drugs, nobody knows it yet.
It is added as a 17th input. Scenarios:
  A  no leak (the real model)                     B  strong leak at all hospitals (85% of bleeders, 5% of others have the scope)
  C  weak leak at all hospitals (30% vs 10%)      D  strong leak at ONE hospital only (its extract wrongly includes the field; the others do not)
  E  test patients reused for training (contamination), at full size and with only 200 patients per hospital
Each hospital's patients are split 70% training / 30% held-out test, by patient. Every model is fitted exactly as the federation fits it: the
hospital reports from private_client.py's code (centred, capped age; public ridge; optional noise via dp_report.private_report) and NVFlare's
server step (average of the reports, then 0.8 x solve(H + I, g)). NVFlare itself is not started: the arithmetic is the same.
"At real prediction time" means the leaked field is unknown (set to 0 for everyone), which is how the model would be used.
SIMULATION ONLY; synthetic planted-truth data; not clinical evidence.
usage: python tools/leakage_test.py [--data_root ~/hospital-fl/data/omop_age_split] [--seed 0]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from grading import NAMES, to_raw_age
from sklearn.metrics import roc_auc_score

from causal import design  # (tools/grading.py put omop_drug_outcome on the path)
from client import newton_raphson_terms
from cohort import FEATURES, load_cohort
from dp_report import private_report, privacy_spent, sensitivity

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data_root", default=str(Path.home() / "hospital-fl/data/omop_age_split"))
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
root = Path(a.data_root)
truth = json.loads((root / "truth.json").read_text())["bleed"]
AGE_CENTER, AGE_HALF, RIDGE, NOISE, PRIVATE_ROUNDS = 2.5, 3.0, 3.0, 3.0, 12
AGE = FEATURES.index("age_decades")
rng = np.random.default_rng(a.seed)
GROUPS = ("young", "middle", "old")
C, U = NAMES.index("celecoxib"), NAMES.index("celecoxib_x_peptic_ulcer")

# ---- data: each hospital's design matrix, with age centred and capped exactly as private_client.py does, split 70/30 by patient
sites = []
for p in sorted(root.glob("site-*.duckdb")):
    f, y = load_cohort(p)
    f[:, AGE] = np.clip(f[:, AGE] - AGE_CENTER, -AGE_HALF, AGE_HALF)
    x = design(f, "interaction")
    test = rng.random(len(y)) < 0.3
    sites.append({"x": x, "y": y, "test": test})


def leak_column(y, p_bleed, p_other):
    """The future field: 1 (scope in the following year) with chance p_bleed for patients who bled, p_other for the rest."""
    return (rng.random(len(y)) < np.where(y.ravel() == 1, p_bleed, p_other)).astype(float)[:, None]


def fed_fit(parts, noise=0.0, rounds=30, average_last=1):
    """The federation's arithmetic. parts = [(x, y) per hospital]. Returns the 1 + d numbers (age still centred)."""
    d = parts[0][0].shape[1]
    sens = sensitivity(d - 2, 2, AGE_HALF)  # two age columns (age, drug x age), every other column 0/1 (the leak column too)
    theta, history = np.zeros((d + 1, 1)), []
    for _ in range(rounds):
        reports = [private_report(newton_raphson_terms(theta, x, y), theta, RIDGE, noise, sens, rng)[0] for x, y in parts]
        g = np.mean([r["gradient"] for r in reports], axis=0)
        h = np.mean([r["hessian"] for r in reports], axis=0)
        theta = theta + 0.8 * np.linalg.solve(h + np.eye(d + 1), g)
        history.append(theta.copy())
    return np.mean(history[-average_last:], axis=0).ravel()


def prob(theta, x):
    return 1 / (1 + np.exp(-(np.column_stack((np.ones(len(x)), x)) @ theta)))


def evaluate(theta, xs_test, ys_test, leak_known):
    """AUC on the held-out patients: with the leaked field as it sits in the test data, and at real prediction time (field unknown = 0)."""
    x, y = np.vstack(xs_test), np.vstack(ys_test).ravel()
    seen = roc_auc_score(y, prob(theta, x))
    x0 = x.copy()
    if leak_known:
        x0[:, -1] = 0.0
    return seen, roc_auc_score(y, prob(theta, x0)), float(prob(theta, x0).mean()), float(y.mean())


def odds(theta):
    t = to_raw_age(theta[: len(NAMES)], AGE_CENTER)
    return np.exp(t[C]), np.exp(t[C] + t[U])


def drift_from_truth(theta):
    """Average distance of the 16 shared numbers from the planted truth (log-odds units)."""
    t = to_raw_age(theta[: len(NAMES)], AGE_CENTER)
    return float(np.mean([abs(t[i] - truth.get(n, 0.0)) for i, n in enumerate(NAMES)]))


def build(p_bleed=None, p_other=None, only_site=None):
    """Per-hospital (train x, train y, test x, test y) for a scenario; the leak column is added when p_bleed is given."""
    out = []
    for k, s in enumerate(sites):
        x = s["x"]
        if p_bleed is not None:
            col = leak_column(s["y"], p_bleed, p_other) if (only_site is None or k == only_site) else np.zeros((len(s["y"]), 1))
            x = np.hstack([x, col])
        tr, te = ~s["test"], s["test"]
        out.append((x[tr], s["y"][tr], x[te], s["y"][te]))
    return out


SCEN = {"A  no leak (real model)": {}, "B  strong leak, all hospitals": dict(p_bleed=0.85, p_other=0.05),
        "C  weak leak, all hospitals": dict(p_bleed=0.30, p_other=0.10), "D  strong leak, hospital 3 only": dict(p_bleed=0.85, p_other=0.05, only_site=2)}
truth_or = (np.exp(truth["celecoxib"]), np.exp(truth["celecoxib"] + truth["celecoxib_x_peptic_ulcer"]))
n_all = sum(len(s["y"]) for s in sites)
print(f"{n_all:,} patients in three age-based hospitals; 70% used for training, 30% held out for testing\n")

print("1. WHAT A LEAK DOES TO THE SHARED MODEL  (no privacy noise; AUC: 0.5 = coin flip, 1 = perfect)")
print(f"  {'scenario':<34}{'AUC as tested':>14}{'AUC in real use':>16}{'risk in real use':>17}{'OR no ulcer':>12}{'OR prior ulcer':>15}{'leak OR':>9}{'drift':>7}")
print(f"  {'planted truth':<34}{'':>14}{'':>16}{'':>17}{truth_or[0]:>12.2f}{truth_or[1]:>15.2f}{'':>9}{0.0:>7.2f}")
fits = {}
for name, kw in SCEN.items():
    parts = build(**kw)
    th = fed_fit([(p[0], p[1]) for p in parts])
    fits[name] = (th, parts, kw)
    seen, real, pred, obs = evaluate(th, [p[2] for p in parts], [p[3] for p in parts], bool(kw))
    o = odds(th)
    leak_or = f"{np.exp(th[-1]):>9.1f}" if kw else f"{'-':>9}"
    risk = f"{100 * pred:.1f}% vs {100 * obs:.1f}%"
    print(f"  {name:<34}{seen:>14.3f}{real:>16.3f}{risk:>17}{o[0]:>12.2f}{o[1]:>15.2f}{leak_or}{drift_from_truth(th):>7.2f}")
print("  'AUC as tested' = what the developers would see, because the test patients carry the leaked field too.")
print("  'AUC in real use' = the same model when the future field is unknown (0), as it is when a doctor chooses a drug.")
print("  'risk in real use' = average predicted bleed risk in real use vs the real bleed rate of the test patients (the two should match).")
print("  'drift' = average distance of the 16 shared numbers from the planted truth (log-odds); the drug odds ratios are the study's answer.")

print("\n2. A LEAK AT ONE HOSPITAL SPREADS TO ALL OF THEM  (scenario D; real use = leaked field unknown)")
th, parts, _ = fits["D  strong leak, hospital 3 only"]
th_a, parts_a, _ = fits["A  no leak (real model)"]
print(f"  {'hospital':<18}{'real bleed rate':>16}{'predicted, no leak':>20}{'predicted, leak at hosp. 3':>28}{'AUC no leak':>13}{'AUC leak':>10}")
for k, (p, pa) in enumerate(zip(parts, parts_a)):
    x0 = p[2].copy()
    x0[:, -1] = 0.0
    y = p[3].ravel()
    print(f"  site-{k + 1} ({GROUPS[k]:<6}){100 * y.mean():>15.1f}%{100 * prob(th_a, pa[2]).mean():>19.1f}%{100 * prob(th, x0).mean():>27.1f}%"
          f"{roc_auc_score(y, prob(th_a, pa[2])):>13.3f}{roc_auc_score(y, prob(th, x0)):>10.3f}")
print("  The shared numbers are fitted to hospital 3's leaked field, so every hospital's predictions change, not only hospital 3's.")

print(f"\n3. DOES PRIVACY NOISE HIDE OR FIX A LEAK?  (noise multiplier {NOISE}, {PRIVATE_ROUNDS} rounds, average of last 3; epsilon "
      f"{privacy_spent(PRIVATE_ROUNDS, NOISE, 1e-5):.2f} per hospital; ONE noisy run each, so its odds ratios also move by chance)")
print(f"  {'scenario':<34}{'AUC as tested':>14}{'AUC in real use':>17}{'OR no ulcer':>13}{'OR prior ulcer':>16}{'leak OR':>9}")
for name in ("A  no leak (real model)", "B  strong leak, all hospitals"):
    _, parts, kw = fits[name]
    th = fed_fit([(p[0], p[1]) for p in parts], noise=NOISE, rounds=PRIVATE_ROUNDS, average_last=3)
    seen, real, _, _ = evaluate(th, [p[2] for p in parts], [p[3] for p in parts], bool(kw))
    o = odds(th)
    leak_or = f"{np.exp(th[-1]):>9.1f}" if kw else f"{'-':>9}"
    print(f"  {name:<34}{seen:>14.3f}{real:>17.3f}{o[0]:>13.2f}{o[1]:>16.2f}{leak_or}")
print("  Noise protects patients; it does not detect or remove a leaked field. The leak's signal is far larger than the noise.")

print("\n4. TEST PATIENTS REUSED FOR TRAINING (contamination)  (no leak field; AUC on the patients named)")
print(f"  {'training size per hospital':<30}{'AUC on training patients':>26}{'AUC on unseen patients':>24}{'optimism':>10}")
for size in (None, 200):
    parts = build()
    trains = []
    for x_tr, y_tr, _, _ in parts:
        idx = np.arange(len(y_tr)) if size is None else rng.choice(len(y_tr), size, replace=False)
        trains.append((x_tr[idx], y_tr[idx]))
    th = fed_fit(trains)
    auc_tr = roc_auc_score(np.vstack([t[1] for t in trains]).ravel(), prob(th, np.vstack([t[0] for t in trains])))
    auc_te = roc_auc_score(np.vstack([p[3] for p in parts]).ravel(), prob(th, np.vstack([p[2] for p in parts])))
    label = f"{len(trains[0][1]):,} (all)" if size is None else f"{size}"
    print(f"  {label:<30}{auc_tr:>26.3f}{auc_te:>24.3f}{auc_tr - auc_te:>+10.3f}")
print("  Scoring a model on patients it was trained on makes it look better than it is; the gap grows as the data shrinks.")
