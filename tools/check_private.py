"""Grade the two runs (plain = no noise, private = with noise) against: the exact answer if all patients were pooled, and the planted truth
(when the data came from gen_planted.py). Also checks that ONE shared model works for each age group.
SIMULATION ONLY: it pools all hospitals' patients, which a real federation cannot do. Synthetic data; not clinical evidence.
usage: python tools/check_private.py [--data_root ~/hospital-fl/data/omop_age_split]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from grading import GROUPS, NAMES, exact_fit, load_sites, predict, to_raw_age, weights
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--data_root", default=str(Path.home() / "hospital-fl/data/omop_age_split"))
ap.add_argument("--plain", default="age_split_plain")
ap.add_argument("--private", default="age_split_private")
ap.add_argument("--plain_file", help="a weights.npy of the plain run, if it was not run in the simulator")
ap.add_argument("--private_file", help="a weights.npy of the private run, if it was not run in the simulator (PoC, containers)")
ap.add_argument("--age_center", type=float, default=2.5, help="the centre the hospitals measured age from (private_client.py --age_center)")
a = ap.parse_args()
root = Path(a.data_root)
truth_file = root / "truth.json"
truth = json.loads(truth_file.read_text())["bleed"] if truth_file.exists() else {}

xs, ys = load_sites(root)
x, y = np.vstack(xs), np.vstack(ys)
names = NAMES
exact, se = exact_fit(x, y)

def final_numbers(job_name, file):
    """The run's saved numbers: from a weights.npy file you copied out (PoC or containers), else from the simulator workspace."""
    return np.load(file).astype(float).ravel() if file else weights(job_name)


plain = to_raw_age(final_numbers(a.plain, a.plain_file), a.age_center)
private = to_raw_age(final_numbers(a.private, a.private_file), a.age_center)

print(f"{len(y):,} patients in three age-based hospitals\n")
print("1. THE NUMBERS  (error is counted in 'standard errors' = the normal sampling uncertainty of the data; under 1 is excellent, over 2 is visible)")
print(f"  {'term':<28}{'planted':>9}{'exact pooled':>14}{'federated':>11}{'+ privacy':>11}{'privacy error':>15}")
errors = []
for i, n in enumerate(names):
    err = abs(private[i] - exact[i]) / se[i] if se[i] > 0 else 0.0
    errors.append(err)
    t = f"{truth[n]:+9.2f}" if n in truth else f"{'-':>9}"
    print(f"  {n:<28}{t}{exact[i]:>+14.3f}{plain[i]:>+11.3f}{private[i]:>+11.3f}{err:>13.2f} SE")
plain_err = [abs(plain[i] - exact[i]) / se[i] if se[i] > 0 else 0.0 for i in range(len(names))]
print(f"\n  federated, no noise, vs exact pooled: biggest gap {np.abs(plain - exact).max():.4f}; typical error {np.median(plain_err):.2f} SE; "
      f"{sum(e > 2 for e in plain_err)} of {len(plain_err)} terms off by more than 2 SE   (this part comes only from the small public ridge pull and early stopping)")
print(f"  with privacy noise,    vs exact pooled: biggest gap {np.abs(private - exact).max():.4f}; typical error {np.median(errors):.2f} SE; "
      f"{sum(e > 2 for e in errors)} of {len(errors)} terms off by more than 2 SE   (this is the whole cost of privacy plus the ridge)")

print("\n2. DOES ONE SHARED MODEL WORK FOR EACH AGE GROUP?  (AUC: 0.5 = coin flip, 1 = perfect)")
print(f"  {'hospital':<18}{'patients':>9}{'real bleed rate':>17}{'predicted rate':>16}{'AUC no noise':>14}{'AUC + privacy':>15}" + (f"{'AUC best possible':>19}" if truth else ""))
for k, (xk, yk) in enumerate(zip(xs, ys)):
    yv = yk.ravel()
    row = f"  site-{k + 1} ({GROUPS[k]:<6}){len(yv):>9,}{100 * yv.mean():>16.1f}%{100 * predict(private, xk).mean():>15.1f}%"
    row += f"{roc_auc_score(yv, predict(plain, xk)):>14.3f}{roc_auc_score(yv, predict(private, xk)):>15.3f}"
    if truth:
        row += f"{roc_auc_score(yv, predict(np.array([truth.get(n, 0.0) for n in names]), xk)):>19.3f}"
    print(row)
print("  (AUC is judged inside each group, where patients have similar ages, so it is lower than the pooled AUC.)")

if truth:
    print("\n3. HEADLINE: celecoxib vs diclofenac odds ratio (no aspirin, age effect planted as zero). Look at BOTH rows: the ulcer row can be right by luck")
    print(f"  {'':<22}{'no ulcer':>10}{'prior ulcer':>13}")
    for label, th in (("planted truth", np.array([truth.get(n, 0.0) for n in names])), ("exact pooled", exact), ("federated", plain), ("federated + privacy", private)):
        c, u = th[names.index("celecoxib")], th[names.index("celecoxib_x_peptic_ulcer")]
        print(f"  {label:<22}{np.exp(c):>10.2f}{np.exp(c + u):>13.2f}")
