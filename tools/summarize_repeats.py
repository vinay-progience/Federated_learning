"""Summarise several private runs of the same study that differ only in their random noise.
For every number we ask: across the runs, is the error RANDOM (changes sign and size from run to run, so it is noise) or BUILT IN (the same
direction every time, so something other than noise, such as the ridge pull or the early stop, is pushing it)?
Errors are in standard errors (SE) against the exact pooled answer. SIMULATION ONLY; synthetic data; not clinical evidence.
usage: python tools/summarize_repeats.py --names age_split_private_s1 age_split_private_s2 ...      (simulator runs)
       python tools/summarize_repeats.py --files run1/weights.npy run2/weights.npy ...         (PoC or container runs)
"""

import argparse
import json
from pathlib import Path

import numpy as np
from grading import NAMES, exact_fit, load_sites, to_raw_age, weights

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--data_root", default=str(Path.home() / "hospital-fl/data/omop_age_split"))
src = ap.add_mutually_exclusive_group(required=True)
src.add_argument("--names", nargs="+", help="job names of simulator runs (weights read from the simulator workspace)")
src.add_argument("--files", nargs="+", help="weights.npy files copied out of PoC or container runs")
ap.add_argument("--age_center", type=float, default=2.5)
a = ap.parse_args()
root = Path(a.data_root)
truth = json.loads((root / "truth.json").read_text())["bleed"] if (root / "truth.json").exists() else {}

xs, ys = load_sites(root)
exact, se = exact_fit(np.vstack(xs), np.vstack(ys))
labels = a.names or [Path(f).parent.name for f in a.files]
raw = [weights(n) for n in a.names] if a.names else [np.load(f).astype(float).ravel() for f in a.files]
runs = np.array([to_raw_age(w, a.age_center) for w in raw])  # runs x terms
n_runs = len(runs)
if n_runs < 2:
    raise SystemExit("need at least 2 runs: one run cannot tell built-in error from random noise")
live = se > 0
err = np.where(live, (runs - exact) / np.where(live, se, 1.0), 0.0)  # signed error in SE, runs x terms

print(f"{n_runs} private runs, same hospitals and settings, different random noise\n")
print("1. EACH RUN  (typical = middle error over the 16 terms, in SE; 'over 2 SE' = how many terms are visibly off)")
for name, e in zip(labels, err):
    print(f"  {name:<26} typical {np.median(np.abs(e[live])):.2f} SE | {int((np.abs(e) > 2).sum()):>2} of {int(live.sum())} terms over 2 SE | largest {np.abs(e).max():.1f} SE")

print("\n2. EACH NUMBER  (error = private - exact pooled, in SE; + means too high)")
print(f"  {'term':<28}{'exact':>8}{'average run':>13}{'mean error':>12}{'spread':>9}   verdict")
built_in = 0
for i, n in enumerate(NAMES):
    if not live[i]:
        continue
    mean, spread = err[:, i].mean(), err[:, i].std(ddof=1) if n_runs > 1 else 0.0
    systematic = abs(mean) > 1.0 and abs(mean) > 2 * spread / np.sqrt(n_runs)
    built_in += systematic
    verdict = "BUILT IN: same direction every run" if systematic else ("random noise" if spread > 1.0 else "fine")
    print(f"  {n:<28}{exact[i]:>+8.3f}{runs[:, i].mean():>+13.3f}{mean:>+11.2f}{spread:>9.2f}   {verdict}")

print(f"\n3. HEADLINE: celecoxib vs diclofenac odds ratio (no aspirin, age effect planted as zero)")
c, u = NAMES.index("celecoxib"), NAMES.index("celecoxib_x_peptic_ulcer")
row = lambda f: (np.exp(f(c)), np.exp(f(c) + f(u)))
print(f"  {'':<22}{'no ulcer':>10}{'prior ulcer':>13}")
if truth:
    t = row(lambda i: truth.get(NAMES[i], 0.0))
    print(f"  {'planted truth':<22}{t[0]:>10.2f}{t[1]:>13.2f}")
ex = row(lambda i: exact[i])
print(f"  {'exact pooled':<22}{ex[0]:>10.2f}{ex[1]:>13.2f}")
vals = np.array([row(lambda i, r=r: r[i]) for r in runs])
print(f"  {'private runs (range)':<22}{vals[:, 0].min():>5.2f}-{vals[:, 0].max():<4.2f}{vals[:, 1].min():>8.2f}-{vals[:, 1].max():<4.2f}")

print(f"\nREADING IT: {built_in} number(s) are off in the same direction in every run (built in, so more noise handling will not fix them);")
print("the rest vary from run to run (noise). Do NOT average these runs and publish the result as if it were free: on real patients every extra run")
print("spends more privacy, so the total cost of N runs is far above the cost of one.")
