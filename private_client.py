"""Hospital side of the one-model, privacy-protected study. Each round the hospital (1) receives the server's current numbers,
(2) tests them on ITS OWN patients, (3) hides every patient's influence with noise (dp_report.py), (4) sends only that noisy report.
No patient record ever leaves, and no local training happens (so there is no client drift, however different the hospitals are).
The log lines starting with [PRIVATE] are the ones tools/narrate_private.py shows.
"""

import argparse
import math
import os
import sys

import numpy as np

import nvflare.client as flare
from nvflare.app_common.abstract.fl_model import FLModel, ParamsType
from nvflare.app_common.np.constants import NPConstants

AGE_GROUP = {"site-1": "young", "site-2": "middle", "site-3": "old"}
MODEL = "interaction"  # the ONE model: bleed ~ drug + history + drug x (ulcer, aspirin, age); see causal.py


def say(text: str) -> None:
    print(f"[PRIVATE] {text}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cdm", required=True, help="this hospital's OMOP database (a DuckDB file)")
    p.add_argument("--code_dir", required=True, help="this folder: cohort rules and model design (client.py, cohort.py, causal.py)")
    p.add_argument("--here", required=True, help="this folder (dp_report.py)")
    p.add_argument("--num_rounds", type=int, required=True)
    p.add_argument("--noise", type=float, default=2.0, help="noise multiplier; 0 = no privacy (baseline)")
    p.add_argument("--ridge", type=float, default=3.0, help="small public pull toward 0 on every coefficient but the intercept")
    p.add_argument("--delta", type=float, default=1e-5)
    p.add_argument("--age_center", type=float, default=2.5, help="public age (in decades over 40) that age is measured from; 2.5 = 65 years")
    p.add_argument("--age_half", type=float, default=3.0, help="public cap: age is clipped to centre +/- this many decades (65 +/- 30 years)")
    p.add_argument("--max_epsilon", type=float, default=0.0, help="refuse to start if the planned privacy cost is above this (0 = no limit)")
    p.add_argument("--seed", type=int, default=None, help="fix the noise for a repeatable demo; leave unset for real use")
    args = p.parse_args()
    sys.path[:0] = [args.code_dir, args.here]
    from causal import design, target
    from client import newton_raphson_terms
    from cohort import FEATURES, load_cohort
    from dp_report import private_report, privacy_spent, sensitivity

    flare.init()
    site = flare.get_site_name()
    group = AGE_GROUP.get(site, "?")
    features, labels = load_cohort(os.environ.get("FL_SITE_CDM") or args.cdm)
    age_col = FEATURES.index("age_decades")
    years = 40 + 10 * features[:, age_col]
    # Hospital-local rules (set in the hospital's own environment, so the job cannot weaken them): FL_MIN_NOISE = lowest allowed noise
    # multiplier, FL_MAX_EPSILON = highest allowed privacy cost. When FL_MIN_NOISE is set the job's --seed is ignored (it would let the
    # submitter recompute and subtract the noise).
    def local(name):  # unset, empty or NaN = no rule (text that is not a number crashes, which is the safe outcome)
        v = os.environ.get(name, "").strip()
        return float(v) if v and float(v) > 0 else 0.0  # NaN fails "> 0", so it counts as no rule too (float("nan") > 0 is False)
    min_noise, local_eps = local("FL_MIN_NOISE"), local("FL_MAX_EPSILON")
    max_eps = min([e for e in (local_eps, args.max_epsilon) if e > 0], default=0.0)  # the stricter of hospital and job
    if min_noise or local_eps:  # any hospital-local rule: the job may not pick the seed or the delta (both would let it undo the rule)
        args.seed, args.delta = None, 1e-5

    def refuse(reason):  # NVFlare drops a script's exit message, so the reason is logged first; nothing about the patients is logged before this
        say(f"REFUSED {reason}")
        raise SystemExit(reason)

    # All refusals happen BEFORE anything about the patients is logged (a refused job must leak nothing).
    planned = privacy_spent(args.num_rounds, args.noise, args.delta)
    if args.noise < min_noise:
        refuse(f"{site}: this hospital requires noise multiplier >= {min_noise}, the job asked for {args.noise}")
    if max_eps and args.noise <= 0:
        refuse(f"{site}: a privacy limit (epsilon {max_eps}) is set, so a no-noise run is refused")
    if max_eps and planned > max_eps:
        refuse(f"{site}: planned epsilon {planned:.2f} is above the allowed {max_eps}; use more noise or fewer rounds")
    # Exact statistics (ages, bleed counts, gradient size) are printed only in the no-noise baseline: the job log can be fetched by the study team.
    if args.noise > 0:
        say(f"START {site} ({group} patients)")
    else:
        say(f"START {site} ({group} patients): {len(labels):,} patients, ages {years.min():.0f}-{years.max():.0f} (average {years.mean():.0f}), "
            f"{int(labels.sum()):,} GI bleeds ({100 * labels.mean():.1f}%)")
    # Centre age on a public value and cap it: a smaller age range means one patient can change a report less, so less noise is needed.
    # (age_decades then means "decades away from age 65"; its slope is unchanged, the intercept and the drug's own number now refer to a 65-year-old.)
    features[:, age_col] = np.clip(features[:, age_col] - args.age_center, -args.age_half, args.age_half)
    x, y = design(features, MODEL), target(features, labels, MODEL)

    n_age_columns = 2  # age_decades and celecoxib x age_decades; every other column is 0/1
    sens = sensitivity(x.shape[1] - n_age_columns, n_age_columns, args.age_half)
    if args.noise > 0:
        say(f"PLAN {site}: noise multiplier {args.noise}; one patient can change a report by at most {sens:.1f}, so each number gets noise of size "
            f"{args.noise * sens:.1f}. Worst-case privacy cost if all {args.num_rounds} rounds are used: epsilon = {planned:.2f} (delta {args.delta}); "
            f"training stops earlier if the numbers settle, which costs less. Smaller epsilon = stronger privacy")
    else:
        say(f"PLAN {site}: NO NOISE (baseline). The reports are exact, so there is no privacy protection beyond not sharing records.")
    # one independent noise stream per (run seed, hospital): [seed, hospital] never repeats across runs (seed + hospital number did)
    rng = np.random.default_rng(None if args.seed is None else [args.seed, int(site.split("-")[-1])])

    rounds = 0
    while flare.is_running():
        theta = flare.receive().params[NPConstants.NUMPY_KEY]
        rounds += 1
        if max_eps and privacy_spent(rounds, args.noise, args.delta) > max_eps:  # the server asked for more rounds than were planned
            refuse(f"{site}: round {rounds} would pass the allowed epsilon {max_eps}")
        exact = newton_raphson_terms(theta, x, y)
        report, noise_size = private_report(exact, theta, args.ridge, args.noise, sens, rng)
        if args.noise > 0:
            spent = privacy_spent(rounds, args.noise, args.delta)
            say(f"{site} ({group}) round {rounds}: tested the server's numbers on my patients | "
                f"noise added to every number: {noise_size:,.1f} | privacy used so far: epsilon {spent:.2f}")
        else:
            say(f"{site} ({group}) round {rounds}: tested the server's numbers on my {len(y):,} patients | true gradient size {np.linalg.norm(exact['gradient']):,.1f} | no noise added")
        flare.send(FLModel(params=report, params_type=ParamsType.FULL))
    if args.noise > 0 and not math.isinf(planned):
        say(f"FINISHED {site}: total privacy cost epsilon = {privacy_spent(rounds, args.noise, args.delta):.2f} over {rounds} rounds")


if __name__ == "__main__":
    main()
