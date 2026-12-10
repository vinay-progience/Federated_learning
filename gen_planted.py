"""Planted-truth data: three hospitals of SYNTHETIC OMOP patients whose true effects WE choose, so the study can be scored.
Real or SynPUF data has no known right answer. Here the bleed chance and the drug choice follow the formulas in TRUTH below, so after
training we can ask: did the federated model recover the numbers we planted? (planted_check.py does the scoring.)

What is built: for each site a DuckDB file with the OMOP tables cohort.py reads (person, observation_period, drug_exposure,
condition_occurrence, concept_ancestor), plus truth.json (the planted numbers and site sizes) in the data folder.
Deliberate mess so the cohort rules get exercised: brand-level child concepts that must roll up to ingredients, 10% of patients
with too little follow-up, 5% with a GI bleed before the first drug, and 30% with a later second exposure (must not become the index).
Sites differ: site-2 is older, site-3 younger, and prior ulcer is commoner at site-1 (so the hospitals are not copies of each other).

usage:  python gen_planted.py [--patients 60000] [--out ~/.cache/hospital-fl/omop_planted] [--seed 0]
then:   OMOP_DATA_ROOT=~/.cache/hospital-fl/omop_planted bash run_drug_comparison.sh && python planted_check.py
"""

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from cohort import CELECOXIB, CONDITIONS, DICLOFENAC, DRUGS, FEATURES, GI_HEMORRHAGE

OUT = Path.home() / ".cache" / "hospital-fl" / "omop_planted"
SITES = {  # share of patients, age shift (decades), prior-ulcer prevalence
    "site-1": (0.50, 0.0, 0.09),
    "site-2": (0.30, +0.5, 0.05),
    "site-3": (0.20, -0.4, 0.04),
}
PREVALENCE = {"esophagitis": 0.10, "angiodysplasia_of_stomach": 0.02, "diverticular_disease": 0.15, "ulcerative_colitis": 0.03,
              "polyp_of_colon": 0.05, "aspirin": 0.30, "ibuprofen": 0.25, "naproxen": 0.15}
# --- the planted truth (log-odds points) ---
BLEED = {  # chance of a GI bleed within a year; the last three are the drug x trait terms
    "intercept": -3.6, "age_decades": 0.30, "male": 0.20, "celecoxib": -0.40, "peptic_ulcer": 0.80, "esophagitis": 0.40,
    "angiodysplasia_of_stomach": 1.00, "diverticular_disease": 0.50, "ulcerative_colitis": 0.30, "polyp_of_colon": 0.0,
    "aspirin": 0.50, "ibuprofen": 0.20, "naproxen": 0.30,
    "celecoxib_x_peptic_ulcer": 1.00, "celecoxib_x_aspirin": -0.30, "celecoxib_x_age_decades": 0.0,  # age term is deliberately NULL
}
PROPENSITY = {  # who is given celecoxib instead of diclofenac (doctors steer it: confounding)
    "intercept": -1.6, "age_decades": 0.25, "male": -0.10, "peptic_ulcer": 0.90, "esophagitis": 0.40, "angiodysplasia_of_stomach": 0.60,
    "diverticular_disease": 0.0, "ulcerative_colitis": 0.20, "polyp_of_colon": 0.0, "aspirin": 0.40, "ibuprofen": 0.0, "naproxen": -0.20,
}
CHILD = 9_000_000  # child concept = CHILD + parent id, e.g. a brand/dose of the ingredient


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def make_site(n: int, age_shift: float, ulcer_rate: float, rng, first_id: int):
    """Draw one hospital's patients (covariates, drug choice, outcome) from the planted formulas."""
    age_dec = np.clip(rng.normal(2.3 + age_shift, 0.9, n), 0.5, 5.0).round(1)  # age 45-90, in tenths of a decade -> whole years below
    age_dec = np.round(age_dec * 10) / 10
    x = {"age_decades": age_dec, "male": (rng.random(n) < 0.45).astype(float)}
    x["peptic_ulcer"] = (rng.random(n) < ulcer_rate + 0.03 * (age_dec > 3)).astype(float)
    for name, p in PREVALENCE.items():
        x[name] = (rng.random(n) < p).astype(float)
    z = sum(PROPENSITY[k] * x[k] for k in PROPENSITY if k != "intercept") + PROPENSITY["intercept"]
    x["celecoxib"] = (rng.random(n) < sigmoid(z)).astype(float)
    z = BLEED["intercept"] + sum(BLEED[k] * x[k] for k in FEATURES)
    z += sum(BLEED[f"celecoxib_x_{m}"] * x["celecoxib"] * x[m] for m in ("peptic_ulcer", "aspirin", "age_decades"))
    x["outcome"] = (rng.random(n) < sigmoid(z)).astype(float)
    x["true_risk"] = sigmoid(z)
    x["person_id"] = first_id + np.arange(n)
    return pd.DataFrame(x)


def omop_tables(d: pd.DataFrame, rng) -> dict[str, pd.DataFrame]:
    """Turn the drawn patients into OMOP rows, adding the mess described above."""
    n = len(d)
    index = pd.Timestamp("2014-01-01") + pd.to_timedelta(rng.integers(0, 1460, n), unit="D")
    age = np.round(40 + 10 * d["age_decades"].to_numpy()).astype(int)
    person = pd.DataFrame({"person_id": d["person_id"], "year_of_birth": index.year - age, "gender_concept_id": np.where(d["male"] == 1, 8507, 8532)})
    short = rng.random(n) < 0.10  # too little follow-up: the cohort must drop them
    before, after = rng.integers(400, 1500, n), np.where(short, rng.integers(30, 300, n), rng.integers(400, 1500, n))
    obs = pd.DataFrame({"observation_period_id": d["person_id"], "person_id": d["person_id"], "observation_period_start_date": index - pd.to_timedelta(before, unit="D"),
                        "observation_period_end_date": index + pd.to_timedelta(after, unit="D"), "period_type_concept_id": 44814724})
    pid, rows_d, rows_c = d["person_id"].to_numpy(), [], []

    drug = np.where(d["celecoxib"] == 1, CELECOXIB, DICLOFENAC)
    rows_d.append(pd.DataFrame({"person_id": pid, "drug_concept_id": child_arr(drug, rng), "drug_exposure_start_date": index}))
    later = rng.random(n) < 0.30  # a later second exposure to either drug: must not become the index
    rows_d.append(pd.DataFrame({"person_id": pid[later], "drug_concept_id": child_arr(rng.choice([CELECOXIB, DICLOFENAC], later.sum()), rng),
                                "drug_exposure_start_date": index[later] + pd.to_timedelta(rng.integers(30, 200, later.sum()), unit="D")}))
    for name, concept in DRUGS.items():  # painkiller history up to the first exposure
        has = d[name].to_numpy() == 1
        rows_d.append(pd.DataFrame({"person_id": pid[has], "drug_concept_id": child_arr(np.full(has.sum(), concept), rng),
                                    "drug_exposure_start_date": index[has] - pd.to_timedelta(rng.integers(0, 300, has.sum()), unit="D")}))
    for name, concept in CONDITIONS.items():
        has = d[name].to_numpy() == 1
        rows_c.append(pd.DataFrame({"person_id": pid[has], "condition_concept_id": child_arr(np.full(has.sum(), concept), rng),
                                    "condition_start_date": index[has] - pd.to_timedelta(rng.integers(1, 700, has.sum()), unit="D")}))
    bleed = d["outcome"].to_numpy() == 1
    rows_c.append(pd.DataFrame({"person_id": pid[bleed], "condition_concept_id": child_arr(np.full(bleed.sum(), GI_HEMORRHAGE), rng),
                                "condition_start_date": index[bleed] + pd.to_timedelta(rng.integers(5, 360, bleed.sum()), unit="D")}))
    prior = (rng.random(n) < 0.05) & ~bleed  # bled BEFORE the first drug: must be excluded from the cohort
    rows_c.append(pd.DataFrame({"person_id": pid[prior], "condition_concept_id": GI_HEMORRHAGE,
                                "condition_start_date": index[prior] - pd.to_timedelta(rng.integers(10, 300, prior.sum()), unit="D")}))
    drug_df, cond_df = pd.concat(rows_d, ignore_index=True), pd.concat(rows_c, ignore_index=True)
    drug_df.insert(0, "drug_exposure_id", np.arange(len(drug_df)) + 1)
    cond_df.insert(0, "condition_occurrence_id", np.arange(len(cond_df)) + 1)
    return {"person": person, "observation_period": obs, "drug_exposure": drug_df, "condition_occurrence": cond_df,
            "_dropped": pd.DataFrame({"short": [int(short.sum())], "prior_bleed": [int(prior.sum())]})}


def child_arr(concepts, rng):
    """Half the rows use a child (brand/dose) concept that must roll up to the ingredient."""
    return np.where(rng.random(len(concepts)) < 0.5, concepts + CHILD, concepts)


def ancestors() -> pd.DataFrame:
    """Every concept is its own ancestor; each child concept rolls up to its parent (as in the real vocabulary)."""
    parents = [CELECOXIB, DICLOFENAC, GI_HEMORRHAGE, *CONDITIONS.values(), *DRUGS.values()]
    rows = [(p, p, 0, 0) for p in parents] + [(p, p + CHILD, 1, 1) for p in parents] + [(p + CHILD, p + CHILD, 0, 0) for p in parents]
    return pd.DataFrame(rows, columns=["ancestor_concept_id", "descendant_concept_id", "min_levels_of_separation", "max_levels_of_separation"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patients", type=int, default=60000, help="patients drawn across the three hospitals (before the cohort rules drop some)")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out, rng = Path(a.out), np.random.default_rng(a.seed)
    out.mkdir(parents=True, exist_ok=True)
    first_id, sizes = 1, {}
    for name, (share, shift, ulcer) in SITES.items():
        n = int(a.patients * share)
        d = make_site(n, shift, ulcer, rng, first_id)
        tables = omop_tables(d, rng)
        dropped = tables.pop("_dropped").iloc[0]
        db = out / f"{name}.duckdb"
        db.unlink(missing_ok=True)
        with duckdb.connect(str(db)) as con:
            for t, df in {**tables, "concept_ancestor": ancestors()}.items():
                con.register("df", df)
                con.execute(f"create table {t} as select * from df")
                con.unregister("df")
        sizes[name] = n
        first_id += n
        print(f"{name}: {n:,} patients drawn (mean age {40 + 10 * d['age_decades'].mean():.0f}, {100 * d['celecoxib'].mean():.0f}% on celecoxib, "
              f"{100 * d['outcome'].mean():.1f}% bleed); planted mess: {dropped['short']:,} too-short follow-up, {dropped['prior_bleed']:,} prior bleed -> {db}")
    (out / "truth.json").write_text(json.dumps({"bleed": BLEED, "propensity": PROPENSITY, "sites": sizes, "seed": a.seed}, indent=1))
    print(f"planted truth written to {out / 'truth.json'}")
