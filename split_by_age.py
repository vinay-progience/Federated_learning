"""Re-deal the patients of an existing dataset into three hospitals BY AGE: site-1 young, site-2 middle, site-3 old.
Each hospital then sees a very different slice of the population (the hardest case for federated learning: each hospital's data
looks different), which is the point of this test.

Only patients who pass the study's cohort rules are kept (the rest never enter any hospital's cohort anyway), cut into three equal
thirds by age at their first drug. Writes site-1..3.duckdb (same OMOP tables) and copies truth.json when the source has one.

usage: python split_by_age.py [--source ~/.cache/hospital-fl/omop_planted] [--out ~/.cache/hospital-fl/omop_age_split]
"""

import argparse
import shutil
import sys
from pathlib import Path

import duckdb
import numpy as np

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
from cohort import COHORT_SQL, load_cohort  # noqa: E402

BY_PERSON = ["person", "observation_period", "drug_exposure", "condition_occurrence"]
VOCAB = ["concept_ancestor", "concept"]
NAMES = ("young", "middle", "old")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--source", default=str(Path.home() / ".cache/hospital-fl/omop_planted"), help="folder holding site-*.duckdb to re-deal")
ap.add_argument("--out", default=str(Path.home() / ".cache/hospital-fl/omop_age_split"))
a = ap.parse_args()
source, out = Path(a.source), Path(a.out)
files = sorted(source.glob("site-*.duckdb"))
if not files:
    raise SystemExit(f"no site-*.duckdb in {source}; build one first (gen_planted.py, or build_synpuf_sites.py)")
out.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()
for i, f in enumerate(files):
    con.execute(f"attach '{f}' as src{i} (read_only)")
have = {r[0] for r in con.execute("select table_name from information_schema.tables where table_catalog = 'src0'").fetchall()}
for t in BY_PERSON:  # all patients of all source hospitals, pooled in memory just to re-deal them (a simulation step)
    con.execute(f"create table {t} as " + " union all by name ".join(f"select * from src{i}.{t}" for i in range(len(files))))
for t in VOCAB:
    if t in have:
        con.execute(f"create table {t} as select * from src0.{t}")

c = con.execute(COHORT_SQL).fetchnumpy()
ids, age = c["person_id"], c["age_decades"]
order = np.lexsort((ids, age))  # youngest first; ties broken by id so the split is repeatable
thirds = np.array_split(order, 3)
print(f"{len(ids):,} patients pass the cohort rules (from {len(files)} source hospitals). Re-dealt into three hospitals by age:\n")
for k, idx in enumerate(thirds):
    db = out / f"site-{k + 1}.duckdb"
    db.unlink(missing_ok=True)
    con.execute("create or replace temp table members as select unnest(?::bigint[]) as person_id", [ids[idx].tolist()])
    con.execute(f"attach '{db}' as s{k}")
    for t in BY_PERSON:
        con.execute(f"create table s{k}.{t} as select * from {t} where person_id in (from members)")
    for t in VOCAB:
        if t in have:
            con.execute(f"create table s{k}.{t} as select * from {t}")
    con.execute(f"detach s{k}")
    ages = 40 + 10 * age[idx]
    print(f"  site-{k + 1} ({NAMES[k]:<6}): {len(idx):6,} patients | ages {ages.min():.0f}-{ages.max():.0f} (average {ages.mean():.0f}) | "
          f"{100 * c['outcome'][idx].mean():.1f}% GI bleed | {100 * c['celecoxib'][idx].mean():.0f}% on celecoxib")
if (source / "truth.json").exists():
    shutil.copy(source / "truth.json", out / "truth.json")

print("\nverification: each hospital builds its cohort from its OWN new file")
total = 0
for k in range(3):
    _, y = load_cohort(out / f"site-{k + 1}.duckdb")
    total += len(y)
    print(f"  site-{k + 1}: {len(y):,} patients, {int(y.sum()):,} bleeds")
print(f"  total {total:,} (expected {len(ids):,}) -> {'OK' if total == len(ids) else 'MISMATCH'}")
print(f"written to {out}")
