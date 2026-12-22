"""Acquire -> validate -> clean -> store (DuckDB). Source: OWID energy data, CC BY 4.0."""
import logging, urllib.request
from pathlib import Path
import duckdb, numpy as np, pandas as pd

URL = "https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv"
RAW, DB = Path("data/owid.csv"), "data/energy.duckdb"
KEYS = ["country", "iso_code", "year"]
METRICS = ["population", "electricity_demand", "electricity_generation",
           "renewables_share_elec", "carbon_intensity_elec"]
log = logging.getLogger("pipeline")

def acquire(path=RAW):
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        tmp.rename(path)
    return pd.read_csv(path)

def clean(raw, start=2000):
    """Return (clean, rejected). Rejected rows keep a reason; nothing is silently dropped."""
    missing = set(KEYS + METRICS) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = raw[KEYS + METRICS].copy()
    for c in ["year"] + METRICS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    reason = pd.Series("", index=df.index)
    reason[(df[METRICS] < 0).any(axis=1) | (df.renewables_share_elec > 100)] = "out of range"
    reason[df.duplicated(["country", "year"])] = "duplicate"
    reason[df.iso_code.astype(str).str.len() != 3] = "aggregate or no ISO code"
    reason[~(df.year >= start)] = "before study period"
    bad = reason != ""
    return df[~bad].reset_index(drop=True), df[bad].assign(reason=reason[bad])

def quality(good, rejected):
    scope = rejected[rejected.reason.isin(["duplicate", "out of range"])]
    n = len(good) + len(scope)
    dims = {
        "completeness": float(good[METRICS].notna().mean().mean()) if len(good) else 0.0,
        "uniqueness": 1 - (scope.reason == "duplicate").sum() / max(n, 1),
        "validity": 1 - (scope.reason == "out of range").sum() / max(n, 1),
    }
    w = {"completeness": .5, "uniqueness": .25, "validity": .25}
    return {**dims, "score": 100 * sum(dims[k] * w[k] for k in w)}

def build(raw=None, db=DB):
    raw = acquire() if raw is None else raw
    good, rejected = clean(raw)
    with duckdb.connect(db) as con:
        for name, frame in [("raw", raw), ("energy", good), ("rejected", rejected)]:
            con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM frame")
        con.execute("CREATE UNIQUE INDEX energy_pk ON energy(country, year)")
    log.info("clean=%d rejected=%d", len(good), len(rejected))
    return good, rejected

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    g, r = build()
    print(quality(g, r))
