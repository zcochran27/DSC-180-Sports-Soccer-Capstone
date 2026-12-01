"""Fixed-seed, disjoint match samples for validation.

    review     the 4 UCSD review matches + 2 random non-UCSD matches (1 men's, 1 women's)
    dev        20 matches to tune the transition trigger against Wyscout's possession types
    aggregate  300 matches for the aggregate sanity plots

dev and aggregate are stratified by gender x season year (proportional to the number of matches with events).
No match is in two sets, so the tuning is never judged on its own data.

From a notebook:
    samples = sampling.draw_samples(con)          # also writes results/samples.csv
    samples = sampling.load_samples()
"""
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).parent / "results"
SEED = 180
UCSD_REVIEW = [5754753, 5754973, 5878610, 5865709]

POOL_SQL = """
SELECT m.match_id, c.gender, s.name AS season_name, m.home_team_id, m.away_team_id,
       th.name AS home_team, ta.name AS away_team
FROM wyscout.matches m
JOIN wyscout.competitions c USING (comp_id)
JOIN wyscout.seasons s ON s.season_id = m.season_id
LEFT JOIN wyscout.teams th ON th.team_id = m.home_team_id
LEFT JOIN wyscout.teams ta ON ta.team_id = m.away_team_id
WHERE m.match_id IN (SELECT DISTINCT match_id FROM wyscout.events)
"""


def match_pool(con):
    """Every match with events, with gender, season year and whether UCSD played."""
    pool = con.execute(POOL_SQL).df()
    pool["season_year"] = pool["season_name"].str.extract(r"(\d{4})")[0].astype(int)
    names = (pool["home_team"].fillna("") + " | " + pool["away_team"].fillna("")).str.lower()
    pool["is_ucsd"] = names.str.contains("san diego") & names.str.contains("uc ")
    return pool


def _stratified(pool, n, rng):
    """n matches, allocated to gender x season_year strata in proportion to their size (at least 1 per stratum
    while n allows, largest remainders first)."""
    sizes = pool.groupby(["gender", "season_year"]).size()
    raw = sizes / sizes.sum() * n
    alloc = np.floor(raw).astype(int)
    for key in (raw - alloc).sort_values(ascending=False).index[: n - alloc.sum()]:
        alloc[key] += 1
    picks = []
    for (g, yr), k in alloc.items():
        if k == 0:
            continue
        stratum = pool[(pool["gender"] == g) & (pool["season_year"] == yr)]
        picks.append(stratum.sample(n=min(k, len(stratum)), random_state=rng))
    return pd.concat(picks)


def draw_samples(con, seed=SEED, n_dev=20, n_aggregate=300, save=True):
    rng = np.random.RandomState(seed)
    pool = match_pool(con)
    review_ucsd = pool[pool["match_id"].isin(UCSD_REVIEW)]
    others = pool[~pool["is_ucsd"] & ~pool["match_id"].isin(UCSD_REVIEW)]
    review_other = pd.concat([others[others["gender"] == g].sample(n=1, random_state=rng)
                              for g in ("male", "female")])
    review = pd.concat([review_ucsd, review_other]).assign(sample="review")
    left = pool[~pool["match_id"].isin(review["match_id"])]
    dev = _stratified(left, n_dev, rng).assign(sample="dev")
    left = left[~left["match_id"].isin(dev["match_id"])]
    agg = _stratified(left, n_aggregate, rng).assign(sample="aggregate")
    out = pd.concat([review, dev, agg], ignore_index=True)[
        ["sample", "match_id", "gender", "season_name", "season_year", "home_team", "away_team", "is_ucsd"]]
    if save:
        RESULTS.mkdir(exist_ok=True)
        out.to_csv(RESULTS / "samples.csv", index=False)
    return out


def load_samples():
    return pd.read_csv(RESULTS / "samples.csv")


def ids(samples, name):
    return samples.loc[samples["sample"] == name, "match_id"].astype(int).tolist()
