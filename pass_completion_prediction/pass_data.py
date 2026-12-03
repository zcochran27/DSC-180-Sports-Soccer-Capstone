"""Open-play passes with their outcome, geometry, type tags, phase before the pass and speed-of-play features.

Scope as the duel model: 2021-2025 Fall regular season, tournaments removed, men and women separately.
One row per event with type_primary 'pass' and a pass_accurate value (user: open-play passes only). Label =
pass_accurate. Passes with no position group, no start / end location, an end at (0, 0), no length / angle or no
timestamp are dropped (counted in the .drops.csv).

    con = common.connect()
    passes = pass_data.load_passes("female", con)        # parquet cache after the first call
"""
import duckdb
import numpy as np
import pandas as pd

from duel_outcome_prediction import duel_data, phase_features, sop
from event_clustering import event_data
from pass_completion_prediction import config

_TAG_SQL = ",\n               ".join(f"list_contains(e.type_secondary, '{t}') AS {t}" for t in config.TAGS)


def passes_sql(gender, year, match_ids=None):
    return f"""
        WITH m AS (SELECT ma.match_id, ma.season_id, ma.home_team_id, t.year
                   {duel_data._scope(gender, year, match_ids)})
        SELECT e.match_id, m.season_id, m.year, e.event_id, e.player_id, e.team_id, e.opponent_team_id,
               e.player_position AS position,
               {duel_data._PERIOD_ORDER.format(p='e')} AS period_order, {duel_data._TS.format(p='e')} AS ts,
               (e.team_id = m.home_team_id) AS is_home,
               e.loc_x AS x, e.loc_y AS y, e.pass_end_location_x AS end_x, e.pass_end_location_y AS end_y,
               e.pass_length, e.pass_angle, e.pass_height, e.pass_accurate,
               {_TAG_SQL}
        FROM wyscout.events e
        JOIN m ON m.match_id = e.match_id
        WHERE e.type_primary = 'pass' AND e.pass_accurate IS NOT NULL AND e.period <> 'P'
    """


def clean_passes(raw):
    """Position group (goalkeepers kept), drops, height category, label. Returns (table, drop counts)."""
    df = raw.copy()
    drops = {"loaded": len(df)}
    df["group"] = df["position"].map(event_data.POSITION_GROUPS)
    checks = {
        "no_or_unknown_position": df["group"].isna(),
        "no_location": df["x"].isna() | df["y"].isna(),
        "no_or_zero_end_location": df["end_x"].isna() | df["end_y"].isna() | ((df["end_x"] == 0) & (df["end_y"] == 0)),
        "no_length_or_angle": df["pass_length"].isna() | df["pass_angle"].isna(),
        "no_timestamp": df["ts"].isna(),
    }
    keep = pd.Series(True, index=df.index)
    for name, bad in checks.items():
        drops[name] = int((keep & bad).sum())
        keep &= ~bad
    df = df.loc[keep].reset_index(drop=True)
    height = df["pass_height"].replace({"blocked": "high"}).fillna("ground")
    df["height"] = pd.Categorical(height, categories=config.HEIGHTS)
    df["complete"] = df["pass_accurate"].astype(bool).astype(np.int8)
    for tag in config.TAGS:
        df[tag] = df[tag].fillna(False).astype(np.int8)
    df["group"] = df["group"].astype("category")
    drops["kept"] = len(df)
    return df.drop(columns=["pass_accurate"]), drops


def add_features(passes, events):
    """Phase before the pass (passer's team = 'own') + all 9 speed-of-play features (passer's team view)."""
    out = passes.copy()
    out["phase_before"] = phase_features.phase_before(events, out, team_col="team_id", sides=config.PHASE_SIDES,
                                                      levels=config.PHASE_BEFORE_LEVELS)
    frame = out.rename(columns={"x": "x_raw", "y": "y_raw"})
    sop_table = sop.sop_features(events, frame, home_col="is_home")
    for col in sop_table:
        out[col] = sop_table[col].to_numpy().astype(np.float32)
    return out


def build_year(con, gender, year, match_ids=None):
    raw = con.execute(passes_sql(gender, year, match_ids)).df()
    passes, drops = clean_passes(raw)
    events = con.execute(duel_data.events_sql(gender, year, match_ids)).df()
    passes = add_features(passes, events)
    drops.update(gender=gender, year=None if year is None else int(year), events=len(events))
    return passes, drops


def cache_path(gender):
    return config.CACHE_DIR / f"{gender}_passes.parquet"


def load_passes(gender, con=None, refresh=False, years=config.YEARS, sample_matches=None, seed=config.SEED):
    """Pass table for one gender. Cached as parquet unless sample_matches (test run, never cached)."""
    path = cache_path(gender)
    if sample_matches is None and path.exists() and not refresh:
        return pd.read_parquet(path)
    if con is None:
        from low_minute_player_analysis import common
        con = common.connect()
    parts, drop_rows = [], []
    rng = np.random.default_rng(seed)
    for year in range(years[0], years[1] + 1):
        match_ids = None
        if sample_matches is not None:
            all_ids = con.execute(duel_data.matches_sql(gender, year)).df()["match_id"].to_numpy()
            match_ids = rng.choice(all_ids, size=min(sample_matches, len(all_ids)), replace=False)
        for attempt in range(3):          # MotherDuck connections drop on long loads: reconnect and retry the year
            try:
                passes, drops = build_year(con, gender, year, match_ids)
                break
            except duckdb.Error as error:
                if attempt == 2:
                    raise
                print(f"{gender} {year}: connection error ({error}); reconnecting")
                from low_minute_player_analysis import common
                con = common.connect()
        parts.append(passes)
        drop_rows.append(drops)
        print(f"{gender} {year}: {len(passes):,} passes from {drops['events']:,} events")
    table = pd.concat(parts, ignore_index=True)
    for col, levels in config.CATEGORICAL.items():
        table[col] = pd.Categorical(table[col].astype(object), categories=levels)
    if sample_matches is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path, index=False)
        pd.DataFrame(drop_rows).to_csv(path.with_suffix(".drops.csv"), index=False)
    return table
