"""The player-match table the count and accuracy models are trained and evaluated on.

One row per player per match, with the stat totals (stats.STATS) plus the game context:
    q_own / q_opp       possession share (0-1) of the player's team / the opponent in that match
    own_elo / opp_elo   pre-match Elo, rebuilt locally (rating_history.py)
    is_home, venue_c    home designation, and +1/2 home / -1/2 away / 0 neutral
    group               tactical position group

Rules: Fall regular season only (tournament matches removed, see match_filter.py), men and women
separate, goalkeepers and unmapped positions dropped, minutes >= MIN_MINUTES. The two possession
shares must add up to 100 (+-1 point) and each must be at least 5%; bad rows are dropped, never
filled with 50%. Missing stat values stay missing (NULL is not zero).

Built by source_data.export_fresh_data() (notebook 00); read with load_table(gender).
"""
from pathlib import Path
import hashlib
import json
import re

import numpy as np
import pandas as pd

from low_minute_player_analysis import common
from possession_team_strength_adjustment import match_filter
from possession_team_strength_adjustment.stats import STATS, valid_observations

RESULTS_DIR = Path(__file__).parent / "results"
TABLE_VERSION = "player-match-1"   # stored in the saved table manifests
MIN_MINUTES = 15
PAIR_TOLERANCE = 1.0     # percentage points the two possession values may be off from 100
MIN_SHARE = 5.0          # each team must have at least this much possession (percent)


def load_raw(con, gender, stats=STATS):
    """Query the database: one row per player-match with stats, possession and pre-match Elo."""
    if gender not in {"female", "male"}:
        raise ValueError("gender must be female or male")
    if not stats or any(not re.fullmatch(r"[a-z][a-z0-9_]*", name) for name in stats):
        raise ValueError("Select one or more valid statistic stems")
    stat_sql = ", ".join(f"m.total_{s} AS {s}" for s in stats)
    sql = f"""
        SELECT m.match_id, m.player_id, m.team_id, m.position_code, t.year, ma.date_utc,
               c.gender AS gender, p.gender AS player_record_gender,
               m.total_minutes_on_field AS minutes,
               CASE WHEN ma.home_team_id = m.team_id THEN 1 ELSE 0 END AS is_home,
               CASE WHEN ma.home_team_id = m.team_id THEN ma.away_team_id ELSE ma.home_team_id END AS opp_id,
               CASE WHEN ma.home_team_id = m.team_id THEN ma.home_team_elo ELSE ma.away_team_elo END AS own_elo,
               CASE WHEN ma.home_team_id = m.team_id THEN ma.away_team_elo ELSE ma.home_team_elo END AS opp_elo,
               a.average_possession_percent AS own_poss, b.average_possession_percent AS opp_poss,
               {stat_sql}
        FROM wyscout.player_match_stats m
        JOIN wyscout.matches ma ON m.match_id = ma.match_id
        JOIN wyscout.season_terms t ON ma.season_id = t.season_id AND ma.comp_id = t.comp_id
        JOIN wyscout.players p ON m.player_id = p.player_id
        JOIN wyscout.competitions c ON c.comp_id = ma.comp_id
        LEFT JOIN wyscout.team_match_stats a ON a.match_id = m.match_id AND a.team_id = m.team_id
        LEFT JOIN wyscout.team_match_stats b ON b.match_id = m.match_id
             AND b.team_id = CASE WHEN ma.home_team_id = m.team_id THEN ma.away_team_id ELSE ma.home_team_id END
        WHERE t.term = 'Fall' AND t.kind = 'regular' AND ma.status = 'Played'
          AND c.gender = '{gender}' AND m.total_minutes_on_field >= {MIN_MINUTES}
          {match_filter.REGULAR_ONLY_SQL}
    """
    return con.execute(sql).df()


def frame_fingerprint(frame):
    """Order-independent row digest including values, column names, and dtypes."""
    columns = sorted(frame.columns)
    hashes = pd.util.hash_pandas_object(frame[columns], index=False).to_numpy(copy=True)
    hashes.sort()
    schema = [(name, str(frame[name].dtype)) for name in columns]
    digest = hashlib.sha256(json.dumps(schema).encode())
    digest.update(hashes.astype("<u8").tobytes())
    return digest.hexdigest()


def clean(df, stats=STATS, *, return_ledger=False, min_elo_matches=1):
    """Validate player-match context while keeping per-stat missingness.

    Returns (table, counts), optionally followed by a row exclusion ledger. Rating warm-up is
    enforced only when both actual prior-match counts are supplied.
    """
    if min_elo_matches < 0:
        raise ValueError("min_elo_matches must be nonnegative")
    counts = {"start": len(df)}
    df = df.copy().reset_index(drop=True)
    if {"gender", "player_record_gender"}.issubset(df):
        df["player_gender_mismatch"] = df.player_record_gender.notna() & df.gender.ne(df.player_record_gender)
    if df[["player_id", "match_id"]].isna().any().any():
        raise ValueError("player_id and match_id must be present")
    if df.duplicated(["player_id", "match_id"]).any():
        raise ValueError("Duplicate player-match rows: investigate joins instead of deduplicating")
    ledger = df[["player_id", "match_id"]].copy()
    ledger["exclusion_reason"] = ""

    def retain(mask, reason):
        nonlocal df
        mask = mask.fillna(False)
        ledger.loc[df.index[~mask], "exclusion_reason"] = reason
        df = df.loc[mask].copy()

    df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce")
    df["date_utc"] = pd.to_datetime(df["date_utc"], errors="coerce", utc=True)
    retain(np.isfinite(df.minutes) & df.minutes.ge(MIN_MINUTES)
           & df.date_utc.notna() & df["year"].notna(), "invalid_exposure_or_date")
    if {"team_id", "opp_id"}.issubset(df):
        retain(df.team_id.notna() & df.opp_id.notna() & df.team_id.ne(df.opp_id),
               "invalid_team_pair")
    counts["after_exposure_filter"] = len(df)
    df["group"] = df["position_code"].map(common.TACTICAL_MAPPING)
    retain(df["group"].notna() & df["group"].ne("GK"), "position_filter")
    counts["after_position_filter"] = len(df)

    # possession: both shares present, add up to ~100, and neither is tiny
    df[["own_poss", "opp_poss"]] = df[["own_poss", "opp_poss"]].apply(pd.to_numeric, errors="coerce")
    pair_sum = df["own_poss"] + df["opp_poss"]
    ok = np.isfinite(pair_sum) & ((pair_sum - 100).abs() <= PAIR_TOLERANCE)
    ok &= (df["own_poss"] >= MIN_SHARE) & (df["opp_poss"] >= MIN_SHARE)
    retain(ok, "invalid_possession")
    df["q_own"] = df["own_poss"] / (df["own_poss"] + df["opp_poss"])   # rescale so the pair sums to exactly 1
    df["q_opp"] = 1 - df["q_own"]
    counts["after_possession_filter"] = len(df)

    # Never infer rating history from the first appearance in a filtered player table.
    df[["own_elo", "opp_elo"]] = df[["own_elo", "opp_elo"]].apply(pd.to_numeric, errors="coerce")
    retain(np.isfinite(df.own_elo) & np.isfinite(df.opp_elo), "invalid_elo")
    history_columns = ["own_elo_prior_matches", "opp_elo_prior_matches"]
    if all(name in df for name in history_columns):
        history = df[history_columns].apply(pd.to_numeric, errors="coerce")
        df["elo_history_known"] = (np.isfinite(history) & history.ge(0)).all(axis=1)
        warm = history.ge(min_elo_matches).all(axis=1)
        retain(~df.elo_history_known | warm, "rating_warmup")
    else:
        df["elo_history_known"] = False
    counts["after_elo_filter"] = len(df)

    df["is_home"] = pd.to_numeric(df["is_home"], errors="coerce")
    retain(df.is_home.isin([0, 1]), "invalid_home_designation")
    df["venue_c"] = df.is_home - 0.5
    df["venue_source"] = "home_designation_unverified"
    if "is_neutral" in df:
        if not df.is_neutral.dropna().isin([True, False]).all():
            raise ValueError("is_neutral must be boolean or missing")
        known = df.is_neutral.notna()
        df.loc[known, "venue_source"] = "verified_neutral_flag"
        df.loc[df.is_neutral.eq(True).fillna(False), "venue_c"] = 0.0
    counts["after_venue_filter"] = len(df)

    stats = list(stats)
    df[stats] = df[stats].apply(pd.to_numeric, errors="coerce")
    for stat in stats:
        invalid = df[stat].notna() & ~valid_observations(df, stat)
        counts[f"invalid_stat_{stat}"] = int(invalid.sum())
        df.loc[invalid, stat] = np.nan
    counts["after_missing_stats"] = len(df)

    df = df.drop(columns=["own_poss", "opp_poss", "position_code"]).reset_index(drop=True)
    df.attrs["cleaning"] = {"missing_policy": "preserve", "min_elo_matches": min_elo_matches,
                            "rating_history": "supplied_counts_or_explicitly_unknown"}
    ledger["included"] = ledger.exclusion_reason.eq("")
    if return_ledger:
        return df, counts, ledger
    return df, counts


def save_table(table, gender, name="player_match"):
    """Write results/tables/{name}_{gender}.parquet plus a content manifest."""
    target = RESULTS_DIR / "tables"
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"{name}_{gender}.parquet"
    table.to_parquet(path, index=False)
    manifest = {"table_version": TABLE_VERSION, "fingerprint": frame_fingerprint(table),
                "rows": len(table), "gender": gender,
                "cleaning": table.attrs.get("cleaning", {"missing_policy": "unverified"}),
                "rating_provenance": table.attrs.get("rating_provenance", {"method": "unverified"}),
                "source": table.attrs.get("source", {})}
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return path


def load_table(gender, name="player_match"):
    """Read the saved table and check it against its manifest (refuses a changed or unversioned file)."""
    path = RESULTS_DIR / "tables" / f"{name}_{gender}.parquet"
    manifest_path = path.with_suffix(".manifest.json")
    if not path.exists() or not manifest_path.exists():
        raise ValueError(f"No saved table for {gender}: run notebook 00 (source_data.export_fresh_data)")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    table = pd.read_parquet(path)
    if manifest.get("table_version") != TABLE_VERSION or manifest.get("fingerprint") != frame_fingerprint(table):
        raise ValueError("Table does not match its manifest; rebuild it with notebook 00")
    return table
