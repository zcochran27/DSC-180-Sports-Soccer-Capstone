"""Local fixed-setting Elo with timestamp-safe updates and recorded warm-up histories."""
from collections import defaultdict
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ratings.models import elo
from possession_team_strength_adjustment.data import frame_fingerprint


@dataclass(frozen=True)
class FixedEloConfig:
    k: float = 20.0
    hfa: float = 60.0
    carry: float = 0.75
    mov: str = "none"

    def __post_init__(self):
        if not np.isfinite([self.k, self.hfa, self.carry]).all() or self.k <= 0 or not 0 <= self.carry <= 1 or self.mov != "none":
            raise ValueError("Use positive k, carry in [0,1], and the declared no-margin baseline")


def prematch_history(matches, config=None):
    """One gender, all recorded Fall regular-season played fixtures, in actual date order.

    All games at a timestamp see the same prior ratings and prior game counts. Their
    rating deltas are computed against that snapshot and accumulated before updating.
    Invalid scores never update ratings/counts, and incomplete history remains flagged.
    """
    config = config or FixedEloConfig()
    if matches.empty:
        raise ValueError("Rating history must not be empty")
    required = ["match_id", "date_utc", "year", "home_team_id", "away_team_id"]
    if matches[required].isna().any().any() or matches.match_id.duplicated().any():
        raise ValueError("Rating history needs unique matches with complete IDs, dates and seasons")
    if "gender" in matches and matches.gender.nunique(dropna=False) != 1:
        raise ValueError("Build ratings for one gender at a time")
    if matches.home_team_id.eq(matches.away_team_id).any():
        raise ValueError("A rating fixture must have different teams")
    matches = matches.copy()
    matches["date_utc"] = pd.to_datetime(matches.date_utc, utc=True, errors="raise")
    matches = matches.sort_values(["date_utc", "match_id"])
    model = elo.new_model(**asdict(config))
    played, incomplete = defaultdict(int), set()
    rows, last_year = [], None
    invalid_scores = 0
    for date, block in matches.groupby("date_utc", sort=True):
        if block.year.nunique() != 1:
            raise ValueError("A timestamp cannot belong to multiple rating seasons")
        year = int(block.year.iloc[0])
        if last_year is not None and year < last_year:
            raise ValueError("Season labels move backwards in chronological rating history")
        if year != last_year:
            # Missing source seasons still represent annual offseason transitions.
            for transition in range(last_year + 1 if last_year is not None else year, year + 1):
                elo.start_season(model, transition)
            last_year = year
        before = model["ratings"].copy()
        deltas, increments = defaultdict(float), defaultdict(int)
        newly_incomplete = set()
        for match in block.itertuples(index=False):
            home, away = match.home_team_id, match.away_team_id
            hg, ag = pd.to_numeric(pd.Series([match.home_score, match.away_score]), errors="coerce")
            valid = bool(np.isfinite([hg, ag]).all() and min(hg, ag) >= 0
                         and hg == round(hg) and ag == round(ag))
            rows.append({"match_id": match.match_id, "date_utc": date, "year": year,
                         "home_team_id": home, "away_team_id": away,
                         "home_team_elo": before.get(home, 1500.0),
                         "away_team_elo": before.get(away, 1500.0),
                         "home_prior_matches": played[home], "away_prior_matches": played[away],
                         "home_history_complete": home not in incomplete,
                         "away_history_complete": away not in incomplete, "score_update_valid": valid})
            if not valid:
                invalid_scores += 1
                newly_incomplete.update([home, away])
                continue
            local = {**model, "ratings": before.copy()}
            neutral = getattr(match, "is_neutral", False)
            if pd.notna(neutral) and bool(neutral):
                local["hfa"] = 0.0
            elo.update(local, SimpleNamespace(home=home, away=away, hg=float(hg), ag=float(ag),
                                              hxg=np.nan, axg=np.nan))
            for team in (home, away):
                deltas[team] += elo.get_rating(local, team) - before.get(team, 1500.0)
                increments[team] += 1
        for team, delta in deltas.items():
            model["ratings"][team] = before.get(team, 1500.0) + delta
            played[team] += increments[team]
        incomplete.update(newly_incomplete)
    history = pd.DataFrame(rows)
    provenance = {"method": "fixed_prematch_elo", "parameters": asdict(config),
                  "parameter_selection": "declared_defaults_no_result_tuning",
                  "scope": "all_recorded_Fall_regular_played_matches_in_source",
                  "carry_rule": "one_decay_per_annual_season_transition_including_unobserved_years",
                  "history_fingerprint": frame_fingerprint(matches), "n_matches": len(matches),
                  "first_date": matches.date_utc.min().isoformat(),
                  "last_date": matches.date_utc.max().isoformat(), "invalid_scores": invalid_scores,
                  "simultaneous_matches": "same_prior_ratings_and_counts_accumulated_deltas",
                  "warmup_definition": "valid_scored_games_recorded_in_this_source_not_lifetime_games",
                  "venue": "home_designation_unverified_unless_neutral_flag_supplied"}
    return history, provenance


def attach_history(raw, history):
    columns = ["match_id", "home_team_id", "away_team_id", "home_team_elo", "away_team_elo",
               "home_prior_matches", "away_prior_matches", "home_history_complete", "away_history_complete"]
    joined = raw.merge(history[columns], on="match_id", how="left", validate="many_to_one")
    if joined.home_team_id.isna().any():
        raise ValueError("Player fixture absent from the source rating history")
    home = joined.team_id.eq(joined.home_team_id)
    if not (home | joined.team_id.eq(joined.away_team_id)).all():
        raise ValueError("Player team does not match rating fixture teams")
    for output, left, right in [
        ("own_elo", "home_team_elo", "away_team_elo"), ("opp_elo", "away_team_elo", "home_team_elo"),
        ("own_elo_prior_matches", "home_prior_matches", "away_prior_matches"),
        ("opp_elo_prior_matches", "away_prior_matches", "home_prior_matches"),
        ("own_elo_history_complete", "home_history_complete", "away_history_complete"),
        ("opp_elo_history_complete", "away_history_complete", "home_history_complete"),
    ]:
        joined[output] = joined[left].where(home, joined[right])
    return joined.drop(columns=[c for c in columns if c != "match_id"])
