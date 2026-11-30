import duckdb
import numpy as np
import pandas as pd
import pytest

from possession_team_strength_adjustment import data
from possession_team_strength_adjustment.stats import valid_observations
from possession_team_strength_adjustment.source_data import MATCH_SQL


@pytest.fixture
def raw():
    return pd.DataFrame({
        "player_id": [1, 1, 1], "match_id": [10, 11, 12],
        "team_id": [100] * 3, "opp_id": [200] * 3,
        "year": [2024] * 3, "date_utc": pd.date_range("2024-09-01", periods=3),
        "position_code": ["cb"] * 3, "minutes": [90.0] * 3,
        "own_elo": [1500.0] * 3, "opp_elo": [1500.0] * 3,
        "own_poss": [50.0] * 3, "opp_poss": [50.0] * 3, "is_home": [1, 0, 1],
        "shots": [0.0, np.nan, 2.0], "passes": [10.0, 20.0, np.nan],
    })


def test_clean_preserves_stat_missingness_and_does_not_infer_rating_history(raw):
    before = raw.copy(deep=True)
    cleaned, counts, ledger = data.clean(raw, ["shots", "passes"], return_ledger=True)
    assert len(cleaned) == counts["after_missing_stats"] == 3
    assert cleaned.shots.isna().sum() == cleaned.passes.isna().sum() == 1
    assert cleaned.shots.iloc[0] == 0
    assert not cleaned.elo_history_known.any()
    assert ledger.included.all()
    pd.testing.assert_frame_equal(raw, before)


def test_clean_rejects_duplicates_before_any_filter(raw):
    duplicated = pd.concat([raw, raw.iloc[[0]]])
    with pytest.raises(ValueError, match="Duplicate"):
        data.clean(duplicated, ["shots"])


@pytest.mark.parametrize("column,value,reason", [
    ("minutes", np.inf, "invalid_exposure_or_date"),
    ("minutes", 0, "invalid_exposure_or_date"),
    ("minutes", 14, "invalid_exposure_or_date"),
    ("own_poss", np.inf, "invalid_possession"),
    ("opp_poss", 20, "invalid_possession"),
    ("own_elo", np.inf, "invalid_elo"),
    ("opp_id", 100, "invalid_team_pair"),
    ("is_home", 3, "invalid_home_designation"),
])
def test_clean_exclusion_ledger(raw, column, value, reason):
    raw.loc[0, column] = value
    clean, _, ledger = data.clean(raw, ["shots"], return_ledger=True)
    assert clean.match_id.tolist() == [11, 12]
    assert ledger.exclusion_reason.tolist() == [reason, "", ""]


def test_rating_warmup_uses_supplied_history_not_rating_value(raw):
    raw["own_elo_prior_matches"] = [0, 10, np.nan]
    raw["opp_elo_prior_matches"] = [10, 10, 10]
    clean, _, ledger = data.clean(raw, ["shots"], return_ledger=True)
    assert clean.match_id.tolist() == [11, 12]  # 1500 itself does not imply cold-start
    assert clean.elo_history_known.tolist() == [True, False]
    assert ledger.exclusion_reason.iloc[0] == "rating_warmup"




def test_invalid_stat_does_not_invalidate_other_stats(raw):
    raw["shots"] = [-1, np.inf, 1.5]
    clean, counts = data.clean(raw, ["shots", "passes"])
    assert clean.shots.isna().all() and clean.passes.notna().sum() == 2
    assert counts["invalid_stat_shots"] == 3


def test_likelihood_contract_does_not_treat_xg_as_integer_count():
    frame = pd.DataFrame({"minutes": [90, 90, 90], "xg_shot": [0, 0.6, np.nan]})
    assert valid_observations(frame, "xg_shot").tolist() == [True, True, False]
    counts = pd.DataFrame({"minutes": [90, 90, 90], "shots": [0, 0.6, 2]})
    assert valid_observations(counts, "shots").tolist() == [True, False, True]


def test_fixture_gender_and_season_are_canonical_despite_player_dimension_errors():
    con=duckdb.connect()
    con.execute('CREATE SCHEMA wyscout')
    tables={
        'matches':pd.DataFrame({'match_id':[100],'comp_id':[10],'season_id':[1],
                    'date_utc':[pd.Timestamp('2024-09-01')],'status':['Played'],'duration':['Regular'],
                    'home_team_id':[1],'away_team_id':[2],'home_team_elo':[1500.],
                    'away_team_elo':[1500.],'home_score':[1],'away_score':[0]}),
        'season_terms':pd.DataFrame({'season_id':[1,2],'comp_id':[10,20],'year':[2024,1999],
                                     'term':['Fall','Fall'],'kind':['regular','regular']}),
        'competitions':pd.DataFrame({'comp_id':[10],'gender':['female'],'name':['Non-conference']}),
        'players':pd.DataFrame({'player_id':[33],'gender':['male']}),
        'player_match_stats':pd.DataFrame({'match_id':[100],'player_id':[33],'team_id':[1],
                'season_id':[2],'comp_id':[20],'position_code':['cb'],'total_minutes_on_field':[90.],
                'total_shots':[2.]}),
        'team_match_stats':pd.DataFrame({'match_id':[100,100],'team_id':[1,2],
                                        'average_possession_percent':[50.,50.]}),
    }
    for name,frame in tables.items():
        con.register('incoming',frame)
        con.execute(f'CREATE TABLE wyscout.{name} AS SELECT * FROM incoming')
        con.unregister('incoming')
    female=data.load_raw(con,'female',stats=['shots'])
    assert len(female)==1 and female.year.iloc[0]==2024
    assert female.gender.iloc[0]=='female' and female.player_record_gender.iloc[0]=='male'
    assert data.load_raw(con,'male',stats=['shots']).empty
    cleaned,_=data.clean(female,stats=['shots'])
    assert cleaned.player_gender_mismatch.iloc[0]
    history=con.execute(MATCH_SQL,['female']).df()
    assert history.match_id.tolist()==[100]
    con.close()


def test_saved_table_round_trips_and_detects_tampering(raw, tmp_path, monkeypatch):
    monkeypatch.setattr(data, "RESULTS_DIR", tmp_path)
    with pytest.raises(ValueError, match="No saved table"):
        data.load_table("female")
    table, _ = data.clean(raw, ["shots", "passes"])
    assert data.frame_fingerprint(table) == data.frame_fingerprint(table.sample(frac=1, random_state=1))
    path = data.save_table(table, "female")
    pd.testing.assert_frame_equal(data.load_table("female"), table)
    changed = table.copy()
    changed.loc[0, "passes"] = 99
    changed.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="manifest"):
        data.load_table("female")
