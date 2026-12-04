"""Archetype columns on the gold table (gold_stats/archetypes.py) and the editable names CSV."""
import pandas as pd
import pytest

from gold_stats import archetypes
from player_archetypes import naming


def _gold():
    return pd.DataFrame({"player_id": [1, 2, 3], "year": [2025, 2026, 2025], "term": "Fall",
                         "gender": "female", "group": ["Wingers", "Wingers", "GK"], "minutes": [900, 200, 900]})


def _labels():
    rows = []
    for pid, year, low, src in [(1, 2025, False, "fit"), (2, 2026, True, "2026")]:
        rows.append({"gender": "female", "player_id": pid, "year": year, "group": "Wingers", "minutes": 500,
                     "matches": 8, "offense_id": 0, "offense_confidence": 0.6, "defense_id": 1,
                     "defense_confidence": 0.5, "passing_id": 0, "passing_confidence": 0.4,
                     "low_minutes": low, "source": src})
    # a secondary-group row that must NOT be attached
    rows.append(dict(rows[0], group="Center Forwards", offense_id=1))
    return pd.DataFrame(rows)


def _names():
    return pd.DataFrame([{"gender": "female", "group": g, "dimension": d, "archetype_id": a,
                          "name": f"{g} {d} {a}", "description": "", "share": 0.5, "n_rows": 10}
                         for g in ["Wingers", "Center Forwards"] for d in archetypes.DIMS for a in [0, 1]])


def test_attach_uses_main_group_and_leaves_gk_null():
    gold = _gold()
    out = archetypes.attach(gold, _labels(), _names())
    assert list(out["player_id"]) == [1, 2, 3]
    assert out.loc[0, "offense_archetype"] == "Wingers offense 0"
    assert out.loc[1, "archetype_source"] == "2026" and bool(out.loc[1, "archetype_low_minutes"])
    assert out.loc[2, columns_with_values(out)].isna().all()
    check = archetypes.check(gold, out)
    assert check["old_columns_unchanged"] and check["gk_with_archetype"] == 0 and check["all_three_or_none"]


def columns_with_values(out):
    return [c for c in archetypes.columns()]


def test_attach_refuses_unnamed_archetype():
    names = _names()
    names = names[~((names.dimension == "defense") & (names.archetype_id == 1))]
    with pytest.raises(ValueError):
        archetypes.attach(_gold(), _labels(), names)


def test_update_csv_keeps_edited_names(tmp_path, monkeypatch):
    monkeypatch.setattr(naming, "NAMES_PATH", tmp_path / "names.csv")
    draft = _names().assign(draft_name=lambda d: d["name"], fingerprint="f1")
    naming.update_csv(draft)
    edited = pd.read_csv(naming.NAMES_PATH)
    edited.loc[0, "name"] = "My name"
    edited.to_csv(naming.NAMES_PATH, index=False)
    again = naming.update_csv(draft.assign(fingerprint="f2"))
    assert "My name" in set(again["name"])
    assert set(again["fingerprint"]) == {"f1"}          # changed fits are not silently accepted
    assert set(naming.update_csv(draft.assign(fingerprint="f2"), accept_changed=True)["fingerprint"]) == {"f2"}
