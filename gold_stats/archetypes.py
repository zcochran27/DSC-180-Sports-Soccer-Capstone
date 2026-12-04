"""Offense / defense / passing archetypes on the gold player-season table (user, 2026-12-03).

The gold row gets the archetypes of its OWN main group (gold `group` = archetype position group). Labels come from
player_archetypes/assign.py (fit on 2021-2025 rows with >= 270 minutes in the group; other rows get the nearest
fitted centre), names from player_archetypes/archetype_names.csv (drafted, then edited by the user).
Goalkeepers and player-seasons with no clustered events in their main group get NULL.

Columns added:
    <dim>_archetype, <dim>_archetype_id, <dim>_archetype_confidence     for offense, defense, passing
    archetype_group          the group the labels belong to (= group when there is a label)
    archetype_low_minutes    < 270 minutes in that group (label from the nearest centre, not the fit)
    archetype_source         'fit' / 'low_minutes' / '2026' (seasons after the fit years)

    gold = archetypes.attach(gold, labels, names)
    definitions = archetypes.definitions_table(names)
    archetypes.check(gold_before, gold)
"""
import numpy as np
import pandas as pd

DIMS = ["offense", "defense", "passing"]
JOIN = ["player_id", "year", "gender", "group"]
NAME_KEYS = ["gender", "group", "dimension", "archetype_id"]


def columns():
    out = []
    for d in DIMS:
        out += [f"{d}_archetype", f"{d}_archetype_id", f"{d}_archetype_confidence"]
    return out + ["archetype_group", "archetype_low_minutes", "archetype_source"]


def attach(gold, labels, names):
    """gold with the archetype columns (same rows, same order)."""
    lab = labels.rename(columns={"low_minutes": "archetype_low_minutes", "source": "archetype_source"}).copy()
    lab["archetype_group"] = lab["group"]
    for d in DIMS:
        n = names[names["dimension"] == d][["gender", "group", "archetype_id", "name"]]
        n = n.rename(columns={"archetype_id": f"{d}_id", "name": f"{d}_archetype"})
        lab = lab.merge(n, on=["gender", "group", f"{d}_id"], how="left")
        if lab[f"{d}_archetype"].isna().any():
            raise ValueError(f"{d}: labels with no name in archetype_names.csv")
        lab = lab.rename(columns={f"{d}_id": f"{d}_archetype_id", f"{d}_confidence": f"{d}_archetype_confidence"})
    lab = lab[JOIN + columns()]
    out = gold.drop(columns=[c for c in columns() if c in gold.columns])
    out = out.merge(lab, on=JOIN, how="left", validate="one_to_one")
    for d in DIMS:
        out[f"{d}_archetype_id"] = out[f"{d}_archetype_id"].astype("Int32")
    out["archetype_low_minutes"] = out["archetype_low_minutes"].astype("boolean")
    if len(out) != len(gold) or not (out["player_id"].to_numpy() == gold["player_id"].to_numpy()).all():
        raise RuntimeError("attach changed the gold rows")
    return out


def definitions_table(names):
    """wyscout.player_archetype_definitions: one row per archetype."""
    return names[NAME_KEYS + ["name", "description", "share", "n_rows"]].sort_values(NAME_KEYS).reset_index(drop=True)


def coverage(gold):
    """Share of gold rows with an archetype, by year x gender x group, and rows per source."""
    g = gold.assign(has=gold["offense_archetype"].notna())
    by = g.pivot_table(index=["gender", "group"], columns="year", values="has", aggfunc="mean").round(3)
    src = g.groupby(["year", "archetype_source"], dropna=False).size().unstack(fill_value=0)
    return by, src


def check(before, after):
    """Gate B invariants: same rows and keys, every old column unchanged, labels only where expected."""
    old_cols = list(before.columns)
    same_cols = all(after[c].equals(before[c]) for c in old_cols)
    has = after["offense_archetype"].notna()
    return {
        "rows": len(after), "rows_before": len(before),
        "unique_keys": not after.duplicated(["player_id", "year", "term"]).any(),
        "old_columns_unchanged": bool(same_cols),
        "new_columns": len(after.columns) - len(old_cols),
        "with_archetype": int(has.sum()),
        "gk_with_archetype": int((has & (after["group"] == "GK")).sum()),
        "outfield_without_archetype": int((~has & (after["group"] != "GK")).sum()),
        "group_matches": bool((after.loc[has, "archetype_group"] == after.loc[has, "group"]).all()),
        "all_three_or_none": bool((after[[f"{d}_archetype" for d in DIMS]].notna().nunique(axis=1) == 1).all()),
        "confidence_in_0_1": bool(after.loc[has, [f"{d}_archetype_confidence" for d in DIMS]]
                                  .apply(lambda c: c.between(0, 1)).all().all()),
    }
