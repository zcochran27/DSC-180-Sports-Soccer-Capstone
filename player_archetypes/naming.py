"""Draft names for the archetypes, kept in an editable CSV (user, 2026-12-03: I draft, the user renames).

    names = naming.draft_names(refs, words)      # refs = assign.fit_references(data)
    table = naming.update_csv(names)             # adds new archetypes, KEEPS names already in the CSV
    table = naming.load_names()                  # what the gold table uses (refuses blanks / changed fits)

Draft name = volume word + dimension noun + the zone the archetype uses most more than its group:
    volume       the volume column that differs most from the group: 'High-volume' (>= +20%),
                 'Low-volume' (<= -20%), else 'Average-volume'
    focus        the zone with the largest positive share difference: duel zones for offense / defense (duels
                 count most in the method), pass clusters for passing (plus the pass style from
                 cluster_dictionary.style_summary most above the group). Repeated names get the second zone.
Left / right in the words -> strong / weak side for every group (right-sided players are mirrored onto the left;
user, 2026-11-21 / 12-02).
Description: archetype share, volume per 90 vs the group, and the top positive cluster of each block.
Fingerprint: share of fit rows + rounded mean of each volume column. If a refit changes it, load_names refuses
that row until the CSV row is checked again (set reviewed fingerprint = the new one by rerunning update_csv
with accept_changed=True).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from player_archetypes import cluster_dictionary, dimensions

NAMES_PATH = Path(__file__).parent / "archetype_names.csv"
KEYS = ["gender", "group", "dimension", "archetype_id"]
NOUN = {"offense": "attacker", "defense": "defender", "passing": "passer"}
FOCUS_BLOCK = {"offense": "offensive_duel", "defense": "defensive_duel", "passing": "pass"}
VOLUME_STEP = 0.20


def strong_weak(text):
    return cluster_dictionary.side_words(text)


def _volume_word(ratios):
    col, r = max(ratios.items(), key=lambda kv: abs(kv[1]))
    word = "High-volume" if r >= VOLUME_STEP else ("Low-volume" if r <= -VOLUME_STEP else "Average-volume")
    return word, col


def _top_positive(diff, cols):
    part = diff[cols]
    return part.idxmax(), float(part.max())


def fingerprint(X, labels, a):
    vol = [c for c in X.columns if c.startswith("volume:")]
    share = float(np.mean(labels == a))
    means = X.loc[labels == a, vol].mean()
    return f"{share:.4f}|" + "|".join(f"{v:.3f}" for v in means)


def draft_one(ref, words):
    """Draft rows (one per archetype) for one reference."""
    X, blocks, d = ref["X"], ref["blocks"], ref["dimension"]
    labels = ref["fit_rows"]["archetype"].to_numpy()
    vol = [c for c in X.columns if c.startswith("volume:")]
    shares = [c for c in X.columns if c not in vol]
    avg = X.mean()
    if d == "passing":
        _, _, style_diff = cluster_dictionary.style_summary(X, labels, ref["group"])
    out = []
    for a in range(ref["k"]):
        m = X[labels == a].mean()
        ratios = {c: (m[c] / avg[c] - 1) if avg[c] else 0.0 for c in vol}
        vword, _ = _volume_word(ratios)
        diff = (m[shares] - avg[shares]) * 100
        ranked = diff[blocks[FOCUS_BLOCK[d]]].sort_values(ascending=False)
        ranked = [strong_weak(words.get(c, c)) for c, v in ranked.items() if v > 0][:2]
        focus = ranked[0] if ranked else "no clear zone"
        second = ranked[1] if len(ranked) > 1 else ""
        if d == "passing":
            style, pp = style_diff.loc[a].idxmax(), float(style_diff.loc[a].max())
            if pp > 0:
                vword = f"{vword}, {style}"
        tops = []
        for block, cols in blocks.items():
            if block == "volume":
                continue
            col, pp = _top_positive(diff, cols)
            if pp > 0:
                tops.append(f"{strong_weak(words.get(col, col))} (+{pp:.0f}pp of {block.replace('_', ' ')}s)")
        vol_text = ", ".join(f"{c.replace('volume:', '')} {m[c]:.1f}/90 ({ratios[c]:+.0%})" for c in vol)
        desc = f"{np.mean(labels == a):.0%} of {ref['group']}. Per 90 vs group: {vol_text}. More of: " + \
               ("; ".join(tops) if tops else "nothing stands out") + "."
        out.append({"gender": ref["gender"], "group": ref["group"], "dimension": d, "archetype_id": a,
                    "name": f"{vword} {NOUN[d]}: {focus}", "second": second, "description": desc,
                    "share": round(float(np.mean(labels == a)), 4), "n_rows": int(np.sum(labels == a)),
                    "fingerprint": fingerprint(X, labels, a)})
    # same draft name twice in one gender x group x dimension -> add the second zone
    names = pd.Series([r["name"] for r in out])
    for r, dup in zip(out, names.duplicated(keep=False)):
        if dup and r["second"]:
            r["name"] = f"{r['name']} + {r['second']}"
        r.pop("second")
        r["draft_name"] = r["name"]
    return out


def draft_names(refs, words):
    """Draft table for every reference. words: {(gender, group): Series column -> plain-words definition}."""
    rows = []
    for (g, grp, _), ref in refs.items():
        rows += draft_one(ref, words[(g, grp)])
    return pd.DataFrame(rows)


def _read_csv():
    """The CSV with blank text kept as '' (not NaN), so edited text columns stay strings."""
    return pd.read_csv(NAMES_PATH, keep_default_na=False,
                       dtype={"name": str, "draft_name": str, "description": str, "fingerprint": str})


def update_csv(drafts, accept_changed=False):
    """Merge drafts into the CSV: new archetypes get the draft name; existing rows keep their (edited) name and
    description. Rows whose fingerprint changed keep the old fingerprint (so load_names refuses them) unless
    accept_changed=True. Returns the table written."""
    if NAMES_PATH.exists():
        old = _read_csv()
        merged = drafts.merge(old[KEYS + ["name", "description", "fingerprint"]], on=KEYS, how="left",
                              suffixes=("", "_old"))
        has_old = merged["name_old"].notna() & (merged["name_old"].astype(str).str.strip() != "")
        merged.loc[has_old, "name"] = merged.loc[has_old, "name_old"]
        merged.loc[has_old, "description"] = merged.loc[has_old, "description_old"]
        if not accept_changed:
            merged.loc[has_old, "fingerprint"] = merged.loc[has_old, "fingerprint_old"]
        drafts = merged.drop(columns=["name_old", "description_old", "fingerprint_old"])
    drafts = drafts.sort_values(KEYS).reset_index(drop=True)
    drafts.to_csv(NAMES_PATH, index=False)
    return drafts


def load_names(refs=None, words=None):
    """The names table, checked: no blank names, one row per archetype, and (with refs) every fingerprint still
    matches the current fit."""
    table = _read_csv()
    if table["name"].isna().any() or (table["name"].astype(str).str.strip() == "").any():
        raise ValueError("archetype_names.csv has blank names")
    if table.duplicated(KEYS).any():
        raise ValueError("archetype_names.csv has duplicated archetypes")
    if refs is not None:
        now = draft_names(refs, words)[KEYS + ["fingerprint"]]
        check = now.merge(table[KEYS + ["fingerprint"]], on=KEYS, how="left", suffixes=("", "_csv"))
        bad = check[check["fingerprint"] != check["fingerprint_csv"]]
        if len(bad):
            raise ValueError(f"{len(bad)} archetypes changed or missing since the names were written:\n{bad}")
    return table
