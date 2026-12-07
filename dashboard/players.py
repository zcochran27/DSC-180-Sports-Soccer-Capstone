"""Player-season rows for the dashboard: gold stats, archetypes, bio, team, conference and percentiles.

    con = common.connect()
    rows = players.load(con)                    # every Fall gold row 2021+, with bio / team / conference
    rows = players.add_percentiles(rows)        # pct_<stat> columns, 0-100 (null when the stat is null)

Percentiles rank a row against the REFERENCE POOL of its gender x position group: 2021-2025 seasons with at least
POOL_MINUTES minutes. A fixed pool keeps 2026 numbers stable while the 2026 season is still short, and stops
low-minute seasons from setting the scale. Stats where less is better are flipped so a high percentile is good.

Opponent strength (opponent_strength): the minutes-weighted average pre-match Elo of the teams a player faced in
their Fall games (opp_elo), and where that sits among the season's D1 teams' average Elo (opp_pct, 0-100): 80 means
the player's opponents were, on average, as strong as a team better than 80% of D1.
"""
import re

import numpy as np
import pandas as pd

from dashboard import stat_groups as sg

POOL_YEARS = (2021, 2025)
POOL_MINUTES = 900
DEFAULT_PHOTO = "ndplayer"          # Wyscout's placeholder silhouette: treated as "no photo"

ID_COLUMNS = ["player_id", "year", "gender", "group", "minutes", "matches", "matches_in_start", "team_id",
              "was_reconstructed", "minutes_band"]
ARCHETYPE_COLUMNS = [f"{d}_{s}" for d in ("offense", "defense", "passing")
                     for s in ("archetype", "archetype_id", "archetype_confidence")] + [
    "archetype_low_minutes", "archetype_source"]


def gold_sql(stats=None):
    stats = sg.gold_inputs() if stats is None else stats
    gold_cols = ", ".join([f'g."{c}"' for c in ID_COLUMNS + ARCHETYPE_COLUMNS]
                          + [f"g.{sg.column(s)} AS \"{s}\"" for s in stats])
    return f"""
    WITH conf AS (
        SELECT ts.team_id, st.year, min(c.name) AS conference
        FROM wyscout.team_seasons ts
        JOIN wyscout.season_terms st ON st.season_id = ts.season_id AND st.comp_id = ts.comp_id
        JOIN wyscout.competitions c ON c.comp_id = ts.comp_id
        WHERE st.term = 'Fall'
          AND c.name NOT ILIKE '%cup%' AND c.name NOT ILIKE '%tournament%' AND c.name NOT ILIKE '%championship%'
          AND c.name NOT ILIKE '%non-conference%'
        GROUP BY ALL
    )
    SELECT {gold_cols},
           p.short_name, p.first_name, p.last_name, p.height, p.weight, p.foot, p.birth_date,
           p.image_url AS photo, t.name AS team, t.image_url AS team_logo, conf.conference
    FROM wyscout.player_term_gold_stats g
    LEFT JOIN wyscout.players p ON p.player_id = g.player_id
    LEFT JOIN wyscout.teams t ON t.team_id = g.team_id
    LEFT JOIN conf ON conf.team_id = g.team_id AND conf.year = g.year
    WHERE g.term = 'Fall'
    """


def clean_conference(name):
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return None
    name = re.sub(r"^NCAA D1\s+", "", str(name))
    return re.sub(r"\s*\((W|M)\)$", "", name).strip()


def display_name(row):
    first, last, short = row.get("first_name"), row.get("last_name"), row.get("short_name")
    full = " ".join(str(x) for x in (first, last) if isinstance(x, str) and x.strip())
    return full or (short if isinstance(short, str) else str(row["player_id"]))


def load_raw(con, weights):
    """The raw (as recorded) version of every stat for every Fall gold row, with derived stats, percentiles and
    category scores computed the same way as the adjusted ones (raw values ranked against the raw values of the
    reference pool). Columns: player_id, year + raw_<stat>, raw_pct_<stat>, raw_score_<category>."""
    keys = ["player_id", "year", "gender", "group", "minutes"]
    cols = ", ".join([f'"{c}"' for c in keys] + [f'{sg.column(s, "raw")} AS "{s}"' for s in sg.gold_inputs()])
    rows = add_derived(con.execute(f"SELECT {cols} FROM wyscout.player_term_gold_stats WHERE term = 'Fall'").df())
    rows = add_category_scores(add_percentiles(rows), weights)        # the adjusted stats' weights
    shown = list(sg.STATS) + [f"pct_{s}" for s in sg.STATS] + [sg.score_column(c) for c in sg.CATEGORIES]
    return rows[["player_id", "year"] + shown].rename(columns={c: f"raw_{c}" for c in shown})


OPPONENT_SQL = """
    WITH games AS (          -- every Fall game of a player-season (the games its stats come from)
        SELECT s.player_id, s.year, s.gender, s.minutes,
               CASE WHEN m.home_team_id = s.team_id THEN m.away_team_elo ELSE m.home_team_elo END AS opp_elo
        FROM wyscout.player_match_adjusted_stats s JOIN wyscout.matches m ON m.match_id = s.match_id
        WHERE s.term = 'Fall' AND s.minutes > 0)
    SELECT player_id, year, any_value(gender) AS gender,
           sum(opp_elo * minutes) / sum(minutes) AS opp_elo, count(*) AS opp_games
    FROM games WHERE opp_elo IS NOT NULL GROUP BY player_id, year
"""

# Each D1 team's average pre-match Elo over its Fall games, per season: the scale opp_pct is read on.
TEAM_ELO_SQL = """
    WITH sides AS (
        SELECT m.match_id, m.season_id, m.comp_id, m.home_team_id AS team_id, m.home_team_elo AS elo FROM wyscout.matches m
        UNION ALL
        SELECT m.match_id, m.season_id, m.comp_id, m.away_team_id, m.away_team_elo FROM wyscout.matches m),
    d1 AS (SELECT DISTINCT team_id, year, gender FROM wyscout.player_term_gold_stats WHERE term = 'Fall')
    SELECT d1.gender, st.year, s.team_id, avg(s.elo) AS elo
    FROM sides s
    JOIN wyscout.season_terms st ON st.season_id = s.season_id AND st.comp_id = s.comp_id
    JOIN d1 ON d1.team_id = s.team_id AND d1.year = st.year
    WHERE st.term = 'Fall' AND s.elo IS NOT NULL
    GROUP BY ALL
"""


def opponent_strength(con):
    """player_id, year, opp_elo (minutes-weighted average opponent Elo), opp_pct (0-100 among the season's D1
    teams of the same gender), opp_games."""
    opp = con.execute(OPPONENT_SQL).df()
    teams = con.execute(TEAM_ELO_SQL).df()
    opp["opp_pct"] = np.nan
    for (g, y), scale in teams.groupby(["gender", "year"]):
        at = (opp["gender"] == g) & (opp["year"] == y)
        elos = np.sort(scale["elo"].to_numpy())
        opp.loc[at, "opp_pct"] = 100 * np.searchsorted(elos, opp.loc[at, "opp_elo"].to_numpy()) / len(elos)
    opp["opp_pct"] = opp["opp_pct"].round().astype("Int64")
    opp["opp_elo"] = opp["opp_elo"].round()
    return opp.drop(columns="gender")


def load(con):
    """Every Fall gold row with bio, team, conference and opponent strength."""
    rows = con.execute(gold_sql()).df()
    rows = rows.merge(opponent_strength(con), on=["player_id", "year"], how="left", validate="one_to_one")
    rows["name"] = rows.apply(display_name, axis=1)
    rows["conference"] = rows["conference"].map(clean_conference)
    photo = rows["photo"].astype("string")
    rows["photo"] = photo.where(~photo.fillna(DEFAULT_PHOTO).str.contains(DEFAULT_PHOTO), None)
    for c in ("height", "weight"):                       # 0 = unknown in Wyscout
        rows[c] = rows[c].where(rows[c] > 0)
    rows["foot"] = rows["foot"].where(~rows["foot"].isin(["", "unknown"]))
    return add_derived(rows.drop(columns=["first_name", "last_name", "short_name"]))


def add_derived(rows):
    """The DERIVED ratio stats (shots on target %, dribble success %, risky-pass share, phase shares). A ratio is
    null when the season has fewer than min_den events in the denominator (counts = per-90 x minutes / 90)."""
    rows = rows.copy()
    for name, d in sg.DERIVED.items():
        num = rows[d["num"]].sum(axis=1, min_count=1)
        den = rows[d["den"]].sum(axis=1, min_count=1)
        enough = den * rows["minutes"] / 90 >= d["min_den"]
        value = num / den * d["scale"]
        if d.get("invert"):
            value = d["scale"] - value
        rows[name] = value.where(enough & (den > 0))
    return rows


def percentile_of(pool, values):
    """Percentile (0-100) of each value within the sorted pool; ties get the middle rank. NaN -> NaN."""
    pool = np.sort(pool[~np.isnan(pool)])
    out = np.full(len(values), np.nan)
    if len(pool) == 0:
        return out
    ok = ~np.isnan(values)
    lo = np.searchsorted(pool, values[ok], side="left")
    hi = np.searchsorted(pool, values[ok], side="right")
    out[ok] = (lo + hi) / 2 / len(pool) * 100
    return out


def reference_pool(rows):
    return rows["year"].between(*POOL_YEARS) & (rows["minutes"] >= POOL_MINUTES)


def add_percentiles(rows, stats=None):
    """pct_<stat> for every stat, within gender x group against the reference pool."""
    stats = list(sg.STATS) if stats is None else stats
    rows = rows.copy()
    in_pool = reference_pool(rows)
    pct = {f"pct_{s}": np.full(len(rows), np.nan) for s in stats}
    for _, idx in rows.groupby(["gender", "group"]).indices.items():
        part = rows.iloc[idx]
        pool_mask = in_pool.iloc[idx].to_numpy()
        for s in stats:
            v = part[s].to_numpy(dtype=float)
            p = percentile_of(v[pool_mask], v)
            if sg.STATS[s]["direction"] == "lower":
                p = 100 - p
            pct[f"pct_{s}"][idx] = p
    # rounded down, so 100 means "at or above every pool season", not "above 99.5% of them"
    return pd.concat([rows, np.floor(pd.DataFrame(pct, index=rows.index))], axis=1)


def _spearman(a, b):
    ok = a.notna() & b.notna()
    return a[ok].rank().corr(b[ok].rank()) if ok.sum() > 30 else np.nan


def _stability_factor(r):
    r = -1.0 if r is None or np.isnan(r) else r
    return next(f for cut, f in sg.STABILITY_STEPS if r >= cut)


def index_weights(rows):
    """Weights of each position x category index from the coach tiers (stat_groups.TIERS) and the reference pool:
    {position: {category: {stat: {"weight", "tier", "stability", "twins"}}}}, weights summing to 1 per index.
    Stats with tier 0 are not in the index and are left out."""
    pool = rows[reference_pool(rows)]
    keys = ["gender", "group", "player_id", "year"]
    stats = sorted({s for cats in sg.TIERS.values() for st in cats.values() for s in st})
    nxt = pool[keys + stats].assign(year=pool["year"] - 1)
    pairs = pool[keys + stats].merge(nxt, on=keys, suffixes=("", "_next"))
    out = {}
    for pos, cats in sg.TIERS.items():
        part, pp = pool[pool["group"] == pos], pairs[pairs["group"] == pos]
        out[pos] = {}
        for cat in cats:
            names = sg.in_index(pos, cat)
            corr = part[names].rank().corr().abs()
            info, raw = {}, {}
            for s in names:
                stab = np.nanmean([_spearman(pp.loc[pp["gender"] == g, s], pp.loc[pp["gender"] == g, f"{s}_next"])
                                   for g in pp["gender"].unique()])
                twins = [o for o in names if o != s and corr.loc[s, o] > sg.TWIN_R]
                raw[s] = sg.TIERS[pos][cat][s] * _stability_factor(stab) / (1 + sg.TWIN_SPLIT * len(twins))
                info[s] = {"tier": sg.TIERS[pos][cat][s], "stability": None if np.isnan(stab) else round(float(stab), 2),
                           "twins": twins}
            total = sum(raw.values())
            out[pos][cat] = {s: {**info[s], "weight": round(raw[s] / total, 4)} for s in names}
    return out


def add_category_scores(rows, weights):
    """score_<category> = weighted mean of the percentiles of the stats in the position's index (index_weights).
    A stat the row has no value for is left out and the other weights are rescaled; rounded down. Needs the pct_
    columns from add_percentiles. Null when the position has no such category."""
    rows = rows.copy()
    for cat in sg.CATEGORIES:
        score = pd.Series(np.nan, index=rows.index)
        for pos, cats in weights.items():
            if cat not in cats:
                continue
            mask = (rows["group"] == pos).to_numpy()
            w = pd.Series({s: v["weight"] for s, v in cats[cat].items()})
            pct = rows.loc[mask, [f"pct_{s}" for s in w.index]].to_numpy(dtype=float)
            ww = np.where(np.isnan(pct), 0.0, w.to_numpy())
            total = ww.sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                score[mask] = np.where(total > 0, np.nansum(pct * ww, axis=1) / total, np.nan)
        rows[sg.score_column(cat)] = np.floor(score)
    return rows


def pool_medians(rows, stats=None):
    """Median of every stat in each gender x group reference pool (the 50th-percentile ring is drawn at 50, but
    the per-90 medians go in the radar tooltips)."""
    stats = list(sg.STATS) if stats is None else stats
    pool = rows[reference_pool(rows)]
    return pool.groupby(["gender", "group"])[stats].median()
