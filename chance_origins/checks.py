"""Checks used by the notebook: a sample summary, hand-trace tables and database coverage checks.

There is no ground-truth label for chance origins, so the output is checked by tracing chances back through
the events by hand (trace) and by consistency checks (sample_summary, database_checks).
"""
import pandas as pd

from chance_origins import store
from chance_origins.detect import CATEGORIES, TURNOVERS


def sample_match_ids(con, n=60):
    """A fixed, spread-out sample of matches with events (same every run)."""
    return [int(r[0]) for r in con.execute(
        "SELECT match_id FROM wyscout.possessions GROUP BY 1 ORDER BY hash(match_id) LIMIT ?", [n]).fetchall()]


def sample_summary(events, chances):
    """Headline numbers for a set of matches."""
    shots = int(((events["type_primary"] == "shot")).sum())
    open_shots = chances.loc[~chances["is_own_goal"], "n_shots_in_chain"]
    turnovers = chances[chances["turnover"]]
    return pd.Series({
        "matches": events["match_id"].nunique(),
        "shots (incl. penalty rebounds)": shots,
        "chances": len(chances),
        "chances per match": round(len(chances) / max(events["match_id"].nunique(), 1), 1),
        "shots folded in as rebounds (%)": round(100 * (open_shots.sum() - len(open_shots)) / max(shots, 1), 1),
        "shots dropped (penalty context)": shots - int(open_shots.sum()),
        "own goals": int(chances["is_own_goal"].sum()),
        "chances without an origin": int(chances["origin_event_id"].isna().sum()),
        "turnover chances (%)": round(100 * chances["turnover"].mean(), 1),
        "turnover: player who lost it known (%)": round(100 * turnovers["turnover_player_id"].notna().mean(), 1),
        "turnover: player who won it known (%)": round(100 * turnovers["turnover_starter_id"].notna().mean(), 1),
    })


def category_table(chances):
    """Chances, share, xG and goals per origin category."""
    g = chances.groupby("origin_category")
    out = pd.DataFrame({"chances": g.size(), "xg": g["chance_xg"].sum().round(2),
                        "goals": g["chance_goal"].sum()}).reindex(CATEGORIES).fillna(0)
    out["share_%"] = (100 * out["chances"] / out["chances"].sum()).round(1)
    out["xg_per_chance"] = (out["xg"] / out["chances"]).round(3)
    return out


def trace(events, chances, chance_events, n_per_category=2, before=3, seed=1):
    """Event sequences to check by hand: for n chances per category, the `before` event numbers before the
    origin and every event of the chance. One table, one block of rows per chance."""
    ev = events.set_index(["match_id", "event_id"])
    blocks = []
    for cat in CATEGORIES:
        picked = chances[chances["origin_category"] == cat]
        for _, c in picked.sample(min(n_per_category, len(picked)), random_state=seed).iterrows():
            origin = ev.loc[(c["match_id"], c["origin_event_id"])]
            m = events[(events["match_id"] == c["match_id"]) & (events["period"] == origin["period"])]
            pre = m[(m["event_num"] >= origin["event_num"] - before) & (m["event_num"] < origin["event_num"])].copy()
            pre["role"] = "before"
            inside = chance_events[(chance_events["match_id"] == c["match_id"])
                                   & (chance_events["shot_event_id"] == c["shot_event_id"])]
            win = m[m["event_id"].isin(inside["event_id"])].copy()
            flags = inside.set_index("event_id")
            win["role"] = ["ORIGIN" if flags.loc[e, "is_origin"] else "SHOT" if flags.loc[e, "is_shot"]
                           else flags.loc[e, "side"] for e in win["event_id"]]
            win["touch"] = [flags.loc[e, "counts_as_touch"] for e in win["event_id"]]
            block = pd.concat([pre, win])
            block.insert(0, "chance", f"{cat} | match {c['match_id']} shot {c['shot_event_id']} | "
                                      f"lost {c['turnover_player_id']} won {c['turnover_starter_id']}")
            blocks.append(block[["chance", "role", "event_num", "team_id", "player_id", "type_primary",
                                 "possession_id", "possession_team_id", "touch"]])
    return pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame()


def database_checks(con):
    """Coverage checks after store.run_matches. Each value should be 0 unless the name says otherwise."""
    have = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables "
                                      "WHERE table_schema='wyscout'").fetchall()}
    if "chances" not in have:
        return pd.Series({"chances table exists": 0})
    q = lambda sql: con.execute(sql).fetchone()[0]
    return pd.Series({
        "matches with events": q("SELECT count(DISTINCT match_id) FROM wyscout.events"),
        "matches processed (ingest_log)": q("SELECT count(*) FROM wyscout.ingest_log WHERE entity='chances' AND status='ok'"),
        "chances": q("SELECT count(*) FROM wyscout.chances"),
        "chance_events": q("SELECT count(*) FROM wyscout.chance_events"),
        "matches with events but NULL team chance stats": len(store.stale_matches(con)),
        "team rows: chances != opponent chances_against": q("""
            SELECT count(*) FROM wyscout.team_match_stats a JOIN wyscout.team_match_stats b
              ON a.match_id = b.match_id AND a.team_id <> b.team_id
            WHERE a.total_chances IS NOT NULL AND a.total_chances <> b.total_chances_against"""),
        "chances without an origin": q("SELECT count(*) FROM wyscout.chances WHERE origin_event_id IS NULL"),
        # per 90 on the API's basis: average * tagged minutes / 90 = total (5% slack: API averages are rounded)
        "player rows: per-90 off by more than 5%": q("""
            SELECT count(*) FROM wyscout.player_match_stats
            WHERE total_minutes_tagged > 0 AND total_chances_involved > 0
              AND abs(average_chances_involved * total_minutes_tagged / 90 - total_chances_involved)
                  > 0.05 * total_chances_involved"""),
    })


def turnover_table(chances):
    """How often the losing / winning player is known, per turnover category and origin side."""
    t = chances[chances["origin_category"].isin(TURNOVERS)].copy()
    t["origin_side"] = (t["origin_team_id"] == t["team_id"]).map({True: "attacking", False: "defending"})
    return t.groupby(["origin_category", "origin_side"]).agg(
        chances=("turnover", "size"),
        lost_known_pct=("turnover_player_id", lambda s: round(100 * s.notna().mean(), 1)),
        won_known_pct=("turnover_starter_id", lambda s: round(100 * s.notna().mean(), 1)))
