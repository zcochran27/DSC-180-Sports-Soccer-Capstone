"""Build the schema docs for the MotherDuck database (MOTHERDUCK_DB, schema wyscout) from the live database.

Writes
  docs/schema_map.html   interactive map (open in a browser): tables by layer, inferred joins, keys, all columns
  docs/SCHEMA.md         the same joins as Mermaid ER diagrams, which GitHub renders, plus a table of every table

The database declares no foreign keys, so joins are inferred from shared id columns (see target()). A table that
is not listed in LAYERS goes at the end of the last column of the map; add it to LAYERS to place it properly.

From a notebook:
    from low_minute_player_analysis.common import connect
    from schema_docs import build
    build.build(connect())
"""
import datetime
import json
import os
from pathlib import Path

DATABASE, SCHEMA = os.getenv("MOTHERDUCK_DB", "wyscout_dev"), "wyscout"
TEMPLATE = Path(__file__).with_name("schema_map_template.html")
OUT_DIR = Path(__file__).resolve().parent.parent / "docs"

# map columns, left to right in the order the data is built
LAYERS = [
    ["Reference", ["competitions", "seasons", "season_terms", "rounds", "areas", "teams", "players", "coaches",
                   "referees", "dim_event_types", "dim_event_tags"]],
    ["Matches", ["matches", "match_lineups", "match_formations", "match_coaches", "match_referees", "team_seasons",
                 "player_seasons"]],
    ["Events", ["events", "event_tags", "possessions"]],
    ["Derived", ["event_phases", "phases", "chances", "chance_events", "event_clusters", "cluster_definitions",
                 "duel_outcome_probs", "pass_completion_probs", "vaep_values"]],
    ["Stats & ops", ["team_match_stats", "player_match_stats", "team_season_stats", "player_season_stats",
                     "team_term_stats", "player_term_stats", "team_match_phase_stats", "team_match_phase_transitions",
                     "player_match_phase_stats", "team_season_phase_stats", "player_season_phase_stats",
                     "team_match_vaep_stats", "player_match_vaep_stats", "team_term_vaep_stats",
                     "player_term_vaep_stats", "player_match_adjusted_stats", "player_term_gold_stats",
                     "stat_formulas", "ingest_log"]],
]

# repo folder that writes the table; the rest come from the Wyscout loader (DEFAULT_SOURCE)
SOURCES = {
    "phases": "phases_of_play", "event_phases": "phases_of_play", "team_match_phase_stats": "phases_of_play",
    "team_match_phase_transitions": "phases_of_play", "player_match_phase_stats": "phases_of_play",
    "team_season_phase_stats": "phases_of_play", "player_season_phase_stats": "phases_of_play",
    "chances": "chance_origins", "chance_events": "chance_origins",
    "event_clusters": "event_clustering", "cluster_definitions": "event_clustering",
    "duel_outcome_probs": "duel_outcome_prediction", "pass_completion_probs": "pass_completion_prediction",
    "vaep_values": "vaep", "team_match_vaep_stats": "vaep", "player_match_vaep_stats": "vaep",
    "team_term_vaep_stats": "vaep", "player_term_vaep_stats": "vaep",
    "player_match_adjusted_stats": "gold_stats", "player_term_gold_stats": "gold_stats",
}
DEFAULT_SOURCE = "wyscout"

TEAM_COLS = {"team_id", "home_team_id", "away_team_id", "winner_team_id", "opponent_team_id", "team_in_possession_id",
             "team_out_id", "next_phase_team_id", "current_team_id", "parent_team_id", "origin_team_id"}
PLAYER_COLS = {"player_id", "shot_player_id", "origin_player_id", "turnover_player_id", "turnover_starter_id",
               "pass_recipient_id", "shot_goalkeeper_id", "ground_duel_opponent_id", "aerial_duel_opponent_id",
               "infraction_opponent_id"}
EVENT_COLS = {"event_id", "first_event_id", "last_event_id", "origin_event_id", "related_event_id",
              "root_shot_event_id", "last_shot_event_id", "linked_event_id"}
# tables whose ids are only unique within a match: their joins also use match_id
MATCH_SCOPED = {"events", "possessions", "phases", "chances"}

# Mermaid diagrams for SCHEMA.md: (title, tables). Kept small so each one reads on GitHub.
DIAGRAMS = [
    ("Matches and events", ["competitions", "seasons", "teams", "players", "matches", "match_lineups", "events",
                            "event_tags", "possessions"]),
    ("Derived tables", ["matches", "events", "possessions", "phases", "event_phases", "chances", "chance_events",
                        "event_clusters", "cluster_definitions"]),
    ("Expected outcome models", ["matches", "events", "duel_outcome_probs", "pass_completion_probs"]),
    ("Phase-of-play stats", ["matches", "seasons", "teams", "players", "phases", "team_match_phase_stats",
                             "team_match_phase_transitions", "player_match_phase_stats", "team_season_phase_stats",
                             "player_season_phase_stats"]),
    ("VAEP", ["matches", "events", "seasons", "competitions", "teams", "players", "vaep_values",
              "team_match_vaep_stats", "player_match_vaep_stats", "team_term_vaep_stats", "player_term_vaep_stats"]),
    ("Other stats", ["matches", "seasons", "competitions", "teams", "players", "team_match_stats",
                     "player_match_stats", "team_season_stats", "player_season_stats", "team_term_stats",
                     "player_term_stats"]),
    ("Recruiting tables", ["matches", "seasons", "teams", "players", "player_match_stats",
                           "player_match_adjusted_stats", "player_term_gold_stats"]),
]

TABLES_SQL = """
SELECT table_name, estimated_size FROM duckdb_tables() WHERE database_name = ? AND schema_name = ?"""
PK_SQL = """
SELECT table_name, constraint_column_names FROM duckdb_constraints()
WHERE database_name = ? AND schema_name = ? AND constraint_type = 'PRIMARY KEY'"""
COLUMNS_SQL = """
SELECT table_name, column_name, data_type FROM duckdb_columns()
WHERE database_name = ? AND schema_name = ? ORDER BY table_name, column_index"""


def target(table, col):
    """The table a column points at, or None."""
    if col == "match_id":
        return "matches"
    if col in TEAM_COLS:
        return "teams"
    if col in PLAYER_COLS:
        return "players"
    simple = {"season_id": "seasons", "comp_id": "competitions", "area_id": "areas", "birth_area_id": "areas",
              "passport_area_id": "areas", "coach_id": "coaches", "referee_id": "referees", "round_id": "rounds",
              "type_id": "dim_event_types", "cluster_id": "cluster_definitions", "possession_id": "possessions",
              "origin_possession_id": "possessions", "phase_id": "phases"}
    if col in simple:
        return simple[col]
    if col == "tag" and table == "event_tags":
        return "dim_event_tags"
    if col == "shot_event_id":
        return "chances" if table == "chance_events" else "events"
    if col in EVENT_COLS:
        return "events"
    return None


def _short_type(t):
    return (t.replace("VARCHAR", "text").replace("BIGINT", "int64").replace("INTEGER", "int")
            .replace("DOUBLE", "double").replace("BOOLEAN", "bool").replace("TIMESTAMP WITH TIME ZONE", "timestamptz")
            .lower())


def read_schema(con):
    """{table: {rows, pk, cols: [[name, type], ...]}} from the live database."""
    tabs = con.execute(TABLES_SQL, [DATABASE, SCHEMA]).fetchall()
    pks = {t: list(c) for t, c in con.execute(PK_SQL, [DATABASE, SCHEMA]).fetchall()}
    cols = {}
    for t, c, ty in con.execute(COLUMNS_SQL, [DATABASE, SCHEMA]).fetchall():
        cols.setdefault(t, []).append([c, _short_type(ty)])
    return {t: {"rows": int(n or 0), "pk": pks.get(t, []), "cols": cols.get(t, [])} for t, n in sorted(tabs)}


def infer_edges(tables):
    """One edge per (referencing table, referenced table) with the join columns."""
    edges = {}
    for t, info in tables.items():
        names = [c for c, _ in info["cols"]]
        for c in names:
            to = target(t, c)
            if to is None or to == t or to not in tables:
                continue
            edges.setdefault((t, to), []).append(c)
    out = []
    for (t, to), cs in edges.items():
        if to in MATCH_SCOPED and "match_id" in [c for c, _ in tables[t]["cols"]] and "match_id" not in cs:
            cs = ["match_id"] + cs
        out.append({"from": t, "to": to, "cols": list(dict.fromkeys(cs))})
    return out


def layers_for(tables):
    """LAYERS limited to existing tables; unlisted tables go at the end of the last column."""
    listed = {t for _, ts in LAYERS for t in ts}
    layers = [[name, [t for t in ts if t in tables]] for name, ts in LAYERS]
    layers[-1][1] += [t for t in tables if t not in listed]
    return layers


def write_html(tables, edges, out_dir=OUT_DIR, today=None):
    data = {"tables": tables, "layers": layers_for(tables), "sources": SOURCES, "edges": edges}
    page = (TEMPLATE.read_text(encoding="utf-8")
            .replace("__SCHEMA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
            .replace("__DATE__", today).replace("__N__", str(len(tables))))
    head = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n</head>\n<body>\n')
    path = Path(out_dir) / "schema_map.html"
    path.write_text(head + page + "\n</body>\n</html>\n", encoding="utf-8")
    return path


def _mermaid_type(t):
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in t).strip("_") or "value"


def mermaid(tables, edges, names):
    """A Mermaid erDiagram of these tables: key columns only, one relationship per inferred join."""
    names = [n for n in names if n in tables]
    shown = set(names)
    rel = [e for e in edges if e["from"] in shown and e["to"] in shown]
    lines = ["erDiagram"]
    for e in rel:
        label = ", ".join(c for c in e["cols"] if c != "match_id" or len(e["cols"]) == 1)
        lines.append(f'    {e["to"]} ||--o{{ {e["from"]} : "{label}"')
    for n in names:
        info = tables[n]
        fk = {c for e in rel if e["from"] == n for c in e["cols"]}
        keys = [(c, t) for c, t in info["cols"] if c in info["pk"] or c in fk]
        lines.append(f"    {n} {{")
        for c, t in keys:
            mark = " PK" if c in info["pk"] else " FK"
            lines.append(f"        {_mermaid_type(t)} {c}{mark}")
        lines.append(f"        etc plus_{len(info['cols']) - len(keys)}_more_columns")
        lines.append("    }")
    return "\n".join(lines)


def write_markdown(tables, edges, out_dir=OUT_DIR, today=None):
    layer_of = {t: name for name, ts in layers_for(tables) for t in ts}
    md = [f"# Database schema: `{DATABASE}.{SCHEMA}`", "",
          f"Generated {today} from the live database by `schema_docs/build.py`. "
          f"For the interactive version (every table, every column, click to see joins) open "
          f"[`schema_map.html`](schema_map.html) in a browser after cloning.", "",
          "The database declares no foreign keys, so the links below are inferred from shared id columns: "
          "`match_id` -> matches, any `*team_id` -> teams, player-like ids -> players, `(match_id, event_id)` -> "
          "events, and so on. Diagrams show key columns only.", ""]
    for title, names in DIAGRAMS:
        md += [f"## {title}", "", "```mermaid", mermaid(tables, edges, names), "```", ""]
    md += ["## All tables", "", "| Layer | Table | Rows (est.) | Columns | Primary key | Written by |",
           "|---|---|---:|---:|---|---|"]
    for name, ts in layers_for(tables):
        for t in ts:
            info = tables[t]
            pk = ", ".join(info["pk"]) or "none"
            md.append(f"| {layer_of[t]} | `{t}` | {info['rows']:,} | {len(info['cols'])} | `{pk}` | "
                      f"{SOURCES.get(t, DEFAULT_SOURCE)} |")
    path = Path(out_dir) / "SCHEMA.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return path


def build(con, out_dir=OUT_DIR):
    """Read the live schema and write docs/schema_map.html and docs/SCHEMA.md. Returns the two paths."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    today = datetime.date.today().strftime("%d %b %Y")
    tables = read_schema(con)
    edges = infer_edges(tables)
    paths = write_html(tables, edges, out_dir, today), write_markdown(tables, edges, out_dir, today)
    print(f"{len(tables)} tables, {len(edges)} joins -> {paths[0]}, {paths[1]}")
    return paths
