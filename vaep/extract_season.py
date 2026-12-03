"""Read-only export of one more season (men's Fall 2025) in the same format as vaep/extract_multiseason.py.

Same columns, same inclusion rules (men's D1, regular season, Played, Regular duration, >= 800 events,
both halves present). Writes local Parquet + a manifest under vaep/data/raw/<name>/ so that
vaep.build_multiseason.run(raw, output) can convert it unchanged. Nothing is written to MotherDuck.

    from vaep import extract_season
    extract_season.export_season(year=2025, term="Fall")
"""
import json
import os
from datetime import date
from pathlib import Path

from vaep.extract_multiseason import EVENT_COLUMNS, file_hash, query_rows

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "vaep" / "data" / "raw"


def scope_sql(year, term):
    return f"""SELECT DISTINCT m.match_id, m.comp_id, m.season_id, m.date_utc::VARCHAR date_utc,
 m.status, m.duration, m.home_team_id, m.away_team_id, m.home_score, m.away_score,
 c.name competition_name, st.year, st.term
FROM wyscout_dev.wyscout.matches m
JOIN wyscout_dev.wyscout.season_terms st USING(season_id, comp_id)
JOIN wyscout_dev.wyscout.competitions c USING(comp_id)
WHERE st.year = {int(year)} AND st.term = '{term}' AND st.kind = 'regular'
 AND c.gender = 'male' AND c.division_level = 1 AND m.status = 'Played'"""


def manifest_sql(year, term):
    return f"""WITH scope AS ({scope_sql(year, term)}), counts AS (
 SELECT e.match_id, count(*) expected_rows, count_if(e.period = '1H') first_half,
 count_if(e.period = '2H') second_half FROM wyscout_dev.wyscout.events e
 JOIN scope s USING(match_id) GROUP BY e.match_id)
SELECT s.*, n.expected_rows FROM scope s JOIN counts n USING(match_id)
WHERE s.duration = 'Regular' AND n.expected_rows >= 800 AND n.first_half > 0 AND n.second_half > 0
ORDER BY s.year, s.term, s.date_utc, s.match_id"""


def connect():
    import duckdb
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
    token = os.environ.get("MOTHERDUCK_TOKEN") or os.environ.get("motherduck_token")
    if not token:
        raise RuntimeError("No MOTHERDUCK_TOKEN in the environment or .env")
    os.environ["motherduck_token"] = token
    return duckdb.connect("md:wyscout_dev")


def export_season(year=2025, term="Fall", name=None):
    """Export one season's events to vaep/data/raw/<name>/. Skips the export if it is already verified."""
    import pyarrow.parquet as pq
    name = name or f"men{year}_{term.lower()}"
    output = RAW / name
    output.mkdir(parents=True, exist_ok=True)
    events_file = output / f"events_{year}_{term.lower()}.parquet"
    marker = events_file.with_name(events_file.name + ".verified.json")
    if events_file.exists() and marker.exists():
        print(f"Already exported: {events_file}")
        return output

    con = connect()
    try:
        games = query_rows(con, manifest_sql(year, term))
        for g in games:
            g["split"] = "test"          # not used by the season folds; build_multiseason expects the key
            for key in ("match_id", "comp_id", "season_id", "home_team_id", "away_team_id"):
                g[key] = str(g[key])
        manifest = dict(scope=f"All eligible men NCAA D1 {term} {year}", extracted_on=date.today().isoformat(),
                        scope_sql=scope_sql(year, term), manifest_sql=manifest_sql(year, term),
                        inclusion="Played regular-duration matches; >=800 stored events; both regulation halves",
                        matches=games, split="not used (oof_scoring season folds)")
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")

        expected = sum(int(g["expected_rows"]) for g in games)
        ids = ",".join(str(int(g["match_id"])) for g in games)
        query = (f"SELECT {','.join(EVENT_COLUMNS)} FROM wyscout_dev.wyscout.events "
                 f"WHERE match_id IN ({ids}) ORDER BY match_id, event_id")
        partial = output / (events_file.name + ".partial")
        print(f"Exporting {term} {year}: {len(games):,} matches; {expected:,} events")
        con.execute(f"COPY ({query}) TO '{str(partial).replace(chr(39), chr(39) * 2)}' "
                    "(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 20000)")
        actual = pq.ParquetFile(partial).metadata.num_rows
        if actual != expected:
            raise ValueError(f"Export row count mismatch: {actual} vs {expected}")
        partial.replace(events_file)
        marker.write_text(json.dumps(dict(file=events_file.name, year=year, term=term, matches=len(games),
                                          expected_rows=expected, sha256=file_hash(events_file)), indent=2))
    finally:
        con.close()
    print(f"Exported {events_file}")
    return output
