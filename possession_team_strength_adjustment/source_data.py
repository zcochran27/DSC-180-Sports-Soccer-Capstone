"""Read-only export from the source database into the local player-match tables (notebook 00).

export_fresh_data() pulls the fixtures and player-match rows, rebuilds pre-match Elo locally, cleans
the rows (data.clean) and saves results/v2/player_match_{gender}.parquet with a manifest. Raw exports
and an audit file go to results/v2/source_exports/.
"""
import contextlib
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path

import duckdb
from dotenv import load_dotenv

from possession_team_strength_adjustment import data
from possession_team_strength_adjustment.data import frame_fingerprint
from possession_team_strength_adjustment.rating_history import prematch_history, attach_history
from possession_team_strength_adjustment.stats import STATS


MATCH_SQL = """
SELECT ma.match_id, ma.date_utc, t.year, c.gender,
       ma.home_team_id, ma.away_team_id, ma.home_score, ma.away_score
FROM wyscout.matches ma
JOIN wyscout.season_terms t ON ma.season_id=t.season_id AND ma.comp_id=t.comp_id
JOIN wyscout.competitions c ON c.comp_id=ma.comp_id
WHERE t.term='Fall' AND t.kind='regular' AND ma.status='Played' AND c.gender=?
ORDER BY ma.date_utc, ma.match_id
"""


def connect_source():
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    token = os.getenv("MOTHERDUCK_TOKEN")
    if not token:
        raise RuntimeError("No configured source credential")
    cache = data.RESULTS_DIR / "v2" / "duckdb_extensions"
    cache.mkdir(parents=True, exist_ok=True)
    # Do not put the secret into a connection URL or log it in exceptions.
    previous = os.environ.get("motherduck_token")
    os.environ["motherduck_token"] = token
    try:
        return duckdb.connect("md:" + os.getenv("MOTHERDUCK_DB", "wyscout_dev"),
                              config={"extension_directory": str(cache.resolve())})
    finally:
        if previous is None:
            os.environ.pop("motherduck_token", None)
        else:
            os.environ["motherduck_token"] = previous


def extract_gender(con, gender, stats=STATS):
    if gender not in {"female", "male"}:
        raise ValueError("gender must be female or male")
    columns = {row[0] for row in con.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_schema='wyscout' AND table_name='matches'"
    ).fetchall()}
    matches = con.execute(MATCH_SQL, [gender]).df()
    history, provenance = prematch_history(matches)
    raw = data.load_raw(con, gender, stats)
    raw = attach_history(raw, history)
    cleaned, counts, ledger = data.clean(raw, stats, return_ledger=True)
    cleaned.attrs["rating_provenance"] = provenance
    cleaned.attrs["source"] = {"extracted_at_utc": datetime.now(timezone.utc).isoformat(),
                               "neutral_flag_available": "is_neutral" in columns,
                               "tuned_elo_provenance": "not_used_no_tuning_window_recorded",
                               "gender_scope": "fixture_competition_not_player_record",
                               "player_gender_mismatch_rows": int((raw.player_record_gender.notna()
                                                                    & raw.gender.ne(raw.player_record_gender)).sum())}
    digest = frame_fingerprint(raw)[:12]
    export = data.RESULTS_DIR / "v2" / "source_exports" / f"{gender}_{digest}"
    export.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(export / "raw_player_matches.parquet", index=False)
    matches.to_parquet(export / "rating_fixtures.parquet", index=False)
    history.to_parquet(export / "prematch_ratings.parquet", index=False)
    ledger.to_parquet(export / "exclusion_ledger.parquet", index=False)
    report = {"gender": gender, "raw_rows": len(raw), "clean_rows": len(cleaned),
              "clean_matches": int(cleaned.match_id.nunique()), "counts": counts,
              "raw_missing_by_stat": {stat: int(raw[stat].isna().sum()) for stat in stats},
              "rating_provenance": provenance, "source": cleaned.attrs["source"],
              "source_fingerprint": frame_fingerprint(raw),
              "limitations": ["Neutral venue information is absent unless explicitly supplied upstream.",
                              "Regular-season tournament exclusion uses the documented approximate date rule.",
                              "Rating warm-up counts describe recorded source history, not all lifetime games."]}
    (export / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    path = data.save_table(cleaned, gender)
    print(f"{gender}: {len(raw):,} source rows -> {len(cleaned):,} clean rows; {path}", flush=True)
    return report


def export_fresh_data(genders=("female", "male"), stats=STATS):
    """Export and save each gender. stats: the stat columns to export (default STATS; add
    stats.CHANCE_STATS for the chance stats). Returns 0 on success, 1 on failure (driver details suppressed)."""
    stage = "connect"
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            con = connect_source()
            try:
                for gender in genders:
                    stage = "extract_" + gender
                    extract_gender(con, gender, stats)
            finally:
                con.close()
    except Exception as error:
        # Driver errors may contain credential material. Never dump connection traces.
        print(f"Source extraction failed at {stage}: {type(error).__name__}. Driver details suppressed.")
        return 1
    return 0
