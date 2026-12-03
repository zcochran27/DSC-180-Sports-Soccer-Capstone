"""Write the duel probabilities to MotherDuck as their own table (user: separate tables keyed by event_id, not
columns on wyscout.events, so an events reload cannot wipe them).

wyscout.duel_outcome_probs   one row per ground-duel EVENT ROW: the defender's row and the attacker's row of a
                             duel each get the same probabilities (read from their own side).
    match_id, event_id          join to wyscout.events
    duel_role                   'defender' (defensive_duel row) / 'attacker' (offensive_duel or dribble row)
    related_event_id            the other row of the same duel (NULL when there is none)
    p_beat, p_recovered, p_stopped   defender's view: beaten / recovered the ball / stopped the attacker
                                     (attacker's view: beat the defender / dispossessed / stopped)
    source                      'out_of_fold' (2021-2025 Fall regular cohort) or 'fold_average' (every other match:
                                scored with the mean of the 5 fold models)
    gender, model_version

    rows = store.build_rows(con)          # cohort parquet + scored rest; saved to results/db_rows_duels.parquet
    store.write(con, rows)                # CREATE OR REPLACE + chunked insert
    store.validate(con)
"""
import pandas as pd

from duel_outcome_prediction import config, pipeline, scoring
from duel_outcome_prediction.model import PROB_COLUMNS

TABLE = "duel_outcome_probs"
MODEL_VERSION = "duel-outcome-lgbm-v1 (x, y, phase_before, dist_30s, dist_ratio_30v60, delta_x_30s, att_duel_type)"
ROWS_PATH = config.RESULTS_DIR / "db_rows_duels.parquet"
COLUMNS = ["match_id", "event_id", "duel_role", "related_event_id"] + PROB_COLUMNS + ["source", "gender",
                                                                                       "model_version"]
DDL = f"""
CREATE OR REPLACE TABLE wyscout.{TABLE} (
    match_id BIGINT, event_id BIGINT, duel_role VARCHAR, related_event_id BIGINT,
    p_beat DOUBLE, p_recovered DOUBLE, p_stopped DOUBLE,
    source VARCHAR, gender VARCHAR, model_version VARCHAR
)"""
CHUNK = 1_000_000


def to_event_rows(duels, source, gender):
    """Duel table (one row per defensive duel) -> one row per event row (defender + attacker)."""
    base = duels[["match_id", "def_event_id", "att_event_id"] + PROB_COLUMNS]
    defender = base.rename(columns={"def_event_id": "event_id", "att_event_id": "related_event_id"}).assign(
        duel_role="defender")
    att = base.loc[base["att_event_id"].notna()]
    attacker = att.rename(columns={"att_event_id": "event_id", "def_event_id": "related_event_id"}).assign(
        duel_role="attacker")
    rows = pd.concat([defender, attacker], ignore_index=True)
    rows = rows.assign(source=source, gender=gender, model_version=MODEL_VERSION)
    rows["event_id"] = rows["event_id"].astype("int64")
    rows["related_event_id"] = rows["related_event_id"].astype("Int64")
    # an event row linked to two duels keeps its first one (key must be unique)
    return rows.drop_duplicates(["match_id", "event_id"])[COLUMNS]


def rest_path(gender):
    return config.RESULTS_DIR / f"rest_scores_{gender}_duels.parquet"


def rest_scores(gender, con=None, refresh=False):
    """Fold-average scores for the matches outside the cohort; cached so several processes can score in parallel
    (one per gender) and a failed upload does not need rescoring."""
    path = rest_path(gender)
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    rest = scoring.score_rest(gender, con)
    rest.to_parquet(path, index=False)
    return rest


def build_rows(con=None, genders=config.GENDERS, save=True):
    parts = []
    for gender in genders:
        oof = pd.read_parquet(pipeline.output_dir(gender) / "duel_expected.parquet",
                              columns=["match_id", "def_event_id", "att_event_id"] + PROB_COLUMNS)
        parts.append(to_event_rows(oof, "out_of_fold", gender))
        parts.append(to_event_rows(rest_scores(gender, con), "fold_average", gender))
    rows = pd.concat(parts, ignore_index=True)
    rows = rows.drop_duplicates(["match_id", "event_id"])
    if save:
        rows.to_parquet(ROWS_PATH, index=False)
    return rows


def write_table(con, rows, table, ddl, columns, chunk=CHUNK):
    """CREATE OR REPLACE the table, then insert the rows chunk by chunk."""
    con.execute(ddl)
    cols = ", ".join(columns)
    for start in range(0, len(rows), chunk):
        part = rows.iloc[start:start + chunk][columns]
        con.register("_store_df", part)
        try:
            con.execute(f"INSERT INTO wyscout.{table} ({cols}) SELECT {cols} FROM _store_df")
        finally:
            con.unregister("_store_df")
        print(f"  {table}: {min(start + chunk, len(rows)):,}/{len(rows):,} rows")


def write(con, rows=None):
    rows = pd.read_parquet(ROWS_PATH) if rows is None else rows
    write_table(con, rows, TABLE, DDL, COLUMNS)


VALIDATE_SQL = f"""
SELECT
    count(*) AS rows,
    count(*) - count(DISTINCT (d.match_id, d.event_id)) AS duplicate_keys,
    count(*) FILTER (WHERE e.event_id IS NULL) AS not_in_events,
    count(*) FILTER (WHERE d.duel_role = 'defender' AND e.ground_duel_duel_type <> 'defensive_duel') AS wrong_type_def,
    count(*) FILTER (WHERE d.duel_role = 'attacker'
                     AND e.ground_duel_duel_type NOT IN ('offensive_duel', 'dribble')) AS wrong_type_att,
    max(abs(d.p_beat + d.p_recovered + d.p_stopped - 1)) AS max_sum_error,
    count(*) FILTER (WHERE d.source = 'out_of_fold') AS out_of_fold_rows,
    count(*) FILTER (WHERE d.source = 'fold_average') AS fold_average_rows
FROM wyscout.{TABLE} d
LEFT JOIN wyscout.events e ON e.match_id = d.match_id AND e.event_id = d.event_id
"""


def validate(con, rows=None):
    """Checks on the written table; with rows (the local frame), the row count must match."""
    result = con.execute(VALIDATE_SQL).df().iloc[0].to_dict()
    if rows is not None:
        result["local_rows"] = len(rows)
    return result
