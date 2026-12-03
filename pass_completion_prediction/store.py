"""Write the pass completion probabilities to MotherDuck as their own table keyed by event_id.

wyscout.pass_completion_probs   one row per open-play pass (type_primary 'pass' with pass_accurate)
    match_id, event_id      join to wyscout.events
    p_complete              probability the pass is completed
    pass_risk               1 - p_complete
    source                  'out_of_fold' (2021-2025 Fall regular cohort) or 'fold_average' (other matches)
    gender, model_version

    rows = store.build_rows(con)          # saved to results/db_rows_passes.parquet
    store.write(con, rows)
    store.validate(con)
"""
import pandas as pd

from duel_outcome_prediction.store import write_table
from pass_completion_prediction import config, pipeline, scoring

TABLE = "pass_completion_probs"
MODEL_VERSION = ("pass-completion-lgbm-v1 (start/end x y, length, angle, height, cross, through, smart, head, hand, "
                 "under_pressure, phase_before, dist_30s, dist_ratio_30v60, delta_x_30s)")
ROWS_PATH = config.RESULTS_DIR / "db_rows_passes.parquet"
COLUMNS = ["match_id", "event_id", "p_complete", "pass_risk", "source", "gender", "model_version"]
DDL = f"""
CREATE OR REPLACE TABLE wyscout.{TABLE} (
    match_id BIGINT, event_id BIGINT, p_complete DOUBLE, pass_risk DOUBLE,
    source VARCHAR, gender VARCHAR, model_version VARCHAR
)"""


def _rows(frame, source, gender):
    rows = frame[["match_id", "event_id", "p_complete"]].copy()
    rows["pass_risk"] = 1 - rows["p_complete"]
    return rows.assign(source=source, gender=gender, model_version=MODEL_VERSION)[COLUMNS]


def rest_path(gender):
    return config.RESULTS_DIR / f"rest_scores_{gender}_passes.parquet"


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
        oof = pd.read_parquet(pipeline.output_dir(gender) / "pass_expected.parquet",
                              columns=["match_id", "event_id", "p_complete"])
        parts.append(_rows(oof, "out_of_fold", gender))
        parts.append(_rows(rest_scores(gender, con), "fold_average", gender))
    rows = pd.concat(parts, ignore_index=True).drop_duplicates(["match_id", "event_id"])
    if save:
        rows.to_parquet(ROWS_PATH, index=False)
    return rows


def write(con, rows=None):
    rows = pd.read_parquet(ROWS_PATH) if rows is None else rows
    write_table(con, rows, TABLE, DDL, COLUMNS)


VALIDATE_SQL = f"""
SELECT
    count(*) AS rows,
    count(*) - count(DISTINCT (p.match_id, p.event_id)) AS duplicate_keys,
    count(*) FILTER (WHERE e.event_id IS NULL) AS not_in_events,
    count(*) FILTER (WHERE e.type_primary <> 'pass') AS not_a_pass,
    count(*) FILTER (WHERE p.p_complete < 0 OR p.p_complete > 1) AS out_of_range,
    count(*) FILTER (WHERE p.source = 'out_of_fold') AS out_of_fold_rows,
    count(*) FILTER (WHERE p.source = 'fold_average') AS fold_average_rows,
    avg(p.p_complete) AS mean_p_complete,
    avg(e.pass_accurate::INT) AS mean_completed
FROM wyscout.{TABLE} p
LEFT JOIN wyscout.events e ON e.match_id = p.match_id AND e.event_id = p.event_id
"""


def validate(con, rows=None):
    result = con.execute(VALIDATE_SQL).df().iloc[0].to_dict()
    if rows is not None:
        result["local_rows"] = len(rows)
    return result
