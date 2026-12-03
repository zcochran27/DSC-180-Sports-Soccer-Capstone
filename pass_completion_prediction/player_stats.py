"""Pass risk features per pass, per player-match and per player-season.

Per pass: p_complete (out-of-fold) and pass_risk = 1 - p_complete.
Per player-match:
    passes, completed, x_completed (= sum p_complete), completed_above_expected (= completed - x_completed),
    risk_sum (= sum pass_risk = expected failed passes), risky_passes (pass_risk >= RISKY), risky_completed,
    x_risky_completed
Per player-season: sums + completion_pct, x_completion_pct, completion_pct_above_expected, mean_pass_risk,
    risky_pass_share, risky_completion_pct, x_risky_completion_pct.
"""
import numpy as np
import pandas as pd

KEYS = ["match_id", "season_id", "year", "player_id", "team_id"]
RISKY = 0.5          # a pass with at most a 50% expected completion counts as risky (my default)

PASS_COLUMNS = ["match_id", "season_id", "year", "event_id", "player_id", "team_id", "opponent_team_id", "group",
                "period_order", "ts", "x", "y", "end_x", "end_y", "pass_length", "pass_angle", "height",
                "phase_before"]


def pass_expected(passes, oof, tags=()):
    sop_cols = [c for c in passes.columns if c.startswith(("n_events_", "dist_", "delta_x_"))]
    table = passes[[c for c in PASS_COLUMNS if c in passes] + list(tags) + sop_cols + ["complete"]].copy()
    table["p_complete"] = oof["p_complete"].to_numpy()
    table["pass_risk"] = 1 - table["p_complete"]
    table["fold"] = oof["fold"].to_numpy()
    return table.reset_index(drop=True)


def player_match(pass_table):
    t = pass_table
    risky = t["pass_risk"].ge(RISKY)
    frame = pd.DataFrame({k: t[k] for k in KEYS})
    frame["passes"] = 1
    frame["completed"] = t["complete"].astype(int)
    frame["x_completed"] = t["p_complete"]
    frame["risk_sum"] = t["pass_risk"]
    frame["risky_passes"] = risky.astype(int)
    frame["risky_completed"] = (risky & t["complete"].astype(bool)).astype(int)
    frame["x_risky_completed"] = t["p_complete"].where(risky, 0.0)
    out = frame.groupby(KEYS, dropna=False).sum().reset_index()
    out["completed_above_expected"] = out["completed"] - out["x_completed"]
    out["mean_pass_risk"] = out["risk_sum"] / out["passes"]
    return out


def player_season(player_match_table):
    keys = ["season_id", "year", "player_id", "team_id"]
    sums = (player_match_table.drop(columns=["match_id", "mean_pass_risk"])
            .groupby(keys, dropna=False).sum())
    sums.insert(0, "matches", player_match_table.groupby(keys, dropna=False)["match_id"].nunique())
    n = sums["passes"].replace(0, np.nan)
    sums["completion_pct"] = sums["completed"] / n
    sums["x_completion_pct"] = sums["x_completed"] / n
    sums["completion_pct_above_expected"] = sums["completion_pct"] - sums["x_completion_pct"]
    sums["mean_pass_risk"] = sums["risk_sum"] / n
    sums["risky_pass_share"] = sums["risky_passes"] / n
    risky = sums["risky_passes"].replace(0, np.nan)
    sums["risky_completion_pct"] = sums["risky_completed"] / risky
    sums["x_risky_completion_pct"] = sums["x_risky_completed"] / risky
    return sums.reset_index()
