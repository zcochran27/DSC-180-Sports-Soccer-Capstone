"""Tune the transition trigger against Wyscout's possession types on the dev set.

Unit = one Wyscout possession. Wyscout says "transition" when the possession's types contain transition_low,
transition_medium, transition_high or counterattack. We say "transition" when any of the possession's own rows is
labelled transition. For every (min forward metres, window seconds) pair we report precision, recall, F1 and
accuracy, plus the same against the stricter Wyscout subset (transition_medium / transition_high / counterattack).

From a notebook:
    events = event_data.load_events(con, sampling.ids(samples, "dev"))
    grid = tuning.transition_grid(events)          # also writes results/transition_grid.csv
"""
from itertools import product

import pandas as pd

from phases_of_play import segment
from phases_of_play.sampling import RESULTS

WY_TRANSITION = {"transition_low", "transition_medium", "transition_high", "counterattack"}
WY_FAST = {"transition_medium", "transition_high", "counterattack"}
DX_GRID = [10, 15, 20, 25, 30]
WINDOW_GRID = [4, 6, 8, 10, 12]


def possession_table(labelled):
    """One row per Wyscout possession: Wyscout's types and whether we labelled any own row transition."""
    own = labelled[labelled["possession_id"].notna() & (labelled["team_id"] == labelled["possession_team_id"])]
    g = own.groupby(["match_id", "possession_id"])
    out = pd.DataFrame({
        "ours": g["phase"].apply(lambda s: bool((s == "transition").any())),
        "types": g["possession_types"].first(),
        "has_shot": g["type_primary"].apply(lambda t: bool(t.isin(["shot", "penalty"]).any())),
        "starts_with_restart": g["type_primary"].first().isin(segment.RESTART_TYPES),
    }).reset_index()
    out["wyscout"] = out["types"].apply(lambda t: bool(set(t) & WY_TRANSITION))
    out["wyscout_fast"] = out["types"].apply(lambda t: bool(set(t) & WY_FAST))
    return out


def _scores(ours, truth):
    tp = int((ours & truth).sum())
    fp = int((ours & ~truth).sum())
    fn = int((~ours & truth).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1, float((ours == truth).mean())


def transition_grid(events, dx_grid=DX_GRID, window_grid=WINDOW_GRID, config=None, save=True,
                    exclude_shot_possessions=False):
    """exclude_shot_possessions: score only possessions without a shot. Wyscout tags every possession with a shot
    'attack' and almost never also transition_*, so those possessions are a biased yardstick for fast breaks."""
    rows = []
    for dx, w in product(dx_grid, window_grid):
        cfg = dict(config or {}, transition_min_dx_m=dx, transition_window_s=w)
        lab = segment.label_events(events, cfg)
        pt = possession_table(lab)
        if exclude_shot_possessions:
            pt = pt[~pt["has_shot"]]
        p, r, f1, acc = _scores(pt["ours"], pt["wyscout"])
        pf, rf, f1f, accf = _scores(pt["ours"], pt["wyscout_fast"])
        ph = segment.build_phases(lab, cfg)
        share = ph.loc[ph["phase"] == "transition", "duration_s"].sum() / ph["duration_s"].sum()
        rows.append({"min_dx_m": dx, "window_s": w, "precision": p, "recall": r, "f1": f1, "accuracy": acc,
                     "precision_fast": pf, "recall_fast": rf, "f1_fast": f1f,
                     "n_ours": int(pt["ours"].sum()), "n_wyscout": int(pt["wyscout"].sum()),
                     "n_wyscout_fast": int(pt["wyscout_fast"].sum()), "n_possessions": len(pt),
                     "transition_time_share": share})
    grid = pd.DataFrame(rows).sort_values("f1", ascending=False)
    if save:
        RESULTS.mkdir(exist_ok=True)
        name = "transition_grid_no_shot_possessions.csv" if exclude_shot_possessions else "transition_grid.csv"
        grid.to_csv(RESULTS / name, index=False)
    return grid


def regain_coverage(labelled):
    """How often Wyscout tags a possession that starts with an open-play regain as transition_*: tells whether the
    tags mean 'fast break' or simply 'regain, by zone'."""
    pt = possession_table(labelled)
    return pt.groupby("starts_with_restart")[["wyscout", "wyscout_fast", "ours"]].mean()
