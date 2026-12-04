"""Context adjustment of VAEP with an additive linear model (user decision 2026-12-03).

VAEP can be negative, so the Poisson rate model's multiplicative factor does not apply. Per position group g,
player i, match m:

    VAEP per 90  r_im = a_g + b_g' x_im + noise

x = the Poisson rate model's context features (possession spline, (opponent Elo - c)/100, venue), built by
possession_team_strength_adjustment.poisson_rate_model.fit_transform, so x = 0 in the reference game
(50% possession, average opponent, neutral venue). Fit: minutes-weighted ridge least squares (weights = minutes
share, intercept not penalised), penalty picked on the validation fold by minutes-weighted squared error.
Cohort and fit / validation / test split = the Poisson model's 45-minute cohort (within_season.build_cohort,
split_player_seasons), so both models learn from the same player-seasons.

Adjustment:   adjusted total = raw total - (b_g' x) * minutes / 90
A row keeps its raw value when its context is invalid, outside the training range, or its group has no model.
No clipping (VAEP is signed).

Fits are stored with poisson_rate_model.save_fit (same JSON layout; GroupFit.fallback_rate = the group's
mean per 90, selection["model"] = "vaep_linear").

    fitted = tune(parts["fit"], parts["validation"], "vaep")
    rows["vaep_adj"] = adjust(rows, "vaep", fitted)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from possession_team_strength_adjustment import poisson_rate_model as prm
from possession_team_strength_adjustment import within_season as ws

PENALTIES = [0.001, 0.01, 0.1, 1.0]
MIN_ROWS, MIN_MATCHES = 100, 20


def observed(rows, stat):
    """Rows with a finite value, positive minutes and a valid context."""
    values = pd.to_numeric(rows[stat], errors="coerce")
    minutes = pd.to_numeric(rows["minutes"], errors="coerce")
    return np.isfinite(values) & np.isfinite(minutes) & minutes.gt(0) & prm.valid_context(rows)


def _solve(part, stat, transform, penalty):
    """Weighted ridge: minimise sum w (r - a - x b)^2 + penalty |b|^2, intercept unpenalised."""
    x = transform.matrix(part)
    t = part.minutes.to_numpy(float) / 90
    y = part[stat].to_numpy(float) / t
    w = t / t.sum()
    x_mean, y_mean = w @ x, w @ y
    xc, yc = x - x_mean, y - y_mean
    lhs = xc.T @ (w[:, None] * xc) + penalty * np.eye(x.shape[1])
    b = np.linalg.solve(lhs, xc.T @ (w * yc))
    return float(y_mean - x_mean @ b), b


def fit(train, stat, penalty):
    """One fit (a prm.Fit) of the linear model for every position group of `train`."""
    keep = train.loc[observed(train, stat)]
    config = prm.Config(possession_basis="spline", context_penalty=penalty)
    transform = prm.fit_transform(keep, stat, config) if len(keep) else None
    global_rate = float(90 * keep[stat].sum() / keep.minutes.sum()) if len(keep) else np.nan
    groups = {}
    for group, _ in train.groupby("group"):
        part = keep.loc[keep["group"].eq(group)]
        n, matches = len(part), part.match_id.nunique()
        mean_rate = float(90 * part[stat].sum() / part.minutes.sum()) if n else np.nan
        reason = ("no_observed_outcomes" if not n else "insufficient_rows" if n < MIN_ROWS
                  else "insufficient_matches" if matches < MIN_MATCHES else "")
        model = prm.GroupFit(0.0, None, mean_rate, n, matches, float(part[stat].sum()), reason)
        if not reason:
            model.intercept, b = _solve(part, stat, transform, penalty)
            model.coefficients = b.tolist()
        groups[str(group)] = model
    return prm.Fit(stat, config, transform, groups, global_rate, {"model": "vaep_linear", "penalty": penalty})


def predict_p90(rows, fitted):
    """a_g + b_g' x for every row (the group's mean per 90 where the group has no model)."""
    out = pd.Series(np.nan, index=rows.index)
    if fitted.transform is None:
        return out
    x = fitted.transform.matrix(rows)
    for group, model in fitted.groups.items():
        mask = rows["group"].astype(str).eq(group).to_numpy()
        if not mask.any():
            continue
        out[mask] = (model.intercept + x[mask] @ np.asarray(model.coefficients)) if model else model.fallback_rate
    return out


def weighted_error(rows, stat, prediction):
    """Minutes-weighted mean squared error of the per-90 prediction."""
    keep = observed(rows, stat) & prediction.notna()
    t = rows.loc[keep, "minutes"] / 90
    return float((t * (rows.loc[keep, stat] / t - prediction[keep]) ** 2).sum() / t.sum())


def tune(train, validation, stat, penalties=PENALTIES):
    """Fit each penalty on train, keep the lowest validation error. Also scores the intercept-only model."""
    scores = {}
    best = None
    for penalty in penalties:
        fitted = fit(train, stat, penalty)
        scores[penalty] = weighted_error(validation, stat, predict_p90(validation, fitted))
        if best is None or scores[penalty] < scores[best.selection["penalty"]]:
            best = fitted
    intercept_only = pd.Series(np.nan, index=validation.index)
    for group, model in best.groups.items():
        intercept_only[validation["group"].astype(str).eq(group).to_numpy()] = model.fallback_rate
    best.selection.update({"validation_error": {str(k): v for k, v in scores.items()},
                           "validation_error_intercept_only": weighted_error(validation, stat, intercept_only)})
    return best


def shift_p90(rows, fitted):
    """b_g' x per row: how far the context moves the per-90 from the reference game. 0 where unsupported."""
    shift = pd.Series(0.0, index=rows.index)
    if fitted.transform is None:
        return shift
    x = fitted.transform.matrix(rows)
    supported = (prm.valid_context(rows).to_numpy() & ~fitted.transform.outside_range(rows)
                 & fitted.transform.reference_supported)
    for group, model in fitted.groups.items():
        mask = rows["group"].astype(str).eq(group).to_numpy() & supported
        if model and mask.any():
            shift[mask] = x[mask] @ np.asarray(model.coefficients)
    return shift


def adjust(rows, stat, fitted):
    """Adjusted totals: raw - shift * minutes / 90; NaN where the raw value is missing."""
    raw = pd.to_numeric(rows[stat], errors="coerce")
    minutes = pd.to_numeric(rows["minutes"], errors="coerce").fillna(0)
    return (raw - shift_p90(rows, fitted) * minutes / 90).where(raw.notna())


# ---------------------------------------------------------------- signed checks (the evaluation.py versions drop negatives)

def _rates(frame, column, keys):
    sums = frame.groupby(keys)[[column, "minutes"]].sum()
    return 90 * sums[column] / sums["minutes"]


def context_link(frame, column, min_minutes=45):
    """Within player-season: correlation of the per-90 deviation with possession / opponent Elo deviations, and
    the slopes in per-90 units (per +10 points of possession, per +100 opponent Elo). Target after: ~0."""
    part = frame[frame.minutes >= min_minutes].copy()
    part["rate"] = 90 * part[column] / part.minutes
    keys = part.player_season
    d_rate = part.rate - part.groupby(keys).rate.transform("mean")
    d_q = part.q_own - part.groupby(keys).q_own.transform("mean")
    d_opp = part.opp_elo - part.groupby(keys).opp_elo.transform("mean")
    slope = lambda d: float(np.dot(d_rate, d) / np.dot(d, d))
    return {"corr_possession": float(d_rate.corr(d_q)), "corr_opp_elo": float(d_rate.corr(d_opp)),
            "per90_per_10pct_possession": slope(d_q) * 0.10, "per90_per_100_opp_elo": slope(d_opp) * 100}


def opponent_swing(frame, column, min_games_each=3):
    """Same player-season, per 90 vs the strongest third of opponents minus vs the weakest third (per-90 units)."""
    low, high = frame.opp_elo.quantile([1 / 3, 2 / 3])
    part = frame.assign(tier=np.where(frame.opp_elo >= high, "strong", np.where(frame.opp_elo <= low, "weak", "mid")))
    part = part[part.tier != "mid"]
    games = part.groupby(["player_season", "tier"]).size().unstack()
    rates = _rates(part, column, ["player_season", "tier"]).unstack()
    ok = (games["strong"] >= min_games_each) & (games["weak"] >= min_games_each)
    swing = (rates["strong"] - rates["weak"])[ok]
    return {"n_player_seasons": int(ok.sum()), "mean_swing_per90": float(swing.mean()),
            "se": float(swing.std() / np.sqrt(max(len(swing), 1)))}


def split_half(frame, column, min_matches=7):
    """Odd vs even games of each player-season; Spearman-Brown corrected correlation of the halves' per 90."""
    part = frame.sort_values(["player_season", "date_utc", "match_id"]).copy()
    part["half"] = part.groupby("player_season").cumcount() % 2
    n = part.groupby("player_season").match_id.transform("size")
    part = part[n >= min_matches]
    halves = _rates(part, column, ["player_season", "half"]).unstack().dropna()
    r = halves[0].corr(halves[1])
    return float(2 * r / (1 + r))


def evaluate(test, stat, fitted):
    """Raw vs adjusted on the test fold."""
    rows = test.loc[observed(test, stat)].copy()
    rows["adj"] = adjust(rows, stat, fitted)
    out = {"test_rows": len(rows), "test_error_model": weighted_error(rows, stat, predict_p90(rows, fitted))}
    for name, column in (("raw", stat), ("adjusted", "adj")):
        out[name] = {**context_link(rows, column), "opponent_swing": opponent_swing(rows, column),
                     "split_half": split_half(rows, column)}
    return out


def run_all(table, gender, stats, output_root, min_minutes=ws.MIN_MINUTES_45):
    """Cohort + split (same as the Poisson model's 45-minute run), then tune and evaluate every stat.
    Saves <output_root>/<gender>/<stat>/vaep_linear.json and report.json. Finished stats are skipped."""
    cohort = ws.build_cohort(table, min_minutes=min_minutes)
    parts = ws.split_player_seasons(cohort)
    root = Path(output_root) / gender
    for stat in stats:
        out = root / stat
        if (out / "report.json").exists():
            print(f"Skip {gender} {stat}: already done", flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        fitted = tune(parts["fit"], parts["validation"], stat)
        prm.save_fit(fitted, out / "vaep_linear.json")
        report = {"stat": stat, "gender": gender, "selection": fitted.selection,
                  "coefficients": {g: m.coefficients for g, m in fitted.groups.items()},
                  "feature_names": fitted.transform.names, "test": evaluate(parts["test"], stat, fitted)}
        (out / "report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
        print(f"Done {gender} {stat}: penalty {fitted.selection['penalty']}", flush=True)


def load(output_root, gender, stat):
    return prm.load_fit(Path(output_root) / gender / stat / "vaep_linear.json")


def summary(output_root, gender, stats):
    """One row per stat: validation gain over intercept-only, test context link and swing raw vs adjusted."""
    rows = []
    for stat in stats:
        path = Path(output_root) / gender / stat / "report.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        sel, test = r["selection"], r["test"]
        best = sel["validation_error"][str(sel["penalty"])]
        rows.append({"gender": gender, "stat": stat, "penalty": sel["penalty"],
                     "val_gain_vs_intercept": 1 - best / sel["validation_error_intercept_only"],
                     **{f"{k}_{m}": test[k][m] for k in ("raw", "adjusted")
                        for m in ("corr_possession", "corr_opp_elo", "split_half")},
                     "swing_raw": test["raw"]["opponent_swing"]["mean_swing_per90"],
                     "swing_adjusted": test["adjusted"]["opponent_swing"]["mean_swing_per90"]})
    return pd.DataFrame(rows)
