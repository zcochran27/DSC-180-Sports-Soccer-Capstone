"""Accuracy model: per position group, how a player's success rate (part / whole, e.g. completed /
attempted passes) moves with the game's context.

For player i in match m, position group g:

    successes_im ~ Binomial(attempts_im, p_im),   logit p_im = a_g + c_g' x_im

x = exactly the context features of the Poisson rate model (poisson_rate_model.Transform: possession as
exponent or spline, opponent Elo, venue; 0 in the reference game). The candidate settings are the same as
for the whole's count model and are picked on the validation fold by binomial deviance.

Fit: minimize sum w (log(1 + e^eta) - y eta) + 1/2 * penalty * |c|^2, with y = part / whole, w = attempts
share (weights sum to 1 in the group), L-BFGS-B with exact gradient. Coefficients are not bounded.

Adjustment on the odds scale: r = exp(-c_g' x) and

    p_adj = p r / (p r + 1 - p)

so p_adj stays in [0, 1] and games at 0% or 100% are unchanged. The odds ratio r is not clipped (UNCAPPED):
the odds scale already keeps the adjusted rate inside [0, 1]. r = 1 when the context is invalid,
outside the training range, or the group has too little data (same rules as the count model).
A group needs >= 100 rows, >= 20 matches, >= 100 attempts, and at least one success and one failure.
"""
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, xlogy

from possession_team_strength_adjustment import poisson_rate_model as prm
from possession_team_strength_adjustment.stats import valid_observations

VERSION = "accuracy-model-1"
UNCAPPED = (0.0, float("inf"))      # odds_bounds: no clip on the odds ratio (the default)


@dataclass
class AccuracyFit(prm.Fit):
    """Same layout as a count fit (so prm.adjustment_factors gives the odds ratio r); stat = the part,
    global_rate / fallback_rate = observed accuracy."""
    whole: str = ""


def valid_pairs(rows, part, whole):
    """Rows with a valid part and whole, at least one attempt, and part <= whole."""
    ok = valid_observations(rows, part) & valid_observations(rows, whole)
    successes = pd.to_numeric(rows[part], errors="coerce")
    attempts = pd.to_numeric(rows[whole], errors="coerce")
    return ok & attempts.gt(0) & successes.le(attempts + 1e-9)


def binomial_deviance_rows(successes, attempts, p):
    s, n, p = (np.asarray(v, float) for v in (successes, attempts, p))
    if not (np.isfinite(p).all() and ((p > 0) & (p < 1)).all()):
        raise ValueError("Probabilities must be strictly between 0 and 1")
    failures = n - s
    return 2 * (xlogy(s, s / (n * p)) + xlogy(failures, failures / (n * (1 - p))))


def _solve(part_rows, part, whole, transform, config):
    x = transform.matrix(part_rows)
    attempts = part_rows[whole].to_numpy(float)
    y = part_rows[part].to_numpy(float) / attempts
    weights = attempts / attempts.sum()
    initial = np.zeros(x.shape[1] + 1)
    mean = np.clip(part_rows[part].sum() / attempts.sum(), 1e-6, 1 - 1e-6)
    initial[0] = np.log(mean / (1 - mean))

    def objective(theta):
        eta = theta[0] + x @ theta[1:]
        loss = weights @ (np.logaddexp(0, eta) - y * eta) + 0.5 * config.context_penalty * theta[1:] @ theta[1:]
        residual = weights * (expit(eta) - y)
        gradient = np.r_[residual.sum(), x.T @ residual + config.context_penalty * theta[1:]]
        return loss, gradient

    return minimize(objective, initial, method="L-BFGS-B", jac=True,
                    options={"maxiter": config.max_iter, "ftol": 1e-12, "gtol": 1e-7})


def fit_model(train, part, whole, config):
    if train[["player_id", "match_id"]].isna().any().any() or train.duplicated(["player_id", "match_id"]).any():
        raise ValueError("Fitting requires unique player-match keys")
    observed = train.loc[valid_pairs(train, part, whole) & prm.valid_context(train)].copy()
    # The features (and the exponent candidate) follow the whole: it carries the possession exposure.
    transform = prm.fit_transform(observed, whole, config) if len(observed) else None
    attempts = observed[whole].sum()
    global_rate = float(observed[part].sum() / attempts) if attempts > 0 else np.nan
    groups = {}
    for group, _ in train.groupby("group"):
        rows = observed.loc[observed["group"].eq(group)]
        n, matches = len(rows), rows.match_id.nunique()
        tries, wins = float(rows[whole].sum()), float(rows[part].sum())
        reason = ("no_observed_outcomes" if not n else "insufficient_rows" if n < config.min_rows
                  else "insufficient_matches" if matches < config.min_matches
                  else "insufficient_events" if tries < config.min_events
                  else "no_successes_or_no_failures" if wins <= 0 or wins >= tries else "")
        model = prm.GroupFit(0.0, None, wins / tries if tries else np.nan, n, matches, tries, reason)
        if not reason:
            result = _solve(rows, part, whole, transform, config)
            model.optimizer = {"success": bool(result.success), "iterations": int(result.nit),
                               "status": int(result.status)}
            if result.success and np.isfinite(result.x).all():
                model.intercept = float(result.x[0])
                model.coefficients = result.x[1:].tolist()
            else:
                model.reason = "optimizer_failed"
        groups[str(group)] = model
    return AccuracyFit(part, config, transform, groups, global_rate, whole=whole)


def predict_prob(rows, part, fitted):
    """Model success probability per row; NaN where the context is invalid."""
    if fitted.stat != part:
        raise ValueError("Fitted statistic mismatch")
    result = pd.Series(fitted.global_rate, index=rows.index, dtype=float)
    valid = prm.valid_context(rows)
    if fitted.transform is None:
        return result.where(valid)
    matrix = fitted.transform.matrix(rows)
    for group, rows_g in rows.groupby("group"):
        model = fitted.groups.get(str(group))
        if model is None:
            continue
        mask = rows["group"].eq(group).to_numpy()
        result.loc[rows_g.index] = (expit(model.intercept + matrix[mask] @ np.asarray(model.coefficients))
                                    if model else model.fallback_rate)
    return result.where(valid).rename("expected_accuracy")


def _score(rows, part, whole, p):
    s, n = rows[part].to_numpy(float), rows[whole].to_numpy(float)
    deviance = binomial_deviance_rows(s, n, np.clip(p, 1e-9, 1 - 1e-9))
    return float(deviance.sum() / n.sum())


def tune(train, validation, part, whole, candidates=None, odds_bounds=UNCAPPED):
    """Fit every candidate and keep the lowest validation binomial deviance (per attempt).
    odds_bounds replaces the candidates' clip on the odds ratio (default UNCAPPED = no clip; None keeps the
    count model's clip)."""
    candidates = candidates or prm.candidate_configs(whole)
    if odds_bounds is not None:
        candidates = [replace(config, factor_bounds=tuple(odds_bounds)) for config in candidates]
    models = [fit_model(train, part, whole, config) for config in candidates]
    predictions = [predict_prob(validation, part, model) for model in models]
    common = valid_pairs(validation, part, whole)
    for prediction in predictions:
        common &= np.isfinite(prediction)
    if not common.any():
        raise ValueError("No common validation observations for tuning")
    records = []
    for i, (model, prediction) in enumerate(zip(models, predictions)):
        ok = not any(group.reason == "optimizer_failed" for group in model.groups.values())
        records.append({"candidate": i, "config": asdict(model.config), "eligible": ok,
                        "n_rows": int(common.sum()),
                        "binomial_deviance_per_attempt": _score(validation[common], part, whole, prediction[common])})
    eligible = [r for r in records if r["eligible"]]
    if not eligible:
        raise ValueError("Every candidate failed optimization")
    best = min(eligible, key=lambda r: (r["binomial_deviance_per_attempt"], r["candidate"]))
    model = models[best["candidate"]]
    model.selection = {"scope": "validation_fold", "chosen_candidate": best["candidate"], "scores": records}
    return model


def fit(train_df, part, whole, *, config=None, validation_df=None, odds_bounds=UNCAPPED):
    """Fixed config, or pick the config on validation_df. Default: the whole's default config.
    odds_bounds overrides the clip on the odds ratio (default UNCAPPED = no clip; None keeps the config's)."""
    if config is not None and validation_df is not None:
        raise ValueError("Pass a fixed config OR validation data for tuning")
    if validation_df is not None:
        return tune(train_df, validation_df, part, whole, odds_bounds=odds_bounds)
    config = config or prm.default_config(whole)
    if odds_bounds is not None:
        config = replace(config, factor_bounds=tuple(odds_bounds))
    return fit_model(train_df, part, whole, config)


def odds_factors(rows, fitted):
    """Per row: the odds ratio r applied (clipped, 1 where the row cannot be adjusted) and why."""
    return prm.adjustment_factors(rows, fitted.stat, fitted)


def adjust_accuracy(rows, part, whole, fitted):
    """Adjusted accuracy p_adj on the odds scale. NaN where the pair is invalid (no attempts,
    part > whole, missing values)."""
    ok = valid_pairs(rows, part, whole)
    p = (pd.to_numeric(rows[part], errors="coerce") / pd.to_numeric(rows[whole], errors="coerce")).where(ok)
    r = odds_factors(rows, fitted).factor
    with np.errstate(invalid="ignore", divide="ignore"):
        adjusted = p * r / (p * r + 1 - p)
    return adjusted.where(ok).clip(0, 1)


def save_fit(fitted, path):
    payload = {"version": VERSION, "stat": fitted.stat, "whole": fitted.whole, "config": asdict(fitted.config),
               "transform": asdict(fitted.transform) if fitted.transform else None,
               "groups": {name: asdict(model) for name, model in fitted.groups.items()},
               "global_rate": fitted.global_rate, "selection": fitted.selection}
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_fit(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload["version"] != VERSION:
        raise ValueError("Saved model version mismatch")
    config = prm.Config(**{**payload["config"], "factor_bounds": tuple(payload["config"]["factor_bounds"])})
    transform = payload["transform"]
    if transform:
        transform["config"] = config
        transform = prm.Transform(**transform)
    return AccuracyFit(payload["stat"], config, transform,
                       {name: prm.GroupFit(**model) for name, model in payload["groups"].items()},
                       payload["global_rate"], payload["selection"], whole=payload["whole"])
