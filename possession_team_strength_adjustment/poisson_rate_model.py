"""Poisson rate model: per position group, how a player's per-90 rate moves with the game's context.

For player i in match m, position group g:

    log mu_im = log(t_im / 90) + a_g + b_g' x_im

t = minutes played (an offset, so the model describes a per-90 rate). x = the game's context, built
so that every feature is 0 in the reference game (50% possession, average-strength opponent,
neutral venue):
    possession  exponent form log(q/0.5) (q = own possession for on-ball stats, opponent
                possession for defensive stats), or a spline in own possession p:
                p-0.5, (p-0.5)^2 and hinge terms (p-k)+^2 - (0.5-k)+^2 at training quantiles k
    opponent    (opponent Elo - c) / 100, c = average team Elo in the training rows
    venue       +1/2 home, -1/2 away, 0 neutral
Own-team Elo is not used: it barely moves inside a season.

Fit: minimize sum w (e^eta - r * eta) + 1/2 * penalty * |b|^2, with r = count per 90, w = minutes
share (weights sum to 1 in the group) and eta = a + b'x (L-BFGS-B, exact gradient). Features except
the exponent are scaled by their training SD; the exponent is kept in [0, 1].

Adjustment: factor f = clip(exp(-b_g' x), 0.5, 2) and adjusted count = f * raw count. f = 1 when the
context is invalid, outside the training range, or the group has too little data.
"""
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from possession_team_strength_adjustment.stats import exposure as stat_exposure, valid_observations

VERSION = "poisson-rate-model-1"
REFERENCE = {"q_own": 0.5, "opp_elo": None, "venue": 0.0}   # opp_elo reference = the Elo center


@dataclass(frozen=True)
class Config:
    possession_basis: str = "spline"   # "exponent" or "spline"
    context_penalty: float = 0.01
    n_knots: int = 3
    min_rows: int = 100                # per position group, else no adjustment
    min_events: float = 100
    min_matches: int = 20
    factor_bounds: tuple = (0.5, 2.0)
    max_iter: int = 1000

    def __post_init__(self):
        if self.possession_basis not in {"exponent", "spline"}:
            raise ValueError("possession_basis must be exponent or spline")
        if self.context_penalty <= 0:
            raise ValueError("context_penalty must be positive")
        low, high = self.factor_bounds
        if not 0 <= low <= 1 <= high:          # (0, inf) = no clipping
            raise ValueError("factor bounds must contain 1")


def default_config(stat):
    return Config(possession_basis="exponent" if stat_exposure(stat) else "spline")


def candidate_configs(stat):
    """Predeclared settings compared on the validation fold."""
    possession = ["exponent", "spline"] if stat_exposure(stat) else ["spline"]
    return [Config(possession_basis=p, context_penalty=penalty) for p in possession for penalty in (0.01, 0.1)]


# --- context features ---

def context_frame(rows):
    venue = (pd.to_numeric(rows.venue_c, errors="coerce") if "venue_c" in rows
             else pd.to_numeric(rows.is_home, errors="coerce") - 0.5)
    return pd.DataFrame({"q_own": pd.to_numeric(rows.q_own, errors="coerce"),
                         "opp_elo": pd.to_numeric(rows.opp_elo, errors="coerce"),
                         "venue": venue}, index=rows.index)


def valid_context(rows):
    values = context_frame(rows)
    valid = np.isfinite(values).all(axis=1) & values.q_own.between(0.05, 0.95)
    if "q_opp" in rows:
        opposite = pd.to_numeric(rows.q_opp, errors="coerce")
        valid &= np.isfinite(opposite) & np.isclose(values.q_own + opposite, 1, atol=1e-6, rtol=0)
    return valid & values.venue.isin([-0.5, 0, 0.5])


@dataclass
class Transform:
    """Training-only feature settings: exposure, Elo center, spline knots, SD scales, observed ranges."""
    config: Config
    exposure: str | None
    elo_center: float
    knots: list
    names: list
    scales: list
    physical_names: list
    bounds: list

    def raw_matrix(self, rows):
        values = context_frame(rows)
        columns = []
        if self.config.possession_basis == "exponent":
            share = values.q_own if self.exposure == "own" else 1 - values.q_own
            with np.errstate(divide="ignore", invalid="ignore"):
                columns.append(np.log(share / 0.5))
        else:
            p = values.q_own.to_numpy(float)
            columns.extend([p - 0.5, (p - 0.5) ** 2])
            columns.extend([np.maximum(p - knot, 0) ** 2 - max(0.5 - knot, 0) ** 2 for knot in self.knots])
        columns.append((values.opp_elo - self.elo_center) / 100)
        columns.append(values.venue)
        return np.column_stack(columns)

    def matrix(self, rows):
        return self.raw_matrix(rows) / np.asarray(self.scales)

    def outside_range(self, rows):
        physical = context_frame(rows)[self.physical_names].to_numpy()
        bounds = np.asarray(self.bounds).reshape(len(self.physical_names), 2)
        return ((physical < bounds[:, 0] - 1e-9) | (physical > bounds[:, 1] + 1e-9)).any(axis=1)

    @property
    def reference_supported(self):
        reference = {**REFERENCE, "opp_elo": self.elo_center}
        return all(low - 1e-9 <= reference[name] <= high + 1e-9
                   for name, (low, high) in zip(self.physical_names, self.bounds))


def fit_transform(train, stat, config):
    exposure = stat_exposure(stat)
    if config.possession_basis == "exponent" and exposure is None:
        raise ValueError(f"{stat}: no justified exposure for the exponent form")
    physical = context_frame(train)
    matches = train.drop_duplicates(["match_id", "team_id"] if "team_id" in train else ["match_id", "group"])
    center = float(np.concatenate([matches.own_elo, matches.opp_elo]).mean())
    knots, names = [], []
    if config.possession_basis == "spline":
        knots = np.unique(np.quantile(train.q_own, np.linspace(0, 1, config.n_knots + 2)[1:-1])).tolist()
        names += ["possession_linear", "possession_quadratic"] + [f"possession_hinge_{i}" for i in range(len(knots))]
    else:
        names += ["log_exposure"]
    names += ["opponent_strength", "venue"]
    transform = Transform(config, exposure, center, knots, names, [1.0] * len(names),
                          physical.columns.tolist(), np.column_stack([physical.min(), physical.max()]).tolist())
    scales = np.std(transform.raw_matrix(train), axis=0)
    scales[scales < 1e-8] = 1.0
    if config.possession_basis == "exponent":
        scales[0] = 1.0            # the coefficient stays the actual exponent, kept in [0, 1]
    transform.scales = scales.tolist()
    return transform


# --- fitting ---

@dataclass
class GroupFit:
    intercept: float
    coefficients: list | None          # None = no model for this group (reason says why)
    fallback_rate: float
    n_rows: int
    n_matches: int
    total_events: float
    reason: str = ""
    optimizer: dict = field(default_factory=dict)

    def __bool__(self):
        return self.coefficients is not None


@dataclass
class Fit:
    stat: str
    config: Config
    transform: Transform | None
    groups: dict
    global_rate: float
    selection: dict = field(default_factory=dict)


def _solve(part, stat, transform, config):
    x = transform.matrix(part)
    exposure = part.minutes.to_numpy(float) / 90
    y = part[stat].to_numpy(float) / exposure
    weights = exposure / exposure.sum()
    initial = np.zeros(x.shape[1] + 1)
    initial[0] = np.log(np.sum(part[stat]) / exposure.sum())

    def objective(theta):
        eta = theta[0] + x @ theta[1:]
        with np.errstate(over="ignore", invalid="ignore"):
            mu = np.exp(eta)
        if not np.isfinite(mu).all():
            return np.inf, np.zeros_like(theta)
        residual = weights * (mu - y)
        loss = weights @ (mu - y * eta) + 0.5 * config.context_penalty * np.dot(theta[1:], theta[1:])
        gradient = np.r_[residual.sum(), x.T @ residual + config.context_penalty * theta[1:]]
        return loss, gradient

    bounds = [(None, None)] * len(initial)
    if config.possession_basis == "exponent":
        bounds[1] = (0.0, 1.0)
    return minimize(objective, initial, method="L-BFGS-B", jac=True, bounds=bounds,
                    options={"maxiter": config.max_iter, "ftol": 1e-10, "gtol": 1e-6})


def fit_model(train, stat, config):
    if train[["player_id", "match_id"]].isna().any().any() or train.duplicated(["player_id", "match_id"]).any():
        raise ValueError("Fitting requires unique player-match keys")
    observed = train.loc[valid_observations(train, stat) & valid_context(train)].copy()
    transform = fit_transform(observed, stat, config) if len(observed) else None
    exposure = observed.minutes.sum() / 90
    global_rate = max(float(observed[stat].sum() / exposure), 1e-8) if exposure > 0 else np.nan
    groups = {}
    for group, _ in train.groupby("group"):
        part = observed.loc[observed["group"].eq(group)]
        n, matches, events = len(part), part.match_id.nunique(), float(part[stat].sum())
        rate = max(events / (part.minutes.sum() / 90), 1e-8) if n else np.nan
        reason = ("no_observed_outcomes" if not n else "insufficient_rows" if n < config.min_rows
                  else "insufficient_matches" if matches < config.min_matches
                  else "insufficient_events" if events < config.min_events else "")
        model = GroupFit(0.0, None, rate, n, matches, events, reason)
        if not reason:
            result = _solve(part, stat, transform, config)
            model.optimizer = {"success": bool(result.success), "iterations": int(result.nit),
                               "status": int(result.status)}
            if result.success and np.isfinite(result.x).all():
                model.intercept = float(result.x[0])
                model.coefficients = result.x[1:].tolist()
            else:
                model.reason = "optimizer_failed"
        groups[str(group)] = model
    return Fit(stat, config, transform, groups, global_rate)


def tune(train, validation, stat, candidates=None):
    """Fit every candidate on train and keep the one with the lowest validation Poisson deviance.
    The folds do not have to be in date order (the within-season design holds out player-seasons)."""
    from possession_team_strength_adjustment.evaluation import score_predictions
    candidates = candidates or candidate_configs(stat)
    models = [fit_model(train, stat, config) for config in candidates]
    predictions = [predict_mean(validation, stat, model) for model in models]
    common = valid_observations(validation, stat)
    for prediction in predictions:
        common &= np.isfinite(prediction) & prediction.gt(0)
    if not common.any():
        raise ValueError("No common validation observations for tuning")
    records = []
    for i, (model, prediction) in enumerate(zip(models, predictions)):
        ok = not any(group.reason == "optimizer_failed" for group in model.groups.values())
        records.append({"candidate": i, "config": asdict(model.config), "eligible": ok,
                        **score_predictions(validation.loc[common, stat], prediction[common])})
    eligible = [r for r in records if r["eligible"]]
    if not eligible:
        raise ValueError("Every candidate failed optimization")
    best = min(eligible, key=lambda r: (r["poisson_deviance"], r["candidate"]))
    model = models[best["candidate"]]
    model.selection = {"scope": "validation_fold", "chosen_candidate": best["candidate"], "scores": records}
    return model


def fit(train_df, stat, *, config=None, validation_df=None):
    """Fixed config, or pick the config on validation_df. Default: default_config(stat)."""
    if config is not None and validation_df is not None:
        raise ValueError("Pass a fixed config OR validation data for tuning")
    if validation_df is not None:
        return tune(train_df, validation_df, stat)
    return fit_model(train_df, stat, config or default_config(stat))


# --- using a fit ---

def predict_mean(rows, stat, fitted):
    """Expected count per row (model rate x minutes / 90); NaN where the context is invalid."""
    if fitted.stat != stat:
        raise ValueError("Fitted statistic mismatch")
    result = pd.Series(fitted.global_rate, index=rows.index, dtype=float) * rows.minutes / 90
    valid = valid_context(rows) & np.isfinite(rows.minutes) & rows.minutes.gt(0)
    if fitted.transform is None:
        return result.where(valid)
    matrix = fitted.transform.matrix(rows)
    for group, part in rows.groupby("group"):
        model = fitted.groups.get(str(group))
        if model is None:
            continue
        mask = rows["group"].eq(group).to_numpy()
        if model:
            eta = model.intercept + matrix[mask] @ np.asarray(model.coefficients)
            result.loc[part.index] = np.exp(eta) * part.minutes / 90
        else:
            result.loc[part.index] = model.fallback_rate * part.minutes / 90
    return result.where(valid).rename("expected_count")


def adjustment_factors(rows, stat, fitted):
    """Per row: raw_factor exp(-b'x), the applied (clipped) factor, and why a row got f = 1."""
    if fitted.stat != stat:
        raise ValueError("Fitted statistic mismatch")
    result = pd.DataFrame({"raw_factor": 1.0, "factor": 1.0, "supported": False, "clipped": False,
                           "outside_training_range": False, "fallback_reason": "unseen_position"}, index=rows.index)
    if fitted.transform is None:
        result["fallback_reason"] = "no_observed_outcomes"
        return result
    valid = valid_context(rows)
    outside = fitted.transform.outside_range(rows)
    result["outside_training_range"] = outside
    matrix = fitted.transform.matrix(rows)
    for group, part in rows.groupby("group"):
        model = fitted.groups.get(str(group))
        if model is None:
            continue
        mask = rows["group"].eq(group).to_numpy()
        if not model:
            result.loc[part.index, "fallback_reason"] = model.reason
            continue
        raw = np.exp(-matrix[mask] @ np.asarray(model.coefficients))
        result.loc[part.index, "raw_factor"] = raw
        supported = valid.loc[part.index].to_numpy() & ~outside[mask] & fitted.transform.reference_supported
        applied = np.clip(raw, *fitted.config.factor_bounds)
        result.loc[part.index, "factor"] = np.where(supported, applied, 1.0)
        result.loc[part.index, "supported"] = supported
        result.loc[part.index, "clipped"] = supported & (applied != raw)
        result.loc[part.index, "fallback_reason"] = np.where(
            ~valid.loc[part.index], "invalid_context", np.where(outside[mask], "outside_training_range",
            "" if fitted.transform.reference_supported else "unsupported_reference"))
    return result


def adjust(rows, stat, fitted):
    """Adjusted counts (factor x raw); NaN where the raw value is missing or invalid."""
    return (rows[stat] * adjustment_factors(rows, stat, fitted).factor).where(valid_observations(rows, stat))


def save_fit(fitted, path):
    payload = {"version": VERSION, "stat": fitted.stat, "config": asdict(fitted.config),
               "transform": asdict(fitted.transform) if fitted.transform else None,
               "groups": {name: asdict(model) for name, model in fitted.groups.items()},
               "global_rate": fitted.global_rate, "selection": fitted.selection}
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_fit(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload["version"] != VERSION:
        raise ValueError("Saved model version mismatch")
    config = Config(**{**payload["config"], "factor_bounds": tuple(payload["config"]["factor_bounds"])})
    transform = payload["transform"]
    if transform:
        transform["config"] = config
        transform = Transform(**transform)
    return Fit(payload["stat"], config, transform,
               {name: GroupFit(**model) for name, model in payload["groups"].items()},
               payload["global_rate"], payload["selection"])
