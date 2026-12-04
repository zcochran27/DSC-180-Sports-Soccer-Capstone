"""How the Poisson rate model is judged, always against raw counts, on held-out player-seasons.

1. Held-out games: each player-season's odd games build a profile that predicts its even games
   (and vice versa). Raw and adjusted histories use the same profile estimator and the same shared
   context model; only the history counts differ. Scored by Poisson deviance (lower is better),
   with a paired bootstrap over whole blocks (team-seasons).
2. Consistency: split-half reliability (odd vs even games) and game-to-game variability per
   player-season.
3. Context removal: what is left of the link between a game's per-90 (relative to the player's
   season) and that game's possession / opponent Elo, plus possession and opponent-tier swings.
4. Safety: total volume kept and rank correlation with raw.

Per-90 always means 90 * sum(count) / sum(minutes) (a ratio of sums).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.sparse import csr_matrix, hstack, vstack
from scipy.special import expit, xlogy
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.preprocessing import OneHotEncoder

from possession_team_strength_adjustment.accuracy_model import binomial_deviance_rows, valid_pairs
from possession_team_strength_adjustment.poisson_rate_model import valid_context
from possession_team_strength_adjustment.stats import valid_observations


# --- 1a. scoring ---

def poisson_deviance_rows(y, mean):
    y, mean = np.asarray(y, float), np.asarray(mean, float)
    if y.shape != mean.shape or y.ndim != 1:
        raise ValueError("Observed counts and expected counts must be aligned vectors")
    if not (np.isfinite(y).all() and (y >= 0).all() and np.isfinite(mean).all() and (mean > 0).all()):
        raise ValueError("Scoring requires finite nonnegative outcomes and positive expected counts")
    return 2 * (xlogy(y, y / mean) - y + mean)


def score_predictions(y, mean):
    y, mean = np.asarray(y, float), np.asarray(mean, float)
    if not len(y):
        raise ValueError("No common eligible observations")
    deviance = poisson_deviance_rows(y, mean)
    observed = float(y.sum())
    return {"n_rows": len(y), "mae": float(np.abs(y - mean).mean()),
            "rmse": float(np.sqrt(((y - mean) ** 2).mean())),
            "poisson_deviance": float(deviance.mean()),
            "observed_total": observed, "predicted_total": float(mean.sum()),
            "total_calibration": float(mean.sum() / observed) if observed > 0 else np.nan}


def common_cohort(rows, stat, predictions):
    """Rows every compared prediction can score (one shared cohort for all methods)."""
    if not rows.index.is_unique:
        raise ValueError("Evaluation row index must be unique")
    eligible = valid_observations(rows, stat)
    for name, prediction in predictions.items():
        if not isinstance(prediction, pd.Series) or not prediction.index.equals(rows.index):
            raise ValueError(f"{name}: prediction indexes must exactly match evaluation rows")
        eligible &= np.isfinite(prediction) & prediction.gt(0)
    return eligible


def score_table(rows, stat, predictions):
    common = common_cohort(rows, stat, predictions)
    records = []
    for method, predicted in predictions.items():
        if not common.any():
            continue
        record = score_predictions(rows.loc[common, stat], predicted[common])
        for column, label in [("player_id", "n_players"), ("match_id", "n_matches")]:
            if column in rows:
                record[label] = int(rows.loc[common, column].nunique())
        records.append({"method": method, "eligible_fraction": float(common.mean()), **record})
    return pd.DataFrame(records)


def block_bootstrap_difference(rows, stat, baseline, candidate, block, *, n_boot=1000, seed=180):
    """Candidate-minus-baseline mean deviance; resamples whole blocks (e.g. team-seasons) in pairs.
    Negative favours the candidate. Conditions on the fitted model."""
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    valid = common_cohort(rows, stat, {"baseline": baseline, "candidate": candidate})
    if not valid.any() or rows.loc[valid, block].isna().any():
        raise ValueError("Bootstrap needs observed outcomes and block IDs")
    y = rows.loc[valid, stat]
    difference = poisson_deviance_rows(y, candidate[valid]) - poisson_deviance_rows(y, baseline[valid])
    return _bootstrap_blocks(difference, np.ones(len(difference)), rows.loc[valid, block], n_boot, seed)


def _bootstrap_blocks(difference, size, block, n_boot, seed):
    """sum(difference) / sum(size), with a 95% interval that resamples whole blocks."""
    grouped = pd.DataFrame({"block": np.asarray(block), "difference": np.asarray(difference, float),
                            "size": np.asarray(size, float)})
    blocks = grouped.groupby("block")[["difference", "size"]].sum()
    if len(blocks) < 2:
        raise ValueError("At least two blocks are required")
    rng = np.random.default_rng(seed)
    totals, sizes = blocks["difference"].to_numpy(), blocks["size"].to_numpy()
    boot = []
    for _ in range(n_boot):
        sampled = rng.integers(0, len(blocks), size=len(blocks))
        boot.append(totals[sampled].sum() / sizes[sampled].sum())
    return {"difference": float(totals.sum() / sizes.sum()), "ci_lower": float(np.quantile(boot, 0.025)),
            "ci_upper": float(np.quantile(boot, 0.975)), "n_blocks": len(blocks),
            "n_rows": len(grouped), "n_boot": n_boot}


# --- 1b. shared context model and profile predictor for held-out games ---

def _context_basis(rows, elo_center):
    """[possession logit, logit^2, (opponent Elo - center)/100, venue]."""
    logit = np.log(rows.q_own.to_numpy(float) / rows.q_opp.to_numpy(float))
    venue = rows.venue_c if "venue_c" in rows else rows.is_home - 0.5
    return np.column_stack([logit, logit ** 2, (rows.opp_elo.to_numpy(float) - elo_center) / 100,
                            venue.to_numpy(float)])


@dataclass
class SharedContext:
    elo_center: float
    coefficients: dict          # position group -> context coefficients

    def factors(self, rows):
        basis = _context_basis(rows, self.elo_center)
        result = np.full(len(rows), np.nan)
        valid = valid_context(rows).to_numpy()
        for group, coefficients in self.coefficients.items():
            mask = rows["group"].astype(str).eq(group).to_numpy() & valid
            result[mask] = np.exp(basis[mask] @ coefficients)
        return pd.Series(result, index=rows.index)


def fit_shared_context(train, stat, *, penalty=0.01):
    """One penalized Poisson regression per position group (context + player indicators), fitted on
    the fit fold and reused for raw and adjusted histories alike. Only its context part is used."""
    train = train.loc[valid_observations(train, stat) & valid_context(train)]
    matches = train.drop_duplicates(["match_id", "team_id"])
    center = float(matches.opp_elo.mean())
    basis = _context_basis(train, center)
    coefficients = {}
    for group in sorted(train["group"].astype(str).unique()):
        mask = train["group"].astype(str).eq(group).to_numpy()
        part = train.loc[mask]
        if part[stat].sum() <= 0:
            coefficients[group] = np.zeros(basis.shape[1])
            continue
        players = OneHotEncoder(handle_unknown="ignore").fit_transform(part[["player_id"]])
        x = hstack([csr_matrix(basis[mask]), players]).tocsr()
        exposure = part.minutes / 90
        model = PoissonRegressor(alpha=penalty, max_iter=1000)
        model.fit(x, part[stat] / exposure, sample_weight=exposure)
        coefficients[group] = model.coef_[:basis.shape[1]]
    return SharedContext(center, coefficients)


@dataclass
class ProfilePredictor:
    stat: str
    context: SharedContext
    player_rates: pd.Series
    population_rates: pd.Series
    calibration: pd.Series

    def predict_mean(self, rows):
        keys = pd.MultiIndex.from_arrays([rows.player_id, rows["group"]], names=["player_id", "group"])
        rates = self.player_rates.reindex(keys).to_numpy()
        fallback = rows["group"].map(self.population_rates).to_numpy()
        rates = np.where(np.isfinite(rates), rates, fallback)
        return (pd.Series(rates, index=rows.index) * self.context.factors(rows)
                * rows["group"].map(self.calibration) * rows.minutes / 90)


def fit_profile_predictor(history, stat, counts, context, *, prior_minutes=180):
    """Player rate from the history games, shrunk toward the position rate with prior_minutes of
    position-average play, times the shared context factor, calibrated to the history totals."""
    if not counts.index.equals(history.index):
        raise ValueError("History counts must align with history rows")
    valid = valid_observations(history, stat) & valid_context(history)
    if not (np.isfinite(counts[valid]) & counts[valid].ge(0)).all():
        raise ValueError("Every eligible history outcome must have a count")
    work = history.loc[valid, ["player_id", "group", "minutes", stat]].copy()
    work["adjusted"] = counts[valid]
    group = work.groupby("group")[["adjusted", "minutes"]].sum()
    population = (90 * group.adjusted / group.minutes).clip(lower=1e-6)
    player = work.groupby(["player_id", "group"])[["adjusted", "minutes"]].sum()
    prior = player.index.get_level_values("group").map(population).to_numpy()
    player_rates = (player.adjusted + prior_minutes / 90 * prior) / ((player.minutes + prior_minutes) / 90)
    predictor = ProfilePredictor(stat, context, player_rates, population, pd.Series(1.0, index=group.index))
    expected = predictor.predict_mean(history.loc[valid]).groupby(work["group"]).sum()
    predictor.calibration = work.groupby("group")[stat].sum().clip(lower=1e-6) / expected
    return predictor


def heldout_predictions(rows, stat, counts, context):
    """{method: predicted count}. Odd games of each player-season predict its even games and vice versa.
    rows need player_season; profiles are keyed by player-season."""
    work = rows.assign(player_id=rows.player_season)
    order = work.sort_values(["player_season", "date_utc", "match_id"]).groupby("player_season").cumcount()
    odd = (order.reindex(work.index) % 2).eq(1)
    predictions = {name: pd.Series(np.nan, index=work.index) for name in counts}
    for history in (odd, ~odd):
        past, target = work[history], work[~history]
        for name, values in counts.items():
            predictor = fit_profile_predictor(past, stat, values[history], context)
            predictions[name].loc[target.index] = predictor.predict_mean(target)
    return predictions


# --- 2-4. consistency, context removal, safety (frames keyed by player_id / year / group) ---

def _observed_rows(df, column):
    values = pd.to_numeric(df[column], errors="coerce")
    minutes = pd.to_numeric(df["minutes"], errors="coerce")
    valid = np.isfinite(values) & values.ge(0) & np.isfinite(minutes) & minutes.gt(0)
    return df.loc[valid].assign(**{column: values[valid], "minutes": minutes[valid]})


def per90(count, minutes):
    return 90 * count / minutes


def _player_season_rates(df, column, keep):
    part = df.loc[keep.reindex(df.index, fill_value=False)]
    sums = part.groupby(["player_id", "year", "group"])[[column, "minutes"]].sum(min_count=1)
    return per90(sums[column], sums["minutes"]), sums["minutes"]


def split_half_reliability(df, column, min_matches=7):
    """Odd vs even games (date order) of each player-season; Spearman-Brown corrected correlation of
    the two halves' per-90, per position group. Closer to 1 = more consistent."""
    df = _observed_rows(df, column)
    df = df.sort_values(["player_id", "year", "date_utc", "match_id"]).copy()
    order = df.groupby(["player_id", "year", "group"]).cumcount()
    n_games = df.groupby(["player_id", "year", "group"])["match_id"].transform("size")
    df = df[n_games >= min_matches]
    odd = (order[df.index] % 2 == 1)
    rate_odd, _ = _player_season_rates(df, column, odd)
    rate_even, _ = _player_season_rates(df, column, ~odd)
    both = pd.concat([rate_odd.rename("odd"), rate_even.rename("even")], axis=1).dropna()
    rows = []
    for group, part in both.groupby(level="group"):
        r = part["odd"].corr(part["even"])
        rows.append({"group": group, "n_players": len(part), "split_half_r": 2 * r / (1 + r)})
    return pd.DataFrame(rows)


def game_to_game_cv(frame, column="value"):
    """Per player-season: (minutes-weighted SD of per-90 across games) / season per-90."""
    part = frame.assign(rate=90 * frame[column] / frame.minutes)
    totals = part.groupby("player_id")[[column, "minutes"]].sum()
    mean = 90 * totals[column] / totals.minutes
    spread = ((part.rate - part.player_id.map(mean)) ** 2 * part.minutes).groupby(part.player_id).sum()
    return (np.sqrt(spread / totals.minutes) / mean).where(mean > 0)


def within_player_context(frame, column="value", min_minutes=45):
    """Demean per-90 and context inside each player-season, then measure what is left.
    corr_*: correlation of the deviations. per_10pct_possession / per_100_opp_elo: change in per-90 for
    +10 points of own possession / +100 opponent Elo, as a share of the average per-90 (0 = removed)."""
    part = frame[frame.minutes >= min_minutes].copy()
    part["rate"] = 90 * part[column] / part.minutes
    keys = part.player_id
    d_rate = part.rate - part.groupby(keys).rate.transform("mean")
    d_q = part.q_own - part.groupby(keys).q_own.transform("mean")
    d_opp = part.opp_elo - part.groupby(keys).opp_elo.transform("mean")
    level = part.rate.mean()
    slope = lambda x: float(np.dot(d_rate, x) / np.dot(x, x)) if np.dot(x, x) > 0 else np.nan
    return {"corr_possession": float(d_rate.corr(d_q)), "corr_opp_elo": float(d_rate.corr(d_opp)),
            "per_10pct_possession": slope(d_q) * 0.10 / level if level else np.nan,
            "per_100_opp_elo": slope(d_opp) * 100 / level if level else np.nan}


def swing_test(df, column, min_games_each=3, n_boot=300, seed=0):
    """Per player-season with >= min_games_each games in BOTH the top and bottom third of own possession:
    swing = per-90 in high-possession games - per-90 in low-possession games. Per position group,
    relative_swing = mean swing / mean level. Target after adjustment: ~0."""
    df = _observed_rows(df, column)
    low_cut, high_cut = df["q_own"].quantile([1 / 3, 2 / 3])
    df = df.copy()
    df["tier"] = np.where(df["q_own"] >= high_cut, "high", np.where(df["q_own"] <= low_cut, "low", "mid"))
    df = df[df["tier"] != "mid"]
    keys = ["player_id", "year", "group"]
    sums = df.groupby(keys + ["tier"])[[column, "minutes"]].sum()
    games = df.groupby(keys + ["tier"]).size().rename("games")
    table = pd.concat([sums, games], axis=1).reset_index()
    table["rate"] = per90(table[column], table["minutes"])
    wide = table.pivot_table(index=keys, columns="tier", values=["rate", "games"]).dropna()
    wide = wide[(wide[("games", "high")] >= min_games_each) & (wide[("games", "low")] >= min_games_each)]
    swing = (wide[("rate", "high")] - wide[("rate", "low")]).rename("swing").reset_index()
    swing["level"] = ((wide[("rate", "high")] + wide[("rate", "low")]) / 2).rename("level").reset_index()["level"]
    rng = np.random.default_rng(seed)
    rows = []
    for group, part in swing.groupby("group"):
        values = part["swing"].to_numpy()
        boots = [rng.choice(values, size=len(values)).mean() for _ in range(n_boot)]
        mean_level = part["level"].mean()
        rows.append({"group": group, "n_player_seasons": len(part), "mean_swing": values.mean(),
                     "relative_swing": values.mean() / mean_level if mean_level else np.nan,
                     "swing_ci_low": np.percentile(boots, 2.5), "swing_ci_high": np.percentile(boots, 97.5)})
    return pd.DataFrame(rows)


def _opponent_tiers(df, column):
    df = _observed_rows(df, column)
    low_cut, high_cut = df["opp_elo"].quantile([1 / 3, 2 / 3])
    df = df.copy()
    df["tier"] = np.where(df["opp_elo"] >= high_cut, "strong", np.where(df["opp_elo"] <= low_cut, "weak", "mid"))
    return df


def _tier_table(df, column):
    keys = ["player_id", "year", "group"]
    sums = df.groupby(keys + ["tier"])[[column, "minutes"]].sum()
    games = df.groupby(keys + ["tier"]).size().rename("games")
    table = pd.concat([sums, games], axis=1).reset_index()
    table["rate"] = per90(table[column], table["minutes"])
    return table.pivot_table(index=keys, columns="tier", values=["rate", "games"]).dropna()


def opponent_swing_test(df, column, min_games_each=3, n_boot=200, seed=0):
    """Same player-season, strongest vs weakest third of opponents (by pre-match Elo):
    relative_swing = sum(per-90 strong - per-90 weak) / sum(average of the two). Target: ~0.
    Negative raw = harder to produce against strong opponents."""
    df = _opponent_tiers(df, column)
    wide = _tier_table(df[df["tier"] != "mid"], column)
    wide = wide[(wide[("games", "strong")] >= min_games_each) & (wide[("games", "weak")] >= min_games_each)]
    swing = (wide[("rate", "strong")] - wide[("rate", "weak")]).to_numpy()
    level = ((wide[("rate", "strong")] + wide[("rate", "weak")]) / 2).to_numpy()
    if len(swing) == 0 or level.sum() <= 0:
        return {"n_player_seasons": len(swing), "mean_swing": np.nan, "relative_swing": np.nan,
                "ci_low": np.nan, "ci_high": np.nan}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(swing), len(swing))
        boots.append(swing[pick].sum() / max(level[pick].sum(), 1e-9))
    return {"n_player_seasons": len(swing), "mean_swing": swing.mean(), "relative_swing": swing.sum() / level.sum(),
            "ci_low": np.percentile(boots, 2.5), "ci_high": np.percentile(boots, 97.5)}


def opponent_tier_profile(df, column, min_games_each=3, n_boot=200, seed=0):
    """Same player-season vs strong / weak opponents, each relative to games against middle-third
    opponents: strong_vs_mid and weak_vs_mid as shares of the middle-opponent per-90."""
    df = _opponent_tiers(df, column)
    wide = _tier_table(df, column)
    enough = (wide[("games", "strong")] >= min_games_each) & (wide[("games", "mid")] >= min_games_each) \
        & (wide[("games", "weak")] >= min_games_each)
    wide = wide[enough]
    mid = wide[("rate", "mid")].to_numpy()
    strong_gap = (wide[("rate", "strong")] - wide[("rate", "mid")]).to_numpy()
    weak_gap = (wide[("rate", "weak")] - wide[("rate", "mid")]).to_numpy()
    if len(mid) == 0 or mid.sum() <= 0:
        return {"n_player_seasons": len(mid), "strong_vs_mid": np.nan, "weak_vs_mid": np.nan,
                "strong_ci_low": np.nan, "strong_ci_high": np.nan, "weak_ci_low": np.nan, "weak_ci_high": np.nan}
    rng = np.random.default_rng(seed)
    strong_boot, weak_boot = [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(mid), len(mid))
        level = max(mid[pick].sum(), 1e-9)
        strong_boot.append(strong_gap[pick].sum() / level)
        weak_boot.append(weak_gap[pick].sum() / level)
    return {"n_player_seasons": len(mid),
            "strong_vs_mid": strong_gap.sum() / mid.sum(), "weak_vs_mid": weak_gap.sum() / mid.sum(),
            "strong_ci_low": np.percentile(strong_boot, 2.5), "strong_ci_high": np.percentile(strong_boot, 97.5),
            "weak_ci_low": np.percentile(weak_boot, 2.5), "weak_ci_high": np.percentile(weak_boot, 97.5)}


def safety_checks(df, raw_col, adjusted_col):
    """Total volume kept, factor range, and rank correlation of player-season per-90 (600+ minutes)."""
    df = _observed_rows(_observed_rows(df, raw_col), adjusted_col)
    factor = (df[adjusted_col] / df[raw_col]).replace([np.inf, -np.inf], np.nan).dropna()
    sums = df.groupby(["player_id", "year", "group"])[[raw_col, adjusted_col, "minutes"]].sum()
    sums = sums[sums["minutes"] >= 600]
    rank_corr = per90(sums[raw_col], sums["minutes"]).corr(per90(sums[adjusted_col], sums["minutes"]),
                                                           method="spearman")
    return {"mass_ratio": df[adjusted_col].sum() / df[raw_col].sum(),
            "factor_min": factor.min(), "factor_max": factor.max(),
            "share_factor_outside_0.5_2": float(((factor < 0.5) | (factor > 2)).mean()),
            "rank_corr_with_raw": rank_corr}


def _weighted(table, column, weight):
    if column not in table:           # no player-season qualified for this check
        return np.nan
    table = table.dropna(subset=[column])
    return float(np.average(table[column], weights=table[weight])) if len(table) else np.nan


def consistency_metrics(rows, counts, stat, min_games=7):
    """One row per method (raw and adjusted) of consistency, context-removal and safety numbers.
    rows need player_season and main_group; metrics are per player-season at its main position."""
    def frame_for(values):
        frame = rows.assign(player_id=rows.player_season, group=rows.main_group)
        return frame.assign(value=values).dropna(subset=["value"])
    raw_frame = frame_for(counts["raw"])
    raw_cv = game_to_game_cv(raw_frame)
    records = []
    for name, values in counts.items():
        frame = frame_for(values)
        half = split_half_reliability(frame, "value", min_matches=min_games)
        swing = swing_test(frame, "value", n_boot=50)
        opponent = opponent_swing_test(frame, "value", n_boot=50)
        tiers = opponent_tier_profile(frame, "value", n_boot=50)
        safety = safety_checks(raw_frame.assign(adjusted=frame.value), "value", "adjusted")
        cv = pd.concat([raw_cv, game_to_game_cv(frame)], axis=1, keys=["raw", "adjusted"]).dropna()
        records.append({"stat": stat, "method": name,
                        "split_half_r": _weighted(half, "split_half_r", "n_players"),
                        "game_to_game_cv": float(cv.adjusted.median()),
                        # ties (spread unchanged up to rounding) do not count as less variable
                        "share_less_variable_than_raw": float((cv.adjusted < cv.raw * (1 - 1e-9)).mean()),
                        **within_player_context(frame),
                        "possession_swing": _weighted(swing, "relative_swing", "n_player_seasons"),
                        "opponent_swing": opponent["relative_swing"],
                        "strong_vs_mid": tiers["strong_vs_mid"], "weak_vs_mid": tiers["weak_vs_mid"],
                        "mass_ratio": safety["mass_ratio"], "rank_corr_with_raw": safety["rank_corr_with_raw"]})
    return pd.DataFrame(records)


# --- 5. accuracy: success rates part / whole, scored with the binomial deviance ---
# Season accuracy is always sum(successes) / sum(attempts). The per-90 helpers above are reused by
# passing minutes = 90 x attempts, so their "per-90" becomes successes / attempts (a ratio of sums).

def fit_shared_accuracy_context(train, part, whole, *, penalty=0.01):
    """One penalized logistic regression per position group (context + player-season indicators) on the
    fit fold; only its context part is used, as an odds multiplier exp(c'x) (SharedContext.factors).
    Penalty scaled like fit_shared_context (penalty x total attempt weight)."""
    train = train.loc[valid_pairs(train, part, whole) & valid_context(train)]
    matches = train.drop_duplicates(["match_id", "team_id"])
    center = float(matches.opp_elo.mean())
    basis = _context_basis(train, center)
    coefficients = {}
    for group in sorted(train["group"].astype(str).unique()):
        mask = train["group"].astype(str).eq(group).to_numpy()
        rows = train.loc[mask]
        wins, tries = rows[part].to_numpy(float), rows[whole].to_numpy(float)
        if wins.sum() <= 0 or wins.sum() >= tries.sum():
            coefficients[group] = np.zeros(basis.shape[1])
            continue
        players = OneHotEncoder(handle_unknown="ignore").fit_transform(rows[["player_id"]])
        x = hstack([csr_matrix(basis[mask]), players]).tocsr()
        # each game twice: its successes (label 1) and its failures (label 0), weighted by the counts
        x2 = vstack([x, x]).tocsr()
        y2 = np.r_[np.ones(len(rows)), np.zeros(len(rows))]
        w2 = np.r_[wins, tries - wins]
        keep = w2 > 0
        model = LogisticRegression(C=1 / (penalty * w2.sum()), max_iter=2000)
        model.fit(x2[keep], y2[keep], sample_weight=w2[keep])
        coefficients[group] = model.coef_[0, :basis.shape[1]]
    return SharedContext(center, coefficients)


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


@dataclass
class AccuracyProfile:
    context: SharedContext
    player_logits: pd.Series
    population_logits: pd.Series
    shift: pd.Series

    def predict_prob(self, rows):
        keys = pd.MultiIndex.from_arrays([rows.player_id, rows["group"]], names=["player_id", "group"])
        logit = self.player_logits.reindex(keys).to_numpy()
        fallback = rows["group"].map(self.population_logits).to_numpy(float)
        logit = np.where(np.isfinite(logit), logit, fallback)
        context = np.log(self.context.factors(rows).to_numpy(float))
        shift = rows["group"].map(self.shift).fillna(0).to_numpy(float)
        return pd.Series(expit(logit + context + shift), index=rows.index)


def fit_accuracy_profile(history, part, whole, successes, attempts, context, *, prior_games=2):
    """Player accuracy from the history games, shrunk toward the position accuracy with prior_games of
    position-average attempts (like the 180 prior minutes of the count profile), plus the shared context
    on the logit scale, with a per-group shift so expected raw successes match the raw history."""
    valid = valid_pairs(history, part, whole) & valid_context(history)
    work = history.loc[valid, ["player_id", "group", part, whole]].copy()
    work["s"], work["n"] = successes[valid], attempts[valid]
    if not (np.isfinite(work[["s", "n"]].to_numpy(float)).all() and work.n.gt(0).all()):
        raise ValueError("Every eligible history game needs successes and attempts")
    group = work.groupby("group")[["s", "n"]].sum()
    population = (group.s / group.n).clip(1e-6, 1 - 1e-6)
    per_game = work.groupby("group").n.mean()
    player = work.groupby(["player_id", "group"])[["s", "n"]].sum()
    level = player.index.get_level_values("group")
    prior_n = prior_games * level.map(per_game).to_numpy(float)
    prior_p = level.map(population).to_numpy(float)
    accuracy = (player.s.to_numpy(float) + prior_n * prior_p) / (player.n.to_numpy(float) + prior_n)
    profile = AccuracyProfile(context, pd.Series(_logit(accuracy), index=player.index),
                              pd.Series(_logit(population), index=population.index), pd.Series(dtype=float))
    base_logit = pd.Series(_logit(profile.predict_prob(history.loc[valid])), index=work.index)
    shifts = {}
    for g, idx in work.groupby("group").groups.items():
        n, target, eta = work.loc[idx, whole].to_numpy(float), work.loc[idx, part].sum(), base_logit[idx].to_numpy()
        gap = lambda d: (n * expit(eta + d)).sum() - target
        finite = np.isfinite(eta).all()
        shifts[g] = brentq(gap, -20, 20) if finite and gap(-20) < 0 < gap(20) else 0.0
    profile.shift = pd.Series(shifts)
    return profile


def heldout_accuracy_predictions(rows, part, whole, histories, context):
    """{method: predicted accuracy}. histories = {method: (successes, attempts)}; odd games of each
    player-season predict its even games and vice versa (rows need player_season)."""
    work = rows.assign(player_id=rows.player_season)
    order = work.sort_values(["player_season", "date_utc", "match_id"]).groupby("player_season").cumcount()
    odd = (order.reindex(work.index) % 2).eq(1)
    predictions = {name: pd.Series(np.nan, index=work.index) for name in histories}
    for history in (odd, ~odd):
        past, target = work[history], work[~history]
        for name, (successes, attempts) in histories.items():
            profile = fit_accuracy_profile(past, part, whole, successes[history], attempts[history], context)
            predictions[name].loc[target.index] = profile.predict_prob(target)
    return predictions


def _accuracy_common(rows, part, whole, predictions):
    common = valid_pairs(rows, part, whole)
    for prediction in predictions.values():
        common &= np.isfinite(prediction) & prediction.gt(0) & prediction.lt(1)
    return common


def score_binomial_table(rows, part, whole, predictions):
    """Per method: binomial deviance per attempt on raw outcomes (lower is better), on one shared cohort."""
    common = _accuracy_common(rows, part, whole, predictions)
    s, n = rows.loc[common, part], rows.loc[common, whole]
    records = []
    for method, p in predictions.items():
        if not common.any():
            continue
        deviance = binomial_deviance_rows(s, n, p[common])
        records.append({"method": method, "n_rows": int(common.sum()), "n_attempts": float(n.sum()),
                        "binomial_deviance": float(deviance.sum() / n.sum()),
                        "observed_accuracy": float(s.sum() / n.sum()),
                        "predicted_accuracy": float((n * p[common]).sum() / n.sum())})
    return pd.DataFrame(records)


def binomial_bootstrap_difference(rows, part, whole, baseline, candidate, block, *, n_boot=1000, seed=180):
    """Candidate-minus-baseline binomial deviance per attempt, resampling whole blocks. Negative favours
    the candidate."""
    common = _accuracy_common(rows, part, whole, {"baseline": baseline, "candidate": candidate})
    s, n = rows.loc[common, part], rows.loc[common, whole]
    difference = binomial_deviance_rows(s, n, candidate[common]) - binomial_deviance_rows(s, n, baseline[common])
    return _bootstrap_blocks(difference, n.to_numpy(float), rows.loc[common, block], n_boot, seed)


def accuracy_consistency(rows, histories, part, min_games=7):
    """One row per method: split-half reliability of season accuracy, what is left of the link between a
    game's accuracy (relative to the player's season) and possession / opponent Elo, swings, and rank
    correlation with raw season accuracy. Games with 0 attempts are left out.
    histories = {method: (successes, attempts)}; rows need player_season and main_group."""
    def frame_for(successes, attempts):
        frame = rows.assign(player_id=rows.player_season, group=rows.main_group,
                            value=successes, minutes=90 * attempts)
        return frame.dropna(subset=["value", "minutes"]).loc[lambda f: f.minutes.gt(0)]
    raw_frame = frame_for(*histories["raw"])
    raw_season = raw_frame.groupby("player_id")[["value", "minutes"]].sum()
    records = []
    for name, (successes, attempts) in histories.items():
        frame = frame_for(successes, attempts)
        half = split_half_reliability(frame, "value", min_matches=min_games)
        swing = swing_test(frame, "value", n_boot=50)
        opponent = opponent_swing_test(frame, "value", n_boot=50)
        tiers = opponent_tier_profile(frame, "value", n_boot=50)
        season = frame.groupby("player_id")[["value", "minutes"]].sum()
        both = pd.concat([raw_season.value / raw_season.minutes, season.value / season.minutes], axis=1,
                         keys=["raw", "method"]).dropna()
        records.append({"stat": part, "method": name,
                        "season_accuracy": float(90 * season.value.sum() / season.minutes.sum()),
                        "split_half_r": _weighted(half, "split_half_r", "n_players"),
                        **within_player_context(frame),
                        "possession_swing": _weighted(swing, "relative_swing", "n_player_seasons"),
                        "opponent_swing": opponent["relative_swing"],
                        "strong_vs_mid": tiers["strong_vs_mid"], "weak_vs_mid": tiers["weak_vs_mid"],
                        "rank_corr_with_raw": float(both.raw.corr(both.method, method="spearman"))})
    return pd.DataFrame(records)


# --- 6. baseline: a fixed 50/50 possession correction ---
# Wyscout's possession-adjusted defensive stats scale a count by 50 / (opponent possession %), assuming the
# count grows in proportion to the opponent's time on the ball. The same proportional rule is used here on the
# possession share that creates the opportunity (stats.exposure), to compare it with the count model.

POSSESSION_BINS = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0)


def fixed_possession_adjust(rows, stat):
    """count x 0.5 / q, with q = opponent possession for defensive stats and own possession for on-ball stats.
    Stats without an exposure, and rows without a valid share, keep their raw value."""
    from possession_team_strength_adjustment.stats import exposure
    values = pd.to_numeric(rows[stat], errors="coerce").astype(float)
    side = exposure(stat)
    if side is None:
        return values
    q = pd.to_numeric(rows["q_opp" if side == "opponent" else "q_own"], errors="coerce")
    return (values * 0.5 / q).where(q > 0, values)


def per90_by_possession(rows, counts, stat, bins=POSSESSION_BINS):
    """Pooled per-90 (sum of values / sum of minutes x 90) by own-possession bucket, one row per method."""
    bucket = pd.cut(rows["q_own"], list(bins), include_lowest=True)
    records = []
    for method, values in counts.items():
        frame = pd.DataFrame({"value": values, "minutes": rows["minutes"], "bucket": bucket}).dropna()
        sums = frame.groupby("bucket", observed=True)[["value", "minutes"]].sum()
        for interval, row in sums.iterrows():
            records.append({"stat": stat, "method": method, "own_possession": str(interval),
                            "games": int((frame.bucket == interval).sum()), "per90": per90(row.value, row.minutes)})
    return pd.DataFrame(records)

