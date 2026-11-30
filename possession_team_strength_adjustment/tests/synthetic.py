"""Known-truth simulations with correlated player skill, context and transfers."""
import numpy as np
import pandas as pd
from scipy.special import expit


def simulate_history(*, n_players=32, matches_per_season=12, years=(2023, 2024, 2025),
                     context_effect=True, dispersion=12.0, missing_fraction=0.0, seed=180,
                     transfer_year=None, schedule="fixed", strength_noise=0.12,
                     possession_noise=0.3):
    if n_players < 8 or n_players % 4 or matches_per_season < 2:
        raise ValueError("Use at least 8 players in multiples of 4 and two matches per season")
    if not 0 <= missing_fraction < 1 or (dispersion is not None and dispersion <= 0):
        raise ValueError("Invalid missingness/dispersion")
    if not years or list(years) != sorted(set(years)):
        raise ValueError("Simulation seasons must be nonempty, ordered and distinct")
    if schedule not in {"fixed", "rotating"} or not np.isfinite([strength_noise, possession_noise]).all() or min(
            strength_noise, possession_noise) < 0:
        raise ValueError("Invalid schedule or context noise")
    if transfer_year is None:
        transfer_year = years[-2] if len(years) >= 3 else years[-1]
    rng = np.random.default_rng(seed)
    strength = np.array([-1.0, 0.6, -0.5, 1.2])
    teams = np.arange(n_players) % 4
    skill = 0.3 * strength[teams] + rng.normal(0, 0.35, n_players)
    # Not the M8 data-generating model: team/skill association and fixed transfer shifts.
    coefficients = np.array([-0.5, 0.08, 0.05, 0.15, 0.1]) if context_effect else np.zeros(5)
    records = []
    for season_index, year in enumerate(years):
        season_skill = rng.normal(0, 0.12, n_players)
        current_teams = teams.copy()
        if season_index and year >= transfer_year:
            current_teams[np.arange(n_players) % 5 == 0] ^= 1
        for match in range(matches_per_season):
            pairings = ([(0, 1), (2, 3)] if schedule == "fixed" else
                        [[(0, 1), (2, 3)], [(0, 2), (1, 3)], [(0, 3), (1, 2)]][match % 3])
            for pair in range(2):
                a, b = pairings[pair]
                drift = rng.normal(0, strength_noise, 2)
                elo = 1500 + 100 * (strength[[a, b]] + drift)
                p = expit(0.7 * (strength[a] - strength[b]) + rng.normal(0, possession_noise))
                for side, team in enumerate([a, b]):
                    own_p = p if side == 0 else 1 - p
                    own_p = float(np.clip(own_p, 0.06, 0.94))
                    venue = 0.5 if side == match % 2 else -0.5
                    logit = np.log(own_p / (1 - own_p))
                    basis = np.array([logit, logit ** 2, (elo[side] - 1500) / 100,
                                      (elo[1 - side] - 1500) / 100, venue])
                    for player in np.flatnonzero(current_teams == team):
                        group = "Center Backs" if (player // 4) % 2 == 0 else "Central Midfielders"
                        intercept = np.log(3.5 if group == "Center Backs" else 2.0)
                        rate = np.exp(intercept + skill[player] + season_skill[player])
                        minutes = float(rng.choice([30, 60, 90], p=[0.1, 0.2, 0.7]))
                        mean = rate * np.exp(basis @ coefficients) * minutes / 90
                        count = (rng.poisson(mean) if dispersion is None else
                                 rng.negative_binomial(dispersion, dispersion / (dispersion + mean)))
                        records.append({"match_id": year * 1000 + match * 2 + pair,
                                        "player_id": int(player), "team_id": team, "opp_id": [b, a][side],
                                        "year": year, "date_utc": pd.Timestamp(f"{year}-08-01", tz="UTC")
                                        + pd.Timedelta(days=7 * match), "group": group, "gender": "female",
                                        "minutes": minutes, "q_own": own_p, "q_opp": 1 - own_p,
                                        "own_elo": elo[side], "opp_elo": elo[1 - side],
                                        "venue_c": venue, "is_home": int(venue > 0),
                                        "interceptions": float(count), "true_mean": mean,
                                        "true_reference_rate": rate,
                                        "true_factor": float(np.exp(-basis @ coefficients))})
    frame = pd.DataFrame(records)
    if missing_fraction:
        frame.loc[rng.random(len(frame)) < missing_fraction, "interceptions"] = np.nan
    return frame, {"coefficients": coefficients.tolist(), "context_effect": context_effect,
                   "dispersion": dispersion, "seed": seed, "transfer_year": transfer_year,
                   "schedule": schedule, "strength_noise": strength_noise,
                   "possession_noise": possession_noise}


def rate_recovery(truth, estimates):
    truth, estimates = np.asarray(truth, float), np.asarray(estimates, float)
    valid = np.isfinite(truth) & np.isfinite(estimates)
    if not valid.any():
        raise ValueError("No finite reference-rate estimates")
    delta = estimates[valid] - truth[valid]
    return {"n_estimates": int(valid.sum()), "bias": float(delta.mean()),
            "rmse": float(np.sqrt((delta ** 2).mean())),
            "rank_correlation": float(pd.Series(truth[valid]).corr(pd.Series(estimates[valid]), method="spearman"))}
