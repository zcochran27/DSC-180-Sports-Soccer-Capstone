# Possession / opponent-strength adjustment of player match stats (Poisson rate model)

Makes a player's per-game counts comparable by removing the context of each game: the team's
possession share, the opponent's strength (pre-match Elo) and home/away. The reference game is
50% possession, an average-strength opponent and a neutral venue.

## Design (within one season)
- **Cohort:** every player-season 2021-2025 with at least 7 games of 15+ minutes (Fall regular
  season, tournaments removed, outfield only). Seasons need not be consecutive.
- **Split:** whole player-seasons held out, grouped by main team-season: 60% fit / 20% validation /
  20% test (`within_season.split_player_seasons`).
- **Own-team Elo is not adjusted:** it barely moves inside a season, so it cannot be learned here.
- **Stats:** all 93 outfield volume stats (`stats.STATS`), including goals, assists, xG and xA.
  The 8 combined stats in `stats.COMBINED` (np_goals, np_xg, failed_passes, failed_dribbles,
  failed_offensive_duels, goals_minus_xg, xa_minus_assists, card_weight) are never fitted: they are
  rebuilt from the adjusted parts. A stat (or position group) with too few events keeps its raw values.
- **Chance stats (optional):** `stats.CHANCE_STATS` (15 stats from `chance_origins/`, e.g. chances involved,
  turnover chances lost / won) are not in `STATS`; set `INCLUDE_CHANCE_STATS = True` in notebooks 00 and 01 to
  export and fit them too.

## Poisson rate model (`poisson_rate_model.py`)
Per position group g, for player i in match m:

    log mu_im = log(t_im / 90) + a_g + b_g' x_im

- t = minutes played (offset, so the model describes a per-90 rate).
- x = possession (exponent form `log(q/0.5)` or a spline in q) + `(opponent Elo - c)/100` + venue
  (+1/2 home, -1/2 away). Every feature is 0 in the reference game.
- Fitted by minimizing the minutes-weighted Poisson loss `sum w (e^eta - r*eta)` plus ridge
  penalties on b (L-BFGS-B), with r = count per 90 and w = minutes share.
- Settings (possession form, penalty 0.01 or 0.1) are picked on the validation fold.
- Adjustment factor `f = clip(exp(-b_g' x), 0.5, 2)`, adjusted count = f x raw count. f = 1 when the
  context is invalid or outside the training range, or the group has too little data.

## v4: total + accuracy (`accuracy_model.py`, notebook 02)
In v3 every count is fitted on its own, so a part (successful passes) is then capped at its whole (passes).
v4 keeps the v3 Poisson rate model for every total. For each pair in `stats.ACCURACY_PAIRS` it fits
an accuracy model instead:
- `successes ~ Binomial(attempts, p)` and `logit p = a_g + c_g' x`, using the same context features and candidate
  settings as the count model, picked on validation by binomial deviance.
- Adjustment on the odds scale: `r = clip(exp(-c_g' x), 0.5, 2)` and `p_adj = p r / (p r + 1 - p)`, which stays in [0,1]
  and leaves 0% / 100% games unchanged. Then `part_adj = whole_adj x p_adj`, so no cap is needed.
- Shots chain: shots -> shots_on_target -> goals (goals per shot on target). Raw rows with goals >
  shots_on_target (about 0.2% of goal games) get `goals_adj = NaN`. head_shots, penalties and successful_penalties
  stay as in v3.
- Evaluation: raw vs v3 vs v4 for accuracy (binomial deviance, context link, split-half) and for the
  successful count (the v3 checks). Results go to `results/v4_accuracy/<gender>/`. v3 is unchanged.

## Evaluation (`within_season.py`, test fold, model vs raw)
Odd games predict even games (same profile estimator and shared context model for raw and adjusted); split-half
reliability; game-to-game variability per player-season; within-player-season link of per-90 to
possession and opponent Elo; possession and opponent swings; safety checks. All in `evaluation.py`.

## Running
1. `notebooks/00_build_fresh_data.ipynb`: builds `results/v2/player_match_{gender}.parquet` (only
   when the source data changes).
2. `notebooks/01_within_season_poisson_rate_model.ipynb`: set `RUN_FITS = True` to fit; per-stat
   results go to `results/v3_within_season/<gender>/<stat>/`, and every raw and adjusted value
   (`<stat>`, `<stat>_adj`) for each player-match 2021-2025 to
   `results/v3_within_season/<gender>/adjusted_player_match.parquet`.
3. `notebooks/02_accuracy_model.ipynb` (after 01): set `RUN_FITS = True` to fit and evaluate v4
   (`within_season.run_all_v4`). The table goes to `results/v4_accuracy/<gender>/adjusted_player_match.parquet` and
   adds `<part>_acc` / `<part>_acc_adj`.
4. Tests: `python -m pytest possession_team_strength_adjustment/tests`.

## Files
| File | Role |
|---|---|
| `poisson_rate_model.py` | the model: features, fitting, tuning, adjustment factors, save / load |
| `accuracy_model.py` | v4 accuracy model: logistic fit per position group, odds-scale adjustment, save / load |
| `within_season.py` | cohort, split, training + evaluation of each stat, result summaries (v3 and v4) |
| `evaluation.py` | held-out-game scoring, consistency and context-removal checks |
| `stats.py` | the 93 stats, the combined-stat formulas, and which possession share a stat depends on |
| `data.py` | cleaning rules, saving and loading the player-match table |
| `source_data.py`, `match_filter.py`, `rating_history.py` | database export, tournament filter, pre-match Elo rebuild |
| `tests/` | pytest suite (`tests/synthetic.py` makes known-truth data) |

Everything else (other methods M0-M3 and M5-M8, legacy versions, earlier notebooks, write-ups and
results, and a full copy of the code before this cleanup in `archive/code_before_trim/`) is in
`archive/` (local only, git-ignored). It is kept for reference and does not run against this folder.
