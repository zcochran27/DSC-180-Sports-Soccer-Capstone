# Context adjustment of player match stats

Makes a player's per-game counts comparable by removing the context of each game: the team's possession
share, the opponent's strength (pre-match Elo) and home/away. Every game is mapped to a **reference game**:
50% possession, an average-strength opponent and a neutral venue. Own-team strength is not adjusted, because
it barely changes within a season.

Two models do the adjustment, both fitted per position group and per gender:

- **Count model** (`poisson_rate_model.py`) for every volume stat (passes, interceptions, shots, xG, ...).
- **Accuracy model** (`accuracy_model.py`) for every success stat (completed passes, duels won, ...), so an
  adjusted part can never exceed its adjusted whole.

The adjusted values feed the recruiting tables built in [`gold_stats/`](../gold_stats/README.md).

## The models

**Count model.** For player i in match m and position group g:

    log mu_im = log(t_im / 90) + a_g + b_g' x_im

- `t` = minutes played (an offset, so the model describes a per-90 rate).
- `x` = possession + `(opponent Elo - c) / 100` + venue (+1/2 home, -1/2 away). Every feature is 0 in the
  reference game. Possession enters either as `log(q / 0.5)`, where `q` is the share that creates the
  opportunity (own possession for on-ball stats, opponent possession for defensive stats), or as a spline in
  own possession.
- Fit by minimizing the minutes-weighted Poisson loss plus a ridge penalty (L-BFGS-B). The possession form and
  the penalty (0.01 or 0.1) are picked on a validation fold.
- Adjusted count = observed count x `clip(exp(-b_g' x), 0.5, 2)`. The factor is 1 when the context is
  invalid or outside the training range, or the group has too little data.

**Accuracy model.** For each of the 33 success / attempt pairs in `stats.ACCURACY_PAIRS`:

- `successes ~ Binomial(attempts, p)`, `logit p = a_g + c_g' x`, with the same context features and candidate
  settings as the count model, picked on validation by binomial deviance.
- Adjusted on the odds scale: `r = exp(-c_g' x)`, `p_adj = p r / (p r + 1 - p)`. This stays in [0, 1] and
  leaves 0% and 100% games unchanged, so the odds ratio is not clipped.
- Adjusted successes = adjusted attempts x `p_adj`. Shots chain: shots -> shots on target -> goals.

The 8 combined stats in `stats.COMBINED` (np_goals, np_xg, failed_passes, ...) are never fitted: they are
rebuilt from the adjusted parts.

**Opponent strength.** `rating_history.py` rebuilds each team's pre-match Elo from the match results with
fixed settings (K = 20, home advantage 60, season carry-over 0.75, no goal-margin scaling), using
`ratings/models/elo.py`. It is rebuilt here rather than read from `wyscout.matches`, so the table export is
self-contained.

## Data and evaluation

- **Rows:** Fall regular-season player-matches (College Cup, shootouts and conference tournaments removed by
  `match_filter.py`), outfield players, 15+ minutes. Possession shares must sum to 100% and be at least 5%.
- **Cohort:** player-seasons 2021-2025 with at least 7 games of **45+ minutes**; shorter games are left out of
  every fold.
- **Split:** whole player-seasons, grouped by the player's main team-season so teammates stay together:
  60% fit / 20% validation / 20% test.
- **Checks on the test fold, adjusted vs raw:** odd games predict even games (held-out deviance), split-half
  reliability, game-to-game variability, the within-player link of per-90 to possession and opponent Elo,
  possession and opponent swings, and safety checks (`evaluation.py`).
- **Baseline:** a fixed 50/50 possession correction (`count x 0.5 / opponent possession`, the rule behind
  Wyscout's possession-adjusted defensive stats), compared in notebook 03.

## Setup

Follow the setup in the [root README](../README.md) (Python environment, `pip install -r requirements.txt`,
`.env` with `MOTHERDUCK_TOKEN`). The data must already be loaded into MotherDuck (`python -m wyscout.load`).

## How to run

Open the notebooks in `notebooks/` and run them in order. Long steps are behind a switch (default off), and
finished stats are skipped when a run is restarted.

| Notebook | Switch | What it does |
|---|---|---|
| `00_build_data` | `RUN_SOURCE_EXPORT` | Exports the player-match rows (read-only) and rebuilds pre-match Elo -> `results/tables/player_match_<gender>.parquet` |
| `01_count_model` | `RUN_FITS` | Fits and evaluates the count model for all 93 stats (about 1.5-2 hours per gender) -> `results/count_model/<gender>/<stat>/` |
| `02_accuracy_model` | `RUN_FITS` | Fits and evaluates the accuracy models, builds the adjusted table -> `results/accuracy_model/<gender>/<part>/`, `results/adjusted_player_match_<gender>.parquet` |
| `03_fixed_possession_baseline` | `RUN_COMPARISON` | Compares the adjusted table with the fixed 50/50 correction -> `results/fixed_possession_baseline/` |

Tests: `python -m pytest possession_team_strength_adjustment/tests` (synthetic data with a known truth).

## What goes into MotherDuck

Nothing directly; this folder only reads `wyscout.player_match_stats`, `matches`, `season_terms`,
`competitions` and `team_match_stats`. `gold_stats/` applies these fits to every Fall player-match from 2021
to 2026 and writes `wyscout.player_match_adjusted_stats` and `wyscout.player_term_gold_stats`.

## Results

**Possession and opponent strength (Fall 2021-2025, as reported in the Q1 report).**

| Women, per 90 | Possession < 30% | Possession > 70% |
|---|---|---|
| Interceptions, observed | 4.38 | 3.04 |
| Interceptions, adjusted | 4.20-4.35 across all possession bins | |
| Passes, observed | 17.5 | 50.3 |
| Passes, adjusted | about 30 across all possession bins | |
| Progressive pass accuracy, observed | 35.4% | 81.3% |
| Progressive pass accuracy, adjusted | 48.5% | 64.9% |

| By opponent Elo decile | Weakest opponents | Strongest opponents |
|---|---|---|
| Women's xG per 90, observed | 0.176 | 0.091 |
| Women's xG per 90, adjusted | 0.113-0.129 across all deciles | |
| Women's progressive pass accuracy, observed / adjusted | 64.2% / 59.6% | 53.5% / 56.2% |
| Men's progressive pass accuracy, observed / adjusted | 72.9% / 68.8% | 63.2% / 66.4% |

The adjustment removes most of the link between per-90 output and possession or opponent strength. The
accuracy model reduces, but does not remove, the possession trend in pass accuracy, and defensive duels still
bend at the two extreme opponent deciles.

**Fixed 50/50 baseline (notebook 03, test fold).** The fixed correction multiplies every defensive count by
`0.5 / opponent possession`. Within a player-season, the correlation between per-90 and own possession should
be about 0 once possession is removed:

| Within-player corr. with own possession | Women raw | Women fixed 50/50 | Women adjusted | Men raw | Men fixed 50/50 | Men adjusted |
|---|---|---|---|---|---|---|
| Interceptions | -0.072 | 0.174 | 0.020 | -0.129 | 0.146 | -0.004 |
| Defensive duels | -0.184 | 0.127 | 0.006 | -0.151 | 0.189 | 0.001 |
| Defensive duels won | -0.017 | 0.157 | 0.027 | -0.028 | 0.157 | 0.017 |
| Clearances | -0.122 | 0.034 | 0.017 | -0.118 | 0.057 | 0.019 |
| Shots blocked | -0.107 | -0.035 | -0.018 | -0.079 | 0.004 | 0.007 |
| Sliding tackles | -0.042 | 0.026 | -0.006 | -0.042 | 0.052 | -0.002 |

| Women's interceptions per 90 | Possession < 30% | 40-50% | > 70% |
|---|---|---|---|
| Raw | 4.66 | 4.50 | 3.26 |
| Fixed 50/50 | 3.19 | 4.15 | 6.01 |
| Adjusted | 4.43 | 4.40 | 4.76 |

The fixed correction over-corrects: it turns the negative link into a positive one of about the same size,
because a defensive count does not grow in proportion to the opponent's possession. The player-match model
leaves almost no link. Split-half reliability is about the same for all three (for example women's
interceptions 0.636 raw, 0.628 fixed, 0.630 adjusted). These numbers were computed on the current database
(Fall 2021+) with the six defensive count models and the defensive-duel accuracy model refitted for this
comparison.

## Files

| File | Role |
|---|---|
| `poisson_rate_model.py` | Count model: features, fitting, tuning, adjustment factors, save / load |
| `accuracy_model.py` | Accuracy model: logistic fit per position group, odds-scale adjustment, save / load |
| `within_season.py` | Cohort, split, fitting and evaluating every stat, the adjusted table, the fixed 50/50 comparison, summaries |
| `evaluation.py` | Held-out scoring, consistency and context-removal checks, the fixed 50/50 baseline |
| `stats.py` | The 93 stats, combined-stat formulas, accuracy pairs, and which possession share each stat depends on |
| `data.py`, `source_data.py` | Cleaning rules; read-only export and saving / loading the player-match table |
| `match_filter.py` | Which matches count as regular-season games (also used by other folders) |
| `rating_history.py` | Pre-match Elo rebuild |
| `tests/` | pytest suite (`tests/synthetic.py` makes data with a known truth) |
