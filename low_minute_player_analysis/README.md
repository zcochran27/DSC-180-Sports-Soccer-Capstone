# Low-minute player analysis

Estimates what a player's per-90 profile would look like over a full season (900+ minutes) from a small
sample of games (up to 750 minutes). A raw per-90 from a few games is noisy: one lucky game can double it,
and a stat that has not happened yet reads as exactly 0. The model here is a **ridge regression**
(`ridge.py`); the baseline is the raw low-minute per-90.

The recruiting tables use the same model: [`gold_stats/`](../gold_stats/README.md) fits it on
context-adjusted per 90s and applies it to every player-season with 150-750 minutes.

## The model

One model per gender and position group (7 tactical groups, `common.TACTICAL_MAPPING`), for any number of
minutes:

- **Inputs** (standardized), for every volume stat in the group: the low-minute per-90 as a z-score against
  the training players at that many minutes (12 minutes bins, `distribution_norm.py`); the same z-score times
  `sqrt(250 / minutes)`, so the weight on the player's own noisy value can fall as minutes grow; log minutes;
  matches played; minutes per match.
- **Targets:** the full-season per-90 of every volume stat, so each estimate borrows strength from the rest
  of the profile.
- Weighted `RidgeCV` with one penalty per stat (13 values from 0.01 to 10,000). Estimates are clipped at 0
  except for the signed stats (`goals_minus_xg`, `xa_minus_assists`, `goals_prevented`, `np_goals`).
- Rates, ratios and percents are never estimated: `rate_rebuild.py` rebuilds them from the estimated volumes
  with the repo's own formulas (`wyscout/derived.py` and `wyscout.stat_formulas`).

## Data and evaluation

- **Unit:** a player-season (Fall regular season), labelled with the position group where the player played
  most minutes. Seasons with an unmapped position or a tied top group are dropped (`audit_counts.py`).
- **Truth:** player-seasons with at least 900 minutes; the target is the full-season per-90.
- **Low-minute samples:** for each truth season, one *prefix* per match played (the first k matches, as long
  as the total is at most 750 minutes), turned into per-90 with the prefix's minutes (`checkpoints.py`).
- **Folds:** 5-fold GroupKFold by player, so no player is predicted by a model that saw any of their seasons.
- **Score:** normalized RMSE = RMSE / standard deviation of the truth (0 = perfect, 1 = no better than the
  group average), in three minutes bins: 250 = 0-375, 500 = 375-625, 750 = 625-750 minutes. Each
  player-season counts once per bin. Tables report the median over stats.

## Setup

Follow the setup in the [root README](../README.md) (Python environment, `pip install -r requirements.txt`,
`.env` with `MOTHERDUCK_TOKEN` and `MOTHERDUCK_DB`). The data must be loaded and rolled up in MotherDuck
(`python -m wyscout.load`, `python -m wyscout.rollup`).

## How to run

Open the notebooks in `notebooks/` and run them in order. The `.py` files only hold functions. Results are
written to `results/` (not in git), so the first run needs both switches on.

| Notebook | Switch | What it does |
|---|---|---|
| `00_data_and_setup` | `BUILD_DATA` | Builds the truth and prefix files from MotherDuck (read-only) -> `results/truth_<gender>.parquet`, `results/prefixes_<gender>.parquet`; shows the counts, the minutes bins and the folds |
| `01_ridge_regression` | | The ridge's results, a worked out-of-fold example (male Wingers) and diagnostics |
| `02_evaluation` | `RUN_EVALUATION` | Scores the ridge and the raw baseline on all 14 gender/group sets -> `results/results.parquet`, `results/results_paired.parquet`; per-stat, per-group and rebuilt-rate tables |

In code:

```python
from low_minute_player_analysis import ridge
fitted = ridge.fit(training_prefixes, stems)   # low_<stat>, full_<stat>, actual_minutes, n_matches, weight
estimates = ridge.predict(fitted, rows)        # low_<stat>, actual_minutes, n_matches
```

## What goes into MotherDuck

Nothing from this folder; it only reads `wyscout.player_match_stats`, `matches`, `season_terms`, `players`,
`player_term_stats` and `stat_formulas`. The low-minute estimates used by the recruiting tool are written by
`gold_stats/` to `wyscout.player_term_gold_stats` (the `final_<stat>_p90` columns of rows with
`was_reconstructed = true`).

## Results

Median normalized RMSE over volume stats (as reported in the Q1 report). Lower is better.

**Raw per 90 (this folder):**

| Minutes bin | Raw per 90 | Ridge |
|---|---|---|
| 250 (0-375 min) | 1.489 | **0.769** |
| 500 (375-625 min) | 0.713 | **0.552** |
| 750 (625-750 min) | 0.518 | **0.457** |

**Context-adjusted per 90 (`gold_stats/`, the data the recruiting tool uses):**

| Minutes bin | Women raw | Women ridge | Men raw | Men ridge |
|---|---|---|---|---|
| 250 | 1.595 | **0.787** | 1.635 | **0.808** |
| 500 | 0.744 | **0.574** | 0.765 | **0.590** |
| 750 | 0.537 | **0.471** | 0.558 | **0.488** |

The ridge roughly halves the error of the raw per-90 at the lowest minutes and still helps at 750 minutes.

Caveats: the low-minute sample is part of the full season it is scored against, which flatters the
regression; the truth set is 900+ minute players, who are not necessarily like players who stay at low
minutes; rebuilt percents are not clipped, so a few exceed 100.

## Files

| File | Role |
|---|---|
| `ridge.py` | The ridge model and the raw baseline |
| `distribution_norm.py` | Minutes-conditional z-scores |
| `common.py` | MotherDuck connection and the position-group mapping |
| `audit_counts.py` | Player-season counts and the main position group |
| `checkpoints.py` | Truth and prefix files |
| `rate_rebuild.py` | Rebuilds rates, ratios and percents from per-90 volumes |
| `reconstruction_eval.py` | Out-of-fold predictions, scoring by minutes bin, paired bootstrap comparison |
| `notebook_helpers.py` | Tables and plots for the notebooks |
