# Team strength ratings

Rates every NCAA D1 team with **Elo using a square-root goal-margin multiplier** (`elo_sqrt`), separately
for men and women. Each team's rating just before a match is written onto `wyscout.matches`, so other parts
of the project can use opponent strength without leaking the result.

## The model

Every team starts at 1500. For a match between home team H and away team A:

- Expected home score: `E = 1 / (1 + 10^(-(R_H - R_A + hfa) / 400))`
- After the match both ratings move by `K * G(d) * (S - E)`, where `S` is 1 / 0.5 / 0 for win / draw / loss.
  The home team gains that amount and the away team loses it.
- `G(d) = max(1, sqrt(d))` scales the update by the goal margin `d`. A 3-goal win moves ratings about 1.7x
  as much as a 1-goal win.
- At the start of each season ratings are pulled towards 1500: `R <- 1500 + carry * (R - 1500)`.
- There is no neutral-site flag in the data, so `hfa` is applied to every match.

A shared mapping turns the rating gap into win/draw/loss probabilities (ordered logit) and an expected goal
difference (linear). The baseline (`models/constant.py`) gives every match the same gap, so it only predicts
the overall home/draw/away rates.

Tuned settings (`best_params.json`, random search on validation log loss):

| | K | hfa | carry |
|---|---|---|---|
| Men | 60 | 70 | 0.9 |
| Women | 80 | 70 | 1.0 |

## Setup

Follow the setup in the [root README](../README.md): Python environment, `pip install -r requirements.txt`,
and a `.env` with `MOTHERDUCK_TOKEN`. The matches must already be loaded into MotherDuck
(`python -m wyscout.load`).

## How to run

Open the notebooks in `ratings/notebooks/` and run them top to bottom. The `.py` files only hold functions.
Slow steps and database writes are behind a switch (default off).

| Notebook | What it does |
|---|---|
| `00_data_and_models` | Loads the matches, shows the model's settings, runs the tests on made-up matches |
| `01_tune_models` | `RUN_TUNING = True` re-runs the random search and rewrites `best_params.json` |
| `02_evaluate_models` | Held-out log loss / RPS against the baseline, calibration plots |
| `03_compare_teams` | Ranks the current teams and predicts any matchup (home or neutral) |
| `04_validate_rankings` | Agreement with NCAA RPI, Shortlistr and the coaches' polls; `RUN_HISTORY = True` recomputes `history_results.csv` |
| `05_export_elo` | `WRITE_TO_DATABASE = True` writes pre-match Elo to `wyscout.matches` |

In code:

```python
from ratings.matchup import fit_model, predict_matchup
model, mapper, matches = fit_model("male")            # elo_sqrt with the tuned settings
predict_matchup(model, mapper, home_team_id, away_team_id, neutral=True)
```

Tests: `python -m pytest ratings -q`.

## What goes into MotherDuck

| Table | Columns added | Grain |
|---|---|---|
| `wyscout.matches` | `home_team_elo`, `away_team_elo` | one row per match: each team's rating just before the match |

Only played regular-season matches get a rating; friendlies, cancelled matches and matches without a score
stay NULL. `wyscout/load.py` reloads matches with INSERT OR REPLACE, which resets these columns, so run
`05_export_elo` again after reloading matches.

## Results

Evaluation is walk-forward: each match is predicted from the ratings before it, the first season is a
burn-in, the gap-to-outcome mapping is fit on the training seasons and the partial 2026 season is the
held-out test. Tuning used only the season before the test season.

**Held-out match prediction (2026).** Lower is better.

| | Men log loss | Men RPS | Women log loss | Women RPS |
|---|---|---|---|---|
| Elo (`elo_sqrt`) | **0.9651** | **0.1987** | **0.8999** | **0.1817** |
| Baseline (home/draw/away rates) | 1.0717 | 0.2372 | 1.0633 | 0.2387 |

**Agreement with published men's rankings** (Spearman's rho; our ratings only use matches played before
each ranking's date):

| Reference | Teams matched | Spearman |
|---|---|---|
| NCAA RPI (games through Nov 3, 2026) | 203 | 0.929 |
| Shortlistr Team Strength, Fall 2026 | 198 | 0.899 |
| Shortlistr Team Strength, 2023-2026 average | ~200 | 0.909 |
| United Soccer Coaches Week 11 poll, 2021-2026 average | 25 | 0.623 |
| United Soccer Coaches Final poll, 2021-2025 average | 25 | 0.660 |

The polls rank only 25 teams, so their correlations are noisier. Each year 16-22 of the poll's top 25 are also
in our top 25, and 23-26 in our top 50 (`history_results.csv`).

Caveats: the conferences are mostly self-contained, so cross-conference ratings rest on a limited number of
non-conference games, and a few schools cannot be name-matched to the external rankings.

## Files

| File | Role |
|---|---|
| `data.py` | Loads regular-season matches with scores from MotherDuck |
| `models/elo.py`, `models/constant.py` | The Elo model and the constant baseline |
| `base.py` | Walk-forward runner, gap-to-outcome mapping, scoring (log loss, RPS, Brier, goal-difference error) |
| `specs.py`, `tune.py` | Model settings, random-search tuning -> `best_params.json`, `tuning_log_<gender>.csv` |
| `evaluate.py` | Held-out evaluation against the baseline |
| `matchup.py` | Fit on all matches, rank teams, predict a matchup |
| `compare_rpi.py`, `compare_polls.py`, `history.py` | Agreement with published rankings; `reference/` holds the saved rankings |
| `export_elo.py` | Pre-match Elo -> `wyscout.matches` |
