# VAEP action valuation

VAEP values an action by the change in its team's probability of scoring plus the reduction in its probability of conceding. The models use a custom Wyscout v3 action representation. See [conversion conventions](SEMANTICS_REVIEW.md) for treatment of linked duels, event ordering, and missing data.

## Repository layout

- `extract_multiseason.py` reads existing MotherDuck data into local Parquet. The selection SQL and Fall 2025 pilot queries are documented in [sql/](sql/README.md).
- `convert.py`, `features.py`, and `window_features.py` convert events, build action histories and labels, and retain source event IDs. The build and validation modules produce and check the modeling datasets.
- `run_multiseason.py` trains and evaluates the historical-window models. `train.py` and `evaluate.py` reproduce the earlier pilot.
- `value_actions.py` computes the offensive and defensive components on the original action sequence. `review_multiseason_actions.py` and `plot_actions.py` produce diagnostics.
- `notebooks/` contains the pilot and multiseason study notebooks. Generate experiment artifacts locally before running the notebooks.

## Reproduce the multiseason study

From the repository root, use Python 3.12 in a virtual environment and set `MOTHERDUCK_TOKEN` in the root `.env` or the environment. The default extraction source is `wyscout_dev.wyscout`; a read-only share is sufficient for extraction.

```sh
python -m pip install -r vaep/requirements-multiseason.txt
python -m vaep.extract_multiseason
python -m vaep.build_multiseason --workers 3
python -m vaep.validate_multiseason
python -m vaep.run_multiseason --validation-only
# After freezing the validation choices:
python -m vaep.run_multiseason
python -m vaep.summarize_multiseason
python -m vaep.review_multiseason_actions
```

Open `notebooks/02_multiseason_windows.ipynb` after those steps. For the earlier 40-match Fall 2025 pilot, prepare the saved inputs using the [pilot SQL and export format](sql/README.md) and follow `notebooks/01_vaep_baseline.ipynb`.

```sh
python -m unittest discover -s vaep/tests -v
```

The historical run retained 7,436 matches and 9,404,650 common-cohort actions from men's Fall 2019–2024 and Spring 2021. Models trained through 2022, used 2023 for validation, and used 2024 for the held-out assessment. Early-season coverage is sparse. The full-data 3-context/10-horizon model reduced 2024 Brier loss by 2.28% for scoring and 4.54% for conceding versus the 24-match training control.

## Event-level integration

Join the primary `(game_id, source_event_id)` of a converted action to `wyscout.events(match_id, event_id)`. A consolidated duel receives a single value on the primary source event. Preserve missing values as SQL `NULL`. The valuation code swaps the predecessor probabilities when possession perspective changes and applies explicit goal, gap, and restart rules.

The study pipeline reads from MotherDuck and writes experiment data locally under the ignored `data/raw/` and `outputs/` directories. Out-of-fold values for every action are published as `wyscout.vaep_values` (below).

## Player and team stats in MotherDuck

The study models above value only the common cohort and leave 2019–2022 in-sample. For player and team stats, a
second track values **every** converted action **out of fold**: men's Fall 2021, 2022, 2023, 2024 and 2025, each
valued by a model pair trained on the other four seasons. It reuses the study code unchanged: `features.build_dataset`
(3-action context, 10-action horizon, zero-padded history), `run_multiseason.PARAMETERS` (CatBoost, 1000 trees,
depth 6, learning rate 0.03) and `value_actions.price_actions` (penalty and corner priors, reset after a goal or a
10-second gap; the first action after a data break stays NULL). Training rows are every action whose 10-action
outlook is observed. 2019, 2020 and Spring 2021 are not used.

| MotherDuck table | Key | Links |
|---|---|---|
| `wyscout.vaep_values` | `match_id, event_id` | `wyscout.events`. `credit_type = 'action'` for every converted action; `'duel_mirror'` for the defender's event of a linked ground duel (`-vaep`, `linked_event_id` = the attacker's event) |
| `wyscout.player_match_vaep_stats` | `match_id, player_id` | `team_id, season_id, comp_id, year, term`, `minutes_tagged`, `exposure` → `player_match_stats` |
| `wyscout.team_match_vaep_stats` | `match_id, team_id` | `opponent_team_id, season_id, comp_id, year, term`, `exposure` → `team_match_stats` |
| `wyscout.player_term_vaep_stats` | `player_id, year, term` | → `player_term_stats`; plus `matches_vaep, exposure_vaep, exposure_term, vaep_exposure_share` |
| `wyscout.team_term_vaep_stats` | `team_id, year, term` | → `team_term_stats`; same coverage columns |

VAEP has its own tables, like the phase stats; the main stat tables are not touched. `store.write_stat_tables`
rebuilds the four stat tables in full, so a match-data reload of the main stat tables doesn't affect them.

### Steps
```python
from pathlib import Path
from vaep import build_multiseason, extract_season, oof_scoring, match_tables, term_tables, store
extract_season.export_season(2025, "Fall")        # read-only MotherDuck export
build_multiseason.run(Path("vaep/data/raw/men2025_fall"), Path("vaep/outputs/men2025_fall_windows"), workers=4)
oof_scoring.run_all()                             # features, 10 models, predictions, values (resumable)
match_tables.build(con); term_tables.build(con)   # local Parquet; con only reads MotherDuck
store.write_event_table(con); store.write_stat_tables(con)
```
2021–2024 come from `python -m vaep.extract_multiseason` and `python -m vaep.build_multiseason --workers 4`.
`build_multiseason.run` fails at its final `dataset.json` summary on a single-season export (no train or
validation dates); the season files are complete by then. [`notebooks/03_vaep_stats.ipynb`](notebooks/03_vaep_stats.ipynb)
runs the steps behind `RUN_` flags. Local files go to `vaep/outputs/oof/` (`features/`, `models/`, `predictions/`,
`values/`, `stats/`).

### Stat columns
Each stem has `total_<stem>` and `average_<stem>` (per 90).

| Stem | Meaning |
|---|---|
| `vaep` | offensive + defensive |
| `vaep_offensive` / `vaep_defensive` | gain in own scoring chance / drop in own conceding chance |
| `vaep_actions` | valued actions credited |
| `vaep_passing` | passes, crosses, throw-ins, goal kicks, set-piece passes |
| `vaep_shooting` | shots, penalties, free-kick shots |
| `vaep_dribbling` | carries, take-ons, offensive duels |
| `vaep_defending` | tackles, interceptions, clearances, defensive duels, duel mirror |
| `vaep_keeper` | keeper saves, claims, punches, pick-ups, exits |
| `vaep_non_goal` | everything except the goal itself (scored shots, own goals) |
| `vaep_against`, `vaep_difference` | team only: opponent's `vaep`, and `vaep - vaep_against` |

Groups don't add up to `vaep`: controls, bad touches, fouls and aerial / loose-ball duels count only in the total.

- **Credit.** Aerial and loose-ball duels count on the team row only. A linked ground duel is one action on the
  attacker's event: the attacker keeps its value and the linked defender is also credited with the mirror
  (`-vaep`; offensive = −defensive part, defensive = −offensive part; group `defending`). Team rows count only
  the team's own actions, so players don't sum to the team for these duels. Matches the converter rejects
  (converted goals don't match the final score) have no values.
- **Per 90.** Match rows divide by the row's exposure (tagged minutes / 90, as `expected_outcome_stats`). Term
  rows divide by `exposure_vaep`, the summed exposure of matches with VAEP values; `vaep_exposure_share` shows
  how much of the term they cover.
- **Exposure caveat.** `wyscout.player_term_stats.exposure` undercounts minutes: about 30% of player match rows
  have empty `average_` inputs, so `wyscout.rollup.exposure` gives them 0. These tables fall back to tagged
  minutes / 90 for those rows.
- **Checks.** Out of fold, predicted and observed goal rates agree within about 0.0003 in every season (Brier
  skill about 0.165 scoring, 0.055 conceding). Team VAEP difference correlates 0.986 with match goal difference.
