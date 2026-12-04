# VAEP action valuation

VAEP values an action by the change in its team's probability of scoring plus the reduction in its probability of conceding. The models use a custom Wyscout v3 action representation. See [conversion conventions](SEMANTICS_REVIEW.md) for treatment of linked duels, event ordering, and missing data.

## Repository layout

- `extract_multiseason.py` reads existing MotherDuck data into local Parquet. The selection SQL and Fall 2025 pilot queries are documented in [sql/](sql/README.md).
- `convert.py`, `features.py`, and `window_features.py` convert events, build action histories and labels, and retain source event IDs. The build and validation modules produce and check the modeling datasets.
- `run_multiseason.py` trains and evaluates the historical-window models. `train.py` and `evaluate.py` reproduce the earlier pilot.
- `value_actions.py` computes the offensive and defensive components on the original action sequence. `review_multiseason_actions.py` and `plot_actions.py` produce diagnostics.
- `final_310.py` downloads a verified snapshot and runs the final men's and women's models, evaluation, and event export.
- `final_values.py`, `player_team_stats.py`, `match_tables.py`, `term_tables.py` and `store.py` publish the `final_310` values and the player/team VAEP tables in MotherDuck; `extract_season.py` and `oof_scoring.py` are an out-of-fold alternative (see [Player and team stats](#player-and-team-stats-in-motherduck)).
- `notebooks/` contains the pilot, multiseason study, final evaluation, and event review.

## Final 3/10 models

We fit separate men's and women's CatBoost pipelines. Each group has a scoring and a conceding model. Each input uses the current action and two preceding actions. Each label covers the current action plus the next nine in the same period and conversion segment. Training uses eligible matches through 2023. Fall 2024 provides validation diagnostics and Fall 2025 is the single test season. The 40 earlier men's pilot matches are excluded from test metrics and still receive scores where eligible. Fall 2026 is scoring-only.

| Group | Target | Fall 2025 matches | Action states | Model Brier loss | Baseline Brier loss | Brier skill |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Men | Scoring | 1,757 | 2,338,908 | 0.010783 | 0.012752 | 15.44% |
| Men | Conceding | 1,757 | 2,338,908 | 0.004397 | 0.004611 | 4.65% |
| Women | Scoring | 3,046 | 3,865,239 | 0.009873 | 0.011709 | 15.68% |
| Women | Conceding | 3,046 | 3,865,239 | 0.004678 | 0.004855 | 3.65% |

Brier skill is the relative loss reduction versus the corresponding training-prevalence baseline. These metrics include states where the current action itself is a goal. They evaluate probability forecasts. Player-level validity and recruitment usefulness remain open questions.

### Run or review

Use Python 3.12 from the repository root. Install the VAEP dependencies in a virtual environment. Put `MOTHERDUCK_TOKEN` in the root `.env` or environment to download. A read-only connection to the source database is sufficient. Skip the download when a verified snapshot is already available.

```sh
python -m pip install -r vaep/requirements-multiseason.txt
python -m vaep.final_310 download
python -m vaep.final_310 run --gender male --workers 2
python -m vaep.final_310 run --gender female --workers 2
```

The men's run needs the original 40 pilot matches to reproduce the evaluation split. Put the original per-match event exports under `vaep/data/raw/men2025_pilot/`, or pass `--pilot` with the original pilot `matches.json` file or export directory. Use `--raw` for an existing snapshot and `--output` for the desired results directory. Repeating an interrupted run with the same inputs and output path reuses completed partitions and model fits.

Use the [evaluation notebook](notebooks/03_final_310_evaluation.ipynb) for results and [event-review notebook](notebooks/04_final_310_event_review.ipynb) for source-event coverage and examples. The notebooks read existing artifacts without training. They default to the package's `outputs/final_310` and `data/raw/final_310` directories. Set `VAEP_FINAL_OUTPUT` and `VAEP_FINAL_RAW` to absolute paths when using an existing run and snapshot stored elsewhere. To execute copies for review without overwriting the checked-in notebooks:

```sh
python -m vaep.make_final_310_notebooks --execute --output vaep/outputs/final_310/notebooks
```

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

> **Data no longer in the database (2026-12-03).** 2019, 2020 and Spring 2021 were removed from MotherDuck, so the numbers above describe the saved run and cannot be reproduced from `wyscout_dev`. `extract_multiseason.py` now selects men's Fall 2021–2024 only and writes to `data/raw/men2021_2024` by default. A fresh extraction would train on Fall 2021–2022, so its results would differ from the run above. The other multi-season scripts and notebook 02 still default to the saved `men2019_2024*` folders, so the saved run still loads. Pass `--raw` / `--dataset` / `--output` to use a new extraction. The pre-cleanup data is in `wyscout_dev_backup_20261203`.

## Event-level integration

Join the primary `(game_id, source_event_id)` of a converted action to `wyscout.events(match_id, event_id)`. A consolidated duel receives a single value on the primary source event. Preserve missing values as SQL `NULL`. The valuation code swaps the predecessor probabilities when possession perspective changes and applies explicit goal, gap, and restart rules.

The final exports had **38,177,893 priced events** across **51,637,532 source rows**, including **5,443,450 scored Fall 2026 events**. Each run writes `event_vaep_male.parquet` or `event_vaep_female.parquet` under `vaep/outputs/final_310/{male,female}/`. Both files contain `event_id`, `vaep_offensive`, `vaep_defensive`, and `vaep_value`. The runner verifies unique event IDs in each output. For a snapshot where event IDs are globally unique, combine the two files and left-join on `event_id`. Rows without a usable value carry `NULL`.

The `final_310` pipeline writes its event values locally. Raw exports and generated artifacts belong under the ignored `data/raw/` and `outputs/` paths. Those values are published in MotherDuck, with ids and player/team stats, as described below.

## Player and team stats in MotherDuck

The published VAEP is the `final_310` values, unchanged: men's and women's D1, Fall 2021 to Fall 2026
(26,333 matches with values: 9,981 men's, 16,352 women's; 35,758,209 valued actions). The values were
originally published for every regular-season term from Fall 2019 (28,087 matches, 38,177,893 valued actions);
the 2019–2020 and Spring rows were deleted from MotherDuck on 2026-12-03 along with the rest of that data
(the database now holds 2021+ Fall only), and nothing was re-run. Local `final_310` exports and the
models still include those terms. `final_values.py` adds the ids and action columns his event files don't carry: it re-runs the same
conversion `final_310` runs (`final_310.is_complete_match` + `convert.convert_events` on his snapshot in
`vaep/data/raw/final_310/`) and attaches his values by `event_id`. Every value in his files lands on a converted
action's primary source event; the build stops if one doesn't. His files have no scoring / conceding
probabilities, so the event table has no `p_*` or `reset_reason` columns.

| MotherDuck table | Key | Links |
|---|---|---|
| `wyscout.vaep_values` | `match_id, event_id` | `wyscout.events`. `credit_type = 'action'` for every converted action (`status = 'not_valued'` and NULL values where `final_310` has none); `'duel_mirror'` for the defender's event of a linked ground duel (`-vaep`, `linked_event_id` = the attacker's event) |
| `wyscout.player_match_vaep_stats` | `match_id, player_id` | `team_id, season_id, comp_id, gender, year, term`, `minutes_tagged`, `exposure` → `player_match_stats` |
| `wyscout.team_match_vaep_stats` | `match_id, team_id` | `opponent_team_id, season_id, comp_id, gender, year, term`, `exposure` → `team_match_stats` |
| `wyscout.player_term_vaep_stats` | `player_id, year, term` | → `player_term_stats`; plus `gender, matches_vaep, exposure_vaep, exposure_term, vaep_exposure_share` |
| `wyscout.team_term_vaep_stats` | `team_id, year, term` | → `team_term_stats`; same extra columns |

VAEP has its own tables, like the phase stats; the main stat tables are not touched. `store.write_stat_tables`
rebuilds the four stat tables in full, so a match-data reload of the main stat tables doesn't affect them.

### Steps
```python
from vaep import final_values, match_tables, phase_stats, term_tables, store
# python -m vaep.final_310 download              (his read-only snapshot export)
# his event files in vaep/outputs/event_vaep_male.parquet and event_vaep_female.parquet
final_values.run_all()                                 # vaep/outputs/final/values/<gender>_<year>_<term>.parquet
match_tables.build(con, source=final_values)           # local Parquet; con only reads MotherDuck
phase_stats.add_match_columns(con, source=final_values)  # VAEP by phase: reads the PUBLISHED vaep_values
term_tables.build(con, source=final_values)
store.write_event_table(con, source=final_values, replace=True)
store.write_stat_tables(con, source=final_values)      # writes Fall 2021+ rows only (the database scope)
```
`phase_stats.add_match_columns` reads `wyscout.vaep_values`, so run it after `write_event_table` whenever the
values change, then rebuild the term tables and rewrite the stat tables.

### Alternative: out-of-fold values (not published)
`oof_scoring.py` values every converted action of men's Fall 2021–2025 out of fold, each season by a CatBoost pair
trained on the other four (same features, `run_multiseason.PARAMETERS`, `price_actions`; training rows are every
action whose 10-action outlook is observed). Unlike `final_310`, no season's values are in-sample. Out of fold,
predicted and observed goal rates agreed within about 0.0003 in every season. The same builders take
`source=oof_scoring` (the default); its local files are in `vaep/outputs/oof/`. Its inputs come from
`python -m vaep.extract_multiseason`, `python -m vaep.build_multiseason --workers 4` and
`extract_season.export_season(2025, "Fall")`. `build_multiseason.run` fails at its final `dataset.json` summary on a
single-season export (no train or validation dates); the season files are complete by then.
[`notebooks/05_vaep_stats.ipynb`](notebooks/05_vaep_stats.ipynb) runs this track behind `RUN_` flags.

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
- **Checks.** Every value in the `final_310` files is on a converted action, and every credited player and team
  has its stat-table row. Team VAEP difference correlates 0.985 (men) and 0.987 (women) with match goal difference.
- **Term rows** are one per `(id, year, term)`; `gender` is that of most of the id's matches (Wyscout has a few
  women's players in a men's match row with no minutes).

### VAEP by phase of play
`phase_stats.py` adds wide columns to the same four stat tables, splitting the core stems by phase of play
(`wyscout.event_phases`, see `phases_of_play/`). Each credited row of `wyscout.vaep_values` is labelled from the
actor's view: the phase if the actor's team is in possession, otherwise its defending mirror. A duel-mirror
credit uses the defender's own event, so it lands in the defender's mirror phase.

| Column | Scope | Meaning |
|---|---|---|
| `total_<stem>_in_<phase>` | both | stems `vaep`, `vaep_offensive`, `vaep_defensive`, `vaep_actions`; teams also `vaep_against`, `vaep_difference` |
| `average_<stem>_in_<phase>` | both | per 90, the same exposure as the other `average_` columns |
| `per10_<stem>_in_<phase>` | team | per 10 minutes of the team's time in that phase; NULL with no time |
| `seconds_in_<phase>` | team | summed `wyscout.phases.duration_s` (in rows for the team in possession, mirror rows for the other team, as `phases_of_play/stats.py`) |
| `vaep_phase_share` | both | phased `vaep_actions` / `vaep_actions` |

There are 11 phases: `set_play, direct, transition, finish, build_up, chaotic, defending_set_play, defending_direct,
defending_transition, low_block, defending_build_up`. `chaotic` is its own mirror, so a team's chaotic columns
cover both sides. Team `vaep_against_in_<phase>` is the opponent's VAEP in the same phases from this team's view,
so a team's `total_vaep_in_build_up` equals the opponent's `total_vaep_against_in_defending_build_up` (checked
exactly: largest difference 9e-16).

**Action groups by phase.** The same prefixes (`total_`, `average_`, teams also `per10_`) for three groups, each
only in its own side's phases (`chaotic` left out):

| Stem | Phases | Actions |
|---|---|---|
| `vaep_passing`, `vaep_passing_actions` | set_play, direct, transition, finish, build_up | the passing types of `vaep_passing` |
| `vaep_dribbling`, `vaep_dribbling_actions` | same 5 | carries, take-ons, offensive duels (the actor's own action rows) |
| `vaep_defensive_duels`, `vaep_defensive_duels_actions` | defending_set_play, defending_direct, defending_transition, low_block, defending_build_up | `defensive_duel` actions plus the duel-mirror credits |

Team rows count the duel-mirror credits here too (the only team columns that do), so player and team group
totals agree. Fall 2021+: the five offensive phases hold 99.9% of `vaep_passing` and 92% of `vaep_dribbling`
(the rest is chaotic or unphased); defensive duels sum to -3,683 over 2.69M credits (low block -2,237, defending
build-up +746).

- **Coverage.** About 1.4% of actions have no team in possession (no-team rows of `event_phases`) and go to no
  phase, so phases sum to 98.5–98.8% of `vaep_actions` in every season. Duel-mirror credits are phased a little
  less often (about 95%).
- **Where VAEP is earned** (team rows, Fall 2021+): finish 35%, transition 31%, set play 24%, build-up 11%,
  direct 9%. Chaotic, low block and defending build-up are slightly negative.
- **Checks.** The credits read from `wyscout.vaep_values` sum to the published `total_vaep` (players 81,992.166,
  teams 95,955.165).
