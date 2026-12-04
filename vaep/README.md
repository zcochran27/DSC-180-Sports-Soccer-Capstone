# VAEP action valuation

VAEP (Valuing Actions by Estimating Probabilities) gives every on-ball action a value: how much it raised its
team's chance of scoring soon, plus how much it lowered the chance of conceding soon. This folder converts
Wyscout v3 events into actions, trains the scoring and conceding models, values every event, and builds player
and team VAEP stats in MotherDuck. The conversion conventions (linked duels, event order, own goals, missing
data) are in [SEMANTICS_REVIEW.md](SEMANTICS_REVIEW.md).

## The model

- **Actions** (`convert.py`, `preprocess.py`): Wyscout events become actions with a type, result, body part,
  start / end location and time. A linked ground duel (attacker and defender events) becomes one action on the
  attacker's event. Matches whose converted goals do not match the final score are rejected.
- **Features** (`features.py`): for the current action and the two before it: type, result, body part, start
  and end location, distance and angle to goal, time since the previous action and whether it was the same
  team; plus the period, the time in the period and the score.
- **Labels**: did the acting team score (`scores`) or concede (`concedes`) within the current action and the
  next 9 actions of the same period and segment.
- **Models** (`train.py`): one CatBoost classifier per label and per gender (1,000 trees, depth 6, learning rate
  0.03). The baseline for each is the training positive rate.
- **Values** (`value_actions.py`): offensive value = P(score) after the action - P(score) before it; defensive
  value = P(concede) before - P(concede) after; VAEP = offensive + defensive. When possession changes, the
  previous probabilities are swapped to the new team's view. After a goal or a gap of more than 10 seconds the
  "before" probabilities reset to 0, and penalties and corners use fixed prior scoring rates.

**Split.** Training: eligible matches through 2023. Validation: Fall 2024. Test: Fall 2025, except the 40 men's
pilot matches (`sql/pilot_match_ids.json`) that were looked at while building the converter. Fall 2026 is only
scored.

## Setup

Follow the setup in the [root README](../README.md) (Python 3.12, `pip install -r requirements.txt`, `.env` with
`MOTHERDUCK_TOKEN`). The events must be loaded in MotherDuck (`python -m wyscout.load`), and the phase-of-play
tables (`phases_of_play/`) must exist before the phase columns are built.

## How to run

From the repository root:

```sh
python -m vaep.train download                          # read-only snapshot of wyscout.events -> vaep/data/raw/snapshot/
python -m vaep.train run --gender male --workers 2     # train, evaluate, value -> vaep/outputs/models/male/
python -m vaep.train run --gender female --workers 2
```

A rerun with the same snapshot and output folder reuses finished partitions and model fits. Each run writes
`outputs/models/<gender>/event_vaep_<gender>.parquet` (`event_id`, `vaep_offensive`, `vaep_defensive`,
`vaep_value`; NULL where an event has no value) plus `complete.json` with the metrics.

Then build and write the MotherDuck tables (in a notebook or script, `con = low_minute_player_analysis.common.connect()`):

```python
from vaep import values, match_tables, phase_stats, term_tables, store
values.run_all()                       # outputs/values/<gender>_<year>_<term>.parquet: actions + values
match_tables.build(con)                # outputs/stats/{player,team}_match_vaep.parquet (reads MotherDuck only)
store.write_event_table(con)           # wyscout.vaep_values
phase_stats.add_match_columns(con)     # VAEP by phase of play; reads the written wyscout.vaep_values
term_tables.build(con)                 # outputs/stats/{player,team}_term_vaep.parquet
store.write_stat_tables(con)           # the four stat tables, Fall 2021+ rows
```

`notebooks/01_evaluation.ipynb` (held-out metrics, coverage) and `notebooks/02_event_review.ipynb` (coverage by
event type, example passes) read the saved outputs without training. `python -m vaep.make_notebooks --execute`
regenerates them. `VAEP_MODELS` and `VAEP_SNAPSHOT` point them at a run stored elsewhere.

Tests: `python -m unittest discover -s vaep/tests -t .`

**Reproducibility.** The published models were trained on a snapshot taken before seasons before Fall 2021 and
all Spring seasons were removed from `wyscout_dev`, so their training set includes those seasons. The
pre-removal data is in the MotherDuck database `wyscout_dev_backup_20261203` (`--database
wyscout_dev_backup_20261203` on `download`). A snapshot of the current database trains on Fall 2021-2023 only,
so its numbers will differ a little from the ones below.

## What goes into MotherDuck

| Table | Key | What |
|---|---|---|
| `wyscout.vaep_values` | `match_id, event_id` | One row per credited event: `credit_type = 'action'` for every converted action (NULL values and `status = 'not_valued'` where there is no value), `'duel_mirror'` for the defender's event of a linked ground duel (`-vaep`, `linked_event_id` = the attacker's event). `model = 'final_310'` |
| `wyscout.player_match_vaep_stats` | `match_id, player_id` | `team_id, season_id, comp_id, gender, year, term`, `minutes_tagged`, `exposure`, VAEP stats |
| `wyscout.team_match_vaep_stats` | `match_id, team_id` | `opponent_team_id, season_id, comp_id, gender, year, term`, `exposure`, VAEP stats |
| `wyscout.player_term_vaep_stats` | `player_id, year, term` | VAEP stats plus `gender, matches_vaep, exposure_vaep, exposure_term, vaep_exposure_share` |
| `wyscout.team_term_vaep_stats` | `team_id, year, term` | same |

The stat tables join to `player_match_stats`, `team_match_stats`, `player_term_stats` and `team_term_stats` on
their keys; the main stat tables are not changed. `store.write_stat_tables` rebuilds the four tables in full.

**Stat columns.** Each stem has `total_<stem>` and `average_<stem>` (per 90).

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

- **Credit.** Aerial and loose-ball duels count on the team row only. In a linked ground duel the attacker keeps
  the value and the defender is credited with the mirror (`-vaep`, group `defending`). Team rows count only the
  team's own actions, so players do not add up to the team for these duels.
- **Per 90.** Match rows divide by the row's exposure (tagged minutes / 90). Term rows divide by
  `exposure_vaep`, the exposure of the matches that have VAEP values; `vaep_exposure_share` shows how much of the
  term they cover.

**VAEP by phase of play** (`phase_stats.py`). The same four tables get `total_` / `average_<stem>_in_<phase>`
for `vaep`, `vaep_offensive`, `vaep_defensive` and `vaep_actions` in each of the 11 phases from
`wyscout.event_phases` (teams also `per10_` per 10 minutes in the phase, `seconds_in_<phase>`, and
`vaep_against` / `vaep_difference`), plus `vaep_phase_share`. An action is labelled from the actor's view: the
phase if the actor's team has the ball, otherwise its defending mirror. `vaep_passing` and `vaep_dribbling` are
also split over the 5 attacking phases and `vaep_defensive_duels` over the 5 defending phases.

## Results

**Held-out probability accuracy (Fall 2025 test season).** Lower Brier loss is better; Brier skill is the
reduction versus the training-rate baseline.

| Group | Target | Matches | Action states | Model Brier | Baseline Brier | Brier skill |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Men | Scoring | 1,757 | 2,338,908 | 0.010783 | 0.012752 | 15.44% |
| Men | Conceding | 1,757 | 2,338,908 | 0.004397 | 0.004611 | 4.65% |
| Women | Scoring | 3,046 | 3,865,239 | 0.009873 | 0.011709 | 15.68% |
| Women | Conceding | 3,046 | 3,865,239 | 0.004678 | 0.004855 | 3.65% |

These include states where the current action is itself a goal. They measure probability forecasts, not
whether VAEP ranks players well.

**Coverage.** In MotherDuck (Fall 2021-2026): 26,333 matches with values (9,981 men's, 16,352 women's) and
35,758,209 valued actions. Every value in the event files lands on a converted action, and every credited
player and team has its stat-table row. Team VAEP difference correlates 0.985 (men) and 0.987 (women) with match
goal difference.

**Where VAEP is earned** (team rows, Fall 2021+): finish 35%, transition 31%, set play 24%, build-up 11%,
direct 9%; chaotic, low block and defending build-up are slightly negative. About 1.4% of actions have no team
in possession and get no phase.

## Files

| File | Role |
|---|---|
| `extract.py` | Snapshot event columns, file hashes, reading a snapshot one match at a time |
| `preprocess.py`, `convert.py` | Event checks and the Wyscout event -> action conversion |
| `features.py` | Action histories, features and labels |
| `train.py` | Snapshot download, training, evaluation, event values |
| `value_actions.py` | Offensive / defensive values from the probabilities |
| `values.py` | Values attached to their converted actions |
| `player_team_stats.py`, `match_tables.py`, `term_tables.py`, `phase_stats.py` | Player / team VAEP stats |
| `store.py` | MotherDuck writes |
| `make_notebooks.py`, `plot_actions.py` | The two notebooks and their pitch drawings |
| `sql/` | How the 40 pilot matches were selected |
