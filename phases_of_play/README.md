# Phases of play

Labels every Wyscout event with the phase of play it happened in (a simplified SkillCorner taxonomy), then builds
team and player stats per phase. The phase labels are also used as features by the pass and duel models and to
split VAEP by phase.

## The phases

Six in-possession phases, each with a fixed out-of-possession mirror (`config.MIRROR`):

| In possession | Out of possession | Rule (summary) |
|---|---|---|
| `set_play` | `defending_set_play` | every restart; dangerous restarts (corners, penalties, free-kick shots / crosses, box-bound free kicks and throw-ins) last up to 20 s |
| `direct` | `defending_direct` | a non-cross pass from the own half at least 32 m forward (not a switch), when the possession was not yet settled |
| `transition` | `defending_transition` | after a regain: at least 15 m forward within 12 s, or a shot / box entry; ends at a shot, a 3 s stall, a loss or 12 s |
| `finish` | `low_block` | a settled visit to the final third that reaches the box, has a shot, or lasts at least 3 s with 2+ actions |
| `build_up` | `defending_build_up` | settled possession (3+ completed passes or 5+ s on the ball) not in another phase |
| `chaotic` | `chaotic` | the rest: unsettled play and contested moments with no team in possession |

Precedence: set_play > direct > transition > finish > build_up > chaotic. Very short build_up / finish phases
are merged into their neighbours (smoothing). All rules are in `segment.py` and every threshold in
`config.DEFAULT_CONFIG`. The transition trigger (15 m / 12 s) was chosen so the number of transition possessions
matches Wyscout's own count on a development set of 20 matches.

## Setup

Follow the setup in the [root README](../README.md). `wyscout.events` and `wyscout.matches` must be loaded.

## How to run

Run `notebooks/run_phases.ipynb`. With `RUN_WRITE = True` it calls `store.run_matches(con)` (labels every match
with events that is not done yet; resumable through `ingest_log` entity `phases`) and then `stats.build_all(con)`.
After events are reloaded, `store.stale_matches(con)` lists matches to re-run with `force=True`.

Tests: `python -m pytest phases_of_play/tests`.

## What goes into MotherDuck

| Table | Key | What |
|---|---|---|
| `wyscout.phases` | `match_id, phase_id` | one row per phase: team in possession, phase and mirror, start / end time and location, duration, events, whether the possession led to a shot / goal, xG, the next phase |
| `wyscout.event_phases` | `match_id, event_id` | the phase of every labelled event and its side (`in` / `out`); joins to `wyscout.events` |
| `wyscout.team_match_phase_stats` | `match_id, team_id, phase, side` | time, actions (passes, duels, interceptions, recoveries, fouls) and rates per 10 minutes, shots / goals / xG |
| `wyscout.team_match_phase_transitions` | `match_id, team_id, from_phase, to_phase, to_team` | how often each phase follows another |
| `wyscout.player_match_phase_stats` | `match_id, player_id, team_id, phase, side` | actions, share of the player's actions, phases that led to a shot / goal |
| `wyscout.team_season_phase_stats` | `season_id, team_id, phase, side` | season sums and recomputed rates |
| `wyscout.player_season_phase_stats` | `season_id, player_id, team_id, phase, side` | season sums and shares |

Rows with no team in possession are left out of the stats tables. The `phase` column is the in-possession label;
`phase_name` is what the team itself was doing (its mirror on side `out`).

## Results

Stored for every match with events (Fall 2021-2026): 12,013,959 phases and 45,451,081 labelled events.

| Phase | Share of in-possession time | Phases | Median length (s) |
|---|---|---|---|
| build_up | 45.2% | 3,389,144 | 10.7 |
| finish | 14.7% | 1,512,583 | 8.3 |
| transition | 14.3% | 1,612,372 | 8.7 |
| set_play | 12.9% | 3,281,862 | 2.8 |
| direct | 9.5% | 869,928 | 9.8 |
| chaotic | 3.5% | 1,018,032 | 2.3 |

The checks in `stats.run_checks` (the two teams' in / out time agree, passes summed over phases equal the totals,
player shares add up to 1) return 0 on the whole database, and `store.run_checks` (every ball event has exactly
one phase, no orphan rows, sides match the team) returns 0 on a random sample of 300 matches.

## Files

| File | Role |
|---|---|
| `config.py` | phase names, mirrors, every threshold |
| `event_data.py` | reads events and matches from MotherDuck |
| `segment.py` | the labelling rules, smoothing, one row per phase |
| `store.py` | writes `phases` / `event_phases`, resumable, checks |
| `stats.py` | the five phase stats tables and their checks |
