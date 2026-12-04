# Chance origins

For every shot and own goal, find the event that started the attack and label how the ball was won.
One attacking phase counts as one chance: rebounds fold into the original attack. Runs on our own event data
(`wyscout.events` + `wyscout.possessions`) for every match with events. The rules, windows and seven categories
follow the team's earlier event pipeline, with the edge cases listed below handled.

## Origin categories
| Category | Assigned when | Origin event |
|---|---|---|
| `corner` / `free_kick` / `throw_in` | the shot has Wyscout's set-piece flag (restart found within 60 events), or the possession opens with that restart | the restart |
| `goalkeeper_distribution` | the possession opens with a goal kick or the attacking keeper's pass / exit / clearance, or that keeper action sits just before it | the goal kick or keeper action |
| `intercepted_pass` | the attacking team opens the possession with an interception, or the opponent's last action before it was a pass | the opponent's lost pass |
| `tackle` | the attacking team opens the possession by winning a duel, or the opponent's last action was a duel | the duel |
| `recovery_other` | anything else (loose balls, deflections, unclear starts) | first event of the possession |

Steps per match (`detect.detect_match`): drop shots with a penalty in the 6 event numbers before -> link rebounds
(same-team shot within 6 event numbers, no restart and no completed opponent pass between) -> classify each
chain's first shot -> step back through lone-shot possessions (max 4) -> the chain's best shot (goal first,
then xG) gives the chance's xG / goal -> own goals are credited to the team that benefits.

`event_num` is the dense rank of `match_timestamp` inside (match, period), so both rows of a duel share one
number. The shoot-out period `P` is ignored.

## Edge cases handled
Each one has a test in `tests/test_chance_origins.py`.
1. Own goals go through the full origin search, including the step back from a lone-shot possession (stopping
   at the shot would label them `recovery_other`).
2. A possession opened by a duel pair uses the attacking team's row; a tick counts as a real event if any of
   its rows is one.
3. An interception's `related_event_id` is used only if it points to an opponent pass. Wyscout sometimes links
   the intercepting team's next pass, which made our own pass the origin and charged nobody.
4. The best shot of a rebound chain is picked correctly with numpy / pandas booleans.
5. Turnover attribution is read from the origin itself (interceptions are not relabelled as duels, nor
   clearances as failed passes). When the origin row does not name the other player of a duel,
   the duel's other row is used; when the event that won the ball has no player, the next attacking player.
6. The events of a chance are taken by event order (origin to the chain's last shot), not by timestamp, so
   two chances in the same second never share events.

## Setup

Follow the setup in the [root README](../README.md). Needs `wyscout.events`, `wyscout.possessions` and the match
stat tables (`player_match_stats`, `team_match_stats`) loaded by `wyscout/`.

## What goes into MotherDuck (schema `wyscout`)
- `chances` (PK match_id, shot_event_id): attacking team, best shot (`shot_event_id`), first and last shot of
  the chain, `chance_xg` / `chance_goal` / `chance_on_target`, `is_own_goal` (xG NULL), origin event, type,
  `origin_category`, team, player, location, `is_set_piece` (corner / free kick), `turnover`,
  `turnover_player_id` (lost the ball), `turnover_starter_id` (won it), events and seconds from origin to shot.
- `chance_events` (PK match_id, shot_event_id, event_id): every event from the origin to the last shot, with
  `side` (attacking / defending), `is_origin`, `is_shot`, `is_last_shot`, `is_shot_assist`, `is_turnover`,
  `counts_as_touch`, `is_missed_def_duel`, order in the chance, events / seconds before the shot, locations,
  and the chance's category, xG and goal.

`counts_as_touch` keeps the earlier pipeline's filters: attacking side pass / duel / touch / shot / restart and not a
turnover; defending side pass / duel / touch / restart and not a duel that recovered the ball.

## Stats (columns on `player_match_stats` / `team_match_stats`)
Each stem has `total_<stem>` and `average_<stem>`. `average_` is per 90 on the same basis as the API's own
`average_*` columns: total / exposure, exposure = tagged minutes / 90 recovered from the row's existing
total / average pairs (`wyscout.rollup.exposure`; players fall back to `total_minutes_tagged`). Every row of a
processed match gets a value (0 without a chance).

| Player stem | Definition |
|---|---|
| `chances_involved` | distinct chances with at least one counted attacking touch by the player (one chance counts once) |
| `chance_touches` | counted attacking touches in chances |
| `chance_xg_involved` | xG of the player's distinct chances (each chance once) |
| `opp_chances_involved`, `opp_chance_touches`, `opp_chance_xg_involved` | the same for opponent chances (defending side) |
| `opp_chance_missed_def_duels` | defending duels in opponent chances that were not a turnover |
| `chances_started` (+`_xg`) | the player made the origin event (attacking team) |
| `turnover_chances_lost` (+`_xg`) | the player lost the ball that started an opponent chance |
| `turnover_chances_won` (+`_xg`) | the player won the ball that started a chance |
| `set_piece_chances_taken` (+`_xg`) | corner / free-kick chances where the player took the restart |

Team stems, for the team and with `_against` for its opponents: `chances`, `chance_xg`, `chance_goals`,
`turnover_chances` (+`_xg`), `set_piece_chances` (+`_xg`), and `chances_<category>` / `chance_xg_<category>`
for each category.

Season tables: `wyscout.rollup` sums the match totals into `team_term_stats` / `player_term_stats` and adds
`average_` = total / exposure (`rollup.py` here). Derived ratios in `wyscout/derived.py`, group
"Chance Origins": `percent_turnover_chance_share`, `percent_set_piece_chance_share`, `ratio_xg_per_chance`
(each also `_against`), `ratio_touches_per_chance_involved`.

Possession / opponent adjustment: the player chance stems are context-adjusted in `gold_stats/adjust_counts.py`
(`gold_stats.stat_list.POISSON_NEW`) with the same count model as the other stats.

## How to run
Open `notebooks/chance_origins.ipynb`:
1. Sample run on 60 fixed matches (read only): summary, categories, turnover coverage, per-match stats,
   hand traces.
2. `RUN_WRITE = True` runs every match not yet done, in batches, and writes the tables and columns.
   Finished matches are logged in `ingest_log` (entity `chances`), so the run can be stopped and resumed.
3. Then `python -m wyscout.rollup --scope both` for the season tables.

**After reloading match data** (`python -m wyscout.load --stages match-data`): stat rows of reloaded matches
lose their chance values. Re-run them with
`store.run_matches(con, match_ids=store.stale_matches(con), force=True)`.

Tests: `python -m pytest chance_origins/tests`.

## Results

29,970 matches processed (Fall 2021-2026; 27,718 have at least one chance): 625,718 chances and 5,673,052
chance events. 37.6% of chances start
with a turnover (`intercepted_pass` or `tackle`); 0.2% are own goals.

| Origin | Chances | Share | Mean chance xG | Goal % |
|---|---|---|---|---|
| throw_in | 141,277 | 22.6% | 0.063 | 9.4 |
| intercepted_pass | 131,850 | 21.1% | 0.119 | 11.6 |
| tackle | 103,229 | 16.5% | 0.118 | 11.3 |
| corner | 89,084 | 14.2% | 0.133 | 11.9 |
| free_kick | 76,452 | 12.2% | 0.130 | 11.5 |
| recovery_other | 52,560 | 8.4% | 0.124 | 11.8 |
| goalkeeper_distribution | 31,266 | 5.0% | 0.118 | 11.8 |

## Files
| File | Role |
|---|---|
| `event_data.py` | loads events with `event_num`, set-piece / loss / shot-assist flags and `is_turnover` |
| `detect.py` | the algorithm |
| `attribution.py` | turnover, who lost / won the ball, origin player |
| `involvement.py` | builds `chances` and `chance_events` |
| `match_stats.py` | per-match player and team stats, per 90 |
| `store.py` | tables, writes, resumable batch runs, stale-match check |
| `rollup.py` | chance stats in the season rollup |
| `checks.py` | sample summary, hand traces, database checks (used by the notebook) |

## Limitations
- No ground truth: checked by hand traces and consistency checks.
- Set-piece flags are trusted first, so a shot long after a corner but still flagged is a `corner` chance.
- `recovery_other` is a catch-all and mixes real loose-ball recoveries with starts the rules can't resolve.
- About 1 in 6 won duels has no opponent on either duel row, so `turnover_player_id` is unknown there; our own
  interceptions whose lost pass can't be found also have no `turnover_player_id`.
- Season `average_` uses the season-stats exposure, while the totals come from matches with event data.
