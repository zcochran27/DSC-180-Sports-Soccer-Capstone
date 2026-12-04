# Recruiting tool: candidate stats for comparing players

Status: long list proposed 2026-12-02, updated 2026-12-03 for the published VAEP tables. Not yet narrowed down.

**Changes on 2026-12-03:** VAEP is now in MotherDuck (`wyscout.player_term_vaep_stats`, Fall 2021-2026, men and women), split by action type and by phase of play, so it moved from "blocked" to usable and is added to each section below. The database now holds Fall 2021+ only.

Tiers: **★ core** (on every player card) · **◆ ours** (built in this repo) · **○ optional** (context or style).

## 1. Frame (show next to every comparison, never rank on it)
| Stat | Source | Tier | Why |
|---|---|---|---|
| Minutes, matches, `percent_starter_rate` | raw / derived | ★ | How much to trust the numbers |
| Position group (from events) | archetypes / low-minute | ★ | Only compare within a position |
| Offense / defense / passing archetype labels | `player_archetypes` | ◆ | "Same kind of player" filter; supports "find similar players" |
| Team strength (Elo or attack/defense rating) | `ratings`, `team_attack_defense_ratings` | ○ | Separates good players from good teams |
| `ratio_minutes_per_appearance`, `percent_sub_off_rate` | derived | ○ | Finishes matches vs. role player |

## 2. Shooting / finishing
| Stat | Tier | Notes |
|---|---|---|
| `average_np_xg` | ★ | Best single attacking-output stat |
| `average_np_goals` | ★ | Show next to xG |
| `average_shots`, `ratio_xg_per_shot` | ★ | Volume and shot quality |
| `average_goals_minus_xg` | ○ | Unstable at college sample sizes |
| `average_vaep_shooting` | ◆○ | Mostly repeats xG/goals; only worth it if you want everything on the VAEP scale |
| `percent_shots_on_target` (strength-adjusted version exists) | ○ | |
| `average_touch_in_box`, `ratio_shots_per_box_touch` | ○ | |

## 3. Chance creation
| Stat | Tier | Notes |
|---|---|---|
| `average_xg_assist` (xA) | ★ | |
| `average_shot_assists` / `key_passes` | ★ | Pick one, they overlap |
| `average_assists` | ○ | Noisy |
| `average_chances_involved`, `chance_xg_involved` | ◆ | Involvement beyond the last two touches |
| `average_chances_started`, `chances_started_xg` | ◆ | Starts attacks ending in shots (midfielders, defenders) |
| `average_second_assists` / `third_assists` | ○ | |
| `successful_through_passes`, `successful_smart_passes` | ○ | |
| `successful_crosses`, `percent_cross_share` | ○ | Fullbacks and wingers |

## 4. Passing and progression
| Stat | Tier | Notes |
|---|---|---|
| `percent_xpass_completion_above_expected` | ◆★ | Difficulty-adjusted completion |
| `percent_xpass_mean_risk` / `percent_xpass_risky_share` | ◆ | Passing ambition |
| `percent_xpass_risky_completion_above_expected` | ◆ | Completes hard passes |
| `average_successful_progressive_passes` | ★ | |
| `average_progressive_run` (carries) | ★ | |
| `average_successful_passes_to_final_third` | ★ | |
| `average_passes` | ○ | Role / possession dependent; context |
| `percent_progressive_carry_share`, `percent_directness_index`, `percent_long_pass_share` | ○ | Style, not quality |
| Raw `percent_successful_passes` | ○ | Superseded by xPass |
| `average_vaep_passing` | ◆★ | Value added by passing (passes, crosses, set-piece passes). Rewards passes that move the ball into danger, not just safe completions; pairs well with xPass above expected |

## 5. 1v1 attacking / dribbling
| Stat | Tier | Notes |
|---|---|---|
| `xduel_dribble_beat_above_expected` (average / percent) | ◆★ | Difficulty-adjusted dribble success |
| `average_successful_dribbles` | ★ | |
| `percent_xduel_att_dispossessed` | ◆ | |
| `average_fouls_suffered` | ○ | |
| `average_accelerations` | ○ | |
| `average_vaep_dribbling` | ◆★ | Value added by carries, take-ons and offensive duels |

## 6. Defending
| Stat | Tier | Notes |
|---|---|---|
| `percent_xduel_def_won_above_expected` | ◆★ | Best single 1v1 defending number |
| `percent_xduel_def_recovered_above_expected` vs `stopped` | ◆ | Wins ball vs. only stops progress |
| `average_xduel_def_beaten` (+ `opp_chance_missed_def_duels`) | ◆ | Lost duels leading to chances against |
| `average_interceptions` (possession/strength-adjusted) | ★ | Adjusted in `player_stat_normalization` |
| `average_defensive_duels` (adjusted) | ★ | |
| `percent_aerial_duels_won`, `average_aerial_duels_won` | ★ | CBs and strikers |
| `average_shots_blocked`, `average_clearances` | ○ | Team-style dependent |
| `average_opp_chance_xg_involved` | ◆○ | Interpret with care |
| `average_vaep_defending` | ◆ | Value from tackles, interceptions, clearances, defensive duels. Aerial and loose-ball duels are NOT credited to players, so it undervalues aerial centre-backs: pair with aerial win % |
| `average_vaep_defensive` | ◆ | Drop in own conceding chance from all the player's actions. Small and noisy (conceding model Brier skill ~4%) |

## 7. Pressing and winning the ball back
| Stat | Tier | Notes |
|---|---|---|
| `average_opponent_half_recoveries` / `dangerous_` | ★ | |
| `average_counterpressing_recoveries` | ★ | |
| `average_turnover_chances_won` (+ xG) | ◆★ | Wins ball, team gets a shot |
| `average_pressing_duels_won` | ○ | |
| `average_recoveries` | ○ | |

## 8. Ball security
| Stat | Tier | Notes |
|---|---|---|
| `average_turnover_chances_lost` (+ xG) | ◆★ | Cost of losing the ball |
| `percent_loss_rate_per_touch` | ★ | |
| `average_dangerous_own_half_losses` | ★ | CBs and pivots |

## 9. Goalkeepers (separate card)
`average_goals_prevented` ★, `percent_save` ★, `ratio_gk_exits_per_shot_on_target_faced` ○, `gk_aerial_duels_won` ○, goal-kick long share ○, xPass of keeper distribution ◆○, `average_vaep_keeper` ◆ (saves, claims, punches, exits).

## 10. Overall value and style
| Stat | Tier | Notes |
|---|---|---|
| `average_vaep` | ◆★ | One-number value per 90 (offensive + defensive) |
| `average_vaep_non_goal` | ◆★ | VAEP without the value of the goal itself. Less driven by finishing luck; probably the better headline number for recruiting. Pick this or `average_vaep`, not both |
| `average_vaep_offensive` / `average_vaep_defensive` | ◆ | Split of the headline number |
| VAEP by phase: `average_vaep_in_<phase>` (build_up, transition, finish, set_play, direct, defending_transition, low_block, ...) | ◆ | Where the player adds value. Replaces phase action shares: value, not just volume. E.g. a CB's `vaep_in_build_up` or a winger's `vaep_in_transition`. 11 phases is too many for a card; pick 2-3 per position |
| Phase-of-play action shares | ○ | Style only; superseded by VAEP by phase |

### Representing phases: passing / dribbling / defending VAEP by phase (added 2026-12-03)
**User decision (2026-12-03): only these 9 phase stats are considered.** Set play, direct and chaotic are out.

Live in `player_term_vaep_stats` (commit 4d24ce0). Each comes as `total_`, `average_` (per 90) and an `_actions` count, so per-action quality (`total_<stem>_in_<p> / total_<stem>_actions_in_<p>`) can be derived for the tool.

| Stat | transition | finish | build_up |
|---|---|---|---|
| Passing (`vaep_passing_in_<p>`) | ✓ | ✓ | ✓ |
| Dribbling (`vaep_dribbling_in_<p>`) | ✓ | ✓ | ✓ |

| Stat | defending_transition | low_block | defending_build_up (press) |
|---|---|---|---|
| Defensive duels (`vaep_defensive_duels_in_<p>`) | ✓ | ✓ | ✓ |

Notes:
- Defensive duels = `defensive_duel` actions + duel-mirror credits only, NOT tackles / interceptions / clearances (unlike `vaep_defending`). Sums are negative overall (a duel's value is mostly what the attacker gained), so "less negative = better"; compare within position.
- Volume (per 90) favours players on the ball a lot in that phase; per-action quality favours efficiency. Show both or pick one per stat.

Suggested 2-3 phase stats per position (◆):
| Position | Phase stats |
|---|---|
| Centre-back | passing in build_up; defensive duels in defending_transition; defensive duels in low_block |
| Fullback | passing in build_up; dribbling in transition; defensive duels in defending_transition |
| Central midfield | passing in build_up; passing in transition; defensive duels in defending_build_up (press) |
| Winger / attacking mid | dribbling in transition; dribbling in finish; passing in finish |
| Centre-forward | passing in finish (link play); dribbling in finish; defensive duels in defending_build_up (press) |

## Open choices
1. Presentation: per-90 percentiles within gender × position group, minimum-minutes cutoff.
2. Low-minute players: ridge reconstruction (`low_minute_player_analysis`) as an estimate with uncertainty.
3. Adjusted vs raw: adjusted versions exist for ~9 stats, Fall 2025 export only.

## Data problems
- VAEP (`final_310`) trained on matches through 2023, so 2021-2023 values are in-sample, 2024 validation, 2025 test, 2026 scoring-only. Fine for describing players, but its player-level validity for recruiting is untested (README says so).
- VAEP stats live in separate tables (`player_term_vaep_stats`, key `player_id, year, term`). Per 90 uses `exposure_vaep`; check `vaep_exposure_share` (share of the term's matches that have values).
- VAEP doesn't credit players for aerial / loose-ball duels, and the action-type groups don't add up to `vaep`.
- `player_term_stats.exposure` undercounts minutes (~30% of player match rows have empty inputs and get 0 exposure), which can inflate `average_` columns in the main tables. The VAEP tables fall back to tagged minutes / 90. Check this before using main-table per-90s in the tool.
- Database holds Fall 2021+ only (2017-2020 and Spring removed 2026-12-03).
- Attacker xDuel: 12.9% of offensive-duel / 8.1% of dribble rows have unknown player; volumes biased low.
- Stored `percent_*` columns in `player_term_stats` stale for older years: recompute from totals.
- Keep one version (count / per 90 / percent) per idea; prefer `*_above_expected`.

## Possible starting set (~20 outfield)
VAEP non-goal per 90 (headline), VAEP passing, VAEP dribbling, np xG, shots, xG/shot, xA, shot assists, xPass completion above expected, progressive passes, progressive carries, final-third passes, successful dribbles, dribble beat above expected, defensive duels won above expected, interceptions (adjusted), aerial win %, high recoveries, turnover chances won, turnover chances lost, loss rate per touch. Plus ~5 for keepers.

## Recommended per position, expanded (2026-12-03)
Core = recommended card; + = extra candidates to cut from. "VAEP X in P" = `average_vaep_<x>_in_<p>` (per 90).

**All outfield**
- Core: `average_vaep_non_goal` (headline); frame: minutes, starter rate, archetype labels
- +: `average_vaep_offensive`, `average_vaep_defensive`, `average_chances_involved`, `average_chances_started`, `average_card_weight` (red flag), `ratio_fouls_won_vs_committed`

**Centre-back**
- Core: VAEP passing in build_up; xPass completion above expected; progressive passes; VAEP def duels in defending_transition; VAEP def duels in low_block; def duels won above expected; aerial win % + aerial duels won; interceptions (adj.); dangerous own-half losses
- +: VAEP dribbling in build_up (ball-carrying CB); VAEP def duels in defending_build_up (steps out to press); xPass mean risk; successful long passes + long-pass share; passes to final third; progressive carries; xduel recovered vs stopped above expected; `xduel_def_beaten` + `opp_chance_missed_def_duels`; clearances; shots blocked; turnover chances lost; fouls per def duel

**Fullback**
- Core: VAEP passing in build_up; VAEP dribbling in transition; xA; successful crosses; VAEP def duels in defending_transition; def duels won above expected; interceptions (adj.); turnover chances lost
- +: VAEP passing in transition; VAEP passing in finish; VAEP dribbling in finish; VAEP def duels in low_block; progressive carries; passes to final third; shot assists; successful dribbles; dribble beat above expected; high recoveries; aerial win %; `xduel_def_beaten`; loss rate per touch

**Central midfield**
- Core: VAEP passing in build_up; VAEP passing in transition; VAEP dribbling in build_up; xPass risky completion above expected; progressive passes; VAEP def duels in defending_build_up; turnover chances won; interceptions (adj.); loss rate per touch
- +: VAEP passing in finish; VAEP dribbling in transition; VAEP def duels in defending_transition; VAEP def duels in low_block; xPass completion above expected; xPass mean risk; passes to final third; progressive carries; xA + shot assists; chances started; counterpressing recoveries; high recoveries; def duels won above expected; aerial win %; dangerous own-half losses; turnover chances lost; fouls per def duel

**Winger / attacking mid**
- Core: np xG; xA; VAEP dribbling in transition; VAEP dribbling in finish; VAEP passing in finish; dribble beat above expected; turnover chances won
- +: VAEP passing in transition; VAEP dribbling in build_up; VAEP def duels in defending_build_up; shots; xG per shot; box touches; shot assists; chances involved; successful dribbles; progressive carries; `percent_xduel_att_dispossessed`; fouls suffered; counterpressing recoveries; high recoveries; loss rate per touch; turnover chances lost; successful crosses (wide players)

**Centre-forward**
- Core: np xG; shots; xG per shot; VAEP passing in finish; VAEP dribbling in finish; aerial duels won; VAEP def duels in defending_build_up; turnover chances won
- +: VAEP passing in transition; VAEP dribbling in transition; np goals; box touches; shots per box touch; head shots; xA + shot assists; chances involved; aerial win %; dribble beat above expected; fouls suffered; high recoveries; counterpressing recoveries; loss rate per touch

**Goalkeeper**
- Core: goals prevented; save %; VAEP keeper; xPass of distribution; exits per shot on target faced
- +: VAEP passing in build_up (distribution under build-up); xPass risky completion above expected; long goal-kick share; GK aerial duels won; dangerous own-half losses; turnover chances lost
