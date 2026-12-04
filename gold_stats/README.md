# Gold player-season stats (recruiting tool)

The final version of every stat the recruiting tool uses (`docs/recruiting_stat_candidates.md`, core + extras),
adjusted for game context (possession, opponent strength, venue) and for small samples (low minutes).

| MotherDuck table | Key | What |
|---|---|---|
| `wyscout.player_match_adjusted_stats` | `match_id, player_id` | every Fall player-match 2021+: raw `<stem>` totals for every gold stem, `<stem>_adj` for the context-adjusted stems, `adjusted`, `adjust_reason`, `match_group` |
| `wyscout.player_term_gold_stats` | `player_id, year, term` | one row per player-season with >= 150 minutes: `raw_` / `adj_` / `final_` per 90 of every stem and combined stat (`*_p90`), and of every rate; offense / defense / passing archetypes (step 7) |
| `wyscout.player_archetype_definitions` | `gender, group, dimension, archetype_id` | name, description, share and fit rows of every archetype |

## Pipeline (user decisions 2026-12-03)
1. **Context adjustment of counts** (`adjust_counts.py`). Poisson rate model (`possession_team_strength_adjustment/`),
   v4 fits on the 45-minute cohort, two-sided opponent adjustment. New fits for the chance stats and the 9 VAEP
   phase action counts (`stat_list.POISSON_NEW`) on the same cohort and split. Applied to 2021-2026.
2. **Context adjustment of VAEP** (`vaep_linear.py`). VAEP can be negative, so an additive linear model on the
   same features: per 90 = a_g + b_g'x, adjusted total = raw − (b_g'x)·minutes/90.
3. **Unadjusted stems** (adj = raw): xPass / xDuel (their models already control for difficulty), fouls and cards,
   goalkeeper stats (minutes-only by the user's choice).
4. **Season totals use every Fall game.** Games the models do not cover (conference tournaments, College Cup,
   shootouts, < 15 minutes, goalkeepers, invalid context, outside the training range) count raw; see
   `adjust_reason`.
5. **Minutes** (`minutes_model.py`). The low-minute ridge (same method as `low_minute_player_analysis`), refitted on
   the adjusted data: truth = 900+ minute seasons, prefixes up to 750 minutes. Seasons with 150-750 minutes get the
   ridge estimate (`was_reconstructed`); 750+ keep their adjusted per 90; < 150 minutes get no row.
6. **Gold table** (`gold_table.py`): combined stats (`stat_list.COMBINED`) and rates (`stat_list.RATES`) are
   rebuilt from each layer's per 90; a rate is NaN when the season total of its denominator is below its minimum.

Per 90 of an event-based stem (xPass, xDuel, chance, VAEP) uses only the minutes of games where it has a value
(VAEP is missing for 17% of 2021 rows, about 3% later). Player-seasons with any unmapped position or a tied top
position group are left out (the low-minute rule, `audit_counts.assign_groups`). `gold_table.EXCLUDE` removes
player-seasons the user flagged (player 476243, 2021: 3,409 minutes in 18 matches).

7. **Archetypes** (`archetypes.py`, user decisions 2026-12-03). The gold row gets the offense / defense / passing
   archetypes of its own main group: `<dim>_archetype` (name), `_id`, `_confidence`, plus `archetype_group`,
   `archetype_low_minutes`, `archetype_source`. The archetypes are fit as in `player_archetypes/` (2021-2025, >= 270
   minutes in the group). Other rows get the nearest fitted centre (`player_archetypes/assign.py`): low-minute rows
   (flagged) and 2026, whose events were given clusters by the same event models and appended to
   `wyscout.event_clusters`. Names are in `player_archetypes/archetype_names.csv` (drafted, edited by the user).
   Goalkeepers get NULL.

## Run
Notebooks in `notebooks/`, top to bottom (long steps behind `RUN_` flags):
- `00_adjust` - load match rows, fit the new Poisson stats and the VAEP linear model, build the match table
- `01_minutes_model` - pools, out-of-fold validation, ridge estimates
- `02_gold_table` - gold table, validation gate, and (with `WRITE_TO_MOTHERDUCK = True`) the write
- `03_archetypes` - 2026 event clusters (gate A), archetype labels, names, archetype columns (gate B) and the write.
  Rerunning `02_gold_table`'s write drops the archetype columns: run `03_archetypes` after it.

Tests: `python -m pytest gold_stats/tests`.

## Files
| File | Role |
|---|---|
| `stat_list.py` | every stem, how it is treated, combined stats, rate specs |
| `adjust_counts.py` | match rows from MotherDuck, new Poisson fits, adjusted match table and its checks |
| `vaep_linear.py` | VAEP linear model: fit, tune, adjust, signed checks |
| `minutes_model.py` | truth / prefix pools from the adjusted table, ridge, validation, estimates |
| `gold_table.py` | the gold table and its checks |
| `archetypes.py` | archetype columns on the gold table, lookup table, gate B checks |
| `store.py` | MotherDuck writes |

Results (git-ignored) go to `results/`.
