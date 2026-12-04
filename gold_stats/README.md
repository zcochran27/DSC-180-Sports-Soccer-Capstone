# Gold player-season stats (recruiting tool)

Builds the player-season table the recruiting tool reads. Every stat is adjusted twice:

1. for **game context** (possession, opponent strength, venue), with the models from
   [`possession_team_strength_adjustment/`](../possession_team_strength_adjustment/README.md), plus an additive
   linear model for VAEP;
2. for **small samples**, with the low-minute ridge from
   [`low_minute_player_analysis/`](../low_minute_player_analysis/README.md).

Each player-season then gets offense / defense / passing archetypes from
[`player_archetypes/`](../player_archetypes/README.md).

## Pipeline

1. **Context adjustment of counts** (`adjust_counts.py`). The count and accuracy models from
   `possession_team_strength_adjustment/` (45-minute cohort). The chance stats and the 9 VAEP phase action counts
   (`stat_list.POISSON_NEW`) get new count-model fits on the same cohort and split. Applied to Fall 2021-2026.
2. **Context adjustment of VAEP** (`vaep_linear.py`). VAEP can be negative, so a multiplicative factor does not
   work. Instead an additive linear model on the same context features: per 90 = a_g + b_g'x, and
   adjusted total = raw - (b_g'x) * minutes / 90.
3. **Stats kept raw** (adj = raw): xPass / xDuel (their models already control for difficulty), fouls and
   cards, and goalkeeper stats (minutes adjustment only).
4. **Season totals use every Fall game.** Games the models do not cover (conference tournaments, College Cup,
   shootouts, under 15 minutes, goalkeepers, invalid context, outside the training range) count raw; the
   reason is in `adjust_reason`.
5. **Minutes** (`minutes_model.py`). The low-minute ridge (`low_minute_player_analysis/ridge.py`) refitted on the
   adjusted data: truth = 900+ minute seasons, samples up to 750 minutes. Seasons with 150-750 minutes get the
   ridge estimate (`was_reconstructed`), seasons above 750 minutes keep their adjusted per 90, and seasons under
   150 minutes get no row.
6. **Gold table** (`gold_table.py`). Combined stats (`stat_list.COMBINED`) and rates (`stat_list.RATES`) are
   rebuilt from each layer's per 90. A rate is NaN when the season total of its denominator is below its
   minimum.
7. **Archetypes** (`archetypes.py`). Each gold row gets the offense / defense / passing archetypes of its own main
   group. Rows the archetypes were fit on (2021-2025, at least 270 minutes in the group) keep their fitted label.
   Other rows (low minutes, 2026) get the nearest fitted centre (`player_archetypes/assign.py`); 2026 events are
   first given clusters by the same event-cluster models. Names come from
   `player_archetypes/archetype_names.csv`. Goalkeepers get NULL.

Per 90 of an event-based stat (xPass, xDuel, chance, VAEP) uses only the minutes of games where it has a value
(VAEP is missing for 17% of 2021 rows and about 3% later). Player-seasons with an unmapped position or a tied
top position group are left out (`low_minute_player_analysis/audit_counts.assign_groups`).
`gold_table.EXCLUDE` removes one player-season with implausible minutes (3,409 minutes in 18 matches).

## Setup

Follow the setup in the [root README](../README.md). Before this folder can run, these need to exist:

- the loaded and rolled-up Wyscout data (`wyscout/`)
- the count- and accuracy-model fits in `possession_team_strength_adjustment/results/` (its notebooks 00-02)
- the VAEP, expected-outcome, chance-origin and phase-of-play stats on the match stat tables
- `wyscout.event_clusters` (`event_clustering/`) and the archetype caches (`player_archetypes/`)

## How to run

Run the notebooks in `notebooks/` top to bottom. Long steps and writes are behind `RUN_` / `WRITE_` switches
(default off). Results are written to `results/` (not in git).

| Notebook | What it does |
|---|---|
| `00_adjust` | Loads every Fall player-match (2021+) from MotherDuck, fits the new count models and the VAEP linear model, builds the adjusted match table and its checks |
| `01_minutes_model` | Builds the truth / sample pools, out-of-fold validation (ridge vs raw), ridge estimates |
| `02_gold_table` | Builds the gold table and its checks; `WRITE_TO_MOTHERDUCK = True` writes both tables |
| `03_archetypes` | Clusters for the 2026 events (gate A), archetype labels, names, archetype columns (gate B); `WRITE_TO_MOTHERDUCK = True` writes them |

Rewriting the gold table in `02_gold_table` drops the archetype columns, so run `03_archetypes` after it.

Tests: `python -m pytest gold_stats/tests`.

## What goes into MotherDuck

| Table | Key | What |
|---|---|---|
| `wyscout.player_match_adjusted_stats` | `match_id, player_id` | 984,174 Fall player-matches (2021+): raw `<stat>` totals, `<stat>_adj` for the context-adjusted stats, `adjusted`, `adjust_reason`, `match_group` |
| `wyscout.player_term_gold_stats` | `player_id, year, term` | 66,668 player-seasons with at least 150 minutes (29,050 with `was_reconstructed`), 440 columns: `raw_` / `adj_` / `final_<stat>_p90` for every stat, combined stat and rate. `final_` = the ridge estimate for 150-750 minute seasons and the adjusted value otherwise |
| `wyscout.player_term_gold_stats` (step 7) | | `<dim>_archetype`, `_id`, `_confidence` for offense / defense / passing, plus `archetype_group`, `archetype_low_minutes`, `archetype_source` |
| `wyscout.player_archetype_definitions` | `gender, group, dimension, archetype_id` | name, description, share and fit rows of every archetype (step 7) |

The step 7 columns and `player_archetype_definitions` are written by `03_archetypes` and are not in the
database yet.

## Results

**Adjusted match table** (`00_adjust`): 747,703 of 984,174 player-matches are context-adjusted. The rest count
raw: 90,441 excluded matches, 84,280 under 15 minutes, 61,662 goalkeeper rows and 88 excluded rows. After the
adjustment no success count is larger than its attempts, except 150 goals rows (goals > shots on target).

**Gold table** (`02_gold_table`). Player-seasons by minutes: 31,702 with 900+, 5,917 with 750-900, 16,605 with
375-750 and 12,445 with 150-375. Each year 2021-2026 has 10,584-11,416 rows.

**Low-minute ridge on the adjusted data** (`01_minutes_model`, median normalized RMSE over stats, out-of-fold):

| Minutes bin | Women raw | Women ridge | Men raw | Men ridge |
|---|---|---|---|---|
| 250 (0-375 min) | 1.595 | **0.787** | 1.635 | **0.808** |
| 500 (375-625 min) | 0.744 | **0.574** | 0.765 | **0.590** |
| 750 (625-750 min) | 0.537 | **0.471** | 0.558 | **0.488** |

**VAEP linear model** (`00_adjust`, women's test fold): the within-player correlation of VAEP per 90 with own
possession falls from 0.129 raw to -0.006 adjusted, and with opponent Elo from -0.147 to -0.039.

## Files

| File | Role |
|---|---|
| `stat_list.py` | Every stat, how it is treated, combined stats, rate specs |
| `adjust_counts.py` | Match rows from MotherDuck, the new count-model fits, the adjusted match table and its checks |
| `vaep_linear.py` | VAEP linear model: fit, tune, adjust, checks |
| `minutes_model.py` | Truth / sample pools from the adjusted table, validation, ridge estimates |
| `gold_table.py` | The gold table and its checks |
| `archetypes.py` | Archetype columns on the gold table, the definitions table, gate B checks |
| `store.py` | MotherDuck writes |
