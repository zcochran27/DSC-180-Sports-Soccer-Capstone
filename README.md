# Wyscout NCAA D1 soccer -> MotherDuck

Loads Wyscout v3 data for NCAA D1 men's and women's soccer into a MotherDuck (DuckDB) database
and rolls season stats up across competitions by year and term.

**Data scope: Fall seasons from 2021 on only (2021–2026, including the NCAA College Cups).** All 2017–2020
seasons and every Spring season were removed on 2026-12-03 (a full pre-cleanup copy is in MotherDuck
database `wyscout_dev_backup_20261203`), and `wyscout.load` now skips them (`wyscout.rollup.in_scope`).
Saved results produced before that date (ratings tuning, the VAEP multi-season experiment, notebook
outputs) were computed on the older data and have not been re-run.

**Database schema:** [docs/SCHEMA.md](docs/SCHEMA.md) (diagrams of every table and how they join; renders on GitHub).
For the interactive map, clone the repo and open `docs/schema_map.html` in a browser.

## Layout
- `wyscout/api.py` - Wyscout API client (returns pandas DataFrames)
- `wyscout/schema.sql` - idempotent DDL for schema `wyscout`
- `wyscout/load.py` - loader that fetches in parallel and can be re-run without duplicating data
- `wyscout/rollup.py` - cross-competition season rollup into `team_term_stats` / `player_term_stats`
- `wyscout/derived.py` - engineered stats (np_xg, turnover/style shares, team-vs-opponent shares) added during the rollup; documented in `wyscout/DERIVED_STATS.md` and in `stat_formulas` (`origin = 'derived'`); `wyscout/STAT_GROUPS.md` lists every raw and engineered stat by functional group
- `low_minute_player_analysis/` - everything for the low-minutes player work: rebuild a 900+ minute per-90 profile from a low-minute sample of any size up to 750 minutes. Everything is run from the notebooks; the `.py` files only hold functions
  - data: `common.py` (database connection, position groups), `audit_counts.py`, `checkpoints.py` (truth + one training prefix per match played), `stat_groups.py`, `distribution_norm.py`
  - methods: `reconstruct_methods.py` (raw, shrink, ridge, knn, OT), `temporal_methods.py` (Kalman, GRU); the final model is the ridge regression
  - scoring and use: `rate_rebuild.py`, `reconstruction_eval.py`, `apply_model.py`, `notebook_helpers.py` (plots and tables); scores are written to `results/`
  - `notebooks/` - `00_data_and_setup`, one notebook per method family (`01_minutes_shrinkage` ... `06_gru_sequence`), `07_method_comparison`, `08_use_final_model`
  - `archive/` - earlier versions and their results, reference only (git-ignored)
- `ratings/` - team rating systems (Elo variants, pi-ratings, Glicko, Dixon-Coles, ridge) with tuning, evaluation and comparison to published rankings; see `ratings/README.md`
- `chance_origins/` - finds where every shot's attack started (7 origin categories), writes `wyscout.chances`, `wyscout.chance_events` and per-match chance stats (total + per 90) on the match stat tables; see `chance_origins/README.md`
- `phases_of_play/` - labels every event with its phase of play (set play, direct, transition, finish, build-up, chaotic, plus the defending mirror), writes `wyscout.phases` and `wyscout.event_phases`, and builds team / player per-phase stats (`stats.py`)
- `duel_outcome_prediction/` - expected outcome of every ground duel (P recover / stop / beat) from location, the phase of play before the duel and speed-of-play features, with expected vs actual per player-match and player-season; see `duel_outcome_prediction/README.md`
- `pass_completion_prediction/` - completion probability / pass risk score for every open-play pass (geometry, type tags, phase before the pass, speed of play), with completions above expected per player-match and player-season; see `pass_completion_prediction/README.md`
- `expected_outcome_stats/` - puts the pass and duel model outputs on the stat tables (player / team match stats and term rollups): expected vs actual completions, duel outcomes, completion over expected, pass risk; see `expected_outcome_stats/README.md`
- `possession_team_strength_adjustment/` - Poisson rate model (+ v4 accuracy model) that adjusts per-match counts to 50% possession, an average opponent and a neutral venue; see its README
- `gold_stats/` - the recruiting tool's final stats: context-adjusted (Poisson rate model, VAEP linear model) and minutes-adjusted (low-minute ridge) player-seasons in `wyscout.player_term_gold_stats`, match level in `wyscout.player_match_adjusted_stats`; see `gold_stats/README.md`
- [`vaep/`](vaep/README.md) - converts Wyscout events into actions, estimates scoring and conceding probabilities, and computes action values from their changes.
- `schema_docs/` - regenerates `docs/SCHEMA.md` and `docs/schema_map.html` from the live database (`build.build(con)`)

## Setup
    pip install -r requirements.txt
    cp .env.example .env    # then fill in your credentials

## Run (from the repo root)
    python -m wyscout.load --stages dims rosters matches match-data season-stats check
    python -m wyscout.rollup --scope both     # after season-stats; add --include-friendlies if wanted

Loads are resumable via the `ingest_log` table; `--force` re-fetches, `--season-ids` / `--team-id` limit scope.

## Small-sample analysis
Open the notebooks in `low_minute_player_analysis/notebooks/` and run them top to bottom. They read the saved files in `results/`.
- `00_data_and_setup` - set `BUILD_DATA = True` to rebuild the truth and prefix files from the database (`checkpoints.build_and_save_data`).
- `07_method_comparison` - set `RUN_EVALUATION = True` to re-run every method on every group (`reconstruction_eval.run_evaluation`, takes hours).
- `08_use_final_model` - fit the final model and apply it to real low-minute players.
Keep `duckdb<2`: MotherDuck does not support DuckDB 2.x yet.

## Team ratings
Open the notebooks in `ratings/notebooks/` (see `ratings/README.md`): tuning, held-out evaluation, team comparison, validation against published rankings, and the Elo export.

## VAEP action valuation

The [VAEP README](vaep/README.md) covers the final men's and women's 3/10 models, the Fall 2025 holdout, and event-level Parquet exports. The [evaluation notebook](vaep/notebooks/03_final_310_evaluation.ipynb) and [event review](vaep/notebooks/04_final_310_event_review.ipynb) read saved runs.

## AI Use Statement

We used AI tools to help organize our Quarter 1 repository, implement and debug parts of the code, and draft documentation. For example, AI helped organize the VAEP pipeline into modules for event preprocessing, model training, and action valuation. It also helped us write checks for how action values join back to the original Wyscout events. Our team made the study design decisions, including which matches to include, which models and action windows to compare, and how to evaluate performance on held-out matches. We reviewed and tested the AI-assisted code and drew our own conclusions from the results.

## Quarter 1 Submission Note:

The Quarter 1 submission covers the method adaptations and evaluations in ratings/, low_minute_player_analysis/, possession_team_strength_adjustment/, vaep/, pass_completion_prediction/, and duel_outcome_prediction/. The expected_outcome_stats/ module rolls up the pass and duel predictions, and wyscout/ and schema_docs/ provide shared data infrastructure. The remaining analysis folders—`chance_origins/`, phases_of_play/, event_clustering/, player_archetypes/, and gold_stats/—contain exploratory and integration work for Quarter 2. Some already supply inputs to the Quarter 1 studies, while their broader use in player profiling, recruiting, and game planning will be developed in Quarter 2.
