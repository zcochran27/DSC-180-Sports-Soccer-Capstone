# NCAA D1 soccer player evaluation (Wyscout + MotherDuck)

Code for our DSC 180A capstone. It loads Wyscout v3 event and stat data for NCAA Division I men's and women's
soccer into a MotherDuck (DuckDB) database, then builds player statistics that are easier to compare across
teams and sample sizes: action values, context-adjusted counts, stabilized low-minute profiles, and expected pass
and duel outcomes. Quarter 2 work builds on these: event clusters, player archetypes and one recruiting table per
player-season.

**Data scope:** Fall seasons from 2021 on (2021-2026, including the NCAA College Cups). Models are fit on Fall
2021-2025 regular-season matches unless a README says otherwise.

**Database schema:** [docs/SCHEMA.md](docs/SCHEMA.md) has diagrams of every table and how they join (it renders on
GitHub). For the interactive map, clone the repo and open `docs/schema_map.html` in a browser.
`schema_docs/build.py` regenerates both from the live database.

## Quarter 1 components

The Quarter 1 submission covers the method adaptations and evaluations below, one per section of the Q1 report.
Every folder has a README with setup, how to run, results and what it writes to MotherDuck.

| Component | Report | Folders |
|---|---|---|
| Data loading and season rollup (shared data infrastructure) | 1.2 | [`wyscout/`](wyscout/README.md), [`schema_docs/`](schema_docs/build.py) |
| Action valuation (VAEP) | 2.1 | [`vaep/`](vaep/README.md) |
| Context adjustment: possession normalization and player-match context model | 2.2.1, 2.2.3 | [`possession_team_strength_adjustment/`](possession_team_strength_adjustment/README.md) |
| Context adjustment: team strength ratings (Elo) | 2.2.2 | [`ratings/`](ratings/README.md) |
| Low-minute stabilization | 2.3 | [`low_minute_player_analysis/`](low_minute_player_analysis/README.md) |
| Expected pass and duel outcomes | 2.4 | [`pass_completion_prediction/`](pass_completion_prediction/README.md), [`duel_outcome_prediction/`](duel_outcome_prediction/README.md); [`expected_outcome_stats/`](expected_outcome_stats/README.md) rolls the predictions up onto the stat tables |

## Quarter 2 work

These folders contain exploratory and integration work for Quarter 2. Some already supply inputs to the Quarter 1
studies (the phase-of-play labels are features of the pass and duel models and split VAEP by phase); their broader
use in player profiling, recruiting and game planning will be developed in Quarter 2.

| Work | Folders |
|---|---|
| Phases of play: every event labelled with its phase, plus team and player phase stats | [`phases_of_play/`](phases_of_play/README.md) |
| Chance origins: where each shot's attack started, plus per-match chance stats | [`chance_origins/`](chance_origins/README.md) |
| Event clustering: shots, passes, aerial and ground duels grouped into event types per position group | [`event_clustering/`](event_clustering/README.md) |
| Player archetypes: offense / defense / passing archetypes from the event clusters | [`player_archetypes/`](player_archetypes/README.md) |
| Recruiting table: every adjustment applied per player-season | [`gold_stats/`](gold_stats/README.md) |
| Coach dashboard (React): player finder, similar players, profiles, archetypes, event types | [`dashboard/`](dashboard/README.md) |
| Transfer news: TopDrawerSoccer transfer trackers and FieldLevel portal announcements, scraped daily and linked to Wyscout players | [`transfers/`](transfers/README.md) |

## Setup

Python 3.12. From the repo root:

    python -m venv .venv
    .venv\Scripts\activate            # Windows; on macOS / Linux: source .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env              # then fill in the values below

| `.env` variable | Used for |
|---|---|
| `API_USERNAME`, `API_PASSWORD` | Wyscout API (only needed to load data) |
| `MOTHERDUCK_TOKEN` | MotherDuck connection |
| `MOTHERDUCK_DB` | database name (default `wyscout_dev`) |

Keep `duckdb<2` (pinned in `requirements.txt`): MotherDuck does not support DuckDB 2.x yet. Run every command and
notebook from the repo root (the notebooks find the root themselves), so the folders import as packages.

## Loading the Wyscout data

    python -m wyscout.load --stages dims,rosters,matches,match-data,season-stats,check
    python -m wyscout.rollup --scope both

The load is resumable (every fetch is logged in `wyscout.ingest_log`); `--force` refetches and
`--season-ids` / `--team-id` limit the scope. See [`wyscout/README.md`](wyscout/README.md) for what each stage
writes and how the rollup combines competitions.

## Run order

Each step reads what the steps before it wrote. Steps 3, 4, 9, 10 and 11 are Quarter 2 work; step 3 is also needed
by the Quarter 1 pass, duel and VAEP phase stats. Notebooks keep slow steps and database writes behind
`RUN_` / `WRITE_` switches that are off by default.

1. `wyscout/`: load and roll up (above).
2. `ratings/`: tune and evaluate Elo; `05_export_elo` writes pre-match Elo to `wyscout.matches`.
3. `phases_of_play/`: `notebooks/run_phases.ipynb` labels every event and builds the phase stats.
4. `chance_origins/`: `notebooks/chance_origins.ipynb` writes the chance tables and per-match chance stats.
5. `pass_completion_prediction/`, `duel_outcome_prediction/`: fit the models and write the probability tables;
   then `expected_outcome_stats/` puts them on the match and term stat tables.
6. `vaep/`: download the event snapshot, train per gender, value every event and write the VAEP tables.
7. `possession_team_strength_adjustment/`: notebooks 00-03 (count model, accuracy model, fixed 50/50 comparison).
8. `low_minute_player_analysis/`: notebooks 00-02 (ridge vs raw per 90).
9. `event_clustering/`: `notebooks/clusters.ipynb` writes `wyscout.event_clusters`; then `player_archetypes/`.
10. `gold_stats/`: notebooks 00-03 build and write the recruiting tables.
11. `transfers/`: `python -m transfers.run --full` once; after that the daily GitHub Action keeps it current.
12. `dashboard/`: `python -m dashboard.export`, then the React app in `dashboard/web/` (see its README).

Tests: `python -m pytest <folder>/tests` for the folders that have a `tests/` folder, `python -m pytest ratings`,
and `python -m unittest discover -s vaep/tests -t .` for VAEP.

## AI Use Statement

We used AI tools to help organize our Quarter 1 repository, implement and debug parts of the code, and draft documentation. For example, AI helped organize the VAEP pipeline into modules for event preprocessing, model training, and action valuation. It also helped us write checks for how action values join back to the original Wyscout events. Our team made the study design decisions, including which matches to include, which models and action windows to compare, and how to evaluate performance on held-out matches. We reviewed and tested the AI-assisted code and drew our own conclusions from the results.
