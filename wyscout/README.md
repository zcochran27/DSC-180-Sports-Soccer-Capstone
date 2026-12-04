# Wyscout loading

Loads Wyscout v3 data for NCAA Division I men's and women's soccer into MotherDuck (schema `wyscout`), then rolls
season stats up to one row per team / player per year and term. Every other folder reads these tables.

## Scope

Fall seasons from 2021 on (`rollup.in_scope`: year >= 2021 and term Fall). `--stages dims` writes only those
seasons, and every later stage reads `wyscout.seasons`, so out-of-scope seasons never get rosters, matches,
events or stats.

## Setup

Follow the setup in the [root README](../README.md). The loader needs all four `.env` values:

| Variable | Used for |
|---|---|
| `API_USERNAME`, `API_PASSWORD` | Wyscout API (HTTP basic auth, `api.py`) |
| `MOTHERDUCK_TOKEN` | MotherDuck connection |
| `MOTHERDUCK_DB` | database name (default `wyscout_dev`) |

## How to run

    python -m wyscout.load --stages dims,rosters,matches,match-data,season-stats,check
    python -m wyscout.rollup --scope both

With no `--stages` every stage runs in this order:

| Stage | API calls | Tables written |
|---|---|---|
| `dims` | `/areas`, competitions (area USA), seasons | `areas`, `competitions`, `seasons` |
| `rosters` | season teams and players | `teams`, `players`, `team_seasons`, `player_seasons` |
| `matches` | season matches, match details | `matches`, `match_lineups`, `match_coaches`, `match_referees`, `coaches`, `referees` |
| `match-data` | events, formations, team and player match stats | `events`, `event_tags`, `possessions`, `match_formations`, `team_match_stats`, `player_match_stats` |
| `season-stats` | team and player season stats | `team_season_stats`, `player_season_stats` |
| `check` | none | prints row counts and integrity checks |

Other options: `--season-ids 123,456` (only these seasons), `--team-id 68652` (only that team's matches),
`--force` (refetch finished work). `--stages backfill-players` (not in the default run) retries players and teams
the roster calls could not look up.

**Resumable.** Every write is an upsert on the table's primary key, and every fetch is logged in
`wyscout.ingest_log` (entity, key, status). A rerun skips keys already logged as `ok` or `skipped`, so the load
can be stopped and restarted without duplicating rows. Requests are throttled to about 11 per second (the API
limit is 12) with 24 worker threads.

**After reloading match data**, the tables built on events have to be refreshed for the reloaded matches:
`phases_of_play` and `chance_origins` both have `store.stale_matches(con)`.

## Rollup

`python -m wyscout.rollup` combines a team's or player's season-stat rows from several competitions in the same
fall (conference, non-conference, tournament) into one row per (entity, year, term):

- `total_*` are summed.
- `average_*` are per exposure (the API's basis: roughly matches scaled by tagged time). Each row's exposure is
  recovered from a few high-volume total / average pairs, summed, and the average is recomputed as summed total
  / summed exposure.
- `percent_*` are recomputed as 100 x summed numerator / summed denominator when that pair reproduces the API's
  own percentages; otherwise a denominator-weighted mean.
- Derived stats (`derived.py`, e.g. non-penalty xG, turnover and style shares, xG per shot) are added after the
  sums; ratios are NULL when the summed denominator is under 10. The list is in [DERIVED_STATS.md](DERIVED_STATS.md)
  and the stat groups in [STAT_GROUPS.md](STAT_GROUPS.md).
- The chance stats (`chance_origins/rollup.py`) and expected pass / duel stats (`expected_outcome_stats/`) are
  summed into the same term tables.

`--scope team|player|both`, `--source match` (build player rows from per-match rows),
`--include-friendlies`.

## What goes into MotherDuck

| Table | Key | What |
|---|---|---|
| `competitions`, `seasons`, `areas`, `teams`, `players`, `coaches`, `referees` | ids | reference data |
| `season_terms` | `season_id` | year and term parsed from the season name |
| `matches` | `match_id` | date, teams, score, winner |
| `match_lineups`, `match_formations`, `match_coaches`, `match_referees` | `match_id`, ... | per-match people and formations |
| `events` | `match_id, event_id` | every event, flattened (location, type, pass / shot / duel / carry fields) |
| `event_tags` | `match_id, event_id, tag` | secondary event types |
| `possessions` | `match_id, possession_id` | Wyscout possessions |
| `team_match_stats`, `player_match_stats` | `match_id, team_id` / `match_id, player_id` | API match stats |
| `team_season_stats`, `player_season_stats` | season and entity | API season stats, one row per competition |
| `team_term_stats`, `player_term_stats` | entity, year, term | the rollup |
| `stat_formulas` | column | how each rolled-up and derived column was computed |
| `ingest_log` | `entity, key` | what was fetched, for resuming |

Sizes in the current database: 35,021 matches, about 52 million events and 7.9 million possessions. Every table
and column is in [docs/SCHEMA.md](../docs/SCHEMA.md).

## Files

| File | Role |
|---|---|
| `api.py` | API client (auth, retries) and one function per endpoint |
| `load.py` | the load stages, upserts, `ingest_log` |
| `schema.sql` | table definitions |
| `rollup.py` | season-term rollup and the scope rule |
| `derived.py` | derived stats registry; writes `DERIVED_STATS.md` / `STAT_GROUPS.md` |
