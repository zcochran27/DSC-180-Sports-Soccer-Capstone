# Database schema: `wyscout_dev.wyscout`

Generated 04 Dec 2026 from the live database by `schema_docs/build.py`. For the interactive version (every table, every column, click to see joins) open [`schema_map.html`](schema_map.html) in a browser after cloning.

The database declares no foreign keys, so the links below are inferred from shared id columns: `match_id` -> matches, any `*team_id` -> teams, player-like ids -> players, `(match_id, event_id)` -> events, and so on. Diagrams show key columns only.

## Matches and events

```mermaid
erDiagram
    matches ||--o{ event_tags : "match_id"
    events ||--o{ event_tags : "event_id"
    matches ||--o{ events : "match_id"
    competitions ||--o{ events : "comp_id"
    seasons ||--o{ events : "season_id"
    teams ||--o{ events : "team_id, opponent_team_id"
    players ||--o{ events : "player_id, pass_recipient_id, ground_duel_opponent_id, shot_goalkeeper_id, aerial_duel_opponent_id, infraction_opponent_id"
    possessions ||--o{ events : "possession_id"
    matches ||--o{ match_lineups : "match_id"
    players ||--o{ match_lineups : "player_id"
    teams ||--o{ match_lineups : "team_id"
    competitions ||--o{ matches : "comp_id"
    seasons ||--o{ matches : "season_id"
    teams ||--o{ matches : "home_team_id, away_team_id, winner_team_id"
    matches ||--o{ possessions : "match_id"
    competitions ||--o{ possessions : "comp_id"
    seasons ||--o{ possessions : "season_id"
    teams ||--o{ possessions : "team_id"
    competitions ||--o{ seasons : "comp_id"
    competitions {
        int64 comp_id PK
        etc plus_8_more_columns
    }
    seasons {
        int64 season_id PK
        int64 comp_id FK
        etc plus_5_more_columns
    }
    teams {
        int64 team_id PK
        etc plus_10_more_columns
    }
    players {
        int64 player_id PK
        etc plus_17_more_columns
    }
    matches {
        int64 match_id PK
        int64 comp_id FK
        int64 season_id FK
        int64 home_team_id FK
        int64 away_team_id FK
        int64 winner_team_id FK
        etc plus_12_more_columns
    }
    match_lineups {
        int64 match_id PK
        int64 player_id PK
        int64 team_id FK
        etc plus_6_more_columns
    }
    events {
        int64 match_id PK
        int64 event_id PK
        int64 comp_id FK
        int64 season_id FK
        int64 team_id FK
        int64 opponent_team_id FK
        int64 player_id FK
        int64 possession_id FK
        int64 pass_recipient_id FK
        int64 ground_duel_opponent_id FK
        int64 shot_goalkeeper_id FK
        int64 aerial_duel_opponent_id FK
        int64 infraction_opponent_id FK
        etc plus_58_more_columns
    }
    event_tags {
        int64 match_id PK
        int64 event_id PK
        text tag PK
        etc plus_0_more_columns
    }
    possessions {
        int64 match_id PK
        int64 possession_id PK
        int64 comp_id FK
        int64 season_id FK
        int64 team_id FK
        etc plus_16_more_columns
    }
```

## Derived tables

```mermaid
erDiagram
    matches ||--o{ chance_events : "match_id"
    chances ||--o{ chance_events : "shot_event_id"
    events ||--o{ chance_events : "event_id"
    matches ||--o{ chances : "match_id"
    events ||--o{ chances : "shot_event_id, root_shot_event_id, last_shot_event_id, origin_event_id"
    possessions ||--o{ chances : "origin_possession_id"
    events ||--o{ event_clusters : "event_id"
    cluster_definitions ||--o{ event_clusters : "cluster_id"
    matches ||--o{ event_phases : "match_id"
    events ||--o{ event_phases : "event_id"
    phases ||--o{ event_phases : "phase_id"
    matches ||--o{ events : "match_id"
    possessions ||--o{ events : "possession_id"
    matches ||--o{ phases : "match_id"
    events ||--o{ phases : "first_event_id, last_event_id"
    matches ||--o{ possessions : "match_id"
    matches {
        int64 match_id PK
        etc plus_17_more_columns
    }
    events {
        int64 match_id PK
        int64 event_id PK
        int64 possession_id FK
        etc plus_68_more_columns
    }
    possessions {
        int64 match_id PK
        int64 possession_id PK
        etc plus_19_more_columns
    }
    phases {
        int64 match_id PK
        int phase_id PK
        int64 first_event_id FK
        int64 last_event_id FK
        etc plus_22_more_columns
    }
    event_phases {
        int64 match_id PK
        int64 event_id PK
        int phase_id FK
        etc plus_9_more_columns
    }
    chances {
        int64 match_id PK
        int64 shot_event_id PK
        int64 root_shot_event_id FK
        int64 last_shot_event_id FK
        int64 origin_event_id FK
        int64 origin_possession_id FK
        etc plus_24_more_columns
    }
    chance_events {
        int64 match_id PK
        int64 shot_event_id PK
        int64 event_id PK
        etc plus_23_more_columns
    }
    event_clusters {
        int64 event_id FK
        int cluster_id FK
        etc plus_1_more_columns
    }
    cluster_definitions {
        etc plus_6_more_columns
    }
```

## Expected outcome models

```mermaid
erDiagram
    matches ||--o{ duel_outcome_probs : "match_id"
    events ||--o{ duel_outcome_probs : "event_id, related_event_id"
    matches ||--o{ events : "match_id"
    matches ||--o{ pass_completion_probs : "match_id"
    events ||--o{ pass_completion_probs : "event_id"
    matches {
        int64 match_id PK
        etc plus_17_more_columns
    }
    events {
        int64 match_id PK
        int64 event_id PK
        etc plus_69_more_columns
    }
    duel_outcome_probs {
        int64 match_id FK
        int64 event_id FK
        int64 related_event_id FK
        etc plus_7_more_columns
    }
    pass_completion_probs {
        int64 match_id FK
        int64 event_id FK
        etc plus_5_more_columns
    }
```

## Phase-of-play stats

```mermaid
erDiagram
    seasons ||--o{ matches : "season_id"
    teams ||--o{ matches : "home_team_id, away_team_id, winner_team_id"
    matches ||--o{ phases : "match_id"
    teams ||--o{ phases : "team_in_possession_id, team_out_id, next_phase_team_id"
    matches ||--o{ player_match_phase_stats : "match_id"
    players ||--o{ player_match_phase_stats : "player_id"
    teams ||--o{ player_match_phase_stats : "team_id"
    seasons ||--o{ player_season_phase_stats : "season_id"
    players ||--o{ player_season_phase_stats : "player_id"
    teams ||--o{ player_season_phase_stats : "team_id"
    matches ||--o{ team_match_phase_stats : "match_id"
    teams ||--o{ team_match_phase_stats : "team_id"
    matches ||--o{ team_match_phase_transitions : "match_id"
    teams ||--o{ team_match_phase_transitions : "team_id"
    seasons ||--o{ team_season_phase_stats : "season_id"
    teams ||--o{ team_season_phase_stats : "team_id"
    matches {
        int64 match_id PK
        int64 season_id FK
        int64 home_team_id FK
        int64 away_team_id FK
        int64 winner_team_id FK
        etc plus_13_more_columns
    }
    seasons {
        int64 season_id PK
        etc plus_6_more_columns
    }
    teams {
        int64 team_id PK
        etc plus_10_more_columns
    }
    players {
        int64 player_id PK
        etc plus_17_more_columns
    }
    phases {
        int64 match_id PK
        int phase_id PK
        int64 team_in_possession_id FK
        int64 team_out_id FK
        int64 next_phase_team_id FK
        etc plus_21_more_columns
    }
    team_match_phase_stats {
        int64 match_id FK
        int64 team_id FK
        etc plus_43_more_columns
    }
    team_match_phase_transitions {
        int64 match_id FK
        int64 team_id FK
        etc plus_4_more_columns
    }
    player_match_phase_stats {
        int64 match_id FK
        int64 player_id FK
        int64 team_id FK
        etc plus_30_more_columns
    }
    team_season_phase_stats {
        int64 season_id FK
        int64 team_id FK
        etc plus_44_more_columns
    }
    player_season_phase_stats {
        int64 season_id FK
        int64 player_id FK
        int64 team_id FK
        etc plus_31_more_columns
    }
```

## VAEP

```mermaid
erDiagram
    matches ||--o{ events : "match_id"
    competitions ||--o{ events : "comp_id"
    seasons ||--o{ events : "season_id"
    teams ||--o{ events : "team_id, opponent_team_id"
    players ||--o{ events : "player_id, pass_recipient_id, ground_duel_opponent_id, shot_goalkeeper_id, aerial_duel_opponent_id, infraction_opponent_id"
    competitions ||--o{ matches : "comp_id"
    seasons ||--o{ matches : "season_id"
    teams ||--o{ matches : "home_team_id, away_team_id, winner_team_id"
    matches ||--o{ player_match_vaep_stats : "match_id"
    players ||--o{ player_match_vaep_stats : "player_id"
    teams ||--o{ player_match_vaep_stats : "team_id"
    seasons ||--o{ player_match_vaep_stats : "season_id"
    competitions ||--o{ player_match_vaep_stats : "comp_id"
    players ||--o{ player_term_vaep_stats : "player_id"
    competitions ||--o{ seasons : "comp_id"
    matches ||--o{ team_match_vaep_stats : "match_id"
    teams ||--o{ team_match_vaep_stats : "team_id, opponent_team_id"
    seasons ||--o{ team_match_vaep_stats : "season_id"
    competitions ||--o{ team_match_vaep_stats : "comp_id"
    teams ||--o{ team_term_vaep_stats : "team_id"
    matches ||--o{ vaep_values : "match_id"
    events ||--o{ vaep_values : "event_id, linked_event_id"
    teams ||--o{ vaep_values : "team_id"
    players ||--o{ vaep_values : "player_id"
    matches {
        int64 match_id PK
        int64 comp_id FK
        int64 season_id FK
        int64 home_team_id FK
        int64 away_team_id FK
        int64 winner_team_id FK
        etc plus_12_more_columns
    }
    events {
        int64 match_id PK
        int64 event_id PK
        int64 comp_id FK
        int64 season_id FK
        int64 team_id FK
        int64 opponent_team_id FK
        int64 player_id FK
        int64 pass_recipient_id FK
        int64 ground_duel_opponent_id FK
        int64 shot_goalkeeper_id FK
        int64 aerial_duel_opponent_id FK
        int64 infraction_opponent_id FK
        etc plus_59_more_columns
    }
    seasons {
        int64 season_id PK
        int64 comp_id FK
        etc plus_5_more_columns
    }
    competitions {
        int64 comp_id PK
        etc plus_8_more_columns
    }
    teams {
        int64 team_id PK
        etc plus_10_more_columns
    }
    players {
        int64 player_id PK
        etc plus_17_more_columns
    }
    vaep_values {
        int64 match_id PK
        int64 event_id PK
        int64 linked_event_id FK
        int64 team_id FK
        int64 player_id FK
        etc plus_18_more_columns
    }
    team_match_vaep_stats {
        int64 match_id FK
        int64 team_id FK
        int64 opponent_team_id FK
        int64 season_id FK
        int64 comp_id FK
        etc plus_328_more_columns
    }
    player_match_vaep_stats {
        int64 match_id FK
        int64 player_id FK
        int64 team_id FK
        int64 season_id FK
        int64 comp_id FK
        etc plus_174_more_columns
    }
    team_term_vaep_stats {
        int64 team_id FK
        etc plus_331_more_columns
    }
    player_term_vaep_stats {
        int64 player_id FK
        etc plus_176_more_columns
    }
```

## Other stats

```mermaid
erDiagram
    competitions ||--o{ matches : "comp_id"
    seasons ||--o{ matches : "season_id"
    teams ||--o{ matches : "home_team_id, away_team_id, winner_team_id"
    matches ||--o{ player_match_stats : "match_id"
    players ||--o{ player_match_stats : "player_id"
    teams ||--o{ player_match_stats : "team_id"
    competitions ||--o{ player_match_stats : "comp_id"
    seasons ||--o{ player_match_stats : "season_id"
    players ||--o{ player_season_stats : "player_id"
    competitions ||--o{ player_season_stats : "comp_id"
    seasons ||--o{ player_season_stats : "season_id"
    players ||--o{ player_term_stats : "player_id"
    competitions ||--o{ seasons : "comp_id"
    matches ||--o{ team_match_stats : "match_id"
    teams ||--o{ team_match_stats : "team_id"
    teams ||--o{ team_season_stats : "team_id"
    competitions ||--o{ team_season_stats : "comp_id"
    seasons ||--o{ team_season_stats : "season_id"
    teams ||--o{ team_term_stats : "team_id"
    matches {
        int64 match_id PK
        int64 comp_id FK
        int64 season_id FK
        int64 home_team_id FK
        int64 away_team_id FK
        int64 winner_team_id FK
        etc plus_12_more_columns
    }
    seasons {
        int64 season_id PK
        int64 comp_id FK
        etc plus_5_more_columns
    }
    competitions {
        int64 comp_id PK
        etc plus_8_more_columns
    }
    teams {
        int64 team_id PK
        etc plus_10_more_columns
    }
    players {
        int64 player_id PK
        etc plus_17_more_columns
    }
    team_match_stats {
        int64 match_id PK
        int64 team_id PK
        etc plus_433_more_columns
    }
    player_match_stats {
        int64 match_id PK
        int64 player_id PK
        int64 team_id FK
        int64 comp_id FK
        int64 season_id FK
        etc plus_391_more_columns
    }
    team_season_stats {
        int64 team_id PK
        int64 comp_id PK
        int64 season_id PK
        etc plus_223_more_columns
    }
    player_season_stats {
        int64 player_id PK
        int64 comp_id PK
        int64 season_id PK
        etc plus_255_more_columns
    }
    team_term_stats {
        int64 team_id PK
        int year PK
        text term PK
        etc plus_521_more_columns
    }
    player_term_stats {
        int64 player_id PK
        int year PK
        text term PK
        etc plus_456_more_columns
    }
```

## Recruiting tables

```mermaid
erDiagram
    seasons ||--o{ matches : "season_id"
    teams ||--o{ matches : "home_team_id, away_team_id, winner_team_id"
    matches ||--o{ player_match_adjusted_stats : "match_id"
    players ||--o{ player_match_adjusted_stats : "player_id"
    teams ||--o{ player_match_adjusted_stats : "team_id"
    matches ||--o{ player_match_stats : "match_id"
    players ||--o{ player_match_stats : "player_id"
    teams ||--o{ player_match_stats : "team_id"
    seasons ||--o{ player_match_stats : "season_id"
    players ||--o{ player_term_gold_stats : "player_id"
    teams ||--o{ player_term_gold_stats : "team_id"
    matches {
        int64 match_id PK
        int64 season_id FK
        int64 home_team_id FK
        int64 away_team_id FK
        int64 winner_team_id FK
        etc plus_13_more_columns
    }
    seasons {
        int64 season_id PK
        etc plus_6_more_columns
    }
    teams {
        int64 team_id PK
        etc plus_10_more_columns
    }
    players {
        int64 player_id PK
        etc plus_17_more_columns
    }
    player_match_stats {
        int64 match_id PK
        int64 player_id PK
        int64 team_id FK
        int64 season_id FK
        etc plus_392_more_columns
    }
    player_match_adjusted_stats {
        int64 match_id FK
        int64 player_id FK
        int64 team_id FK
        etc plus_185_more_columns
    }
    player_term_gold_stats {
        int64 player_id FK
        int64 team_id FK
        etc plus_438_more_columns
    }
```

## All tables

| Layer | Table | Rows (est.) | Columns | Primary key | Written by |
|---|---|---:|---:|---|---|
| Reference | `competitions` | 60 | 9 | `comp_id` | wyscout |
| Reference | `seasons` | 480 | 7 | `season_id` | wyscout |
| Reference | `season_terms` | 480 | 7 | `season_id` | wyscout |
| Reference | `rounds` | 0 | 8 | `round_id` | wyscout |
| Reference | `areas` | 263 | 4 | `area_id` | wyscout |
| Reference | `teams` | 1,171 | 11 | `team_id` | wyscout |
| Reference | `players` | 51,180 | 18 | `player_id` | wyscout |
| Reference | `coaches` | 0 | 10 | `coach_id` | wyscout |
| Reference | `referees` | 6,583 | 9 | `referee_id` | wyscout |
| Reference | `dim_event_types` | 21 | 2 | `type_id` | wyscout |
| Reference | `dim_event_tags` | 65 | 4 | `tag` | wyscout |
| Matches | `matches` | 35,021 | 18 | `match_id` | wyscout |
| Matches | `match_lineups` | 1,066,821 | 9 | `match_id, player_id` | wyscout |
| Matches | `match_formations` | 505,565 | 6 | `match_id, team_id, period, start_sec` | wyscout |
| Matches | `match_coaches` | 59,629 | 3 | `match_id, team_id` | wyscout |
| Matches | `match_referees` | 90,714 | 3 | `match_id, referee_id, role` | wyscout |
| Matches | `team_seasons` | 10,066 | 3 | `team_id, season_id` | wyscout |
| Matches | `player_seasons` | 87,433 | 4 | `player_id, season_id, team_id` | wyscout |
| Events | `events` | 52,311,249 | 71 | `match_id, event_id` | wyscout |
| Events | `event_tags` | 115,579,977 | 3 | `match_id, event_id, tag` | wyscout |
| Events | `possessions` | 7,936,554 | 21 | `match_id, possession_id` | wyscout |
| Derived | `event_phases` | 49,359,084 | 12 | `match_id, event_id` | phases_of_play |
| Derived | `phases` | 13,049,066 | 26 | `match_id, phase_id` | phases_of_play |
| Derived | `chances` | 674,464 | 30 | `match_id, shot_event_id` | chance_origins |
| Derived | `chance_events` | 6,113,381 | 26 | `match_id, shot_event_id, event_id` | chance_origins |
| Derived | `event_clusters` | 25,813,849 | 3 | `none` | event_clustering |
| Derived | `cluster_definitions` | 309 | 6 | `none` | event_clustering |
| Derived | `duel_outcome_probs` | 8,744,101 | 10 | `none` | duel_outcome_prediction |
| Derived | `pass_completion_probs` | 20,039,596 | 7 | `none` | pass_completion_prediction |
| Derived | `vaep_values` | 42,702,620 | 23 | `match_id, event_id` | vaep |
| Stats & ops | `team_match_stats` | 59,972 | 435 | `match_id, team_id` | wyscout |
| Stats & ops | `player_match_stats` | 1,063,403 | 396 | `match_id, player_id` | wyscout |
| Stats & ops | `team_season_stats` | 10,056 | 226 | `team_id, comp_id, season_id` | wyscout |
| Stats & ops | `player_season_stats` | 64,954 | 258 | `player_id, comp_id, season_id` | wyscout |
| Stats & ops | `team_term_stats` | 32,274 | 524 | `team_id, year, term` | wyscout |
| Stats & ops | `player_term_stats` | 323,310 | 459 | `player_id, year, term` | wyscout |
| Stats & ops | `team_match_phase_stats` | 719,218 | 45 | `none` | phases_of_play |
| Stats & ops | `team_match_phase_transitions` | 2,750,846 | 6 | `none` | phases_of_play |
| Stats & ops | `player_match_phase_stats` | 8,100,666 | 33 | `none` | phases_of_play |
| Stats & ops | `team_season_phase_stats` | 104,947 | 46 | `none` | phases_of_play |
| Stats & ops | `player_season_phase_stats` | 1,917,845 | 34 | `none` | phases_of_play |
| Stats & ops | `team_match_vaep_stats` | 52,666 | 333 | `none` | vaep |
| Stats & ops | `player_match_vaep_stats` | 941,139 | 179 | `none` | vaep |
| Stats & ops | `team_term_vaep_stats` | 3,743 | 332 | `none` | vaep |
| Stats & ops | `player_term_vaep_stats` | 92,267 | 177 | `none` | vaep |
| Stats & ops | `player_match_adjusted_stats` | 984,174 | 188 | `none` | gold_stats |
| Stats & ops | `player_term_gold_stats` | 66,668 | 440 | `none` | gold_stats |
| Stats & ops | `stat_formulas` | 809 | 11 | `scope, stat_col` | wyscout |
| Stats & ops | `ingest_log` | 262,018 | 6 | `entity, key` | wyscout |
