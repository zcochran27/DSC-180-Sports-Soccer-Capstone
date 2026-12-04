# Event clustering

Groups every player's shots, aerial duels, open-play passes and ground duels into event types, separately within
each outfield position group (Outside Backs, Center Backs, Wingers, Center Forwards, Attacking Midfielders,
Central Midfielders). The cluster shares of a player-season are the input to `player_archetypes/`.

## Method

| Event | Method | Clusters per position group |
|---|---|---|
| Shots | K-means on start location, K from `runs.CHOSEN_K` | 2-5 |
| Aerial duels | K-means on location, K from `runs.CHOSEN_K` | 3-4 |
| Passes | nested: start zones (K = 4 or 5, picked by stability + silhouette), then 3 shapes per zone on direction, length and height (`pass_zones.py`) | zones x 3 shapes (4 x 3 = 12 for every group) |
| Defensive / offensive duels | 16 saved duel zones (`duel_clustering/zone_meta.json`); offensive duels flipped into the defender's frame | 16 |

- **One model for women and men** (`shared_models.py`). Each model is fit on 20,000 events, 10,000 per gender,
  so both count the same; women's and men's events are then labelled with the same clusters. Cluster numbers are
  sorted by size (0 = biggest).
- **K for shots and aerial duels** was picked from K-means sweeps over K = 2-6 (inertia elbow, silhouette,
  stability between models fit on disjoint samples; `k_selection.py`) and pitch plots of the clusters.
- **Side handling** (`side_handling.py`): right-sided outside backs and wingers are mirrored so clusters describe
  play along a flank, not left vs right. Central groups are fit on every event plus its mirror image, so their
  clusters are left-right symmetric. When events are labelled, right-sided central positions (RCB, RCMF, RDMF,
  RAMF, ...) are mirrored too.
- **Duel zones** were built once from an outcome model (a 3-class LightGBM on location, then K-means on location
  and outcome probabilities, split left / right; `duel_clustering/duel_zones.py` records how) and are saved as
  fixed polygons, so they do not change between runs.

## Scope

Fall 2021-2025 regular season (the models are fit on these), tournaments removed (`match_filter`), goalkeepers and
unknown positions dropped. The position is the raw label on each event. Passes: `type_primary = 'pass'` with a
valid end location. Duels: ground duels by `ground_duel_duel_type`. Fall 2026 events are labelled with the same
models without a refit.

## Setup

Follow the setup in the [root README](../README.md). Needs `wyscout.events` and `wyscout.matches` in MotherDuck.
The events are cached as parquet in `results/events/` (not in git) the first time they are used.

## How to run

1. `notebooks/event_data.ipynb`: builds the event caches (`RUN_LOAD = True` rebuilds them) and shows rows kept
   and dropped, heatmaps, and the side handling.
2. `notebooks/clusters.ipynb`: fits the pooled models, plots every group's clusters for women and men, and with
   `RUN_EXPORT = True` writes both tables to MotherDuck (`export_clusters.write_to_database`).
3. The Fall 2026 labels are appended by `gold_stats/notebooks/03_archetypes.ipynb`
   (`export_clusters.append_to_database`). `write_to_database` replaces the whole table, so run the append again
   after a full export.

Tests: `python -m pytest event_clustering/tests`.

## What goes into MotherDuck

| Table | Key | What |
|---|---|---|
| `wyscout.event_clusters` | `event_id` | `event_type`, `cluster_id`; one row per qualifying event (mirrored copies are never written) |
| `wyscout.cluster_definitions` | `cluster_id` | `event_type`, `position_group`, `cluster_number`; for passes also `pass_zone`, `pass_shape` (`cluster_number` = zone x 3 + shape) |

`cluster_id` runs 1..N in a fixed order (event type, position group, cluster number). It depends on the chosen K
and the fitted models (fixed seeds), so re-export after changing a K.

## Results

309 clusters, 25,813,849 labelled events (Fall 2021-2026):

| Event | Events | Clusters (all groups) |
|---|---|---|
| Passes | 16,937,045 | 72 |
| Defensive duels | 3,874,490 | 96 |
| Offensive duels | 2,611,990 | 96 |
| Aerial duels | 1,795,354 | 22 |
| Shots | 594,970 | 23 |

Silhouette of each pooled model on its sample (passes: of the start zones):

| Group | Shots (K) | Aerial duels (K) | Pass zones |
|---|---|---|---|
| Outside Backs | 0.40 (4) | 0.50 (3) | 0.43 |
| Center Backs | 0.50 (2) | 0.49 (4) | 0.41 |
| Wingers | 0.39 (4) | 0.45 (3) | 0.37 |
| Center Forwards | 0.35 (5) | 0.43 (4) | 0.40 |
| Attacking Midfielders | 0.35 (5) | 0.42 (4) | 0.43 |
| Central Midfielders | 0.38 (3) | 0.42 (4) | 0.40 |

## Files

| File | Role |
|---|---|
| `event_data.py` | SQL, cleaning, position groups, parquet cache |
| `features.py` | z-scored, weighted feature matrices |
| `side_handling.py` | mirroring for fitting and for labelling |
| `runs.py` | settings (`CHOSEN_K`, sample size) and data preparation per gender x group x event type |
| `methods.py`, `k_selection.py` | K-means; K sweep scores (inertia, silhouette, stability) |
| `pass_zones.py` | nested zones x shapes pass clustering |
| `shared_models.py` | pooled women + men models |
| `export_clusters.py` | labels every event, writes / appends the two tables |
| `plots.py` | pitch plots |
| `duel_clustering/` | duel loading (`duel_data.py`), labelling with the saved zones (`duel_runs.py`, `reading_zone_meta.py`, `zone_meta.json`), how the zones were built (`duel_zones.py`) |
