# Player archetypes

Describes each outfield player's style inside their position group with three separate labels: an
**offense**, a **defense** and a **passing** archetype (for example "offense X / defense Y / passing Z").
The archetypes are built from where a player's events happen, using the event clusters from
[`event_clustering/`](../event_clustering/README.md). The labels are added to the recruiting table by
[`gold_stats/`](../gold_stats/README.md) (step 7).

## The method

1. **Rows** (`player_data.py`): one row per player x season x position group. The group is the position the
   player had at the time of each event, so a player who moved from center back to midfield gets two rows. Each
   match's minutes are split across groups by the player's share of events in each group. Archetypes are fit on
   Fall 2021-2025 rows with at least 270 minutes in the group.
2. **Features** (`features.py`, `dimensions.py`):

   | Dimension | Built from |
   |---|---|
   | offense | offensive duels, shots, and aerial duels in the opposition box |
   | defense | defensive duels and all other aerial duels |
   | passing | pass volume per 90 and the shares of the 12 pass zone x shape clusters |

   Each dimension has per-90 volume columns (1/5 of the weight) and the share of the player's events in each
   cluster (4/5). Event types are weighted by how much they matter for the position group
   (`features.POSITION_WEIGHTS`). The shot and aerial cluster shares get 1/4 of their weight so their few
   columns do not outweigh the 16 duel zones. A player with fewer than 5 events of a type gets the group mean
   for that type's shares. Every column is z-scored within gender x group.
3. **Clustering** (`archetypes.py`): K-means per gender x group x dimension, K = 2-8. The suggested K is the smallest K at or
   past the inertia elbow whose stability (mean adjusted Rand index between fits on two random 80% subsamples)
   is at least 0.8.
   `dimensions.CHOSEN_DIM_K` lowers K in two cases where the suggestion left very small archetypes.
4. **Labels for other rows** (`assign.py`): rows under 270 minutes and 2026 seasons get the nearest fitted
   centre, so no model is refit.
5. **Names** (`naming.py`, `viewer.py`): draft names come from each archetype's volume and its most
   over-used zone. They are edited by hand in `archetype_names.csv`. `cluster_dictionary.py` holds the
   plain-words definition of every event cluster.

## Setup

Follow the setup in the [root README](../README.md). `wyscout.event_clusters` and `wyscout.cluster_definitions`
must already be written by `event_clustering/` (`clusters.ipynb`).

## How to run

Open the notebooks in `notebooks/` and run them in order. They read parquet caches in `results/` (not in git);
the first run queries MotherDuck (read-only) to build them.

| Notebook | What it does |
|---|---|
| `player_data` | Builds the rows and minutes per group; `REFRESH = True` queries MotherDuck again |
| `cluster_dictionary` | Shows every event cluster with sample events and its definition |
| `archetypes_by_dimension` | K sweeps, the three fitted dimensions, what each archetype is, pitch maps, example players |

`gold_stats/notebooks/03_archetypes.ipynb` labels every gold row, drafts the names and writes the result.

Tests: `python -m pytest player_archetypes/tests`. `test_dimension_aerial_split_adds_up` needs a MotherDuck
connection.

## What goes into MotherDuck

Nothing from this folder; it reads `wyscout.event_clusters`, `cluster_definitions`, `events`, `matches`,
`season_terms`, `competitions`, `player_match_stats` and `players`. `gold_stats/` writes the archetype columns of `wyscout.player_term_gold_stats` and
`wyscout.player_archetype_definitions` (not written yet).

## Results

- 21,688,229 clustered events; 28,515 women's and 17,985 men's rows with at least 270 minutes in the group
  (12-46% of all rows, depending on the group).
- Number of archetypes per dimension (women / men):

  | Group | Offense | Defense | Passing |
  |---|---|---|---|
  | Outside Backs | 3 / 3 | 3 / 4 | 5 / 5 |
  | Center Backs | 3 / 4 | 4 / 4 | 4 / 5 |
  | Central Midfielders | 4 / 4 | 4 / 5 | 4 / 4 |
  | Attacking Midfielders | 4 / 5 | 4 / 4 | 6 / 4 |
  | Wingers | 6 / 4 | 4 / 4 | 4 / 4 |
  | Center Forwards | 4 / 5 | 3 / 4 | 5 / 5 |

Goalkeepers have no archetypes.

## Files

| File | Role |
|---|---|
| `player_data.py` | Rows, minutes per group, MotherDuck queries and caches |
| `features.py` | Position weights and the cluster-share / volume features |
| `dimensions.py` | Offense / defense / passing features, weighting, K per dimension, fitting |
| `archetypes.py` | K-means sweeps (elbow, stability) and fitting |
| `assign.py` | Labels for every row from the fitted centres |
| `cluster_dictionary.py` | Plain-words definitions of the event clusters and pass styles |
| `naming.py`, `viewer.py`, `archetype_names.csv` | Draft names, the HTML naming viewer, the edited names |
| `plots.py` | Pitch maps and cluster pictures |
