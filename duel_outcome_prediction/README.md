# Duel outcome prediction: expected recover / stop / beat for ground duels

For every ground duel the model gives the probability that the defender **recovers** the ball, **stops** the
attacker, or is **beaten**. Summed per player, these give expected vs actual duel outcomes (like xG vs goals),
from both the defender's and the attacker's side. The baselines are the training outcome rates and a
location-only model.

## Model

A 3-class LightGBM with the same classes, label rule, settings and y-mirror augmentation as
`event_clustering/duel_clustering/duel_zones.py` (so a duel and its mirror image get the same probabilities),
plus the phase of play, speed of play and duel type:

    P(beat), P(recovered), P(stopped) = LGBM(x, y, phase_before, dist_30s, dist_ratio_30v60, delta_x_30s,
                                             att_duel_type)

| Feature | Meaning |
|---|---|
| `x`, `y` | duel location, defender's frame, 120 x 80 (own goal at x = 0) |
| `phase_before` | phase of the last event before the duel + who had the ball: `<phase>_att` (attacker's team), `<phase>_def`, `chaotic_none`, `none` |
| `dist_30s` | ball path length over the last 30 s (metres): volume |
| `dist_ratio_30v60` | dist_30s / dist_60s: tempo acceleration |
| `delta_x_30s` | ball x-progress over the last 30 s from the defending team's view (negative = opponent pushing toward the defender's goal): direction |
| `att_duel_type` | the attacker's row: `offensive_duel`, `dribble` (`none` if no attacker row). Without it, dribbles are predicted to beat the defender 36.5% of the time against 52.5% observed (women), so dribblers look like over-performers just for choosing to dribble |

- **Phase before, not at, the duel.** phases_of_play labels a defender who wins the ball as side `in`, so the
  duel row's own phase leaks the result (defensive-duel recovery is 88% in transition/in and 4% in
  transition/out). The feature uses the last event strictly before the duel's timestamp.
- **Speed of play.** The 30 s / 60 s windows hold only events in the same match and period, strictly before the
  duel, in one fixed frame in metres (105 x 68). All 9 speed-of-play columns are kept in the duel table; the
  model uses the 3 picked by PCA, one per component.
- **Label (one source for both players).** The defender's row: recovered beats stopped, and neither is beat. The
  attacker's own flags mostly agree; the main exception is about 520k pairs where the defender says "stopped"
  and the attacker says "lost possession" (a loose ball or the ball going out).
- **Out-of-fold.** 5 folds grouped by match. Every duel's probabilities come from a model that never saw its
  match. Early stopping uses a separate 10% of the training matches.

## Scope

Fall 2021-2025 regular season, tournaments removed (`match_filter`), men and women fitted separately. Defenders
who are goalkeepers or have an unknown position are dropped (`event_clustering.event_data.clean_events`). A
defensive duel is joined to its attacker row (an offensive duel or a dribble) via `ground_duel_related_duel_id`.

## Setup

Follow the setup in the [root README](../README.md). Needs `wyscout.events` and the phase-of-play tables
(`phases_of_play/`) in MotherDuck.

## How to run

Run `notebooks/01_duel_outcome_model.ipynb` with `RUN_FITS = True`, or:

    from duel_outcome_prediction import pipeline
    pipeline.run_gender("female", sample_matches=60)   # quick test run
    pipeline.run_gender("female")                      # full; the duel + feature table is cached in results/cache/

Outputs go to `results/<gender>/` (not in git):

| File | Contents |
|---|---|
| `duel_expected.parquet` | one row per duel: ids, features, all speed-of-play columns, `outcome`, `p_beat`, `p_recovered`, `p_stopped`, `fold` |
| `player_match_duel_xstats.parquet`, `player_season_duel_xstats.parquet` | defender side (recovered / stopped / beaten), attacker side (beat / dispossessed / stopped), actual, expected and above expected, also split by dribble / offensive duel |
| `evaluation/` | `ablation.csv`, `out_of_fold_scores.csv`, `calibration.csv`, `rates_by_{phase_before,zone,group,att_duel_type}.csv`, feature importance |
| `models/fold_<k>.txt` | LightGBM boosters (+ `.json`) |

Then write the probabilities to MotherDuck:

    rows = store.build_rows(con); store.write(con, rows); store.validate(con, rows)

`scoring.check_against_oof(gender)` confirms that the saved fold models reproduce the stored out-of-fold values.
Tests: `python -m pytest duel_outcome_prediction/tests`.

## What goes into MotherDuck

`wyscout.duel_outcome_probs` (8,744,101 rows), keyed by `match_id, event_id`. One row per ground-duel event: the
defender's `defensive_duel` row and the attacker's `offensive_duel` / `dribble` row get the same `p_beat`,
`p_recovered` and `p_stopped`, with `duel_role` and `related_event_id` (the other row of the same duel).

- `source = 'out_of_fold'`: the Fall 2021-2025 regular-season cohort (the evaluated predictions).
- `source = 'fold_average'`: every other match with events (Fall 2026, tournaments), scored with the mean of the
  5 fold models (`scoring.py`). These rows are outside what the model was checked on, so filter on `source`
  when that matters.
- Not scored: duels whose defender is a goalkeeper or has no position, or that have no location or timestamp.

`expected_outcome_stats/` turns these probabilities into stat columns on the match and term stat tables.

## Results

Women: 2,161,915 duels in 13,202 matches. Men: 1,142,520 duels in 7,710 matches.

**Held-out matches** (log loss on the 20% held-out matches; lower is better):

| Features | Women | Men |
|---|---|---|
| base rates | 1.0682 | 1.0672 |
| x, y only | 1.0588 | 1.0576 |
| **full model** | **0.9675** (8.6% better than x, y) | **0.9816** (7.2% better) |

- Out-of-fold log loss: 0.9691 (women), 0.9816 (men). The largest calibration gap in any decile of any outcome is
  0.4 points. Predicted rates match observed within 0.1 points by phase and duel type, and within 0.9 points by
  3x3 zone.
- Importance (share of gain): women: duel type .38, phase .35, x .17, y .05, speed of play .05; men: phase .37,
  duel type .29, x .22, y .06, speed of play .06.
- Phase effect: women's defenders recover the ball 40% of the time when their own team had it just before the
  duel (`build_up_def`), against 14% after the attacker's transition (`transition_att`).
- Position is not in the model: center backs are beaten 30% of the time against 33% expected; center forwards
  defending are beaten 37% against 33%.
- Split-half (odd vs even matches of a player-season, 50+ duels in each half, women): recovered rate r = .23 raw
  vs .20 above expected; beaten .29 vs .18; attacker beat .41 vs .24. Part of the raw stability is the situations
  a player is put in (position, phase, duel type), which the expected rate removes.

## Files

| File | Role |
|---|---|
| `config.py` | years, windows, features, LightGBM settings, folds |
| `duel_data.py` | SQL for duel pairs + events, cleaning, label, cache |
| `sop.py` | speed-of-play features |
| `phase_features.py` | phase before the duel |
| `model.py` | `DuelOutcomeModel`, match-grouped cross-fit |
| `evaluate.py` | baselines vs the full model, log loss / Brier, calibration, rate tables |
| `player_stats.py` | duel table, player-match and player-season expected vs actual |
| `pipeline.py` | end-to-end run per gender |
| `scoring.py`, `store.py` | fold-average scoring of the other matches, the MotherDuck table |
