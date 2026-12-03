# Duel outcome prediction: expected recover / stop / beat for ground duels

For every ground duel the model gives the probability that the defender **recovers** the ball, **stops** the
attacker, or is **beaten**. Summed per player, these give expected vs actual duel outcomes (like xG vs goals),
from both the defender's and the attacker's side.

## Model
It is the same 3-class LightGBM as `event_clustering/duel_clustering/duel_zones.py`. It uses the same classes,
the same label rule, the same LGBM settings and the same y-mirror augmentation, so a duel and its mirror image get
the same probabilities. The new parts are the phase of play and the speed-of-play features:

    P(beat), P(recovered), P(stopped) = LGBM(x, y, phase_before, dist_30s, dist_ratio_30v60, delta_x_30s,
                                             att_duel_type)

| Feature | Meaning |
|---|---|
| `x`, `y` | duel location, defender's frame, 120 x 80 (own goal at x = 0) |
| `phase_before` | phase of the last event before the duel + who had the ball: `<phase>_att` (attacker's team), `<phase>_def`, `chaotic_none`, `none` |
| `dist_30s` | ball path length over the last 30 s (metres): volume |
| `dist_ratio_30v60` | dist_30s / dist_60s: tempo acceleration |
| `delta_x_30s` | ball x-progress over the last 30 s from the defending team's view (negative = opponent pushing toward the defender's goal): direction |
| `att_duel_type` | the attacker's row: `offensive_duel`, `dribble` (`none` if no attacker row). Added after the first run: without it, dribbles were predicted to beat the defender 36.5% of the time against 52.5% observed (women), so dribblers looked like over-performers just for choosing to dribble |

- **Phase before, not at, the duel.** phases_of_play labels a defender who wins the ball as side `in`, so the duel
  row's own phase leaks the result. For defensive duels, the recovery rate is 88% in transition/in and 4% in
  transition/out. The feature therefore uses the last event strictly before the duel's timestamp, and both duel
  rows share that timestamp.
- **Speed of play.** The 30 s / 60 s windows contain only events in the same match and period, strictly before the
  duel. Locations are put in one fixed frame and converted to metres (105 x 68). All 9 SOP features are kept in
  the duel table (`n_events_*`, `dist_*`, `delta_x_*`, ratios, diff). The model uses the 3 picked by PCA, one per
  component.
- **Label (one source for both players).** The label is the defender's row: recovered beats stopped, and neither
  is beat. The attacker's own flags agree for most pairs. The main exception is about 520k pairs where the defender
  says "stopped" and the attacker says "lost possession" (a loose ball or the ball going out); there are about
  120k other mismatches. Using one source keeps both sides consistent.
- **Out-of-fold.** 5 folds grouped by match. Every duel's probabilities come from a model that never saw its match.
  Early stopping uses a separate 10% of the training matches.

## Scope
2021-2025 Fall regular season, tournaments removed (`match_filter`), men and women fitted separately. Defenders
who are goalkeepers or have an unknown position are dropped (`event_clustering.event_data.clean_events`). A
defensive duel is joined to its attacker row (an offensive duel or a dribble) via `ground_duel_related_duel_id`.

## Outputs (`results/<gender>/`, git-ignored; nothing is written to MotherDuck yet)
| File | Contents |
|---|---|
| `duel_expected.parquet` | one row per duel: ids, features, all SOP columns, `outcome`, `p_beat`, `p_recovered`, `p_stopped`, `fold` |
| `player_match_duel_xstats.parquet` | defender side `def_duels`, `recovered`/`stopped`/`beaten`, `x_*`, `*_above_expected`; attacker side `att_duels`, `beat`/`dispossessed`/`att_stopped`, `x_*`, `*_above_expected`; the same split by `dribble_*` / `offduel_*` |
| `player_season_duel_xstats.parquet` | season sums + `*_rate`, `x_*_rate`, `*_rate_above_expected` |
| `evaluation/` | `ablation.csv`, `out_of_fold_scores.csv`, `calibration.csv`, `rates_by_{phase_before,zone,group,att_duel_type}.csv`, feature importance |
| `models/fold_<k>.txt` | LightGBM boosters (+ `.json` metadata) |

## MotherDuck table `wyscout.duel_outcome_probs` (`store.py`)
This is a separate table keyed by `match_id` / `event_id` (user's choice), not columns on `wyscout.events`, so an
events reload cannot wipe it. There is one row per ground-duel event row: the defender's `defensive_duel` row and
the attacker's `offensive_duel` / `dribble` row each get the same `p_beat`, `p_recovered` and `p_stopped`, with
`duel_role` and `related_event_id` (the other row of the same duel).

- `source = 'out_of_fold'`: 2021-2025 Fall regular cohort (the evaluated predictions).
- `source = 'fold_average'`: every other match with events (Fall 2026 and tournaments; user: "cohort + score the
  rest"), scored with the mean of the 5 fold models (`scoring.py`). Rows for pre-2021 and Spring matches were
  deleted with that data on 2026-12-03. These rows are outside what the
  model was trained and checked on. A first batch of older men's matches showed recovery at 16% observed against
  22% predicted, so filter on `source` when that matters.
- Not scored: duels whose defender is a goalkeeper or has no position, or that have no location or timestamp.

    rows = store.build_rows(con); store.write(con, rows); store.validate(con, rows)

`scoring.check_against_oof(gender)` confirms that the saved fold models reproduce the stored out-of-fold values
exactly.

## Results
Full run, 2026-12-02. Women: 2,161,915 duels in 13,202 matches. Men: 1,142,520 duels in 7,710 matches.

**Ablation** (log loss on the 20% held-out matches; lower is better):

| Features | Women | Men |
|---|---|---|
| base rates | 1.0682 | 1.0672 |
| x, y (= duel_zones) | 1.0588 | 1.0576 |
| x, y + phase | 1.0123 | 1.0173 |
| x, y + SOP | 1.0566 | 1.0563 |
| x, y + phase + SOP (first run) | 1.0088 | 1.0151 |
| **all (+ duel type)** | **0.9675** (8.6% better than x, y) | **0.9816** (7.2% better) |

- Out-of-fold log loss: 0.9691 (women), 0.9816 (men). The largest calibration gap in any decile of any outcome
  is 0.4 points. Predicted rates match observed within 0.1 points by phase and duel type, and within 0.9 points
  by 3x3 zone.
- Importance (share of gain): women: duel type .38, phase .35, x .17, y .05, SOP .05; men: phase .37,
  duel type .29, x .22, y .06, SOP .06.
- Phase effect, e.g. women's defenders recover the ball 40% of the time when their own team had it just before
  the duel (`build_up_def`), against 14% after the attacker's transition (`transition_att`).
- Position groups still differ from expected (the model has no position): centre backs are beaten 30% of the
  time against 33% expected; centre forwards defending are beaten 37% against 33%.
- Player-season spread (100+ duels): SD of `*_rate_above_expected` about 0.05 for recovered and beaten, and
  0.057 for the attacker's beat rate.
- Split-half (odd vs even matches of a player-season, 50+ duels in each half, women): recovered rate r = .23
  raw vs .20 above expected; beaten .29 vs .18; attacker beat .41 vs .24. Part of the raw stability is the
  situations a player is put in (position, phase, duel type), which the expected rate removes.

## Running
    from duel_outcome_prediction import pipeline
    pipeline.run_gender("female", sample_matches=60)   # quick test run
    pipeline.run_gender("female")                      # full; the duel + feature table is cached in results/cache/

or `notebooks/01_duel_outcome_model.ipynb` (`RUN_FITS = True`). Tests: `python -m pytest duel_outcome_prediction/tests`.

## Files
| File | Role |
|---|---|
| `config.py` | years, windows, features, LGBM settings, folds |
| `duel_data.py` | SQL for duel pairs + events, cleaning, label, cache |
| `sop.py` | speed-of-play features |
| `phase_features.py` | phase before the duel |
| `model.py` | `DuelOutcomeModel`, match-grouped cross-fit |
| `evaluate.py` | ablation, log loss / Brier, calibration, rate tables |
| `player_stats.py` | duel table, player-match and player-season expected vs actual |
| `pipeline.py` | end-to-end run per gender |
