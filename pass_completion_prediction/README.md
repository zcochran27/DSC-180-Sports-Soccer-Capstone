# Pass completion prediction (pass risk score)

For every open-play pass the model gives the probability that it is completed (`p_complete`). The **pass risk**
is `1 - p_complete`. Summed per player, these give expected vs actual completions: a player who completes more
than expected is completing passes that usually fail. The setup follows `duel_outcome_prediction/`: LightGBM,
match-grouped early stopping, and 5-fold match-grouped out-of-fold predictions.

## Features
| Group | Features |
|---|---|
| Geometry (user: as-is) | `x`, `y`, `end_x`, `end_y` (Wyscout 0-100, passer's frame), `pass_length`, `pass_angle`, `height` (ground / low / high) |
| Type tags | `cross`, `through_pass`, `smart_pass`, `head_pass`, `hand_pass`, `under_pressure` |
| Phase before the pass | phase of the last event strictly before the pass + who had the ball: `<phase>_own` (passer's team), `<phase>_opp`, `chaotic_none`, `none` |
| Speed of play | `dist_30s`, `dist_ratio_30v60`, `delta_x_30s` (positive = ball moved toward the opponent's goal over the last 30 s) |

All 9 SOP columns are kept in the output table. The phase and SOP code is shared with the duel model
(`duel_outcome_prediction/phase_features.py`, `sop.py`).

## Leak checks
- **Outcome tags left out:** loss, recovery, counterpressing_recovery, assist / second / third assist,
  key_pass, shot_assist, deep_completion, deep_completed_cross and cross_blocked are all set by the result.
- **Direction and distance tags left out (user, after the check below):** Wyscout tags the *intended* pass but
  records the end point where the ball stopped, so on a failed pass the two disagree. With these tags in, test
  AUC went from 0.83 to 0.96. Examples from 180k women's passes:
  - forward 30+ units but not tagged progressive_pass: 2% completed (6,687 passes);
  - backward but tagged progressive_pass: 21% completed;
  - shorter than 20 units but tagged long_pass: 43% completed, against 77% for other passes that short.

  Dropped: progressive_pass, forward / back / lateral_pass, long_pass, short_or_medium_pass,
  pass_to_final_third, pass_to_penalty_area (`config.LEAKY_TAGS`).
- **pass_height 'blocked'** is 0% accurate, so it is the outcome. It is folded into 'high' (as in
  event_clustering).
- **End location (accepted by the user):** a failed pass's recorded end can be where it was cut out, so the end
  geometry carries some of the outcome. It is kept as the user chose.

## Scope
Open-play passes only (`type_primary = 'pass'` with a `pass_accurate` value); restarts are left out.
2021-2025 Fall regular season, tournaments removed, men and women fitted separately. Goalkeepers' passes are kept.
Passes are dropped if they have no position group, no start or end location, an end at (0, 0), or no length,
angle or timestamp (see `results/cache/<gender>_passes.drops.csv`).

## Outputs (`results/<gender>/`, git-ignored; nothing is written to MotherDuck yet)
| File | Contents |
|---|---|
| `pass_expected.parquet` | one row per pass: ids, features, `complete`, `p_complete`, `pass_risk`, `fold` |
| `player_match_pass_xstats.parquet` | `passes`, `completed`, `x_completed`, `completed_above_expected`, `risk_sum`, `mean_pass_risk`, `risky_passes` (risk >= 0.5), `risky_completed`, `x_risky_completed` |
| `player_season_pass_xstats.parquet` | season sums + `completion_pct`, `x_completion_pct`, `completion_pct_above_expected`, `mean_pass_risk`, `risky_pass_share`, `risky_completion_pct`, `x_risky_completion_pct` |
| `evaluation/` | `ablation.csv` (log loss, Brier, AUC; fitted on 30% of the matches), `out_of_fold_scores.csv`, `calibration.csv`, `rates_by_{phase_before,height,group,zone,tag}.csv`, feature importance |
| `models/fold_<k>.txt` | LightGBM boosters (+ `.json`) |

## MotherDuck table `wyscout.pass_completion_probs` (`store.py`)
This is a separate table keyed by `match_id` / `event_id` (user's choice), with columns `p_complete`, `pass_risk`
(= 1 - p_complete), `source`, `gender` and `model_version`.
- `source = 'out_of_fold'`: the 2021-2025 Fall regular cohort.
- `source = 'fold_average'`: every other match with events, scored with the mean of the 5 fold models
  (`scoring.py`). These rows are outside what the model was checked on.

    rows = store.build_rows(con); store.write(con, rows); store.validate(con, rows)

## Results
Full run, 2026-12-02. Women: 8,940,913 passes in 13,202 matches. Men: 6,022,702 passes in 7,710 matches.

**Ablation** (fitted on 30% of the matches, scored on the 20% held-out matches within them):

| Features | Women log loss / AUC | Men log loss / AUC |
|---|---|---|
| base rate | 0.6038 / - | 0.5069 / - |
| geometry | 0.4387 / 0.829 | 0.3507 / 0.856 |
| + type tags | 0.4355 / 0.832 | 0.3472 / 0.859 |
| + phase | 0.4250 / 0.843 | 0.3380 / 0.869 |
| + SOP | 0.4371 / 0.831 | 0.3497 / 0.857 |
| **all** | **0.4196 / 0.848** (4.4% better than geometry) | **0.3331 / 0.874** (5.0% better) |

- **Out-of-fold, all passes:** women log loss 0.4172, AUC 0.849, Brier 0.136; men 0.3304, AUC 0.876, Brier 0.104.
  The largest calibration gap in 20 bins is 0.3 points (women) and 0.4 points (men). Predicted matches observed
  within 0.5 points by phase, tag, height and 3x3 start zone.
- **Importance (gain, women):** height .29, end_y .22, end_x .16, length .10, phase .08, angle .07; everything
  else under .02.
- **Position is not in the model.** Centre backs complete 2.0 points more than expected (men 1.5), centre forwards
  3.1 points fewer (men 3.6), and goalkeepers 2.7 more (men 2.4).
- **Player-season (300+ passes):** women SD of completion % 7.7 points, of completion above expected 3.0;
  men 5.4 / 2.1. Raw and expected completion % correlate at r = .93.
- **Split-half** (odd vs even matches, 150+ passes in each half): women completion % r = .79, above expected .46,
  mean pass risk .85; men .69 / .24 / .79.

## Running
    from pass_completion_prediction import pipeline
    pipeline.run_gender("female", sample_matches=60)   # quick test run
    pipeline.run_gender("female")                      # full; the pass table is cached in results/cache/

or `notebooks/01_pass_completion_model.ipynb`. Tests: `python -m pytest pass_completion_prediction/tests`.

## Files
| File | Role |
|---|---|
| `config.py` | tags, features, LGBM settings (binary, learning rate 0.1), folds |
| `pass_data.py` | SQL, cleaning, label, phase + SOP features, cache |
| `model.py` | `PassCompletionModel`, match-grouped cross-fit |
| `evaluate.py` | ablation, log loss / Brier / AUC, calibration, rate tables |
| `player_stats.py` | pass table, player-match and player-season expected vs actual |
| `pipeline.py` | end-to-end run per gender |
