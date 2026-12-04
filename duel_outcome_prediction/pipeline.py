"""End-to-end run for one gender: data -> ablation -> cross-fit -> evaluation -> parquet outputs.

    from duel_outcome_prediction import pipeline
    pipeline.run_gender("female")                          # full cohort (data cached after the first call)
    pipeline.run_gender("female", sample_matches=60)       # quick test: 60 random matches per season

Outputs in results/<gender>/ (results/<gender>_sample/ for a sample run):
    duel_expected.parquet                one row per duel, features + outcome + out-of-fold probabilities
    player_match_duel_xstats.parquet     per player-match expected vs actual
    player_season_duel_xstats.parquet    per player-season sums + rates
    evaluation/ablation.csv, calibration.csv, rates_by_<col>.csv, feature_importance.csv
    models/fold_<k>.txt (+ .json)        LightGBM boosters of the cross-fit
Nothing is written to MotherDuck here (store.py writes the probabilities after the checks are reviewed).
"""
import time

import pandas as pd

from duel_outcome_prediction import config, duel_data, evaluate, model, player_stats


def output_dir(gender, sample=False):
    return config.RESULTS_DIR / (f"{gender}_sample" if sample else gender)


def run_gender(gender, con=None, sample_matches=None, refresh=False, run_ablation=True, lgbm_params=None,
               n_folds=config.N_FOLDS):
    start = time.time()
    out = output_dir(gender, sample=sample_matches is not None)
    (out / "evaluation").mkdir(parents=True, exist_ok=True)
    duels = duel_data.load_duels(gender, con, refresh=refresh, sample_matches=sample_matches)
    print(f"{gender}: {len(duels):,} duels in {duels.match_id.nunique():,} matches ({time.time() - start:.0f} s)")

    if run_ablation:
        table, models, _ = evaluate.ablation(duels, lgbm_params=lgbm_params)
        table.to_csv(out / "evaluation" / "ablation.csv", index=False)
        pd.concat([m.feature_importance().assign(model=name) for name, m in models.items()]).to_csv(
            out / "evaluation" / "feature_importance_ablation.csv", index=False)

    oof, fold_models = model.cross_fit(duels, n_folds=n_folds, lgbm_params=lgbm_params, model_dir=out / "models")
    probs = oof[model.PROB_COLUMNS].to_numpy()
    codes = model.label_codes(duels)
    pd.DataFrame([evaluate.scores(codes, probs, "all_features_out_of_fold")]).to_csv(
        out / "evaluation" / "out_of_fold_scores.csv", index=False)
    evaluate.calibration(duels, probs).to_csv(out / "evaluation" / "calibration.csv", index=False)
    for name, by in {"phase_before": "phase_before", "att_duel_type": "att_duel_type", "group": "group",
                     "zone": evaluate.zone_3x3(duels).rename("zone")}.items():
        evaluate.rate_table(duels, probs, by).to_csv(out / "evaluation" / f"rates_by_{name}.csv", index=False)
    pd.concat([m.feature_importance().assign(fold=k) for k, m in enumerate(fold_models)]).to_csv(
        out / "evaluation" / "feature_importance.csv", index=False)

    duel_table = player_stats.duel_expected(duels, oof)
    duel_table.to_parquet(out / "duel_expected.parquet", index=False)
    pm = player_stats.player_match(duel_table)
    pm.to_parquet(out / "player_match_duel_xstats.parquet", index=False)
    player_stats.player_season(pm).to_parquet(out / "player_season_duel_xstats.parquet", index=False)
    print(f"{gender}: done in {(time.time() - start) / 60:.1f} min -> {out}")
    return out
