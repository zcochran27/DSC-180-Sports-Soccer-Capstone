"""End-to-end run for one gender: data -> ablation -> cross-fit -> evaluation -> parquet outputs.

    from pass_completion_prediction import pipeline
    pipeline.run_gender("female", sample_matches=60)       # quick test: 60 random matches per season
    pipeline.run_gender("female")                          # full cohort (pass table cached after the first call)

Outputs in results/<gender>/ (results/<gender>_sample/ for a sample run):
    pass_expected.parquet                one row per pass: features, complete, p_complete, pass_risk, fold
    player_match_pass_xstats.parquet     per player-match expected vs actual
    player_season_pass_xstats.parquet    per player-season sums + rates
    evaluation/ablation.csv, out_of_fold_scores.csv, calibration.csv, rates_by_<col>.csv, rates_by_tag.csv,
               feature_importance.csv
    models/fold_<k>.txt (+ .json)
Nothing is written to MotherDuck here (store.py writes the probabilities after the checks are reviewed).
"""
import time

import pandas as pd

from pass_completion_prediction import config, evaluate, model, pass_data, player_stats


def output_dir(gender, sample=False):
    return config.RESULTS_DIR / (f"{gender}_sample" if sample else gender)


def run_gender(gender, con=None, sample_matches=None, refresh=False, run_ablation=True, lgbm_params=None,
               n_folds=config.N_FOLDS):
    start = time.time()
    out = output_dir(gender, sample=sample_matches is not None)
    (out / "evaluation").mkdir(parents=True, exist_ok=True)
    passes = pass_data.load_passes(gender, con, refresh=refresh, sample_matches=sample_matches)
    print(f"{gender}: {len(passes):,} passes in {passes.match_id.nunique():,} matches ({time.time() - start:.0f} s)")

    if run_ablation:
        share = 1.0 if sample_matches is not None else config.ABLATION_MATCH_SHARE
        table, models = evaluate.ablation(passes, match_share=share, lgbm_params=lgbm_params)
        table.to_csv(out / "evaluation" / "ablation.csv", index=False)
        pd.concat([m.feature_importance().assign(model=name) for name, m in models.items()]).to_csv(
            out / "evaluation" / "feature_importance_ablation.csv", index=False)

    oof, fold_models = model.cross_fit(passes, n_folds=n_folds, lgbm_params=lgbm_params, model_dir=out / "models")
    p = oof["p_complete"].to_numpy()
    pd.DataFrame([evaluate.scores(passes["complete"], p, "all_features_out_of_fold")]).to_csv(
        out / "evaluation" / "out_of_fold_scores.csv", index=False)
    evaluate.calibration(passes, p).to_csv(out / "evaluation" / "calibration.csv", index=False)
    for name, by in {"phase_before": "phase_before", "height": "height", "group": "group",
                     "zone": evaluate.zone_3x3(passes)}.items():
        evaluate.rate_table(passes, p, by).to_csv(out / "evaluation" / f"rates_by_{name}.csv", index=False)
    evaluate.tag_table(passes, p).to_csv(out / "evaluation" / "rates_by_tag.csv", index=False)
    pd.concat([m.feature_importance().assign(fold=k) for k, m in enumerate(fold_models)]).to_csv(
        out / "evaluation" / "feature_importance.csv", index=False)

    pass_table = player_stats.pass_expected(passes, oof, tags=config.TAGS)
    pass_table.to_parquet(out / "pass_expected.parquet", index=False)
    pm = player_stats.player_match(pass_table)
    pm.to_parquet(out / "player_match_pass_xstats.parquet", index=False)
    player_stats.player_season(pm).to_parquet(out / "player_season_pass_xstats.parquet", index=False)
    print(f"{gender}: done in {(time.time() - start) / 60:.1f} min -> {out}")
    return out
