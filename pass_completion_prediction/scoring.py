"""Score passes outside the cohort with the average of the saved fold models (same approach as
duel_outcome_prediction/scoring.py).

    rest = scoring.score_rest("female", con)       # one row per open-play pass outside the cohort
    scoring.check_against_oof("female")            # loaded boosters reproduce the stored out-of-fold values
"""
import numpy as np
import pandas as pd

from duel_outcome_prediction import duel_data
from duel_outcome_prediction.scoring import _connect, build_with_retry, load_fold_models, predict_average
from pass_completion_prediction import config, pass_data, pipeline
from pass_completion_prediction.model import PassCompletionModel

BATCH_MATCHES = 300


def fold_models(gender):
    return load_fold_models(gender, PassCompletionModel, pipeline.output_dir(gender) / "models")


def check_against_oof(gender, n=20000, seed=config.SEED):
    passes = pass_data.load_passes(gender)
    table = pd.read_parquet(pipeline.output_dir(gender) / "pass_expected.parquet", columns=["fold", "p_complete"])
    sample = np.random.default_rng(seed).choice(len(passes), size=min(n, len(passes)), replace=False)
    worst = 0.0
    for k, model in enumerate(fold_models(gender)):
        rows = sample[table["fold"].to_numpy()[sample] == k]
        p = model.predict_proba(passes.iloc[rows])
        worst = max(worst, float(np.abs(p - table["p_complete"].to_numpy()[rows]).max()))
    return worst


def score_rest(gender, con=None, batch_matches=BATCH_MATCHES):
    con = con or _connect()
    match_ids = con.execute(duel_data.rest_matches_sql(gender)).df()["match_id"].to_numpy()
    models = fold_models(gender)
    parts = []
    for start in range(0, len(match_ids), batch_matches):
        batch = match_ids[start:start + batch_matches]
        (passes, _), con = build_with_retry(lambda c, ids: pass_data.build_year(c, gender, None, ids), con, batch)
        if not len(passes):
            continue
        for col, levels in config.CATEGORICAL.items():
            passes[col] = pd.Categorical(passes[col].astype(object), categories=levels)
        part = passes[["match_id", "event_id", "complete"]].copy()
        part["p_complete"] = predict_average(models, passes)
        parts.append(part)
        print(f"{gender} rest: matches {start + len(batch):,}/{len(match_ids):,}, {len(passes):,} passes")
    return pd.concat(parts, ignore_index=True)
