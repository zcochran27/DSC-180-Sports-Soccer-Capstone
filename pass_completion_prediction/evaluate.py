"""How good is the pass completion probability?

- ablation: one match-grouped train / test split on a random share of the matches; each feature set in
  config.FEATURE_SETS is scored by log loss, Brier score and AUC on the test matches, next to the base rate.
- calibration: predicted vs observed completion in bins of p_complete.
- rate_table: predicted vs observed completion by a grouping column.
"""
import numpy as np
import pandas as pd

from duel_outcome_prediction.model import split_matches
from pass_completion_prediction import config
from pass_completion_prediction.model import PassCompletionModel


def scores(y, p, name):
    from sklearn.metrics import roc_auc_score

    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-15, 1 - 1e-15)
    ll = float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
    auc = float(roc_auc_score(y, p)) if 0 < y.mean() < 1 and np.ptp(p) > 0 else np.nan
    return {"model": name, "n_test": len(y), "log_loss": ll, "brier": float(((p - y) ** 2).mean()), "auc": auc}


def ablation(passes, feature_sets=None, match_share=config.ABLATION_MATCH_SHARE, test_share=config.TEST_SHARE,
             seed=config.SEED, lgbm_params=None):
    feature_sets = feature_sets or config.FEATURE_SETS
    if match_share < 1:
        passes = passes.loc[split_matches(passes, match_share, seed=seed + 200)]
    test = split_matches(passes, test_share, seed=seed + 100)
    train, held = passes.loc[~test], passes.loc[test]
    y = held["complete"].to_numpy()
    rows = [scores(y, np.full(len(held), train["complete"].mean()), "base_rate")]
    models = {}
    for name, features in feature_sets.items():
        model = PassCompletionModel(features, lgbm_params, seed=seed).fit(train)
        rows.append(dict(scores(y, model.predict_proba(held), name), trees=model.best_iteration_,
                         features=", ".join(features)))
        models[name] = model
        print(f"  {name}: log loss {rows[-1]['log_loss']:.4f}, AUC {rows[-1]['auc']:.4f}")
    table = pd.DataFrame(rows)
    table["n_train"] = len(train)
    for ref in ("base_rate", "geometry"):
        value = table.loc[table.model.eq(ref), "log_loss"].iloc[0]
        table[f"log_loss_gain_vs_{ref}_pct"] = 100 * (value - table["log_loss"]) / value
    return table, models


def calibration(passes, p, n_bins=20):
    frame = pd.DataFrame({"pred": np.asarray(p), "obs": passes["complete"].to_numpy(float)})
    frame["bin"] = pd.qcut(frame["pred"], n_bins, labels=False, duplicates="drop")
    return frame.groupby("bin").agg(n=("obs", "size"), predicted=("pred", "mean"), observed=("obs", "mean")).reset_index()


def zone_3x3(passes):
    """Start zone in the passer's frame (Wyscout 0-100): own / middle / final third x left / centre / right."""
    third = pd.cut(passes["x"], [-np.inf, 100 / 3, 200 / 3, np.inf], labels=["own_third", "mid_third", "final_third"])
    channel = pd.cut(passes["y"], [-np.inf, 100 / 3, 200 / 3, np.inf], labels=["left", "centre", "right"])
    return (third.astype(str) + "_" + channel.astype(str)).rename("zone")


def rate_table(passes, p, by):
    key = passes[by] if isinstance(by, str) else by
    name = by if isinstance(by, str) else (by.name or "group")
    frame = pd.DataFrame({name: np.asarray(key), "observed": passes["complete"].to_numpy(float),
                          "predicted": np.asarray(p)})
    table = frame.groupby(name, observed=True).agg(n=("observed", "size"), observed=("observed", "mean"),
                                                   predicted=("predicted", "mean"))
    return table.reset_index().sort_values("n", ascending=False)


def tag_table(passes, p):
    """Observed vs predicted completion for passes carrying each tag."""
    rows = []
    for tag in config.TAGS:
        mask = passes[tag].to_numpy().astype(bool)
        if mask.any():
            rows.append({"tag": tag, "n": int(mask.sum()), "observed": passes.loc[mask, "complete"].mean(),
                         "predicted": float(np.asarray(p)[mask].mean())})
    return pd.DataFrame(rows).sort_values("n", ascending=False)
