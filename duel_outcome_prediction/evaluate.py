"""How good are the expected duel outcomes?

- ablation: one match-grouped train / test split; each feature set in config.FEATURE_SETS (x,y only = the
  current duel_zones model; + phase; + SOP; all) is fitted on train and scored on test by multiclass log loss
  and Brier score, next to the base rates.
- calibration: per class, predicted vs observed rate in bins of the predicted probability.
- rate_table: predicted vs observed rates by a grouping column (phase_before, zone, att_duel_type, group ...).
"""
import numpy as np
import pandas as pd

from duel_outcome_prediction import config
from duel_outcome_prediction.model import PROB_COLUMNS, DuelOutcomeModel, label_codes, split_matches


def log_loss(codes, probs):
    p = np.clip(probs[np.arange(len(codes)), codes], 1e-15, 1)
    return float(-np.log(p).mean())


def brier(codes, probs):
    onehot = np.eye(probs.shape[1])[codes]
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def scores(codes, probs, name):
    return {"model": name, "n_test": len(codes), "log_loss": log_loss(codes, probs), "brier": brier(codes, probs)}


def ablation(duels, feature_sets=None, test_share=config.TEST_SHARE, seed=config.SEED, lgbm_params=None):
    """Returns (score table, {name: fitted model}, test mask)."""
    feature_sets = feature_sets or config.FEATURE_SETS
    test = split_matches(duels, test_share, seed=seed + 100)
    train, held = duels.loc[~test], duels.loc[test]
    codes = label_codes(held)
    base = np.bincount(label_codes(train), minlength=3) / len(train)
    rows = [scores(codes, np.tile(base, (len(held), 1)), "base_rates")]
    models = {}
    for name, features in feature_sets.items():
        model = DuelOutcomeModel(features, lgbm_params, seed=seed).fit(train)
        rows.append(dict(scores(codes, model.predict_proba(held), name), trees=model.best_iteration_,
                         features=", ".join(features)))
        models[name] = model
        print(f"  {name}: log loss {rows[-1]['log_loss']:.4f}")
    table = pd.DataFrame(rows)
    ref = table.loc[table.model.eq("base_rates"), "log_loss"].iloc[0]
    table["log_loss_gain_vs_base_pct"] = 100 * (ref - table["log_loss"]) / ref
    xy = table.loc[table.model.eq("xy"), "log_loss"]
    if len(xy):
        table["log_loss_gain_vs_xy_pct"] = 100 * (xy.iloc[0] - table["log_loss"]) / xy.iloc[0]
    return table, models, test


def calibration(duels, probs, n_bins=10):
    """Per class: bins of predicted probability (quantiles) with mean predicted and observed rate."""
    codes = label_codes(duels)
    rows = []
    for k, cls in enumerate(config.CLASSES):
        p = np.asarray(probs)[:, k]
        observed = (codes == k).astype(float)
        bins = pd.qcut(p, n_bins, labels=False, duplicates="drop")
        frame = pd.DataFrame({"bin": bins, "pred": p, "obs": observed})
        g = frame.groupby("bin").agg(n=("obs", "size"), predicted=("pred", "mean"), observed=("obs", "mean"))
        rows.append(g.reset_index().assign(outcome=cls))
    return pd.concat(rows, ignore_index=True)[["outcome", "bin", "n", "predicted", "observed"]]


def zone_3x3(duels):
    """Coarse pitch zone in the defender's frame: thirds of length (def / mid / att) x channels (left / centre
    / right on the 120 x 80 pitch)."""
    third = pd.cut(duels["x"], [-np.inf, 40, 80, np.inf], labels=["def_third", "mid_third", "att_third"])
    channel = pd.cut(duels["y"], [-np.inf, 80 / 3, 160 / 3, np.inf], labels=["left", "centre", "right"])
    return third.astype(str) + "_" + channel.astype(str)


def rate_table(duels, probs, by):
    """Observed vs predicted rate of each outcome per value of `by` (a column name or a Series)."""
    key = duels[by] if isinstance(by, str) else by
    name = by if isinstance(by, str) else (by.name or "group")
    codes = label_codes(duels)
    frame = pd.DataFrame({name: np.asarray(key)}, index=duels.index)
    for k, cls in enumerate(config.CLASSES):
        frame[f"obs_{cls}"] = (codes == k).astype(float)
        frame[f"pred_{cls}"] = np.asarray(probs)[:, k]
    table = frame.groupby(name, observed=True).agg(["mean"]).droplevel(1, axis=1)
    table.insert(0, "n", frame.groupby(name, observed=True).size())
    return table.reset_index().sort_values("n", ascending=False)


def oof_probs(table):
    return table[PROB_COLUMNS].to_numpy()
