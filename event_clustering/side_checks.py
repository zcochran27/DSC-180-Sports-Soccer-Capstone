"""Do flank clusters still split by side? For outside backs / wingers we want clusters that mix left and right
players, so a cluster means "a kind of action on the flank", not "a left back's action".

    side_checks.side_lean(df, labels)    per cluster: rows, share of events from right-sided positions
    side_checks.side_nmi(df, labels)     one number: normalised mutual information of cluster vs L/R side
                                         (0 = clusters tell you nothing about side, 1 = clusters ARE the side)
"""
import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score

from event_clustering import side_handling


def side_lean(df, labels):
    side = side_handling.side_label(df)
    table = pd.DataFrame({"cluster": labels, "side": side})
    table = table[table["side"].notna()]
    out = table.groupby("cluster").agg(rows=("side", "size"), share_right=("side", lambda s: (s == "R").mean()))
    overall = (table["side"] == "R").mean()
    out["lean"] = (out["share_right"] - overall).abs()      # 0 = same L/R mix as the whole group
    return out.reset_index()


def side_nmi(df, labels):
    side = side_handling.side_label(df)
    keep = pd.notna(side)
    return float(normalized_mutual_info_score(np.asarray(side)[keep].astype(str), np.asarray(labels)[keep]))


def weighted_lean(df, labels):
    """Average |share_right - overall| over clusters, weighted by cluster size."""
    lean = side_lean(df, labels)
    return float(np.average(lean["lean"], weights=lean["rows"]))
