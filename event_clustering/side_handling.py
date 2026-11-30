"""Make outside backs and wingers side-free, so clusters describe play along the flank, not left vs right.

Wyscout coordinates: x 0-100 toward the opponent goal, y 0-100 with small y = left side (LB passes average
y~17, RB y~83). Pass angle: 0 = straight forward, +90 = toward larger y, range (-180, 180].

Three variants (only the Outside Backs and Wingers groups are changed, every other group stays raw):
  raw          no change (baseline; expected to split clusters by side)
  mirror_role  events whose raw position is right-sided (RB, RWB, RB5, RW, RWF) are mirrored:
               y -> 100 - y, end_y -> 100 - end_y, angle -> -angle. Everyone then looks left-sided,
               and a right back who drifts inside still shows up as "inside".
  fold         every event with y > 50 is mirrored, whatever the position (distance from the nearest
               touchline). Position-free, but inverted play and switches get merged into the near flank.

Central groups (Center Backs, Center Forwards, Attacking / Central Midfielders) are not side-handled by the
variants above. For them CENTRAL_VARIANTS gives (user choice 2026-11-19, default 'mirror_copy'):
  raw          no change
  mirror_copy  every event is kept AND a mirrored copy is added (y -> 100 - y, end_y, angle flipped), so the
               data is exactly left-right symmetric: a left-centre-back event also counts as a right-centre-back
               one. Copies have is_copy = True; final labels are kept for the original events only.

Assigning events to clusters (labelling, NOT fitting; user choice 2026-11-20). The fitted models do not change,
but when every real event gets its cluster, LABEL_SIDE decides which events are mirrored first:
  flank_only   right-sided outside backs / wingers only (mirror_role above) - the labels exported before
  all_sided    also every central position that has a left and right version: RCB, RCB3, RCMF, RCMF3, RDMF,
               RAMF are mirrored, so an RCB and an LCB doing the same thing get the same cluster. Positions with
               no side (CB, DMF, AMF, CF, SS) are not mirrored.
Central models were fit on mirror copies, so their clusters come in left / right pairs; with all_sided the
right-hand member of a pair keeps mostly events of the unsided labels.

    df = side_handling.apply_side(df, "mirror_role")                    # flank groups mirrored, central raw
    df = side_handling.apply_side(df, "mirror_role", "mirror_copy")     # + central groups doubled with mirror
    df = side_handling.label_side(df)                                   # before labelling real events
"""
import numpy as np
import pandas as pd

FLANK_GROUPS = ["Outside Backs", "Wingers"]
RIGHT_SIDE = {"RB", "RWB", "RB5", "RW", "RWF"}
LEFT_SIDE = {"LB", "LWB", "LB5", "LW", "LWF"}
RIGHT_CENTRAL = {"RCB", "RCB3", "RCMF", "RCMF3", "RDMF", "RAMF"}
LEFT_CENTRAL = {"LCB", "LCB3", "LCMF", "LCMF3", "LDMF", "LAMF"}
RIGHT_SIDED = RIGHT_SIDE | RIGHT_CENTRAL
VARIANTS = ["raw", "mirror_role", "fold"]
CENTRAL_VARIANTS = ["raw", "mirror_copy"]
LABEL_SIDE_VARIANTS = ["flank_only", "all_sided"]
LABEL_SIDE = "all_sided"            # used when labelling events (export, duel zones); "flank_only" = old labels


def flip_angle(angle):
    """Mirror a pass angle across the long axis of the pitch: a -> -a, but 180 stays 180 (not -180)."""
    flipped = -np.asarray(angle, dtype=float)
    return np.where(flipped == -180.0, 180.0, flipped)


def _mirror_rows(df, rows):
    df = df.copy()
    df.loc[rows, "y"] = 100 - df.loc[rows, "y"]
    if "end_y" in df.columns:
        df.loc[rows, "end_y"] = 100 - df.loc[rows, "end_y"]
    if "pass_angle" in df.columns:
        df.loc[rows, "pass_angle"] = flip_angle(df.loc[rows, "pass_angle"])
    df["mirrored"] = rows
    return df


def side_label(df):
    """'L' / 'R' from the raw position label (None for positions with no side)."""
    pos = df["position"].astype(str)
    return np.where(pos.isin(RIGHT_SIDE), "R", np.where(pos.isin(LEFT_SIDE), "L", None))


def mirror_role(df):
    flank = df["group"].isin(FLANK_GROUPS)
    return _mirror_rows(df, flank & df["position"].astype(str).isin(RIGHT_SIDE))


def fold(df):
    flank = df["group"].isin(FLANK_GROUPS)
    return _mirror_rows(df, flank & (df["y"] > 50))


def mirror_copy(df):
    """Central groups: every event plus a mirrored copy of it (copies: is_copy = True, mirrored = True).
    Flank-group rows are passed through once, untouched."""
    central = ~df["group"].isin(FLANK_GROUPS)
    original = df.copy()
    original["mirrored"] = False
    copies = df[central].reset_index(drop=True)
    copies = _mirror_rows(copies, np.ones(len(copies), dtype=bool))
    original["is_copy"], copies["is_copy"] = False, True
    return pd.concat([original, copies], ignore_index=True)


def central_right(df):
    """Rows of central groups whose raw position is a right-sided central one (RIGHT_CENTRAL)."""
    return (~df["group"].isin(FLANK_GROUPS)).to_numpy() & df["position"].astype(str).isin(RIGHT_CENTRAL).to_numpy()


def label_side(df, variant=None):
    """Side handling before REAL events are labelled (after apply_side, copies removed). 'all_sided' mirrors the
    right-sided central positions; flank rows were already handled by mirror_role. 'mirror_labelled' marks the
    rows mirrored here."""
    variant = variant or LABEL_SIDE
    if variant not in LABEL_SIDE_VARIANTS:
        raise ValueError(f"variant must be one of {LABEL_SIDE_VARIANTS}")
    rows = central_right(df) if variant == "all_sided" else np.zeros(len(df), dtype=bool)
    before = df["mirrored"].to_numpy() if "mirrored" in df.columns else np.zeros(len(df), dtype=bool)
    out = _mirror_rows(df, rows)
    out["mirrored"] = before | rows
    out["mirrored_at_label"] = rows
    return out


def apply_side(df, variant, central_variant="raw"):
    """variant = flank-group handling (VARIANTS); central_variant = central-group handling (CENTRAL_VARIANTS)."""
    if variant == "raw":
        out = df.copy()
        out["mirrored"] = False
    elif variant == "mirror_role":
        out = mirror_role(df)
    elif variant == "fold":
        out = fold(df)
    else:
        raise ValueError(f"variant must be one of {VARIANTS}")
    if central_variant == "raw":
        out["is_copy"] = False
        return out
    if central_variant == "mirror_copy":
        flank = out[out["group"].isin(FLANK_GROUPS)].assign(is_copy=False)
        central = mirror_copy(out[~out["group"].isin(FLANK_GROUPS)].drop(columns="mirrored"))
        return pd.concat([flank, central], ignore_index=True)
    raise ValueError(f"central_variant must be one of {CENTRAL_VARIANTS}")
