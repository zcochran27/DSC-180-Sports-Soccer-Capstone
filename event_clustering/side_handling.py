"""Make clusters describe play along a flank, not left vs right.

Wyscout coordinates: x 0-100 toward the opponent goal, y 0-100 with small y = left side (LB passes average
y~17, RB y~83). Pass angle: 0 = straight forward, +90 = toward larger y, range (-180, 180].

Fitting (apply_side):
  Outside Backs, Wingers  mirror_role: events whose raw position is right-sided (RB, RWB, RB5, RW, RWF) are
                          mirrored: y -> 100 - y, end_y -> 100 - end_y, angle -> -angle. Everyone then looks
                          left-sided, and a right back who drifts inside still shows up as "inside".
                          ("raw" = no change, only used to plot the before / after.)
  central groups          mirror_copy: every event is kept AND a mirrored copy is added, so the data is exactly
                          left-right symmetric. Copies have is_copy = True; labels are kept for real events only.

Labelling (label_side, after apply_side with the copies removed): every central position that has a left and
right version (RCB, RCB3, RCMF, RCMF3, RDMF, RAMF) is mirrored too, so an RCB and an LCB doing the same thing get
the same cluster. Positions with no side (CB, DMF, AMF, CF, SS) are not mirrored. The fitted models do not change.

    df = side_handling.apply_side(df, "mirror_role", "mirror_copy")     # before fitting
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
VARIANTS = ["raw", "mirror_role"]
CENTRAL_VARIANTS = ["raw", "mirror_copy"]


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


def label_side(df):
    """Side handling before REAL events are labelled (after apply_side, copies removed): mirrors the right-sided
    central positions; flank rows were already handled by mirror_role. 'mirrored_at_label' marks the rows
    mirrored here."""
    rows = central_right(df)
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
