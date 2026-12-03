"""Out-of-fold VAEP values for EVERY converted action, one fold per season.

Uses Aarav's vaep/ code unchanged:
  - actions: the converted actions written by vaep.build_multiseason (<dataset>/common_<y>_<t>_actions.jsonl.gz)
  - features + labels: vaep.features.build_dataset (3-action context, 10-action horizon, zero-padded history)
  - model settings: vaep.run_multiseason.PARAMETERS (CatBoost, 1000 trees, depth 6, lr 0.03)
  - values: vaep.value_actions.price_actions (offensive / defensive / VAEP, resets and restart priors)

User's choices (2026-12-02):
  - folds = Fall 2021, 2022, 2023, 2024, 2025; each season is valued by models trained on the other four
  - training rows = every action whose 10-action outlook is observed (build_dataset's mask), not only the
    common cohort
  - 2019, 2020 and Spring 2021 are not used

Steps (each saves to vaep/outputs/oof/ and is skipped when its output exists):
    oof_scoring.build_features(season)        features + labels for every action
    oof_scoring.train_fold(season)            two CatBoost models (scores, concedes) trained WITHOUT this season
    oof_scoring.predict_season(season)        p_scores / p_concedes for every action of the season
    oof_scoring.value_season(season)          priced actions (vaep/outputs/oof/values/<season>.parquet)
"""
import gzip
import json
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd

from vaep.features import FEATURE_COLUMNS, build_dataset
from vaep.value_actions import is_goal, price_actions

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "vaep" / "outputs" / "oof"
SEASONS = ["2021_fall", "2022_fall", "2023_fall", "2024_fall", "2025_fall"]
DATASETS = {"2021_fall": "men2019_2024_windows", "2022_fall": "men2019_2024_windows",
            "2023_fall": "men2019_2024_windows", "2024_fall": "men2019_2024_windows",
            "2025_fall": "men2025_fall_windows"}
RAW = {"2021_fall": "men2019_2024", "2022_fall": "men2019_2024", "2023_fall": "men2019_2024",
       "2024_fall": "men2019_2024", "2025_fall": "men2025_fall"}
TARGETS = ["scores", "concedes"]
HAS_PROBABILITIES = True
TRAIN_THREADS = 16          # speed only: the model settings are vaep.run_multiseason.PARAMETERS


# ---------------------------------------------------------------- inputs

def seasons():
    return list(SEASONS)


def season_parts(season):
    """(gender, year, term) of a season name such as '2024_fall'."""
    year, term = season.split("_")
    return "male", int(year), term.capitalize()


def model_name(season):
    return f"catboost_c3_h10_without_{season}"


def actions_file(season):
    return ROOT / "vaep" / "outputs" / DATASETS[season] / f"common_{season}_actions.jsonl.gz"


def raw_events_file(season):
    return ROOT / "vaep" / "data" / "raw" / RAW[season] / f"events_{season}.parquet"


def season_games(season):
    """match_id -> game dict from the extraction manifest (only this season's matches)."""
    manifest = json.loads((ROOT / "vaep" / "data" / "raw" / RAW[season] / "manifest.json").read_text())
    year, term = season.split("_")
    return {str(g["match_id"]): g for g in manifest["matches"]
            if int(g["year"]) == int(year) and g["term"].lower() == term}


def iter_season_matches(season):
    """Yield (match_id, list of converted actions) in file order (one match at a time)."""
    with gzip.open(actions_file(season), "rt") as stream:
        objects = (json.loads(line) for line in stream)
        for gid, group in groupby(objects, key=lambda a: str(a["game_id"])):
            yield gid, list(group)


# ---------------------------------------------------------------- features

def match_features(item):
    """Features (float32, FEATURE_COLUMNS order) and h10 labels for every action of one match."""
    gid, actions, game = item
    rows = build_dataset(actions, [game])
    X = np.array([[r[c] for c in FEATURE_COLUMNS] for r in rows], dtype=np.float32)
    meta = pd.DataFrame({
        "game_id": gid,
        "action_id": [str(r["action_id"]) for r in rows],
        "label_scores": [-1 if r["label_scores"] is None else r["label_scores"] for r in rows],
        "label_concedes": [-1 if r["label_concedes"] is None else r["label_concedes"] for r in rows],
        "mask_scores": [r["mask_scores"] for r in rows],
        "mask_concedes": [r["mask_concedes"] for r in rows],
    })
    return X, meta


def build_features(season, workers=8):
    """Save data/features/<season>/X.npy (n x 200 float32) and meta.parquet (keys, labels, masks)."""
    folder = DATA / "features" / season
    if (folder / "meta.parquet").exists():
        print(f"{season}: features already built")
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    games = season_games(season)
    t0 = time.time()
    blocks, metas = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        items = ((gid, actions, games[gid]) for gid, actions in iter_season_matches(season))
        for i, (X, meta) in enumerate(pool.map(match_features, items, chunksize=8), start=1):
            blocks.append(X)
            metas.append(meta)
            if i % 250 == 0:
                print(f"  {season}: {i:,} matches ({time.time() - t0:.0f}s)", flush=True)
    X = np.concatenate(blocks)
    meta = pd.concat(metas, ignore_index=True)
    np.save(folder / "X.npy", X)
    meta.to_parquet(folder / "meta.parquet", index=False)
    print(f"{season}: {len(meta):,} actions from {meta.game_id.nunique():,} matches ({time.time() - t0:.0f}s)")
    return folder


def load_features(season):
    folder = DATA / "features" / season
    return np.load(folder / "X.npy", mmap_mode="r"), pd.read_parquet(folder / "meta.parquet")


# ---------------------------------------------------------------- models

def model_path(held_out, target):
    return DATA / "models" / f"without_{held_out}" / f"{target}.cbm"


def train_fold(held_out, threads=TRAIN_THREADS):
    """Train scores / concedes models on every labelled action of the OTHER folds."""
    from catboost import CatBoostClassifier, Pool
    from vaep.run_multiseason import PARAMETERS
    for target in TARGETS:
        path = model_path(held_out, target)
        if path.exists():
            print(f"without {held_out} / {target}: already trained")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        Xs, ys = [], []
        for season in SEASONS:
            if season == held_out:
                continue
            X, meta = load_features(season)
            keep = meta[f"mask_{target}"].to_numpy() == 1
            Xs.append(np.asarray(X[keep]))
            ys.append(meta[f"label_{target}"].to_numpy()[keep].astype(np.int8))
        X = np.concatenate(Xs)
        y = np.concatenate(ys)
        del Xs, ys
        print(f"without {held_out} / {target}: {len(y):,} rows, {y.mean():.4f} positive", flush=True)
        settings = {**PARAMETERS, "thread_count": threads, "used_ram_limit": "24gb", "verbose": 200}
        model = CatBoostClassifier(**settings)
        model.fit(Pool(X, y))
        model.save_model(str(path))
        info = dict(held_out=held_out, target=target, rows=int(len(y)), positives=int(y.sum()),
                    trained_on=[s for s in SEASONS if s != held_out], parameters=settings,
                    seconds=round(time.time() - t0))
        path.with_suffix(".json").write_text(json.dumps(info, indent=2))
        del X, y, model
        print(f"without {held_out} / {target}: done in {time.time() - t0:.0f}s", flush=True)


def predict_season(season):
    """p_scores / p_concedes for every action of the season, from the models that never saw it."""
    from catboost import CatBoostClassifier
    path = DATA / "predictions" / f"{season}.parquet"
    if path.exists():
        print(f"{season}: predictions already made")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    X, meta = load_features(season)
    out = meta[["game_id", "action_id"]].copy()
    for target in TARGETS:
        model = CatBoostClassifier()
        model.load_model(str(model_path(season, target)))
        out[f"p_{target}"] = model.predict_proba(np.asarray(X))[:, 1]
    out.to_parquet(path, index=False)
    print(f"{season}: {len(out):,} predictions")
    return path


# ---------------------------------------------------------------- values

VALUE_COLUMNS = ["game_id", "action_id", "source_event_id", "source_event_ids", "period_id", "time_seconds",
                 "team_id", "player_id", "type_name", "result_name", "bodypart_name", "segment_id",
                 "p_scores", "p_concedes", "p_scores_before", "p_concedes_before",
                 "offensive_value", "defensive_value", "vaep_value", "status", "reset_reason",
                 "individual_credit_eligible", "is_goal"]


def value_season(season):
    """Price every action with vaep.value_actions.price_actions (reference restart priors)."""
    path = DATA / "values" / f"{season}.parquet"
    if path.exists():
        print(f"{season}: values already computed")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    predictions = pd.read_parquet(DATA / "predictions" / f"{season}.parquet")
    by_game = {gid: g for gid, g in predictions.groupby("game_id", sort=False)}
    frames = []
    for gid, actions in iter_season_matches(season):
        rows = price_actions(actions, by_game[gid].to_dict("records"))
        frame = pd.DataFrame(rows)
        frame["is_goal"] = [is_goal(r) for r in rows]
        frame["source_event_ids"] = frame["source_event_ids"].map(lambda ids: ",".join(ids))
        frames.append(frame[VALUE_COLUMNS])
    values = pd.concat(frames, ignore_index=True)
    year, term = season.split("_")
    values["year"] = int(year)
    values["term"] = term.capitalize()
    values.to_parquet(path, index=False)
    print(f"{season}: {len(values):,} actions; status counts:")
    print(values.status.value_counts().to_string())
    return path


def load_values(seasons=None):
    return pd.concat([pd.read_parquet(DATA / "values" / f"{s}.parquet") for s in (seasons or SEASONS)],
                     ignore_index=True)


def run_all(workers=8):
    """Every step for every season, resumable."""
    for season in SEASONS:
        build_features(season, workers)
    for season in SEASONS:
        train_fold(season)
    for season in SEASONS:
        predict_season(season)
        value_season(season)
