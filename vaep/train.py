"""Train the NCAA D1 VAEP models (3 previous actions, 10-action outlook) and value every event.

    python -m vaep.train download                        # read-only snapshot of wyscout.events -> data/raw/snapshot
    python -m vaep.train run --gender male --workers 2   # train, evaluate and score -> outputs/models/male
    python -m vaep.train run --gender female --workers 2

One CatBoost pair (P(score), P(concede) within the next 10 actions) per gender. Each state uses the current action
and the two before it. Training: eligible matches through 2023; validation: Fall 2024; test: Fall 2025 (the 40
men's pilot matches in sql/pilot_match_ids.json are left out of the test metrics); every other season (Fall 2026)
is scored only. A rerun with the same inputs and output folder reuses finished partitions and model fits.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import partial
from itertools import islice
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from vaep.convert import convert_events
from vaep.extract import EVENT_COLUMNS, file_hash, iter_matches, query_rows
from vaep.features import FEATURE_COLUMNS, LABEL_HORIZON, build_dataset
from vaep.value_actions import price_actions

ROOT = Path(__file__).resolve().parent
DEFAULT_RAW = ROOT / "data/raw/snapshot"
DEFAULT_OUTPUT = ROOT / "outputs/models"
PILOT = ROOT / "sql/pilot_match_ids.json"     # the 40 men's Fall 2025 pilot matches (sql/pilot_manifest.sql)
GENDERS = ("male", "female")
TARGETS = ("scores", "concedes")
MODEL_PARAMS = dict(iterations=1000, depth=6, learning_rate=.03, l2_leaf_reg=3.,
                    loss_function="Logloss", random_seed=19, thread_count=4,
                    allow_writing_files=False, verbose=100)
MATCH_SQL = """
WITH counts AS (
    SELECT match_id, count(*) AS expected_rows,
           count_if(period='1H') AS first_half, count_if(period='2H') AS second_half
    FROM wyscout.events GROUP BY match_id
)
SELECT DISTINCT m.match_id, m.comp_id, m.season_id, m.date_utc::VARCHAR AS date_utc,
       m.duration, m.home_team_id, m.away_team_id, m.home_score, m.away_score,
       c.gender, st.year, st.term, e.expected_rows, e.first_half, e.second_half
FROM wyscout.matches m
JOIN counts e USING (match_id)
JOIN wyscout.competitions c USING (comp_id)
JOIN wyscout.season_terms st USING (season_id, comp_id)
WHERE m.status='Played' AND c.division_level=1 AND c.gender IN ('male','female')
  AND st.kind='regular' AND st.year IS NOT NULL AND st.term IS NOT NULL
ORDER BY match_id
"""
TRAIN_SCHEMA = pa.schema(
    [(c, pa.float32()) for c in FEATURE_COLUMNS]
    + [(f"label_{target}", pa.uint8()) for target in TARGETS]
)
SCORE_SCHEMA = pa.schema([
    ("event_id", pa.int64()), ("vaep_offensive", pa.float64()),
    ("vaep_defensive", pa.float64()), ("vaep_value", pa.float64()),
])


def save_json(path, value):
    pending = path.with_suffix(".json.partial")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def load_json(path):
    return json.loads(path.read_text())


def snapshot_partitions(matches):
    groups = {}
    seen = set()
    for game in matches:
        match_id = int(game["match_id"])
        if match_id in seen:
            raise ValueError(f"Ambiguous or repeated match metadata: {match_id}")
        seen.add(match_id)
        key = (game["gender"], int(game["year"]), game["term"].lower())
        if key[0] not in GENDERS or not key[2].isascii() or not key[2].isalpha():
            raise ValueError(f"Unexpected source partition: {key}")
        groups.setdefault(key, {})[str(match_id)] = game
    if not groups:
        raise ValueError("No event-bearing matches in snapshot")
    return groups


def filename(key):
    return f"{key[0]}_{key[1]}_{key[2]}.parquet"


def export_snapshot(con, destination):
    """Export source partitions from a read-only session. Resume by matching hashes."""
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "manifest.json"
    if manifest_path.exists():
        manifest = load_json(manifest_path)
        if manifest["query"] != MATCH_SQL or manifest["event_columns"] != EVENT_COLUMNS:
            raise ValueError("Export scope changed. Use a new snapshot directory.")
    else:
        matches = query_rows(con, MATCH_SQL)
        snapshot_partitions(matches)
        manifest = dict(exported_at=datetime.now(timezone.utc).isoformat(), query=MATCH_SQL,
                        event_columns=EVENT_COLUMNS, matches=matches)
        save_json(manifest_path, manifest)
    partitions = []
    for key, games in sorted(snapshot_partitions(manifest["matches"]).items()):
        path = destination / filename(key)
        marker = path.with_suffix(".json")
        expected = sum(game["expected_rows"] for game in games.values())
        if marker.exists():
            record = load_json(marker)
            if record["rows"] != expected or file_hash(path) != record["sha256"]:
                raise ValueError(f"Existing export integrity failed: {path}")
        else:
            ids = ",".join(games)
            columns = ",".join(EVENT_COLUMNS)
            temporary = path.with_suffix(".partial")
            local_path = str(temporary.resolve()).replace("'", "''")
            con.execute(f"""COPY (
                SELECT {columns} FROM wyscout.events
                WHERE match_id IN ({ids}) ORDER BY match_id, event_id
            ) TO '{local_path}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 20000)""")
            actual = pq.ParquetFile(temporary).metadata.num_rows
            if actual != expected:
                raise ValueError(f"{path.name}: expected {expected:,} source rows, received {actual:,}")
            temporary.replace(path)
            record = dict(file=path.name, rows=actual, sha256=file_hash(path))
            save_json(marker, record)
        partitions.append(record)
        print(f"{path.name}: verified {expected:,} source events", flush=True)
    save_json(destination / "complete.json", dict(manifest_sha256=file_hash(manifest_path),
                                                   partitions=partitions))


def download(destination, database):
    import duckdb
    from dotenv import load_dotenv

    load_dotenv(ROOT.parent / ".env")
    token = os.environ.get("MOTHERDUCK_TOKEN") or os.environ.get("motherduck_token")
    if not token:
        raise RuntimeError("Set MOTHERDUCK_TOKEN in the repo root .env or the environment")
    if not database or not all(c.isascii() and (c.isalnum() or c == "_") for c in database):
        raise ValueError("Use the attached MotherDuck database name")
    os.environ["motherduck_token"] = token
    try:
        with duckdb.connect(f"md:{database}") as con:
            export_snapshot(con, destination)
    except Exception as exc:
        raise RuntimeError(str(exc).replace(token, "[REDACTED]")) from None


def partition_role(game, pilot_ids):
    year, term = int(game["year"]), game["term"].lower()
    date = game["date_utc"] or ""
    if year <= 2023 and date and date < "2024-01-01":
        return "train"
    if year == 2024 and term == "fall" and "2024-01-01" <= date < "2025-01-01":
        return "validation"
    if year == 2025 and term == "fall" and "2025-01-01" <= date < "2026-01-01":
        if game["gender"] == "male" and int(game["match_id"]) in pilot_ids:
            return "pilot_excluded"
        return "test"
    return "score_only"


def pilot_match_ids(path=PILOT):
    """The 40 men's pilot match ids (a JSON list), left out of the test metrics."""
    ids = {int(match_id) for match_id in load_json(path)}
    if len(ids) != 40:
        raise ValueError(f"Expected 40 pilot match ids in {path}")
    return ids


def is_complete_match(game):
    return (game["date_utc"] and game["duration"] == "Regular"
            and game["expected_rows"] >= 800 and game["first_half"] and game["second_half"]
            and game["home_team_id"] is not None and game["away_team_id"] is not None
            and game["home_team_id"] != game["away_team_id"]
            and game["home_score"] is not None and game["away_score"] is not None)


def feature_rows(actions, game):
    return [row for row in build_dataset(actions, [game])
            if row["action_valid"] and row["label_safe"] and not row["ordering_ambiguous"]
            and row["a1_present"] and row["a2_present"]]


def has_label(row):
    return row["label_window_actions"] == LABEL_HORIZON and all(row[f"mask_{target}"] for target in TARGETS)


def prepare_match(item, training=False):
    game, events = item
    event_ids = [int(e["event_id"]) for e in events]
    if len(events) != game["expected_rows"] or len(set(event_ids)) != len(events):
        raise ValueError(f"Incomplete or duplicate source events in match {game['match_id']}")
    if not is_complete_match(game):
        return game, event_ids, [], [], "source_eligibility"
    conversion = convert_events(events, [game])
    if not conversion["report"]["games"][0]["accepted"]:
        return game, event_ids, [], [], "conversion_rejected"
    actions = conversion["actions"]
    rows = feature_rows(actions, game)
    if training:
        rows = [{name: row[name] for name in TRAIN_SCHEMA.names} for row in rows if has_label(row)]
        actions = []
    return game, event_ids, actions, rows, "accepted"


def match_batches(path, games, pool, training=False):
    """Keep source order and bound matches/features held simultaneously."""
    seen = set()

    def source():
        for game_id, events in iter_matches(path):
            if game_id not in games or game_id in seen:
                raise ValueError(f"Repeated or unknown match {game_id} in {path.name}")
            seen.add(game_id)
            yield games[game_id], events

    inputs = source()
    prepare = partial(prepare_match, training=training)
    while batch := list(islice(inputs, 16)):
        yield list(pool.map(prepare, batch)) if pool else [prepare(item) for item in batch]
    if seen != set(games):
        raise ValueError(f"Missing source matches in {path.name}")


def training_files(raw, partitions, folder, pool):
    files = []
    for key, games in partitions.items():
        if not any(game["role"] == "train" for game in games.values()):
            continue
        path = folder / f"train_{filename(key)}"
        if not path.exists():
            pending = path.with_suffix(".partial")
            print(f"Preprocessing {filename(key)} for training ({len(games):,} matches)", flush=True)
            with pq.ParquetWriter(pending, TRAIN_SCHEMA, compression="zstd") as writer:
                for number, batch in enumerate(match_batches(raw / filename(key), games, pool, training=True), 1):
                    rows = [row for game, _, _, rows, _ in batch if game["role"] == "train" for row in rows]
                    if rows:
                        writer.write_table(pa.Table.from_pylist(rows, schema=TRAIN_SCHEMA))
                    if number % 10 == 0:
                        print(f"{filename(key)}: preprocessed {number * 16:,}/{len(games):,} matches", flush=True)
            pending.replace(path)
        files.append(path)
        print(f"{path.name}: {pq.ParquetFile(path).metadata.num_rows:,} training states", flush=True)
    return files


def train_models(files, folder, parameters):
    from catboost import CatBoostClassifier, Pool

    n = sum(pq.ParquetFile(path).metadata.num_rows for path in files)
    if not n:
        raise ValueError("No eligible training states")
    models = {}
    for target in TARGETS:
        marker = folder / f"{target}.training.json"
        if marker.exists():
            record = load_json(marker)
            if record["training_rows"] != n or record["sha256"] != file_hash(folder / f"{target}.cbm"):
                raise ValueError(f"Existing {target} checkpoint does not match the training run")
            models[target] = record
            print(f"Resuming from the saved {target} model", flush=True)
    if len(models) == len(TARGETS):
        return models
    print(f"Preparing the local training matrix ({n:,} states)", flush=True)
    required_bytes = n * len(FEATURE_COLUMNS) * np.dtype(np.float32).itemsize
    if required_bytes > shutil.disk_usage(folder).free:
        raise RuntimeError(f"Training matrix requires {required_bytes / 2**30:.1f} GiB of free disk")
    matrix_path = folder / "working_train.f32"
    x = np.memmap(matrix_path, dtype=np.float32, mode="w+", order="F", shape=(n, len(FEATURE_COLUMNS)))
    labels = np.empty((len(TARGETS), n), dtype=np.uint8)
    offset = 0
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches():
            stop = offset + batch.num_rows
            for i, name in enumerate(FEATURE_COLUMNS):
                x[offset:stop, i] = batch.column(name).to_numpy()
            for i, target in enumerate(TARGETS):
                labels[i, offset:stop] = batch.column(f"label_{target}").to_numpy()
            offset = stop
    if offset != n:
        raise ValueError("Training matrix row count mismatch")
    for target, y in zip(TARGETS, labels):
        if target in models:
            continue
        print(f"Training {target} probability model", flush=True)
        mean = float(y.mean())
        if not 0 < mean < 1:
            raise ValueError(f"Missing positive or negative training examples for {target}")
        data = Pool(x, label=y, feature_names=list(FEATURE_COLUMNS), thread_count=4)
        data.quantize(border_count=254, random_seed=19, used_ram_limit="3gb")
        model = CatBoostClassifier(**parameters)
        model.fit(data)
        path = folder / f"{target}.cbm"
        pending = path.with_suffix(".partial")
        model.save_model(str(pending))
        pending.replace(path)
        models[target] = dict(training_rows=n, training_prevalence=mean, sha256=file_hash(path))
        save_json(folder / f"{target}.training.json", models[target])
        del model, data
    del x
    matrix_path.unlink()
    return models


def predict(models, rows):
    matrix = np.asarray([[row[c] for c in FEATURE_COLUMNS] for row in rows], dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite scoring feature")
    return np.column_stack([models[target].predict_proba(matrix, thread_count=4)[:, 1]
                            for target in TARGETS])


def event_rows(game, event_ids, actions, features, probabilities):
    predictions = [dict(game_id=row["game_id"], action_id=row["action_id"], p_scores=p[0], p_concedes=p[1])
                   for row, p in zip(features, probabilities, strict=True)]
    values = price_actions(actions, predictions)
    by_source = {int(row["source_event_id"]): row for row in values}
    if len(by_source) != len(values) or by_source.keys() - set(event_ids):
        raise ValueError(f"Invalid action-to-event mapping in match {game['match_id']}")
    output = []
    for event_id in event_ids:
        action = by_source.get(event_id, {})
        output.append(dict(event_id=event_id, vaep_offensive=action.get("offensive_value"),
                           vaep_defensive=action.get("defensive_value"), vaep_value=action.get("vaep_value")))
    return output


def score_partition(path, games, models, prevalences, folder, pool):
    output = folder / path.name
    marker = output.with_suffix(".json")
    if marker.exists():
        record = load_json(marker)
        if file_hash(output) != record["sha256"]:
            raise ValueError(f"Event values changed: {output}")
        return record
    pending = output.with_suffix(".partial")
    counts = Counter()
    losses = {role: {target: Counter() for target in TARGETS} for role in ("validation", "test")}
    print(f"Scoring {path.name} ({len(games):,} matches)", flush=True)
    with pq.ParquetWriter(pending, SCORE_SCHEMA, compression="zstd") as writer:
        for number, batch in enumerate(match_batches(path, games, pool), 1):
            features = [row for _, _, _, rows, _ in batch for row in rows]
            all_p = predict(models, features) if features else np.empty((0, len(TARGETS)))
            offset = 0
            output_rows = []
            for game, event_ids, actions, rows, status in batch:
                p = all_p[offset:offset + len(rows)]
                offset += len(rows)
                role = game["role"]
                if role in losses:
                    indices = [i for i, row in enumerate(rows) if has_label(row)]
                    for col, target in enumerate(TARGETS):
                        y = np.asarray([rows[i][f"label_{target}"] for i in indices])
                        pred = p[indices, col]
                        losses[role][target].update({
                            "rows": len(y), "matches": int(bool(len(y))), "positive": int(y.sum()),
                            "squared_error": float(np.square(y - pred).sum()),
                            "baseline_squared_error": float(np.square(y - prevalences[target]).sum()),
                        })
                results = event_rows(game, event_ids, actions, rows, p)
                output_rows.extend(results)
                counts.update({f"matches_{status}": 1, f"matches_{role}": 1, "rows": len(results),
                               "priced": sum(result["vaep_value"] is not None for result in results)})
            writer.write_table(pa.Table.from_pylist(output_rows, schema=SCORE_SCHEMA))
            if number % 10 == 0:
                print(f"{path.name}: scored {number * 16:,}/{len(games):,} matches", flush=True)
    pending.replace(output)
    record = dict(file=output.name, sha256=file_hash(output), counts=dict(counts), losses=losses)
    save_json(marker, record)
    print(f"{output.name}: {counts['priced']:,} scored / {counts['rows']:,} source events", flush=True)
    return record


def consolidate_output(paths, destination, expected):
    import duckdb

    with duckdb.connect() as con:
        con.read_parquet([str(path) for path in paths]).create_view("scores")
        (actual, unique, invalid), = con.execute("""
            SELECT count(*), count(DISTINCT event_id), count(*) FILTER (WHERE
                (vaep_value IS NULL) <> (vaep_offensive IS NULL) OR
                (vaep_value IS NULL) <> (vaep_defensive IS NULL) OR
                NOT isfinite(vaep_value) OR NOT isfinite(vaep_offensive) OR
                NOT isfinite(vaep_defensive) OR
                abs(vaep_offensive + vaep_defensive - vaep_value) > 1e-12)
            FROM scores
        """).fetchall()
        if actual != expected or actual != unique or invalid:
            raise ValueError(f"Invalid event output: rows={actual}, expected={expected}, unique={unique}, invalid={invalid}")
        pending = destination.with_suffix(".partial")
        con.sql("SELECT * FROM scores").write_parquet(str(pending), compression="zstd")
    if pq.ParquetFile(pending).metadata.num_rows != expected:
        raise ValueError("Consolidated export has an incorrect row count")
    pending.replace(destination)


def run(raw, output, gender, pilot, workers, parameters=MODEL_PARAMS):
    from catboost import CatBoostClassifier

    manifest_path = raw / "manifest.json"
    snapshot = load_json(raw / "complete.json")
    snapshot_hash = file_hash(manifest_path)
    if snapshot_hash != snapshot["manifest_sha256"]:
        raise ValueError("Source manifest changed")
    games = [g for g in load_json(manifest_path)["matches"] if g["gender"] == gender]
    pilot_ids = pilot_match_ids(pilot) if gender == "male" else set()
    for game in games:
        game["role"] = partition_role(game, pilot_ids)
    if not {"train", "validation", "test"} <= {game["role"] for game in games}:
        raise ValueError("Snapshot is missing train, validation or test matches")
    partitions = dict(sorted(snapshot_partitions(games).items()))
    sources = {record["file"]: record for record in snapshot["partitions"]}
    for key, group in partitions.items():
        name = filename(key)
        if (sum(game["expected_rows"] for game in group.values()) != sources[name]["rows"]
                or file_hash(raw / name) != sources[name]["sha256"]):
            raise ValueError(f"Source file changed: {name}")
    folder = output / gender
    event_folder = folder / "events"
    event_folder.mkdir(parents=True, exist_ok=True)
    recipe = dict(gender=gender, history=3, horizon=10, parameters=parameters,
                  manifest_sha256=snapshot_hash,
                  partitions={filename(key): sources[filename(key)]["sha256"] for key in partitions},
                  pilot_excluded_matches=sorted(pilot_ids),
                  code={name: file_hash(ROOT / name) for name in
                        ("train.py", "convert.py", "preprocess.py", "features.py", "value_actions.py")})
    recipe_path = folder / "recipe.json"
    if recipe_path.exists() and load_json(recipe_path) != recipe:
        raise ValueError("Data or recipe changed. Use a new run directory.")
    save_json(recipe_path, recipe)
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        freeze_path = folder / "frozen_models.json"
        if not freeze_path.exists():
            files = training_files(raw, partitions, folder, pool)
            save_json(freeze_path, train_models(files, folder, parameters))
        frozen = load_json(freeze_path)
        models = {}
        for target in TARGETS:
            path = folder / f"{target}.cbm"
            if file_hash(path) != frozen[target]["sha256"]:
                raise ValueError(f"Frozen model changed: {path}")
            model = CatBoostClassifier()
            model.load_model(str(path))
            models[target] = model
        prevalences = {target: frozen[target]["training_prevalence"] for target in TARGETS}
        reports = [score_partition(raw / filename(key), group, models, prevalences, event_folder, pool)
                   for key, group in partitions.items()]
    finally:
        if pool:
            pool.shutdown()
    metrics = {}
    for role in ("validation", "test"):
        metrics[role] = {}
        for target in TARGETS:
            totals = Counter()
            for report in reports:
                totals.update(report["losses"][role][target])
            n = totals["rows"]
            if not n:
                raise ValueError(f"No evaluable {role} states for {target}")
            brier = totals["squared_error"] / n
            baseline = totals["baseline_squared_error"] / n
            metrics[role][target] = dict(rows=n, matches=totals["matches"], positive=totals["positive"],
                                         brier=brier, prevalence_baseline_brier=baseline,
                                         brier_skill=1 - brier / baseline if baseline else None)
    expected = sum(game["expected_rows"] for game in games)
    delivery = folder / f"event_vaep_{gender}.parquet"
    consolidate_output([event_folder / report["file"] for report in reports], delivery, expected)
    save_json(folder / "complete.json", dict(metrics=metrics, event_rows=expected, partitions=reports,
                                             delivery=delivery.name, delivery_sha256=file_hash(delivery)))
    print(f"{gender}: verified {expected:,} unique source event rows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("download", "run", "all"))
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--database", default="wyscout_dev")
    parser.add_argument("--gender", choices=(*GENDERS, "both"), default="both")
    parser.add_argument("--pilot", type=Path, default=PILOT,
                        help="JSON list of the 40 pilot match ids")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=3)
    args = parser.parse_args()
    if args.stage in ("download", "all"):
        download(args.raw, args.database)
    if args.stage in ("run", "all"):
        for gender in GENDERS if args.gender == "both" else (args.gender,):
            run(args.raw, args.output, gender, args.pilot, args.workers)
