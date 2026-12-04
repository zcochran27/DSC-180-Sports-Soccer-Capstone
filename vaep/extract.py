"""Helpers for the read-only event snapshot: the exported event columns, file hashes, query rows and reading
a snapshot Parquet file one match at a time."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pyarrow.parquet as pq

# Columns of wyscout.events exported to the local snapshot (train.export_snapshot).
EVENT_COLUMNS = ('match_id event_id period minute second match_timestamp team_id opponent_team_id player_id '
                 'type_primary type_secondary loc_x loc_y possession_id possession_event_index related_event_id '
                 'pass_accurate pass_end_location_x pass_end_location_y carry_end_location_x carry_end_location_y '
                 'shot_is_goal shot_on_target shot_body_part shot_goal_zone ground_duel_duel_type '
                 'ground_duel_related_duel_id ground_duel_kept_possession ground_duel_recovered_possession '
                 'ground_duel_take_on aerial_duel_related_duel_id aerial_duel_first_touch').split()


def file_hash(path):
    """SHA-256 of a file, read in 1 MiB blocks."""
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def query_rows(con, sql):
    """Rows of a query as a list of dicts."""
    result = con.execute(sql)
    columns = [d[0] for d in result.description]
    return [dict(zip(columns, row)) for row in result.fetchall()]


def iter_matches(path):
    """Yield (match_id as str, list of event dicts) from a snapshot file sorted by match_id, event_id."""
    last_id = None
    current = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4096):
        for event in batch.to_pylist():
            gid = str(event['match_id'])
            if last_id is not None and gid != last_id:
                yield last_id, current
                current = []
            current.append(event)
            last_id = gid
    if current:
        yield last_id, current
