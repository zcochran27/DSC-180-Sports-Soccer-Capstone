"""Interactive replay pages for the visual validation gate.

One HTML page covers every review match. It steps through the events on a pitch, coloured by phase, shows a phase
ribbon for both teams per half (click to jump), and has a smoothing toggle that switches between the unsmoothed and
smoothed labels and highlights the events whose label changes.

Two outputs from the same template (replay_template.html):
    results/replays/phase_replay.html     self-contained (data inline) - open it straight from disk
    results/replays/site/                 index.html + one match_<id>.json per match - for publishing as a page

From a notebook:
    replay.write_replays(con, sampling.ids(samples, "review"))
"""
import json
import math
from pathlib import Path

import pandas as pd

from phases_of_play import event_data, segment
from phases_of_play.config import DEFAULT_CONFIG, PHASES
from phases_of_play.sampling import RESULTS

TEMPLATE = Path(__file__).parent / "replay_template.html"
OUT_DIR = RESULTS / "replays"

EVENT_COLUMNS = ["t", "period", "clock", "team", "player", "type", "x", "y", "ex", "ey",
                 "phase_raw", "phase_sm", "owner", "side", "disruption", "pidx_raw", "pidx_sm"]
PHASE_FIELDS = ["id", "period", "team", "phase", "t0", "t1", "first", "last", "n"]


def _r(v, nd=1):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) or pd.isna(v) else round(float(v), nd)


def _abs_xy(x, y, team_code):
    """Each Wyscout row is in its own team's frame; put everything in the home team's frame (home attacks right)."""
    if x is None or y is None or pd.isna(x) or pd.isna(y):
        return None, None
    return (x, y) if team_code == 0 else (100.0 - x, 100.0 - y)


def _phase_rows(phases, row_of_event, team_code):
    out = []
    for p in phases.itertuples(index=False):
        out.append([int(p.phase_id), None, team_code.get(p.team_in_possession_id, -1), PHASES.index(p.phase),
                    _r(p.time_start, 2), _r(p.time_end, 2), row_of_event[p.first_event_id],
                    row_of_event[p.last_event_id], int(p.n_events)])
    return out


def match_payload(raw, smoothed, phases_raw, phases_sm, meta):
    """Compact JSON-ready dict for one match (columns + rows instead of one dict per event)."""
    raw = raw.reset_index(drop=True)
    smoothed = smoothed.set_index("event_id").loc[raw["event_id"]].reset_index()
    home, away = int(meta["home_team_id"]), int(meta["away_team_id"])
    team_code = {home: 0, away: 1}
    names = raw.groupby("team_id")["team_name"].first().to_dict()
    row_of_event = {int(e): k for k, e in enumerate(raw["event_id"])}
    events = []
    for k, e in raw.iterrows():
        tc = team_code.get(int(e["team_id"]), 0)
        x, y = _abs_xy(e["loc_x"], e["loc_y"], tc)
        ex, ey = _abs_xy(e["end_x"], e["end_y"], tc)
        owner = e["team_in_possession_id"]
        events.append([
            _r(e["ts"], 2), int(e["period_order"]), f"{int(e['minute']):02d}:{int(e['second']):02d}", tc,
            e["player_name"] if isinstance(e["player_name"], str) else "",
            e["type_primary"], _r(x), _r(y), _r(ex), _r(ey),
            PHASES.index(e["phase"]) if not pd.isna(e["phase"]) else -1,
            PHASES.index(smoothed.at[k, "phase"]) if not pd.isna(smoothed.at[k, "phase"]) else -1,
            team_code.get(int(owner), -1) if not pd.isna(owner) else -1,
            e["side"] if not pd.isna(e["side"]) else "",
            int(bool(e["is_disruption"])),
            int(e["phase_index"]) if not pd.isna(e["phase_index"]) else -1,
            int(smoothed.at[k, "phase_index"]) if not pd.isna(smoothed.at[k, "phase_index"]) else -1,
        ])
    pr = _phase_rows(phases_raw, row_of_event, team_code)
    ps = _phase_rows(phases_sm, row_of_event, team_code)
    for rows in (pr, ps):
        for p in rows:
            p[1] = events[p[6]][1]
    return {
        "match_id": int(meta["match_id"]), "label": meta.get("label"),
        "competition": meta.get("competition"), "gender": meta.get("gender"),
        "date": str(meta.get("date_utc"))[:10],
        "home": names.get(home, "Home"), "away": names.get(away, "Away"),
        "home_score": None if pd.isna(meta.get("home_score")) else int(meta["home_score"]),
        "away_score": None if pd.isna(meta.get("away_score")) else int(meta["away_score"]),
        "phases": PHASES, "event_columns": EVENT_COLUMNS, "phase_fields": PHASE_FIELDS,
        "events": events, "phases_raw": pr, "phases_sm": ps,
    }


def build_payloads(events, matches, config=None):
    cfg = dict(DEFAULT_CONFIG, **(config or {}))
    raw = segment.label_events(events, cfg)
    sm = segment.smooth_labels(raw, cfg)
    ph_raw, ph_sm = segment.build_phases(raw, cfg), segment.build_phases(sm, cfg)
    out = []
    for meta in matches.to_dict("records"):
        mid = meta["match_id"]
        out.append(match_payload(raw[raw["match_id"] == mid], sm[sm["match_id"] == mid],
                                 ph_raw[ph_raw["match_id"] == mid], ph_sm[ph_sm["match_id"] == mid], meta))
    return out


def write_replays(con, match_ids, config=None, out_dir=OUT_DIR):
    """Writes the self-contained page and the publishable site folder. Returns the self-contained page path."""
    events = event_data.load_events(con, match_ids)
    matches = event_data.load_matches(con, match_ids).set_index("match_id").loc[list(match_ids)].reset_index()
    payloads = build_payloads(events, matches, config)
    return write_pages(payloads, out_dir)


def write_pages(payloads, out_dir=OUT_DIR):
    out_dir = Path(out_dir)
    site = out_dir / "site"
    site.mkdir(parents=True, exist_ok=True)
    template = TEMPLATE.read_text(encoding="utf-8")
    index = [{k: p[k] for k in ("match_id", "label", "competition", "gender", "date", "home", "away",
                                "home_score", "away_score")} for p in payloads]
    inline = json.dumps({"matches": payloads}, separators=(",", ":")).replace("</", "<\\/")
    page = out_dir / "phase_replay.html"
    # the published page gets its doctype / head from the host; the local copy needs its own
    local_head = ('<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
                  '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n')
    page.write_text(local_head + template.replace("__REPLAY_DATA__", inline) + "\n</html>\n", encoding="utf-8")
    for p in payloads:
        (site / f"match_{p['match_id']}.json").write_text(json.dumps(p, separators=(",", ":")), encoding="utf-8")
    files = json.dumps({"matches": index, "files": True}, separators=(",", ":")).replace("</", "<\\/")
    (site / "index.html").write_text(template.replace("__REPLAY_DATA__", files), encoding="utf-8")
    return page
