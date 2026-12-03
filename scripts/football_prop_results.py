"""Settle published football yardage and reception forecasts from final ESPN box scores."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from scripts.outcome_ledger_store import _atomic_write_changed
from scripts.price_clock import aware_time


BOX_PATH = Path("data/calibration/football_prop_boxscores.json")
LEAGUES = {"NFL": "nfl", "CFB": "college-football"}
STAT_COLUMNS = {
    "passing": {"YDS": "passing_yards"},
    "rushing": {"YDS": "rushing_yards"},
    "receiving": {"YDS": "receiving_yards", "REC": "receptions"},
}


def load_boxes(root: Path) -> dict:
    path = root / BOX_PATH
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def final_box(summary: dict, event: str) -> dict | None:
    header = summary.get("header") or {}
    game = next((g for g in header.get("competitions", []) if str(g.get("id")) == event), {})
    status = (game.get("status") or {}).get("type") or {}
    if str(header.get("id")) != event or status.get("completed") is not True or status.get("name") != "STATUS_FINAL":
        return None
    if not aware_time(game.get("date")):
        return None
    teams = (summary.get("boxscore") or {}).get("players") or []
    if len(teams) != 2 or any(not team.get("statistics") for team in teams):
        return None
    players = {}
    for team in teams:
        for section in team["statistics"]:
            columns = STAT_COLUMNS.get(section.get("name"), {})
            for entry in section.get("athletes") or []:
                athlete_id = str((entry.get("athlete") or {}).get("id") or "")
                if not athlete_id:
                    continue
                stats = players.setdefault(athlete_id, {})
                if entry.get("didNotPlay") is True:
                    stats["dnp"] = True
                    continue
                for label, raw in zip(section.get("labels") or [], entry.get("stats") or []):
                    stat = columns.get(label)
                    if not stat:
                        continue
                    try:
                        stats[stat] = int(str(raw).strip())
                    except (TypeError, ValueError):
                        continue
    players = {pid: stats for pid, stats in players.items() if stats}
    if not players:
        return None
    return {"start_time": game["date"], "players": players}


def football_grade(pick: Mapping, boxes: Mapping, published: datetime | None = None) -> tuple[str, int | None]:
    """A missing athlete or stat remains unknown. Only an explicit DNP is void."""
    sport = str(pick.get("sport", "")).upper()
    game = boxes.get(sport, {}).get(str(pick.get("game_id") or ""), {})
    start = aware_time(game.get("start_time"))
    if not start or (published and published >= start):
        return "pending", None
    athlete_id = pick.get("espn_athlete_id") or pick.get("player_id")
    player = game.get("players", {}).get(str(athlete_id), {})
    if player.get("dnp"):
        return ("void" if len(player) == 1 else "pending"), None
    actual = player.get(str(pick.get("stat_key", "")))
    side = str(pick.get("selection", "")).lower()
    try:
        line = float(pick.get("line"))
    except (TypeError, ValueError):
        return "pending", None
    if actual is None or side not in {"over", "under"} or not math.isfinite(line):
        return "pending", None
    if actual == line:
        return "push", actual
    return ("win" if (actual > line) == (side == "over") else "loss"), actual


def refresh_boxes(root: Path, *, fetch_summary=None) -> dict:
    """Fetch once per missing final event referenced by a frozen pregame football prop."""
    from scripts.inhouse_model_scorecard import _prop_slots

    if fetch_summary is None:
        from pickgrader_server import fetch_event_summary
        fetch_summary = fetch_event_summary
    boxes = load_boxes(root)
    slots, _ = _prop_slots(root / "data/player_props_snapshots")
    due = defaultdict(set)
    now = datetime.now(timezone.utc)
    for (model, *_), slot in slots.items():
        if model not in {"nfl_player_props", "cfb_player_props"}:
            continue
        forecast = slot["forecast"]
        pick = forecast["pick"]
        sport, event = pick.get("sport"), str(pick.get("game_id") or "")
        if sport in LEAGUES and event.isdecimal() and forecast["start"] < now and event not in boxes.get(sport, {}):
            due[sport].add(event)
    changed = False
    for sport, events in due.items():
        for event in sorted(events):
            summary = fetch_summary("football", LEAGUES[sport], event)
            box = final_box(summary or {}, event)
            if box:
                box["observed_at"] = datetime.now(timezone.utc).isoformat()
                boxes.setdefault(sport, {})[event] = box
                changed = True
    if changed:
        _atomic_write_changed(root / BOX_PATH, (json.dumps(boxes, indent=2, sort_keys=True) + "\n").encode())
    return boxes
