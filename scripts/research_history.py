"""First pregame publication of each distinct desk pick and multiplier combination."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone


def _time(value):
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.astimezone(timezone.utc) if parsed.tzinfo else None


def _legs(selection):
    return selection.get("legs", [selection])


def _key(kind, selection):
    # First quote wins, including when the same legs later change order.
    return kind, tuple(sorted((leg.get("sourceKey", ""), leg.get("sport", ""),
                               leg.get("game", ""), leg.get("pick", "")) for leg in _legs(selection)))


def capture(payload, prior, *, now=None, commit=None):
    """Record only new pregame selections. Never infer publication from a source cache clock."""
    history = deepcopy((prior or {}).get("researchHistory", []))
    seen = {_key(entry["kind"], entry["selection"]) for entry in history}
    clock = now or datetime.now(timezone.utc)
    shapes = (payload.get("trackResearch") or {}).get("shapes") or {}
    for kind, rows in (
        ("multiplier", shapes.get("multiplier_parlay")),
        ("shortlist", (payload.get("desk_research_shortlist") or {}).get("rows")),
        ("props", (payload.get("desk_research_shortlist_props") or {}).get("rows")),
    ):
        for row in rows or []:
            legs = _legs(row)
            starts = [_time(leg.get("startTime")) for leg in legs]
            if not starts or any(t is None or t <= clock for t in starts):
                continue
            key = _key(kind, row)
            if key in seen:
                continue
            seen.add(key)
            entry = {"kind": kind, "publishedAt": clock.isoformat().replace("+00:00", "Z"),
                     "selection": deepcopy(row), "result": "pending"}
            if commit:
                entry["commit"] = commit
            history.append(entry)
    if history:
        payload["researchHistory"] = history


def settle(payload, *caches):
    """Only settle the exact posted pick (including line), leaving selection immutable."""
    if not payload.get("researchHistory"):
        return False
    results = defaultdict(set)
    for cache in caches:
        for source, bucket in ((cache or {}).get("models") or {}).items():
            for pick in (bucket or {}).get("picks") or []:
                if pick.get("result") not in {"win", "loss", "push"}:
                    continue
                for key in (source, ""):
                    results[key, pick.get("sport"), pick.get("pick")].add(pick["result"])
    changed = False
    for entry in payload["researchHistory"]:
        legs = _legs(entry["selection"])
        grades = list(entry.get("legResults") or ["pending"] * len(legs))
        for index, leg in enumerate(legs):
            matches = results[leg.get("sourceKey", ""), leg.get("sport"), leg.get("pick")]
            if len(matches) == 1:
                grades[index] = next(iter(matches))
        outcome = ("loss" if "loss" in grades else "pending" if "pending" in grades
                   else "win" if "win" in grades else "push")
        if entry.get("legResults") != grades or entry.get("result") != outcome:
            entry.update(result=outcome, legResults=grades)
            changed = True
    return changed


def grade_missing(payloads, grader, *, now=None):
    """Settle changed lines and player picks that disappeared from the daily cache."""
    clock = now or datetime.now(timezone.utc)
    pending, refs = [], {}
    for payload in payloads:
        for entry in payload.get("researchHistory", []):
            for index, leg in enumerate(_legs(entry["selection"])):
                start = _time(leg.get("startTime"))
                if not start or start >= clock or entry["legResults"][index] != "pending":
                    continue
                candidate = dict(leg, id=str(len(pending)), date=payload["date"],
                                 game_start_time=leg["startTime"], result="pending")
                if leg.get("player"):
                    candidate.update(player_name=leg["player"], stat_key=leg.get("statKey"),
                                     stat_label=leg.get("market"), direction=leg.get("selection"),
                                     market="player_props", scope="player")
                    if " O/U " in leg["pick"]:
                        candidate.pop("stat_label")
                refs[candidate["id"]] = (entry, index)
                pending.append(candidate)
    if pending:
        for key, outcome in grader(pending, {}, clock.year)["graded"].items():
            entry, index = refs[key]
            entry["legResults"][index] = outcome
        for payload in payloads:
            settle(payload)
