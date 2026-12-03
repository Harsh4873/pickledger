import copy
import json
from datetime import datetime, timezone

import pytest

from scripts import sync_simulator_research as source


def at(hour):
    return datetime(2026, 12, 1, hour, tzinfo=timezone.utc)


def offer():
    return {
        "date": "2026-12-01", "category": "spread", "eventId": "99", "title": "Away +2.5",
        "matchup": "AWY at HOM", "projectionLabel": "Model spread HOM -2",
        "tip": source.utc_string(at(18)), "pricedAt": source.utc_string(at(10)),
        "posted_at": source.utc_string(at(11)), "book": "Book", "odds": -110,
        "modelProbability": .52, "breakEven": .5238, "expectedReturn": -.007,
        "grade": "TOP", "settle": {"kind": "spread", "side": "away", "home_spread": -2.5,
                                  "home": "HOM", "away": "AWY"},
    }


def include(rows, pick, revision, committed, seen):
    date = pick["date"]
    source.include_day(rows, {"schema_version": 1, "date": date, "picks": [pick]},
                       date, revision, at(committed), at(seen))


def test_source_commit_and_local_first_observation_are_distinct():
    rows = {}
    p = offer()
    include(rows, p, "original", 12, 19)
    p["result"] = {"outcome": "win", "actual": 2, "units": .9091, "settled_at": source.utc_string(at(21))}
    include(rows, p, "settled", 21, 22)
    row = rows[source.pick_key(p)]
    assert row["source_origin"] == "pregame" and row["ingestion"] == "after_start"
    assert row["source_first_revision"] == "original" and row["result_revision"] == "settled"
    assert row["first_seen_at"] == source.utc_string(at(19))
    assert row["grade"] == "TOP" and row["pickledger_units"] == 0
    assert row["result"] == p["result"]
    late = {}
    include(late, p, "replayed", 21, 22)
    assert late[source.pick_key(p)]["source_origin"] == "retrospective"


def test_captured_offer_and_outcomes_survive_repeated_imports():
    rows = {}
    p = offer()
    include(rows, p, "first", 12, 15)
    frozen = copy.deepcopy(rows)
    include(rows, p, "second", 19, 20)
    assert rows == frozen
    assert rows[source.pick_key(p)]["ingestion"] == "pregame"
    p["odds"] = -119
    with pytest.raises(ValueError, match="terms changed"):
        include(rows, p, "third", 20, 21)
    assert rows == frozen


def test_settle_using_the_frozen_side_line_and_price():
    p = offer()
    at_final = source.utc_string(at(21))
    with pytest.raises(ValueError, match="frozen line"):
        source.validate_result(p, {"outcome": "win", "actual": 3, "units": .9091, "settled_at": at_final})
    with pytest.raises(ValueError, match="posted price"):
        source.validate_result(p, {"outcome": "win", "actual": 2, "units": 1, "settled_at": at_final})
    p.update(category="prop", settle={"kind": "prop", "athlete_id": "411", "market": "ast",
                                      "side": "under", "line": 3})
    source.validate_offer(p, p["date"])
    source.validate_result(p, {"outcome": "push", "actual": 3, "units": 0, "settled_at": at_final})
    source.validate_result(p, {"outcome": "loss", "actual": 4, "units": -1, "settled_at": at_final})
    source.validate_result(p, {"outcome": "void", "units": 0, "reason": "dnp", "settled_at": at_final})


def test_invalid_upstream_revision_cannot_overwrite_published_ledger(tmp_path, monkeypatch):
    target = tmp_path / "ledger.json"
    p = offer()
    rows = {}
    include(rows, p, "first", 12, 15)
    data = json.dumps({"schema_version": 1, "source": "Simulator", "ledger_revision": "base",
                       "picks": list(rows.values())})
    target.write_text(data)
    def git(_repo, *args):
        if args == ("rev-parse", "--is-shallow-repository"):
            return "false"
        if args[0] == "log":
            return f"@revision {int(at(21).timestamp())}\n\ndata/daily-ledger/2026-12-01.json"
        if args[0] == "show":
            return json.dumps({"schema_version": 1, "date": p["date"], "picks": [dict(p, odds=-120)]})
        return "revision"
    monkeypatch.setattr(source, "git", git)
    with pytest.raises(ValueError, match="terms changed"):
        source.sync(tmp_path, "HEAD", target)
    assert target.read_text() == data
