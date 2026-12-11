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
    monkeypatch.setattr(source, "is_ancestor", lambda *_: True)
    with pytest.raises(ValueError, match="terms changed"):
        source.sync(tmp_path, "HEAD", target)
    assert target.read_text() == data


def _commit(repo, message, when, content):
    import subprocess
    (repo / "data.txt").write_text(content)
    env = {"GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when, "GIT_AUTHOR_NAME": "a",
           "GIT_AUTHOR_EMAIL": "a@example.com", "GIT_COMMITTER_NAME": "a",
           "GIT_COMMITTER_EMAIL": "a@example.com", "PATH": "/usr/bin:/bin"}
    subprocess.run(["git", "-C", str(repo), "add", "data.txt"], check=True, env=env)
    subprocess.run(["git", "-C", str(repo), "-c", "commit.gpgsign=false", "commit", "-qm", message],
                   check=True, env=env)
    return source.git(repo, "rev-parse", "HEAD")


def test_resume_follows_a_rewritten_history_with_the_same_tree(tmp_path):
    import subprocess
    repo = tmp_path / "upstream"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    first = _commit(repo, "one", "2026-12-01T10:00:00Z", "a")
    recorded = _commit(repo, "two", "2026-12-01T11:00:00Z", "b")
    assert source.resume_point(repo, recorded, recorded) == recorded
    # Rewrite: same trees and commit times, different hashes.
    subprocess.run(["git", "-C", str(repo), "checkout", "-q", "--orphan", "rewritten"], check=True)
    subprocess.run(["git", "-C", str(repo), "rm", "-rqf", "."], check=True)
    _commit(repo, "one (rewritten)", "2026-12-01T10:00:00Z", "a")
    twin = _commit(repo, "two (rewritten)", "2026-12-01T11:00:00Z", "b")
    head = _commit(repo, "three", "2026-12-01T12:00:00Z", "c")
    assert twin != recorded
    assert source.resume_point(repo, recorded, head) == twin
    other = _commit(repo, "four", "2026-12-01T13:00:00Z", "d")
    subprocess.run(["git", "-C", str(repo), "checkout", "-q", "main"], check=True)
    changed = _commit(repo, "changed", "2026-12-01T14:00:00Z", "z")
    with pytest.raises(ValueError, match="no rewritten twin"):
        source.resume_point(repo, changed, other)
    assert first


def test_later_simulator_categories_validate():
    p = offer()
    for category in ("nhl_spread", "cbb_spread"):
        source.validate_offer(dict(p, category=category), p["date"])
    prop = dict(p, category="nhl_prop", settle={"kind": "nhl_prop", "athlete_id": "1", "market": "assists",
                                                  "side": "under", "line": .5})
    source.validate_offer(prop, p["date"])
    source.validate_result(prop, {"outcome": "loss", "actual": 2, "units": -1,
                                  "settled_at": source.utc_string(at(21))})
    with pytest.raises(ValueError, match="Unidentified market"):
        source.validate_offer(dict(prop, settle=dict(prop["settle"], kind="prop")), p["date"])
