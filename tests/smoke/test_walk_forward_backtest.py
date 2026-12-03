import json
from collections import Counter
from datetime import datetime, timedelta, timezone

from scripts.walk_forward_backtest import (
    Forecast, build_report, first_forecasts, forward, observe_grades, prepare,
)


START = datetime(2026, 11, 1, 12, tzinfo=timezone.utc)


def forecast(index, day, outcome="win", version="nfl-v1"):
    instant = START + timedelta(days=day)
    return Forecast(str(index), "nfl", "spread", version, f"event-{index}", instant,
                    instant + timedelta(hours=6), 0.8, 0.5, -110, outcome)


def certified():
    stamp = "2026-11-01T12:00:00Z"
    return {
        "id": "pregame-1", "model_key": "nba", "model_version": "nba-v1", "market": "other",
        "game_id": "game1", "pick": "Suns ML (Suns @ Heat)", "result": "pending",
        "certification": {"status": "certified"},
        "game_start_time": "2026-11-01T22:00:00Z", "published_at": stamp, "data_as_of": stamp,
        "raw_probability": 0.69, "displayed_probability": 0.61,
        "financial_eligible": True, "observed_american_odds": -110,
        "price": {"market_priced": True, "market_updated_at": stamp, "odds": -110},
        "pregame_snapshot": {"market_updated_at": stamp, "odds": -110, "opposite_odds": -110},
    }


def test_freeze_first_quote_before_checking_outcomes():
    original = certified()
    later = {**original, "id": "newer", "published_at": "2026-11-01T14:00:00Z", "result": "win"}
    rows, excluded = first_forecasts([later, original])
    assert [(r.id, r.outcome, r.book, r.market) for r in rows] == [("pregame-1", "pending", 0.5, "h2h")]
    assert rows[0].native == 0.61
    assert excluded == {"later_or_duplicate_offer": 1}


def test_unpaired_mismatched_and_future_prices_are_excluded():
    record = certified()
    record["pregame_snapshot"]["market_updated_at"] = "2026-11-01T11:59:00Z"
    assert prepare(record)[1] == "missing_complete_market"
    record["price"]["market_updated_at"] = "2026-11-01T12:00:01Z"
    assert prepare(record)[1] == "invalid_quote_clock"
    record = certified()
    record["price"]["market_odds_captured_at"] = "2026-11-01T22:05:00Z"
    assert prepare(record)[1] == "invalid_quote_clock"
    record = certified()
    record["market"] = "spread"
    record["price"]["line"] = 3.5
    record["pregame_snapshot"]["line"] = 4.5
    assert prepare(record)[1] == "missing_or_conflicting_line"


def test_walk_forward_freezes_same_day_and_requires_previous_verified_labels():
    # Twelve winning forecasts from two prior publication days prefer the raw forecast.
    history = [forecast(i, i % 2) for i in range(12)]
    test = [forecast(12, 4, "loss"), forecast(13, 4, "push"), forecast(14, 4, "loss", "nfl-v2")]
    clocks = {r.id: [r.outcome, r.start.date().isoformat()] for r in history + test}
    scored, exclusions = forward(history + test, clocks)
    assert [(r.id, round(p, 2), weight, n) for r, p, weight, n in scored] == [
        ("12", 0.8, 1.0, 12), ("13", 0.8, 1.0, 12)]
    assert exclusions["training_warmup"] == 13
    result = build_report(history + test, clocks, Counter(), test[0].day)["groups"][0]
    assert result["samples"] == 1
    assert result["challenger_picks"] == {"picks": 2, "wins": 0, "losses": 1,
                                          "pushes": 1, "no_action": 0, "net_units": -1, "roi": -0.5}
    # Game date alone cannot prove its result was known at the start of the evaluation day.
    clocks["0"][1] = test[0].day
    assert not forward(history + test, clocks)[0]


def test_corrected_grades_acquire_a_new_observation_day():
    prior = forecast(0, 0, "loss")
    pending = forecast(1, 0, "pending")
    clocks = {"0": ["win", "2026-11-01"], "1": ["win", "2026-11-01"]}
    when = START + timedelta(days=3)
    observe_grades([prior, pending], clocks, when)
    assert clocks == {"0": ["loss", "2026-11-04"]}
    observe_grades([prior], clocks, when + timedelta(days=1))
    assert clocks == {"0": ["loss", "2026-11-04"]}


def test_split_shards_enter_report_with_independent_historical_grade_dates(tmp_path, monkeypatch):
    from scripts import walk_forward_backtest as backtest

    directory = tmp_path / backtest.SHARDS
    directory.mkdir(parents=True)
    first = {**certified(), "slate_date": "2026-11-01", "result": "win"}
    second = {**first, "id": "pregame-2", "game_id": "game2", "result": "loss"}
    filenames = ["2026-11-01.json", "2026-11-01-002.json"]
    for i, (name, record) in enumerate(zip(filenames, (first, second))):
        (directory / name).write_text(json.dumps([{"sequence": i, "record": record}]))
    index = {"storage_version": 1, "metadata": {}, "record_count": 2,
             "shards": [{"file": name, "record_count": 1} for name in filenames]}
    (directory / "index.json").write_text(json.dumps(index))

    # Both records have the same slate date, but each settled blob entered Git on a different day.
    commits = [int(datetime(2026, 11, day, tzinfo=timezone.utc).timestamp()) for day in (2, 4)]
    log = "\n".join(f"{commits[i]}\n:100644 100644 old blob{i} M\t{backtest.SHARDS / name}"
                    for i, name in enumerate(filenames))

    def git_bytes(root, *args):
        if args[0] == "rev-parse":
            return b"false" if "--is-shallow-repository" in args else b"reference"
        if args[0] == "log":
            return log.encode()
        if args[0] == "show":
            return (directory / "index.json").read_bytes()
        assert args[:2] == ("cat-file", "blob")
        return (directory / filenames[int(args[2][-1])]).read_bytes()

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 2, tzinfo=tz)

    monkeypatch.setattr(backtest, "ROOT", tmp_path)
    monkeypatch.setattr(backtest, "git_bytes", git_bytes)
    monkeypatch.setattr("sys.argv", ["walk_forward_backtest.py", "--bootstrap-git", "reference"])
    monkeypatch.setattr(backtest, "datetime", Clock)
    assert backtest.main() == 0
    assert json.loads((tmp_path / backtest.REPORT).read_bytes())["eligible_event_markets"] == 2
    assert json.loads((tmp_path / backtest.CLOCKS).read_bytes())["grades"] == {
        "pregame-1": ["win", "2026-11-02"], "pregame-2": ["loss", "2026-11-04"]}
