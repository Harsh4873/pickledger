"""Fair prices: reading exchange quotes, matching book prices, and keeping the record honest."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from scripts import fair_prices as fp

NOW = datetime(2026, 12, 25, 23, 0, tzinfo=timezone.utc)
CODE = "26DEC25OKCMIN"


def market(series: str, tail: str, bid: float, ask: float, title: str, strike: float | None = None, **extra) -> dict:
    return {
        "ticker": f"{series}-{CODE}-{tail}", "event_ticker": f"{series}-{CODE}", "yes_sub_title": title, "floor_strike": strike,
        "yes_bid_dollars": f"{bid:.4f}", "yes_ask_dollars": f"{ask:.4f}", "occurrence_datetime": "2026-12-26T04:00:00Z", **extra,
    }


OPEN = {
    "KXNBAGAME": [market("KXNBAGAME", "OKC", .38, .39, "Oklahoma City"), market("KXNBAGAME", "MIN", .61, .62, "Minnesota")],
    "KXNBASPREAD": [market("KXNBASPREAD", "MIN5", .49, .51, "Minnesota wins by over 4.5 points", 4.5), market("KXNBASPREAD", "OKC2", .33, .35, "Oklahoma City wins by over 1.5 points", 1.5)],
    "KXNBATOTAL": [market("KXNBATOTAL", "227", .47, .49, "Over 226.5 points", 226.5)],
    "KXNBAPTS": [
        market("KXNBAPTS", "OKCSGILGEOUSALEXANDER2-25", .80, .82, "Shai Gilgeous-Alexander: 25+", 24.5),
        market("KXNBAPTS", "OKCSGILGEOUSALEXANDER2-28", .73, .75, "Shai Gilgeous-Alexander: 28+", 27.5),
        market("KXNBAPTS", "OKCSGILGEOUSALEXANDER2-32", .51, .53, "Shai Gilgeous-Alexander: 32+", 31.5),
        market("KXNBAPTS", "MINJDOE1-10", .20, .40, "Jon Doe: 10+", 9.5),
        market("KXNBAPTS", "MINJDOE1-15", 0, .05, "Jon Doe: 15+", 14.5),
    ],
}


def prop(name: str, athlete: str, target: float, odds: str) -> dict:
    return {"type": {"name": name}, "athlete": {"$ref": f"http://x/athletes/{athlete}?lang=en"}, "odds": {"american": {"value": odds}}, "current": {"target": {"value": target}}}


EVENT = {
    "id": "401909100", "date": "2026-12-26T01:00Z",
    "competitions": [{
        "competitors": [
            {"homeAway": "home", "team": {"id": "16", "abbreviation": "MIN", "location": "Minnesota", "name": "Timberwolves"}},
            {"homeAway": "away", "team": {"id": "25", "abbreviation": "OKC", "location": "Oklahoma City", "name": "Thunder"}},
        ],
        "odds": [{
            "provider": {"id": "100"},
            "moneyline": {"home": {"close": {"odds": "-178"}}, "away": {"close": {"odds": "+149"}}},
            "pointSpread": {"home": {"close": {"line": "-4.5", "odds": "-110"}}, "away": {"close": {"line": "+4.5", "odds": "-110"}}},
            "total": {"over": {"close": {"line": "o226.5", "odds": "-105"}}, "under": {"close": {"line": "u226.5", "odds": "-115"}}},
        }],
    }],
}


def feed(settled: dict[str, list[dict]] | None = None):
    def get(url: str, **params):
        if url.endswith("/markets"):
            rows = (settled or {}) if params["status"] == "settled" else OPEN
            return {"markets": rows.get(params["series_ticker"], []), "cursor": ""}
        if "scoreboard" in url:
            return {"events": [EVENT] if "basketball/nba" in url else []}
        if "roster" in url:
            return {"athletes": [{"id": "4278073", "displayName": "Shai Gilgeous-Alexander"}] if "/25/" in url else []}
        if "propBets" in url:
            return {"items": [
                prop("Points Milestones", "4278073", 25.0, "-489"), prop("Points Milestones", "4278073", 28.0, "-320"),
                prop("Total Points", "4278073", 31.5, "+105"), prop("Total Points", "4278073", 31.5, "-135"),
            ], "pageCount": 1}
        raise AssertionError(url)
    return get


def collected() -> dict:
    games = fp.collect(feed(), NOW, ["NBA"])
    assert len(games) == 1
    return games[0]


def test_game_lines_are_the_home_side_or_the_over():
    game = collected()
    rows = {(row["kind"], row.get("line")): row for row in game["lines"]}
    assert (game["away"]["name"], game["home"]["name"], game["start"], game["event"]) == ("Thunder", "Timberwolves", "2026-12-26T01:00:00Z", "401909100")
    assert rows[("winner", None)]["fair"] == pytest.approx(.615 / (.615 + .385), abs=1e-4)
    assert rows[("winner", None)]["dk"] == [-178, 149]
    assert rows[("spread", -4.5)]["fair"] == .5 and rows[("spread", -4.5)]["dk"] == [-110, -110]
    # "Oklahoma City by more than 1.5" is Minnesota +1.5 seen from the other side.
    assert rows[("spread", 1.5)]["fair"] == pytest.approx(.66) and rows[("spread", 1.5)]["no"] == 1
    assert rows[("total", 226.5)]["dk"] == [-105, -115]


def test_player_lines_need_a_real_two_sided_quote():
    game = collected()
    assert [player["name"] for player in game["players"]] == ["Shai Gilgeous-Alexander"]
    player = game["players"][0]
    assert (player["team"], player["espn"]) == ("OKC", "4278073")
    assert [(row["line"], row["fair"], row["dk"]) for row in player["lines"]] == [(24.5, .81, [-489, None]), (27.5, .74, [-320, None]), (31.5, .52, [105, -135])]


def test_a_rung_that_pays_more_than_a_harder_one_is_dropped():
    prices = fp.draftkings_player_prices("NBA", [
        prop("Rebounds Milestones", "7", 2.0, "+117"), prop("Rebounds Milestones", "7", 5.0, "-165"), prop("Rebounds Milestones", "7", 6.0, "+115"),
    ])
    assert prices == {("7", "rebounds", 5.5): [115, None], ("7", "rebounds", 4.5): [-165, None]}


def test_good_prices_beat_the_worse_end_of_the_quote():
    found = fp.good_prices(collected())
    assert [(row["pick"], row["odds"], row["value"]) for row in found] == [("Shai Gilgeous-Alexander over 31.5 points", 105, .066)]


def test_a_run_logs_freezes_and_settles(tmp_path):
    first = fp.run(feed(), NOW, tmp_path)
    assert first["games"] == 1 and first["good"] == 1
    # Mid-game the last pregame prices stay as they were.
    during = fp.run(lambda url, **params: feed()(url, **params), NOW + timedelta(hours=3), tmp_path)
    assert during["games"] == 1 and during["settled"] == 0
    settled = {series: [{**row, "result": "yes" if row["ticker"].endswith(("MIN", "MIN5", "-25")) else "no"} for row in rows] for series, rows in OPEN.items()}
    after = fp.run(feed(settled), NOW + timedelta(hours=9), tmp_path)
    assert after["settled"] == 1 and after["games"] == 0
    ledger = json.loads((tmp_path / "good.json").read_text())
    assert [(row["result"], row["units"], row["last_fair"]) for row in ledger] == [("loss", -1.0, .52)]
    record = json.loads((tmp_path / "record.json").read_text())
    assert record["from"] == record["through"] == "2026-12-25"
    # 81% hit, 74% and 52% missed, all counted from the favorite's side.
    assert record["groups"]["NBA players"][3] == [1, .81, 1] and record["groups"]["NBA players"][0] == [1, .52, 0]
    # Winner 61.5% hit, Minnesota +1.5 at 66% hit, over 226.5 at 48% missed (52% under hit), -4.5 at 50% hit.
    assert [band[2] for band in record["groups"]["NBA games"][:2]] == [2, 2]


def test_the_nightly_lines_post_once_and_settle(tmp_path):
    assert fp.run(feed(), NOW, tmp_path)["alts"] == 0, "two hours before the first game"
    assert fp.run(feed(), NOW + timedelta(minutes=30), tmp_path)["alts"] == 1
    assert fp.run(feed(), NOW + timedelta(minutes=60), tmp_path)["alts"] == 1
    row = json.loads((tmp_path / "alts.json").read_text())[0]
    assert (row["date"], row["player"], row["line"], row["odds"], row["fair"]) == ("2026-12-25", "Shai Gilgeous-Alexander", 27.5, -320, .74)
    settled = {series: [{**line, "result": "yes"} for line in rows] for series, rows in OPEN.items()}
    fp.run(feed(settled), NOW + timedelta(hours=9), tmp_path)
    row = json.loads((tmp_path / "alts.json").read_text())[0]
    assert (row["result"], row["units"]) == ("win", .3125)


def test_nightly_lines_take_one_a_player_best_price_first():
    def line(fair: float, odds: int, stat: str = "points") -> dict:
        return {"stat": stat, "line": 9.5, "fair": fair, "gap": .005, "t": f"{stat}{fair}", "dk": [odds, None]}

    players = [{"name": f"P{index}", "team": "OKC", "lines": [line(.74, -300 - 10 * index), line(.72, -349, "rebounds")]} for index in range(5)]
    # Too steep, too short, a stat the rule leaves out, and a price from another line.
    players.append({"name": "Out", "team": "OKC", "lines": [line(.80, -351), line(.72, -249), line(.76, -300, "steals"), line(.60, -300, "assists")]})
    game = {"id": "NBA-X", "sport": "NBA", "start": "2026-12-26T01:00:00Z", "away": {"name": "A"}, "home": {"name": "B"}, "lines": [], "players": players}
    rows = fp.alt_lines([game])
    assert [row["player"] for row in rows] == ["P0", "P1", "P2"]
    assert {row["stat"] for row in rows} == {"points"}


def test_a_missing_result_waits_instead_of_guessing(tmp_path):
    fp.run(feed(), NOW, tmp_path)
    waiting = fp.run(feed(), NOW + timedelta(hours=9), tmp_path)
    assert waiting["settled"] == 0 and waiting["games"] == 1
    assert "result" not in json.loads((tmp_path / "good.json").read_text())[0]


def test_other_books_are_read_once_a_day_and_kept(tmp_path):
    calls = []

    def get(url: str, **params):
        if url.startswith(fp.ODDS_API):
            calls.append(params["bookmakers"])
            return [{"commence_time": "2026-12-26T01:00:00Z", "home_team": "Minnesota Timberwolves", "away_team": "Oklahoma City Thunder", "bookmakers": [
                {"key": "fliff", "title": "Fliff", "markets": [{"key": "h2h", "outcomes": [{"name": "Oklahoma City Thunder", "price": 170}, {"name": "Minnesota Timberwolves", "price": -210}]}]}]}]
        return feed()(url, **params)

    fp.run(get, NOW, tmp_path, "key")
    fp.run(get, NOW + timedelta(minutes=30), tmp_path, "key")
    assert calls == ["fliff,novig"]
    game = json.loads((tmp_path / "latest.json").read_text())["games"][0]
    assert game["lines"][0]["books"] == {"Fliff": [-210, 170]}
    assert any(row["book"] == "Fliff" and row["pick"] == "Thunder to win" for row in json.loads((tmp_path / "good.json").read_text()))


def test_a_sport_that_does_not_answer_keeps_its_last_prices(tmp_path):
    fp.run(feed(), NOW, tmp_path)

    def broken(url: str, **params):
        if params.get("series_ticker", "").startswith("KXNBA"):
            raise RuntimeError("no answer")
        return feed()(url, **params)

    kept = fp.run(broken, NOW + timedelta(minutes=30), tmp_path)
    game = json.loads((tmp_path / "latest.json").read_text())["games"][0]
    assert kept["games"] == 1 and game["at"] == "2026-12-25T23:00:00Z"
    fp.run(feed(), NOW + timedelta(minutes=60), tmp_path)
    assert "at" not in json.loads((tmp_path / "latest.json").read_text())["games"][0]
