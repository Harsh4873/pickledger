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


def feed(settled: dict[str, list[dict]] | None = None, reads: list[dict] | None = None, picks: list[dict] | None = None, models: list[dict] | None = None):
    def get(url: str, **params):
        if url == fp.SIMULATOR_READS:
            return {"rows": reads or []}
        if url == fp.SIMULATOR_PICKS:
            return {"picks": picks or []}
        if url == fp.MODEL_PICKS:
            return {"models": {"nba": {"picks": models or []}}}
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
    other = {**game, "id": "NBA-Y", "players": [{"name": "Q", "team": "MIN", "lines": [line(.735, -330)]}, {"name": "R", "team": "MIN", "lines": [line(.70, -300)]}]}
    rows = fp.alt_lines([game, other])
    # Two from the first game, then the next best from another one. R costs over 5%.
    assert [row["player"] for row in rows] == ["P0", "P1", "Q"]
    assert [row["player"] for row in fp.alt_lines([game])] == ["P0", "P1"]
    assert {row["stat"] for row in rows} == {"points"}


def spread_game(event: str = "1", start: str = "2026-12-26T01:00:00Z", current: float = -4.5, **extra) -> dict:
    """Home -4.5, with the exchange's ladder from home -8.5 to home +12.5."""
    ladder = {-8.5: .37, -4.5: .50, -1.5: .61, 1.5: .66, 4.5: .735, 7.5: .81, 12.5: .90}
    lines = [{"kind": "spread", "line": line, "fair": fair, "gap": .005, "t": f"S{line}", **({"dk": [-110, -110]} if line == current else {})} for line, fair in ladder.items()]
    return {"id": f"NBA-{event}", "event": event, "sport": "NBA", "start": start, "away": {"name": "Thunder"}, "home": {"name": "Timberwolves"}, "lines": lines, "players": [], **extra}


def read(event: str = "1", home: float = .6, at: str = "2026-12-25T23:50:00Z", line: float = -4.5, tip: str = "2026-12-26T01:00:00Z") -> dict:
    return {"event_id": event, "date": "2026-12-25", "tip": tip, "at": at, "model": "v", "line": line, "home": home}


MIDNIGHT = datetime(2026, 12, 26, 0, 0, tzinfo=timezone.utc)


def test_an_alternate_spread_is_simulators_side_priced_from_250_to_350():
    row = fp.spread_line(spread_game(), read(), MIDNIGHT)
    # Home +4.5 costs 74 cents and a 1.3 cent fee: -306. The next line down is under -250 and the next one up past -350.
    assert (row["team"], row["line"], row["yes"], row["fair"], row["odds"], row["limit"], row["sure"]) == ("Timberwolves", 4.5, True, .735, -306, -315, .6)
    away = fp.spread_line(spread_game(), read(home=.4), MIDNIGHT)
    assert away is None, "no line on the away side costs between -250 and -350 here"
    game = spread_game()
    game["lines"].append({"kind": "spread", "line": -13.5, "fair": .27, "gap": .01, "t": "S-13.5"})
    away = fp.spread_line(game, read(home=.4), MIDNIGHT)
    assert (away["team"], away["line"], away["yes"], away["fair"]) == ("Thunder", 13.5, False, .73)
    assert fp.spread_line(spread_game(), read(at="2026-12-25T22:10:00Z"), MIDNIGHT) is None, "an old forecast"
    assert fp.spread_line(spread_game(), read(line=-2.5), MIDNIGHT) is None, "the spread has moved since the forecast"


def test_the_days_spreads_are_the_sure_ones_or_else_the_surest():
    games = [spread_game(str(number)) for number in range(1, 5)]
    chances = {"1": .56, "2": .55, "3": .30, "4": .64}
    rows = fp.spread_lines(games, {event: read(event, home) for event, home in chances.items()}, MIDNIGHT)
    assert [row["event"] for row in rows] == ["NBA-4", "NBA-1"], "game 3's away side has no line in range"
    rows = fp.spread_lines(games, {event: read(event, home) for event, home in {"1": .52, "2": .55, "4": .51}.items()}, MIDNIGHT)
    assert [row["event"] for row in rows] == ["NBA-2"]
    # A surer game that has already started still counts as the night's surest.
    started = read("9", .7, tip="2026-12-25T20:00:00Z")
    assert fp.spread_lines(games, {"9": started, "2": read("2", .55)}, MIDNIGHT) == []


def test_each_spread_locks_about_an_hour_before_its_own_game():
    early, late = spread_game("1"), spread_game("2", start="2026-12-26T03:30:00Z")
    reads = {"1": read("1"), "2": read("2", tip="2026-12-26T03:30:00Z")}
    ledger: list[dict] = []
    rows = fp.spread_lines([early, late], reads, MIDNIGHT)
    assert len(rows) == 2
    assert fp.post_spreads(ledger, rows, MIDNIGHT) == 1
    assert fp.post_spreads(ledger, rows, MIDNIGHT) == 0
    assert [(row["event"], row["date"], row["posted"]) for row in ledger] == [("NBA-1", "2026-12-25", "2026-12-26T00:00:00Z")]


def test_a_free_bet_goes_on_the_most_traded_long_shot_at_an_ordinary_price():
    def line(fair: float, over: int, count: float, stat: str = "points", rung: float = 29.5) -> dict:
        return {"stat": stat, "line": rung, "fair": fair, "gap": .01, "t": f"P{over}", "dk": [over, None], "_traded": count}

    game = spread_game()
    game["lines"].append({"kind": "winner", "fair": .78, "gap": .005, "dk": [-450, 330], "_traded": 900.0})
    game["players"] = [{"name": "Jamal Murray", "espn": "7", "team": "DEN", "lines": [
        line(.20, 370, 950.0),
        line(.24, 340, 5000.0),  # pays more than fair: more likely stale than generous
        line(.17, 350, 5000.0),  # costs over 12%
        line(.23, 290, 5000.0), line(.19, 410, 5000.0),  # outside the range
        line(.22, 330, 5000.0, "steals", 2.5),
    ]}]
    pick = fp.free_bet([game])
    assert (pick["title"], pick["odds"], pick["yes"], pick["t"], pick["player"]) == ("Jamal Murray 30+ points", 370, True, "P370", "Jamal Murray")
    game["players"] = []
    pick = fp.free_bet([game])
    assert (pick["title"], pick["odds"], pick["yes"], pick["t"], pick["team"]) == ("Thunder to win", 330, False, "winner", "Thunder")


def simulator_pick(event: str, side: str, date: str = "2026-12-25", kind: str = "spread") -> dict:
    return {"date": date, "eventId": event, "title": "x", "settle": {"kind": kind, "side": side}}


def test_the_free_bet_is_never_the_other_side_of_a_posted_pick():
    game = spread_game()
    game["lines"].append({"kind": "winner", "fair": .78, "gap": .005, "dk": [-450, 330], "_traded": 900.0})
    game["players"] = [{"name": "Nikola Jokić", "team": "DEN", "lines": [{"stat": "points", "line": 14.5, "fair": .78, "gap": .01, "t": "P", "dk": [-450, 340], "_traded": 50.0}]}]
    assert fp.free_bet([game])["title"] == "Thunder to win"
    assert fp.free_bet([game], {"NBA-1": False})["title"] == "Thunder to win", "same side"
    under = fp.free_bet([game], {"NBA-1": True})
    assert (under["player"], under["yes"]) == ("Nikola Jokić", False), "the home side is taken, so the next best one"
    assert fp.free_bet([game], {"NBA-1": True}, [("nikola jokic", "points")]) is None, "his over is on tonight's list"


def test_the_sides_already_posted_are_read_from_both_sites():
    picks = [simulator_pick("1", "home"), simulator_pick("2", "away"), simulator_pick("3", "home", date="2026-12-24"), simulator_pick("4", "over", kind="player_prop")]
    assert fp.simulator_sides(feed(picks=picks), MIDNIGHT) == {"1": True, "2": False}

    def lean(home: str, away: str, team: str, **extra) -> dict:
        return {"sport": "NBA", "date": "2026-12-25", "decision": "LEAN", "market": "h2h", "home_team": home, "away_team": away, "team": team, **extra}

    models = [
        lean("Timberwolves", "Thunder", "Thunder"), lean("Timberwolves", "Thunder", "Timberwolves", decision="BET"),
        lean("GS", "DEN", "GS", espn_event_id="2", market="spread"), lean("GS", "DEN", "DEN", espn_event_id="3", decision="PASS"),
        lean("GS", "DEN", "DEN", espn_event_id="4", market="totals"),
    ]
    games = [spread_game("1"), {**spread_game("2"), "home": {"name": "Warriors", "code": "GSW"}}, *(
        {**spread_game(event), "home": {"name": "Suns", "code": "PHX"}} for event in ("3", "4"))]
    assert fp.model_sides(feed(models=models), games, MIDNIGHT) == {"NBA-1": True, "NBA-2": True}, "a bet outranks a lean; no side from a pass or a total"

    def down(url: str, **params):
        raise RuntimeError("offline")

    assert fp.simulator_sides(down, MIDNIGHT) == {} and fp.model_sides(down, games, MIDNIGHT) == {}


def test_an_alternate_spread_never_leaves_the_side_simulator_posted():
    games, reads = [spread_game("1")], {"1": read("1", .6)}
    assert len(fp.spread_lines(games, reads, MIDNIGHT, {"1": True})) == 1
    assert fp.spread_lines(games, reads, MIDNIGHT, {"1": False}) == []
    assert len(fp.spread_lines(games, reads, MIDNIGHT, {"2": False})) == 1


def test_a_run_keeps_the_free_bet_on_the_side_that_is_already_posted(tmp_path):
    half_past = NOW + timedelta(minutes=30)
    # Oklahoma City is the only long shot in this feed once it pays +330.
    winner = EVENT["competitions"][0]["odds"][0]["moneyline"]["away"]["close"]
    before = winner["odds"]
    winner["odds"] = "+330"
    OPEN["KXNBAGAME"], quotes = [market("KXNBAGAME", "OKC", .21, .22, "Oklahoma City"), market("KXNBAGAME", "MIN", .78, .79, "Minnesota")], OPEN["KXNBAGAME"]
    try:
        assert fp.run(feed(picks=[simulator_pick("401909100", "home")]), half_past, tmp_path / "against")["free"] == 0
        assert fp.run(feed(picks=[simulator_pick("401909100", "away")]), half_past, tmp_path / "with")["free"] == 1
    finally:
        winner["odds"], OPEN["KXNBAGAME"] = before, quotes


def test_the_free_bet_posts_once_a_day_and_a_loss_costs_nothing():
    game = spread_game()
    game["lines"].append({"kind": "winner", "fair": .78, "gap": .005, "dk": [-450, 330]})
    ledger: list[dict] = []
    assert fp.post_free(ledger, [game], MIDNIGHT - timedelta(hours=1)) == 0
    assert fp.post_free(ledger, [game], MIDNIGHT) == 1 and fp.post_free(ledger, [game], MIDNIGHT) == 0
    spreads = [{"date": "2026-12-25", **fp.spread_line(spread_game(), read(), MIDNIGHT)}]
    results = {row["t"]: True for row in game["lines"] if row.get("t")}
    assert fp.settle(game, results, True, {}, [], [*ledger, *spreads])
    assert (ledger[0]["result"], ledger[0]["units"]) == ("loss", 0.0)
    assert (spreads[0]["result"], spreads[0]["units"]) == ("win", .3268)
    upset = [{**ledger[0]}]
    upset[0].pop("result")
    assert fp.settle(game, results, False, {}, [], upset) and (upset[0]["result"], upset[0]["units"]) == ("win", 3.3)


def test_what_was_traded_is_not_published(tmp_path):
    fp.run(feed(), NOW, tmp_path)
    assert "_traded" not in (tmp_path / "latest.json").read_text()


def test_a_run_shows_the_spreads_that_have_not_locked_yet(tmp_path):
    reads = [read("401909100", .62, at="2026-12-25T22:50:00Z")]
    assert fp.run(feed(reads=reads), NOW, tmp_path)["spreads"] == 0
    assert json.loads((tmp_path / "latest.json").read_text())["spreads"] == [], "this ladder has nothing from -250 to -350"
    assert json.loads((tmp_path / "spreads.json").read_text()) == []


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
