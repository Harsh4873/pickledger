from copy import deepcopy
import json

import pytest

import pickgrader_server as grader
from scripts import refresh_model_cache as cache
from scripts.merge_model_cache_payload import _preserve_pick_metadata
from scripts.price_clock import aware_time
from scripts.replay_sport_prices import team_offer
from scripts.retrain_wnba import paired, book_pair
from scripts.team_prop_model_evaluator import certification_status
from WNBAPredictionModel import team_form as model, publish_form as board


DAY = "2027-06-11"
START = DAY + "T23:00Z"
NOW = aware_time(DAY + "T15:00Z")
HOME, AWAY = "Indiana Fever", "Chicago Sky"


def event(priced=True):
    teams = [dict(homeAway=side, team=dict(id=tid, displayName=name))
             for side, tid, name in (("home", "5", HOME), ("away", "19", AWAY))]
    odds = dict(provider=dict(name="DraftKings"), spread=10.5, overUnder=160,
                homeTeamOdds=dict(favorite=True, moneyLine=-500, spreadOdds=-105),
                awayTeamOdds=dict(favorite=False, moneyLine=360, spreadOdds=-115), overOdds=-110, underOdds=-110)
    comp = dict(type=dict(abbreviation="STD"), competitors=teams, odds=[odds] if priced else [])
    return dict(id="777", date=START, season=dict(type=2), competitions=[comp],
                status=dict(type=dict(name="STATUS_SCHEDULED", state="pre")))


def mocked_clock(monkeypatch, schedule):
    class Clock(board.datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW
    monkeypatch.setattr(cache.server, "RUN_WNBA", True)
    monkeypatch.setattr(cache, "datetime", Clock)
    monkeypatch.setattr(board, "datetime", Clock)
    monkeypatch.setattr(model, "schedule", schedule)


def test_wnba_board_captures_all_prices_and_grades(monkeypatch, tmp_path):
    mocked_clock(monkeypatch, lambda date: [event()])
    monkeypatch.setattr(cache, "MODEL_CACHE_DIR", tmp_path / "data/model_cache")
    monkeypatch.setattr(cache, "REPO_ROOT", tmp_path)
    old = dict(market_type="h2h", team=AWAY, probability=.63, home_team=HOME, away_team=AWAY)
    data = cache._build_payload(DAY, {"wnba":dict(ok=True, picks=[old])}, [])
    output = cache._write_json_cache(DAY, data)
    ml, spread, total = output["models"]["wnba"]["picks"]
    assert ml["team"] == AWAY and ml["odds"] == 360 and ml["probability"] == .63
    assert ml["wnba_form"]["mode"] == "previous"
    assert spread["line"] == (10.5 if spread["team"] == AWAY else -10.5)
    assert spread["odds"] == (-115 if spread["team"] == AWAY else -105)
    assert total["wnba_form"]["mode"] == "blend" and total["push_probability"] > 0
    game = dict(eventId="777", competitors=[dict(raw=dict(team=dict(displayName=name)), score=score)
                                           for name,score in ((HOME, 85), (AWAY, 75))])
    assert grader.grade_pick(ml, game) == "loss"
    assert grader.grade_pick(spread, game) == ("win" if spread["team"] == AWAY else "loss")
    assert grader.grade_pick(total, game) == "push"
    assert grader.find_game_for_pick([dict(game, eventId="778")], ml["pick"], ml) is None
    records = json.loads((tmp_path / f"data/calibration/team_prop_pregame_ledger/{DAY}.json").read_text())
    assert len(records) == 3
    for item in records:
        r = item["record"]
        p = r["pregame_snapshot"]
        assert p["decision"] == "PASS" and p["units"] == 0 and p["game_id"] == "777"
        assert certification_status(r)[0] and paired(r)
        assert team_offer(r).ev == pytest.approx(p["expected_value"], abs=.000002)
        assert not paired(dict(r, price=dict(r["price"], odds=-190)))
        assert not book_pair(dict(p, market_odds_captured_at=START, market_updated_at=START),
                             r["market"], aware_time(START))


def test_wnba_no_market_no_stats_and_started_game():
    bucket = {}
    assert board.publish(bucket, DAY, [event()], [], NOW) == 3
    before = deepcopy(bucket)
    assert board.publish(bucket, DAY, [event(False)], [], NOW) == 3
    output = _preserve_pick_metadata(before, bucket)
    assert len(output["picks"]) == 3
    assert all(p["probability"] and not p["market_priced"] and p["odds"] is None for p in output["picks"])
    assert sum(p.get("line_source") == "reference" for p in output["picks"]) == 2
    assert board.publish({}, DAY, [event()], [], aware_time(START)) == 0
    assert board.publish({}, DAY, [dict(event(), season=dict(type=1))], [], NOW) == 0
    bad = event()
    bad["competitions"][0]["odds"][0]["awayTeamOdds"].pop("spreadOdds")
    assert board.publish(bucket, DAY, [bad], [], NOW) == 3
    assert bucket["picks"][1]["odds"] is None


def test_results_lag_and_season_outage(monkeypatch):
    target = model.game(event(), final=False)
    result = dict(target, x=110, y=65)
    def inputs(history):
        return next(model.walk(history, [target]))[1]
    assert inputs([]) == inputs([result, dict(result, day="2027-06-10")])
    assert inputs([]) != inputs([dict(result, day="2027-06-09")])
    def schedule(dates):
        if len(dates) == 4:
            raise TimeoutError()
        return [event()]
    mocked_clock(monkeypatch, schedule)
    payload = dict(date=DAY, models=dict(wnba=dict(ok=True, picks=[])))
    board.refresh(payload)
    rows = payload["models"]["wnba"]["picks"]
    assert len(rows) == 3 and all(not p["wnba_form"]["history_current"] for p in rows)


def test_integer_spread_accounts_for_push_and_no_tie():
    fit = json.loads(model.FIT.read_text())["fit"]
    means = dict(h2h=.61, spread=4, totals=160)
    assert model.predict(fit, means, "spread", 0) == (.61, 0.)
    assert model.predict(fit, means, "spread", -4)[1] > 0
    assert model.predict(fit, means, "spread", -4.5)[1] == 0
    assert model.predict(fit, means, "totals", 160)[0] == pytest.approx(.5)


def test_daily_outage_preserves_forecasts_without_reusing_season_prices(monkeypatch):
    def schedule(dates):
        if len(dates) == 4:
            return [event()]
        raise TimeoutError()
    mocked_clock(monkeypatch, schedule)
    payload = dict(date=DAY, models=dict(wnba=dict(ok=True, picks=[])))
    board.refresh(payload)
    rows = payload["models"]["wnba"]["picks"]
    assert len(rows) == 3 and all(not p["market_priced"] for p in rows)
    legacy = dict(picks=[dict(home_team=HOME, away_team=AWAY, probability=.9, market_type="h2h")])
    assert board.publish(legacy, DAY, [event()], [], aware_time(START)) == 0
    assert not legacy["picks"]
