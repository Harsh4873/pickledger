import json

import pytest

import pickgrader_server as grader
from CFBPredictionModel import cfb_core as core, cfb_model as board, cfb_form as model
from scripts import refresh_model_cache as cache
from scripts.merge_model_cache_payload import _preserve_pick_metadata
from scripts.price_clock import aware_time
from scripts.retrain_cfb import pair_for
from scripts.replay_sport_prices import team_offer

DAY = "2027-01-05"
START = DAY + "T23:00Z"
NOW = aware_time(DAY + "T15:00Z")
TEAMS = [("home", "333", "Alabama Crimson Tide"), ("away", "2", "Auburn Tigers")]


def event(priced=True):
    teams = [dict(homeAway=side, team=dict(id=tid, displayName=name)) for side, tid, name in TEAMS]
    odds = dict(provider=dict(name="DraftKings"), spread=3, overUnder=54,
                homeTeamOdds=dict(favorite=True, moneyLine=-140, spreadOdds=-105),
                awayTeamOdds=dict(favorite=False, moneyLine=120, spreadOdds=-115), overOdds=-110, underOdds=-110)
    comp = dict(neutralSite=True, competitors=teams, odds=[odds] if priced else [])
    return dict(id="777", date=START, season=dict(type=3, year=2026), competitions=[comp],
                status=dict(type=dict(state="pre")))


def setup_slate(monkeypatch, game):
    class Clock(core.datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW

    def season(year, refresh):
        assert year in (2024, 2025, 2026) and refresh == (year == 2026)
        return [dict(game_id="777", home_division="fbs", away_division="fbs", home_team_id="333",
                     away_team_id="2", completed=False)]

    monkeypatch.setattr(cache, "datetime", Clock)
    monkeypatch.setattr(core, "datetime", Clock)
    monkeypatch.setattr(core, "load_schedule_season", season)
    monkeypatch.setattr(core, "fetch_scoreboard_json", lambda url: dict(events=[game]))


def test_january_publish_grade_and_replay(monkeypatch, tmp_path):
    setup_slate(monkeypatch, event())
    monkeypatch.setattr(cache, "MODEL_CACHE_DIR", tmp_path / "data/model_cache")
    monkeypatch.setattr(cache, "REPO_ROOT", tmp_path)
    data = cache._build_payload(DAY, {"cfb": board.generate_cfb_picks(DAY)}, [])
    output = cache._write_json_cache(DAY, data)
    ml, spread, total = output["models"]["cfb"]["picks"]
    assert ml["cfb_form"]["mode"] == "previous"
    assert spread["line"] == (-3 if spread["side"] == "home" else 3)
    assert spread["odds"] == (-105 if spread["side"] == "home" else -115)
    assert total["cfb_form"]["mode"] == "blend" and total["push_probability"] > 0
    game = dict(eventId="777", competitors=[
        dict(raw=dict(team=dict(id=tid, displayName=name)), score=score)
        for (_, tid, name), score in zip(TEAMS, (28, 25))])
    assert grader.grade_pick(ml, game) == ("win" if ml["side"] == "home" else "loss")
    assert grader.grade_pick(spread, game) == "push"
    assert grader.grade_pick(total, game) == ("win" if total["direction"] == "under" else "loss")
    records = json.loads((tmp_path / f"data/calibration/team_prop_pregame_ledger/{DAY}.json").read_text())
    assert len(records) == 3
    for item in records:
        r = item["record"]
        p = r["pregame_snapshot"]
        assert p["decision"] == "PASS" and p["units"] == 0 and board._board_eligible(p)
        assert pair_for(r)
        assert team_offer(r).ev == pytest.approx(p["expected_value"], abs=.000002)
        assert not pair_for(dict(r, price=dict(r["price"], odds=-190)))
        assert not pair_for(dict(r, pregame_snapshot=dict(p, market_odds_captured_at=START)))


def test_outages_do_not_hide_forecasts_or_reuse_prices(monkeypatch):
    setup_slate(monkeypatch, event())
    priced = board.generate_cfb_picks(DAY)
    setup_slate(monkeypatch, event(False))
    def unavailable(*args, **kwargs):
        raise TimeoutError()
    monkeypatch.setattr(core, "load_schedule_season", unavailable)
    monkeypatch.setattr(board, "_load_artifacts", lambda: None)
    current = board.generate_cfb_picks(DAY)
    rows = _preserve_pick_metadata(priced, current)["picks"]
    assert len(rows) == 3 and current["coverage"]["reference_rows"] == 2
    assert all(not p["market_priced"] and p["odds"] is None and p["probability"] >= .5 for p in rows)
    assert all(not p["cfb_form"]["history_current"] for p in rows)
    game = event()
    del game["competitions"][0]["odds"][0]["awayTeamOdds"]["spreadOdds"]
    setup_slate(monkeypatch, game)
    ml, spread, total = board.generate_cfb_picks(DAY)["picks"]
    assert ml["cfb_form"]["mode"] == "retrained" and spread["odds"] is None
    assert total["market_priced"]
    game["status"]["type"]["state"] = "in"
    assert board.generate_cfb_picks(DAY)["picks"] == []


def test_lag_prevents_current_game_and_recent_scores_from_leaking():
    target = model.history()[-1]
    def inputs(results):
        return next(model.walk(results, [target]))[1]
    assert inputs([]) == inputs([target, dict(target, game_id="1", start_time="2026-12-19T12:00Z")])
    earlier = dict(target, game_id="2", start_time="2026-12-17T12:00Z")
    assert inputs([]) != inputs([earlier])
    assert inputs([earlier]) == inputs([earlier, earlier])


def test_price_must_match_the_line_and_be_current():
    assert core._odds_price(dict(open=dict(odds=-110))) is None
    assert core._odds_price(dict(close=dict(line="+3.5", odds=-110)), 3) is None
    assert core._odds_price(dict(close=dict(line="o54", odds=-110)), 54) == -110
