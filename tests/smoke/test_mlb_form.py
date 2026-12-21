from copy import deepcopy
import json

import pytest

import pickgrader_server as grader
from MLBPredictionModel import run_form, run_publish
from scripts import refresh_model_cache as cache
from scripts.market_odds import apply_market_odds_to_payload
from scripts.merge_model_cache_payload import _preserve_pick_metadata
from scripts.price_clock import aware_time
from scripts.retrain_mlb import paired
from scripts.replay_sport_prices import team_offer
from scripts.team_prop_model_evaluator import certification_status

DAY = "2027-04-10"
START = DAY + "T19:00:00Z"
NOW = aware_time(DAY + "T15:00Z")
HOME, AWAY = "Detroit Tigers", "Boston Red Sox"


def game(pk=123, start=START):
    return dict(gamePk=pk, gameType="R", officialDate=DAY, gameDate=start,
                venue=dict(id=2394), status=dict(abstractGameState="Preview", detailedState="Scheduled"),
                teams=dict(home=dict(team=dict(id=116, name=HOME)), away=dict(team=dict(id=111, name=AWAY))))


def event():
    pair = dict(over=-105, under=-115)
    return dict(homeNames={"detroit tigers"}, awayNames={"boston red sox"}, startTime=START,
                eventId="1001", provider="DraftKings",
                markets=dict(moneyline=dict(home=105, away=-115), spread=dict(homeLine=1.5, home=-170, away=150),
                             total=dict(line=9, **pair), f5_moneyline=dict(home=-120, away=105),
                             team_totals=dict(home={4.5: pair}, away={3.5: pair}), f5_totals={4: pair}))


def buckets():
    return {key: dict(ok=True, picks=[]) for key in run_publish.SOURCES}


def picks(models):
    return [p for b in models.values() for p in b["picks"]]


def test_all_forecasts_survive_cache_and_price_replay(tmp_path, monkeypatch):
    models = buckets()
    for m, fields in (("h2h", dict(team="Tigers")), ("totals", dict(direction="Under", line=9))):
        models["mlb_new"]["picks"].append(dict(market_type=m, home_team=HOME, away_team=AWAY,
                                               start_time=START, probability=.61, **fields))
    monkeypatch.setattr(cache, "MODEL_CACHE_DIR", tmp_path / "data/model_cache")
    monkeypatch.setattr(cache, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(run_form, "schedule", lambda a, b: [game()] if a == DAY else [])
    monkeypatch.setattr(run_publish, "fetch_market_odds_for_date", lambda *args: {"MLB": [event()]})
    class Clock(run_publish.datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW
    monkeypatch.setattr(run_publish, "datetime", Clock)
    monkeypatch.setattr(cache, "datetime", Clock)
    payload = cache._write_json_cache(DAY, cache._build_payload(DAY, models, []))
    rows = picks(payload["models"])
    assert len(rows) == 7
    assert all(r["market_priced"] and r["odds"] == r["selected_odds"] for r in rows)
    assert all(r["decision"] == "PASS" and r["units"] == 0 for r in rows)
    assert all(r["pregame_snapshot"]["probability"] == r["probability"] for r in rows)
    ml, spread, total = payload["models"]["mlb_new"]["picks"]
    assert ml["probability"] == .61 and ml["team"] == HOME and ml["odds"] == 105
    assert spread["line"] == (1.5 if spread["team"] == HOME else -1.5)
    assert total["mlb_form"]["mode"] == "blend"
    over = (total["mlb_form"]["first"] + .39)/2
    assert total["probability"] == round(max(over, 1-over), 4)
    records = json.loads((tmp_path / f"data/calibration/team_prop_pregame_ledger/{DAY}.json").read_text())
    assert len(records) == 7
    for item in records:
        r = item["record"]
        assert certification_status(r)[0] and r["financial_eligible"]
        p = r["pregame_snapshot"]
        assert paired(p, r["market"], NOW, aware_time(START))
        assert team_offer(r).ev == pytest.approx(p["expected_value"], abs=.000002)


def test_no_price_doubleheader_and_grading():
    models = buckets()
    later = DAY + "T23:30:00Z"
    games = [game(), game(124, later), game(125, DAY + "T13:00Z")]
    assert run_publish.publish(models, DAY, games, [event()], [], NOW) == 14
    apply_market_odds_to_payload(dict(date=DAY, models=models), {"MLB": [event()]}, now=NOW)
    rows = picks(models)
    assert len({p["id"] for p in rows}) == 14
    second = [p for p in rows if p["game_id"] == "124"]
    assert len(second) == 7
    assert all(p["odds"] is None and not p["market_priced"] and p["probability"] for p in second)
    assert sum(p["line_source"] == "reference" for p in second) == 5
    def club(name, runs):
        return dict(raw=dict(team=dict(displayName=name)), score=runs, linescores=[{"value": v} for v in [1,0,1,0,0]])
    board = [dict(competitors=[club(HOME, 6), club(AWAY, 3)], eventId=str(1001+i), startTime=start)
             for i, start in enumerate([START, later])]
    for p in rows:
        final = grader.find_game_for_pick(board, p["pick"], p)
        assert final["startTime"] == p["start_time"]
        result = grader.grade_pick(p, final)
        assert result in {"win", "loss", "push"}
        if p["market"] == "f5_side" or p["line"] in (9, 4):
            assert result == "push" and p["push_probability"] > 0
    assert grader.find_game_for_pick(board[:1], second[0]["pick"], second[0]) is None
    before = deepcopy(models)
    run_publish.publish(models, DAY, games, [], [], NOW)
    merged = {k: _preserve_pick_metadata(before[k], models[k]) for k in models}
    assert len(picks(merged)) == 14 and all(p["odds"] is None for p in picks(merged))


def test_history_excludes_recent_results_and_prices_must_be_pregame():
    row = run_form.game_row(game()) + [31, 0, 14, 0]
    first, second = buckets(), buckets()
    run_publish.publish(first, DAY, [game()], [event()], [], NOW)
    run_publish.publish(second, DAY, [game()], [event()], [row, ["2027-04-09", *row[1:]]], NOW)
    assert first == second
    p = first["mlb_first_five"]["picks"][0]
    assert not paired(dict(p, market_updated_at=START, market_odds_captured_at=START),
                      "f5_side", NOW, aware_time(START))


def test_reference_line_not_priced_on_refresh_and_partial_slate_not_expanded(monkeypatch):
    models = {"mlb_new": dict(ok=True, picks=[])}
    payload = {"models": models, "date": DAY}
    monkeypatch.setattr(run_form, "schedule", lambda a, b: [game()] if a == DAY else [])
    def outage(*args):
        raise TimeoutError("no odds")
    monkeypatch.setattr(run_publish, "fetch_market_odds_for_date", outage)
    class Clock(run_publish.datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW
    monkeypatch.setattr(run_publish, "datetime", Clock)
    assert run_publish.refresh(payload) == []
    assert len(picks(models)) == 3
    assert {p["market"] for p in picks(models)} == {"h2h", "spread", "totals"}
    assert all(p["odds"] is None for p in picks(models))
    before = deepcopy(models)
    monkeypatch.setattr(run_form, "schedule", outage)
    assert run_publish.refresh(payload) is None
    assert models == before
