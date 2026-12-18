from copy import deepcopy
from datetime import datetime, timezone

import pickgrader_server as grader
from scripts import market_odds, nba_linked_margin as nba, research_history as history
from scripts.merge_model_cache_payload import _preserve_pick_metadata, dedupe_nba_winners
from scripts.model_stake_policy import apply_stake_policy
from scripts.pick_calibration import apply_calibration_to_payload
from scripts.team_prop_pregame_ledger import (
    capture_team_prop_pregame_snapshots, load_team_prop_pregame_ledger,
    refresh_trusted_publication_clock,
)
from scripts.walk_forward_backtest import Forecast, fixed_rule_report, prepare

CLOCK = datetime(2026, 12, 19, 15, tzinfo=timezone.utc)
START = "2026-12-20T00:00Z"


def event(complete=True):
    return {"id": "123", "date": START, "competitions": [{
        "date": START, "status": {"type": {"completed": complete}},
        "competitors": [
            {"team": {"abbreviation": "LAR", "id": "8"}, "score": "31", "homeAway": "home"},
            {"team": {"abbreviation": "GB", "id": "7"}, "score": "14", "homeAway": "away"},
        ],
    }]}


def test_football_id_date_and_final_fallback(monkeypatch):
    pick = dict(id="p", sport="CFB", espn_event_id="123", game_start_time="2025-12-20T00:00Z",
                date="2025-12-14", pick="Over 41.5 (A @ B)")
    assert grader.pick_grade_date(pick, 2025) == "20251219"
    monkeypatch.setattr(grader, "fetch_scoreboard", lambda *args: {"events": []})
    for header, result in [(event(False), {}), (dict(event(), id="321"), {}), (event(), {"p": "win"})]:
        monkeypatch.setattr(grader, "fetch_event_summary", lambda *args: {"header": header})
        assert grader.auto_grade([pick], {}, 2025)["graded"] == result
    incomplete = event()
    del incomplete["competitions"][0]["competitors"][0]["score"]
    assert not grader.get_games({"events": [incomplete]}, completed_only=True)


def test_rams_alias_applies_to_grade_and_price_without_matching_chargers(monkeypatch):
    monkeypatch.setattr(grader, "fetch_scoreboard", lambda *args: {"events": [event()]})
    base = dict(sport="NFL", date="2026-12-19", home_team="LA", away_team="GB", team="LA")
    picks = [dict(base, id=text, pick=f"{text} (GB @ LA)") for text in ["LA ML", "LA -3.5", "Under 42.5"]]
    assert grader.auto_grade(picks, {}, 2026)["graded"] == {"LA ML": "win", "LA -3.5": "win", "Under 42.5": "loss"}
    assert not grader._match_pick_team_to_competitor("LA", {"team": {"abbreviation": "LAC"}}, base)
    assert market_odds._selected_side(base, {"homeNames": {"lar"}, "awayNames": {"gb"}}) == "home"


def winner(**kwargs):
    return dict(dict(source="NBA New", sport="NBA", team="Celtics", pick="Celtics ML (Celtics @ Pistons)",
                     away_team="Celtics", home_team="Pistons", predicted_spread=3, probability=0.8,
                     game_start_time=START, prediction_model_version="nba:test", market="h2h",
                     certification_timing={"trusted": True, "data_as_of": "2026-12-19T12:00Z",
                                           "published_at": "2026-12-19T12:00Z"}), **kwargs)


def test_nba_forecast_with_or_without_price_retains_original_and_grades(tmp_path):
    row = winner()
    data = {"date": "2026-12-19", "models": {"nba": {"picks": [row]}}}
    nba.link_nba_winner_to_margin(data, {}, now=CLOCK)
    nba.price_check_nba_winner(data, now=CLOCK)
    assert row["decision"] == "PASS" and row["probability"] > .5 and row["units"] == 0
    row["pregame_snapshot"] = deepcopy(row)
    row.update(market_priced=True, selected_odds=-220, odds=-220, opposite_odds=180, pricing_type="market",
               market_odds_captured_at="2026-12-19T14:59Z", market_updated_at="2026-12-19T14:59Z")
    nba.price_check_nba_winner(data, now=CLOCK)
    apply_calibration_to_payload(data, active={"version": "x"})
    refresh_trusted_publication_clock(data, now=CLOCK)
    apply_stake_policy(data, approvals={"approvals": []}, model_keys={"nba"})
    assert row["probability"] == row["market_blended_probability"] != row["raw_probability"]
    assert row["decision"] == "PASS" and row["units"] == 0
    assert row["certification_timing"]["data_as_of"] == "2026-12-19T12:00Z"
    assert capture_team_prop_pregame_snapshots(data, repo_root=tmp_path)["added"] == 1
    record = load_team_prop_pregame_ledger(tmp_path)["records"][0]
    assert record["pregame_snapshot"]["odds"] == -220
    assert prepare(record)[1] is None
    prior = deepcopy(row)
    nba.price_check_nba_winner(data, now=CLOCK)
    assert row == prior


def test_nba_merge_retry_keeps_complete_quote_and_single_row():
    old = winner(odds=-120, market_odds_captured_at="2026-12-19T12:00Z")
    fresh = winner(odds=-130, market_odds_captured_at="2026-12-19T13:00Z",
                   matchup="Celtics @ Pistons", date="2026-12-19", espn_event_id="123")
    merged = _preserve_pick_metadata({"picks": [old]}, {"picks": [fresh]})
    assert merged["picks"] == [fresh]
    merged["picks"].append(dict(old, result="loss"))
    assert dedupe_nba_winners(merged) == 1
    assert merged["picks"][0]["result"] == "loss"


def test_research_history_survives_rebuilds_and_tracks_new_combinations():
    leg = {"sport": "NBA", "pick": "A ML (A @ B)", "startTime": START}
    second = dict(leg, pick="C ML (C @ D)")
    data = {"date": "2026-12-19", "desk_research_shortlist": {"rows": [leg]},
            "trackResearch": {"shapes": {"multiplier_parlay": [{"legs": [leg, second]}]}}}
    history.capture(data, {}, now=CLOCK)
    fresh = {"date": data["date"], "desk_research_shortlist": {"rows": [leg, second]}}
    history.capture(fresh, data, now=CLOCK)
    assert len(fresh["researchHistory"]) == 3
    empty = {"date": data["date"]}
    history.capture(empty, fresh, now=CLOCK)
    history.settle(empty, {"models": {"nba": {"picks": [dict(leg, result="win")]}}})
    history.grade_missing([empty], lambda *args: {"graded": {"0": "loss", "1": "loss"}},
                          now=CLOCK.replace(day=20))
    card = empty["researchHistory"][0]
    assert card["result"] == "loss" and card["legResults"] == ["win", "loss"]
    assert card["selection"] == {"legs": [leg, second]}
    late = {"desk_research_shortlist": {"rows": [leg]}}
    history.capture(late, {}, now=CLOCK.replace(day=20))
    assert "researchHistory" not in late


def test_forward_spread_tracking_includes_pass_and_separates_prices():
    a = Forecast("a", "nfl", "spread", "v", "event", CLOCK, CLOCK.replace(day=20),
                 .55, .5, -110, "win", "away", 3.5)
    b = Forecast("b", "nfl", "spread", "v", "other", CLOCK, CLOCK.replace(day=20),
                 .51, .5, -110, "loss", "home", -3.5)
    group = fixed_rule_report([a, b])["nfl_spread"]
    assert group["forecasts"] == 2 and group["losses"] == 1
    assert group["above_break_even"]["away"]["wins"] == 1
    assert group["above_break_even"]["home"]["picks"] == 0


def test_grading_keeps_certified_start_when_scoreboard_moves(monkeypatch, tmp_path):
    from scripts import auto_grade_picks as ag
    pick = winner(decision="PASS", date="2026-12-19")
    record = {"id": "nba", "certified_pregame": True, "model_key": "nba",
              "game_start_time": START, "pregame_snapshot": pick}
    monkeypatch.setattr(ag, "_team_prop_ledger_storage", lambda: (
        lambda **kwargs: {"records": [record]}, lambda *args, **kwargs: True))
    monkeypatch.setattr(grader, "auto_grade", lambda *args: {
        "graded": {"nba": "loss"}, "startTimes": {"nba": "2026-12-20T01:00Z"}})
    assert ag.grade_certified_team_prop_snapshots(tmp_path)["graded"] == 1
    assert record["game_start_time"] == START
    assert record["settlement_start_time"] == "2026-12-20T01:00Z"
    assert record["result"] == "loss"
