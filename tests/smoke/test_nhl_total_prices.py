from datetime import datetime, timezone

import pytest

from scripts.nhl_total_prices import attach_total_prices, total_price
from scripts.replay_nhl_totals import results, samples

NOW = datetime(2026, 12, 18, 18, tzinfo=timezone.utc)


def total(**fields):
    pick = dict(sport="NHL", market="totals", season_type="REG", direction="under",
                line=6.5, market_line=6.5, odds=-110, opposite_odds=-110, probability=.55,
                push_probability=0, market_priced=True, odds_source="draftkings", pricing_type="market",
                probability_source="prior_season_poisson", features={"evidence_ok": True},
                market_retrieved_at="2026-12-18T17:59:00Z", game_start_time="2026-12-18T23:00Z",
                decision="PASS", shadow_decision="LEAN", units=0)
    return {**pick, **fields}


def test_totals_keep_all_rows_and_track_team_prices_separately():
    picks = [total(), total(odds=-126, probability=.61), total(probability=.5499),
             total(shadow_decision=None), total(market="team_total", side="away", team="PHI",
                                                mean_source="nhl_standings_goals_for", opposite_odds=None)]
    attach_total_prices({"picks": picks}, now=NOW)
    assert [p["total_price"]["shortlisted"] for p in picks] == [True, False, False, False, False]
    assert all(p["decision"] == "PASS" and p["units"] == 0 for p in picks)
    assert all(p["market_odds_captured_at"] == p["market_retrieved_at"] for p in picks)
    assert picks[-1]["total_price"]["passes_filter"]
    assert picks[-1]["total_price"]["opposite_odds"] is None


@pytest.mark.parametrize("p,odds,limit", [(.55, -110, -110), (.525, 100, -100),
                                          (.45, 134, 134), (.64, -125, -125)])
def test_worst_price_for_five_percent_ev(p, odds, limit):
    price = total_price(total(probability=p, odds=odds), now=NOW)
    assert price["shortlisted"] and price["worst_odds"] == limit
    worse = limit - 1
    assert not total_price(total(probability=p, odds=worse), now=NOW)["shortlisted"]


def test_push_refunds_principal_and_does_not_inflate_ev():
    pick = total(line=6, market_line=6, probability=.475, push_probability=.1, odds=100)
    price = total_price(pick, now=NOW)
    assert price["expected_value"] == .05 and price["worst_odds"] == -100
    assert not total_price(dict(pick, probability=.474), now=NOW)["shortlisted"]
    assert "1-0-1, +1.00u (+50.0% ROI)" in results([("d", price, "push"), ("d", price, "win")])


@pytest.mark.parametrize("override", [
    {"market": "spread"}, {"season_type": "PRE"}, {"odds_source": "assumed"}, {"market_line": 5.5},
    {"market_retrieved_at": "2026-12-15T18:00Z"}, {"market_retrieved_at": "2026-12-18T19:00Z"},
    {"game_start_time": NOW.isoformat()}, {"result": "win"}, {"market_priced": False},
    {"opposite_odds": None}, {"features": {"evidence_ok": False}}, {"pricing_type": "synthetic"},
    {"push_probability": .1}, {"probability": .99999}, {"direction": None}, {"market": "team_total"},
])
def test_unverified_prices_do_not_remove_forecasts(override):
    bucket = {"picks": [total(**override)]}
    attach_total_prices(bucket, now=NOW)
    assert bucket["picks"] == [total(**override)]


def test_replay_selects_first_before_grade_and_separates_teams_and_forward():
    row = dict(model_key="nhl", market="totals", game_id="1", certification={"certified": True},
               financial_eligible=True, published_at=NOW.isoformat(), pregame_snapshot=total(),
               game_start_time=total()["game_start_time"], slate_date="2026-12-18", result="pending")
    later = dict(row, published_at="2026-12-18T18:01Z", result="win")
    teams = [dict(row, market="team_total", result="loss", pregame_snapshot=total(
        market="team_total", side=side, team=side, mean_source="nhl_standings_goals_for"))
        for side in ("home", "away")]
    live = dict(later, game_id="2", slate_date="2026-12-20")
    saved = dict(live, game_id="3", pregame_snapshot=total(total_price=total_price(total(), now=NOW)))
    groups = samples([later, *teams, row, live, saved])
    assert not groups["totals", False]
    assert len(groups["team_total", False]) == 2
    assert len(groups["totals", True]) == 1
