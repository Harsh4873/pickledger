from datetime import datetime, timezone

import pytest

from scripts.devig import american_implied_probability, two_sided_no_vig
from scripts.nhl_moneyline_prices import attach_moneyline_prices, moneyline_price
from scripts.replay_nhl_puck_prices import price_results

NOW = datetime(2026, 12, 20, 18, tzinfo=timezone.utc)


def winner(**fields):
    pick = dict(sport="NHL", market="h2h", season_type="REG", side="home", team="BOS",
                home_team="BOS", away_team="PHI", odds=-140, opposite_odds=120,
                probability=.6, market_probability=round(two_sided_no_vig(-140, 120), 4),
                market_priced=True, odds_source="draftkings", pricing_type="market",
                probability_source="nhl_poisson_market_blend", features={"evidence_ok": True},
                market_retrieved_at="2026-12-20T17:59:00Z", game_start_time="2026-12-20T23:00Z",
                decision="PASS", units=0, date="2026-12-20")
    return {**pick, **fields}


def test_winner_price_requires_strict_positive_value_and_keeps_every_prediction():
    above = winner()
    tie = winner(odds=-150, market_probability=round(two_sided_no_vig(-150, 120), 4))
    below = winner(probability=.51)
    bucket = {"picks": [above, tie, below]}
    attach_moneyline_prices(bucket, now=NOW)
    assert len(bucket["picks"]) == 3
    assert all(p["decision"] == "PASS" and p["units"] == 0 for p in bucket["picks"])
    assert [p["moneyline_price"]["above_price"] for p in bucket["picks"]] == [True, False, False]
    assert above["moneyline_price"]["worst_odds"] == -149
    assert above["market_odds_captured_at"] == above["market_retrieved_at"]
    assert above["price_verified"] is True
    assert "+0.71u" in price_results([(above, True), (tie, False), (below, False)], price_key="moneyline_price")


@pytest.mark.parametrize("p", [.5001, .54, .5824, .6, .75, .83])
def test_moneyline_price_limit_is_last_positive_integer(p):
    price = moneyline_price(winner(probability=p), now=NOW)
    limit = price["worst_odds"]
    assert american_implied_probability(limit) < p <= american_implied_probability(limit - 1)


@pytest.mark.parametrize("override", [
    {"market": "spread"}, {"season_type": "PRE"}, {"odds_source": "assumed"}, {"team": "PHI"},
    {"market_retrieved_at": "2026-12-18T18:00Z"}, {"market_retrieved_at": "2026-12-20T19:00Z"},
    {"game_start_time": NOW.isoformat()}, {"result": "win"}, {"market_priced": False},
    {"opposite_odds": None}, {"opposite_odds": 140}, {"features": {"evidence_ok": False}},
    {"probability": .5}, {"probability": .4}, {"probability": .99999}, {"pricing_type": "synthetic"},
])
def test_invalid_or_finished_offer_is_never_highlighted(override):
    pick = winner(**override)
    attach_moneyline_prices({"picks": [pick]}, now=NOW)
    assert pick == winner(**override)
