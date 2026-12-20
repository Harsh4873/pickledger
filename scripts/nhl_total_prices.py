"""Price NHL totals for research, leaving every forecast and stake intact."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from scripts.devig import american_implied_probability
from scripts.market_odds import _looks_assumed
from scripts.price_clock import observed_quote_timing

RULE = "nhl_totals_ev5_cap125_v1"


def total_price(pick: dict[str, Any], *, now: datetime) -> dict[str, Any] | None:
    market = pick.get("market")
    team = market == "team_total"
    line, direction = pick.get("line"), pick.get("direction")
    odds, other = pick.get("odds"), pick.get("opposite_odds")
    p, push = pick.get("probability"), pick.get("push_probability")
    quote = pick.get("market_retrieved_at")
    refit = team and pick.get("probability_source") == "nhl_form_final_goals"
    if (pick.get("sport") != "NHL" or market not in {"totals", "team_total"}
            or pick.get("season_type") != "REG" or (not refit and pick.get("probability_source") != "prior_season_poisson")
            or not (pick.get("features") or {}).get("evidence_ok")
            or str(pick.get("result") or "pending").lower() != "pending"
            or direction not in {"over", "under"}
            or not isinstance(line, (float, int)) or not line > 0 or line != pick.get("market_line") or line % .5
            or any(not isinstance(n, (float, int)) or not 0 <= n < 1 or n != round(n, 4) for n in (p, push))
            or not 0 < p < 1 - push or (line % 1 and push)
            or pick.get("market_priced") is not True or pick.get("odds_source") != "draftkings"
            or not isinstance(odds, int) or abs(odds) < 100 or _looks_assumed(pick)
            or observed_quote_timing({"market_retrieved_at": quote}, published_at=now,
                                     start_at=pick.get("game_start_time"))):
        return None
    if team:
        # Earlier team forecasts only recorded the selected price.
        if (pick.get("side") not in {"home", "away"} or not pick.get("team")
                or pick.get("mean_source") != ("nhl_form_final_goals" if refit else "nhl_standings_goals_for")):
            return None
    elif not isinstance(other, int) or abs(other) < 100:
        return None

    required = american_implied_probability(odds)
    # Pushes return the stake. Solve p / implied + push - 1 >= 5% using
    # the published four-decimal inputs, including the exact boundary.
    points = round(p * 10_000)
    target = 10_500 - round(push * 10_000)
    if 2 * points >= target:
        limit = max(-125, -(100 * points // (target - points)))
    else:
        limit = (100 * (target - points) + points - 1) // points
    passes = odds >= limit
    return {
        "rule": RULE, "market": market, "line": line, "direction": direction,
        "side": pick.get("side"), "team": pick.get("team"), "quoted_at": quote,
        "odds": odds, "opposite_odds": other, "probability": p, "push_probability": push,
        "break_even": required, "expected_value": round(p / required + push - 1, 8),
        "worst_odds": limit, "passes_filter": passes, "units": 0,
        "shortlisted": passes and not team and pick.get("shadow_decision") in {"BET", "LEAN"},
    }


def attach_total_prices(bucket: dict[str, Any], *, now: datetime) -> None:
    for pick in bucket.get("picks") or []:
        if isinstance(pick, dict) and (price := total_price(pick, now=now)):
            pick.update(total_price=price, price_verified=True,
                        market_odds_captured_at=pick["market_retrieved_at"])
