"""Observe NHL moneyline prices without changing the frozen forecast or stake."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from scripts.devig import american_implied_probability, two_sided_no_vig
from scripts.market_odds import _looks_assumed
from scripts.price_clock import observed_quote_timing

RULE = "nhl_ml_winner_above_price_v1"


def moneyline_price(pick: dict[str, Any], *, now: datetime) -> dict[str, Any] | None:
    """Require a complete, timely pair and the actual projected winner."""
    side = pick.get("side")
    p = pick.get("probability")
    odds, other = pick.get("odds"), pick.get("opposite_odds")
    if (pick.get("sport") != "NHL" or pick.get("market") != "h2h" or pick.get("season_type") != "REG"
            or pick.get("probability_source") != "nhl_poisson_market_blend"
            or not (pick.get("features") or {}).get("evidence_ok")
            or str(pick.get("result") or "pending").lower() != "pending"
            or side not in {"home", "away"} or not pick.get("team") or pick["team"] != pick.get(f"{side}_team")
            or not isinstance(p, (float, int)) or not 0.5 < p < 1 or p != round(p, 4)
            or pick.get("market_priced") is not True or pick.get("odds_source") != "draftkings"
            or any(not isinstance(o, int) or abs(o) < 100 for o in (odds, other))
            or _looks_assumed(pick)):
        return None
    quote = pick.get("market_retrieved_at")
    if observed_quote_timing({"market_retrieved_at": quote}, published_at=now, start_at=pick.get("game_start_time")):
        return None
    # Don't pair a new price with a forecast calculated from an earlier book.
    if round(two_sided_no_vig(odds, other), 4) != pick.get("market_probability"):
        return None
    required = american_implied_probability(odds)
    # The forecast is published to four places. Use integer arithmetic to
    # exclude an exact break-even tie from the worst acceptable price.
    points = round(p * 10_000)
    limit = -((100 * points - 1) // (10_000 - points))
    return {
        "rule": RULE, "team": pick["team"], "side": side,
        "odds": odds, "opposite_odds": other, "probability": p,
        "above_price": p > required, "break_even": required,
        "expected_value": round(p / required - 1, 8), "worst_odds": limit, "units": 0,
    }


def attach_moneyline_prices(bucket: dict[str, Any], *, now: datetime) -> None:
    """Annotate newly generated rows before merging any retained offers."""
    for pick in bucket.get("picks") or []:
        if not isinstance(pick, dict):
            continue
        price = moneyline_price(pick, now=now)
        if price:
            pick.update(moneyline_price=price, price_verified=True,
                        market_odds_captured_at=pick["market_retrieved_at"])
