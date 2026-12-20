"""Price check for the MLS, NHL, college football and NFL game picks.

These models published BET/LEAN from their own probability alone. Over the
2026 season their game picks went 474-523 for -86u at the prices taken: they
did not disagree with the market by enough to beat the vig. This check keeps a
model's BET/LEAN only when it still pays at the posted price, using the same
rule as the NBA winner check (``scripts.nba_linked_margin``):

* the model's probability is blended with the no-vig price, model weight 0.25
  on the log-odds scale, because the market has been the better forecaster;
* a probability more than 12 points away from the no-vig price is treated as a
  model error, not an edge;
* the blend must beat the break-even of the posted price.

NFL research spreads and moneylines are priced separately before the initial
snapshot. They show a zero-unit LEAN whenever the published forecast beats
the exact quoted price. The blended check only downgrades calls and skips
these research rows. Neither check touches player props, team totals, NHL
game totals, started games or settled rows.

The blended check runs after calibration, so the immutable first-publication snapshot each
row carries (which the frozen staking evaluations read) still records the
model's own call. The model's fields are stored on the row the first time, so
a later refresh with a better price restores the call.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from scripts.devig import two_sided_no_vig
from scripts.market_odds import _looks_assumed
from scripts.price_clock import observed_quote_timing
from scripts.nba_linked_margin import (
    NBA_MAX_PRICE_GAP,
    NBA_MODEL_WEIGHT,
    _american,
    _number,
    _parse_time,
    blended_probability,
    break_even,
)

PRICE_CHECK_MODEL_KEYS = ("mls", "nhl", "cfb", "nfl")
GAME_MARKETS = {"moneyline", "h2h", "spread", "total", "totals"}
# The owner turned the check off for NHL totals: on held-out dates it took
# them from +13.2u on 80 calls to -3.9u on 32.
EXEMPT = {("nhl", "total"), ("nhl", "totals")}
MODEL_WEIGHT = NBA_MODEL_WEIGHT
MAX_PRICE_GAP = NBA_MAX_PRICE_GAP
_CALL_FIELDS = (
    "decision", "units", "decision_reason", "source_decision", "source_units",
    "source_decision_reason", "shadow_decision", "shadow_units", "staking_policy",
)
_STORE = "price_check_model_call"


def _market(pick: dict[str, Any]) -> str:
    return str(pick.get("market") or pick.get("market_type") or "").strip().lower()


def _model_call(pick: dict[str, Any]) -> str:
    decision = str(pick.get("decision") or "").upper()
    if decision in {"BET", "LEAN"}:
        return decision
    held = str(pick.get("source_decision") or pick.get("shadow_decision") or "").upper()
    return held if held in {"BET", "LEAN"} else ""


def apply_nfl_side_prices(picks: list[dict[str, Any]], *, now: datetime) -> None:
    """Price research forecasts at generation and again after the sportsbook attach."""
    for pick in picks:
        if not isinstance(pick, dict) or _market(pick) not in {"h2h", "moneyline", "spread"}:
            continue
        if pick.get("scope") == "player" or str(pick.get("season_type")).lower() in {"pre", "preseason", "exhibition"}:
            continue
        if str(pick.get("result") or "pending").lower() != "pending":
            continue
        start = _parse_time(pick.get("game_start_time") or pick.get("start_time"))
        if start is None or start <= now:
            continue
        # A validated segment call still goes through the ordinary stake checks.
        if pick.get("decision_basis") != "nfl_side_price" and (
            _model_call(pick) or _STORE in pick or not str(pick.get("decision_reason")).startswith("research_only")
        ):
            continue

        probability = _number(pick.get("probability"))
        odds = _american(pick.get("odds"))
        opposite = _american(pick.get("opposite_odds"))
        line = _number(pick.get("line"))
        timing = observed_quote_timing(pick, published_at=now, start_at=start)
        threshold = gap = ev = None
        if probability is None or not 0 < probability < 1:
            reason = "invalid_probability"
        elif pick.get("market_priced") is not True or odds is None or _looks_assumed(pick):
            reason = "no_posted_price"
        elif opposite is None or _american(pick.get("selected_odds", odds)) != odds:
            reason = "no_two_sided_price"
        elif _market(pick) == "spread" and (line is None or line != _number(pick.get("market_line"))):
            reason = "line_mismatch"
        elif timing:
            reason = timing
        else:
            threshold = break_even(odds)
            gap = probability - threshold
            push = (_number(pick.get("push_probability")) or 0) if pick.get("probability_conditional_on_no_push") else 0
            ev = (probability / threshold - 1) * (1 - push)
            reason = "positive_expected_value" if gap > 0 else "no_positive_expected_value"
            # Keep the separate no-vig comparison consistent with the same pair.
            fair = two_sided_no_vig(odds, opposite)
            pick.update(market_probability=round(fair, 4), market_implied_probability=round(fair, 4),
                        edge=round((probability - fair) * 100, 2))

        decision = "LEAN" if gap is not None and gap > 0 else "PASS"
        reason = f"price_check:{reason}"
        pick.update(
            decision_basis="nfl_side_price", decision=decision, units=0, actionability="research",
            source_decision=decision, source_units=0, source_decision_reason=reason,
            decision_reason=reason, price_check_reason=reason,
            market_break_even_probability=threshold,
            price_check_edge=round(gap * 100, 6) if gap is not None else None,
            expected_value=round(ev, 6) if ev is not None else None,
        )
        for key in ("shadow_decision", "shadow_units", "staking_policy"):
            pick.pop(key, None)


def price_check(pick: dict[str, Any]) -> tuple[bool, str, float | None, float | None]:
    """(keeps the call, reason, blended probability, edge vs break-even)."""
    if pick.get("market_priced") is not True:
        return False, "price_check:no_posted_price", None, None
    selected = _american(pick.get("selected_odds"))
    if selected is None:
        selected = _american(pick.get("odds"))
    fair = _number(pick.get("market_no_vig_selected_probability"))
    opposite = _american(pick.get("opposite_odds"))
    if fair is None and selected is not None and opposite is not None:
        fair = break_even(selected) / (break_even(selected) + break_even(opposite))
    probability = _number(pick.get("raw_probability"))
    if probability is None:
        probability = _number(pick.get("probability"))
    if selected is None or fair is None or probability is None or not 0 < fair < 1:
        return False, "price_check:no_two_sided_price", None, None
    blended = blended_probability(probability, fair, MODEL_WEIGHT)
    edge = blended - break_even(selected)
    if abs(probability - fair) > MAX_PRICE_GAP:
        return False, "price_check:model_too_far_from_price", blended, edge
    if edge <= 0:
        return False, "price_check:no_positive_expected_value", blended, edge
    return True, "price_check:positive_expected_value", blended, edge


def _restore(pick: dict[str, Any], stored: dict[str, Any]) -> None:
    for field in _CALL_FIELDS:
        if stored.get(field) is None:
            pick.pop(field, None)
        else:
            pick[field] = stored[field]


def apply_team_price_check(payload: dict[str, Any], *, now: datetime | None = None) -> dict[str, int]:
    clock = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    models = payload.get("models") if isinstance(payload.get("models"), dict) else {}
    summary = {"checked": 0, "kept": 0, "passed": 0}
    for model_key in PRICE_CHECK_MODEL_KEYS:
        bucket = models.get(model_key)
        if not isinstance(bucket, dict):
            continue
        for pick in bucket.get("picks") or []:
            if not isinstance(pick, dict) or _market(pick) not in GAME_MARKETS:
                continue
            if str(pick.get("result") or "").strip().lower() in {"win", "loss", "push"}:
                continue
            start = _parse_time(pick.get("game_start_time") or pick.get("start_time"))
            if start is None or start <= clock:
                continue
            if model_key == "nfl" and pick.get("decision_basis") == "nfl_side_price":
                continue
            # NHL v3 selected and priced the forecast using this exact pair.
            # The generic market blend would count the same evidence twice.
            if model_key == "nhl" and pick.get("probability_source") == "nhl_poisson_market_blend":
                continue
            stored = pick.get(_STORE)
            if (model_key, _market(pick)) in EXEMPT:
                # Put back anything an earlier refresh demoted, then leave it alone.
                if isinstance(stored, dict):
                    _restore(pick, stored)
                    for field in (_STORE, "price_check_reason", "market_blended_probability", "price_check_edge"):
                        pick.pop(field, None)
                continue
            if not isinstance(stored, dict):
                if not _model_call(pick):
                    continue
                stored = pick[_STORE] = {field: pick.get(field) for field in _CALL_FIELDS}
            summary["checked"] += 1
            keep, reason, blended, edge = price_check(pick)
            pick["price_check_reason"] = reason
            pick["market_blended_probability"] = None if blended is None else round(blended, 4)
            pick["price_check_edge"] = None if edge is None else round(edge * 100, 2)
            if keep:
                # Restore the model's own call (a better price can bring it back).
                _restore(pick, stored)
                summary["kept"] += 1
                continue
            pick.update(
                decision="PASS", units=0, decision_reason=reason,
                source_decision="PASS", source_units=0, source_decision_reason=reason,
            )
            for field in ("shadow_decision", "shadow_units", "staking_policy"):
                pick.pop(field, None)
            summary["passed"] += 1
    return summary
