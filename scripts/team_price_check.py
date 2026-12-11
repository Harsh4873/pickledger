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

A call that fails becomes a PASS. The check never turns a PASS into a call, and
it never touches player props, team totals, NHL game totals, started games
or settled rows.

It runs after calibration, so the immutable first-publication snapshot each
row carries (which the frozen staking evaluations read) still records the
model's own call. The model's fields are stored on the row the first time, so
a later refresh with a better price restores the call.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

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
