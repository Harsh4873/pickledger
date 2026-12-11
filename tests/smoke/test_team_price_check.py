from __future__ import annotations

import copy
from datetime import datetime, timezone

import pytest

from scripts.team_price_check import apply_team_price_check, price_check

NOW = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)
LATER = "2026-12-12T00:00Z"


def game_pick(**overrides):
    pick = {
        "source": "NHL Model",
        "market": "h2h",
        "pick": "Boston Bruins ML",
        "probability": 0.56,
        "raw_probability": 0.56,
        "decision": "PASS",
        "source_decision": "LEAN",
        "shadow_decision": "LEAN",
        "shadow_units": 0.25,
        "staking_policy": "awaiting_approved_holdout",
        "decision_reason": "awaiting_approved_holdout",
        "odds": 102,
        "opposite_odds": -118,
        "market_priced": True,
        "game_start_time": LATER,
        "pregame_snapshot": {"decision": "PASS", "source_decision": "LEAN"},
    }
    pick.update(overrides)
    return pick


def payload(model_key, *picks):
    return {"models": {model_key: {"picks": list(picks)}}}


def test_a_call_that_still_pays_at_the_price_is_kept():
    # +102 / -118: no-vig .484 for the pick, model .56, break-even .495.
    pick = game_pick()
    before = copy.deepcopy(pick)
    summary = apply_team_price_check(payload("nhl", pick), now=NOW)
    assert summary == {"checked": 1, "kept": 1, "passed": 0}
    for field in ("decision", "source_decision", "shadow_decision", "staking_policy"):
        assert pick[field] == before[field]
    assert pick["price_check_reason"] == "price_check:positive_expected_value"


def test_a_call_that_does_not_beat_the_vig_becomes_a_pass():
    pick = game_pick(odds=-150, opposite_odds=130, probability=0.62, raw_probability=0.62)
    apply_team_price_check(payload("nhl", pick), now=NOW)
    assert (pick["decision"], pick["units"], pick["source_decision"]) == ("PASS", 0, "PASS")
    assert "shadow_decision" not in pick and "staking_policy" not in pick
    assert pick["price_check_reason"] == "price_check:no_positive_expected_value"
    # The first-publication snapshot (read by the frozen staking evaluations) is untouched.
    assert pick["pregame_snapshot"] == {"decision": "PASS", "source_decision": "LEAN"}


def test_a_better_price_on_the_next_refresh_restores_the_call():
    pick = game_pick(odds=-150, opposite_odds=130, probability=0.62, raw_probability=0.62)
    data = payload("nhl", pick)
    apply_team_price_check(data, now=NOW)
    assert pick["source_decision"] == "PASS"
    pick.update(odds=-115, opposite_odds=-105)
    apply_team_price_check(data, now=NOW)
    assert (pick["decision"], pick["source_decision"], pick["shadow_decision"]) == ("PASS", "LEAN", "LEAN")


def test_check_is_idempotent():
    pick = game_pick(odds=-150, opposite_odds=130, probability=0.62, raw_probability=0.62)
    data = payload("nhl", pick)
    apply_team_price_check(data, now=NOW)
    once = copy.deepcopy(pick)
    apply_team_price_check(data, now=NOW)
    assert pick == once


def test_far_from_the_price_is_treated_as_model_error():
    keep, reason, _, _ = price_check(game_pick(probability=0.70, raw_probability=0.70))
    assert (keep, reason) == (False, "price_check:model_too_far_from_price")


def test_no_posted_price_is_a_pass():
    pick = game_pick(market="spread", market_priced=False)
    apply_team_price_check(payload("mls", pick), now=NOW)
    assert pick["decision"] == "PASS"
    assert pick["price_check_reason"] == "price_check:no_posted_price"


def test_three_way_soccer_price_uses_the_stored_no_vig():
    pick = game_pick(source="MLS Model", market="moneyline", decision="BET", source_decision="BET",
                     odds=240, opposite_odds=None, market_no_vig_selected_probability=0.29,
                     probability=0.33, raw_probability=0.33)
    keep, _, _, edge = price_check(pick)
    assert keep and edge == pytest.approx(0.0057, abs=5e-4)


def test_pass_rows_props_started_and_settled_rows_are_left_alone():
    pass_row = game_pick(decision="PASS", source_decision=None, shadow_decision=None, odds=-200, opposite_odds=170)
    prop = game_pick(market="player_props", odds=-200, opposite_odds=None)
    started = game_pick(game_start_time="2026-12-11T01:00Z", odds=-200, opposite_odds=170)
    settled = game_pick(result="loss", odds=-200, opposite_odds=170)
    rows = [pass_row, prop, started, settled]
    before = copy.deepcopy(rows)
    summary = apply_team_price_check(payload("nhl", *rows), now=NOW)
    assert summary["checked"] == 0
    assert rows == before


def test_other_models_are_not_checked():
    pick = game_pick(odds=-150, opposite_odds=130, probability=0.62, raw_probability=0.62)
    apply_team_price_check(payload("mlb_new", pick), now=NOW)
    assert pick["source_decision"] == "LEAN"


def test_nhl_totals_are_exempt_and_an_earlier_demotion_is_undone():
    pick = game_pick(market="totals", pick="Under 6.5", odds=-150, opposite_odds=130,
                     probability=0.62, raw_probability=0.62)
    data = payload("nhl", pick)
    before = copy.deepcopy(pick)
    assert apply_team_price_check(data, now=NOW)["checked"] == 0
    assert pick == before
    # A row an earlier refresh demoted gets its call back.
    demoted = copy.deepcopy(before)
    demoted.update(price_check_model_call={"decision": "PASS", "source_decision": "LEAN", "shadow_decision": "LEAN",
                                           "shadow_units": 0.25, "staking_policy": "awaiting_approved_holdout",
                                           "decision_reason": "awaiting_approved_holdout"},
                   decision="PASS", source_decision="PASS", price_check_reason="price_check:no_positive_expected_value")
    demoted.pop("shadow_decision")
    apply_team_price_check(payload("nhl", demoted), now=NOW)
    assert demoted["source_decision"] == "LEAN" and demoted["shadow_decision"] == "LEAN"
    assert "price_check_model_call" not in demoted and "price_check_reason" not in demoted


def test_other_totals_are_still_checked():
    pick = game_pick(source="CFB Total", market="totals", odds=-150, opposite_odds=130,
                     probability=0.62, raw_probability=0.62)
    apply_team_price_check(payload("cfb", pick), now=NOW)
    assert pick["source_decision"] == "PASS"
