from dataclasses import replace

import pytest

from scripts.replay_sport_prices import Offer, estimate, first_offers, report, team_offer


def record(**changes):
    snap = dict(pick="A ML (A @ B)", odds=-120, odds_source="posted_market",
                market_updated_at="2026-10-01T15:58:00Z")
    raw = dict(model_key="cfb", market="h2h", game_id="1", slate_date="2026-10-01",
               published_at="2026-10-01T16:00:00Z", data_as_of="2026-10-01T15:59:00Z",
               game_start_time="2026-10-01T17:00:00Z", displayed_probability=.6,
               certification=dict(certified=True, immutable=True, pregame=True),
               financial_eligible=True, pick=snap["pick"], pregame_snapshot=snap,
               price=dict(odds=-120, market_priced=True, odds_source="posted_market"), result="win")
    return {**raw, **changes}


def test_same_quote_can_borrow_clock_but_changed_price_cannot():
    row = record()
    assert team_offer(row).selected
    price = dict(row["price"], odds=-110)
    assert team_offer(record(price=price)) is None
    assert team_offer(record(price=dict(price, market_updated_at="2026-10-01T15:59Z"))).odds == -110


@pytest.mark.parametrize("bad", [
    dict(financial_eligible=False), dict(certification={}), dict(pick="B ML (A @ B)"),
    dict(published_at="2026-10-01T17:00Z"), dict(settlement_start_time="2026-10-01T16:00Z"),
    dict(data_as_of="2026-10-01T16:01Z"), dict(market="spread"),
    dict(price=dict(record()["price"], line_source="whole_game_moneyline_proxy")),
    dict(price=dict(record()["price"], market_updated_at="2026-09-30T15:00Z")),
    dict(price=dict(record()["price"], odds_source="assumed")),
])
def test_untrusted_or_malformed_offers_rejected(bad):
    assert team_offer(record(**bad)) is None


def test_dedup_before_results_and_price_screen_keeps_subjects_separate():
    first = team_offer(record(result="pending", displayed_probability=.51))
    later = replace(first, published="2026-10-01T16:03:00+00:00", result="win", ev=.1)
    assert first_offers([later, first]) == [first]
    assert report([first])["settled"] == 0
    assert len(first_offers([replace(first, subject=team) for team in ("A", "B")])) == 2
    assert not replace(later, probability=.5).selected
    assert not replace(later, ev=0).selected


def test_ev_and_grading_respect_push_conventions():
    assert estimate("mls", "total", .6, 100, 2, .2) == pytest.approx(.16)
    assert estimate("cfb", "totals", .48, 100, 42, .2) == pytest.approx(.16)
    assert estimate("nfl", "spread", .6, -110, -3) is None
    pick = Offer("2026-10-01", "cfb", "totals", "1", "", "t", -110, .05, "push")
    assert pick.selected and pick.profit(5) == 0
    assert not replace(pick, odds=-126).selected
    assert not replace(pick, ev=.04999).selected
    assert replace(pick, odds=101, result="win").profit(5) == pytest.approx(100/104)


def test_shortlist_needs_both_periods_and_survives_price_and_concentration_checks():
    pick = team_offer(record())
    rows = [replace(pick, day=f"2026-10-{i // 4 + 1:02}", event=str(i)) for i in range(32)]
    assert report(rows)["passes"]
    assert not report(rows[:29])["passes"]
    assert not report([replace(r, day="2026-10-01") for r in rows])["passes"]
    assert not report([replace(r, result="loss") if i >= 16 else r for i, r in enumerate(rows)])["passes"]
    fragile = [replace(r, odds=101, result="loss" if i % 2 else "win") for i, r in enumerate(rows)]
    assert report(fragile)["net"] > 0 and not report(fragile)["passes"]
    one_day = [replace(r, odds=900) if i == 0 else replace(r, odds=-120) if i < 16 else r
               for i, r in enumerate(fragile)]
    assert report(one_day)["withoutBest"] < 0 and not report(one_day)["passes"]
