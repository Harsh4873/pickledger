from __future__ import annotations

import copy
from datetime import datetime, timezone

import pytest

from scripts import nba_linked_margin as linked

NOW = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)
TIP = "2026-12-12T00:30Z"


def nba_new_row(**overrides):
    row = {
        "source": "NBA New",
        "sport": "NBA",
        "team": "Celtics",
        "home_team": "Pistons",
        "away_team": "Celtics",
        "pick": "Celtics ML (Celtics @ Pistons)",
        "predicted_spread": 2.0,
        "probability": 0.64,
        "prob": 0.64,
        "raw_probability": 0.64,
        "decision": "BET",
        "units": 0.81,
        "raw_decision": "BET",
        "raw_units": 0.81,
        "source_decision": "BET",
        "shadow_decision": "BET",
        "game_start_time": TIP,
        "start_time": TIP,
        "certification_timing": {"data_as_of": "2026-12-11T10:00:00Z"},
    }
    row.update(overrides)
    return row


def payload(*rows):
    bucket = {"picks": list(rows)}
    return {"models": {"nba": bucket}, "nba": bucket}


def sim_margin(home="Pistons", away="Celtics", home_margin=-6.0, tip=TIP):
    return {linked._game_key(home, away, tip): {"home_margin": home_margin, "title": "Celtics -4.5"}}


def price(row, *, home, away):
    row.update(market_home_odds=home, market_away_odds=away, market_priced=True)
    is_home = row["team"] == row["home_team"]
    row["selected_odds"], row["opposite_odds"] = (home, away) if is_home else (away, home)
    return row


def test_simulator_projection_is_read_as_home_margin():
    margins = linked.simulator_margins([
        {"category": "spread", "projectionLabel": "Model spread DET +3.5", "tip": TIP,
         "settle": {"home": "DET", "away": "BOS"}, "title": "BOS -1.5"},
        {"category": "spread", "projectionLabel": "Model spread NY -2", "tip": TIP,
         "settle": {"home": "CHA", "away": "NY"}},
        {"category": "total", "projectionLabel": "Model total 221", "settle": {"home": "LAL", "away": "MEM"}},
    ])
    assert margins[linked._game_key("Pistons", "Celtics", TIP)]["home_margin"] == -3.5
    # The Knicks (away) projected to win by 2 is a home margin of -2.
    assert margins[linked._game_key("Hornets", "Knicks", TIP)]["home_margin"] == -2.0
    assert len(margins) == 2


def test_winner_follows_the_shared_margin_and_flips_when_it_crosses_zero():
    row = nba_new_row(predicted_spread=1.0)  # NBA New: Celtics by 1 (home margin -1)
    data = payload(row)
    summary = linked.link_nba_winner_to_margin(data, sim_margin(home_margin=+5.0), now=NOW)
    # Shared home margin (-1 + 5) / 2 = +2, so the Pistons are the winner.
    assert summary == {"linked": 1, "with_simulator": 1, "flipped": 1, "duplicates_dropped": 0}
    assert row["team"] == "Pistons"
    assert row["pick"] == "Pistons ML (Celtics @ Pistons)"
    assert row["predicted_spread"] == 2.0
    assert row["probability"] == pytest.approx(linked.margin_probability(2.0), abs=1e-4)
    assert row["shared_margin"]["nba_new_home_margin"] == -1.0
    assert row["nba_new_original"]["team"] == "Celtics"


def test_probability_always_matches_the_margin_even_without_simulator():
    row = nba_new_row(predicted_spread=0.5, probability=0.679)
    linked.link_nba_winner_to_margin(payload(row), {}, now=NOW)
    assert row["team"] == "Celtics"
    assert row["probability"] == pytest.approx(0.516, abs=1e-3)


def test_link_is_idempotent_and_restarts_from_the_original_output():
    row = nba_new_row(predicted_spread=1.0)
    data = payload(row)
    sim = sim_margin(home_margin=+5.0)
    linked.link_nba_winner_to_margin(data, sim, now=NOW)
    once = copy.deepcopy(row)
    linked.link_nba_winner_to_margin(data, sim, now=NOW)
    assert row == once


def test_started_and_settled_games_are_never_touched():
    started = nba_new_row(game_start_time="2026-12-11T01:00Z", start_time="2026-12-11T01:00Z")
    settled = nba_new_row(result="win", home_team="Heat", away_team="Bulls",
                          team="Bulls", pick="Bulls ML (Bulls @ Heat)")
    before = copy.deepcopy([started, settled])
    linked.link_nba_winner_to_margin(payload(started, settled), {}, now=NOW)
    linked.price_check_nba_winner(payload(started, settled), now=NOW)
    assert [started, settled] == before


def test_a_side_change_leaves_one_row_per_game():
    old = nba_new_row(certification_timing={"data_as_of": "2026-12-11T08:00:00Z"},
                      team="Pistons", pick="Pistons ML (Celtics @ Pistons)")
    new = nba_new_row()
    other = {"source": "NBA Props", "pick": "Cade Cunningham over 25.5 points"}
    data = payload(old, new, other)
    summary = linked.link_nba_winner_to_margin(data, {}, now=NOW)
    assert summary["duplicates_dropped"] == 1
    assert data["models"]["nba"]["picks"] == [new, other]
    assert data["nba"]["picks"] is data["models"]["nba"]["picks"]


def test_flip_points_side_prices_at_the_new_team_and_drops_the_old_snapshot():
    row = price(nba_new_row(predicted_spread=1.0, pregame_snapshot={"team": "Celtics"}), home=150, away=-180)
    linked.link_nba_winner_to_margin(payload(row), sim_margin(home_margin=+5.0), now=NOW)
    assert row["team"] == "Pistons"
    assert (row["selected_odds"], row["opposite_odds"]) == (150, -180)
    assert "pregame_snapshot" not in row


def test_spread_and_winner_picks_can_no_longer_contradict():
    # The reported case: Simulator takes the underdog at +4.5 because it
    # projects that team to lose by about 3, while NBA New called it to win.
    row = nba_new_row(team="Celtics", predicted_spread=1.5)  # NBA New: Celtics win
    sim = sim_margin(home_margin=+3.0)  # Simulator: Pistons by 3, takes Celtics +4.5
    linked.link_nba_winner_to_margin(payload(row), sim, now=NOW)
    # Shared margin (-1.5 + 3) / 2 = +0.75: the winner is the team Simulator
    # also projects to win, so "Celtics +4.5" and "Pistons ML" agree.
    assert row["team"] == "Pistons"


@pytest.mark.parametrize(
    "spread, home_odds, away_odds, expected",
    [
        (2.0, 150, -180, "PASS"),   # Celtics -180: margin view does not beat the price
        (7.0, 170, -180, "LEAN"),   # Celtics by 7 (p .71) vs no-vig .63: small edge left after the vig
        (8.0, 150, -180, "PASS"),   # p .74 vs no-vig .62: more than 12 points apart
        (14.0, 150, -180, "PASS"),  # p .87 vs .62: too far from the price, treated as model error
    ],
)
def test_price_check(spread, home_odds, away_odds, expected):
    row = nba_new_row(predicted_spread=spread)
    data = payload(row)
    linked.link_nba_winner_to_margin(data, {}, now=NOW)
    price(row, home=home_odds, away=away_odds)
    linked.price_check_nba_winner(data, now=NOW)
    assert row["decision"] == expected
    assert row["raw_decision"] == expected
    assert row["source_decision"] == expected
    assert row["decision_basis"] == "shared_margin_price_check"
    if expected == "PASS":
        assert row["units"] == 0
        assert "shadow_decision" not in row
    else:
        assert row["shadow_decision"] == expected


def test_no_two_sided_price_means_no_bet():
    row = nba_new_row()
    data = payload(row)
    linked.link_nba_winner_to_margin(data, {}, now=NOW)
    linked.price_check_nba_winner(data, now=NOW)
    assert row["decision"] == "PASS"
    assert row["decision_reason"] == "price_check:no_two_sided_price"


def test_missing_simulator_ledger_is_not_an_error(tmp_path):
    assert linked.load_simulator_margins(tmp_path / "missing.json") == {}


def test_models_split_on_the_winner_means_no_winner_call():
    # NBA New: Celtics by 6. Simulator: Pistons by 2. Shared margin: Celtics by 2,
    # the other side from Simulator, so the row shows Simulator's side as a
    # coin flip and is not a call.
    row = nba_new_row(predicted_spread=6.0)
    data = payload(row)
    linked.link_nba_winner_to_margin(data, sim_margin(home_margin=+2.0), now=NOW)
    assert row["team"] == "Pistons"
    assert row["probability"] == 0.5
    assert row["shared_margin"]["home_margin"] == -2.0
    assert row["shared_margin"]["models_split_on_winner"] is True
    price(row, home=170, away=-180)
    linked.price_check_nba_winner(data, now=NOW)
    assert row["decision"] == "PASS"
    assert row["decision_reason"] == "price_check:models_split_on_winner"
