from copy import deepcopy
from datetime import datetime, timezone
import json

import pytest

from NBAPredictionModel import score_margin as model
from scripts.nba_linked_margin import link_nba_winner_to_margin, price_check_nba_winner
from scripts.model_stake_policy import apply_stake_policy
from scripts.retrain_nba import forward, paired_price
from scripts.team_prop_pregame_ledger import capture_team_prop_pregame_snapshots, load_team_prop_pregame_ledger

NOW = datetime(2026, 12, 20, 16, tzinfo=timezone.utc)
DAY = "2026-12-20"
TIP = "2026-12-21T00:00:00Z"


def game(**changes):
    row = dict(source="NBA New", sport="NBA", market="h2h", team="Wizards", date=DAY,
               pick="Wizards ML (Wizards @ Celtics)", home_team="Celtics", away_team="Wizards",
               predicted_spread=4., probability=.65, start_time=TIP, game_start_time=TIP,
               prediction_model_version="nba:test", decision="BET", units=1,
               certification_timing={"trusted": True, "published_at": NOW.isoformat(), "data_as_of": NOW.isoformat()})
    return {**row, **changes}


def payload(*picks):
    return {"date": DAY, "publishedAt": NOW.isoformat(), "models": {"nba": {"ok": True, "picks": list(picks)}}}


def test_launch_fit_reproducible_and_forward_only():
    artifact = json.loads(model.ARTIFACT.read_text())
    games = model.read_games()
    assert artifact == model.fit(games, "2026-12-18")
    assert artifact["games"] == 408 and len(artifact["ratings"]) == 30
    assert model.for_slate("2026-12-19")[0] is None
    assert model.for_slate("2027-10-31")[0] is None
    assert model.projection(artifact, set(), "2026-12-19", "Celtics", "Nets") is None
    assert model.projection(artifact, set(), DAY, "Expansion", "Nets") is None


def test_ridge_uses_only_prior_finals_and_rest_uses_schedule_only():
    games = [model.Game("2026-12-10", "A", "B", 12), model.Game("2026-12-11", "B", "A", -10)]
    learned = model.fit(games, "2026-12-18")
    assert learned["ratings"]["A"] > 0 > learned["ratings"]["B"]
    recent = [model.Game("2026-12-18", "A", "B", None), model.Game("2026-12-19", "A", "C", 100)]
    assert learned == model.fit(games + recent, "2026-12-18")
    home = model.projection(learned, model.schedule(recent), DAY, "A", "B")
    assert home["rest"] == pytest.approx(learned["home_b2b"], abs=.0001)
    assert home["home_margin"] < model.projection(learned, set(), DAY, "A", "B")["home_margin"]


def test_missing_or_invalid_fit_does_not_drop_forecasts(monkeypatch, tmp_path):
    invalid = tmp_path / "margin.json"
    invalid.write_text("{}")
    monkeypatch.setattr(model, "ARTIFACT", invalid)
    model._load.cache_clear()
    try:
        pick = game()
        data = payload(pick)
        link_nba_winner_to_margin(data, {}, now=NOW)
        assert pick["predicted_spread"] == 4 and "nba_margin_fit" not in pick
        assert pick["team"] == "Wizards"
    finally:
        model._load.cache_clear()


def test_retrained_winner_reselects_prices_preserves_original_and_ledgers(tmp_path):
    pick = game(odds=190, selected_odds=190, opposite_odds=-225, market_priced=True,
                market_home_odds=-225, market_away_odds=190, odds_source="posted_market",
                market_updated_at=NOW.isoformat(), market_odds_captured_at=NOW.isoformat(),
                pregame_snapshot={"team": "Wizards"})
    data = payload(pick)
    link_nba_winner_to_margin(data, {}, now=NOW)
    price_check_nba_winner(data, now=NOW)
    assert pick["team"] == "Celtics" and pick["nba_new_original"]["team"] == "Wizards"
    assert (pick["odds"], pick["opposite_odds"]) == (-225, 190)
    assert pick["prediction_model_version"].endswith(pick["nba_margin_fit"]["fit_id"])
    assert "pregame_snapshot" not in pick
    prior = deepcopy(pick)
    link_nba_winner_to_margin(data, {}, now=NOW)
    price_check_nba_winner(data, now=NOW)
    assert pick == prior
    apply_stake_policy(data, approvals={"approvals": []}, model_keys={"nba"})
    assert pick["units"] == 0
    assert capture_team_prop_pregame_snapshots(data, repo_root=tmp_path)["added"] == 1
    record = load_team_prop_pregame_ledger(tmp_path)["records"][0]
    saved = record["pregame_snapshot"]
    assert forward([record])["pending"] == 1
    assert forward([dict(record, result="win")])["wins"] == 1
    first = dict(record, id="earlier", model_version="nba:previous", published_at=NOW.isoformat())
    later = dict(record, published_at="2026-12-20T16:02Z", result="win")
    assert forward([later, first])["forecasts"] == 0
    assert saved["team"] == pick["team"] and saved["nba_margin_fit"] == pick["nba_margin_fit"]


def test_no_price_stale_price_and_started_games_keep_all_predictions():
    no_price = game(predicted_spread=None)
    stale = game(team="Bucks", away_team="Bucks", home_team="Pistons", pick="Bucks ML (Bucks @ Pistons)",
                 market_priced=True, market_updated_at="2026-12-18T11:00Z", odds_source="posted_market",
                 odds=-115, selected_odds=-115, opposite_odds=105)
    started = game(game_start_time=NOW.isoformat())
    settled = game(result="win")
    frozen = deepcopy([started, settled])
    data = payload(no_price, stale, started, settled)
    link_nba_winner_to_margin(data, {}, now=NOW)
    price_check_nba_winner(data, now=NOW)
    assert [started, settled] == frozen
    assert len(data["models"]["nba"]["picks"]) == 4
    for row in (no_price, stale):
        assert row["nba_margin_fit"]["games"] > 0
        assert row["probability"] >= .5 and row["decision"] == "PASS" and row["units"] == 0


def test_replay_never_borrows_the_opposite_price_from_a_different_quote():
    pick = game(odds=190, opposite_odds=-225, market_away_odds=190, market_home_odds=-225,
                odds_source="posted_market", market_priced=True, market_updated_at=NOW.isoformat())
    assert paired_price(pick, NOW, TIP)[:2] == (-225, 190)
    assert paired_price(dict(pick, opposite_odds=-220), NOW, TIP) is None
    assert paired_price(dict(pick, pick="Wizards -4 (Wizards @ Celtics)"), NOW, TIP) is None
    assert paired_price(dict(pick, market_updated_at=TIP), NOW, TIP) is None
