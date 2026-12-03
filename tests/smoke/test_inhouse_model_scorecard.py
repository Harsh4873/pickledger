from __future__ import annotations

import json

from scripts.inhouse_model_scorecard import build_scorecard
from scripts.model_scorecard_stats import clustered_roi_interval


def test_prop_scorecard_uses_first_pregame_publication_and_observed_price(tmp_path):
    snapshots = tmp_path / "snapshots" / "2026-09-24"
    snapshots.mkdir(parents=True)
    base = {
        "id": "prop-1", "date": "2026-09-24", "game_id": "game-1",
        "start_time": "2026-09-24T22:00:00Z", "stat_key": "hits",
        "selection": "Over", "line": 0.5, "probability": 0.60,
        "market_no_vig_selected_probability": 0.52,
        "market_priced": True, "pricing_type": "market",
        "odds_source": "posted_market", "market_updated_at": "2026-09-24T19:00:00Z",
        "odds": -110, "decision": "LEAN", "units": 0.25,
        "ml_model_version": "prop-v1", "result": "pending",
    }
    first = {"generatedAt": "2026-09-24T20:00:00Z", "models": {"mlb_player_props": {"picks": [base]}}}
    later = {"generatedAt": "2026-09-24T21:00:00Z", "models": {"mlb_player_props": {"picks": [
        {**base, "probability": 0.99, "odds": -180, "market_updated_at": "2026-09-24T20:59:00Z"},
    ]}}}
    (snapshots / "a.json").write_text(json.dumps(first))
    (snapshots / "b.json").write_text(json.dumps(later))
    outcomes = {"records": [{"cache_type": "player_props_cache", "result": "win", "pregame_snapshot": {"id": "prop-1"}}]}
    report = build_scorecard({"records": []}, outcomes, tmp_path / "snapshots")
    card = next(c for c in report["scorecards"] if c.get("model_version") == "prop-v1")
    assert card["forecasts"] == 1
    assert card["model"]["brier"] == 0.16
    assert card["market_comparison"]["observed_no_vig"]["brier"] == 0.2304
    assert card["priced_settled_bets"] == 1
    assert card["stake_units"] == 0.25
    assert card["profit_units"] == 0.227273
    assert card["status"] == "insufficient_priced_sample"
    assert report["forward_since"] == "2026-09-22T00:00:00Z"


def test_prop_scorecard_accepts_market_odds_captured_at_as_quote_clock(tmp_path):
    snapshots = tmp_path / "snapshots" / "2026-09-24"
    snapshots.mkdir(parents=True)
    pick = {
        "id": "captured-clock", "date": "2026-09-24", "game_id": "game-1",
        "start_time": "2026-09-24T22:00:00Z", "stat_key": "hits",
        "selection": "Over", "line": 0.5, "probability": 0.60,
        "market_priced": True, "pricing_type": "market",
        "odds_source": "posted_market", "market_odds_captured_at": "2026-09-24T19:00:00Z",
        "odds": -110, "decision": "LEAN", "units": 0.25,
        "ml_model_version": "prop-v1", "result": "pending",
    }
    (snapshots / "a.json").write_text(json.dumps({
        "generatedAt": "2026-09-24T20:00:00Z",
        "models": {"mlb_player_props": {"picks": [pick]}},
    }))
    outcomes = {"records": [{
        "cache_type": "player_props_cache", "result": "win",
        "pregame_snapshot": {"id": "captured-clock"},
    }]}
    report = build_scorecard({"records": []}, outcomes, tmp_path / "snapshots")
    card = next(c for c in report["scorecards"] if c.get("model_version") == "prop-v1")
    assert card["priced_settled_bets"] == 1
    assert card["exclusions"] == {}


def test_prop_scorecard_excludes_assumed_and_post_start_prices(tmp_path):
    snapshots = tmp_path / "snapshots" / "2026-09-24"
    snapshots.mkdir(parents=True)
    picks = [
        {"id": "assumed", "start_time": "2026-09-24T22:00:00Z", "game_id": "g1",
         "stat_key": "rbis", "probability": 0.9, "decision": "BET", "units": 1,
         "odds": -110, "market_priced": True, "odds_source": "user_assumed", "market_updated_at": "2026-09-24T19:00:00Z"},
        {"id": "late", "start_time": "2026-09-24T22:00:00Z", "game_id": "g2",
         "stat_key": "rbis", "probability": 0.9, "decision": "BET", "units": 1,
         "odds": -110, "market_priced": True, "odds_source": "posted_market", "market_updated_at": "2026-09-24T22:10:00Z"},
    ]
    (snapshots / "a.json").write_text(json.dumps({
        "generatedAt": "2026-09-24T21:00:00Z", "models": {"mlb_player_props": {"picks": picks}},
    }))
    outcomes = {"records": [
        {"cache_type": "player_props_cache", "result": "win", "pregame_snapshot": {"id": name}}
        for name in ("assumed", "late")
    ]}
    report = build_scorecard({"records": []}, outcomes, tmp_path / "snapshots")
    card = next(c for c in report["scorecards"] if c.get("market") == "rbis")
    assert card["priced_settled_bets"] == 0
    assert card["exclusions"] == {"assumed_or_proxy_price": 1, "post_start": 1}


def test_roi_interval_clusters_same_game_and_is_deterministic():
    rows = [("game-1", 1.0, 0.9), ("game-1", 1.0, -1.0), ("game-2", 1.0, 0.9)]
    result = clustered_roi_interval(rows, samples=200)
    assert result == clustered_roi_interval(rows, samples=200)
    assert result["event_clusters"] == 2
    assert result["lower_95"] <= result["upper_95"]


def test_shadow_pass_is_graded_without_becoming_a_staked_bet(tmp_path):
    snapshots = tmp_path / "snapshots" / "2026-09-24"
    snapshots.mkdir(parents=True)
    pick = {
        "id": "shadow-1", "date": "2026-09-24", "game_id": "game-1",
        "start_time": "2026-09-24T22:00:00Z", "stat_key": "hits",
        "probability": 0.6, "market_priced": True, "pricing_type": "market",
        "odds_source": "posted_market", "market_updated_at": "2026-09-24T19:00:00Z",
        "odds": -110, "decision": "PASS", "units": 0,
        "shadow_decision": "BET", "shadow_units": 0.5,
        "ml_model_version": "prop-v1",
    }
    (snapshots / "a.json").write_text(json.dumps({
        "publishedAt": "2026-09-24T20:00:00Z",
        "models": {"mlb_player_props": {"picks": [pick]}},
    }))
    outcomes = {"records": [{
        "cache_type": "player_props_cache", "result": "win",
        "pregame_snapshot": {"id": "shadow-1"},
    }]}
    report = build_scorecard({"records": []}, outcomes, tmp_path / "snapshots")
    card = next(c for c in report["scorecards"] if c.get("model_version") == "prop-v1")
    assert card["priced_settled_bets"] == 0
    assert card["shadow_priced_settled"] == 1
    assert card["shadow_stake_units"] == 0.5
    assert card["shadow_profit_units"] == 0.454545


def test_team_scorecard_uses_captured_ledger_quote_instead_of_snapshot_price(tmp_path):
    record = {
        "model_key": "nfl", "model_version": "nfl-v1", "market": "h2h",
        "probability": 0.6, "result": "win", "decision": "BET", "units": 1,
        "snapshot_at": "2026-09-24T20:00:00Z",
        "published_at": "2026-09-24T20:00:00Z",
        "game_start_time": "2026-09-24T22:00:00Z",
        "certification": {"certified": True, "immutable": True, "pregame": True,
                          "financial_eligible": True, "market_benchmark_eligible": True},
        "observed_american_odds": 140,
        "pregame_snapshot": {
            "odds": -110, "pricing_type": "user_assumed",
            "market_updated_at": "2026-09-24T19:00:00Z",
            "market_no_vig_selected_probability": 0.8,
        },
        "price": {
            "odds": 140, "pricing_type": "market", "odds_source": "sportsbook_observed",
            "market_updated_at": "2026-09-24T19:58:00Z",
            "market_no_vig_selected_probability": 0.42,
        },
    }

    report = build_scorecard({"records": [record]}, {"records": []}, tmp_path / "snapshots")
    card = next(c for c in report["scorecards"] if c.get("model_key") == "nfl" and c.get("market") == "h2h")

    assert card["profit_units"] == 1.4
    assert card["market_comparison"]["observed_market_brier"] == 0.3364
    assert card["market_comparison"]["probability_sources"] == {"observed_no_vig": 1}


def test_prop_scorecard_matches_reused_id_by_market_side(tmp_path):
    snapshots = tmp_path / "snapshots" / "2026-09-24"
    snapshots.mkdir(parents=True)
    base = {
        "id": "same-player-market-id", "date": "2026-09-24", "game_id": "game-1",
        "player_id": "player-1", "stat_key": "hits", "line": 0.5,
        "start_time": "2026-09-24T22:00:00Z", "probability": 0.6,
        "market_priced": True, "pricing_type": "market", "odds_source": "posted_market",
        "market_updated_at": "2026-09-24T19:00:00Z", "odds": -110,
        "ml_model_version": "prop-v1", "result": "pending",
    }
    over = {**base, "selection": "Over", "decision": "BET", "units": 1}
    under = {**base, "selection": "Under", "decision": "PASS", "units": 0}
    (snapshots / "a.json").write_text(json.dumps({
        "generatedAt": "2026-09-24T20:00:00Z",
        "models": {"mlb_player_props": {"picks": [over, under]}},
    }))
    outcomes = {"records": [
        {"cache_type": "player_props_cache", "model_key": "mlb_player_props",
         "result": result, "pregame_snapshot": pick}
        for pick, result in ((over, "loss"), (under, "win"))
    ]}

    report = build_scorecard({"records": []}, outcomes, tmp_path / "snapshots")
    card = next(c for c in report["scorecards"] if c.get("model_version") == "prop-v1")

    assert card["forecasts"] == 2
    assert card["result_counts"] == {"loss": 1, "win": 1}
    assert card["priced_settled_bets"] == 1
    assert card["profit_units"] == -1

    # An older outcome row with only the reused id cannot identify a side.
    ambiguous = {"records": [{"cache_type": "player_props_cache", "result": "win",
                               "pregame_snapshot": {"id": "same-player-market-id"}}]}
    report = build_scorecard({"records": []}, ambiguous, tmp_path / "snapshots")
    card = next(c for c in report["scorecards"] if c.get("model_version") == "prop-v1")
    assert card["result_counts"] == {"pending": 2}
    assert card["priced_settled_bets"] == 0


def test_prop_scorecard_keeps_unjoined_snapshot_result_pending(tmp_path):
    snapshots = tmp_path / "snapshots" / "2026-09-24"
    snapshots.mkdir(parents=True)
    pick = {
        "id": "unjoined-prop", "date": "2026-09-24", "game_id": "game-1",
        "stat_key": "hits", "selection": "Over", "line": 0.5,
        "start_time": "2026-09-24T22:00:00Z", "probability": 0.6,
        "market_priced": True, "pricing_type": "market", "odds_source": "posted_market",
        "market_updated_at": "2026-09-24T19:00:00Z", "odds": -110,
        "decision": "BET", "units": 1, "result": "win", "ml_model_version": "prop-v1",
    }
    (snapshots / "a.json").write_text(json.dumps({
        "generatedAt": "2026-09-24T20:00:00Z", "models": {"mlb_player_props": {"picks": [pick]}},
    }))

    report = build_scorecard({"records": []}, {"records": []}, tmp_path / "snapshots")
    card = next(c for c in report["scorecards"] if c.get("model_version") == "prop-v1")

    assert card["result_counts"] == {"pending": 1}
    assert card["model"]["samples"] == 0
    assert card["priced_settled_bets"] == 0
    assert card["exclusions"] == {"unsettled": 1}


def test_scorecard_surfaces_history_freshness(tmp_path):
    snapshots = tmp_path / "snapshots" / "2026-09-24"
    snapshots.mkdir(parents=True)
    pick = {
        "id": "fresh-1", "date": "2026-09-24", "game_id": "game-1",
        "start_time": "2026-09-24T22:00:00Z", "stat_key": "hits",
        "selection": "Over", "line": 0.5, "probability": 0.55,
        "market_priced": True, "pricing_type": "market",
        "odds_source": "posted_market", "market_retrieved_at": "2026-09-24T19:00:00Z",
        "odds": -110, "decision": "LEAN", "units": 0.25,
        "ml_model_version": "prop-v2",
        "ml_training_fingerprint": "abc123fingerprintvalue",
        "result": "pending",
    }
    (snapshots / "a.json").write_text(json.dumps({
        "generatedAt": "2026-09-24T20:00:00Z",
        "models": {"mlb_player_props": {"picks": [pick]}},
    }))
    team_ledger = {
        "updated_at": "2026-09-30T22:13:56.016313Z",
        # Newer than the ledger header. The embedded clock still wins.
        "records": [{"id": "t1", "data_as_of": "2026-10-02T12:00:00Z"}],
    }
    outcome_ledger = {
        "records": [
            {"cache_type": "player_props_cache", "date": "2026-09-20", "result": "win",
             "pregame_snapshot": {"id": "fresh-1"}},
            {"cache_type": "player_props_cache", "date": "2026-09-28", "result": "loss",
             "pregame_snapshot": {"id": "other"}},
        ],
    }
    report = build_scorecard(team_ledger, outcome_ledger, tmp_path / "snapshots")
    freshness = report["history_freshness"]
    assert set(freshness) >= {
        "outcome_ledger_as_of", "outcome_ledger_records",
        "team_ledger_as_of", "team_ledger_records",
        "training_fingerprints", "note",
    }
    assert freshness["team_ledger_as_of"] == "2026-09-30T22:13:56.016313Z"
    assert freshness["team_ledger_records"] == 1
    assert freshness["outcome_ledger_records"] == 2
    assert freshness["outcome_ledger_as_of"] == "2026-09-28"
    assert freshness["training_fingerprints"] == ["abc123fingerprintvalue"]
    assert "Soft-skipped" in freshness["note"]

    bare = build_scorecard(
        {"records": [{"id": "no-clock"}]},
        {"records": [{"date": "not-a-date"}]},
        tmp_path / "snapshots",
    )
    bare_freshness = bare["history_freshness"]
    assert bare_freshness["outcome_ledger_as_of"] is None
    assert bare_freshness["team_ledger_as_of"] is None
    assert bare_freshness["outcome_ledger_records"] == 1
    assert bare_freshness["team_ledger_records"] == 1
    assert bare_freshness["training_fingerprints"] == ["abc123fingerprintvalue"]

    empty_dir = tmp_path / "empty-snapshots"
    empty_dir.mkdir()
    empty = build_scorecard({"records": []}, {"records": []}, empty_dir)
    assert empty["history_freshness"]["training_fingerprints"] == []
    assert empty["history_freshness"]["outcome_ledger_as_of"] is None
    assert empty["history_freshness"]["team_ledger_as_of"] is None
    assert empty["scorecards"]
    assert all(card.get("promotion_approved") is not True for card in empty["scorecards"])


def test_history_freshness_compares_instants_and_uses_parseable_headers():
    from scripts.inhouse_model_scorecard import _ledger_as_of

    assert _ledger_as_of({"records": [
        {"date": "2026-09-30T12:00:00Z"},
        {"date": "2026-09-30T12:00:00.900000Z"},
    ]}, ("date",)) == "2026-09-30T12:00:00.900000Z"
    assert _ledger_as_of({
        "updated_at": "invalid", "generated_at": "2026-09-29T08:00:00-05:00",
        "records": [{"date": "2026-09-30"}],
    }, ("date",)) == "2026-09-29T13:00:00Z"


def test_football_baseline_matches_final_stat_and_preserves_zero_stake(tmp_path):
    snapshots = tmp_path / "snapshots" / "2026-09-24"
    snapshots.mkdir(parents=True)
    pick = {
        "id": "prop-1", "sport": "NFL", "date": "2026-09-24", "game_id": "123", "player_id": "42",
        "start_time": "2026-09-24T22:00:00Z", "stat_key": "receiving_yards", "selection": "Over",
        "line": 5.5, "probability": 0.60, "projection": 7.3, "market_over_odds": -110,
        "market_under_odds": -110, "market_priced": True, "pricing_type": "market", "odds": -110,
        "market_retrieved_at": "2026-09-24T19:00:00Z", "decision": "PASS", "units": 0,
        "baseline_only": True, "model_version": "baseline-v1",
    }
    payload = {"generatedAt": "2026-09-24T20:00:00Z", "models": {"nfl_player_props": {"picks": [pick]}}}
    (snapshots / "first.json").write_text(json.dumps(payload))
    boxes = {"NFL": {"123": {"start_time": pick["start_time"], "players": {"42": {"receiving_yards": 3}}}}}
    report = build_scorecard({"records": []}, {}, tmp_path / "snapshots", football_boxes=boxes)
    card = next(c for c in report["forward_scorecards"] if c["model_key"] == "nfl_player_props")
    assert card["result_counts"] == {"loss": 1}
    assert card["projection_mae"] == 4.3
    assert card["market_comparison"]["observed_no_vig"]["brier"] == 0.25
    assert card["priced_settled_bets"] == 0
