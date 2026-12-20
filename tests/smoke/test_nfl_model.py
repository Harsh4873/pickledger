"""NFL live model: no-lookahead features, publication integrity, and contracts."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _game(gameday, season, week, home, away, hs, as_, spread, total, gtype="REG", **kw):
    row = {
        "game_id": f"{season}_{week:02d}_{away}_{home}", "season": str(season), "week": str(week),
        "game_type": gtype, "gameday": gameday, "gametime": "13:00", "home_team": home, "away_team": away,
        "home_score": "" if hs is None else str(hs), "away_score": "" if as_ is None else str(as_),
        "result": "" if hs is None else str(hs - as_), "spread_line": "" if spread is None else str(spread),
        "total_line": "" if total is None else str(total), "home_rest": "7", "away_rest": "7", "div_game": "0",
        "roof": "outdoors", "location": "Home", "home_qb_id": "", "away_qb_id": "",
        "home_moneyline": "-150", "away_moneyline": "130",
        "home_spread_odds": "-108", "away_spread_odds": "-112", "over_odds": "-105", "under_odds": "-115",
    }
    row.update(kw)
    return row


def _stats(game_id, home, away, home_epa=0.2, away_epa=-0.2):
    return {game_id: {
        home: {"epa_pp": home_epa, "pass_pp": home_epa, "rush_pp": home_epa, "cpoe": 2.0},
        away: {"epa_pp": away_epa, "pass_pp": away_epa, "rush_pp": away_epa, "cpoe": -2.0},
    }}


def test_feature_builder_never_sees_the_game_being_predicted():
    """The as-of pass must emit a game's features BEFORE folding its score
    into team state — a 60-point blowout cannot leak into its own row."""
    from NFLPredictionModel.nfl_core import build_dataset

    rows = [
        _game("2024-09-08", 2024, 1, "KC", "BAL", 27, 20, -3.0, 46.5),
        _game("2024-09-15", 2024, 2, "KC", "CIN", 60, 0, -3.0, 47.5),
    ]
    stats = {**_stats("2024_01_BAL_KC", "KC", "BAL"), **_stats("2024_02_CIN_KC", "KC", "CIN", home_epa=0.9)}
    records = build_dataset(rows, first_season=2024, team_stats=stats)
    week2 = next(r for r in records if r["game_id"].startswith("2024_02"))
    # Week 1 (27-20, +0.2 EPA/play) is in KC's state; week 2's own 60-0 and
    # 0.9 EPA/play are not.
    assert 0 < week2["features"]["epa_off_diff"] < 0.2
    assert week2["features"]["elo_diff"] > 48.0  # week-1 win plus home field
    assert week2["margin_residual"] == (60 - 0) - (-3.0)
    assert week2["home_spread_odds"] == -108 and week2["under_odds"] == -115


def test_slate_features_use_only_prior_history_and_keep_unpriced_games():
    from NFLPredictionModel.nfl_core import features_for_date

    rows = [
        _game("2026-09-06", 2026, 1, "KC", "BAL", 30, 10, -3.0, 46.5),
        _game("2026-09-13", 2026, 2, "KC", "CIN", None, None, -4.5, 48.0),
        _game("2026-09-13", 2026, 2, "DEN", "LV", None, None, None, None),
    ]
    slate = features_for_date(rows, "2026-09-13", _stats("2026_01_BAL_KC", "KC", "BAL"))
    assert [entry["priced"] for entry in slate] == [True, False]
    features = slate[0]["features"]
    assert features["spread_line"] == -4.5
    assert features["epa_off_diff"] > 0  # week-1 EPA feeds the EWMA
    assert features["games_min"] == 0.0  # CIN has no EPA history yet
    assert slate[1]["spread_line"] is None and slate[1]["features"]["spread_line"] == 0.0


def test_kickoff_is_converted_from_eastern_wall_clock():
    from NFLPredictionModel.nfl_core import kickoff_iso, kickoff_utc

    game = _game("2026-09-13", 2026, 1, "KC", "BAL", None, None, -3.0, 46.5, gametime="16:25")
    assert kickoff_iso(game) == "2026-09-13T20:25:00Z"
    assert kickoff_utc(_game("2026-12-13", 2026, 14, "KC", "BAL", None, None, -3.0, 46.5)).hour == 18


class _Const:
    def __init__(self, value, proba=False):
        self.value = value
        self.proba = proba

    def predict(self, X):
        return [self.value] * len(X)

    def predict_proba(self, X):
        return [[1.0 - self.value, self.value]] * len(X)


def _artifacts(*, total_residual=-2.0, spread_residual=0.4, p_home=0.61, policy=None):
    metadata = json.loads((ROOT / "NFLPredictionModel" / "artifacts" / "metadata.json").read_text(encoding="utf-8"))
    if policy is not None:
        metadata = {**metadata, "decision_policy": policy}
    return {
        "ml": _Const(p_home, proba=True),
        "ml_free": _Const(0.55, proba=True),
        "spread": _Const(spread_residual),
        "total": _Const(total_residual),
        "metadata": metadata,
    }


UNDER_GATE = {
    "h2h": {"mode": "research_only", "reason": "test"},
    "spread": {"mode": "research_only", "reason": "test", "segments": []},
    "totals": {"mode": "segment_gate", "segments": [
        {"direction": "under", "min_residual": 1.5, "max_residual": None, "decision": "BET", "tier": "bet", "units": 0.5, "max_juice": -125},
        {"direction": "under", "min_residual": 1.0, "max_residual": 1.5, "decision": "LEAN", "tier": "lean", "units": 0.25, "max_juice": -125},
    ]},
}


def _serve(monkeypatch, rows, date_iso, now, artifacts, stats=None):
    from NFLPredictionModel import nfl_model

    monkeypatch.setattr(nfl_model, "load_games", lambda refresh=True: rows)
    monkeypatch.setattr(nfl_model, "_load_artifacts", lambda: artifacts)
    monkeypatch.setattr(nfl_model, "games_retrieved_at", lambda: now.isoformat())
    monkeypatch.setattr(nfl_model, "load_team_stats", lambda seasons, **_kw: (stats or {}, [2025, 2026]))
    return nfl_model.generate_nfl_picks(date_iso, now=now)


def test_slate_publishes_research_rows_and_stakes_only_validated_segments(monkeypatch):
    rows = [
        _game("2026-09-06", 2026, 1, "KC", "BAL", 30, 10, -3.0, 46.5),
        _game("2026-09-13", 2026, 2, "KC", "CIN", None, None, -4.5, 48.0),
    ]
    payload = _serve(monkeypatch, rows, "2026-09-13", datetime(2026, 9, 13, 12, 0, tzinfo=timezone.utc),
                     _artifacts(policy=UNDER_GATE))
    assert payload["ok"] is True
    assert payload["coverage"] == {
        "official_games": 1, "pregame_games": 1, "started_games": 0, "unpriced_games": 0,
        "forecast_games": 1, "staked_rows": 1, "team_stats_seasons": [2025, 2026],
    }
    by_market = {pick["market"]: pick for pick in payload["picks"]}
    assert set(by_market) == {"h2h", "spread", "totals"}
    for pick in payload["picks"]:
        assert pick["calibration_excluded"] is True
        assert pick["shadow_mode"] is False
        assert pick["start_time"] == "2026-09-13T17:00:00Z"
        assert pick["model_version"].startswith("nfl_")
    ml = by_market["h2h"]
    assert ml["team"] == "KC" and ml["odds"] == -150 and ml["opposite_odds"] == 130
    assert ml["decision"] == "LEAN" and ml["units"] == 0
    assert ml["market_break_even_probability"] == 0.60
    assert ml["price_check_edge"] == 1.0
    assert ml["market_priced"] is True and ml["odds_source"] == "nflverse_posted_lines"
    assert ml["market_retrieved_at"]
    assert ml["certification_timing"]["trusted"] is True
    assert ml["certification_timing"]["source"] == "nfl-model-generate"
    assert ml["certification_timing"]["published_at"].startswith("2026-09-13T12:00")
    spread = by_market["spread"]
    assert spread["pick"].startswith("KC +4.5") and spread["odds"] == -108
    assert spread["decision"] == "PASS" and spread["units"] == 0
    total = by_market["totals"]
    assert total["pick"].startswith("Under 48") and total["direction"] == "under"
    assert total["odds"] == -115 and total["opposite_odds"] == -105
    # residual -2.0 sits in the BET band [1.5, inf)
    assert total["decision"] == "BET" and total["units"] == 0.5
    assert total["decision_reason"] == "segment:bet:under:1.5"
    assert total["probability"] > 0.52
    assert total["confidence_label"] in {"Low", "Medium", "High"}
    assert "1 staked row(s)" in payload["note"]

    lean_payload = _serve(monkeypatch, rows, "2026-09-13", datetime(2026, 9, 13, 12, 0, tzinfo=timezone.utc),
                          _artifacts(total_residual=-1.2, policy=UNDER_GATE))
    lean_total = next(pick for pick in lean_payload["picks"] if pick["market"] == "totals")
    assert lean_total["decision"] == "LEAN" and lean_total["units"] == 0.25
    assert lean_total["decision_reason"] == "segment:lean:under:1"
    pass_payload = _serve(monkeypatch, rows, "2026-09-13", datetime(2026, 9, 13, 12, 0, tzinfo=timezone.utc),
                          _artifacts(total_residual=-0.6, policy=UNDER_GATE))
    pass_total = next(pick for pick in pass_payload["picks"] if pick["market"] == "totals")
    assert pass_total["decision"] == "PASS" and pass_total["units"] == 0
    assert pass_total["decision_reason"] == "below_segment_threshold:under:1"


def test_over_side_and_heavy_juice_never_stake(monkeypatch):
    rows = [
        _game("2026-09-13", 2026, 2, "KC", "CIN", None, None, -4.5, 48.0, under_odds="-130"),
        _game("2026-09-13", 2026, 2, "DEN", "LV", None, None, 3.0, 41.0),
    ]
    artifacts = _artifacts(total_residual=-3.0, policy=UNDER_GATE)
    payload = _serve(monkeypatch, rows, "2026-09-13", datetime(2026, 9, 13, 12, 0, tzinfo=timezone.utc), artifacts)
    totals = {pick["matchup"]: pick for pick in payload["picks"] if pick["market"] == "totals"}
    juiced = totals["CIN @ KC"]
    assert juiced["decision"] == "PASS" and juiced["decision_reason"] == "juice_above_cap:-130"
    assert totals["LV @ DEN"]["decision"] == "BET"

    over_payload = _serve(monkeypatch, rows, "2026-09-13", datetime(2026, 9, 13, 12, 0, tzinfo=timezone.utc),
                          _artifacts(total_residual=4.0, policy=UNDER_GATE))
    for pick in over_payload["picks"]:
        if pick["market"] == "totals":
            assert pick["direction"] == "over"
            assert pick["decision"] == "PASS"
            assert pick["decision_reason"] == "no_segment_for_direction:over"
    assert over_payload["coverage"]["staked_rows"] == 0
    assert "research (0u)" in over_payload["note"]


def test_started_games_are_skipped_and_explained(monkeypatch):
    rows = [
        _game("2026-09-13", 2026, 2, "KC", "CIN", None, None, -4.5, 48.0, gametime="13:00"),
        _game("2026-09-13", 2026, 2, "DEN", "LV", None, None, 3.0, 41.0, gametime="20:20"),
    ]
    # 15:42 ET: the 1pm game has kicked off, the night game has not.
    payload = _serve(monkeypatch, rows, "2026-09-13", datetime(2026, 9, 13, 19, 42, tzinfo=timezone.utc),
                     _artifacts(policy=UNDER_GATE))
    assert payload["coverage"]["started_games"] == 1
    assert payload["coverage"]["pregame_games"] == 1
    assert {pick["matchup"] for pick in payload["picks"]} == {"LV @ DEN"}
    assert "1 started game(s) skipped" in payload["note"]


def test_unpriced_games_publish_as_unpriced_research_rows(monkeypatch):
    rows = [_game("2026-09-13", 2026, 2, "KC", "CIN", None, None, None, None,
                  home_moneyline="", away_moneyline="")]
    payload = _serve(monkeypatch, rows, "2026-09-13", datetime(2026, 9, 13, 12, 0, tzinfo=timezone.utc),
                     _artifacts(policy=UNDER_GATE))
    assert payload["coverage"]["unpriced_games"] == 1
    assert [pick["market"] for pick in payload["picks"]] == ["h2h"]
    ml = payload["picks"][0]
    assert ml["odds"] is None and ml["market_priced"] is False and ml["pricing_type"] == "unpriced"
    assert ml["probability_source"] == "market_free_logistic"
    assert ml["decision"] == "PASS" and ml["units"] == 0
    assert "without posted lines" in payload["note"]


def test_missing_team_stats_disable_segment_gates(monkeypatch):
    from NFLPredictionModel import nfl_model

    rows = [_game("2026-09-13", 2026, 2, "KC", "CIN", None, None, -4.5, 48.0)]
    monkeypatch.setattr(nfl_model, "load_games", lambda refresh=True: rows)
    monkeypatch.setattr(nfl_model, "_load_artifacts", lambda: _artifacts(policy=UNDER_GATE))
    monkeypatch.setattr(nfl_model, "load_team_stats", lambda seasons, **_kw: ({}, []))
    monkeypatch.setattr(nfl_model, "games_retrieved_at", lambda: None)
    payload = nfl_model.generate_nfl_picks("2026-09-13", now=datetime(2026, 9, 13, 12, 0, tzinfo=timezone.utc))
    total = next(pick for pick in payload["picks"] if pick["market"] == "totals")
    assert total["decision"] == "PASS"
    assert total["decision_reason"] == "research_only:team_stats_unavailable"
    assert "segment gates disabled" in payload["note"]
    ml = next(pick for pick in payload["picks"] if pick["market"] == "h2h")
    assert ml["decision"] == "PASS" and ml["decision_reason"] == "price_check:missing_quote_timestamp"


def test_no_game_day_is_explicit(monkeypatch):
    rows = [_game("2026-09-13", 2026, 2, "KC", "CIN", None, None, -4.5, 48.0)]
    payload = _serve(monkeypatch, rows, "2026-09-16", datetime(2026, 9, 16, 12, 0, tzinfo=timezone.utc),
                     _artifacts(policy=UNDER_GATE))
    assert payload["picks"] == []
    assert payload["coverage"]["official_games"] == 0
    assert "active slate: 0 game(s)" in payload["note"]


def test_missing_artifacts_fail_visibly(monkeypatch):
    from NFLPredictionModel import nfl_model

    monkeypatch.setattr(nfl_model, "load_games", lambda refresh=True: [_game("2026-09-13", 2026, 2, "KC", "CIN", None, None, -4.5, 48.0)])
    monkeypatch.setattr(nfl_model, "_load_artifacts", lambda: None)
    payload = nfl_model.generate_nfl_picks("2026-09-13")
    assert payload["ok"] is False
    assert "artifacts" in payload["error"]


def test_live_publication_across_surfaces():
    """NFL picks must be visible and receive a primary board filter."""
    data_ts = (ROOT / "src" / "data.ts").read_text(encoding="utf-8")
    assert "SHADOW_SPORTS" not in data_ts
    assert "nfl: { h2h: 'NFL ML'" in data_ts
    main_ts = (ROOT / "src" / "main.ts").read_text(encoding="utf-8")
    assert "'NFL'" in main_ts.split("PRIMARY_FILTERS")[1][:100]
    assert "NFL: ['football', 'nfl']" in main_ts


def test_registration_and_grading_slug():
    import pickgrader_server as server
    from scripts.market_odds import SPORT_LEAGUES, TEAM_MODEL_BUCKET_KEYS
    from scripts.merge_model_cache_payload import DEPLOYED_MODEL_KEYS
    from scripts.pick_calibration import CALIBRATION_EXCLUDED_MODEL_KEYS
    from scripts.team_prop_model_evaluator import SUPPORTED_MODEL_KEYS
    from scripts.team_prop_pregame_ledger import TEAM_PROP_MODEL_KEYS
    from scripts.refresh_model_cache import _model_jobs

    assert server.SPORT_TO_ESPNSLUG["NFL"] == ("football", "nfl")
    assert callable(server.run_nfl_model)
    assert SPORT_LEAGUES["NFL"] == ("football", "nfl")
    assert "nfl" in TEAM_MODEL_BUCKET_KEYS
    assert "nfl" in DEPLOYED_MODEL_KEYS
    assert "nfl" in TEAM_PROP_MODEL_KEYS
    assert "nfl" in SUPPORTED_MODEL_KEYS
    assert "nfl" in CALIBRATION_EXCLUDED_MODEL_KEYS
    assert "nfl" in _model_jobs("2026-09-13")
    from scripts import site_upcheck
    assert "nfl" in site_upcheck.REQUIRED_MODEL_KEYS


def test_shared_calibration_layer_leaves_nfl_rows_alone():
    from scripts.pick_calibration import apply_calibration_to_payload

    active = {"version": "test", "global": {"intercept": -0.4, "slope": 0.8}, "groups": {}}
    pick = {"sport": "NFL", "probability": 0.58, "raw_probability": 0.58, "decision": "LEAN", "units": 0.25,
            "odds": -110, "calibration_excluded": True}
    payload = {"models": {"nfl": {"picks": [pick]}}}
    apply_calibration_to_payload(payload, active)
    assert pick["probability"] == 0.58
    assert pick["decision"] == "LEAN" and pick["units"] == 0.25
    assert "calibration" not in pick


def test_artifacts_metadata_contract():
    meta = json.loads((ROOT / "NFLPredictionModel" / "artifacts" / "metadata.json").read_text(encoding="utf-8"))
    assert meta["model_version"].startswith("nfl_")
    assert meta["games"] > 5000
    assert meta["feature_names"], "feature contract missing"
    assert set(meta["head_features"]) == {"moneyline", "moneyline_free", "spread", "total"}
    assert meta["walk_forward"], "walk-forward report missing"
    # Market parity: the moneyline head must not be materially worse than the
    # spread-implied market probability it is anchored to.
    assert meta["oof_ml_brier"] <= meta["market_reference_brier"] + 0.002
    policy = meta["decision_policy"]
    assert policy["h2h"]["mode"] == "research_only"
    bars = {bar["tier"]: bar for bar in policy["tier_bars"]}
    assert set(bars) == {"bet", "lean", "lean_light"}
    assert bars["bet"]["units"] > bars["lean"]["units"] > bars["lean_light"]["units"]
    for market in ("spread", "totals"):
        for segment in policy[market]["segments"]:
            bar = bars[segment["tier"]]
            band = segment["walk_forward"]["band"]
            assert segment["decision"] == bar["decision"] and segment["units"] == bar["units"]
            assert band["flat_roi"] >= bar["min_roi"]
            assert band["seasons_positive"] / band["seasons"] >= bar["min_season_share"]
            assert band["picks"] >= (bar["min_picks"] if segment["max_residual"] is None else policy["qualification_bar"]["min_band_picks"])
    # Today's data: the totals ladder carries both a BET and a LEAN tier.
    decisions = {segment["decision"] for segment in policy["totals"]["segments"]}
    assert decisions == {"BET", "LEAN"}
    for name in ("nfl_ml.joblib", "nfl_ml_free.joblib", "nfl_spread.joblib", "nfl_total.joblib"):
        assert (ROOT / "NFLPredictionModel" / "artifacts" / name).exists()
    assert not (ROOT / "NFLPredictionModel" / "artifacts" / "nfl_ml_isotonic.joblib").exists()


@pytest.mark.parametrize("season_share,expected", [(0.5, False), (0.7, True)])
def test_segment_qualification_bar(season_share, expected):
    from NFLPredictionModel.nfl_train import _qualifies

    stats = {"picks": 150, "flat_roi": 0.05, "seasons": 10, "seasons_positive": int(season_share * 10)}
    assert _qualifies(stats) is expected
    assert _qualifies({**stats, "picks": 40}) is False
    assert _qualifies({**stats, "flat_roi": 0.01}) is False


def test_ladder_prefers_a_validated_lean_band_under_bet_and_never_pools_directions():
    """Synthetic walk-forward rows: unders beat the price above 1.0 (strongly
    above 1.5), overs are break-even everywhere. The ladder must place BET on
    the strong band, LEAN on the medium band, and nothing on the over side."""
    import random

    from NFLPredictionModel.nfl_train import build_ladder

    rng = random.Random(7)
    oof = []
    for season in range(2012, 2026):
        for _ in range(400):
            pred = rng.uniform(-3.0, 3.0)
            magnitude = abs(pred)
            if pred < 0:
                p_hit = 0.66 if magnitude >= 1.5 else 0.58 if magnitude >= 1.0 else 0.50
            else:
                p_hit = 0.50
            hit = rng.random() < p_hit
            sign = 1.0 if pred > 0 else -1.0
            oof.append({"season": season, "total_pred": pred, "total_residual": sign * (3.0 if hit else -3.0),
                        "over_odds": -110, "under_odds": -110})
    ladder = build_ladder(oof, market_key="total", direction="under", pred_key="total_pred", actual_key="total_residual", odds_keys=("over_odds", "under_odds"))
    by_tier = {row["tier"]: row for row in ladder}
    assert set(by_tier) == {"bet", "lean"}
    # BET sits on the strong band (the loosest threshold that still leaves a
    # validated LEAN band below it); LEAN fills [1.0, BET) and nothing is staked
    # below 1.0 where the synthetic unders are a coin flip.
    assert by_tier["bet"]["min_residual"] in (1.25, 1.5) and by_tier["bet"]["max_residual"] is None
    assert by_tier["lean"]["min_residual"] == 1.0 and by_tier["lean"]["max_residual"] == by_tier["bet"]["min_residual"]
    assert by_tier["bet"]["units"] > by_tier["lean"]["units"]
    assert build_ladder(oof, market_key="total", direction="over", pred_key="total_pred", actual_key="total_residual", odds_keys=("over_odds", "under_odds")) == []


def test_total_probability_is_symmetric_in_residual_sign(monkeypatch):
    # A -1.8 and a +1.8 residual publish the same cover probability: the
    # total head is a symmetric normal curve on |residual|. An asymmetric
    # curve fit on the same history it was scored on made the 9/13 replay
    # worse (Brier 0.249 -> 0.258) and must not ship.
    rows = [
        _game("2026-09-06", 2026, 1, "KC", "BAL", 30, 10, -3.0, 46.5),
        _game("2026-09-13", 2026, 2, "KC", "CIN", None, None, -4.5, 48.0),
    ]
    now = datetime(2026, 9, 13, 12, 0, tzinfo=timezone.utc)
    under = _serve(monkeypatch, rows, "2026-09-13", now, _artifacts(total_residual=-1.8, policy=UNDER_GATE))
    over = _serve(monkeypatch, rows, "2026-09-13", now, _artifacts(total_residual=1.8, policy=UNDER_GATE))
    under_total = next(pick for pick in under["picks"] if pick["market"] == "totals")
    over_total = next(pick for pick in over["picks"] if pick["market"] == "totals")
    assert under_total["direction"] == "under"
    assert over_total["direction"] == "over"
    assert under_total["probability"] == pytest.approx(over_total["probability"])
    # The stake gate is unchanged by the shape: only the validated Under
    # segment stakes; the Over side stays research at any residual.
    assert under_total["decision"] == "BET" and under_total["units"] == 0.5
    assert over_total["decision"] == "PASS" and over_total["units"] == 0


def test_side_leans_follow_the_last_pregame_price_without_changing_the_first_call(monkeypatch):
    from scripts.market_odds import _attach_pick
    from scripts.merge_model_cache_payload import _preserve_pick_metadata
    from scripts.model_stake_policy import apply_stake_policy
    from scripts.pick_calibration import apply_calibration_to_payload
    from scripts.team_price_check import apply_nfl_side_prices, apply_team_price_check

    now = datetime(2026, 9, 13, 12, tzinfo=timezone.utc)
    rows = [_game("2026-09-13", 2026, 2, "KC", "CIN", None, None, -4.5, 48.0)]
    bucket = _serve(monkeypatch, rows, "2026-09-13", now, _artifacts(p_home=0.6, spread_residual=1.3, total_residual=0))
    data = {"models": {"nfl": bucket}}
    picks = bucket["picks"]
    ml, spread, total = picks
    assert ml["edge"] > 0 and ml["price_check_edge"] == 0 and ml["decision"] == "PASS"
    assert spread["decision"] == "LEAN" and spread["price_check_edge"] > 0
    assert bucket["coverage"]["staked_rows"] == 0
    original = dict(ml)

    def refresh(moneyline, price):
        game = {"homeNames": {"kc"}, "awayNames": {"cin"}, "markets": {
            "moneyline": {"home": moneyline, "away": -120},
            "spread": {"homeLine": 4.5, "home": price, "away": -105},
        }}
        for pick in (ml, spread):
            assert _attach_pick(pick, game, bucket_key="nfl", captured_at=now.isoformat())
        apply_nfl_side_prices(picks, now=now)
        apply_calibration_to_payload(data, active={})
        apply_team_price_check(data, now=now)
        apply_stake_policy(data, model_keys={"nfl"}, approvals={"approvals": []})

    refresh(105, -150)
    assert (ml["decision"], spread["decision"]) == ("LEAN", "PASS")
    assert ml["market_break_even_probability"] == pytest.approx(100 / 205)
    assert ml["units"] == ml["shadow_units"] == spread["units"] == 0
    assert ml["pregame_snapshot"]["decision"] == "LEAN"
    assert spread["pregame_snapshot"]["decision"] == "PASS"
    assert "decision_basis" not in total

    merged = _preserve_pick_metadata(bucket, {"picks": [original]})["picks"][0]
    assert (merged["odds"], merged["opposite_odds"]) == (-150, 130)
    assert "market_odds_captured_at" not in merged
    assert merged["pregame_snapshot"]["odds"] == 105

    refresh(-160, -108)
    assert len(picks) == 3 and (ml["decision"], spread["decision"]) == ("PASS", "LEAN")
    assert ml["source_decision"] == "PASS" and "shadow_decision" not in ml
    assert ml["expected_value"] < 0 and spread["expected_value"] > 0
    assert ml["pregame_snapshot"]["decision"] == "LEAN"
    assert spread["pregame_snapshot"]["decision"] == "PASS"
    assert spread["units"] == 0


@pytest.mark.parametrize("override", [
    {"opposite_odds": None}, {"odds_source": "assumed"}, {"market_line": 3.5},
    {"market_updated_at": "2026-09-12T10:00Z"}, {"market_updated_at": "2026-09-13T17:00Z"},
    {"market_priced": False}, {"game_start_time": "2026-09-13T12:00Z"},
    {"season_type": "PRE"}, {"result": "loss"},
])
def test_unavailable_or_closed_side_stays_a_forecast(override):
    from scripts.team_price_check import apply_nfl_side_prices

    pick = dict(market="spread", line=4.5, market_line=4.5, odds=-110, opposite_odds=-110,
                market_priced=True, odds_source="posted_market", probability=0.55,
                game_start_time="2026-09-13T17:00Z", market_updated_at="2026-09-13T11:55Z",
                decision="PASS", units=0, decision_reason="research_only")
    pick.update(override)
    rows = [pick]
    apply_nfl_side_prices(rows, now=datetime(2026, 9, 13, 12, tzinfo=timezone.utc))
    assert rows == [pick] and pick["decision"] == "PASS" and pick["units"] == 0


def test_nfl_refit_uses_new_sides_and_keeps_totals_comparisons(monkeypatch):
    from NFLPredictionModel import nfl_forecast as forecast, nfl_model
    from scripts.model_stake_policy import apply_stake_policy
    from scripts.replay_sport_prices import estimate
    from scripts.team_price_check import apply_team_price_check

    artifacts = nfl_model._load_artifacts()
    model = artifacts["refit"]
    assert model["through"] < model["start"] == forecast.START
    assert model["games"] > 5300
    now = datetime(2026, 12, 20, 10, tzinfo=timezone.utc)
    game = _game(forecast.START, 2026, 15, "KC", "LV", None, None, 3, 45.5)
    bucket = _serve(monkeypatch, [game], forecast.START, now, artifacts)
    data = {"models": {"nfl": bucket}}
    apply_team_price_check(data, now=now)
    apply_stake_policy(data, model_keys={"nfl"}, approvals={"approvals": []})
    ml, spread, total = bucket["picks"]
    for p in bucket["picks"]:
        assert p["units"] == 0
        pair = p["nfl_comparison"]
        assert pair["version"] == forecast.VERSION
        assert 0 < pair["direct"] < 1
        active = "previous" if p is total else "points"
        assert p["probability"] == pytest.approx(max(pair[active], 1 - pair[active]))
        assert p["model_version"] == (artifacts["metadata"]["model_version"] if p is total else forecast.VERSION)
        if p is not total:
            assert p["expected_value"] == pytest.approx(estimate("nfl", p["market"], p["probability"],
                p["odds"], p.get("line"), p["push_probability"]), abs=1e-6)
    assert total["push_probability"] == 0 < spread["push_probability"] < 1
    assert ml["model_home_win_probability"] == ml["nfl_comparison"]["points"]
    # A historical refresh cannot borrow the new fit or change the graded version.
    old = _serve(monkeypatch, [dict(game, gameday="2026-12-13")], "2026-12-13", now.replace(day=13), artifacts)
    assert all("nfl_comparison" not in p for p in old["picks"])


@pytest.mark.parametrize("spread,total", [(None, None), (None, 41), (3, None)])
def test_refit_publishes_three_forecasts_without_lines_or_prices(monkeypatch, spread, total):
    from NFLPredictionModel import nfl_model
    from scripts.market_odds import _attach_pick

    day = "2026-12-20"
    now = datetime(2026, 12, 20, 10, tzinfo=timezone.utc)
    row = _game(day, 2026, 15, "KC", "LV", None, None, spread, total,
                home_moneyline="", away_moneyline="", home_spread_odds="", away_spread_odds="",
                over_odds="", under_odds="")
    bucket = _serve(monkeypatch, [row], day, now, nfl_model._load_artifacts())
    picks = bucket["picks"]
    assert len(picks) == 3 and {p["market"] for p in picks} == {"h2h", "spread", "totals"}
    assert all(p["decision"] == "PASS" and not p["market_priced"] and not p["units"] for p in picks)
    projected = [p for p in picks if p.get("projection_only")]
    assert len(projected) == (spread is None) + (total is None)
    for p in projected:
        assert isinstance(p["projected_points"], float) and not p["grade_supported"]
        assert "line" not in p and "probability" not in p
        assert not _attach_pick(p, {}, bucket_key="nfl", captured_at=now.isoformat())


def test_nfl_replay_grades_selected_odds_and_returns_pushes():
    from scripts.retrain_nfl import graded

    def pick(score, p):
        return graded("2026-09-24", "game", "spread", score, p, (-125, 105), .08)

    assert pick(-3, .46).profit() == pytest.approx(1.05)
    assert pick(-3, .46).selected and not pick(2, .54).selected
    assert pick(0, .7).profit() == 0
    assert pick(0, .7).ev == pytest.approx(.92 * (.7 / (125 / 225) - 1))


def test_nfl_replay_requires_a_matching_two_sided_quote_before_publication(monkeypatch):
    from NFLPredictionModel import nfl_model
    from scripts.retrain_nfl import paired

    day = "2026-12-20"
    now = datetime(2026, 12, 20, 10, tzinfo=timezone.utc)
    row = _game(day, 2026, 15, "KC", "LV", None, None, 3, 44)
    spread = _serve(monkeypatch, [row], day, now, nfl_model._load_artifacts())["picks"][1]
    record = dict(market="spread", game_id=row["game_id"], pick=spread["pick"], slate_date=day,
                  published_at=now.isoformat(), data_as_of=now.isoformat(), game_start_time=spread["start_time"],
                  certification={"status": "certified"}, pregame_snapshot=spread)
    assert paired(record)[2] == (-108, -112)
    for bad in ({"market_line": 7.5}, {"opposite_odds": None}, {"market_updated_at": day + "T10:01Z"},
                {"odds_source": "assumed"}, {"team": "GB"}):
        assert paired(dict(record, pregame_snapshot={**spread, **bad})) is None
    assert paired(dict(record, certification={})) is None
