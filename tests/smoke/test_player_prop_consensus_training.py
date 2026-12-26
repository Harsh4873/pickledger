import json
import sys

import pytest

from scripts import train_player_prop_consensus_ml as trainer
from scripts.train_player_prop_consensus_ml import (
    COUNT_GATE_FEATURES,
    POLICIES,
    _apply_view_policy,
    _classifier_views,
    _emit_skipped_sports_warning,
    _emit_verify_skip_warning,
    _evaluate_count_gate,
    _fit_count_gate,
    _publication_plan,
    _search_classifier_policy,
    _windows,
)


def test_verify_only_skips_missing_history_without_touching_artifacts(monkeypatch, tmp_path, capsys):
    metadata = tmp_path / "active.json"
    metadata.write_text('{"active": true}', encoding="utf-8")
    monkeypatch.setattr(trainer, "CONSENSUS_METADATA_PATH", metadata)
    monkeypatch.setattr(sys, "argv", ["consensus", "--verify-only", "--markets",
                                  str(tmp_path / "missing.jsonl"), "--outcomes",
                                  str(tmp_path / "missing.jsonl.gz")])

    assert trainer.main() == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["status"] == "skipped"
    assert "::warning title=Player prop consensus soft-skip::" in captured.err
    assert metadata.read_text(encoding="utf-8") == '{"active": true}'


def test_verify_only_skips_empty_feature_matrix_without_training(monkeypatch, tmp_path, capsys):
    markets = tmp_path / "markets.jsonl"
    outcomes = tmp_path / "outcomes.jsonl"
    markets.write_text(''.join(json.dumps({"sport": sport, "date": "2026-09-29"}) + "\n"
                               for sport in ("MLB", "WNBA")), encoding="utf-8")
    outcomes.write_text("", encoding="utf-8")
    monkeypatch.setattr(trainer, "build_training_features", lambda *_args: ([], {}))
    monkeypatch.setattr(trainer, "build_outcome_training_features", lambda *_args: ([], {}))
    monkeypatch.setattr(sys, "argv", ["consensus", "--verify-only", "--markets",
                                  str(markets), "--outcomes", str(outcomes)])

    assert trainer.main() == 0
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert result["status"] == "skipped"
    assert "market features" in result["reason"]
    assert result["artifacts"] == "unchanged"
    assert "::warning title=Player prop consensus soft-skip::" in captured.err
    assert "market features" in captured.err


def test_consensus_windows_roll_forward_to_latest_sport_market_date():
    validation, holdout = _windows(
        "WNBA",
        [
            {"sport": "WNBA", "date": "2026-06-01"},
            {"sport": "MLB", "date": "2026-07-31"},
            {"sport": "WNBA", "date": "2026-07-29"},
        ],
    )

    assert validation == ("2026-07-01", "2026-07-02", "2026-07-15")
    assert holdout == ("2026-07-15", "2026-07-16", "2026-07-29")


def test_consensus_windows_require_dated_rows_for_the_requested_sport():
    try:
        _windows("WNBA", [{"sport": "MLB", "date": "2026-07-29"}])
    except ValueError as exc:
        assert "WNBA" in str(exc)
    else:
        raise AssertionError("Expected missing WNBA market history to fail clearly")
    try:
        _windows("NFL", [{"sport": "MLB", "date": "2026-07-29"}])
    except ValueError as exc:
        assert "NFL" in str(exc)
    else:
        raise AssertionError("Expected missing NFL market history to fail clearly")


def test_a_sport_that_fails_its_new_check_is_switched_off():
    candidate = {
        "active": True,
        "skipped_sports": ["WNBA"],
        "sports": {
            "MLB": {"active": False, "source": "failed-mlb"},
            "NBA": {"active": True, "source": "new-nba"},
            "WNBA": {"active": False, "source": "untested-wnba"},
        },
    }
    existing = {
        "active": True,
        "sports": {name: {"active": True, "source": f"old-{name.lower()}"} for name in ("MLB", "NBA", "WNBA")},
    }

    publication, publish_artifacts_for = _publication_plan(candidate, existing)

    assert publish_artifacts_for == {"NBA"}
    assert publication["sports"]["MLB"] == {"active": False, "source": "failed-mlb"}
    # No data to test with isn't a failure: that sport keeps what it had.
    assert publication["sports"]["WNBA"] == {"active": True, "source": "old-wnba"}
    assert publication["preserved_sports"] == ["WNBA"]
    assert trainer._active_rules(publication).keys() == {"NBA", "WNBA"}
    assert trainer._active_rules(None) == {}


def _view(wins, losses, price=0.55):
    """A window of picks that all clear the loosest rule, one a game."""
    import numpy as np

    count = wins + losses
    return {
        "selected_outcome": np.array([1] * wins + [0] * losses),
        "season_probability": np.full(count, 0.70),
        "history_probability": np.full(count, 0.70),
        "selected_implied": np.full(count, price),
        "fair_probability": np.full(count, price - 0.02),
        "season_rate": np.full(count, 0.80),
        "history_rate": np.full(count, 0.80),
        "agreement": np.full(count, True),
        "event_id": np.array([f"game-{i}" for i in range(count)]),
    }


def _windowed(view):
    return {mode: view for mode in ("dynamic", "Over", "Under")}


def test_the_search_sees_only_the_validation_window():
    import inspect

    assert list(inspect.signature(_search_classifier_policy).parameters) == ["validation_views", "base_policy"]
    policy = POLICIES["NBA"]["assists"]
    chosen, near_miss = _search_classifier_policy(_windowed(_view(24, 6)), policy)
    assert chosen is not None and near_miss is not None
    rule, validation = chosen
    assert (validation["wins"], validation["losses"]) == (24, 6)
    assert validation["units"] > 0 and validation["needed"] == 0.55
    # The rule it picked is then judged on days it never saw: a losing one isn't published.
    holdout = _apply_view_policy(_view(11, 9), rule)
    assert trainer._passes_both_windows(rule, validation, holdout) is False


def test_a_rule_has_to_beat_its_price_by_more_than_luck():
    rule = {**POLICIES["NBA"]["assists"], "minimum_implied": 0.5}
    judge = lambda validation, holdout: trainer._passes_both_windows(  # noqa: E731
        rule, _apply_view_policy(validation, rule), _apply_view_policy(holdout, rule))
    assert judge(_view(26, 6), _view(33, 7)) is True
    # 70% winners at a price that needs 80% is a loss.
    steep = lambda wins, losses: {**_view(wins, losses, 0.66), "selected_implied": _view(wins, losses, 0.80)["selected_implied"]}  # noqa: E731
    assert trainer._graded([1] * 28 + [0] * 12, [0.80] * 40)["units"] < 0
    assert judge(_view(26, 6), steep(28, 12)) is False
    # A profit that luck explains, or a perfect run of two, isn't enough.
    assert judge(_view(26, 6), _view(14, 6)) is False
    assert judge(_view(26, 6), _view(2, 0)) is False
    assert judge(_view(9, 0), _view(33, 7)) is False


def test_a_made_up_price_never_counts_as_a_profit():
    import pandas as pd

    rows = pd.DataFrame({"selected_outcome": [1, 1, 0], "over_implied": [0.5238] * 3, "market_priced": [False] * 3})
    assert trainer._metrics(rows)["units"] is None
    assert trainer._metrics(rows.assign(market_priced=True))["units"] == round(2 * (1 / 0.5238 - 1) - 1, 2)
    assert trainer._earned({"samples": 40, "accuracy": 0.9, "units": None}, 25) is False


def test_consensus_publishes_a_sport_that_passes_beside_one_with_no_data():
    candidate = {
        "active": True,
        "skipped_sports": ["WNBA"],
        "sports": {
            "MLB": {"active": True, "source": "new-mlb"},
            "WNBA": {"active": False, "source": "failed-wnba"},
        },
    }
    existing = {
        "active": True,
        "sports": {
            "MLB": {"active": True, "source": "old-mlb"},
            "WNBA": {"active": True, "source": "trusted-wnba"},
        },
    }

    publication, publish_artifacts_for = _publication_plan(candidate, existing)

    assert publish_artifacts_for == {"MLB"}
    assert publication["sports"]["MLB"]["source"] == "new-mlb"
    assert publication["sports"]["WNBA"] == {"active": True, "source": "trusted-wnba"}
    assert publication["preserved_sports"] == ["WNBA"]


def test_consensus_policies_register_nfl_and_cfb_volume_markets():
    assert set(POLICIES) >= {"MLB", "WNBA", "NFL", "CFB"}
    assert set(POLICIES["NFL"]) == {"passing_yards", "rushing_yards", "receiving_yards", "receptions"}
    assert set(POLICIES["CFB"]) == set(POLICIES["NFL"])


def test_empty_classifier_windows_can_be_searched_for_every_selection():
    import pandas as pd

    views = _classifier_views(pd.DataFrame(), season_model=None, history_model=None)
    for mode in ("dynamic", "Over", "Under"):
        view = views[mode]
        assert view["fair_probability"].dtype.kind == "f"
        assert view["fair_probability"].shape == view["selected_implied"].shape == (0,)
        assert _apply_view_policy(view, POLICIES["MLB"]["hits"])["samples"] == 0

    selected, near_miss = _search_classifier_policy(views, POLICIES["MLB"]["hits"])
    assert selected is None
    assert near_miss is None


def test_count_gate_abstains_when_validation_window_is_empty():
    import pandas as pd

    empty = pd.DataFrame(columns=[*COUNT_GATE_FEATURES, "over_outcome"])
    holdout = pd.DataFrame([{**{name: 1.0 for name in COUNT_GATE_FEATURES}, "over_outcome": 1}])

    gate = _fit_count_gate(empty)

    assert gate is None
    assert _fit_count_gate(holdout) is None
    assert _evaluate_count_gate(empty, gate, 0.60) == {
        "samples": 0, "wins": 0, "losses": 0, "accuracy": None, "needed": None, "units": None, "luck": None,
    }
    assert _evaluate_count_gate(holdout, gate, 0.60)["samples"] == 0


def test_count_gate_scores_populated_windows_and_empty_holdout():
    import pandas as pd

    frame = pd.DataFrame({name: [float(i) for i in range(20)] for name in COUNT_GATE_FEATURES})
    frame["season_count"] = 10
    frame["over_outcome"] = [i % 2 for i in range(20)]
    frame["selected_outcome"] = frame["over_outcome"]
    frame["event_id"] = [f"game-{i}" for i in range(20)]

    gate = _fit_count_gate(frame)

    assert gate is not None
    graded = _evaluate_count_gate(frame, gate, 0.0)
    assert {key: graded[key] for key in ("samples", "wins", "losses", "accuracy")} == {
        "samples": 20, "wins": 10, "losses": 10, "accuracy": 0.5,
    }
    assert _evaluate_count_gate(frame.iloc[0:0], gate, 0.60)["samples"] == 0


def test_classifier_fair_probability_tracks_selected_side_and_edge():
    import numpy as np
    import pandas as pd

    from player_props.consensus import OUTCOME_FEATURES
    from player_props.precision import NUMERIC_FEATURES

    class FixedProbabilities:
        def predict_proba(self, rows):
            assert len(rows) == 2
            over = np.array([0.60, 0.40])
            return np.column_stack((1.0 - over, over))

    frame = pd.DataFrame({name: [0.0, 0.0] for name in {*NUMERIC_FEATURES, *OUTCOME_FEATURES}})
    frame["over_implied"] = [0.52, 0.38]
    frame["under_implied"] = [0.38, 0.52]
    frame["over_rate"] = [0.70, 0.30]
    frame["over_outcome"] = [1, 0]
    frame["event_id"] = ["game-1", "game-2"]
    views = _classifier_views(
        frame,
        season_model=FixedProbabilities(),
        history_model=FixedProbabilities(),
        hrr_history=True,
    )

    for mode, implied in {
        "Over": [0.52, 0.38],
        "Under": [0.38, 0.52],
        "dynamic": [0.52, 0.52],
    }.items():
        np.testing.assert_allclose(views[mode]["selected_implied"], implied)
        np.testing.assert_allclose(views[mode]["fair_probability"], np.array(implied) / 0.90)

    policy = {
        "minimum_season_probability": 0.50,
        "minimum_history_probability": 0.50,
        "minimum_season_rate": 0.50,
        "minimum_history_rate": 0.50,
        "minimum_implied": 0.50,
    }
    assert _apply_view_policy(views["dynamic"], policy)["samples"] == 0

def test_emit_skipped_sports_warning_is_noop_when_empty(capsys):
    _emit_skipped_sports_warning([])
    assert capsys.readouterr().err == ""


def test_emit_skipped_sports_warning_uses_github_actions_annotation(capsys):
    _emit_skipped_sports_warning(["NFL", "CFB"], reason="verify-only")
    err = capsys.readouterr().err
    assert err.startswith("::warning title=Player prop consensus soft-skip::")
    assert "skipped_sports=NFL,CFB" in err
    assert "verify-only" in err


def test_emit_verify_skip_warning_escapes_newlines(capsys):
    _emit_verify_skip_warning("missing MLB market features\nand more")
    err = capsys.readouterr().err
    assert "::warning title=Player prop consensus soft-skip::" in err
    assert "%0A" in err


def test_verify_only_surfaces_football_soft_skips_in_warning(monkeypatch, tmp_path, capsys):
    """NFL/CFB missing windows soft-skip while verify still exits 0 with ::warning."""
    markets = tmp_path / "markets.jsonl"
    outcomes = tmp_path / "outcomes.jsonl"
    markets.write_text(
        "".join(
            json.dumps({"sport": sport, "date": "2026-09-29"}) + "\n"
            for sport in ("MLB", "WNBA")
        ),
        encoding="utf-8",
    )
    outcomes.write_text("", encoding="utf-8")
    monkeypatch.setattr(trainer, "build_training_features", lambda *_args: ([], {}))
    monkeypatch.setattr(trainer, "build_outcome_training_features", lambda *_args: ([], {}))
    monkeypatch.setattr(
        sys,
        "argv",
        ["consensus", "--verify-only", "--markets", str(markets), "--outcomes", str(outcomes)],
    )

    assert trainer.main() == 0
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert result["status"] == "skipped"
    assert set(result.get("skipped_sports") or []) >= {"NFL", "CFB"}
    assert "soft-skip NFL: no dated market windows" in captured.err
    assert "soft-skip CFB: no dated market windows" in captured.err
    assert "::warning title=Player prop consensus soft-skip::" in captured.err
    assert "skipped_sports=" in captured.err


@pytest.mark.parametrize("failed_sport", ["NFL", "CFB", "WNBA"])
@pytest.mark.parametrize("stage", ["validation", "final"])
def test_consensus_fit_failure_does_not_activate_missing_artifacts(
    monkeypatch, tmp_path, capsys, failed_sport, stage,
):
    policy = {"minimum_validation_samples": 1, "minimum_holdout_samples": 1}
    stats = {"WNBA": "points", "NFL": "passing_yards", "CFB": "passing_yards"}
    monkeypatch.setattr(trainer, "POLICIES", {sport: {stat: policy} for sport, stat in stats.items()})
    monkeypatch.setattr(trainer, "SEARCHED_MARKETS", set())
    rows = [{
        **{name: 0.0 for name in trainer.NUMERIC_FEATURES},
        "sport": sport, "stat_key": stat, "date": "2026-09-29", "event_id": sport,
        "athlete_id": sport, "market_format": "over_under", "over_outcome": 1,
        "over_odds": -110, "under_odds": -110,
    } for sport, stat in stats.items()]
    monkeypatch.setattr(trainer, "build_training_features", lambda *_args: (rows, {}))
    monkeypatch.setattr(trainer, "build_outcome_training_features", lambda *_args: (rows, {}))
    monkeypatch.setattr(trainer, "_outcome_frame_for_markets", lambda frame, _profiles:
                        frame.assign(**{name: 0.0 for name in trainer.OUTCOME_FEATURES}))
    monkeypatch.setattr(trainer, "_windows", lambda *_args:
                        (("2026-09-01", "2026-09-02", "2026-09-15"),
                         ("2026-09-15", "2026-09-16", "2026-09-29")))

    def fit(frame, _stat, cutoff=None, **_kwargs):
        if frame["sport"].iloc[0] == failed_sport and ((cutoff is None) == (stage == "final")):
            raise RuntimeError("fixture fit failure")
        return object()

    monkeypatch.setattr(trainer, "_fit_market", fit)
    monkeypatch.setattr(trainer, "_fit_paired_history", lambda *_args: object())
    monkeypatch.setattr(trainer, "_classifier_views", lambda *_args, **_kwargs: {"dynamic": {}})
    monkeypatch.setattr(trainer, "_apply_view_policy", lambda *_args: {
        "samples": 40, "wins": 40, "losses": 0, "accuracy": 1.0, "units": 36.4, "luck": None,
    })
    history = tmp_path / "history.jsonl"
    history.write_text("")
    metadata = tmp_path / "metadata.json"
    monkeypatch.setattr(trainer, "CONSENSUS_METADATA_PATH", metadata)
    monkeypatch.setattr(sys, "argv", ["consensus", "--dry-run", "--markets", str(history),
                                     "--outcomes", str(history)])
    if failed_sport == "WNBA":
        with pytest.raises(RuntimeError, match="fixture fit failure"):
            trainer.main()
        return
    assert trainer.main() == 0
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert result["sports"]["WNBA"]["active"] is True
    assert result["sports"][failed_sport]["active"] is False
    assert result["sports"][failed_sport]["policies"] == {}
    assert failed_sport in result["skipped_sports"]
    assert failed_sport not in result["evaluation_windows"]
    assert "fixture fit failure" in captured.err
    assert not metadata.exists()
