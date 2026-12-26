#!/usr/bin/env python3
"""Train four roster-aware prop models and validate their publication consensus."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from player_props.consensus import (  # noqa: E402
    ARTIFACT_DIR,
    CONSENSUS_METADATA_PATH,
    CONSENSUS_VERSION,
    MODEL_PATHS,
    OUTCOME_FEATURES,
    OUTCOME_MARKET_FEATURES,
    TARGET_STATS,
    build_outcome_training_features,
    outcome_features,
    outcome_profile_key,
    season_for_date,
)
from player_props.precision import NUMERIC_FEATURES, build_training_features  # noqa: E402
from player_props.schema import safe_float  # noqa: E402


DEFAULT_MARKETS = REPO_ROOT / "data" / "player_props_training" / "market_history_2026.jsonl"
DEFAULT_OUTCOMES = REPO_ROOT / "data" / "player_props_training" / "outcome_history_2022_2026.jsonl.gz"
# NBA keeps its own per-day graded market shards and outcome corpus so the
# shared files above do not grow past hosting limits.
DEFAULT_NBA_MARKETS = REPO_ROOT / "data" / "player_props_training" / "nba_market_history"
DEFAULT_NBA_OUTCOMES = REPO_ROOT / "data" / "player_props_training" / "nba_outcome_history.jsonl.gz"
NBA_HISTORY_SEASONS = 3
# Preseason minutes are not representative; only these ESPN phases train.
NBA_TRAINING_SEASON_TYPES = {"regular", "postseason", "play-in"}
# Activation must be earned on regular-season markets: NBA validation and
# holdout windows are drawn from regular-season rows only.
NBA_EVALUATION_SEASON_TYPES = {"regular"}
# Sports that soft-skip (keep prior artifacts, warn) when data is missing or a
# fit fails, instead of aborting MLB/WNBA verification.
SOFT_SKIP_SPORTS = {"NFL", "CFB", "NBA"}
TARGET_ACCURACY = 0.70
# Winning 70% of bets priced at -300 loses money, so a rule also has to profit at
# the prices that were posted, and on the holdout by more than luck explains
# (one-sided 5%).
HOLDOUT_LUCK = 1.64
# Going 2-0 proves nothing. No market passes on fewer picks than this, whatever
# its own floors say.
MINIMUM_VALIDATION_PICKS = 25
MINIMUM_HOLDOUT_PICKS = 15
EVALUATION_WINDOW_DAYS = 14
COUNT_GATE_FEATURES = [
    "season_margin",
    "history_margin",
    "season_mean_margin",
    "usage_trend",
    "over_implied",
    "line",
    "season_count",
    "rest_days",
    "season_std",
    "last_actual",
    "last_usage",
]

POLICIES: dict[str, dict[str, dict[str, Any]]] = {
    "MLB": {
        "hits_runs_rbis": {
            "line": 1.5,
            "minimum_season_probability": 0.625,
            "minimum_history_probability": 0.70,
            "minimum_season_rate": 0.50,
            "minimum_history_rate": 0.0,
            "minimum_implied": 0.55,
            "require_classifier_agreement": True,
            "minimum_validation_samples": 8,
            "minimum_holdout_samples": 5,
        },
        "hits": {
            "minimum_season_probability": 0.50,
            "minimum_history_probability": 0.50,
            "minimum_season_rate": 0.50,
            "minimum_history_rate": 0.0,
            "minimum_implied": 0.62,
            "require_classifier_agreement": True,
            "minimum_validation_samples": 15,
            "minimum_holdout_samples": 8,
        },
        "strikeouts": {
            "minimum_season_probability": 0.575,
            "minimum_history_probability": 0.625,
            "minimum_season_rate": 0.60,
            "minimum_history_rate": 0.0,
            "minimum_implied": 0.58,
            "require_classifier_agreement": True,
            "minimum_validation_samples": 20,
            "minimum_holdout_samples": 10,
        },
        "pitcher_walks_allowed": {
            "minimum_season_probability": 0.60,
            "minimum_history_probability": 0.65,
            "minimum_season_rate": 0.55,
            "minimum_history_rate": 0.0,
            "minimum_implied": 0.60,
            "require_classifier_agreement": True,
            "minimum_validation_samples": 10,
            "minimum_holdout_samples": 5,
        },
        "batter_walks": {
            "minimum_season_probability": 0.55,
            "minimum_history_probability": 0.55,
            "minimum_season_rate": 0.55,
            "minimum_history_rate": 0.0,
            "minimum_implied": 0.60,
            "require_classifier_agreement": True,
            "minimum_validation_samples": 25,
            "minimum_holdout_samples": 15,
        },
        "rbis": {
            "minimum_season_probability": 0.55,
            "minimum_history_probability": 0.55,
            "minimum_season_rate": 0.55,
            "minimum_history_rate": 0.0,
            "minimum_implied": 0.60,
            "require_classifier_agreement": True,
            "minimum_validation_samples": 25,
            "minimum_holdout_samples": 15,
        },
    },
    "WNBA": {
        "points": {
            "selection": "Over",
            "minimum_season_probability": 0.55,
            "minimum_history_probability": 0.50,
            "minimum_season_rate": 0.55,
            "minimum_history_rate": 0.0,
            "minimum_implied": 0.55,
            "require_classifier_agreement": True,
            "minimum_validation_samples": 4,
            "minimum_holdout_samples": 2,
        },
        "points_rebounds": {
            "minimum_season_probability": 0.55,
            "minimum_history_probability": 0.50,
            "minimum_season_rate": 0.55,
            "minimum_history_rate": 0.0,
            "minimum_implied": 0.55,
            "require_classifier_agreement": True,
            "minimum_validation_samples": 5,
            "minimum_holdout_samples": 3,
        },
        "points_assists": {
            "minimum_season_probability": 0.55,
            "minimum_history_probability": 0.50,
            "minimum_season_rate": 0.55,
            "minimum_history_rate": 0.0,
            "minimum_implied": 0.55,
            "require_classifier_agreement": True,
            "minimum_validation_samples": 5,
            "minimum_holdout_samples": 3,
        },
        "totalRebounds": {
            "selection": "Over",
            "minimum_history_margin": -2.0,
            "maximum_history_margin": -1.0,
            "minimum_season_mean_margin": -2.0,
            "minimum_usage_trend": 2.0,
            "minimum_implied": 0.0,
            "minimum_validation_samples": 5,
            "minimum_holdout_samples": 3,
            "history_only_publication": True,
        },
        "assists": {
            "selection": "Over",
            "minimum_implied": 0.0,
            "meta_gate_threshold": 0.60,
            "minimum_validation_samples": 5,
            "minimum_holdout_samples": 3,
        },
        "three_pointers_made": {
            "selection": "Over",
            "minimum_implied": 0.0,
            "meta_gate_threshold": 0.60,
            "minimum_validation_samples": 5,
            "minimum_holdout_samples": 3,
        },
    },
}

FOOTBALL_VOLUME_POLICY = {
    "minimum_season_probability": 0.55,
    "minimum_history_probability": 0.50,
    "minimum_season_rate": 0.50,
    "minimum_history_rate": 0.0,
    "minimum_implied": 0.55,
    "require_classifier_agreement": True,
    "minimum_validation_samples": 8,
    "minimum_holdout_samples": 4,
}

POLICIES["NFL"] = {
    "passing_yards": dict(FOOTBALL_VOLUME_POLICY),
    "rushing_yards": dict(FOOTBALL_VOLUME_POLICY),
    "receiving_yards": dict(FOOTBALL_VOLUME_POLICY),
    "receptions": dict(FOOTBALL_VOLUME_POLICY),
}
POLICIES["CFB"] = {
    "passing_yards": dict(FOOTBALL_VOLUME_POLICY),
    "rushing_yards": dict(FOOTBALL_VOLUME_POLICY),
    "receiving_yards": dict(FOOTBALL_VOLUME_POLICY),
    "receptions": dict(FOOTBALL_VOLUME_POLICY),
}

# NBA starts at the strictest existing sample floors (MLB's 25 validation /
# 15 holdout picks) and the same 70% bar; the policy grid may only tighten
# probability/price filters, never the floors or the accuracy target.
NBA_BASE_POLICY = {
    "minimum_season_probability": 0.55,
    "minimum_history_probability": 0.55,
    "minimum_season_rate": 0.55,
    "minimum_history_rate": 0.0,
    "minimum_implied": 0.55,
    "require_classifier_agreement": True,
    "minimum_validation_samples": 25,
    "minimum_holdout_samples": 15,
}
POLICIES["NBA"] = {
    stat_key: dict(NBA_BASE_POLICY)
    for stat_key in (
        "points",
        "totalRebounds",
        "assists",
        "three_pointers_made",
        "points_rebounds",
        "points_assists",
        "points_rebounds_assists",
    )
}


# Mirrors the variants.py publication path exactly: consensus picks reach the board
# only with pick probability >= 0.52 and a LEAN-grade edge of >= 3pp over both the
# vigged implied and the no-vig fair probability, capped at 8 picks per game.
SERVING_PROBABILITY_FLOOR = 0.52
SERVING_EDGE_FLOOR = 0.03
SERVING_MAX_PICKS_PER_EVENT = 8

CLASSIFIER_GRID: dict[str, tuple[Any, ...]] = {
    "selection": (None, "Over", "Under"),
    "minimum_season_probability": (0.50, 0.55, 0.60, 0.65),
    "minimum_history_probability": (0.50, 0.55, 0.60, 0.65),
    "minimum_implied": (0.50, 0.55, 0.60, 0.65, 0.70),
    "minimum_season_rate": (0.50, 0.55, 0.60, 0.65, 0.70),
    "require_classifier_agreement": (True, False),
}
COUNT_GATE_GRID = (0.70, 0.72, 0.75)
SEARCHED_MARKETS = {
    ("MLB", "hits_runs_rbis"),
    ("MLB", "hits"),
    ("MLB", "strikeouts"),
    ("MLB", "pitcher_walks_allowed"),
    ("MLB", "batter_walks"),
    ("MLB", "rbis"),
    ("WNBA", "points"),
    ("WNBA", "points_rebounds"),
    ("WNBA", "points_assists"),
    *(("NBA", stat_key) for stat_key in POLICIES["NBA"]),
}



def _gha_escape(text: str) -> str:
    """Escape newlines/% for GitHub Actions workflow command payloads."""
    return str(text).replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _emit_skipped_sports_warning(skipped_sports: list[str], *, reason: str = "") -> None:
    """Surface soft-skipped sports as a Actions ::warning (verify-only still exits 0).

    Residual honesty: NFL/CFB can land in skipped_sports while --verify-only returns 0.
    Without this annotation, CI looks fully green and ops miss football soft-skips.
    """
    if not skipped_sports:
        return
    sports = ",".join(str(sport) for sport in skipped_sports)
    detail = f"skipped_sports={sports}"
    if reason:
        detail = f"{detail}; {reason}"
    print(
        f"::warning title=Player prop consensus soft-skip::{_gha_escape(detail)}",
        file=sys.stderr,
    )


def _emit_verify_skip_warning(reason: str) -> None:
    """Annotate early --verify-only soft skips (missing history / empty matrices)."""
    detail = str(reason or "verify-only soft skip").strip() or "verify-only soft skip"
    print(
        f"::warning title=Player prop consensus soft-skip::{_gha_escape(detail)}",
        file=sys.stderr,
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _classifier(*, min_child_weight: int = 15) -> Any:
    from xgboost import XGBClassifier  # type: ignore

    return XGBClassifier(
        n_estimators=220 if min_child_weight < 20 else 250,
        max_depth=2,
        learning_rate=0.035 if min_child_weight < 20 else 0.03,
        min_child_weight=min_child_weight,
        subsample=0.85,
        colsample_bytree=0.90,
        reg_lambda=8 if min_child_weight < 20 else 10,
        reg_alpha=0.4 if min_child_weight < 20 else 0.5,
        n_jobs=-1,
        random_state=42,
        eval_metric="logloss",
    )


def _history_classifier(*, min_child_weight: int = 10) -> Any:
    from xgboost import XGBClassifier  # type: ignore

    return XGBClassifier(
        n_estimators=260,
        max_depth=2,
        learning_rate=0.028,
        min_child_weight=min_child_weight,
        subsample=0.85,
        colsample_bytree=0.90,
        reg_lambda=10,
        reg_alpha=0.5,
        n_jobs=-1,
        random_state=42,
        eval_metric="logloss",
    )


def _regressor() -> Any:
    from xgboost import XGBRegressor  # type: ignore

    return XGBRegressor(
        n_estimators=350,
        max_depth=2,
        learning_rate=0.025,
        min_child_weight=10,
        subsample=0.85,
        colsample_bytree=0.90,
        reg_lambda=10,
        reg_alpha=0.5,
        n_jobs=-1,
        random_state=42,
        objective="reg:squarederror",
    )


def _fit_market(frame: Any, stat_key: str, cutoff: str | None = None, *, min_child_weight: int = 15) -> Any | None:
    rows = frame[frame["stat_key"].eq(stat_key)]
    if cutoff:
        rows = rows[rows["date"].le(cutoff)]
    if rows.empty or rows["over_outcome"].nunique() < 2:
        return None
    model = _classifier(min_child_weight=min_child_weight)
    model.fit(rows[NUMERIC_FEATURES], rows["over_outcome"].astype(int))
    return model


def _fit_paired_history(frame: Any, stat_key: str, cutoff: str | None = None) -> Any | None:
    rows = frame[frame["stat_key"].eq(stat_key)]
    if cutoff:
        rows = rows[rows["date"].le(cutoff)]
    if rows.empty or rows["over_outcome"].nunique() < 2:
        return None
    columns = [
        name if name in {"line", "over_implied", "under_implied"} else f"history_{name}"
        for name in NUMERIC_FEATURES
    ]
    training = rows[columns].copy()
    training.columns = NUMERIC_FEATURES
    model = _classifier()
    model.fit(training, rows["over_outcome"].astype(int))
    return model


def _fit_hrr_history(outcomes: Any, cutoff: str | None = None) -> Any:
    rows = outcomes[outcomes["sport"].eq("MLB") & outcomes["stat_key"].eq("hits_runs_rbis")]
    if cutoff:
        rows = rows[rows["date"].le(cutoff)]
    model = _classifier(min_child_weight=20)
    model.fit(rows[OUTCOME_FEATURES], (rows["actual"] > 1.5).astype(int))
    return model


def _fit_mlb_outcome_market_history(frame: Any, stat_key: str, cutoff: str | None = None) -> Any:
    rows = frame[frame["sport"].eq("MLB") & frame["stat_key"].eq(stat_key)]
    if cutoff:
        rows = rows[rows["date"].le(cutoff)]
    min_child_weight = (
        20
        if stat_key in {"hits", "batter_walks", "rbis"}
        else 8
        if stat_key in {"strikeouts", "pitcher_walks_allowed"}
        else 10
    )
    model = _history_classifier(min_child_weight=min_child_weight)
    model.fit(rows[OUTCOME_MARKET_FEATURES], rows["over_outcome"].astype(int))
    return model


def _fit_outcome_market_history(frame: Any, sport: str, stat_key: str, cutoff: str | None = None) -> Any | None:
    """Three-season roster-aware history classifier (same family as MLB's)."""
    rows = frame[frame["sport"].eq(sport) & frame["stat_key"].eq(stat_key)]
    if cutoff:
        rows = rows[rows["date"].le(cutoff)]
    if rows.empty or rows["over_outcome"].nunique() < 2:
        return None
    model = _history_classifier(min_child_weight=15)
    model.fit(rows[OUTCOME_MARKET_FEATURES], rows["over_outcome"].astype(int))
    return model


def _read_nba_market_rows(directory: Path) -> list[dict[str, Any]]:
    """Graded pregame NBA markets from daily shards, preseason excluded."""
    rows: list[dict[str, Any]] = []
    if not directory.is_dir():
        return rows
    for path in sorted(directory.glob("*.jsonl.gz")):
        for row in _read_jsonl(path):
            if str(row.get("sport") or "").upper() != "NBA":
                continue
            if str(row.get("season_type") or "") not in NBA_TRAINING_SEASON_TYPES:
                continue
            if str(row.get("market_format") or "total") != "total":
                continue
            if str(row.get("stat_key") or "") not in TARGET_STATS["NBA"]:
                continue
            rows.append(row)
    return rows


def _nba_history_seasons(market_rows: list[dict[str, Any]]) -> set[int]:
    seasons = [
        int(row.get("season") or season_for_date("NBA", str(row.get("date") or "")))
        for row in market_rows
        if str(row.get("sport") or "").upper() == "NBA"
    ]
    if not seasons:
        return set()
    latest = max(seasons)
    return set(range(latest - NBA_HISTORY_SEASONS + 1, latest + 1))


def _season_reset_training_features(market_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Market features that reset each season for cross-year NBA seasons."""
    other = [row for row in market_rows if str(row.get("sport") or "").upper() != "NBA"]
    features, profiles = build_training_features(other)
    nba_by_season: dict[int, list[dict[str, Any]]] = {}
    for row in market_rows:
        if str(row.get("sport") or "").upper() == "NBA":
            season = int(row.get("season") or season_for_date("NBA", str(row.get("date") or "")))
            nba_by_season.setdefault(season, []).append(row)
    nba_profiles: dict[str, Any] = {}
    for season in sorted(nba_by_season):
        season_features, season_profiles = build_training_features(nba_by_season[season])
        features.extend(season_features)
        nba_profiles = dict(season_profiles)  # serving uses the latest season only
    merged = dict(profiles)
    merged.update(nba_profiles)
    return features, merged


def _outcome_profiles(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(outcome_profile_key(row.get("sport"), row.get("athlete_id"), row.get("stat_key")), []).append(row)
    return {
        key: sorted(profile, key=lambda row: (str(row.get("date") or ""), str(row.get("event_id") or "")))
        for key, profile in grouped.items()
    }


def _sport_outcome_profiles(profiles: dict[str, Any], sport: str) -> dict[str, Any]:
    """NBA artifacts carry NBA profiles only; other artifacts stay as before (no NBA)."""
    if sport == "NBA":
        return {key: value for key, value in profiles.items() if key.startswith("NBA|")}
    return {key: value for key, value in profiles.items() if not key.startswith("NBA|")}


def _fit_wnba_count(outcomes: Any, stat_key: str, cutoff: str | None, *, season_only: bool) -> Any:
    rows = outcomes[outcomes["sport"].eq("WNBA") & outcomes["stat_key"].eq(stat_key)]
    if season_only:
        rows = rows[rows["season"].eq(2026)]
        columns = [name for name in OUTCOME_FEATURES if not name.startswith("all_")]
    else:
        columns = OUTCOME_FEATURES
    if cutoff:
        rows = rows[rows["date"].le(cutoff)]
    model = _regressor()
    model.fit(rows[columns], rows["actual"])
    return model


def _market_probability(model: Any, frame: Any) -> Any:
    return model.predict_proba(frame[NUMERIC_FEATURES])[:, 1]


def _outcome_frame_for_markets(rows: Any, profiles: dict[str, list[dict[str, Any]]]) -> Any:
    import pandas as pd  # type: ignore

    output: list[dict[str, Any]] = []
    for row in rows.to_dict("records"):
        profile = profiles.get(outcome_profile_key(row.get("sport"), row.get("athlete_id"), row.get("stat_key")))
        built = outcome_features(
            profile or [], target_date=str(row.get("date") or ""), sport=str(row.get("sport") or "")
        )
        if built:
            output.append({**row, **built})
    return pd.DataFrame(output)


def _synthetic_count_line(value: Any) -> float:
    number = safe_float(value, 0.0)
    if not math.isfinite(number):
        number = 0.0
    return max(0.5, math.floor(max(0.0, number)) + 0.5)


def _synthetic_count_rows(outcome_frame: Any, sport: str, stat_key: str) -> Any:
    rows = outcome_frame[
        outcome_frame["sport"].eq(sport)
        & outcome_frame["stat_key"].eq(stat_key)
    ].copy()
    if rows.empty:
        return rows
    rows["line"] = rows["season_mean"].map(_synthetic_count_line)
    rows["over_odds"] = -110
    rows["under_odds"] = -110
    rows["over_implied"] = 0.5238
    rows["under_implied"] = 0.5238
    rows["market_format"] = "synthetic_total"
    rows["over_outcome"] = (rows["actual"] > rows["line"]).astype(int)
    rows["market_priced"] = False
    rows["pricing_type"] = "synthetic"
    rows["line_source"] = "in_house_3pm_model" if stat_key == "three_pointers_made" else "in_house_count_model"
    return rows


def _count_market_rows(
    outcome_market: Any,
    outcome_frame: Any,
    sport: str,
    stat_key: str,
    *,
    start: str | None = None,
    end: str | None = None,
) -> Any:
    rows = outcome_market[
        outcome_market["sport"].eq(sport)
        & outcome_market["stat_key"].eq(stat_key)
    ]
    if rows.empty and sport == "WNBA" and stat_key == "three_pointers_made":
        rows = _synthetic_count_rows(outcome_frame, sport, stat_key)
    if start and end:
        rows = rows[rows["date"].between(start, end)]
    return rows


def _one_per_event(rows: Any, *, score: str) -> Any:
    if rows.empty:
        return rows
    return rows.sort_values(["event_id", score], ascending=[True, False]).drop_duplicates("event_id")


def _graded(outcomes: Any, implied: Any) -> dict[str, Any]:
    """Wins, and profit in units at one unit a pick. No posted price means no profit to report."""
    import numpy as np  # type: ignore

    won = np.asarray(outcomes, dtype=int)
    samples = int(won.size)
    wins = int(won.sum()) if samples else 0
    result: dict[str, Any] = {
        "samples": samples,
        "wins": wins,
        "losses": samples - wins,
        "accuracy": wins / samples if samples else None,
        "needed": None,
        "units": None,
        "luck": None,
    }
    if implied is None or not samples:
        return result
    price = np.asarray(implied, dtype=float)
    if not np.all(np.isfinite(price) & (price > 0) & (price < 1)):
        return result
    profit = np.where(won == 1, 1.0 / price - 1.0, -1.0)
    spread = float(profit.std(ddof=1)) if samples > 1 else 0.0
    result["needed"] = round(float(price.mean()), 4)
    result["units"] = round(float(profit.sum()), 2)
    # How many standard errors the average profit sits above zero.
    result["luck"] = round(float(profit.mean()) / (spread / math.sqrt(samples)), 2) if spread > 0 else None
    return result


def _earned(result: dict[str, Any], minimum_samples: int, *, luck: float | None = None) -> bool:
    """Enough picks, the target share of winners, and a profit at the posted prices."""
    if (
        result["samples"] < minimum_samples
        or safe_float(result["accuracy"]) < TARGET_ACCURACY
        or safe_float(result.get("units")) <= 0
    ):
        return False
    return luck is None or result.get("luck") is None or safe_float(result["luck"]) >= luck


def _passes_both_windows(policy: dict[str, Any], validation: dict[str, Any], holdout: dict[str, Any]) -> bool:
    return bool(
        _earned(validation, max(MINIMUM_VALIDATION_PICKS, int(policy["minimum_validation_samples"])))
        and _earned(holdout, max(MINIMUM_HOLDOUT_PICKS, int(policy["minimum_holdout_samples"])), luck=HOLDOUT_LUCK)
    )


def _metrics(rows: Any) -> dict[str, Any]:
    """Count rules only take Overs. A made-up -110 on a line no book posted is not a price."""
    if not len(rows):
        return _graded([], None)
    priced = "over_implied" in rows and ("market_priced" not in rows or not rows["market_priced"].eq(False).any())
    return _graded(rows["selected_outcome"], rows["over_implied"] if priced else None)


def _classifier_views(
    rows: Any,
    *,
    season_model: Any,
    history_model: Any,
    hrr_history: bool = False,
    outcome_market_history: bool = False,
) -> dict[str, dict[str, Any]]:
    """Precompute selection-mode views once so policy grids evaluate as cheap masks."""
    import numpy as np  # type: ignore
    import pandas as pd  # type: ignore

    frame = rows.copy()
    if frame.empty:
        empty = np.zeros(0)
        view = {
            "selected_outcome": empty.astype(int),
            "season_probability": empty,
            "history_probability": empty,
            "selected_implied": empty,
            "fair_probability": empty,
            "season_rate": empty,
            "history_rate": empty,
            "agreement": empty.astype(bool),
            "event_id": empty.astype(str),
        }
        return {"dynamic": dict(view), "Over": dict(view), "Under": dict(view)}
    season_over = np.asarray(_market_probability(season_model, frame), dtype=float)
    if hrr_history:
        history_over = np.asarray(history_model.predict_proba(frame[OUTCOME_FEATURES])[:, 1], dtype=float)
        history_rate_over = np.full(len(frame), 0.5)
    elif outcome_market_history:
        history_over = np.asarray(history_model.predict_proba(frame[OUTCOME_MARKET_FEATURES])[:, 1], dtype=float)
        history_rate_over = pd.to_numeric(frame["over_rate"], errors="coerce").to_numpy(dtype=float)
    else:
        history_input = frame[
            [name if name in {"line", "over_implied", "under_implied"} else f"history_{name}" for name in NUMERIC_FEATURES]
        ].copy()
        history_input.columns = NUMERIC_FEATURES
        history_over = np.asarray(history_model.predict_proba(history_input)[:, 1], dtype=float)
        history_rate_over = pd.to_numeric(frame["history_over_rate"], errors="coerce").to_numpy(dtype=float)
    over_outcome = frame["over_outcome"].to_numpy(dtype=int)
    over_implied = pd.to_numeric(frame["over_implied"], errors="coerce").to_numpy(dtype=float)
    under_implied = pd.to_numeric(frame["under_implied"], errors="coerce").to_numpy(dtype=float)
    over_rate = pd.to_numeric(frame["over_rate"], errors="coerce").to_numpy(dtype=float)
    event_id = frame["event_id"].astype(str).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        hold = over_implied + under_implied
        fair_over = np.where(hold > 0, over_implied / hold, np.nan)
    views: dict[str, dict[str, Any]] = {}
    for mode in ("dynamic", "Over", "Under"):
        if mode == "Over":
            selected_outcome = over_outcome
            season_probability = season_over
            history_probability = history_over
            selected_implied = over_implied
            fair_probability = fair_over
            season_rate = over_rate
            history_rate = history_rate_over
            agreement = (season_over >= 0.5) & (history_over >= 0.5)
        elif mode == "Under":
            selected_outcome = 1 - over_outcome
            season_probability = 1.0 - season_over
            history_probability = 1.0 - history_over
            selected_implied = under_implied
            fair_probability = 1.0 - fair_over
            season_rate = 1.0 - over_rate
            history_rate = 1.0 - history_rate_over
            agreement = (season_over < 0.5) & (history_over < 0.5)
        else:
            is_over = season_over >= 0.5
            selected_outcome = np.where(is_over, over_outcome, 1 - over_outcome)
            season_probability = np.where(is_over, season_over, 1.0 - season_over)
            history_probability = np.where(is_over, history_over, 1.0 - history_over)
            selected_implied = np.where(is_over, over_implied, under_implied)
            fair_probability = np.where(is_over, fair_over, 1.0 - fair_over)
            season_rate = np.where(is_over, over_rate, 1.0 - over_rate)
            history_rate = np.where(is_over, history_rate_over, 1.0 - history_rate_over)
            agreement = (season_over >= 0.5) == (history_over >= 0.5)
        views[mode] = {
            "selected_outcome": selected_outcome,
            "season_probability": season_probability,
            "history_probability": history_probability,
            "selected_implied": selected_implied,
            "fair_probability": fair_probability,
            "season_rate": season_rate,
            "history_rate": history_rate,
            "agreement": agreement,
            "event_id": event_id,
        }
    return views


def _apply_view_policy(view: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
    import numpy as np  # type: ignore

    pick_probability = np.clip((view["season_probability"] + view["history_probability"]) / 2.0, 0.01, 0.99)
    baseline = np.fmax(view["selected_implied"], view["fair_probability"])
    with np.errstate(invalid="ignore"):
        qualified = (
            (view["season_probability"] >= safe_float(policy.get("minimum_season_probability")))
            & (view["history_probability"] >= safe_float(policy.get("minimum_history_probability")))
            & (view["season_rate"] >= safe_float(policy.get("minimum_season_rate")))
            & (view["history_rate"] >= safe_float(policy.get("minimum_history_rate")))
            & (view["selected_implied"] >= safe_float(policy.get("minimum_implied")))
            & (pick_probability >= SERVING_PROBABILITY_FLOOR)
            & (pick_probability - baseline >= SERVING_EDGE_FLOOR)
            & np.isfinite(view["selected_implied"])
        )
    if policy.get("require_classifier_agreement"):
        qualified = qualified & view["agreement"]
    index = np.flatnonzero(qualified)
    if index.size == 0:
        return _graded([], None)
    score = (view["season_probability"] + view["history_probability"] + view["selected_implied"]) / 3.0
    ordered = sorted(index.tolist(), key=lambda position: -score[position])
    picks_per_event: dict[str, int] = {}
    chosen: list[int] = []
    for position in ordered:
        event = view["event_id"][position]
        if picks_per_event.get(event, 0) >= SERVING_MAX_PICKS_PER_EVENT:
            continue
        picks_per_event[event] = picks_per_event.get(event, 0) + 1
        chosen.append(position)
    return _graded(view["selected_outcome"][chosen], view["selected_implied"][chosen])


def _search_classifier_policy(
    validation_views: dict[str, dict[str, Any]],
    base_policy: dict[str, Any],
) -> tuple[tuple[dict[str, Any], dict[str, Any]] | None, dict[str, Any] | None]:
    """Choose one rule from the grid on the validation window alone.

    The grid has 2,400 rules a market. Ranking them on the later holdout too, as this
    did until Dec 25 2026, let the holdout pick the winner it was meant to judge: the
    one rule it ever switched on for the NBA (assists Overs) was 29-10 on that holdout
    and 9-15 over the days that followed. The caller scores the holdout once.
    """
    import itertools

    floor = max(MINIMUM_VALIDATION_PICKS, int(base_policy["minimum_validation_samples"]))
    best_key: tuple[float, float] | None = None
    best: tuple[dict[str, Any], dict[str, Any]] | None = None
    near_key: tuple[float, float] | None = None
    near: dict[str, Any] | None = None
    for selection, season_p, history_p, implied, season_r, agreement in itertools.product(
        CLASSIFIER_GRID["selection"],
        CLASSIFIER_GRID["minimum_season_probability"],
        CLASSIFIER_GRID["minimum_history_probability"],
        CLASSIFIER_GRID["minimum_implied"],
        CLASSIFIER_GRID["minimum_season_rate"],
        CLASSIFIER_GRID["require_classifier_agreement"],
    ):
        chosen = {
            "minimum_season_probability": season_p,
            "minimum_history_probability": history_p,
            "minimum_implied": implied,
            "minimum_season_rate": season_r,
            "require_classifier_agreement": agreement,
        }
        candidate = {key: value for key, value in base_policy.items() if key != "selection"}
        if selection:
            candidate["selection"] = selection
        candidate.update(chosen)
        validation = _apply_view_policy(validation_views[selection or "dynamic"], candidate)
        if validation["samples"] < floor:
            continue
        accuracy = safe_float(validation["accuracy"])
        samples = float(validation["samples"])
        if near_key is None or (accuracy, samples) > near_key:
            near_key = (accuracy, samples)
            near = {"policy": {"selection": selection, **chosen}, "validation": validation}
        if _earned(validation, floor) and (best_key is None or (samples, accuracy) > best_key):
            best_key = (samples, accuracy)
            best = (candidate, validation)
    return best, near


def _evaluate_count_policy(
    rows: Any,
    *,
    season_model: Any,
    history_model: Any,
    policy: dict[str, Any],
) -> dict[str, Any]:
    frame = _count_prediction_frame(
        rows,
        season_model=season_model,
        history_model=history_model,
    )
    qualified = (
        (frame["over_implied"] >= safe_float(policy.get("minimum_implied")))
        & (frame["season_margin"] >= safe_float(policy.get("minimum_season_margin"), -99))
        & (frame["season_margin"] <= safe_float(policy.get("maximum_season_margin"), 99))
        & (frame["history_margin"] >= safe_float(policy.get("minimum_history_margin"), -99))
        & (frame["history_margin"] <= safe_float(policy.get("maximum_history_margin"), 99))
        & (frame["season_mean_margin"] >= safe_float(policy.get("minimum_season_mean_margin"), -99))
        & (frame["usage_trend"] >= safe_float(policy.get("minimum_usage_trend"), -99))
        & (frame["season_count"] >= 5)
    )
    selected = frame[qualified].copy()
    selected["consensus_score"] = selected["over_implied"]
    return _metrics(_one_per_event(selected, score="consensus_score"))


def _count_prediction_frame(rows: Any, *, season_model: Any, history_model: Any) -> Any:
    season_columns = [name for name in OUTCOME_FEATURES if not name.startswith("all_")]
    frame = rows.copy()
    frame["season_projection"] = season_model.predict(frame[season_columns])
    frame["history_projection"] = history_model.predict(frame[OUTCOME_FEATURES])
    frame["season_margin"] = frame["season_projection"] - frame["line"]
    frame["history_margin"] = frame["history_projection"] - frame["line"]
    frame["season_mean_margin"] = frame["season_mean"] - frame["line"]
    frame["usage_trend"] = frame["usage_mean3"] - frame["usage_mean10"]
    frame["selected_outcome"] = frame["over_outcome"]
    return frame


def _fit_count_gate(frame: Any) -> Any | None:
    # An empty or single-class validation window cannot produce a two-sided gate.
    if frame.empty or frame["over_outcome"].nunique(dropna=True) < 2:
        return None

    from sklearn.ensemble import ExtraTreesClassifier  # type: ignore
    from sklearn.impute import SimpleImputer  # type: ignore
    from sklearn.pipeline import Pipeline  # type: ignore

    gate = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        (
            "classifier",
            ExtraTreesClassifier(
                n_estimators=500,
                max_depth=None,
                min_samples_leaf=10,
                max_features=0.8,
                class_weight="balanced",
                n_jobs=-1,
                random_state=42,
            ),
        ),
    ])
    try:
        gate.fit(frame[COUNT_GATE_FEATURES], frame["over_outcome"].astype(int))
    except ValueError as exc:
        print(f"[player-prop-consensus] count gate could not fit: {exc}", file=sys.stderr)
        return None
    return gate


def _evaluate_count_gate(frame: Any, gate: Any | None, threshold: float) -> dict[str, Any]:
    if gate is None or frame.empty:
        return _metrics(frame.iloc[0:0])
    selected = frame.copy()
    selected["consensus_score"] = gate.predict_proba(selected[COUNT_GATE_FEATURES])[:, 1]
    selected = selected[(selected["consensus_score"] >= threshold) & (selected["season_count"] >= 5)]
    return _metrics(_one_per_event(selected, score="consensus_score"))


def _windows(
    sport: str,
    market_rows: list[dict[str, Any]],
) -> tuple[tuple[str, str, str], tuple[str, str, str]]:
    """Build two non-overlapping rolling-origin windows from graded market history.

    Each tuple is ``(train_cutoff, evaluation_start, evaluation_end)``. The
    previous implementation embedded June/July 2026 dates, so a daily retrain
    could score a candidate on stale evidence after new results arrived.
    """
    dates: list[date] = []
    for row in market_rows:
        if str(row.get("sport") or "").upper() != sport:
            continue
        try:
            dates.append(date.fromisoformat(str(row.get("date") or "")))
        except ValueError:
            continue
    if not dates:
        raise ValueError(f"No dated {sport} market rows are available for consensus validation")

    holdout_end = max(dates)
    holdout_start = holdout_end - timedelta(days=EVALUATION_WINDOW_DAYS - 1)
    validation_end = holdout_start - timedelta(days=1)
    validation_start = validation_end - timedelta(days=EVALUATION_WINDOW_DAYS - 1)
    return (
        ((validation_start - timedelta(days=1)).isoformat(), validation_start.isoformat(), validation_end.isoformat()),
        ((holdout_start - timedelta(days=1)).isoformat(), holdout_start.isoformat(), holdout_end.isoformat()),
    )


def _sport_is_active(metadata: dict[str, Any] | None, sport: str) -> bool:
    if not isinstance(metadata, dict):
        return False
    sports = metadata.get("sports")
    if not isinstance(sports, dict):
        return False
    sport_metadata = sports.get(sport)
    return isinstance(sport_metadata, dict) and sport_metadata.get("active") is True


def _publication_plan(
    candidate_metadata: dict[str, Any],
    existing_metadata: dict[str, Any] | None,
) -> tuple[dict[str, Any], set[str]]:
    """Publish what passes, and switch off a sport that was tested again and failed.

    A sport that could not be tested (no data, or a fit that failed) keeps what it had.
    """
    candidate_sports = candidate_metadata.get("sports")
    if not isinstance(candidate_sports, dict):
        raise ValueError("Candidate consensus metadata must include per-sport results")

    existing_sports = (
        existing_metadata.get("sports")
        if isinstance(existing_metadata, dict) and isinstance(existing_metadata.get("sports"), dict)
        else {}
    )
    untested = set(candidate_metadata.get("skipped_sports") or [])
    publication_sports: dict[str, Any] = {}
    publish_artifacts_for: set[str] = set()
    preserved_sports: list[str] = []
    for sport, candidate_sport in candidate_sports.items():
        if not isinstance(candidate_sport, dict):
            raise ValueError(f"Candidate consensus metadata for {sport} is invalid")
        existing_sport = existing_sports.get(sport)
        if candidate_sport.get("active") is True:
            publication_sports[sport] = candidate_sport
            publish_artifacts_for.add(sport)
        elif sport in untested and isinstance(existing_sport, dict) and existing_sport.get("active") is True:
            publication_sports[sport] = existing_sport
            preserved_sports.append(sport)
        else:
            publication_sports[sport] = candidate_sport

    publication_metadata = dict(candidate_metadata)
    publication_metadata["sports"] = publication_sports
    publication_metadata["active"] = any(
        sport_metadata.get("active") is True
        for sport_metadata in publication_sports.values()
        if isinstance(sport_metadata, dict)
    )
    if preserved_sports:
        publication_metadata["preserved_sports"] = preserved_sports
    else:
        publication_metadata.pop("preserved_sports", None)
    return publication_metadata, publish_artifacts_for


def _active_rules(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """The rules a metadata file lets through, by sport and market."""
    sports = metadata.get("sports") if isinstance(metadata, dict) else None
    return {
        sport: sorted(entry.get("policies") or {})
        for sport, entry in (sports or {}).items()
        if isinstance(entry, dict) and entry.get("active") is True
    }


def _restrict_publication(
    publication_metadata: dict[str, Any],
    publish_artifacts_for: set[str],
    existing_metadata: dict[str, Any] | None,
    requested_sports: set[str],
) -> tuple[dict[str, Any], set[str]]:
    """Limit a write run to ``requested_sports`` (e.g. daily NBA activation).

    Other sports keep their existing metadata entries and artifacts, so the
    metadata never describes an artifact this run did not write and a daily
    activation check never rewrites another sport's model files.
    """
    if not requested_sports:
        return publication_metadata, publish_artifacts_for
    existing_sports = (
        existing_metadata.get("sports")
        if isinstance(existing_metadata, dict) and isinstance(existing_metadata.get("sports"), dict)
        else {}
    )
    sports = dict(publication_metadata.get("sports") or {})
    for sport in list(sports):
        if sport not in requested_sports and isinstance(existing_sports.get(sport), dict):
            sports[sport] = existing_sports[sport]
    merged = dict(publication_metadata)
    merged["sports"] = sports
    merged["active"] = any(
        sport_metadata.get("active") is True
        for sport_metadata in sports.values()
        if isinstance(sport_metadata, dict)
    )
    if isinstance(existing_metadata, dict) and isinstance(existing_metadata.get("evaluation_windows"), dict):
        windows = dict(merged.get("evaluation_windows") or {})
        for sport, window in existing_metadata["evaluation_windows"].items():
            if sport not in requested_sports:
                windows[sport] = window
        merged["evaluation_windows"] = windows
    return merged, {sport for sport in publish_artifacts_for if sport in requested_sports}



def _atomic_write_text(path: Path, content: str) -> None:
    """Write text via temp+os.replace so a crash cannot truncate active metadata."""
    import os
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--markets", type=Path, default=DEFAULT_MARKETS)
    parser.add_argument("--outcomes", type=Path, default=DEFAULT_OUTCOMES)
    parser.add_argument("--nba-markets", type=Path, default=DEFAULT_NBA_MARKETS)
    parser.add_argument("--nba-outcomes", type=Path, default=DEFAULT_NBA_OUTCOMES)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Train and evaluate the candidate without replacing published artifacts.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Evaluate a candidate for routine refresh without replacing published artifacts.",
    )
    parser.add_argument(
        "--publish-sports",
        default="",
        help="Comma-separated sports this write run may publish (default: all).",
    )
    args = parser.parse_args()
    publish_sports = {
        sport.strip().upper() for sport in str(args.publish_sports or "").split(",") if sport.strip()
    }
    unknown_sports = sorted(publish_sports - set(POLICIES))
    if unknown_sports:
        parser.error(f"unknown --publish-sports: {', '.join(unknown_sports)}")
    if args.verify_only:
        missing = [
            label for label, path in (("market history", args.markets), ("outcome history", args.outcomes))
            if not path.is_file()
        ]
        if missing:
            reason = f"missing {', '.join(missing)}"
            _emit_verify_skip_warning(reason)
            print(json.dumps({"status": "skipped", "reason": reason,
                              "artifacts": "unchanged"}, sort_keys=True))
            return 0
    market_rows = _read_jsonl(args.markets.resolve())
    nba_market_rows = _read_nba_market_rows(args.nba_markets.resolve()) if "NBA" in POLICIES else []
    market_rows.extend(nba_market_rows)
    nba_seasons = _nba_history_seasons(nba_market_rows)
    evaluation_windows: dict[str, tuple[tuple[str, str, str], tuple[str, str, str]]] = {}
    skipped_sports: list[str] = []
    nba_evaluation_rows = [
        row for row in nba_market_rows if str(row.get("season_type") or "") in NBA_EVALUATION_SEASON_TYPES
    ]
    for sport in POLICIES:
        try:
            evaluation_windows[sport] = _windows(sport, nba_evaluation_rows if sport == "NBA" else market_rows)
        except ValueError:
            if sport in SOFT_SKIP_SPORTS:
                if sport not in skipped_sports:
                    skipped_sports.append(sport)
                print(
                    f"[player-prop-consensus] soft-skip {sport}: no dated market windows",
                    file=sys.stderr,
                )
                continue
            if args.verify_only:
                reason = f"no dated {sport} market rows"
                _emit_skipped_sports_warning(skipped_sports, reason="partial soft-skip before hard verify abort")
                _emit_verify_skip_warning(reason)
                print(json.dumps({"status": "skipped", "reason": reason,
                                  "artifacts": "unchanged",
                                  "skipped_sports": list(skipped_sports)}, sort_keys=True))
                return 0
            raise
    outcome_rows = [
        row for row in _read_jsonl(args.outcomes.resolve())
        if str(row.get("stat_key") or "") in TARGET_STATS.get(str(row.get("sport") or "").upper(), set())
        and (
            (
                str(row.get("sport") or "").upper() == "MLB"
                and int(row.get("season") or 0) in {2022, 2023, 2024, 2025, 2026}
            )
            or (
                str(row.get("sport") or "").upper() == "WNBA"
                and int(row.get("season") or 0) in {2024, 2025, 2026}
            )
            or (
                str(row.get("sport") or "").upper() in {"NFL", "CFB"}
                and int(row.get("season") or 0) in {2024, 2025, 2026}
            )
        )
    ]
    if nba_seasons and args.nba_outcomes.is_file():
        outcome_rows.extend(
            row for row in _read_jsonl(args.nba_outcomes.resolve())
            if str(row.get("sport") or "").upper() == "NBA"
            and str(row.get("stat_key") or "") in TARGET_STATS["NBA"]
            and int(row.get("season") or 0) in nba_seasons
        )
    prior_rows = [
        row for row in outcome_rows
        if int(row.get("season") or 0) in {2024, 2025} and str(row.get("sport") or "").upper() != "NBA"
    ]
    season_features, season_profiles = _season_reset_training_features(market_rows)
    history_features, history_profiles = build_training_features(market_rows, prior_rows)
    # NBA trains only on market rows, so it needs player profiles but not the
    # per-game outcome feature matrix (quadratic over three seasons of logs).
    outcome_feature_rows, outcome_profiles = build_outcome_training_features(
        [row for row in outcome_rows if str(row.get("sport") or "").upper() != "NBA"]
    )
    outcome_profiles.update(
        _outcome_profiles([row for row in outcome_rows if str(row.get("sport") or "").upper() == "NBA"])
    )
    if args.verify_only:
        missing_features = [
            f"{sport} {label}"
            for sport in ("MLB", "WNBA")
            for label, rows in (("market features", season_features),
                                ("history features", history_features),
                                ("outcome features", outcome_feature_rows))
            if not any(str(row.get("sport") or "").upper() == sport for row in rows)
        ]
        if missing_features:
            reason = f"missing {', '.join(missing_features)}"
            _emit_skipped_sports_warning(skipped_sports, reason="soft-skip before empty-matrix verify abort")
            _emit_verify_skip_warning(reason)
            print(json.dumps({"status": "skipped", "reason": reason,
                              "artifacts": "unchanged",
                              "skipped_sports": list(skipped_sports)}, sort_keys=True))
            return 0

    import joblib  # type: ignore
    import pandas as pd  # type: ignore

    season_frame = pd.DataFrame(season_features)
    merge_keys = [
        "sport", "date", "event_id", "athlete_id", "stat_key", "line", "market_format",
        "over_outcome", "over_odds", "under_odds", "over_implied", "under_implied",
    ]
    history_frame = pd.DataFrame(history_features)
    history_prefixed = history_frame.rename(
        columns={name: f"history_{name}" for name in NUMERIC_FEATURES if name not in merge_keys}
    )
    paired = season_frame.merge(
        history_prefixed[merge_keys + [f"history_{name}" for name in NUMERIC_FEATURES if name not in merge_keys]],
        on=merge_keys,
    )
    outcome_frame = pd.DataFrame(outcome_feature_rows)
    # The frames hold everything from here on; the row lists behind them run to gigabytes.
    season_features, history_features, outcome_feature_rows = [], [], []
    del history_frame, history_prefixed
    outcome_market = _outcome_frame_for_markets(season_frame, outcome_profiles)
    outcome_for_pair = outcome_market[merge_keys + OUTCOME_FEATURES].rename(
        columns={name: f"outcome_{name}" for name in OUTCOME_FEATURES}
    )
    paired_outcome = paired.merge(
        outcome_for_pair,
        on=merge_keys,
        how="inner",
    )

    validation_results: dict[str, dict[str, dict[str, Any]]] = {sport: {} for sport in POLICIES}
    count_gate_models: dict[str, Any] = {}
    for sport, sport_policies in POLICIES.items():
        if sport not in evaluation_windows:
            continue
        try:
            validation_window, holdout_window = evaluation_windows[sport]
            for stat_key, policy in sport_policies.items():
                if sport == "WNBA" and stat_key in {"assists", "three_pointers_made"}:
                    prediction_frames: list[Any] = []
                    for cutoff, start, end in (validation_window, holdout_window):
                        season_model = _fit_wnba_count(outcome_frame, stat_key, cutoff, season_only=True)
                        history_model = _fit_wnba_count(outcome_frame, stat_key, cutoff, season_only=False)
                        rows = _count_market_rows(
                            outcome_market,
                            outcome_frame,
                            sport,
                            stat_key,
                            start=start,
                            end=end,
                        )
                        prediction_frames.append(
                            _count_prediction_frame(
                                rows,
                                season_model=season_model,
                                history_model=history_model,
                            )
                        )
                    gate = _fit_count_gate(prediction_frames[0])
                    if gate is not None:
                        count_gate_models[stat_key] = gate
                    else:
                        print(
                            f"[player-prop-consensus] skipped {sport} {stat_key} count gate "
                            f"({len(prediction_frames[0])} validation rows)",
                            file=sys.stderr,
                        )
                    base_threshold = safe_float(policy.get("meta_gate_threshold"), 0.60)
                    threshold = base_threshold
                    validation = _evaluate_count_gate(prediction_frames[0], gate, base_threshold)
                    best_gate_key: tuple[float, float] | None = None
                    # The holdout never chooses the threshold; it is scored once below.
                    for candidate_threshold in sorted({base_threshold, *COUNT_GATE_GRID}):
                        candidate_validation = _evaluate_count_gate(prediction_frames[0], gate, candidate_threshold)
                        if not _earned(candidate_validation, int(policy["minimum_validation_samples"])):
                            continue
                        key = (float(candidate_validation["samples"]), safe_float(candidate_validation["accuracy"]))
                        if best_gate_key is None or key > best_gate_key:
                            best_gate_key = key
                            threshold = candidate_threshold
                            validation = candidate_validation
                    holdout = _evaluate_count_gate(prediction_frames[1], gate, threshold)
                    active = _passes_both_windows(policy, validation, holdout)
                    validation_results[sport][stat_key] = {
                        **policy,
                        "meta_gate_threshold": threshold,
                        "active": active,
                        "validation": validation,
                        "holdout": holdout,
                    }
                    continue
                if sport == "WNBA" and stat_key == "totalRebounds":
                    evaluations: list[dict[str, Any]] = []
                    for cutoff, start, end in (validation_window, holdout_window):
                        season_model = _fit_wnba_count(outcome_frame, stat_key, cutoff, season_only=True)
                        history_model = _fit_wnba_count(outcome_frame, stat_key, cutoff, season_only=False)
                        rows = _count_market_rows(
                            outcome_market,
                            outcome_frame,
                            sport,
                            stat_key,
                            start=start,
                            end=end,
                        )
                        evaluations.append(
                            _evaluate_count_policy(
                                rows,
                                season_model=season_model,
                                history_model=history_model,
                                policy=policy,
                            )
                        )
                    validation, holdout = evaluations
                    active = _passes_both_windows(policy, validation, holdout)
                    validation_results[sport][stat_key] = {
                        **policy,
                        "active": active,
                        "validation": validation,
                        "holdout": holdout,
                    }
                    continue
                views_by_window: list[dict[str, dict[str, Any]]] = []
                for cutoff, start, end in (validation_window, holdout_window):
                    if sport == "MLB":
                        if stat_key == "hits_runs_rbis":
                            season_model = _fit_market(
                                paired_outcome[
                                    paired_outcome["sport"].eq(sport)
                                    & paired_outcome["line"].eq(1.5)
                                ],
                                stat_key,
                                cutoff,
                                min_child_weight=20,
                            )
                            history_model = _fit_hrr_history(outcome_frame, cutoff)
                            rows = paired_outcome[
                                paired_outcome["sport"].eq(sport)
                                & paired_outcome["stat_key"].eq(stat_key)
                                & paired_outcome["line"].eq(1.5)
                                & paired_outcome["date"].between(start, end)
                            ].copy()
                            for feature_name in OUTCOME_FEATURES:
                                rows[feature_name] = rows[f"outcome_{feature_name}"]
                            views_by_window.append(
                                _classifier_views(
                                    rows,
                                    season_model=season_model,
                                    history_model=history_model,
                                    hrr_history=True,
                                )
                            )
                        else:
                            season_model = _fit_market(
                                outcome_market[outcome_market["sport"].eq(sport)],
                                stat_key,
                                cutoff,
                                min_child_weight=15,
                            )
                            history_model = _fit_mlb_outcome_market_history(outcome_market, stat_key, cutoff)
                            rows = outcome_market[
                                outcome_market["sport"].eq(sport)
                                & outcome_market["stat_key"].eq(stat_key)
                                & outcome_market["date"].between(start, end)
                            ]
                            views_by_window.append(
                                _classifier_views(
                                    rows,
                                    season_model=season_model,
                                    history_model=history_model,
                                    outcome_market_history=True,
                                )
                            )
                    elif sport == "NBA":
                        season_model = _fit_market(
                            outcome_market[outcome_market["sport"].eq(sport)],
                            stat_key,
                            cutoff,
                            min_child_weight=15,
                        )
                        history_model = _fit_outcome_market_history(outcome_market, sport, stat_key, cutoff)
                        rows = outcome_market[
                            outcome_market["sport"].eq(sport)
                            & outcome_market["stat_key"].eq(stat_key)
                            & outcome_market["date"].between(start, end)
                            & outcome_market["season_type"].isin(NBA_EVALUATION_SEASON_TYPES)
                        ]
                        if season_model is None or history_model is None:
                            # Too little pre-window data to fit: score nothing so
                            # this market abstains without hiding other markets.
                            rows = rows.iloc[0:0]
                        views_by_window.append(
                            _classifier_views(
                                rows,
                                season_model=season_model,
                                history_model=history_model,
                                outcome_market_history=True,
                            )
                        )
                    else:
                        season_model = _fit_market(paired[paired["sport"].eq(sport)], stat_key, cutoff)
                        history_model = _fit_paired_history(paired[paired["sport"].eq(sport)], stat_key, cutoff)
                        rows = paired[
                            paired["sport"].eq(sport)
                            & paired["stat_key"].eq(stat_key)
                            & paired["date"].between(start, end)
                        ]
                        views_by_window.append(
                            _classifier_views(
                                rows,
                                season_model=season_model,
                                history_model=history_model,
                            )
                        )
                near_miss: dict[str, Any] | None = None
                searched: tuple[dict[str, Any], dict[str, Any]] | None = None
                if (sport, stat_key) in SEARCHED_MARKETS:
                    searched, near_miss = _search_classifier_policy(views_by_window[0], policy)
                selected_policy = searched[0] if searched else policy
                mode = str(selected_policy.get("selection") or "") or "dynamic"
                validation = searched[1] if searched else _apply_view_policy(views_by_window[0][mode], policy)
                holdout = _apply_view_policy(views_by_window[1][mode], selected_policy)
                active = _passes_both_windows(selected_policy, validation, holdout)
                validation_results[sport][stat_key] = {
                    **selected_policy,
                    "active": active,
                    "validation": validation,
                    "holdout": holdout,
                    **({"search_near_miss": near_miss} if (not active and near_miss) else {}),
                }

        except Exception as exc:
            if sport not in SOFT_SKIP_SPORTS:
                raise
            if sport not in skipped_sports:
                skipped_sports.append(sport)
            evaluation_windows.pop(sport, None)
            # This mapping contains per-market result dictionaries only.
            # Mixing in a bool/string here crashes metadata construction below.
            validation_results[sport] = {}
            print(f"[player-prop-consensus] soft-skip {sport}: {exc}", file=sys.stderr)

    final_artifacts: dict[tuple[str, str], dict[str, Any]] = {}
    for sport in POLICIES:
        if sport not in evaluation_windows:
            continue
        season_models: dict[str, Any] = {}
        history_models: dict[str, Any] = {}
        season_kinds: dict[str, str] = {}
        history_kinds: dict[str, str] = {}
        season_model_features: dict[str, list[str]] = {}
        history_model_features: dict[str, list[str]] = {}
        try:
            for stat_key in POLICIES[sport]:
                if sport == "WNBA" and stat_key in {"totalRebounds", "assists", "three_pointers_made"}:
                    season_models[stat_key] = _fit_wnba_count(outcome_frame, stat_key, None, season_only=True)
                    history_models[stat_key] = _fit_wnba_count(outcome_frame, stat_key, None, season_only=False)
                    season_kinds[stat_key] = "regressor"
                    history_kinds[stat_key] = "regressor"
                    season_model_features[stat_key] = [
                        name for name in OUTCOME_FEATURES if not name.startswith("all_")
                    ]
                    history_model_features[stat_key] = OUTCOME_FEATURES
                else:
                    season_models[stat_key] = _fit_market(
                        (
                            paired_outcome[
                                paired_outcome["sport"].eq(sport)
                                & paired_outcome["line"].eq(1.5)
                            ]
                            if stat_key == "hits_runs_rbis"
                            else outcome_market[outcome_market["sport"].eq(sport)]
                            if sport in {"MLB", "NBA"}
                            else paired[paired["sport"].eq(sport)]
                        ),
                        stat_key,
                        min_child_weight=20 if stat_key == "hits_runs_rbis" else 15,
                    )
                    season_kinds[stat_key] = "market_classifier"
                    season_model_features[stat_key] = NUMERIC_FEATURES
                    if stat_key == "hits_runs_rbis":
                        history_models[stat_key] = _fit_hrr_history(outcome_frame)
                        history_kinds[stat_key] = "classifier"
                        history_model_features[stat_key] = OUTCOME_FEATURES
                    elif sport == "MLB":
                        history_models[stat_key] = _fit_mlb_outcome_market_history(outcome_market, stat_key)
                        history_kinds[stat_key] = "outcome_market_classifier"
                        history_model_features[stat_key] = OUTCOME_MARKET_FEATURES
                    elif sport == "NBA":
                        history_models[stat_key] = _fit_outcome_market_history(outcome_market, sport, stat_key)
                        history_kinds[stat_key] = "outcome_market_classifier"
                        history_model_features[stat_key] = OUTCOME_MARKET_FEATURES
                    else:
                        history_models[stat_key] = _fit_paired_history(
                            paired[paired["sport"].eq(sport)], stat_key
                        )
                        history_kinds[stat_key] = "market_classifier"
                        history_model_features[stat_key] = NUMERIC_FEATURES
        except Exception as exc:
            if sport in SOFT_SKIP_SPORTS:
                if sport not in skipped_sports:
                    skipped_sports.append(sport)
                # A successful validation cannot activate an artifact whose
                # final fit failed. Preserve any existing sport via the normal
                # inactive-candidate publication plan.
                validation_results[sport] = {}
                evaluation_windows.pop(sport, None)
                print(f"[player-prop-consensus] soft-skip {sport} final fit: {exc}", file=sys.stderr)
                continue
            raise
        final_artifacts[(sport, "season")] = {
            "version": CONSENSUS_VERSION,
            "sport": sport,
            "role": "season",
            "models": season_models,
            "kinds": season_kinds,
            "model_features": season_model_features,
            "market_profiles": season_profiles,
            "outcome_profiles": _sport_outcome_profiles(outcome_profiles, sport),
            "numeric_features": NUMERIC_FEATURES,
            "outcome_features": OUTCOME_FEATURES,
        }
        final_artifacts[(sport, "history")] = {
            "version": CONSENSUS_VERSION,
            "sport": sport,
            "role": "history",
            "models": history_models,
            "kinds": history_kinds,
            "model_features": history_model_features,
            "market_profiles": history_profiles,
            "outcome_profiles": _sport_outcome_profiles(outcome_profiles, sport),
            "numeric_features": NUMERIC_FEATURES,
            "outcome_features": OUTCOME_FEATURES,
            "gate_models": count_gate_models if sport == "WNBA" else {},
            "gate_features": COUNT_GATE_FEATURES,
        }

    digest = hashlib.sha256(args.markets.read_bytes() + args.outcomes.read_bytes())
    if nba_market_rows:
        # NBA data lives outside the shared files; fold it in only when present
        # so MLB/WNBA-only fingerprints stay identical to earlier runs.
        for path in sorted(args.nba_markets.resolve().glob("*.jsonl.gz")):
            digest.update(path.read_bytes())
        if args.nba_outcomes.is_file():
            digest.update(args.nba_outcomes.read_bytes())
    fingerprint = digest.hexdigest()
    sports_metadata: dict[str, Any] = {}
    for sport, policies in validation_results.items():
        active_policies = {key: value for key, value in policies.items() if value.get("active") is True}
        # Only the holdout is out of sample: each rule was chosen on its validation window.
        combined_samples = sum(int((policy.get("holdout") or {}).get("samples") or 0) for policy in active_policies.values())
        combined_wins = sum(int((policy.get("holdout") or {}).get("wins") or 0) for policy in active_policies.values())
        sports_metadata[sport] = {
            "active": bool(
                active_policies
                and combined_samples
                and combined_wins / combined_samples >= TARGET_ACCURACY
            ),
            "models": [
                f"season_{max(nba_seasons)}" if sport == "NBA" and nba_seasons else "season_2026",
                "history_2022_2026" if sport == "MLB"
                else f"history_{min(nba_seasons)}_{max(nba_seasons)}" if sport == "NBA" and nba_seasons
                else "history_2024_2026",
            ],
            "policies": active_policies,
            "failed_policies": {
                key: value for key, value in policies.items() if value.get("active") is not True
            },
            "combined_out_of_sample": {
                "samples": combined_samples,
                "wins": combined_wins,
                "losses": combined_samples - combined_wins,
                "accuracy": combined_wins / combined_samples if combined_samples else None,
            },
        }
    metadata = {
        "version": CONSENSUS_VERSION,
        # Per-sport gate: one sport's data drought must not zero the other's
        # validated markets. Inactive sports still abstain via their sport flag.
        "active": any(item.get("active") is True for item in sports_metadata.values()),
        "target_accuracy": TARGET_ACCURACY,
        "seasons": {
            "MLB": [2022, 2023, 2024, 2025, 2026],
            "WNBA": [2024, 2025, 2026],
            "NFL": [2024, 2025, 2026],
            "CFB": [2024, 2025, 2026],
            "NBA": sorted(nba_seasons),
        },
        "history_years": {"MLB": 5, "WNBA": 3, "NFL": 3, "CFB": 3, "NBA": NBA_HISTORY_SEASONS},
        "history_years_by_market": {
            "MLB": {
                "hits_runs_rbis": 5,
                "hits": 5,
                "strikeouts": 5,
                "pitcher_walks_allowed": 5,
                "batter_walks": 5,
                "rbis": 5,
            },
            "WNBA": {
                "points": 3,
                "totalRebounds": 3,
                "assists": 3,
                "three_pointers_made": 3,
                "points_rebounds": 3,
                "points_assists": 3,
            },
            "NFL": {
                "passing_yards": 3,
                "rushing_yards": 3,
                "receiving_yards": 3,
                "receptions": 3,
            },
            "CFB": {
                "passing_yards": 3,
                "rushing_yards": 3,
                "receiving_yards": 3,
                "receptions": 3,
            },
            "NBA": {stat_key: NBA_HISTORY_SEASONS for stat_key in sorted(TARGET_STATS["NBA"])},
        },
        "roster_aware": True,
        "roster_policy": "Current player IDs only; season features reset annually; recent 3/5/10-game workload dominates older priors.",
        "models": {
            "mlb_season": "2026 market classifier",
            "mlb_history": "2022-26 five-year roster-aware outcome-history classifiers",
            "wnba_season": "2026 market/count models",
            "wnba_history": "2024-26 workload-aware market/count models",
            "nfl_season": "2026 market classifier",
            "nfl_history": "2024-26 roster-aware outcome-history classifiers",
            "cfb_season": "2026 market classifier",
            "cfb_history": "2024-26 roster-aware outcome-history classifiers",
            "nba_season": "current-season DraftKings market classifier (season-reset features)",
            "nba_history": "three-season roster-aware ESPN game-log outcome-history classifiers",
        },
        "sports": sports_metadata,
        "training_fingerprint": fingerprint,
        "skipped_sports": skipped_sports,
        "market_rows": len(market_rows),
        "outcome_rows": len(outcome_rows),
        "evaluation_windows": {
            sport: {
                "validation": {
                    "train_through": windows[0][0],
                    "start": windows[0][1],
                    "end": windows[0][2],
                },
                "holdout": {
                    "train_through": windows[1][0],
                    "start": windows[1][1],
                    "end": windows[1][2],
                },
            }
            for sport, windows in evaluation_windows.items()
        },
        "activation_requirements": {
            "minimum_accuracy": TARGET_ACCURACY,
            "chronological_validation_and_later_holdout": True,
            "rule_chosen_on_validation_only": True,
            "profit_at_posted_prices": True,
            "holdout_luck": HOLDOUT_LUCK,
            "unqualified_markets_must_abstain": True,
        },
    }
    existing_metadata: dict[str, Any] | None = None
    if CONSENSUS_METADATA_PATH.exists():
        try:
            existing_metadata = json.loads(CONSENSUS_METADATA_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing_metadata = None
    if args.dry_run or args.verify_only:
        _emit_skipped_sports_warning(
            skipped_sports,
            reason="verify-only" if args.verify_only else "dry-run",
        )
        print(json.dumps(metadata, indent=2, sort_keys=True))
        return 0 if args.verify_only or metadata.get("active") is True else 2
    publication_metadata, publish_artifacts_for = _publication_plan(metadata, existing_metadata)
    publication_metadata, publish_artifacts_for = _restrict_publication(
        publication_metadata, publish_artifacts_for, existing_metadata, publish_sports,
    )
    unchanged = _active_rules(publication_metadata) == _active_rules(existing_metadata)
    if unchanged and (publish_sports or not publish_artifacts_for):
        # The daily check rewrites nothing while the same markets pass: the models run to 17 MB.
        print("[player-prop-consensus] the same markets pass as before; nothing written", file=sys.stderr)
        print(json.dumps(existing_metadata, indent=2, sort_keys=True))
        return 0 if publish_artifacts_for else 2
    if not publish_artifacts_for:
        _atomic_write_text(
            CONSENSUS_METADATA_PATH,
            json.dumps(publication_metadata, indent=2, sort_keys=True) + "\n",
        )
        print(json.dumps(publication_metadata, indent=2, sort_keys=True))
        return 2
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    for key, artifact in final_artifacts.items():
        if key[0] in publish_artifacts_for:
            joblib.dump(artifact, MODEL_PATHS[key], compress=3)
    _atomic_write_text(
        CONSENSUS_METADATA_PATH,
        json.dumps(publication_metadata, indent=2, sort_keys=True) + "\n",
    )
    _emit_skipped_sports_warning(skipped_sports, reason="published with soft-skips")
    print(json.dumps(publication_metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
