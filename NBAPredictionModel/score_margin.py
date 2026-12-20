"""Regularized NBA home margin, fitted to completed games before the slate.

One coefficient per team means a win against a stronger opponent carries
more information than the same margin against a weaker one. The response
is final home points minus away points. Sportsbook lines never enter the fit.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "data/nba/predictions.csv"
ARTIFACT = Path(__file__).parent / "artifacts/score_margin.json"
VERSION = "nba-score-margin-v1"
SEASON_START = "2026-10-21"
FIRST_SLATE = "2026-12-20"
SEASON_END = "2027-06-30"


@dataclass(frozen=True)
class Game:
    day: str
    home: str
    away: str
    margin: int | None


def read_games(path=LOG):
    """Use the schedule for rest. Only explicit final scores can become labels."""
    games = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            day = row["game_date"]
            home, away = row["home_team"].strip(), row["away_team"].strip()
            if not SEASON_START <= day <= SEASON_END or not home or not away or home == away:
                continue
            margin = None
            if row.get("outcome_source") == "espn_scoreboard" and row["home_score"] and row["away_score"]:
                h, a = int(row["home_score"]), int(row["away_score"])
                if min(h, a) > 0 and h != a and row["actual_home_win"] == str(int(h > a)):
                    margin = h - a
            key = (day, home, away)
            if key in games and games[key].margin is not None:
                if margin is not None and margin != games[key].margin:
                    raise ValueError("Conflicting final scores for the same NBA matchup")
                continue
            games[key] = Game(day, home, away, margin)
    return sorted(games.values(), key=lambda g: (g.day, g.home, g.away))


def previous(day, days=1):
    return (date.fromisoformat(day) - timedelta(days=days)).isoformat()


def schedule(games):
    return {(g.day, team) for g in games for team in (g.home, g.away)}


def fit(games, through):
    import numpy as np

    rows = [g for g in games if g.day <= through and g.margin is not None]
    teams = sorted({t for g in rows for t in (g.home, g.away)})
    if len(teams) < 2:
        raise ValueError("No final scores for NBA training")
    played = schedule(games)
    x, y = [], []
    for g in rows:
        last = previous(g.day)
        x.append([1, int((last, g.away) in played), int((last, g.home) in played)]
                 + [int(t == g.home) - int(t == g.away) for t in teams])
        y.append(g.margin)
    x = np.asarray(x, dtype=float)
    # Shrink toward neutral teams, +2 at home and a 1.5 point rest penalty.
    # Limit the influence of blowouts on the fit, never on evaluation.
    penalty = np.diag([40, 40, 40] + [10] * len(teams))
    prior = np.array([2, 1.5, -1.5] + [0] * len(teams))
    coef = np.linalg.solve(x.T @ x + penalty, x.T @ np.clip(y, -30, 30) + penalty @ prior)
    home, away_b2b, home_b2b, *effects = [round(float(c), 8) for c in coef]
    model = dict(version=VERSION, through=through, games=len(rows), home=home, away_b2b=away_b2b,
                 home_b2b=home_b2b, ratings=dict(zip(teams, effects)))
    model["fit_id"] = fingerprint(model)
    return model


def fingerprint(model):
    fields = {k: v for k, v in model.items() if k != "fit_id"}
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:16]


def projection(model, played, day, home, away):
    """Return None to preserve the independent generator forecast on missing inputs."""
    if model is None or model["through"] > previous(day, 2):
        return None
    ratings = model["ratings"]
    if home not in ratings or away not in ratings or home == away:
        return None
    last = previous(day)
    rest = (model["away_b2b"] if (last, away) in played else 0) + (
        model["home_b2b"] if (last, home) in played else 0)
    margin = model["home"] + ratings[home] - ratings[away] + rest
    if not math.isfinite(margin):
        return None
    return dict(version=VERSION, fit_id=model["fit_id"], through=model["through"], games=model["games"],
                home_rating=ratings[home], away_rating=ratings[away], home_court=model["home"],
                rest=round(rest, 4), home_margin=round(margin, 6))


@lru_cache(maxsize=4)
def _load(month, log_stamp, artifact_stamp):
    games = read_games()
    frozen = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    if frozen["version"] != VERSION or frozen["fit_id"] != fingerprint(frozen):
        raise ValueError("Invalid NBA margin fit")
    through = previous(month + "-01", 2)
    if through > frozen["through"]:
        # Refresh once per calendar month, retaining a full day between
        # the final training slate and the earliest prediction.
        newer = fit(games, through)
        if newer["games"] > frozen["games"] and len(newer["ratings"]) == 30:
            frozen = newer
    return frozen, schedule(games)


def for_slate(day):
    if not isinstance(day, str) or not FIRST_SLATE <= day <= SEASON_END:
        return None, set()
    try:
        date.fromisoformat(day)
        return _load(day[:7], LOG.stat().st_mtime_ns, ARTIFACT.stat().st_mtime_ns)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        print(f"[nba-margin] Original projection retained ({type(exc).__name__})")
        return None, set()
