"""Fit four regular-season heads using completed NHL games only.

Final goals already include the overtime or shootout winner. The empirical
goal distributions and margin classifiers therefore need no extra OT goal.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
import json
import math
from pathlib import Path

START = "2026-12-21"
END = "2026-12-19"
VERSION = "nhl_form_v5_20261221"
ARTIFACT = Path(__file__).parent / "artifacts/nhl_form.json"
MARKETS = ("h2h", "spread", "totals", "team_total")


def state(history, team, day):
    # Leave one complete day for settlement, even at the earliest publication.
    cutoff = day - timedelta(days=2)
    past = [r for r in history.get(team, []) if r[0] <= cutoff][-60:]
    if not past:
        return [0.] * 6
    def rates(window):
        rows = past[-window:]
        weights = [.5 ** ((day - d).days / 180) for d, _, _ in rows]
        return [sum(w * (r[k] - 3.1) for w, r in zip(weights, rows)) / (sum(weights) + 5)
                for k in (1, 2)]
    return [*rates(60), *rates(12), min(5, (day - past[-1][0]).days) - 3,
            sum((day - d).days <= 7 for d, _, _ in past) - 2]


def observe(history, day, home, away, h, a):
    for team, scored, conceded in ((home, h, a), (away, a, h)):
        history.setdefault(team, []).append((day, scored, conceded))


def features(home, away, market):
    if market == "totals":
        return [x + y for x, y in zip(home, away)]
    if market == "h2h":
        return [x - y for x, y in zip(home, away)]
    return [*home, *away]


def samples(games):
    history = defaultdict(list)
    rows = []
    for day, home, away, h, a in sorted(games):
        if day >= date(2022, 9, 1):
            rows.append((day, state(history, home, day), state(history, away, day), h, a))
        observe(history, day, home, away, h, a)
    return rows, history


def fit(rows):
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    heads = {}
    for market in MARKETS:
        x, y = [], []
        for _, home, away, h, a in rows:
            z = features(home, away, market)
            if market == "h2h":
                x.append(z)
                y.append(h > a)
            elif market == "totals":
                x.append(z)
                y.append(h + a)
            else:
                x.extend([[1, *z], [-1, *features(away, home, market)]])
                y.extend([h, a] if market == "team_total" else [h - a >= 2, a - h >= 2])
        # Estimate cumulative goal probabilities at integer boundaries, so
        # half lines and integer pushes come from the same distribution.
        heads[market] = []
        for k in range(max(y) if market in ("totals", "team_total") else 1):
            if k < min(y):  # A final NHL score is never 0–0.
                heads[market].append(None)
                continue
            reg = LogisticRegression(C=.01, max_iter=500, tol=1e-8).fit(x, np.array(y) > k)
            heads[market].append([round(float(reg.intercept_[0]), 9), *reg.coef_[0].round(9).tolist()])
    return heads


def distribution(heads, market, home, away, side="home"):
    x = features(home, away, market) if side == "home" else features(away, home, market)
    if market in ("spread", "team_total"):
        x = [1 if side == "home" else -1, *x]
    result = []
    for boundary in heads[market]:
        if boundary is None:
            result.append(1.)
            continue
        bias, *weights = boundary
        z = bias + sum(v * w for v, w in zip(x, weights, strict=True))
        result.append(min(result[-1] if result else 1., 1 / (1 + math.exp(-z))))
    return result


def outcomes(curve, line):
    def above(k):
        return 1. if k < 0 else curve[k] if k < len(curve) else 0.
    over = above(math.floor(line))
    under = 1 - above(math.ceil(line) - 1)
    return over, under, max(0., 1 - over - under)


def project(heads, history, day, home, away):
    if not history.get(home) or not history.get(away):
        return None
    h, a = state(history, home, day), state(history, away, day)
    return {
        "form_home": [round(v, 6) for v in h], "form_away": [round(v, 6) for v in a],
        "moneyline_home_probability": distribution(heads, "h2h", h, a)[0],
        "puckline_home_cover_probability": distribution(heads, "spread", h, a)[0],
        "puckline_away_cover_probability": distribution(heads, "spread", h, a, "away")[0],
        "totals": distribution(heads, "totals", h, a),
        "home": distribution(heads, "team_total", h, a),
        "away": distribution(heads, "team_total", h, a, "away"),
    }


def load(day):
    """A missing file or out-of-window slate can still use the older ratings."""
    if not START <= day < "2027-07-01":
        return None
    try:
        fit = json.loads(ARTIFACT.read_text())
        if fit["version"] == VERSION and fit["through"] < day:
            return fit
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None


def schedule_history(fit, day, refresh=False):
    """Advance team form from completed games. Never use the current slate.

    Retain previously fetched finals in the regular model cache so a refresh
    normally needs only one weekly schedule. Missing feeds leave a usable
    snapshot, with the actual cutoff shown on every forecast.
    """
    history = {k: [(date.fromisoformat(d), h, a) for d, h, a in rows] for k, rows in fit["history"].items()}
    cutoff = day - timedelta(days=2)
    last = date.fromisoformat(fit["through"])
    extra = {}
    if refresh and cutoff > last:
        import requests
        path = ARTIFACT.parents[2] / "data/model_cache/latest.json"
        try:
            cache = json.loads(path.read_text())["models"]["nhl"]["form_results"]
            for d, home, away, h, a in cache:
                if last < date.fromisoformat(d) <= cutoff:
                    extra[d, home, away] = (h, a)
        except (KeyError, TypeError, ValueError, OSError):
            pass
        cursor = max(last + timedelta(days=1), date.fromisoformat(max(extra)[0]) if extra else last)
        for _ in range(4):
            if cursor > cutoff:
                break
            try:
                response = requests.get(f"https://api-web.nhle.com/v1/schedule/{cursor}", timeout=5)
                response.raise_for_status()
                for item in response.json()["gameWeek"]:
                    d = item["date"]
                    if not last < date.fromisoformat(d) <= cutoff:
                        continue
                    for game in item["games"]:
                        if game["gameType"] != 2 or game["gameState"] not in ("OFF", "FINAL"):
                            continue
                        h, a = game["homeTeam"], game["awayTeam"]
                        if h["score"] != a["score"]:
                            extra[d, h["abbrev"], a["abbrev"]] = (int(h["score"]), int(a["score"]))
            except (requests.RequestException, ValueError, KeyError, TypeError):
                break
            cursor += timedelta(days=7)
    results = []
    for (d, home, away), (h, a) in sorted(extra.items()):
        observe(history, date.fromisoformat(d), home, away, h, a)
        results.append([d, home, away, h, a])
    return history, results


def forecasts(fit, history, day, home, away):
    projection = project(fit["heads"], history, day, home, away)
    if projection:
        projection["form_through"] = max(r[0] for team in (home, away) for r in history[team]).isoformat()
    return projection


def rounded(outcome):
    return [round(outcome[0], 4), round(outcome[2], 4)]


def side_probability(projection, market, line, prices, adjustment):
    from NHLPredictionModel.nhl_policy import priced_choice
    p = projection["moneyline_home_probability"]
    if market == "spread":
        p = (projection["puckline_home_cover_probability"] if line < 0
             else 1 - projection["puckline_away_cover_probability"])
    choice = priced_choice({"home": p, "away": 1-p}, dict(zip(("home", "away"), prices)),
                           model_weight=.25, away_adjustment=adjustment if market == "spread" else 0.)
    if choice:
        p = choice["probability"] if choice["side"] == "home" else 1 - choice["probability"]
    return [round(p, 4), 0.]


def average(prior, updated):
    return [round((a + b) / 2, 4) for a, b in zip(prior, updated)]
