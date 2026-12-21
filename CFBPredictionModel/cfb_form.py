"""FBS-only team ratings and line-specific probabilities for the public board."""
import csv
from datetime import timedelta
import math
from pathlib import Path

from . import cfb_core as core

VERSION = "cfb_form_v3"
START = "2026-12-21"
ROOT = Path(__file__).resolve().parent
HISTORY = ROOT / "fbs_scores.csv"
FIT = ROOT / "artifacts/cfb_form.json"
FIELDS = ("game_id season start_time week neutral_site conference_game home_team_id away_team_id "
          "home_score away_score home_line total_line").split()
MARKETS = ("h2h", "spread", "totals")


def history():
    with HISTORY.open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("season", "week", "home_score", "away_score"):
            row[key] = int(row[key])
        for key in ("neutral_site", "conference_game"):
            row[key] = row[key] == "True"
        for key in ("home_line", "total_line"):
            row[key] = float(row[key]) if row[key] else None
    return rows


def walk(results, targets):
    """Use the same lag and preseason shrinkage for training and live slates."""
    def order(g):
        return core._parse_time(g["start_time"]), g["game_id"]
    games = sorted({r["game_id"]: r for r in results}.values(), key=order)
    states, idx = {}, 0

    def teams(game):
        sides = [states.setdefault(game[k+"_team_id"], core.TeamState()) for k in ("home", "away")]
        for team in sides:
            team.roll_season(game["season"])
        return sides

    for target in sorted(targets, key=order):
        cutoff = order(target)[0] - timedelta(days=2)
        while idx < len(games) and order(games[idx])[0] <= cutoff:
            game = games[idx]
            core._update_states(game, *teams(game))
            idx += 1
        yield target, core._feature_row(target, *teams(target))


def vectors(f):
    ho, ao = (f[k+"_offense_ewma"] - 28 for k in ("home", "away"))
    hd, ad = (f[k+"_defense_ewma"] - 28 for k in ("home", "away"))
    side = [1-f["neutral_site"], f["elo_diff"]/200, (ho-ao)/7, (hd-ad)/7,
            f["schedule_strength_diff"]/100, f["rest_diff"]/7, f["home_games_log"]-f["away_games_log"]]
    total = [1, (ho+ao)/8, (hd+ad)/8, abs(f["elo_diff"])/200, f["neutral_site"],
             f["conference_game"], f["early_season"], (f["week"]-7)/7,
             (f["home_rest_days"]+f["away_rest_days"]-14)/10]
    return side, total


def market_inputs(f, m, line):
    side, total = vectors(f)
    if m == "totals":
        # The frequency of each scoring number is learned separately for pushes.
        return [(line-54)/10, *total]
    favorite = -line
    if m == "h2h":
        return [favorite/10, math.tanh(favorite/7), *side]
    # Half a point either side of a common football margin can be material.
    key = [int(abs(line) == k+.5) - int(abs(line) == k-.5) for k in (3, 7, 10, 14)]
    return [favorite/14, *side, *[v * (1 if line > 0 else -1) for v in key]]


def train(samples):
    import numpy as np
    from sklearn.linear_model import Ridge, LogisticRegression
    margin = np.array([g["home_score"]-g["away_score"] for g, _ in samples])
    points = np.array([g["home_score"]+g["away_score"] for g, _ in samples])
    side, total = map(np.array, zip(*(vectors(f) for _, f in samples)))
    fit = {}
    for name, x, y in (("margin", side, margin), ("points", total, points-54)):
        reg = Ridge(alpha=120, fit_intercept=False).fit(x, y)
        fit[name] = reg.coef_.round(10).tolist()
        fit[name+"_sd"] = round(float(np.mean((reg.predict(x)-y)**2)**.5), 6)
    winner = LogisticRegression(C=.05, fit_intercept=False, tol=1e-9).fit(side, margin > 0)
    fit["winner"] = winner.coef_[0].round(10).tolist()
    for m in MARKETS:
        features, labels = [], []
        for i, (game, f) in enumerate(samples):
            line = game["total_line" if m == "totals" else "home_line"]
            if line is None:
                continue
            delta = points[i]-line if m == "totals" else margin[i]+(line if m == "spread" else 0)
            if delta:
                features.append(market_inputs(f, m, line))
                labels.append(delta > 0)
        reg = LogisticRegression(C=.05 if m == "h2h" else .002, fit_intercept=False, tol=1e-9)
        reg.fit(features, labels)
        fit[m] = reg.coef_[0].round(10).tolist()
        fit[m+"_n"] = len(labels)
    # Pool outcomes around nearby lines and shrink to a league prior.
    for m, outcomes in (("spread", margin), ("totals", points)):
        masses = {}
        for k in range(0, 101):
            found, hits = 0, 0
            for (row, _), outcome in zip(samples, outcomes):
                line = row["total_line" if m == "totals" else "home_line"]
                if line is None or abs(abs(line)-k) > 4:
                    continue
                found += 1
                hits += int(outcome == (k if m == "totals" or line <= 0 else -k))
            masses[str(k)] = round((hits+2.5)/(found+100), 7)
        fit[m+"_push"] = masses
    return fit


def dot(weights, inputs):
    return sum(a*b for a,b in zip(weights, inputs, strict=True))


def logistic(z):
    return 1/(1+math.exp(-z))


def projections(fit, features):
    side, total = vectors(features)
    return dot(fit["margin"], side), 54+dot(fit["points"], total), logistic(dot(fit["winner"], side))


def probability(fit, f, m, line, *, reference=False):
    """Probability for home or over given no push, followed by push mass."""
    if m == "h2h" and line is None:
        return projections(fit, f)[2], 0.
    if reference:
        margin, points, _ = projections(fit, f)
        z = (margin+line)/fit["margin_sd"] if m == "spread" else (points-line)/fit["points_sd"]
        return .5*math.erfc(-z/math.sqrt(2)), 0.
    p = logistic(dot(fit[m], market_inputs(f, m, line)))
    q = 0.
    if m != "h2h" and line % 1 == 0 and line != 0:
        q = fit[m+"_push"].get(str(int(abs(line))), .025)
    return p, q
