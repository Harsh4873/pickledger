"""MLB full-game and first-five models trained on earlier completed games.

The score history uses MLB schedule linescores. Keep the game id to separate
doubleheaders and exclude shortened, suspended and resumed games.
"""
from __future__ import annotations

import csv
from datetime import date, timedelta
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCORES = ROOT / "regular_linescores.csv"
FIT = ROOT / "artifacts/run_form.json"
START = "2027-03-01"
VERSION = "mlb_runs_2027_01"
BUCKET = {"h2h": "mlb_new", "spread": "mlb_new", "totals": "mlb_new",
          "team_total": "mlb_team_total", "f5_side": "mlb_first_five", "f5_total": "mlb_first_five"}
COLUMNS = "day pk time home away park home_runs away_runs home_five away_five".split()


def schedule(start, end):
    import requests
    params = dict(sportId=1, gameType="R", startDate=str(start), endDate=str(end), hydrate="linescore",
                  fields="dates,date,games,gamePk,gameType,officialDate,gameDate,teams,home,away,team,id,name,score,status,abstractGameState,detailedState,linescore,innings,num,runs,venue,resumeDate,resumedFrom,scheduledInnings")
    response = requests.get("https://statsapi.mlb.com/api/v1/schedule", params=params, timeout=15)
    response.raise_for_status()
    return [g for d in response.json()["dates"] for g in d["games"] if g["gameType"] == "R"]


def game_row(g):
    h, a = (g["teams"][s]["team"]["id"] for s in ("home", "away"))
    return [g["officialDate"], str(g["gamePk"]), g["gameDate"], h, a, g["venue"]["id"]]


def final(g):
    innings = g.get("linescore", {}).get("innings", [])
    if (g["gameType"] != "R" or g["status"]["detailedState"] != "Final" or len(innings) < 9
            or g.get("resumeDate") or g.get("resumedFrom") or g["linescore"].get("scheduledInnings") != 9):
        return None
    scores = [g["teams"][s]["score"] for s in ("home", "away")]
    if scores[0] == scores[1] or [i["num"] for i in innings[:5]] != [1, 2, 3, 4, 5]:
        return None
    return game_row(g) + scores + [sum(i[s]["runs"] for i in innings[:5]) for s in ("home", "away")]


def read_scores():
    with SCORES.open() as f:
        rows = csv.reader(f)
        assert next(rows) == COLUMNS
        return [[*r[:3], *map(int, r[3:])] for r in rows]


def observe(state, row):
    day, _, _, h, a, park, x, y, u, v = row
    for name, values in [(f"t{h}", [x, y, u, v]), (f"t{a}", [y, x, v, u]), (f"p{park}", [x+y, u+v])]:
        state.setdefault(name, []).append([day, *values])
        state[name] = state[name][-100:]


def context(state, row):
    day, _, _, h, a, park = row[:6]
    def rates(name, baseline, window):
        recent = state.get(name, [])[-window:]
        # Shrink a short or mostly prior-season sample toward league scoring.
        weights = [1 if r[0][:4] == day[:4] else .4 for r in recent]
        return [sum(w * (r[i+1] - b) for w, r in zip(weights, recent))/(15+sum(weights))
                for i, b in enumerate(baseline)]
    def team(t):
        name = f"t{t}"
        return rates(name, (4.5, 4.5, 2.4, 2.4), 75) + rates(name, (4.5, 4.5, 2.4, 2.4), 18)
    return team(h), team(a), rates(f"p{park}", (9, 4.8), 100)


def walk(scores):
    ordered = sorted(scores)
    state, idx = {}, 0
    for row in ordered:
        cutoff = str(date.fromisoformat(row[0]) - timedelta(days=2))
        while idx < len(ordered) and ordered[idx][0] <= cutoff:
            observe(state, ordered[idx])
            idx += 1
        if row[0] >= "2022-01-01":
            yield row, context(state, row)


def vector(ctx, market, home=True):
    a, b, park = ctx
    if not home:
        a, b = b, a
    if market in ("h2h", "f5_side"):
        return [x-y for x, y in zip(a, b)]
    if market in ("totals", "f5_total", "tie"):
        return [x+y for x, y in zip(a, b)] + park
    return [1 if home else -1, *a, *b, *park]


def train(samples):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    heads = {}
    for m in (*BUCKET, "tie"):
        features, labels = [], []
        for row, ctx in samples:
            h, a, x, y = row[6:]
            if m == "f5_side" and x == y:
                continue
            features.append(vector(ctx, m))
            labels.append({"h2h": h > a, "spread": h-a >= 2, "totals": h+a, "team_total": h,
                           "f5_side": x > y, "f5_total": x+y, "tie": x == y}[m])
            if m in ("spread", "team_total"):
                features.append(vector(ctx, m, False))
                labels.append(a-h >= 2 if m == "spread" else a)
        # Estimate P(runs > k) at each integer. The gap at adjacent
        # thresholds supplies the chance of a push at an integer line.
        heads[m] = []
        X, y = np.asarray(features), np.asarray(labels)
        for k in range(int(max(y))):
            if k < min(y):
                heads[m].append(None)
                continue
            reg = LogisticRegression(C=.01, max_iter=500, tol=1e-8).fit(X, y > k)
            heads[m].append([round(float(reg.intercept_[0]), 9), *reg.coef_[0].round(9).tolist()])
    return heads


def curve(heads, ctx, m, home=True):
    features = vector(ctx, m, home)
    out = []
    for coef in heads[m]:
        if coef is None:
            out.append(1.)
            continue
        z = coef[0] + sum(w*v for w, v in zip(coef[1:], features, strict=True))
        out.append(min(out[-1] if out else 1., 1 / (1 + math.exp(-z))))
    return out


def predict(heads, ctx, m, line=None, home=True):
    """Return home/over probability given no push and unconditional push rate."""
    if m == "spread":
        if line not in (-1.5, 1.5):
            raise ValueError("Expected home run line of ±1.5")
        p = curve(heads, ctx, m, line < 0)[0]
        return (p if line < 0 else 1-p), 0.
    values = curve(heads, ctx, m, home)
    if m in ("h2h", "f5_side"):
        return values[0], curve(heads, ctx, "tie")[0] if m == "f5_side" else 0.
    def above(k):
        return 1. if k < 0 else values[k] if k < len(values) else 0.
    over, under = above(math.floor(line)), 1-above(math.ceil(line)-1)
    return over / (over + under), max(0., 1-over-under)


NAMES = {
    108: "Los Angeles Angels",
    109: "Arizona Diamondbacks",
    110: "Baltimore Orioles",
    111: "Boston Red Sox",
    112: "Chicago Cubs",
    113: "Cincinnati Reds",
    114: "Cleveland Guardians",
    115: "Colorado Rockies",
    116: "Detroit Tigers",
    117: "Houston Astros",
    118: "Kansas City Royals",
    119: "Los Angeles Dodgers",
    120: "Washington Nationals",
    121: "New York Mets",
    133: "Athletics",
    134: "Pittsburgh Pirates",
    135: "San Diego Padres",
    136: "Seattle Mariners",
    137: "San Francisco Giants",
    138: "St. Louis Cardinals",
    139: "Tampa Bay Rays",
    140: "Texas Rangers",
    141: "Toronto Blue Jays",
    142: "Minnesota Twins",
    143: "Philadelphia Phillies",
    144: "Atlanta Braves",
    145: "Chicago White Sox",
    146: "Miami Marlins",
    147: "New York Yankees",
    158: "Milwaukee Brewers",
}
