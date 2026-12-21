"""Pregame WNBA scoring, margin and win models. Serving needs no training libraries."""
import csv
from collections import defaultdict
from datetime import date, timedelta
import math
from pathlib import Path
from zoneinfo import ZoneInfo

from scripts.price_clock import aware_time

ROOT = Path(__file__).resolve().parent
HISTORY = ROOT / "team_scores.csv"
FIT = ROOT / "artifacts/team_form.json"
START = "2027-01-01"
VERSION = "wnba_team_form_v1"
MARKETS = ("h2h", "spread", "totals")
FIELDS = "day event start home away home_name away_name playoffs neutral x y".split()
URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/wnba/scoreboard"


def schedule(dates):
    import requests
    response = requests.get(URL, params={"dates": dates, "limit": 500}, timeout=18)
    response.raise_for_status()
    events = response.json()["events"]
    if len(events) >= 500:
        raise ValueError("Truncated WNBA schedule")
    return events


def game(event, final=True):
    season = event["season"]["type"]
    comp = event["competitions"][0]
    if season not in (2, 3) or comp["type"]["abbreviation"] in ("ALLSTAR", "EXH"):
        return None
    expected = "STATUS_FINAL" if final else "STATUS_SCHEDULED"
    if event["status"]["type"]["name"] != expected:
        return None
    teams = {t["homeAway"]: t for t in comp["competitors"]}
    h, a = teams["home"], teams["away"]
    start = aware_time(event["date"])
    if not start or (not comp.get("timeValid", True) and not final):
        return None
    day = start.astimezone(ZoneInfo("America/New_York")).date().isoformat()
    row = dict(day=day, event=str(event["id"]), start=event["date"],
               home=str(h["team"]["id"]), away=str(a["team"]["id"]),
               home_name=h["team"]["displayName"], away_name=a["team"]["displayName"],
               playoffs=int(season == 3), neutral=int(comp.get("neutralSite") or day[:4] == "2020"))
    if final:
        row.update(x=int(h["score"]), y=int(a["score"]))
        if row["x"] == row["y"] or min(row["x"], row["y"]) <= 0:
            return None
    return row


def scores():
    with HISTORY.open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for k in ("x", "y", "playoffs", "neutral"):
            row[k] = int(row[k])
    return rows


class Form:
    def __init__(self):
        self.recent = []
        self.teams = defaultdict(list)

    def baseline(self):
        return (80*50 + sum(self.recent))/(50+len(self.recent))

    def rates(self, team, day):
        history = self.teams[team]
        year = int(day[:4])
        out = []
        for n in (34, 8):
            sample = history[-n:]
            weights = [1. if int(d[:4]) == year else .25 if int(d[:4]) == year-1 else 0.
                       for d, *_ in sample]
            for i in (1, 2):
                out.append(sum(w*r[i] for w, r in zip(weights, sample))/(5 + sum(weights)))
        return out

    def observe(self, row):
        day, h, a = row["day"], row["home"], row["away"]
        home, away = self.rates(h, day), self.rates(a, day)
        base = self.baseline()
        # Adjust scoring for the opponent's prior defense and vice versa.
        x = row["x"] - base - (1-row["neutral"])
        y = row["y"] - base + (1-row["neutral"])
        self.teams[h].append((day, x-.6*away[1], y-.6*away[0]))
        self.teams[a].append((day, y-.6*home[1], x-.6*home[0]))
        self.recent = (self.recent + [(row["x"]+row["y"])/2])[-150:]

    def inputs(self, row):
        day = row["day"]
        h, a = (self.rates(row[k], day) for k in ("home", "away"))
        return dict(side=[1-row["neutral"], *[x-y for x,y in zip(h, a)]],
                    total=[1, self.baseline()-80, row["playoffs"], *[x+y for x,y in zip(h, a)]])


def walk(history, targets):
    """Train and serve with the same two-calendar-day results lag."""
    state, index = Form(), 0
    ordered = sorted(history, key=lambda r: (r["day"], r["event"]))
    for row in sorted(targets, key=lambda r: (r["day"], r["event"])):
        cutoff = str(date.fromisoformat(row["day"])-timedelta(days=2))
        while index < len(ordered) and ordered[index]["day"] <= cutoff:
            state.observe(ordered[index])
            index += 1
        yield row, state.inputs(row)


def train(samples):
    import numpy as np
    from sklearn.linear_model import Ridge, LogisticRegression
    # Estimate score uncertainty using predictions made with earlier seasons.
    years = np.array([int(r["day"][:4]) for r, _ in samples])
    side = np.array([ctx["side"] for _, ctx in samples])
    total = np.array([ctx["total"] for _, ctx in samples])
    margin = np.array([r["x"]-r["y"] for r, _ in samples])
    points = np.array([r["x"]+r["y"]-160 for r, _ in samples])
    ml = LogisticRegression(C=.04, fit_intercept=False, tol=1e-9).fit(side, margin > 0)
    fit = {"h2h": ml.coef_[0].round(9).tolist()}
    for key, X, y in (("spread", side, margin), ("totals", total, points)):
        reg = Ridge(alpha=150, fit_intercept=False)
        errors = []
        for year in range(2018, int(years.max())+1):
            before, test = years < year, years == year
            errors.extend(reg.fit(X[before], y[before]).predict(X[test]) - y[test])
        fit[key] = reg.fit(X, y).coef_.round(9).tolist()
        fit[key+"_sd"] = round(float(np.mean(np.square(errors))**.5), 6)
    return fit


def projections(fit, ctx):
    def dot(k, inputs):
        return sum(a*b for a,b in zip(fit[k], ctx[inputs], strict=True))
    return dict(h2h=1/(1+math.exp(-dot("h2h", "side"))),
                spread=dot("spread", "side"), totals=160+dot("totals", "total"))


def predict(fit, means, market, line):
    """First side is home or over. Condition probability on no push."""
    if market == "h2h":
        return means[market], 0.
    threshold = -line if market == "spread" else line
    def above(k):
        return .5*math.erfc((k-means[market])/(math.sqrt(2)*fit[market+"_sd"]))
    first = above(math.floor(threshold)+.5)
    other = 1-above(math.ceil(threshold)-.5)
    # WNBA games cannot finish tied. A pick'em uses the winner head.
    if market == "spread":
        if threshold == 0:
            return means["h2h"], 0.
        tie = above(-.5) - above(.5)
        if threshold > 0:
            other -= tie
        else:
            first -= tie
        first, other = first/(1-tie), other/(1-tie)
    push = max(0., 1-first-other) if line % 1 == 0 else 0.
    return first/(first+other), push
