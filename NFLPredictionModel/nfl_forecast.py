"""NFL v2. Fit win, cover and over probabilities conditional on a decision.

Only the line and rolling pregame state enter the prediction. Price changes
at the same line can therefore be evaluated without changing the forecast.
"""
from __future__ import annotations

import math

VERSION = "nfl_v2_points_20261220"
START = "2026-12-20"
MARKETS = ("h2h", "spread", "totals")


def inputs(f, market):
    line = f["spread_line"]
    strength = [f["elo_diff"] / 120, f["epa_net_diff"] / .16,
                f["net_rating_diff"] / 9, f["cpoe_diff"] / 4, f["rest_diff"] / 4]
    scoring = [f["epa_total_env"] / .16, f["div_game"] - .35, (f["week"] - 9) / 6]
    if market == "margin_free" or market == "winner_free":
        return [1, *strength]
    if market == "total_free":
        return [1, *scoring, abs(strength[0])]
    if market == "totals":
        return [1, *scoring, (f["total_line"] - 45) / 5, (abs(line) - 5) / 4]
    # A half point either side of a common winning margin changes cover
    # probability more than an ordinary half point. At the number we push.
    key = sum(math.copysign(1, line) * (k - abs(line))
              for k in (3, 7) if abs(abs(line) - k) == .5)
    if market == "spread":
        return [1, *strength, line / 6, key * 2, f["div_game"] - .35]
    return [1, *strength, line / 6, math.copysign(max(abs(line) - 7, 0), line) / 3,
            line / 6 * (f["total_line"] - 45) / 5]


def target(record, market):
    return record[{"h2h": "margin", "spread": "margin_residual", "totals": "total_residual"}[market]]


def fit(records):
    import numpy as np
    from sklearn.linear_model import Ridge

    models = {}
    for market in (*MARKETS, "winner_free", "margin_free", "total_free"):
        x = np.array([inputs(r["features"], market) for r in records])
        if market in ("margin_free", "total_free"):
            reg = Ridge(alpha=250).fit(x, [r[market.split("_")[0]] for r in records])
            weights = reg.coef_
            weights[0] = reg.intercept_
        else:
            # Penalized logistic likelihood. Shrink to a spread-based win
            # curve and even chances against the line, never to historical ROI.
            scores = np.array([target(r, "h2h" if market == "winner_free" else market) for r in records])
            x, y = x[scores != 0], (scores[scores != 0] > 0).astype(float)
            prior = np.zeros(x.shape[1])
            if market == "h2h":
                prior[6] = .84
            penalty = 100 if market == "winner_free" else 1200
            weights = prior.copy()
            for _ in range(25):
                p = 1 / (1 + np.exp(-(x @ weights)))
                h = x.T @ (x * (p * (1 - p))[:, None]) + penalty * np.eye(len(weights))
                step = np.linalg.solve(h, x.T @ (y - p) - penalty * (weights - prior))
                weights += step
                if max(abs(step)) < 1e-9:
                    break
        models[market] = weights.round(10).tolist()
    # Smooth sparse integer lines toward the pooled push frequency.
    pushes = {}
    for market, name in (("spread", "spread_line"), ("totals", "total_line")):
        buckets = {}
        for r in records:
            line = abs(r["features"][name])
            if line % 1 == 0:
                buckets.setdefault(str(int(line)), []).append(target(r, market) == 0)
        rates = [hit for bucket in buckets.values() for hit in bucket]
        base = sum(rates) / max(len(rates), 1)
        pushes[market] = {"other": round(base, 6), **{
            key: round((sum(bucket) + 40 * base) / (len(bucket) + 40), 6)
            for key, bucket in buckets.items()}}
    return dict(version=VERSION, start=START, games=len(records), through=max(r["gameday"] for r in records),
                points=fit_points(records), weights=models, pushes=pushes)


def predict(model, features, market):
    z = sum(a * b for a, b in zip(model["weights"][market], inputs(features, market), strict=True))
    return z if market in ("margin_free", "total_free") else 1 / (1 + math.exp(-z))


def push_rate(model, market, line):
    if market == "h2h" or line % 1:
        return 0.
    rates = model["pushes"][market]
    return rates.get(str(int(abs(line))), rates["other"])


def fit_points(records):
    """Fit home win and point residual models on prior-game team state."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    strength = ["elo_diff", "epa_net_diff", "cpoe_diff", "rest_diff", "spread_line"]
    matchups = ["pass_matchup_home", "pass_matchup_away", "rush_matchup_home", "rush_matchup_away"]
    columns = {
        "h2h": strength,
        "spread": strength + matchups + ["epa_off_diff", "epa_def_diff", "div_game", "week"],
        "totals": ["total_line", "epa_total_env", *matchups, "week", "div_game"],
    }
    models = {}
    for market, names in columns.items():
        x = np.array([[r["features"][k] for k in names] for r in records])
        y = np.array([target(r, market) for r in records])
        if market == "h2h":
            x, y = x[y != 0], y[y != 0] > 0
        scaler = StandardScaler().fit(x)
        reg = LogisticRegression(C=.5) if market == "h2h" else Ridge(alpha=250)
        reg.fit(scaler.transform(x), y)
        coef = reg.coef_.ravel() / scaler.scale_
        bias = np.ravel(reg.intercept_)[0] - coef @ scaler.mean_
        sigma = 1 if market == "h2h" else np.std(y - (x @ coef + bias), ddof=len(names)+1)
        models[market] = dict(coef=dict(zip(names, coef.round(10).tolist())), bias=round(float(bias), 10),
                              sigma=round(float(sigma), 8))
    return models


def points(model, f, market):
    head = model["points"][market]
    z = head["bias"] + sum(f[k] * w for k, w in head["coef"].items())
    if market == "h2h":
        return 1 / (1 + math.exp(-z)), None
    return .5 * (1 + math.erf(z / (math.sqrt(2) * head["sigma"]))), z

def comparison(model, f, market, previous):
    """Canonical side is home for ML/spread, over for totals."""
    probability, residual = points(model, f, market)
    return {
        "version": model["version"],
        "previous": round(previous, 4),
        "points": round(probability, 4),
        "direct": round(predict(model, f, market), 4),
    }, residual
