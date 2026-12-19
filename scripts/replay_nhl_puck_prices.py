"""Puck line research on first verified offers, separate from the stake gate.

Run python scripts/replay_nhl_puck_prices.py. The monthly comparisons are
exploratory. The live section scores only new, frozen forecasts as published.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from NHLPredictionModel.nhl_core import load_ratings
from scripts.devig import american_implied_probability, two_sided_no_vig
from scripts.price_clock import aware_time
from scripts.replay_nhl_sides import first_prices, replay, summary


def fit_away_adjustment(rows, effective, weight):
    """Estimate the away cover residual with 200 games of shrinkage toward zero."""
    through = (date.fromisoformat(effective) - timedelta(days=2)).isoformat()
    errors = []
    for row in rows:
        if row["slate_date"] > through or row["result"] not in {"win", "loss"}:
            continue
        pick = row["pregame_snapshot"]
        prior = pick.get("poisson_probability", pick["probability"])
        fair = two_sided_no_vig(pick["odds"], pick["opposite_odds"])
        estimate = weight * prior + (1 - weight) * fair
        residual = (row["result"] == "win") - estimate
        errors.append(residual if pick["side"] == "away" else -residual)
    return {"from": effective, "through": through, "games": len(errors),
            "away_adjustment": round(sum(errors) / (len(errors) + 200), 8)}


def price_results(forecasts, *, price_key="puck_line_price"):
    """At most one side per game, paid at its own odds. Group uncertainty by slate."""
    days = defaultdict(list)
    wins = opposite = 0
    worse_net = 0.0
    for pick, won in forecasts:
        price = pick.get(price_key)
        if not price or not price["above_price"]:
            continue
        switched = price["side"] != pick["side"]
        price_won = won != switched
        wins += price_won
        opposite += switched
        odds = price["odds"]
        days[pick["date"]].append(price_won / american_implied_probability(odds) - 1)
        # Hold the selections fixed and stress a five-cent deterioration at
        # execution. Crossing even money goes from +100 directly to -101.
        worse_odds = odds - 5
        if -100 < worse_odds < 100:
            worse_odds -= 200
        worse_net += price_won / american_implied_probability(worse_odds) - 1
    return flat_results(days, wins, worse_net, opposite=opposite)


def flat_results(days, wins, worse_net, *, opposite=None, pushes=0):
    """Flat one-unit returns, resampling whole slates to keep related picks together."""
    n = sum(map(len, days.values()))
    if not n:
        return "no qualifying prices"
    net = sum(map(sum, days.values()))
    record = f"{wins}-{n-wins-pushes}"
    record += f", {opposite} opposite the forecast" if opposite is not None else f"-{pushes}"
    report = f"{record}, {net:+.2f}u ({net/n:+.1%} ROI)"
    report += f", five cents worse {worse_net:+.2f}u"
    if len(days) > 1:
        rng = random.Random(4873)
        groups = [(sum(day), len(day)) for day in days.values()]
        samples = []
        for _ in range(5000):
            units, counts = zip(*rng.choices(groups, k=len(groups)))
            samples.append(sum(units) / sum(counts))
        samples.sort()
        report += f", date bootstrap 95% interval {samples[125]:+.1%} to {samples[4874]:+.1%}"
    return report


def main():
    ledger = ROOT / "data/calibration/team_prop_pregame_ledger"
    records = (item["record"] for path in sorted(ledger.glob("????-??-??.json"))
               if path.stem >= "2026-10-01" for item in json.loads(path.read_text())
               if item["record"].get("market") == "spread")
    rows = list(first_prices(records))
    ratings = load_ratings()
    policy = ratings["decision_policy"]
    for fit in policy["puck_calibration"]:
        computed = fit_away_adjustment(rows, fit["from"], policy["side_model_weights"]["spread"])
        if computed != fit:
            raise ValueError(f"Frozen calibration data changed: {computed} vs {fit}")

    combined = []
    for start, end in (("2026-11-01", "2026-11-30"), ("2026-12-01", "2026-12-18")):
        sample = [r for r in rows if start <= r["slate_date"] <= end and r.get("result") in {"win", "loss"}]
        before = [replay(r)[1] for r in sample]
        after = [replay(r, ratings=ratings)[1] for r in sample]
        combined.extend(after)
        print(start, end, "v3", summary(before), "v4", summary(after))
        print("Positive price only, flat 1u", price_results(after))
    print("Combined retrospective", price_results(combined))

    freeze = json.loads((ROOT / "data/calibration/nhl_staking_freeze.json").read_text())
    live = [(r["pregame_snapshot"], r["result"] == "win") for r in rows
            if aware_time(r["published_at"]) >= aware_time(freeze["holdout"]["starts_at"])
            and r["pregame_snapshot"].get("staking_candidate_fingerprint") == freeze["candidate_fingerprint"]
            and r.get("result") in {"win", "loss"}]
    print("Forward only", len(live), "settled forecasts,", price_results(live))


if __name__ == "__main__":
    main()
