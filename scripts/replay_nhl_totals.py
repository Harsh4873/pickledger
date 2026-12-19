"""Compare first certified NHL totals at the posted price. Run from the repo root.

Through Dec 18 is retrospective. Skip the rollout day, then score only saved
observations. No later offers, synthetic opposite team prices or stake changes.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.devig import american_implied_probability
from scripts.nhl_total_prices import RULE, total_price
from scripts.price_clock import aware_time, observed_quote_timing
from scripts.replay_nhl_puck_prices import flat_results


def first_totals(records):
    first = {}
    for row in records:
        market = row.get("market")
        if (row.get("model_key") != "nhl" or market not in {"totals", "team_total"}
                or not row.get("game_id") or not row.get("certification", {}).get("certified")
                or not row.get("financial_eligible")):
            continue
        pick = row["pregame_snapshot"]
        if observed_quote_timing(pick, published_at=row["published_at"], start_at=row["game_start_time"]):
            continue
        key = (row["game_id"], market, pick.get("side") if market == "team_total" else None)
        if key not in first or aware_time(row["published_at"]) < aware_time(first[key]["published_at"]):
            first[key] = row
    return first.values()


def results(rows):
    days = defaultdict(list)
    wins = pushes = 0
    worse_net = 0.0
    for day, price, result in rows:
        odds = price["odds"]
        won = result == "win"
        wins += won
        pushes += result == "push"
        days[day].append(0 if result == "push" else won / american_implied_probability(odds) - 1)
        worse = odds - 5
        if -100 < worse < 100:
            worse -= 200
        if result != "push":
            worse_net += won / american_implied_probability(worse) - 1
    return flat_results(days, wins, worse_net, pushes=pushes)


def samples(records):
    groups = defaultdict(list)
    for row in first_totals(records):
        day, pick = row["slate_date"], row["pregame_snapshot"]
        if day == "2026-12-19" or row.get("result") not in {"win", "loss", "push"}:
            continue
        forward = day >= "2026-12-20"
        if forward:
            price = pick.get("total_price")
        else:
            price = total_price(pick, now=aware_time(row["published_at"]))
        if price and price.get("rule") == RULE:
            groups[row["market"], forward].append((day, price, row["result"]))
    return groups


def main():
    ledger = ROOT / "data/calibration/team_prop_pregame_ledger"
    records = (item["record"] for path in sorted(ledger.glob("????-??-??.json"))
               if path.stem >= "2026-10-01" for item in json.loads(path.read_text()))
    groups = samples(records)
    for market in ("totals", "team_total"):
        criterion = "shortlisted" if market == "totals" else "passes_filter"
        for forward in (False, True):
            rows = groups[market, forward]
            print(market, "Forward only" if forward else "Historical", len(rows), "settled, W-L-P")
            print("All", results(rows))
            print("Positive EV", results(r for r in rows if r[1]["expected_value"] > 0))
            selected = [r for r in rows if r[1][criterion]]
            print(criterion, results(selected))
            for month in sorted({r[0][:7] for r in selected}):
                print(month, results(r for r in selected if r[0].startswith(month)))


if __name__ == "__main__":
    main()
