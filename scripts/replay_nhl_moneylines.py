"""Replay both NHL moneylines. Forward results use only the first published quote.

Run python scripts/replay_nhl_moneylines.py. The October to December comparison
informed selection and never counts toward staking approval.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from NHLPredictionModel.nhl_core import load_ratings
from scripts.devig import american_implied_probability
from scripts.nhl_moneyline_prices import moneyline_price, RULE
from scripts.price_clock import aware_time
from scripts.replay_nhl_puck_prices import price_results
from scripts.replay_nhl_sides import first_prices, replay, summary


def compare(row, ratings):
    pick, won = replay(row, ratings=ratings)[1]
    price = moneyline_price(pick, now=aware_time(row["published_at"]))
    if not price:
        return pick, won
    pick["moneyline_price"] = price
    other = price["opposite_odds"]
    pick["opposite_price"] = {
        "side": "away" if pick["side"] == "home" else "home",
        "odds": other,
        "above_price": round(1 - pick["probability"], 4) > american_implied_probability(other),
    }
    return pick, won


def main():
    ledger = ROOT / "data/calibration/team_prop_pregame_ledger"
    records = (item["record"] for path in sorted(ledger.glob("????-??-??.json"))
               if path.stem >= "2026-10-01" for item in json.loads(path.read_text())
               if item["record"].get("market") == "h2h")
    rows = [r for r in first_prices(records) if r.get("result") in {"win", "loss"}]
    ratings = load_ratings()
    historical = [compare(r, ratings) for r in rows if r["slate_date"] <= "2026-12-18"]
    for month in ("2026-10", "2026-11", "2026-12", ""):
        sample = [(p, w) for p, w in historical if p["date"].startswith(month)]
        if sample:
            print(month or "Combined", "all winners", summary(sample))
            print("Winner above price", price_results(sample, price_key="moneyline_price"))
            print("Opposite above price", price_results(sample, price_key="opposite_price"))

    # No replay, later reprice or postgame selection in the forward sample.
    live = [(r["pregame_snapshot"], r["result"] == "win") for r in rows
            if r["slate_date"] >= "2026-12-20"
            and (r["pregame_snapshot"].get("moneyline_price") or {}).get("rule") == RULE]
    print("Forward only", len(live), "settled forecasts,", price_results(live, price_key="moneyline_price"))


if __name__ == "__main__":
    main()
