"""Replay NHL v3 on the first verified v2 price per game and market.

Run with python scripts/replay_nhl_sides.py. October and November informed
the weights. December is a later retrospective comparison, never an approval.
No network, cache writes, final scores or later prices enter the generator.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from NHLPredictionModel import generate_nhl_picks
from NHLPredictionModel.nhl_core import load_ratings
from scripts.devig import american_implied_probability, two_sided_no_vig
from scripts.price_clock import aware_time, observed_quote_timing


def first_prices(records):
    first = {}
    for row in records:
        market = row.get("market")
        if row.get("model_key") != "nhl" or market not in {"h2h", "spread"}:
            continue
        if not row.get("game_id") or not row.get("certification", {}).get("certified") or not row.get("financial_eligible"):
            continue
        pick = row["pregame_snapshot"]
        if pick.get("season_type") != "REG" or pick.get("odds_source") != "draftkings":
            continue
        if pick.get("side") not in {"home", "away"} or not two_sided_no_vig(pick.get("odds"), pick.get("opposite_odds")):
            continue
        if market == "spread" and (pick.get("line") not in (-1.5, 1.5) or pick["line"] != pick.get("market_line")):
            continue
        if observed_quote_timing(pick, published_at=row["published_at"], start_at=row["game_start_time"]):
            continue
        key = (row["game_id"], market)
        if key not in first or aware_time(row["published_at"]) < aware_time(first[key]["published_at"]):
            first[key] = row
    return first.values()


def replay(row, *, ratings=None):
    if ratings is None:
        # Keep this historical v3 benchmark stable after the v4 puck refit.
        ratings = load_ratings()
        ratings["decision_policy"].update(side_model_weights={"h2h": 0.25, "spread": 0.5}, puck_calibration=[])
    original = row["pregame_snapshot"]
    market = row["market"]
    game = {k: original[k] for k in (
        "home_team", "away_team", "home_abbrev", "away_abbrev", "game_id", "season_type",
        "start_time", "odds_source", "market_retrieved_at",
    )}
    game["status"] = "STATUS_SCHEDULED"
    home = original["side"] == "home"
    pair = (original["odds"], original["opposite_odds"])
    home_price, away_price = pair if home else pair[::-1]
    if market == "h2h":
        game.update(home_moneyline=home_price, away_moneyline=away_price)
    else:
        game.update(spread_line=original["line"] if home else -original["line"],
                    home_spread_odds=home_price, away_spread_odds=away_price)
    result = generate_nhl_picks(row["slate_date"], games=[game], ratings=ratings, now=aware_time(row["published_at"]))
    revised, = result["picks"]
    switched = revised["side"] != original["side"]
    if revised["market"] != market or revised["odds"] != pair[int(switched)]:
        raise ValueError("Forecast did not retain the recorded price for its side")
    if market == "spread" and revised["line"] != original["line"] * (-1 if switched else 1):
        raise ValueError("Puck line changed")
    # Both markets are binary, including OT and shootouts. Only now read the grade.
    won = row["result"] == "win"
    return (original, won), (revised, won != switched)


def summary(picks):
    wins = sum(won for _, won in picks)
    brier = sum((p["probability"] - won) ** 2 for p, won in picks) / len(picks)
    units = sum(won / american_implied_probability(p["odds"]) - 1 for p, won in picks)
    return f"{wins}-{len(picks) - wins}  Brier {brier:.4f}  flat 1u {units:+.2f}u"


def benchmark(picks):
    """Compare probabilities on every row and report favorites only for non-ties."""
    error = 0.0
    wins = losses = 0
    for pick, won in picks:
        fair = two_sided_no_vig(pick["odds"], pick["opposite_odds"])
        error += (fair - won) ** 2
        if fair != 0.5:
            if (fair > 0.5) == won:
                wins += 1
            else:
                losses += 1
    return f"favorites {wins}-{losses} ({len(picks) - wins - losses} even)  market Brier {error / len(picks):.4f}"


def main():
    ledger = ROOT / "data/calibration/team_prop_pregame_ledger"
    records = (item["record"] for path in sorted(ledger.glob("2026-1*.json"))
               if "2026-10-01" <= path.stem <= "2026-12-17"
               for item in json.loads(path.read_text()))
    rows = list(first_prices(records))
    for month_range, cutoff in (("Oct-Nov", False), ("Dec 1-17", True)):
        for market in ("h2h", "spread"):
            sample = [replay(r) for r in rows if r["market"] == market and r["result"] in {"win", "loss"}
                      and (r["slate_date"] >= "2026-12-01") == cutoff]
            before, after = zip(*sample)
            print(f"{month_range} {market}  old {summary(before)}  revised {summary(after)}  {benchmark(before)}")


if __name__ == "__main__":
    main()
