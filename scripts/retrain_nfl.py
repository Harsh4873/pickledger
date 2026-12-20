"""Rebuild the NFL launch fit and chronological price audit with --write.

Optional --data-dir overrides the nflverse download cache. --forward scores
only forecasts actually published by the new version, without retraining.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from NFLPredictionModel import nfl_core as core, nfl_forecast as model
from scripts.devig import american_implied_probability, two_sided_no_vig
from scripts.price_clock import QUOTE_FIELDS, aware_time, observed_quote_timing
from scripts.replay_sport_prices import Offer, report
from scripts.team_prop_model_evaluator import certification_status

ARTIFACT = ROOT / "NFLPredictionModel/artifacts/nfl_v2.json"
REPORT = ROOT / "data/backtests/nfl_retrain.json"
END = "2026-12-18"


def paired(row):
    p = row.get("pregame_snapshot") or {}
    m = p.get("market")
    pub, start, data = [aware_time(row.get(k)) for k in ("published_at", "game_start_time", "data_as_of")]
    actual = aware_time(row.get("settlement_start_time"))
    if (m not in model.MARKETS or m != row.get("market") or p.get("pick") != row.get("pick")
            or not certification_status(row)[0] or not pub or not start or not data or not data <= pub < start
            or actual and pub >= actual or observed_quote_timing(p, published_at=pub, start_at=start)
            or p.get("market_priced") is not True or p.get("odds_source") not in {"posted_market", "nflverse_posted_lines"}
            or p.get("season_type") not in core.TRAINING_GAME_TYPES or p.get("game_id") != row.get("game_id")):
        return None
    quote = next((aware_time(p[k]) for k in QUOTE_FIELDS if p.get(k)), None)
    if not quote or quote > pub or p.get("date") != row.get("slate_date"):
        return None
    odds, opposite = p.get("odds"), p.get("opposite_odds")
    if (any(not isinstance(o, int) or abs(o) < 100 for o in (odds, opposite))
            or p.get("selected_odds", odds) != odds):
        return None
    side = p.get("direction") if m == "totals" else p.get("side")
    if side not in (("over", "under") if m == "totals" else ("home", "away")):
        return None
    first = side in ("home", "over")
    prices = (odds, opposite) if first else (opposite, odds)
    if m != "totals" and p.get("team") != p.get(side + "_team"):
        return None
    names = ("over", "under") if m == "totals" else ("home", "away")
    if any(p.get(f"market_{name}_odds", price) != price for name, price in zip(names, prices)):
        return None
    f = p.get("features") or {}
    if not set(core.FEATURE_NAMES) <= f.keys() or not 0 < (p.get("probability") or 0) < 1:
        return None
    if m != "h2h":
        line = f["total_line"] if m == "totals" else f["spread_line"] * (-1 if first else 1)
        if line % .5 or line != p.get("line") or line != p.get("market_line"):
            return None
    return pub, p, prices, first


def first_prices(forward):
    first = {}
    for path in sorted((ROOT / "data/calibration/team_prop_pregame_ledger").glob("????-??-??.json")):
        if not (path.stem >= model.START if forward else "2026-09-01" <= path.stem <= END):
            continue
        for item in json.loads(path.read_text()):
            r = item["record"]
            if r.get("model_key") != "nfl":
                continue
            quote = paired(r)
            if not quote or forward and (quote[1].get("nfl_comparison") or {}).get("version") != model.VERSION:
                continue
            key = r["game_id"], r["market"]
            if key not in first or quote[0] < first[key][0]:
                first[key] = quote
    return first


def graded(day, game, market, score, probability, prices, push, published="", tie_first=True):
    first = probability > .5 or (probability == .5 and tie_first)
    odds = prices[0 if first else 1]
    p = round(max(probability, 1 - probability), 4)
    ev = (p / american_implied_probability(odds) - 1) * (1 - push)
    result = "push" if score == 0 else "win" if (score > 0) == first else "loss"
    return Offer(day, "nfl", market, game, "", published, odds, ev, result, p)


def summary(offers):
    decided = [r for r in offers if r.result != "push"]
    errors = [(r.probability - (r.result == "win")) ** 2 for r in decided]
    return dict(report(offers), correct=sum(r.result == "win" for r in decided), decisions=len(decided),
                brier=round(sum(errors) / len(errors), 6) if errors else None)


def replay(games, fit=None):
    finals = {g["game_id"]: g for g in games if core._finished(g)}
    variants = ("previous", "direct", "points")
    results = {m: {k: [] for k in (*variants, "market")} for m in model.MARKETS}
    for (event, m), (pub, p, prices, first) in first_prices(fit is None).items():
        g = finals.get(event)
        if not g or any(g[k] != p.get(k) for k in ("home_team", "away_team")) or g["gameday"] != p["date"]:
            continue
        h, a = core._finished(g)
        f = p["features"]
        score = {"h2h": h-a, "spread": h-a-f["spread_line"], "totals": h+a-f["total_line"]}[m]
        original = p["probability"] if first else 1-p["probability"]
        comparison = model.comparison(fit, f, m, original)[0] if fit else p["nfl_comparison"]
        probs = {k: comparison[k] for k in variants}
        probs["market"] = two_sided_no_vig(*prices)
        # Use the same push discount for both forecasts on integer lines.
        q = model.push_rate(fit, m, p.get("line")) if fit else p.get("push_probability", 0)
        for key, prob in probs.items():
            results[m][key].append(graded(p["date"], event, m, score, prob, prices, q, pub.isoformat(),
                                          first if key == "previous" else key != "market"))
    return {m: {k: summary(rows) for k, rows in group.items()} for m, group in results.items()}


def history(records):
    # Older season-end files only provide closing numbers. Never pool these
    # simulated entries with the archived early prices.
    pairs = {"h2h": ("home_moneyline", "away_moneyline"), "spread": ("home_spread_odds", "away_spread_odds"),
             "totals": ("over_odds", "under_odds")}
    offers = {m: {"points": [], "direct": []} for m in model.MARKETS}
    for season in range(2018, 2026):
        earlier = [r for r in records if r["season"] < season]
        fit = model.fit(earlier)
        for r in (r for r in records if r["season"] == season):
            f = r["features"]
            for m, keys in pairs.items():
                prices = tuple(r[k] for k in keys)
                if not all(american_implied_probability(o) for o in prices):
                    continue
                q = model.push_rate(fit, m, f["spread_line" if m == "spread" else "total_line"])
                for key, prob in (("points", model.points(fit, f, m)[0]), ("direct", model.predict(fit, f, m))):
                    offers[m][key].append(graded(r["gameday"], r["game_id"], m, model.target(r, m),
                                                prob, prices, q))
    return {m: {k: summary(rows) for k, rows in group.items()} for m, group in offers.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--forward", action="store_true")
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    if args.data_dir:
        core.DATA_DIR = args.data_dir
        core.GAMES_CSV_PATH = args.data_dir / "games.csv"
    games = core.load_games()
    if args.forward:
        print(json.dumps(replay(games), indent=2))
        return
    stats, loaded = core.load_team_stats(range(2006, 2027), required=(2026,))
    if len(loaded) != 21 or not any(g["gameday"] == "2026-12-17" and core._finished(g) for g in games):
        raise SystemExit("Incomplete scores or team stats")
    records = core.build_dataset([g for g in games if g["gameday"] <= END], team_stats=stats)
    previous = [r for r in records if r["season"] < 2026]
    launch = model.fit(records)
    review = dict(version=model.VERSION, launch_games=len(records), through=launch["through"],
                  training_games=len(previous), archived=replay(games, model.fit(previous)), closing=history(previous))
    if args.write:
        if any(v["previous"]["settled"] < 100 for v in review["archived"].values()):
            raise SystemExit("Incomplete ledger")
        for path, data in ((ARTIFACT, launch), (REPORT, review)):
            path.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(review, indent=2))


if __name__ == "__main__":
    main()
