"""Fit NBA team strengths and audit the same publication code used by the cache.

Run python scripts/retrain_nba.py for a read-only replay or add --write to
reproduce the launch artifacts. The evaluated fits precede each test month.
Use --forward to score only actual first prices from the new predictor.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from NBAPredictionModel import score_margin as model
from scripts import nba_linked_margin as nba
from scripts.devig import two_sided_no_vig
from scripts.model_scorecard_stats import clustered_roi_interval
from scripts.price_clock import aware_time, observed_quote_timing
from scripts.team_prop_model_evaluator import certification_status
from scripts.walk_forward_backtest import first_forecasts, fixed_rule_report

END = "2026-12-18"
REPORT = ROOT / "data/backtests/nba_margin.json"


def paired_price(pick, published, start):
    """Keep both sides of the original quote together, even after later reprices."""
    home, away = pick.get("market_home_odds"), pick.get("market_away_odds")
    if (" ML (" not in pick.get("pick", "") or pick.get("market_priced") is not True
            or pick.get("odds_source") != "posted_market"
            or any(not isinstance(o, int) or abs(o) < 100 for o in (home, away))
            or observed_quote_timing(pick, published_at=published, start_at=start)):
        return None
    selected = (home, away) if pick["team"] == pick["home_team"] else (away, home)
    if selected != (pick.get("odds"), pick.get("opposite_odds")):
        return None
    return home, away, pick.get("market_updated_at") or pick.get("market_retrieved_at") or pick.get("market_odds_captured_at")


def first_rows(games):
    scores = {(g.day, g.home, g.away): g for g in games if g.margin is not None}
    first, conflicts = {}, set()
    directory = ROOT / "data/calibration/team_prop_pregame_ledger"
    for path in sorted(directory.glob("????-??-??.json")):
        if not model.SEASON_START <= path.stem <= END:
            continue
        for item in json.loads(path.read_text()):
            row = item["record"]
            if row.get("model_key") != "nba" or not certification_status(row)[0]:
                continue
            key = (row["slate_date"], row["home_team"], row["away_team"])
            game = scores.get(key)
            pick = row["pregame_snapshot"]
            if (not game or pick.get("team") not in key[1:] or pick.get("pick") != row.get("pick")
                    or pick.get("home_team") != game.home or pick.get("away_team") != game.away):
                continue
            timing = pick.get("certification_timing") or {}
            pub = aware_time(timing.get("published_at") or row["published_at"])
            data = aware_time(timing.get("data_as_of") or row["data_as_of"])
            start = aware_time(row["game_start_time"])
            actual = aware_time(row.get("settlement_start_time"))
            if not pub or not data or not start or not data <= pub < start or (actual and pub >= actual):
                continue
            if " ML (" in row["pick"] and row.get("result") in {"win", "loss"}:
                won = (game.margin > 0) == (pick["team"] == game.home)
                if won != (row["result"] == "win"):
                    conflicts.add(key)
            original = pick.get("nba_new_original") or pick
            if original.get("predicted_spread") is None or original.get("team") not in key[1:]:
                continue
            if key not in first or pub < first[key][0]:
                first[key] = (pub, game, original, start, paired_price(pick, pub, start))
    return [v for k, v in first.items() if k not in conflicts], len(conflicts)


@dataclass
class Result:
    game: model.Game
    margin: float
    correct: bool
    home_probability: float
    price: int | None
    signal: bool

    @property
    def brier(self):
        return (self.home_probability - (self.game.margin > 0)) ** 2

    def net(self, cents=0):
        odds = self.price - cents
        if -100 < odds < 100:
            odds -= 200
        return self.correct / nba.break_even(odds) - 1


def replay(row, simulator, context):
    pub, game, original, start, pair = row
    pick = dict(original, source="NBA New", sport="NBA", date=game.day,
                home_team=game.home, away_team=game.away, game_start_time=start.isoformat(),
                pick=f"{original['team']} ML ({game.away} @ {game.home})")
    data = {"models": {"nba": {"picks": [pick]}}}
    nba.link_nba_winner_to_margin(data, simulator, now=pub, fit_context=context)
    home = pick["team"] == game.home
    if pair:
        odds, other = pair[:2] if home else pair[:2][::-1]
        pick.update(odds=odds, selected_odds=odds, opposite_odds=other, market_priced=True,
                    odds_source="posted_market", market_updated_at=pair[2])
    else:
        pick.update(market_priced=False)
    nba.price_check_nba_winner(data, now=pub)
    return Result(game, pick["predicted_spread"] * (1 if home else -1),
                  home == (game.margin > 0), pick["probability"] if home else 1 - pick["probability"],
                  pick.get("selected_odds"), pick["decision"] in {"BET", "LEAN"})


def mean(values):
    values = list(values)
    return round(sum(values) / len(values), 6) if values else None


def summary(rows):
    priced = [r for r in rows if r.price]
    calls = [r for r in priced if r.signal]
    net = sum(r.net() for r in calls)
    return dict(forecasts=len(rows), correct=sum(r.correct for r in rows),
                margin_rmse=round(math.sqrt(mean((r.margin - r.game.margin)**2 for r in rows)), 4),
                brier=mean(r.brier for r in rows), priced=len(priced), priced_brier=mean(r.brier for r in priced),
                priced_correct=sum(r.correct for r in priced), signals=len(calls), wins=sum(r.correct for r in calls),
                flat_units=round(net, 3), worse_five_cents=round(sum(r.net(5) for r in calls), 3),
                roi_interval=clustered_roi_interval((r.game.day, 1, r.net()) for r in calls))


def evaluate(games):
    rows, conflicts = first_rows(games)
    sims = json.loads(nba.SIMULATOR_LEDGER.read_text())["picks"]
    played = model.schedule(games)
    windows = {}
    previous, updated, market = [], [], []
    for month in ("2026-11", "2026-12"):
        fit = model.fit(games, model.previous(month + "-01", 2))
        old, new, book = [], [], []
        for row in rows:
            pub, game, _, _, pair = row
            if not game.day.startswith(month):
                continue
            simulator = nba.simulator_margins(
                s for s in sims if aware_time(s.get("posted_at")) and aware_time(s["posted_at"]) <= pub)
            old.append(replay(row, simulator, (None, played)))
            new.append(replay(row, simulator, (fit, played)))
            if pair:
                book.append((two_sided_no_vig(*pair[:2]) - (game.margin > 0))**2)
        previous.extend(old)
        updated.extend(new)
        market.extend(book)
        windows[month] = dict(through=fit["through"], training_games=fit["games"],
                              previous=summary(old), retrained=summary(new), market_brier=mean(book))
    return dict(version=model.VERSION, test_end=END, conflicting_grades=conflicts, windows=windows,
                previous=summary(previous), retrained=summary(updated), market_brier=mean(market))


def forward(records):
    """Select before filtering by model so a later refresh cannot replace the first price."""
    forecasts, _ = first_forecasts(records)
    fitted = [row for row in forecasts if row.source == "nba" and ":fit-" in row.version]
    return fixed_rule_report(fitted)["nba_h2h"]


def forward_records():
    directory = ROOT / "data/calibration/team_prop_pregame_ledger"
    for file in sorted(directory.glob("????-??-??.json")):
        if file.stem >= model.FIRST_SLATE:
            for item in json.loads(file.read_text()):
                if item["record"].get("model_key") == "nba":
                    yield item["record"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--forward", action="store_true")
    args = parser.parse_args()
    if args.forward:
        print(json.dumps(forward(forward_records()), indent=2))
        sys.exit(0)
    games = model.read_games()
    result = evaluate(games)
    launch = model.fit(games, END)
    result["launch"] = {k: launch[k] for k in ("fit_id", "through", "games")}
    print(json.dumps(result, indent=2))
    if args.write:
        model.ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
        for path, value in ((model.ARTIFACT, launch), (REPORT, result)):
            path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
