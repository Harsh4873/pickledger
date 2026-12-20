"""Reproduce the NHL launch comparison with --write or score --forward.

regular_scores.csv contains final regular-season scores from NHL club
schedules (api-web.nhle.com/v1/club-schedule-season/{club}/{season}),
deduplicated by game id. Only completed games through Dec 19 are included.
"""
from __future__ import annotations

import argparse
import csv
from datetime import date
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from NHLPredictionModel import nhl_form as form
from NHLPredictionModel.nhl_core import load_ratings, project_game, total_outcomes, counting_outcomes
from scripts.devig import american_implied_probability as implied, two_sided_no_vig
from scripts.price_clock import aware_time, observed_quote_timing
from scripts.replay_sport_prices import Offer, report
from scripts.team_prop_model_evaluator import certification_status

REPORT = ROOT / "data/backtests/nhl_retrain.json"


def games():
    with (ROOT / "NHLPredictionModel/regular_scores.csv").open() as f:
        next(f)
        return [(date.fromisoformat(d), h, a, int(x), int(y)) for d, h, a, x, y in csv.reader(f)
                if d <= form.END]


def quote(r):
    p = r.get("pregame_snapshot") or {}
    m = p.get("market")
    pub, start, data = (aware_time(r.get(k)) for k in ("published_at", "game_start_time", "data_as_of"))
    actual = aware_time(r.get("settlement_start_time"))
    stamp = aware_time(p.get("market_retrieved_at"))
    if (m not in form.MARKETS or m != r.get("market") or not certification_status(r)[0]
            or not r.get("financial_eligible") or not r.get("game_id") or p.get("game_id") != r["game_id"]
            or p.get("date") != r["slate_date"] or p.get("pick") != r.get("pick")
            or p.get("season_type") != "REG" or p.get("odds_source") != "draftkings"
            or not p.get("market_priced") or not pub or not data or not start or not stamp
            or not data <= pub < start or stamp > pub or actual and pub >= actual
            or observed_quote_timing(p, published_at=pub, start_at=start)):
        return None
    side, line = p.get("side"), p.get("line")
    if m != "totals" and side not in ("home", "away"):
        return None
    if m != "h2h" and (line is None or line != p.get("market_line") or line % .5):
        return None
    if m in ("spread", "h2h"):
        if p.get("team") != p.get(side + "_team") or m == "spread" and abs(line) != 1.5:
            return None
        first = side == "home"
    else:
        if line <= 0 or p.get("direction") not in ("over", "under"):
            return None
        first = p["direction"] == "over"
    odds, other = p.get("odds"), p.get("opposite_odds")
    if not implied(odds) or m != "team_total" and not implied(other):
        return None
    return pub, p, (odds, other) if first else (other, odds), first


def first_prices(forward):
    first = {}
    for path in sorted((ROOT / "data/calibration/team_prop_pregame_ledger").glob("????-??-??.json")):
        if not (path.stem >= form.START if forward else "2026-09-01" <= path.stem <= form.END):
            continue
        for item in json.loads(path.read_text()):
            r = item["record"]
            if r.get("model_key") != "nhl" or not (q := quote(r)):
                continue
            if forward and (q[1].get("nhl_forecasts") or {}).get("version") != form.VERSION:
                continue
            key = r["game_id"], r["market"], q[1].get("side") if r["market"] == "team_total" else ""
            if key not in first or q[0] < first[key][0]:
                first[key] = (*q, r.get("result"))
    return sorted(first.values(), key=lambda q: q[0])


def evaluate(day, event, market, probs, score, pair):
    """Forecast accuracy and the actual Home price rule are separate.

    The board shows the likelier cover. A price observation can take the
    opposite puck line. An absent opposite team-total price stays absent.
    """
    p, push = probs
    second = 1 - p - push
    first = p >= second
    if market == "totals":
        first = p / implied(pair[0]) >= second / implied(pair[1])
    error = None if score == 0 else (p / (1 - push) - (score > 0)) ** 2
    correct = None if score == 0 else int(first == (score > 0))
    if market == "spread":
        first = p / implied(pair[0]) >= second / implied(pair[1])
    price = pair[0 if first else 1]
    offer = None
    if price is not None:
        result = "push" if score == 0 else "win" if (score > 0) == first else "loss"
        prob = round(p if first else second, 4)
        offer = Offer(day, "nhl", market, event, "", "", price, prob / implied(price) + push - 1, result, prob)
    return error, correct, offer


def summary(rows):
    errors = [e for e, _, _ in rows if e is not None]
    offers = [o for _, _, o in rows if o is not None]
    return dict(report(offers), forecasts=len(rows), decisions=len(errors), correct=sum(c or 0 for _, c, _ in rows),
                brier=round(sum(errors)/len(errors), 6) if errors else None,
                december=round(sum(o.profit() for o in offers if o.selected and o.day >= "2026-12-01"), 2))


def replay(scores, heads=None, history=None):
    ratings = load_ratings()
    finals = {(str(d), h, a): (x, y) for d, h, a, x, y in scores}
    results = {m: {"previous": [], "retrained": [], "ensemble": []} for m in form.MARKETS}
    errors = {m: [] for m in form.MARKETS}
    conflicts = {m: 0 for m in form.MARKETS}
    for pub, p, pair, orig, result in first_prices(heads is None):
        m, day, h, a = (p[k] for k in ("market", "date", "home_abbrev", "away_abbrev"))
        side, line = p.get("side"), p.get("line")
        if m == "spread" and not orig:
            line = -line
        if heads is None:
            if result not in ("win", "loss", "push"):
                continue
            score = 0 if result == "push" else 1 if (result == "win") == orig else -1
            compare = p["nhl_forecasts"]
        else:
            if (day, h, a) not in finals:
                continue
            x, y = finals[day, h, a]
            old = project_game(ratings, h, a)
            new = form.project(heads, history, date.fromisoformat(day), h, a)
            if not new or not old["evidence_ok"]:
                continue
            if m in ("h2h", "spread"):
                score = x - y + (line or 0)
                adjustment = 0.
                for fit in ratings["decision_policy"]["puck_calibration"]:
                    if fit["through"] < fit["from"] <= min(day, str(pub.date())):
                        adjustment = fit["away_adjustment"]
                compare = {k: form.side_probability(v, m, line, pair, adjustment)
                           for k, v in (("previous", old), ("retrained", new))}
            else:
                if m == "totals":
                    score = x + y - line
                    prior = total_outcomes(old["lambda_home"], old["lambda_away"], line)
                else:
                    score = (x if side == "home" else y) - line
                    prior = counting_outcomes(old[side + "_gf_per_game"], line)
                updated = form.outcomes(new[side if m == "team_total" else "totals"], line)
                compare = {"previous": form.rounded(prior), "retrained": form.rounded(updated)}
        compare["ensemble"] = form.average(compare["previous"], compare["retrained"])
        if result in ("win", "loss", "push") and result != ("push" if score == 0 else "win" if (score > 0) == orig else "loss"):
            conflicts[m] += 1  # Use official finals for both versions, leave the ledger intact.
        for key, rows in results[m].items():
            rows.append(evaluate(day, p["game_id"], m, compare[key], score, pair))
        if score and (fair := two_sided_no_vig(*pair)):
            errors[m].append((fair - (score > 0)) ** 2)
    for group in results.values():
        group["previous_matched"] = [old for old, new in zip(group["previous"], group["retrained"])
                                      if old[2] is not None and new[2] is not None]
    return {m: dict(conflicts=conflicts[m], market_brier=round(sum(errors[m])/len(errors[m]), 6) if errors[m] else None,
                    **{k: summary(rows) for k, rows in group.items()}) for m, group in results.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--forward", action="store_true")
    args = parser.parse_args()
    if args.forward:
        print(json.dumps(replay([]), indent=2))
        return
    scores = games()
    rows, history = form.samples(scores)
    training = [r for r in rows if r[0] < date(2026, 9, 1)]
    review = dict(version=form.VERSION, through=form.END, training=len(training), launch=len(rows),
                  markets=replay(scores, form.fit(training), history))
    if args.write:
        if len(scores) != 7135 or len(training) != 5248 or any(r["previous"]["forecasts"] < 500 for r in review["markets"].values()):
            raise SystemExit("Incomplete training or pregame history")
        fit = dict(version=form.VERSION, through=form.END, games=len(rows), heads=form.fit(rows),
                   history={team: [(str(d), x, y) for d, x, y in items[-60:]] for team, items in history.items()
                            if str(items[-1][0]) >= "2026-09-01"})
        form.ARTIFACT.write_text(json.dumps(fit, separators=(",", ":")) + "\n")
        REPORT.write_text(json.dumps(review, indent=2) + "\n")
    print(json.dumps(review, indent=2))


if __name__ == "__main__":
    main()
