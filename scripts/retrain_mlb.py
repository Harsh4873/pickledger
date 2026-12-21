"""Offline replay of six MLB markets. Use --write to freeze the launch fit.

The first five and final scores come from MLB Stats API schedule linescores.
Use --scores to refresh the historical file separately. --forward evaluates
only the next season's saved forecasts without refitting.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import date, timedelta
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from MLBPredictionModel import run_form as model
from scripts.devig import american_implied_probability as implied, two_sided_no_vig
from scripts.price_clock import aware_time, observed_quote_timing
from scripts.replay_sport_prices import Offer, report
from scripts.team_prop_model_evaluator import certification_status

REVIEW = ROOT / "data/backtests/mlb_retrain.json"
SIDES = ("h2h", "spread", "f5_side")


def download():
    games = {}
    for year in range(2021, 2027):
        for month in range(3, 11):
            end = date(year, month+1, 1) - timedelta(days=1)
            for game in model.schedule(date(year, month, 1), end):
                row = model.final(game)
                if row and games.setdefault(row[1], row) != row:
                    raise ValueError("Conflicting final scores")
    if len(games) < 14000:
        raise ValueError("Incomplete linescores")
    with model.SCORES.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(model.COLUMNS)
        writer.writerows(sorted(games.values()))


def paired(p, m, published, start, *, external=False):
    """First side is home or over. Require the pair from one book and line."""
    stamp = aware_time(p.get("market_odds_captured_at"))
    if (not stamp or not start or not published or not stamp < start or published >= start
            or p.get("market_updated_at") != p.get("market_odds_captured_at")
            or observed_quote_timing(p, published_at=published, start_at=start)
            or p.get("market_odds_provider") not in ("espn_scoreboard:DraftKings", "espn_scoreboard:Draft Kings")
            or p.get("market_draw_odds") is not None):
        return None
    # An external run-line row has its own advertised odds. Only the separately
    # attached scoreboard pair is used, never the feed's tip or advertised price.
    odds, other = p.get("selected_odds"), p.get("opposite_odds")
    if not external and (p.get("odds") != odds or not p.get("market_priced")
                         or p.get("odds_source") not in ("posted_market", p["market_odds_provider"])):
        return None
    if any(not isinstance(n, int) or abs(n) < 100 for n in (odds, other)):
        return None
    if not .99 <= implied(odds) + implied(other) <= 1.25:
        return None
    line = p.get("line")
    if m not in ("h2h", "f5_side"):
        if not isinstance(line, (int, float)) or line % .5 or line != p.get("market_line"):
            return None
        if (m == "spread" and abs(line) != 1.5) or (m != "spread" and line <= 0):
            return None
    team = str(p.get("team") or "").lower()
    home = None
    if m in SIDES or m == "team_total":
        matches = [s for s in ("home", "away") if team and (" " + str(p.get(s+"_team") or "").lower()).endswith(" "+team)]
        if len(matches) != 1:
            return None
        home = matches[0] == "home"
    if m in SIDES:
        first = home
        if m == "spread" and not home:
            line = -line
    else:
        direction = (p.get("direction") or p["pick"].split()[0]).lower()
        if direction not in ("over", "under"):
            return None
        first = direction == "over"
    pair = (odds, other) if first else (other, odds)
    names = ("home", "away") if m in SIDES else ("over", "under")
    if any(p.get(f"market_{k}_odds", v) != v for k, v in zip(names, pair)):
        return None
    return stamp, pair, line, first, home


def quotes(forward=False):
    for path in sorted((ROOT/"data/calibration/team_prop_pregame_ledger").glob("????-??-??.json")):
        if not (path.stem >= model.START if forward else "2026-03-01" <= path.stem < "2026-09-28"):
            continue
        for item in json.loads(path.read_text()):
            r = item["record"]
            m, p = r.get("market"), r.get("pregame_snapshot") or {}
            if (m not in model.BUCKET or r.get("model_key") != model.BUCKET[m] or not certification_status(r)[0]
                    or r.get("pick") != p.get("pick") or not r.get("financial_eligible")):
                continue
            if forward and (p.get("mlb_form") or {}).get("version") != model.VERSION:
                continue
            pub, start, data = (aware_time(r.get(k)) for k in ("published_at", "game_start_time", "data_as_of"))
            actual = aware_time(r.get("settlement_start_time"))
            if not pub or not data or data > pub or actual and pub >= actual:
                continue
            q = paired(p, m, pub, start)
            if q and (not actual or q[0] < actual):
                yield path.stem, m, start, p, q, r.get("result")
    if forward:
        return
    for path in sorted((ROOT/"data/model_cache").glob("2026-??-??.json")):
        if path.stem >= "2026-09-28":
            continue
        for key, bucket in json.loads(path.read_text())["models"].items():
            if key not in {"covers_computer_mlb", "covers_experts_mlb"}:
                continue
            for p in bucket.get("picks", []):
                if p.get("market") != "spread" or p.get("date") != path.stem:
                    continue
                start = aware_time(p.get("start_time"))
                q = paired(p, "spread", aware_time(p.get("market_odds_captured_at")), start, external=True)
                if q:
                    yield path.stem, "spread", start, p, q, None


def measure(day, event, m, pair, score, prob, push, first):
    price = pair[0 if first else 1]
    p = round(prob if first else 1-prob, 4)
    ev = (p/implied(price)-1)*(1-push)
    result = "push" if score == 0 else "win" if (score > 0) == first else "loss"
    offer = Offer(day, "mlb", m, event, "", "", price, ev, result, p)
    return offer, None if not score else (p - (result == "win"))**2


def summarize(rows):
    errors = [e for _, e in rows if e is not None]
    return dict(report([r for r, _ in rows]), correct=sum(r.result == "win" for r, _ in rows),
                decisions=len(errors), brier=round(sum(errors)/len(errors), 6) if errors else None)


def replay(samples=None, heads=None):
    by_start = defaultdict(list)
    for row, ctx in samples or []:
        by_start[row[0], aware_time(row[2])].append((row, ctx))
    firsts, conflicts = {}, defaultdict(int)
    for day, m, start, p, q, result in quotes(heads is None):
        stamp, pair, line, original, home = q
        key = day, m, start, p["home_team"], p["away_team"], home if m == "team_total" else None
        if key not in firsts or stamp < firsts[key][0][0]:
            firsts[key] = q, p, result
    groups = {m: defaultdict(list) for m in model.BUCKET}
    for (day, m, start, h, a, subject), (q, p, result) in firsts.items():
        stamp, pair, line, original, home = q
        if heads is None:
            if result not in {"win", "loss", "push"}:
                continue
            pk = p["game_id"]
            score = 0 if result == "push" else 1 if (result == "win") == original else -1
            fit = p["mlb_form"]
            prob, push, old = fit["first"], fit["push"], fit.get("previous")
            published = p["probability"] if original else 1-p["probability"]
            groups[m]["published"].append(measure(day, pk, m, pair, score, published, push, original))
            original = fit.get("previous_first", original)
        else:
            matches = [(row, ctx) for row, ctx in by_start[day, start]
                       if model.NAMES[row[3]] == h and model.NAMES[row[4]] == a]
            if len(matches) != 1:
                continue
            row, ctx = matches[0]
            pk = row[1]
            if p.get("game_id") and str(p["game_id"]) != pk:
                continue
            x, y, u, v = row[6:]
            n = line or 0
            score = {"h2h": x-y, "spread": x-y+n, "totals": x+y-n, "team_total": (x if home else y)-n,
                     "f5_side": u-v, "f5_total": u+v-n}[m]
            prob, push = model.predict(heads, ctx, m, line, home if m == "team_total" else True)
            old = p.get("probability")
            if result in {"win","loss","push"} and result != ("push" if not score else "win" if (score>0)==original else "loss"):
                conflicts[m] += 1
        fair = two_sided_no_vig(*pair)
        if old is not None and m != "spread":
            prior = old if original else 1-old
            combined = (prior + prob)/2
            groups[m]["blend"].append(measure(day, pk, m, pair, score, combined, push, combined >= .5))
            groups[m]["previous"].append(measure(day, pk, m, pair, score, prior, push, original))
        for key, value in (("retrained", prob), ("market", fair)):
            groups[m][key].append(measure(day, pk, m, pair, score, value, push, value >= .5))
    return {m: dict(conflicts=conflicts[m], **{k: summarize(v) for k, v in group.items()}) for m, group in groups.items()}


def season_check(samples, heads):
    # Evaluate every eligible game on fixed thresholds for accuracy only.
    # These thresholds never stand in for posted prices.
    rows = defaultdict(list)
    for row, ctx in samples:
        if row[0] < "2026":
            continue
        h, a, x, y = row[6:]
        for m, line, score, home in (
            ("h2h", None, h-a, True), ("f5_side", None, x-y, True),
            ("spread", -1.5, h-a-1.5, True), ("spread", 1.5, h-a+1.5, True),
            ("totals", 8.5, h+a-8.5, True), ("f5_total", 4.5, x+y-4.5, True),
            ("team_total", 4.5, h-4.5, True), ("team_total", 4.5, a-4.5, False)):
            if score:
                p, _ = model.predict(heads, ctx, m, line, home)
                rows[m].append(((p >= .5) == (score > 0), (p - (score > 0))**2))
    return {k: dict(decisions=len(v), correct=sum(x for x, _ in v),
                    brier=round(sum(y for _, y in v)/len(v), 6)) for k, v in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--scores", action="store_true")
    mode.add_argument("--forward", action="store_true")
    args = parser.parse_args()
    if args.scores:
        return download()
    if args.forward:
        print(json.dumps(replay(), indent=2))
        return
    scores = model.read_scores()
    samples = list(model.walk(scores))
    training = [r for r in samples if r[0][0] < "2026"]
    heads = model.train(training)
    review = dict(training=len(training), launch=len(samples), through=scores[-1][0],
                  markets=replay(samples, heads), season=season_check(samples, heads))
    if args.write:
        if len(training) < 9500 or any(not group.get("retrained") or group["conflicts"]
                                      for group in review["markets"].values()):
            raise SystemExit("Incomplete history")
        fit = dict(version=model.VERSION, games=len(samples), through=scores[-1][0], heads=model.train(samples))
        model.FIT.write_text(json.dumps(fit, separators=(",", ":"))+"\n")
        REVIEW.write_text(json.dumps(review, indent=2)+"\n")
    print(json.dumps(review, indent=2))


if __name__ == "__main__":
    main()
