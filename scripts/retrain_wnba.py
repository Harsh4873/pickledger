"""Replay 2026 with fits through 2025. --write freezes the subsequent launch fit.
--scores refreshes historical ESPN finals. --forward grades saved future forecasts only.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from WNBAPredictionModel import team_form as model
from scripts.devig import american_implied_probability as implied, two_sided_no_vig
from scripts.price_clock import aware_time, observed_quote_timing
from scripts.replay_sport_prices import Offer, report, team_offer

REVIEW = ROOT / "data/backtests/wnba_retrain.json"


def download():
    rows = {}
    for year in range(2012, 2027):
        year_rows = [row for event in model.schedule(str(year)) if (row := model.game(event))]
        if len(year_rows) < (140 if year == 2020 else 200):
            raise ValueError(f"Incomplete season {year}")
        for row in year_rows:
            if rows.setdefault(row["event"], row) != row:
                raise ValueError("Conflicting finals")
    with model.HISTORY.open("w") as f:
        writer = csv.DictWriter(f, model.FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows.values(), key=lambda g: (g["day"], g["event"])))


def paired(r):
    """Verify the exact quote, with home/over ordered first on the same line."""
    p = r.get("pregame_snapshot") or {}
    m = r["market"]
    q = book_pair(p, m, aware_time(r.get("game_start_time")))
    if not q or not r.get("financial_eligible"):
        return None
    quote, first, pair, line = q
    actual = aware_time(r.get("settlement_start_time"))
    old = team_offer(r)
    if (not old or old.odds != p["selected_odds"] or actual and quote >= actual
            or observed_quote_timing(p, published_at=r.get("published_at"), start_at=r.get("game_start_time"))):
        return None
    return old, first, pair, line


def book_pair(p, m, start):
    quote = aware_time(p.get("market_odds_captured_at"))
    if (not quote or not start or not 0 < (start - quote).total_seconds() <= 86400
            or p.get("market_updated_at") != p.get("market_odds_captured_at")
            or p.get("market_odds_provider") not in ("espn_scoreboard:DraftKings", "espn_scoreboard:Draft Kings")
            or p.get("odds_source") != "posted_market" or p.get("market_priced") is not True
            or p.get("market_draw_odds") is not None):
        return None
    odds, other = p.get("selected_odds"), p.get("opposite_odds")
    if (p.get("odds") != odds
            or any(not isinstance(x, int) or abs(x) < 100 for x in (odds, other))
            or not .99 <= implied(odds)+implied(other) <= 1.25):
        return None
    line = p.get("line")
    if m != "h2h" and (line is None or line != p.get("market_line") or line % .5):
        return None
    if m == "totals":
        side = str(p.get("direction") or p.get("selection") or "").lower()
        if side not in ("over", "under") or not p["pick"].lower().startswith(side+" ") or line <= 0:
            return None
        first = side == "over"
        names = "over", "under"
    else:
        if not p.get("team") or p["team"] not in (p.get("home_team"), p.get("away_team")):
            return None
        first = p["team"] == p["home_team"]
        if m == "spread" and not first:
            line = -line
        names = "home", "away"
    pair = (odds, other) if first else (other, odds)
    if any(p.get(f"market_{k}_odds", v) != v for k,v in zip(names, pair)):
        return None
    return quote, first, pair, line


def quotes(forward):
    firsts = {}
    for path in sorted((ROOT/"data/calibration/team_prop_pregame_ledger").glob("????-??-??.json")):
        if not (path.stem >= model.START if forward else path.stem.startswith("2026-")):
            continue
        for item in json.loads(path.read_text()):
            r = item["record"]
            if r.get("model_key") != "wnba" or r.get("market") not in model.MARKETS:
                continue
            p = r.get("pregame_snapshot") or {}
            if forward and (p.get("wnba_form") or {}).get("version") != model.VERSION:
                continue
            q = paired(r)
            if not q:
                continue
            old = q[0]
            key = old.day, aware_time(r["game_start_time"]), p["home_team"], p["away_team"], old.market
            if key not in firsts or old.published < firsts[key][0][0].published:
                firsts[key] = q, p
    return firsts


def measure(old, pair, score, first_prob, push, first):
    odds = pair[0 if first else 1]
    p = round(first_prob if first else 1-first_prob, 4)
    ev = (p/implied(odds)-1)*(1-push)
    result = "push" if not score else "win" if (score > 0) == first else "loss"
    return Offer(old.day, old.model, old.market, old.event, "", old.published, odds, ev, result, p)


def stats(offers):
    decisions = [r for r in offers if r.result != "push"]
    errors = [(r.probability - (r.result == "win"))**2 for r in decisions]
    return dict(report(offers), correct=sum(r.result == "win" for r in decisions), decisions=len(errors),
                brier=round(sum(errors)/len(errors), 6) if errors else None)


def additional_prices(samples, fit, excluded):
    """Stress test at other timestamped prices, without using cache forecasts.

    A later cache cannot establish the original call. Only use it as a book
    of archived offers on event/markets outside the matched comparison.
    """
    games = {(r["day"], r["home_name"], r["away_name"]): (r,ctx) for r,ctx in samples}
    selected = {}
    for path in sorted((ROOT/"data/model_cache").glob("2026-??-??.json")):
        bucket = json.loads(path.read_text())["models"].get("wnba") or {}
        for p in bucket.get("picks", []):
            m = p.get("market_type")
            key = path.stem, p.get("home_team"), p.get("away_team")
            if m not in model.MARKETS or key not in games:
                continue
            r, ctx = games[key]
            start = aware_time(r["start"])
            if (path.stem, start, *key[1:], m) in excluded:
                continue
            if p.get("game_start_time") and aware_time(p["game_start_time"]) != start:
                continue
            if p.get("date") and p["date"] != path.stem:
                continue
            q = book_pair(p, m, start)
            if not q:
                continue
            stamp, _, pair, line = q
            k = r["event"], m
            if k not in selected or stamp < selected[k][0]:
                selected[k] = stamp, pair, line, r, ctx
    groups = {m: defaultdict(list) for m in model.MARKETS}
    for (event, m), (stamp, pair, line, r, ctx) in selected.items():
        old = Offer(r["day"], "wnba", m, event, "", stamp.isoformat(), pair[0], None, None)
        score = r["x"]+r["y"]-line if m == "totals" else r["x"]-r["y"]+(line or 0)
        raw, push = model.predict(fit, model.projections(fit, ctx), m, line)
        compare(groups[m], old, pair, score, raw, push)
    return {m:{k:stats(v) for k,v in group.items()} for m,group in groups.items()}


def compare(group, old, pair, score, raw, push):
    fair = two_sided_no_vig(*pair)
    for name, prob in (("retrained", raw), ("market", fair), ("blend", (raw+fair)/2)):
        group[name].append(measure(old, pair, score, prob, push, prob >= .5))


def replay(samples=None, fit=None, matched=None):
    games = {(r["day"], aware_time(r["start"]), r["home_name"], r["away_name"]): (r,ctx)
             for r,ctx in samples or []}
    groups = {m: defaultdict(list) for m in model.MARKETS}
    if matched is None:
        matched = quotes(fit is None)
    for key, ((old, first, pair, line), p) in matched.items():
        m = old.market
        if fit is None:
            if old.result not in {"win", "loss", "push"}:
                continue
            score = 0 if old.result == "push" else 1 if (old.result == "win") == first else -1
            raw, push = p["wnba_form"]["first"], p["wnba_form"]["push"]
            groups[m]["published"].append(old)
        else:
            if key[:-1] not in games:
                continue
            r, ctx = games[key[:-1]]
            if p.get("game_id") and str(p["game_id"]) != r["event"]:
                continue
            score = r["x"]+r["y"]-line if m == "totals" else r["x"]-r["y"]+(line or 0)
            raw, push = model.predict(fit, model.projections(fit, ctx), m, line)
            prior = old.probability if first else 1-old.probability
            prev = measure(old, pair, score, prior, push, first)
            if old.result in {"win", "loss", "push"} and prev.result != old.result:
                raise ValueError(f"Conflicting outcome {key}")
            groups[m]["previous"].append(prev)
        compare(groups[m], old, pair, score, raw, push)
    return {m: {k: stats(v) for k,v in group.items()} for m,group in groups.items()}


def season_check(samples, fit):
    errors = defaultdict(list)
    for row, ctx in samples:
        means = model.projections(fit, ctx)
        diff, total = row["x"]-row["y"], row["x"]+row["y"]
        errors["spread"].append(abs(diff-means["spread"]))
        errors["totals"].append(abs(total-means["totals"]))
        errors["h2h"].append((diff > 0) == (means["h2h"] >= .5))
    return dict(games=len(samples), correct=sum(errors["h2h"]),
                margin_mae=round(sum(errors["spread"])/len(samples), 3),
                total_mae=round(sum(errors["totals"])/len(samples), 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    for flag in ("write", "scores", "forward"):
        flags.add_argument("--"+flag, action="store_true")
    args = parser.parse_args()
    if args.scores:
        return download()
    if args.forward:
        print(json.dumps(replay(), indent=2))
        return
    history = model.scores()
    samples = [s for s in model.walk(history, history) if s[0]["day"] >= "2013"]
    train = [s for s in samples if s[0]["day"] < "2026"]
    test = samples[len(train):]
    fit = model.train(train)
    matched = quotes(False)
    review = dict(training=len(train), launch=len(samples), through=test[-1][0]["day"],
                  season=season_check(test, fit), markets=replay(test, fit, matched),
                  additional=additional_prices(test, fit, matched))
    if args.write:
        if len(train) < 2900 or len(test) < 350 or any(not g.get("retrained") for g in review["markets"].values()):
            raise ValueError("Missing WNBA history")
        launch = dict(version=model.VERSION, through=review["through"], games=len(samples), fit=model.train(samples))
        model.FIT.write_text(json.dumps(launch, indent=2)+"\n")
        REVIEW.write_text(json.dumps(review, indent=2)+"\n")
    print(json.dumps(review, indent=2))


if __name__ == "__main__":
    main()
