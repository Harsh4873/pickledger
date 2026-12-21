"""Train through 2025 for a held-out 2026 replay. Freeze a new fit only with --write."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from CFBPredictionModel import cfb_core as core, cfb_form as model
from scripts.devig import american_implied_probability as implied, two_sided_no_vig
from scripts.price_clock import aware_time, observed_quote_timing
from scripts.replay_sport_prices import Offer, report, team_offer

REVIEW = ROOT / "data/backtests/cfb_retrain.json"
CUTOFF = "2026-12-20T03:00:00Z"


def download():
    median = core.load_line_odds(2017, 2026)
    rows = {}
    for year in range(2014, 2027):
        book = core.load_betting_season(year) if year >= 2017 else {}
        for row in core.load_schedule_season(year, refresh=year == 2026):
            if (not row["completed"] or not core._is_fbs_training_game(row)
                    or core._parse_time(row["start_time"]) >= aware_time(CUTOFF)
                    or row["home_score"] == row["away_score"]):
                continue
            key = row["game_id"]
            odds = book.get(key, {})
            if odds.get("odds_source") != "core_odds_api":
                odds = median.get(key, {})
            if odds and (abs(odds["home_line"]) > 70 or not 15 < odds["total_line"] < 110):
                odds = {}
            row.update(odds)
            row.update(home_score=int(row["home_score"]), away_score=int(row["away_score"]))
            if rows.setdefault(key, row) != row:
                raise ValueError(f"Conflicting game {key}")
    if len(rows) < 9300:
        raise ValueError("Incomplete FBS scores")
    with model.HISTORY.open("w") as f:
        w = csv.DictWriter(f, model.FIELDS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(rows.values(), key=lambda g: (g["start_time"], g["game_id"])))


def pair_for(r):
    """Match an immutable call with the two prices at the same threshold."""
    p = r.get("pregame_snapshot") or {}
    m = r["market"]
    old = team_offer(r)
    stamp = aware_time(p.get("market_odds_captured_at"))
    start, actual = (aware_time(r.get(k)) for k in ("game_start_time", "settlement_start_time"))
    provider = p.get("market_odds_provider")
    if (not old or not r.get("financial_eligible") or not stamp or not start or stamp >= start
            or (actual and stamp >= actual) or stamp != aware_time(p.get("market_updated_at"))
            or observed_quote_timing(p, published_at=r.get("published_at"), start_at=start)
            or provider not in ("espn_scoreboard:DraftKings", "espn_scoreboard:Draft Kings")
            or p.get("odds_source") not in ("posted_market", provider) or not p.get("market_priced")
            or str(p.get("game_id")) != str(r.get("game_id")) or p.get("market_draw_odds") is not None):
        return None
    price, other = p.get("selected_odds"), p.get("opposite_odds")
    if (old.odds != price or p.get("odds") != price
            or any(not isinstance(x, int) or abs(x) < 100 for x in (price, other))
            or not .99 <= implied(price)+implied(other) <= 1.25):
        return None
    if m == "totals":
        names = ("over", "under")
        side = p.get("direction")
        if not side or not p["pick"].lower().startswith(side+" "):
            return None
    else:
        names = ("home", "away")
        side = p.get("side")
        if not side or not p.get("team") or p["team"] != p.get(side+"_team"):
            return None
    if side not in names:
        return None
    first = side == names[0]
    pair = (price, other) if first else (other, price)
    if any(p.get(f"market_{k}_odds", v) != v for k,v in zip(names, pair)):
        return None
    line = p.get("line")
    if m == "h2h":
        line = (p.get("features") or {}).get("market_home_line")
    else:
        if line is None or line != p.get("market_line") or line % .5:
            return None
        if m == "spread" and not first:
            line = -line
    return old, first, pair, line


def quotes(forward):
    firsts = {}
    for path in sorted((ROOT/"data/calibration/team_prop_pregame_ledger").glob("????-??-??.json")):
        if not (path.stem >= model.START if forward else "2026-08" <= path.stem < model.START):
            continue
        for item in json.loads(path.read_text()):
            r = item["record"]
            if r.get("model_key") != "cfb" or r.get("market") not in model.MARKETS:
                continue
            p = r["pregame_snapshot"]
            if forward and (p.get("cfb_form") or {}).get("version") != model.VERSION:
                continue
            q = pair_for(r)
            if not q:
                continue
            key = str(r["game_id"]), r["market"]
            if key not in firsts or q[0].published < firsts[key][0][0].published:
                firsts[key] = q, p, aware_time(r["game_start_time"])
    return firsts


def measure(old, pair, score, p, push, first):
    odds = pair[0 if first else 1]
    selected = round(p if first else 1-p, 6)
    result = "push" if not score else "win" if (score > 0) == first else "loss"
    return Offer(old.day, old.model, old.market, old.event, "", old.published, odds,
                 (selected/implied(odds)-1)*(1-push), result, selected)


def stats(rows):
    errors = [(r.probability-(r.result == "win"))**2 for r in rows if r.result != "push"]
    since = report([row for row in rows if row.day >= "2026-10-04"])
    return dict(report(rows), sinceOctober={k: since[k] for k in ("offers", "selected", "net")},
                correct=sum(r.result == "win" for r in rows), decisions=len(errors),
                brier=round(sum(errors)/len(errors), 6) if errors else None)


def replay(samples=None, fit=None):
    games = {g["game_id"]: (g, f) for g,f in samples or []}
    groups = {m: defaultdict(list) for m in model.MARKETS}
    anchored = defaultdict(list)
    for (event, m), ((old, first, pair, line), p, start) in quotes(fit is None).items():
        if fit is None:
            if old.result not in {"win", "loss", "push"}:
                continue
            score = 0 if old.result == "push" else 1 if (old.result == "win") == first else -1
            data = p["cfb_form"]
            raw, push = data["first"], data["push"]
            groups[m]["published"].append(old)
        else:
            if event not in games:
                continue
            g, f = games[event]
            if (start != aware_time(g["start_time"]) or
                    any(g[k] != str(p.get(k)) for k in ("home_team_id", "away_team_id"))):
                continue
            h, a = g["home_score"], g["away_score"]
            score = h+a-line if m == "totals" else h-a+(line if m == "spread" else 0)
            raw, push = model.probability(fit, f, m, line)
            # Older CFB probabilities are outright wins, excluding push mass.
            previous = old.probability/(1-(p.get("push_probability") or 0))
            prior = measure(old, pair, score, previous if first else 1-previous,
                            p.get("push_probability") or 0, first)
            if old.result in ("win", "loss", "push") and prior.result != old.result:
                raise ValueError(f"Conflicting final {event} {m}")
            groups[m]["previous"].append(prior)
            if m == "h2h" and p.get("model_version") == "cfb_v2_market_anchored_totals" and line is not None:
                anchored["previous"].append(prior)
                anchored["retrained"].append(measure(old, pair, score, raw, push, raw >= .5))
        fair = two_sided_no_vig(*pair)
        for key, prob in (("retrained", raw), ("market", fair), ("blend", (raw+fair)/2)):
            groups[m][key].append(measure(old, pair, score, prob, push, prob >= .5))
    result = {m: {k: stats(v) for k,v in group.items()} for m,group in groups.items()}
    if anchored:
        result["h2h"]["anchored"] = {k: stats(v) for k,v in anchored.items()}
    return result


def season_check(test, fit):
    errors = defaultdict(list)
    for game, features in test:
        margin, total, winner = model.projections(fit, features)
        h, a = game["home_score"], game["away_score"]
        errors["margin"].append(abs(h-a-margin))
        errors["total"].append(abs(h+a-total))
        errors["winner"].append((winner >= .5) == (h>a))
    return dict(games=len(test), correct=sum(errors["winner"]),
                margin_mae=round(sum(errors["margin"])/len(test), 3),
                total_mae=round(sum(errors["total"])/len(test), 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for flag in ("write", "forward", "scores"):
        modes.add_argument("--"+flag, action="store_true")
    args = parser.parse_args()
    if args.scores:
        return download()
    if args.forward:
        print(json.dumps(replay(), indent=2))
        return
    scores = model.history()
    samples = [s for s in model.walk(scores, scores) if s[0]["season"] >= 2017]
    training = [s for s in samples if s[0]["season"] < 2026]
    test = samples[len(training):]
    fit = model.train(training)
    review = dict(training=len(training), launch=len(samples), through=scores[-1]["start_time"][:10],
                  trained={m:fit[m+"_n"] for m in model.MARKETS},
                  season=season_check(test, fit), markets=replay(test, fit))
    if args.write:
        if (len(training) < 6400 or len(test) < 750 or "anchored" not in review["markets"]["h2h"]
                or any(g.get("retrained", {}).get("settled", 0) < 350 for g in review["markets"].values())):
            raise ValueError("Incomplete CFB history")
        artifact = dict(version=model.VERSION, through=review["through"], games=len(samples), fit=model.train(samples))
        model.FIT.write_text(json.dumps(artifact, indent=2)+"\n")
        REVIEW.write_text(json.dumps(review, indent=2)+"\n")
    print(json.dumps(review, indent=2))


if __name__ == "__main__":
    main()
