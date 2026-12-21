"""Review the other in-house markets at the first verified pregame price.

python scripts/replay_sport_prices.py --write  # frozen Home review
python scripts/replay_sport_prices.py --forward  # subsequent, separate monitoring
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import re
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import inhouse_model_scorecard as score
from scripts.devig import american_implied_probability
from scripts.model_scorecard_stats import clustered_roi_interval
from scripts.price_clock import aware_time, borrow_missing_quote_clocks, observed_quote_timing
from scripts.settlement_support import binary_settlement_supported
from scripts.team_prop_model_evaluator import _american_odds, certification_status

END = "2026-12-18"
MODELS = {
    "nba": ["h2h"], "nba_playoffs": ["h2h"], "nba_summer": ["h2h"],
    "nfl": ["h2h", "spread", "totals"], "cfb": ["h2h", "spread", "totals"],
    "mlb_new": ["h2h", "spread", "totals"], "mlb_first_five": ["f5_side", "f5_total"],
    "mlb_team_total": ["team_total"], "mlb_inning": ["no_run_inning"],
    "wnba": ["h2h", "spread", "totals"], "mls": ["moneyline", "spread", "total"],
    "fifa_world_cup": ["moneyline", "spread", "total"], "tennis": ["tennis_moneyline"],
    "ipl": ["h2h"], "nhl": ["player_props"],
}
LINED = {"totals", "total", "spread", "team_total", "f5_total", "player_props"}
SIDES = {"h2h", "moneyline", "tennis_moneyline", "spread", "f5_side"}
OUTCOMES = {"win", "loss", "push"}


@dataclass(frozen=True)
class Offer:
    day: str
    model: str
    market: str
    event: str
    subject: str
    published: str
    odds: int
    ev: float | None
    result: str
    probability: float | None = None

    @property
    def positive(self):
        return self.ev is not None and self.ev > 1e-12

    @property
    def strict(self):
        return self.ev is not None and self.ev >= .05 - 1e-12 and self.odds >= -125

    @property
    def selected(self):
        # As in the NHL/NFL side cards, require the projected winner for
        # moneylines. A three-way soccer winner can be below 50%.
        if self.market in SIDES:
            winner = self.market not in {"h2h", "tennis_moneyline", "f5_side"} or (
                self.probability is not None and self.probability > .5)
            return self.positive and winner
        return self.strict

    def profit(self, cents=0):
        if self.result == "push":
            return 0
        odds = self.odds - cents
        if -100 < odds < 100:
            odds -= 200
        return (self.result == "win") / american_implied_probability(odds) - 1


def estimate(model, market, probability, odds, line=None, push=None, *, conditional=False):
    """The MLS and NFL probabilities already exclude pushes. CFB and NHL publish raw wins."""
    p = score._number(probability)
    if p is None or not 0 < p < 1:
        return None
    if push is None and market in LINED and line is not None and line % 1 == 0:
        return None
    q = score._number(0 if push is None else push)
    if q is None or not 0 <= q < 1 or (line is not None and line % 1 and q):
        return None
    win = p * (1 - q) if conditional or model in {"mls", "nfl"} else p
    if win + q > 1:
        return None
    return win / american_implied_probability(odds) + q - 1


def team_offer(row):
    model, market = row.get("model_key"), row.get("market")
    if model == "nba" and market == "other" and " ML (" in str(row.get("pick")):
        market = "h2h"
    if market not in MODELS.get(model, ()) or not certification_status(row)[0]:
        return None
    price = row.get("price") or {}
    pick = row.get("pregame_snapshot") or {}
    # Before September, quote timestamps often lived only in the snapshot.
    # Reuse them only for the same price, never to timestamp a later reprice.
    if not row.get("pick") or row["pick"] != pick.get("pick"):
        return None
    if pick.get("odds") == price.get("odds") and pick.get("odds_source") == price.get("odds_source"):
        price = borrow_missing_quote_clocks(price, pick)
    published, start, as_of = map(aware_time, (row.get("published_at"), row.get("game_start_time"), row.get("data_as_of")))
    actual = aware_time(row.get("settlement_start_time"))
    odds = _american_odds(row)
    if (not published or not start or not as_of or not as_of <= published < start
            or actual and published >= actual or not binary_settlement_supported(row)
            or odds is None or not odds.is_integer() or price.get("market_priced") is not True
            or "proxy" in str(price.get("line_source", "")).lower()
            or observed_quote_timing(price, published_at=published, start_at=start)
            or str(pick.get("season_type")).lower() in {"pre", "preseason", "exhibition"}):
        return None
    event = row.get("game_id")
    if not event and row.get("away_team") and row.get("home_team"):
        event = f"{row['away_team']}@{row['home_team']}@{start.isoformat()}".casefold()
    subject = ""
    if market == "team_total":
        subject = pick.get("team")
    if market == "no_run_inning":
        if not pick.get("inning"):
            return None
        subject = str(pick["inning"])
    if market == "player_props":
        if not pick.get("stat") or not pick.get("player"):
            return None
        subject = pick["player"]
    if not event or (market == "team_total" and not subject):
        return None
    line = score._number(price.get("line"))
    if market in LINED and (line is None or line % .5 or line != score._number(pick.get("line"))
                            or any(d.get("market_line") is not None and score._number(d["market_line"]) != line
                                   for d in (price, pick))):
        return None
    ev = estimate(model, market, row.get("displayed_probability"), odds, line, pick.get("push_probability"),
                  conditional=bool(pick.get("cfb_form") or pick.get("mlb_form") or pick.get("wnba_form")))
    if market == "player_props":
        stat = re.search(r"\b(assists|points|goals|shots on goal) O/U$", pick["stat"], re.I)
        if not stat:
            return None
        market = stat[1].lower().replace(" ", "_")
    return Offer(row["slate_date"], model, market,
                 str(event), subject, published.isoformat(), int(odds), ev, row.get("result"),
                 score._number(row.get("displayed_probability")))


def prop_offers(root):
    slots, _ = score._prop_slots(root / "data/player_props_snapshots")
    ids = defaultdict(set)
    for (model, _, _, _, slot_id), slot in slots.items():
        ids[model, slot["forecast"]["pick"].get("id")].add(slot_id)
    ambiguous = {key for key, values in ids.items() if len(values) > 1}
    outcomes = score._prop_outcomes(score.load_outcome_ledger(root) or {})
    boxes = score.load_boxes(root)
    for (model, _, market, _, _), slot in slots.items():
        item = slot["forecast"]
        pick, published = item["pick"], item["published"]
        odds, _ = score._prop_price(**item)
        line = score._number(pick.get("line"))
        if (not odds or not odds.is_integer() or line is None or line % .5
                or not pick.get("player_id") or not pick.get("game_id") or not pick.get("date")
                or pick.get("market_line") is not None and line != score._number(pick["market_line"])):
            continue
        ev = estimate(model, "player_props", pick.get("probability"), odds, line, pick.get("push_probability"))
        if model in {"nfl_player_props", "cfb_player_props"} and pick.get("baseline_only") is True:
            result, _ = score.football_grade(pick, boxes, published)
        else:
            result = score._prop_result(pick, model, outcomes, ambiguous)
        yield Offer(pick["date"], model, market, str(pick["game_id"]), str(pick["player_id"]),
                    published.isoformat(), int(odds), ev, result)


def first_offers(offers):
    # The first quote owns the slot even if ungraded or outside the price filter.
    first = {}
    for row in offers:
        key = row.model, row.market, row.event, row.subject
        if key not in first or row.published < first[key].published:
            first[key] = row
    return list(first.values())


def report(rows):
    settled = [r for r in rows if r.result in OUTCOMES]
    selected = [r for r in settled if r.selected]
    dates = sorted({r.day for r in rows})
    split = dates[len(dates) // 2] if dates else ""
    early = sum(r.profit() for r in selected if r.day < split)
    late = sum(r.profit() for r in selected if r.day >= split)
    worse = sum(r.profit(5) for r in selected)
    positive = [r for r in settled if r.positive]
    strict = [r for r in settled if r.strict]
    daily = Counter()
    for r in selected:
        daily[r.day] += r.profit()
    without_best = sum(daily.values()) - max(daily.values(), default=0)
    counts = Counter(r.result for r in selected)
    days = len(daily)
    ci = clustered_roi_interval((r.day, 1, r.profit()) for r in selected)
    return dict(first=dates[0] if dates else None, last=dates[-1] if dates else None,
                positive=len(positive), positiveNet=round(sum(r.profit() for r in positive), 2),
                strict=len(strict), strictNet=round(sum(r.profit() for r in strict), 2),
                withoutBest=round(without_best, 2), offers=len(rows), settled=len(settled), allNet=round(sum(r.profit() for r in settled), 2),
                pricedEV=sum(r.ev is not None for r in settled), selected=len(selected),
                wins=counts["win"], losses=counts["loss"], pushes=counts["push"], days=days,
                net=round(early+late, 2), worse=round(worse, 2), split=split,
                early=round(early, 2), late=round(late, 2), low=ci["lower_95"], high=ci["upper_95"],
                passes=len(selected) >= 30 and days >= 8 and min(early, late, worse, without_best) > .005)


def review(root, forward=False):
    groups = {(m, k): [] for m, markets in MODELS.items() for k in markets if k != "player_props"}
    def include(day):
        return day >= "2026-12-20" if forward else day <= END
    def teams():
        for file in sorted((root / "data/calibration/team_prop_pregame_ledger").glob("????-??-??.json")):
            if include(file.stem):
                for item in json.loads(file.read_text()):
                    if offer := team_offer(item["record"]):
                        yield offer
    for rows in (teams(), prop_offers(root)):
        for offer in first_offers(rows):
            if include(offer.day):
                groups.setdefault((offer.model, offer.market), []).append(offer)
    return [dict(model=m, market=k, side=k in SIDES, **report(rows)) for (m, k), rows in sorted(groups.items())]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--forward", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args()
    markets = review(ROOT, args.forward)
    print("Market | offers settled allNet withEV selected days net early late worse (flat 1u)")
    for row in markets:
        print("*" if row["passes"] else "-", row["model"], row["market"],
              *(row[k] for k in ["offers", "settled", "allNet", "pricedEV", "selected", "days", "net", "early", "late", "worse"]))
    if args.write:
        path = ROOT / "data/backtests/sport_prices.json"
        path.write_text(json.dumps(dict(through=END, markets=markets), indent=2) + "\n")
