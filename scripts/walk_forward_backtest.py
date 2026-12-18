#!/usr/bin/env python3
"""Replay certified team forecasts against the book and an expanding-window challenger."""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.devig import american_implied_probability, two_sided_no_vig
from scripts.model_scorecard_stats import binary_score, clustered_roi_interval
from scripts.price_clock import QUOTE_FIELDS, aware_time, observed_quote_timing
from scripts.settlement_support import binary_settlement_supported
from scripts.team_prop_model_evaluator import _american_odds, certification_status
from scripts.team_prop_pregame_ledger import load_team_prop_pregame_ledger

SHARDS = Path("data/calibration/team_prop_pregame_ledger")
CLOCKS = Path("data/calibration/walk_forward_grade_clocks.json")
REPORT = Path("data/backtests/walk_forward.json")
SOURCES = {"nba", "nfl", "cfb", "nhl", "mlb_new", "wnba", "mls"}
MIN_TRAIN_GAMES = 12
MIN_TRAIN_DATES = 2
OUTCOMES = {"win", "loss", "push"}
METHOD = (
    "First verified pregame quote per model, event and full-game market, using the native "
    "probability frozen for display at that revision. "
    "Within each fitted version and market, fit the native weight in a native/market blend "
    "by least squares on previous observations. Freeze it for each UTC publication day. "
    "Training requires 12 distinct graded games over at least two publication days, with "
    "outcomes already observed before the test day. Brier scores exclude pushes. "
    "Research picks risk one unit on the published side when probability exceeds the actual "
    "quoted break-even, including settled pushes at zero net. No live stakes."
)


@dataclass(frozen=True)
class Forecast:
    id: str
    source: str
    market: str
    version: str
    event: str
    published: datetime
    start: datetime
    native: float
    book: float
    odds: float
    outcome: str
    side: str = ""
    line: float | None = None
    margin_probability: float | None = None
    price_call: bool = False

    @property
    def day(self):
        return self.published.date().isoformat()


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def prepare(record):
    source = record.get("model_key")
    market = str(record.get("market") or "").lower()
    if source == "nba" and market == "other" and re.match(r"^.+? ML\s*\(", str(record.get("pick") or ""), re.I):
        market = "h2h"
    if market == "total":
        market = "totals"
    if source not in SOURCES or market not in {"h2h", "spread", "totals"}:
        return None, "outside_team_game_markets"
    if not certification_status(record)[0] or not binary_settlement_supported(record):
        return None, "uncertified_or_unsupported"
    start = aware_time(record.get("game_start_time"))
    published = aware_time(record.get("published_at"))
    as_of = aware_time(record.get("data_as_of"))
    if not start or not published or not as_of or not as_of <= published < start:
        return None, "invalid_forecast_clock"
    actual_start = aware_time(record.get("settlement_start_time"))
    if actual_start and published >= actual_start:
        return None, "invalid_forecast_clock"
    native = number(record.get("displayed_probability"))
    version = record.get("model_version")
    if native is None or not 0 <= native <= 1 or not version or version == source or not record.get("id"):
        return None, "missing_version_or_forecast"
    event = record.get("game_id")
    if not event and record.get("away_team") and record.get("home_team"):
        # NBA's ledger has no event IDs. Include the exact start to distinguish doubleheaders.
        event = f"{record['away_team']}@{record['home_team']}@{start.isoformat()}".casefold()
    if not event:
        return None, "missing_event"
    price = record.get("price") or {}
    odds = _american_odds(record)
    if odds is None or not math.isfinite(odds):
        return None, "unverified_price"
    quote_clocks = [aware_time(price[key]) for key in QUOTE_FIELDS if price.get(key)]
    if (not quote_clocks or any(clock is None or clock > published for clock in quote_clocks)
            or observed_quote_timing(price, published_at=published, start_at=start)):
        return None, "invalid_quote_clock"
    snapshot = record.get("pregame_snapshot") or {}
    if market in {"spread", "totals"}:
        line = number(price.get("line"))
        if line is None or line != number(snapshot.get("line")):
            return None, "missing_or_conflicting_line"
    book = number(price.get("market_no_vig_selected_probability"))
    if book is None:
        # The historical snapshot and price can refer to different revisions of the same pick.
        # Only reconstruct from a complete two-sided quote with the same price and clock.
        snapshot_clock = next((aware_time(snapshot[k]) for k in QUOTE_FIELDS if snapshot.get(k)), None)
        if (source, market) != ("mls", "h2h") and odds == number(snapshot.get("odds")) and quote_clocks[0] == snapshot_clock:
            book = two_sided_no_vig(odds, snapshot.get("opposite_odds"))
    if book is None or not 0 < book < 1:
        return None, "missing_complete_market"
    return Forecast(record["id"], source, market, version, str(event), published, start,
                    native, book, odds,
                    str(record.get("result") or "pending").lower(),
                    str(snapshot.get("side") or ""), number(price.get("line")),
                    number(snapshot.get("margin_probability")),
                    record.get("decision") in {"BET", "LEAN"}), None


def first_forecasts(records):
    chosen = {}
    counts = Counter()
    for record in records:
        row, reason = prepare(record)
        if reason:
            counts[reason] += 1
            continue
        key = (row.source, row.market, row.event)
        previous = chosen.get(key)
        if previous:
            counts["later_or_duplicate_offer"] += 1
        if not previous or (row.published, row.id) < (previous.published, previous.id):
            chosen[key] = row
    return list(chosen.values()), counts


def git_bytes(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def bootstrap_clocks(root, forecasts, revision):
    """Conservative upper bounds from commits containing the exact settled shard at revision."""
    if git_bytes(root, "rev-parse", "--is-shallow-repository").strip() != b"false":
        raise ValueError("Historical grade bootstrap requires full first-parent history")
    revision = git_bytes(root, "rev-parse", "--verify", f"{revision}^{{commit}}").decode().strip()
    log = git_bytes(root, "log", "--first-parent", "--raw", "--no-abbrev", "--format=%ct",
                    "--no-renames", revision, "--", str(SHARDS)).decode().splitlines()
    # Git lists the newest commit first. That commit proves the entire shard's exact contents.
    latest = {}
    for line in log:
        if line.isdigit():
            instant = datetime.fromtimestamp(int(line), timezone.utc)
        elif line.startswith(":"):
            fields, path = line.split("\t", 1)
            latest.setdefault(path, (fields.split()[3], instant))
    index = json.loads(git_bytes(root, "show", f"{revision}:{SHARDS}/index.json"))
    wanted = {row.id: row for row in forecasts if row.outcome in OUTCOMES}
    clocks = {}
    for shard in index["shards"]:
        path = str(SHARDS / shard["file"])
        proof = latest.get(path)
        if not proof or not proof[0].strip("0"):
            raise ValueError(f"Missing historical Git evidence for indexed shard {path} at {revision}")
        blob, instant = proof
        for entry in json.loads(git_bytes(root, "cat-file", "blob", blob)):
            record = entry["record"]
            row = wanted.get(record.get("id"))
            if row and row.outcome == record.get("result") and instant > row.start:
                clocks[row.id] = [row.outcome, instant.date().isoformat()]
    return revision, clocks


def observe_grades(forecasts, clocks, now):
    for row in forecasts:
        if row.outcome not in OUTCOMES or row.start >= now:
            clocks.pop(row.id, None)
        elif row.id not in clocks or clocks[row.id][0] != row.outcome:
            clocks[row.id] = [row.outcome, now.date().isoformat()]


def fitted_weight(training):
    # Minimize sum((market + w*(native-market) - result)^2) for 0 <= w <= 1.
    numerator = sum((r.native - r.book) * ((r.outcome == "win") - r.book) for r in training)
    denominator = sum((r.native - r.book) ** 2 for r in training)
    return max(0.0, min(1.0, numerator / denominator)) if denominator else 0.0


def forward(forecasts, clocks):
    buckets = defaultdict(list)
    for row in forecasts:
        buckets[row.source, row.market, row.version].append(row)
    tested = []
    exclusions = Counter()
    for rows in buckets.values():
        labeled = [r for r in rows if r.outcome in OUTCOMES and r.id in clocks and clocks[r.id][0] == r.outcome]
        exclusions["unresolved_or_unobserved"] += len(rows) - len(labeled)
        for day, fold in groupby(sorted(labeled, key=lambda r: (r.day, r.id)), key=lambda r: r.day):
            training = [r for r in labeled if r.outcome != "push" and r.day < day and clocks[r.id][1] < day]
            fold = list(fold)
            if len(training) < MIN_TRAIN_GAMES or len({r.day for r in training}) < MIN_TRAIN_DATES:
                exclusions["training_warmup"] += len(fold)
                continue
            weight = fitted_weight(training)
            for row in fold:
                tested.append((row, row.book + weight * (row.native - row.book), weight, len(training)))
    return tested, exclusions


def pick_record(tested, use_native):
    selected = []
    outcomes = Counter()
    for row, challenger, _, _ in tested:
        probability = row.native if use_native else challenger
        if probability <= american_implied_probability(row.odds):
            continue
        outcomes[row.outcome] += 1
        payout = row.odds / 100 if row.odds > 0 else 100 / abs(row.odds)
        profit = {"win": payout, "push": 0.0, "loss": -1.0}[row.outcome]
        selected.append((row.event, 1.0, profit))
    net = sum(item[2] for item in selected)
    return {"picks": len(selected), "wins": outcomes["win"], "losses": outcomes["loss"],
            "pushes": outcomes["push"], "no_action": len(tested) - len(selected),
            "net_units": round(net, 4), "roi": round(net / len(selected), 6) if selected else None}


def summarize(tested):
    decisions = [(r, p) for r, p, _, _ in tested if r.outcome != "push"]
    def score(probs):
        return binary_score(probs)["brier"]
    gains = [(r.event, 1.0, (r.book - (r.outcome == "win")) ** 2 - (p - (r.outcome == "win")) ** 2)
             for r, p in decisions]
    days = {r.day for r, _, _, _ in tested}
    return {"samples": len(decisions), "settled_including_pushes": len(tested),
            "events": len({r.event for r, _ in decisions}), "test_dates": len(days),
            "from_date": min(days), "through_date": max(days),
            "native_brier": score((r.native, int(r.outcome == "win")) for r, _ in decisions),
            "market_brier": score((r.book, int(r.outcome == "win")) for r, _ in decisions),
            "challenger_brier": score((p, int(r.outcome == "win")) for r, p in decisions),
            "brier_gain_vs_market": clustered_roi_interval(gains),
            "native_picks": pick_record(tested, True), "challenger_picks": pick_record(tested, False)}


def fixed_rule_report(forecasts):
    """Measure all first forecasts without imposing a fitting warmup or a staking gate."""
    start = "2026-12-19"
    report = {"first_publication_day_utc": start,
              "method": "First verified quotes including PASS. One hypothetical unit per qualifying price. "
                        "Pushes excluded from Brier. Subgroups overlap. No live stakes."}
    for model, market in (("nfl", "spread"), ("nba", "h2h")):
        eligible = [r for r in forecasts if (r.source, r.market) == (model, market) and r.day >= start]
        settled = [r for r in eligible if r.outcome in OUTCOMES]
        binary = [r for r in settled if r.outcome != "push"]
        counts = Counter(r.outcome for r in settled)
        group = {"forecasts": len(eligible), "pending": len(eligible) - len(settled),
                 "wins": counts["win"], "losses": counts["loss"], "pushes": counts["push"],
                 "published_brier": binary_score((r.native, int(r.outcome == "win")) for r in binary)["brier"],
                 "market_brier": binary_score((r.book, int(r.outcome == "win")) for r in binary)["brier"]}
        if model == "nba":
            paired = [r for r in binary if r.margin_probability is not None]
            group["margin_samples"] = len(paired)
            group["margin_brier"] = binary_score((r.margin_probability, int(r.outcome == "win")) for r in paired)["brier"]
            group["paired_published_brier"] = binary_score((r.native, int(r.outcome == "win")) for r in paired)["brier"]
            group["price_calls"] = pick_record([(r, r.native, None, None) for r in settled if r.price_call], True)
        else:
            splits = {"all": settled, "home": [r for r in settled if r.side == "home"],
                      "away": [r for r in settled if r.side == "away"],
                      "favorite": [r for r in settled if r.line is not None and r.line < 0],
                      "underdog": [r for r in settled if r.line is not None and r.line > 0]}
            group["above_break_even"] = {
                key: pick_record([(r, r.native, None, None) for r in rows], True) for key, rows in splits.items()
            }
        report[f"{model}_{market}"] = group
    return report


def build_report(forecasts, clocks, exclusions, today):
    tested, coverage = forward(forecasts, clocks)
    groups = []
    versions = []
    for (model, market), by_market in groupby(sorted(tested, key=lambda t: (t[0].source, t[0].market)),
                                               key=lambda t: (t[0].source, t[0].market)):
        subset = list(by_market)
        key = {"model_key": model, "market": market}
        groups.append({**key, **summarize(subset), "models_tested": len({r.version for r, *_ in subset})})
        for version, values in groupby(sorted(subset, key=lambda t: t[0].version), key=lambda t: t[0].version):
            segment = list(values)
            latest = max(segment, key=lambda t: t[0].day)
            versions.append({**key, "model_version": version, **summarize(segment),
                             "last_native_weight": round(latest[2], 6), "last_training_samples": latest[3]})
    coverage_by_model = {}
    for source in sorted(SOURCES):
        eligible = [r for r in forecasts if r.source == source]
        resolved = sum(r.id in clocks and clocks[r.id][0] == r.outcome and r.outcome in OUTCOMES for r in eligible)
        scored = sum(g["settled_including_pushes"] for g in groups if g["model_key"] == source)
        coverage_by_model[source] = {"eligible_event_markets": len(eligible), "resolved": resolved,
                                     "warmup": resolved - scored, "tested_including_pushes": scored}
    return {"schema_version": 1, "as_of": today, "method": METHOD, "coverage_by_model": coverage_by_model,
            "fixed_rules": fixed_rule_report(forecasts),
            "model_keys_in_scope": sorted(SOURCES), "eligible_event_markets": len(forecasts),
            "exclusions": dict(sorted((exclusions + coverage).items())), "groups": groups, "versions": versions}


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if not path.exists() or path.read_text() != data:
        temp = path.with_suffix(".tmp")
        temp.write_text(data)
        temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-git", metavar="REVISION",
                        help="Seed historical grade dates once from proven shard contents in full Git history.")
    args = parser.parse_args()
    rows, exclusions = first_forecasts(load_team_prop_pregame_ledger(ROOT)["records"])
    path = ROOT / CLOCKS
    state = json.loads(path.read_bytes()) if path.exists() else {"grades": {}, "schema_version": 1}
    if args.bootstrap_git:
        revision, recovered = bootstrap_clocks(ROOT, rows, args.bootstrap_git)
        state["bootstrap_revision"] = revision
        for key, (outcome, day) in recovered.items():
            existing = state["grades"].get(key)
            if not existing or existing[0] != outcome or day < existing[1]:
                state["grades"][key] = [outcome, day]
    now = datetime.now(timezone.utc)
    observe_grades(rows, state["grades"], now)
    report = build_report(rows, state["grades"], exclusions, now.date().isoformat())
    write_json(path, state)
    write_json(ROOT / REPORT, report)
    print(f"Walk-forward: {len(rows)} eligible event-markets, "
          f"{sum(g['samples'] for g in report['groups'])} held-out binary decisions, {len(report['groups'])} markets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
