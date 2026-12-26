#!/usr/bin/env python3
"""Fair prices for upcoming games, read from Kalshi's public order books.

Kalshi is an exchange: people trade a yes/no contract with each other, so the
middle of a tight bid and ask is the crowd's chance with no bookmaker margin in
it. This script saves that chance for every upcoming game line and player line,
puts DraftKings' price for the same line beside it when there is one, and keeps
five records:

* ``record.json``: how often lines called X% happened, by band.
* ``good.json``: every line where DraftKings paid more than the fair price, with
  the fair price at the start of the game and the result.
* ``alts.json``: the night's three alternate player lines, picked for how little
  DraftKings overcharges, and how each one came out.
* ``spreads.json``: Simulator's side of the NBA games it is surest of, moved to an
  alternate spread priced from -250 to -350, and how each one came out.
* ``free.json``: one long price a day for a free bet that pays only its winnings.

``latest.json`` holds the lines. A game that has started keeps its last pregame
price until its results are read, then it leaves the file.

No key is needed for Kalshi, for the DraftKings prices on ESPN's scoreboard or
for Simulator's forecasts, which are public in its repository.
With an ``ODDS_API_KEY`` the script also reads Fliff's and Novig's game lines
once a day, which fits The Odds API's free plan.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable
from zoneinfo import ZoneInfo

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "data" / "fair_prices"
KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
ESPN_SITE = "https://site.api.espn.com/apis/site/v2/sports"
ESPN_CORE = "https://sports.core.api.espn.com/v2/sports"
ODDS_API = "https://api.the-odds-api.com/v4/sports"
DRAFTKINGS_ID = "100"
CHICAGO = ZoneInfo("America/Chicago")

# A wider quote than this is a guess, not a price.
MAX_SPREAD = 0.06
LOOKAHEAD = timedelta(hours=40)
# Kalshi stamps a game's expected end, three hours after its scheduled start.
EXPECTED_LENGTH = timedelta(hours=3)
SETTLE_AFTER = timedelta(hours=4)
GIVE_UP_AFTER = timedelta(days=4)
# A price this much better than fair is worth a bet; smaller gaps are noise.
GOOD_RETURN = 0.01
# Past this the two feeds are almost certainly describing different lines.
MISMATCH_RETURN = 0.15
# Longer prices that looked better than fair mostly missed: the exchange was behind, not the book.
LONGEST_GOOD = 300
BANDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.97)

# The nightly alternate lines. Three a night, priced from -250 to -350, is the
# rule that was tested on November 11 to December 23, 2026, so it stays fixed.
# Its 120 picks are in data/backtests/alt_player_lines.json. None cost more than 5%,
# and no game gave more than two, so the live list keeps to both.
ALT_ODDS = (-350, -250)
ALT_COUNT = 3
ALT_COST = -0.05
ALT_GAME_LIMIT = 2
ALT_STATS = {"points", "rebounds", "assists", "threes"}
ALT_LEAD = timedelta(minutes=100)

# The nightly alternate spreads: Simulator's side of each NBA game when it gives
# that side at least a 56% chance to cover the real spread, and always the night's
# surest one. Tested on November 10 to December 23, 2026, so it stays fixed too.
SIMULATOR_READS = "https://raw.githubusercontent.com/Harsh4873/simulator/main/data/daily-ledger/spread-test.json"
SURE_CHANCE = 0.56
SPREAD_COST = (250 / 350, 350 / 450)
# The test took its prices about half an hour before each game.
SPREAD_LEAD = timedelta(minutes=65)
READ_AGE = timedelta(minutes=100)
# Half of what this side has hit by above the fair price.
SPREAD_ROOM = 0.025
KALSHI_FEE = 0.07

# One side a game. These say which side of today's games is already on the site, so
# nothing posted here can be the other one.
SIMULATOR_PICKS = "https://raw.githubusercontent.com/Harsh4873/simulator/main/public/data/daily.json"
MODEL_PICKS = "https://raw.githubusercontent.com/Harsh4873/pickledger/main/data/model_cache/latest.json"

# A free bet that pays only its winnings is worth most on a long price: about 72
# cents on the dollar from +300 to +400, against 24 cents from -350 to -250. Past
# +400 it is worth no more and hits less often. Long prices that looked better than
# fair hit 15% when the exchange said 23%, so the pick has to look ordinary.
FREE_ODDS = (300, 400)
FREE_VALUE = (-0.12, -0.02)

SPORTS: dict[str, dict[str, Any]] = {
    "NBA": {
        "espn": "basketball/nba", "core": "basketball/leagues/nba", "odds_api": "basketball_nba",
        "game": "KXNBAGAME", "spread": "KXNBASPREAD", "total": "KXNBATOTAL",
        "players": {
            "KXNBAPTS": "points", "KXNBAREB": "rebounds", "KXNBAAST": "assists", "KXNBA3PT": "threes",
            "KXNBAPRA": "points, rebounds and assists", "KXNBASTL": "steals", "KXNBABLK": "blocks",
        },
    },
    "NFL": {
        "espn": "football/nfl", "core": "football/leagues/nfl", "odds_api": "americanfootball_nfl",
        "game": "KXNFLGAME", "spread": "KXNFLSPREAD", "total": "KXNFLTOTAL",
        "players": {
            "KXNFLPASSYDS": "passing yards", "KXNFLRSHYDS": "rushing yards", "KXNFLRECYDS": "receiving yards",
            "KXNFLREC": "receptions", "KXNFLANYTD": "touchdowns",
        },
    },
    "NHL": {
        "espn": "hockey/nhl", "core": "hockey/leagues/nhl", "odds_api": "icehockey_nhl",
        "game": "KXNHLGAME", "spread": "KXNHLSPREAD", "total": "KXNHLTOTAL",
        "players": {"KXNHLGOAL": "goals", "KXNHLPTS": "points", "KXNHLAST": "assists"},
    },
    "CFB": {
        "espn": "football/college-football", "core": "football/leagues/college-football", "odds_api": "americanfootball_ncaaf",
        "query": {"groups": "80", "limit": "300"},
        "game": "KXNCAAFGAME", "spread": "KXNCAAFSPREAD", "total": "KXNCAAFTOTAL", "players": {},
    },
    "NCAAM": {
        "espn": "basketball/mens-college-basketball", "core": "basketball/leagues/mens-college-basketball",
        "odds_api": "basketball_ncaab", "query": {"groups": "50", "limit": "400"},
        "game": "KXNCAAMBGAME", "spread": "KXNCAAMBSPREAD", "total": "KXNCAAMBTOTAL", "players": {},
    },
}

# Kalshi's team codes that ESPN spells another way, for the leagues whose cities repeat.
TEAM_CODES = {
    "GSW": "GS", "SAS": "SA", "NOP": "NO", "NYK": "NY", "UTA": "UTAH", "WAS": "WSH",
    "JAC": "JAX", "LA": "LAR", "TBL": "TB", "NJD": "NJ", "SJS": "SJ", "LAK": "LA", "MON": "MTL",
}

# DraftKings' names on ESPN's feed: a two-way total, and the one-way "25+" ladder.
DK_STATS = {
    "NBA": {
        "totalpoints": "points", "pointsmilestones": "points",
        "totalrebounds": "rebounds", "reboundsmilestones": "rebounds",
        "totalassists": "assists", "assistsmilestones": "assists",
        "total3pointfieldgoals": "threes", "3pointfieldgoalsmilestones": "threes",
        "totalpointsreboundsandassists": "points, rebounds and assists",
        "pointsassistsreboundsmilestones": "points, rebounds and assists",
        "totalsteals": "steals", "stealsmilestones": "steals", "totalblocks": "blocks", "blocksmilestones": "blocks",
    },
    "NFL": {
        "totalpassingyards": "passing yards", "passingyardsmilestones": "passing yards",
        "totalrushingyards": "rushing yards", "rushingyardsmilestones": "rushing yards",
        "totalreceivingyards": "receiving yards", "receivingyardsmilestones": "receiving yards",
        "totalreceptions": "receptions", "receptionsmilestones": "receptions",
        "anytimetouchdownscorer": "touchdowns",
    },
}

GetJson = Callable[..., Any]


class Client:
    """One polite session: Kalshi allows a burst of six market lists, then two a second."""

    def __init__(self, pause: float = 0.55) -> None:
        self.session = requests.Session()
        self.pause = pause
        self.last = 0.0

    def get(self, url: str, **params: Any) -> Any:
        kalshi = url.startswith(KALSHI)
        for attempt in range(25):
            if kalshi:
                wait = self.last + self.pause - time.time()
                if wait > 0:
                    time.sleep(wait)
                self.last = time.time()
            try:
                response = self.session.get(url, params=params, timeout=30)
            except requests.RequestException:
                time.sleep(min(5, 1 + attempt))
                continue
            if response.status_code == 200:
                return response.json()
            if response.status_code != 429 and response.status_code < 500:
                raise RuntimeError(f"HTTP {response.status_code} from {url}")
            # The allowance belongs to the address, which a shared runner splits with strangers.
            wait = number(response.headers.get("x-ratelimit-reset")) if response.status_code == 429 else None
            time.sleep(min(5.0, wait if wait is not None else 1 + attempt) + random.random() * 0.6)
        raise RuntimeError(f"no answer from {url}")


def number(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def instant(value: Any) -> datetime | None:
    text = str(value or "").strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def stamp(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def plain(value: Any) -> str:
    """A name without accents, punctuation or Jr/III, so two feeds' spellings meet."""
    text = unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"[^a-z0-9 ]", "", text.replace("-", " "))
    text = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", text)
    return " ".join(text.split())


def american_odds(value: Any) -> int | None:
    text = str(value if value is not None else "").strip().upper().replace("+", "")
    if text in {"EVEN", "EV"}:
        return 100
    odds = number(text)
    return int(odds) if odds is not None and abs(odds) >= 100 else None


def payout(odds: float) -> float:
    """What one unit returns, stake included."""
    return 1 + (odds / 100 if odds > 0 else 100 / -odds)


def expected_return(chance: float, odds: float) -> float:
    return chance * payout(odds) - 1


def odds_at(chance: float) -> int:
    """The American odds that break even at this chance."""
    return round(-100 * chance / (1 - chance) if chance >= 0.5 else 100 * (1 - chance) / chance)


def quote(market: dict[str, Any]) -> tuple[float, float] | None:
    """(chance of yes, half the gap between bid and ask) from a real two-sided quote."""
    bid, ask = number(market.get("yes_bid_dollars")), number(market.get("yes_ask_dollars"))
    if bid is None or ask is None or not 0 < bid < ask < 1 or ask - bid > MAX_SPREAD + 1e-9:
        return None
    return (bid + ask) / 2, (ask - bid) / 2


def traded(market: dict[str, Any]) -> float:
    return number(market.get("volume_fp")) or 0.0


def event_code(market: dict[str, Any]) -> str:
    return str(market.get("event_ticker") or "").split("-", 1)[-1]


def list_markets(get: GetJson, series: str, **params: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cursor = ""
    while True:
        page = get(f"{KALSHI}/markets", series_ticker=series, limit=1000, **params, **({"cursor": cursor} if cursor else {}))
        rows.extend(row for row in page.get("markets") or [] if isinstance(row, dict))
        cursor = page.get("cursor") or ""
        if not cursor:
            return rows


def read_games(sport: str, markets: Iterable[dict[str, Any]], now: datetime) -> dict[str, dict[str, Any]]:
    """The sport's games still to start, keyed by Kalshi's date-and-teams code."""
    pairs: dict[str, list[dict[str, Any]]] = {}
    for market in markets:
        pairs.setdefault(event_code(market), []).append(market)
    games: dict[str, dict[str, Any]] = {}
    for code, sides in pairs.items():
        end = instant(sides[0].get("occurrence_datetime") or sides[0].get("expected_expiration_time"))
        match = re.match(r"^\d\d[A-Z]{3}\d\d(?:\d{4})?([A-Z]+)$", code)
        if len(sides) != 2 or end is None or not match:
            continue
        start = end - EXPECTED_LENGTH
        if not now < start <= now + LOOKAHEAD:
            continue
        by_team = {str(side["ticker"]).rsplit("-", 1)[-1]: side for side in sides}
        away = next((team for team in by_team if match[1].startswith(team) and match[1][len(team):] in by_team), None)
        if away is None:
            continue
        home = match[1][len(away):]
        games[code] = {
            "id": f"{sport}-{code}", "sport": sport, "start": stamp(start),
            "away": {"code": away, "name": str(by_team[away].get("yes_sub_title") or away)},
            "home": {"code": home, "name": str(by_team[home].get("yes_sub_title") or home)},
            "lines": [], "players": {},
            "_sides": (by_team[away], by_team[home]),
        }
    return games


def add_game_lines(game: dict[str, Any], spreads: Iterable[dict[str, Any]], totals: Iterable[dict[str, Any]]) -> None:
    """Winner, spreads and totals. Every line's chance is the home side's, or the over's."""
    pair = game.pop("_sides")
    away, home = (quote(side) for side in pair)
    sides = [traded(side) for side in pair]
    if away and home:
        chance = home[0] / (home[0] + away[0])
        game["lines"].append({"kind": "winner", "fair": round(chance, 4), "gap": round(max(home[1], away[1]), 4), "_traded": sides[0] + sides[1]})
    for market in spreads:
        read, strike = quote(market), number(market.get("floor_strike"))
        team = re.sub(r"\d+$", "", str(market.get("ticker") or "").rsplit("-", 1)[-1])
        if not read or strike is None or team not in (game["home"]["code"], game["away"]["code"]):
            continue
        at_home = team == game["home"]["code"]
        game["lines"].append({
            "kind": "spread", "line": -strike if at_home else strike,
            "fair": round(read[0] if at_home else 1 - read[0], 4), "gap": round(read[1], 4), "t": market["ticker"], **({} if at_home else {"no": 1}),
        })
    for market in totals:
        read, strike = quote(market), number(market.get("floor_strike"))
        if read and strike is not None:
            game["lines"].append({"kind": "total", "line": strike, "fair": round(read[0], 4), "gap": round(read[1], 4), "t": market["ticker"]})
    game["lines"].sort(key=lambda row: (("winner", "spread", "total").index(row["kind"]), row.get("line") or 0))


def add_player_lines(game: dict[str, Any], stat: str, markets: Iterable[dict[str, Any]]) -> None:
    for market in markets:
        name = str(market.get("yes_sub_title") or "").split(":", 1)[0].strip()
        read, strike = quote(market), number(market.get("floor_strike"))
        if stat == "touchdowns" and strike is None:
            strike = 0.5
        if not name or not read or strike is None:
            continue
        tail = str(market["ticker"]).split("-")[2] if str(market["ticker"]).count("-") >= 2 else ""
        team = next((side["code"] for side in (game["away"], game["home"]) if tail.startswith(side["code"])), "")
        player = game["players"].setdefault(plain(name), {"name": name, "team": team, "lines": []})
        player["lines"].append({"stat": stat, "line": strike, "fair": round(read[0], 4), "gap": round(read[1], 4), "t": market["ticker"], "_traded": traded(market)})


def scoreboard_events(get: GetJson, sport: str, dates: Iterable[str]) -> list[dict[str, Any]]:
    config = SPORTS[sport]
    events: list[dict[str, Any]] = []
    for date in dates:
        try:
            payload = get(f"{ESPN_SITE}/{config['espn']}/scoreboard", dates=date.replace("-", ""), **config.get("query", {}))
        except RuntimeError as error:
            print(f"[fair-prices] {sport} scoreboard {date}: {error}")
            continue
        events.extend(event for event in payload.get("events") or [] if isinstance(event, dict))
    return events


def _competitors(event: dict[str, Any]) -> dict[str, dict[str, Any]]:
    competition = (event.get("competitions") or [{}])[0]
    return {str(row.get("homeAway")): row.get("team") or {} for row in competition.get("competitors") or []}


def _same_team(side: dict[str, Any], team: dict[str, Any]) -> bool:
    code = str(team.get("abbreviation") or "").upper()
    return code in {side["code"], TEAM_CODES.get(side["code"], side["code"])} or plain(team.get("location")) == plain(side["name"])


def match_event(game: dict[str, Any], events: Iterable[dict[str, Any]]) -> dict[str, Any] | None:
    start = instant(game["start"])
    for event in events:
        teams, begins = _competitors(event), instant(event.get("date"))
        if start is None or begins is None or abs(begins - start) > timedelta(hours=8) or not {"home", "away"} <= teams.keys():
            continue
        if _same_team(game["home"], teams["home"]) and _same_team(game["away"], teams["away"]):
            return event
    return None


def add_draftkings_game(game: dict[str, Any], event: dict[str, Any]) -> None:
    """The scoreboard's current DraftKings winner, spread and total, on the same lines."""
    competition = (event.get("competitions") or [{}])[0]
    board = next((row for row in competition.get("odds") or []
                  if isinstance(row, dict) and str((row.get("provider") or {}).get("id")) == DRAFTKINGS_ID), None)
    if not board:
        return
    price = lambda *path: _dig(board, *path, "close")  # noqa: E731
    pairs: list[tuple[str, float | None, Any, Any]] = [
        ("winner", None, price("moneyline", "home"), price("moneyline", "away")),
        ("spread", number(str((price("pointSpread", "home") or {}).get("line") or "").replace("+", "")), price("pointSpread", "home"), price("pointSpread", "away")),
        ("total", number(re.sub(r"^[a-zA-Z]", "", str((price("total", "over") or {}).get("line") or ""))), price("total", "over"), price("total", "under")),
    ]
    for kind, line, first, second in pairs:
        yes, no = american_odds((first or {}).get("odds")), american_odds((second or {}).get("odds"))
        row = next((row for row in game["lines"] if row["kind"] == kind and row.get("line") == line), None)
        if row and yes is not None and no is not None:
            row["dk"] = [yes, no]


def _dig(value: Any, *path: str) -> Any:
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def read_rosters(get: GetJson, sport: str, event: dict[str, Any]) -> dict[str, str]:
    """ESPN athlete id -> plain name for both teams."""
    names: dict[str, str] = {}
    for team in _competitors(event).values():
        try:
            payload = get(f"{ESPN_SITE}/{SPORTS[sport]['espn']}/teams/{team.get('id')}/roster")
        except RuntimeError:
            continue
        for row in payload.get("athletes") or []:
            for athlete in row.get("items") or [row] if isinstance(row, dict) else []:
                if athlete.get("id") and athlete.get("displayName"):
                    names[str(athlete["id"])] = plain(athlete["displayName"])
    return names


def read_draftkings_players(get: GetJson, sport: str, event_id: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    page = 1
    while True:
        payload = get(f"{ESPN_CORE}/{SPORTS[sport]['core']}/events/{event_id}/competitions/{event_id}/odds/{DRAFTKINGS_ID}/propBets", limit=1000, page=page)
        items.extend(row for row in payload.get("items") or [] if isinstance(row, dict))
        if page >= int(payload.get("pageCount") or 1):
            return items
        page += 1


def draftkings_player_prices(sport: str, items: Iterable[dict[str, Any]]) -> dict[tuple[str, str, float], list[int | None]]:
    """(athlete id, stat, line) -> [over, under]; a "25+" rung has no under.

    A total is listed as two rows, the over first. A ladder has to pay more the
    higher it goes, so a rung that pays more than a harder one is another
    market's price in the wrong list and is left out.
    """
    aliases = DK_STATS.get(sport, {})
    two_way: dict[tuple[str, str, float], list[int | None]] = {}
    ladders: dict[tuple[str, str], dict[float, int]] = {}
    for item in items:
        name = re.sub(r"\(incl\. overtime\)", "", str(_dig(item, "type", "name") or ""))
        stat = aliases.get(re.sub(r"[^a-z0-9]", "", name.lower()))
        athlete = re.search(r"/athletes/(\d+)", str(_dig(item, "athlete", "$ref") or ""))
        odds = american_odds(_dig(item, "odds", "american", "value"))
        target = number(_dig(item, "current", "target", "value"))
        if stat == "touchdowns":
            target = 1.0
        if not stat or not athlete or odds is None or target is None:
            continue
        if "Milestones" in name or stat == "touchdowns":
            ladders.setdefault((athlete[1], stat), {})[target - 0.5] = odds
        else:
            two_way.setdefault((athlete[1], stat, target), []).append(odds)
    prices = {key: rows for key, rows in two_way.items() if len(rows) == 2}
    for (athlete_id, stat), rungs in ladders.items():
        hardest = 0.0
        for line in sorted(rungs, reverse=True):
            chance = 1 / payout(rungs[line])
            if chance >= hardest - 0.005:
                prices.setdefault((athlete_id, stat, line), [rungs[line], None])
            hardest = max(hardest, chance)
    return prices


def add_draftkings_players(game: dict[str, Any], prices: dict[tuple[str, str, float], list[int | None]], names: dict[str, str]) -> None:
    ids = {name: athlete_id for athlete_id, name in names.items()}
    for key, player in game["players"].items():
        athlete_id = ids.get(key)
        if not athlete_id:
            continue
        player["espn"] = athlete_id
        for row in player["lines"]:
            price = prices.get((athlete_id, row["stat"], row["line"]))
            if price:
                row["dk"] = price


def add_other_books(get: GetJson, key: str, sport: str, games: Iterable[dict[str, Any]]) -> int:
    """Fliff's and Novig's game lines. Three credits a call on The Odds API."""
    payload = get(f"{ODDS_API}/{SPORTS[sport]['odds_api']}/odds", apiKey=key, bookmakers="fliff,novig", markets="h2h,spreads,totals", oddsFormat="american")
    added = 0
    for event in payload if isinstance(payload, list) else []:
        begins = instant(event.get("commence_time"))
        words = lambda value: set(plain(value).split())  # noqa: E731
        game = next((row for row in games if begins and abs(instant(row["start"]) - begins) < timedelta(hours=8)
                     and all(set(plain(re.sub(r" [A-Z]$", "", row[side]["name"])).split()) <= words(event.get(f"{side}_team")) for side in ("home", "away"))), None)
        if not game:
            continue
        for book in event.get("bookmakers") or []:
            for market in book.get("markets") or []:
                kind = {"h2h": "winner", "spreads": "spread", "totals": "total"}.get(market.get("key"))
                sides = {("yes" if row.get("name") in (event.get("home_team"), "Over") else "no"): row for row in market.get("outcomes") or []}
                if not kind or set(sides) != {"yes", "no"}:
                    continue
                line = number(sides["yes"].get("point")) if kind != "winner" else None
                row = next((row for row in game["lines"] if row["kind"] == kind and row.get("line") == line), None)
                pair = [american_odds(sides[side].get("price")) for side in ("yes", "no")]
                if row and None not in pair:
                    row.setdefault("books", {})[str(book.get("title") or book.get("key"))] = pair
                    added += 1
    return added


def each_line(game: dict[str, Any]) -> Iterable[tuple[dict[str, Any] | None, dict[str, Any]]]:
    for row in game["lines"]:
        yield None, row
    for player in game["players"].values() if isinstance(game["players"], dict) else game["players"]:
        for row in player["lines"]:
            yield player, row


def side_title(game: dict[str, Any], player: dict[str, Any] | None, row: dict[str, Any], yes: bool) -> str:
    if player:
        if row["stat"] == "touchdowns":
            return f"{player['name']} {'to score a touchdown' if yes else 'not to score a touchdown'}"
        return f"{player['name']} {'over' if yes else 'under'} {row['line']:g} {row['stat']}"
    if row["kind"] == "total":
        return f"{'Over' if yes else 'Under'} {row['line']:g} points" if game["sport"] != "NHL" else f"{'Over' if yes else 'Under'} {row['line']:g} goals"
    team = game["home" if yes else "away"]["name"]
    if row["kind"] == "winner":
        return f"{team} to win"
    line = row["line"] if yes else -row["line"]
    return f"{team} {line:+g}"


def good_prices(game: dict[str, Any]) -> list[dict[str, Any]]:
    """Sides a book pays more than fair on, even at the worse end of the exchange's quote."""
    found = []
    for player, row in each_line(game):
        for book, pair in [("DraftKings", row.get("dk")), *(row.get("books") or {}).items()]:
            for yes, odds in zip((True, False), pair or []):
                if odds is None or odds > LONGEST_GOOD:
                    continue
                chance = row["fair"] if yes else 1 - row["fair"]
                value = expected_return(chance, odds)
                if GOOD_RETURN <= value <= MISMATCH_RETURN and expected_return(chance - row["gap"], odds) > 0:
                    found.append({
                        "key": f"{game['id']}|{row.get('t') or row['kind']}|{'yes' if yes else 'no'}|{book}", "sport": game["sport"], "start": game["start"],
                        "game": f"{game['away']['name']} at {game['home']['name']}", "pick": side_title(game, player, row, yes),
                        "book": book, "odds": odds, "fair": round(chance, 4), "value": round(value, 4),
                    })
    return found


def update_good(ledger: list[dict[str, Any]], games: Iterable[dict[str, Any]], now: datetime) -> None:
    """Log each good price the first time it is seen; until the game starts, keep its latest fair chance."""
    known = {row["key"]: row for row in ledger}
    for game in games:
        fair = {}
        for _, row in each_line(game):
            base = f"{game['id']}|{row.get('t') or row['kind']}|"
            fair[f"{base}yes"], fair[f"{base}no"] = row["fair"], 1 - row["fair"]
        for found in good_prices(game):
            if found["key"] not in known:
                row = {**found, "seen": stamp(now), "last_fair": found["fair"]}
                ledger.append(row)
                known[found["key"]] = row
        for key, row in known.items():
            latest = fair.get(key.rsplit("|", 1)[0])
            if latest is not None and "result" not in row:
                row["last_fair"] = round(latest, 4)


def mismatched(chance: float, odds: float) -> bool:
    """Prices this far apart are two feeds describing different lines."""
    return expected_return(chance, odds) >= MISMATCH_RETURN or abs(1 / payout(odds) - chance) > 0.12


def alt_lines(games: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The best-priced overs in the range: one a player and two a game at most, the ones DraftKings overcharges least for first."""
    found = []
    for game in games:
        for player, row in each_line(game):
            odds = (row.get("dk") or [None])[0]
            if not player or row["stat"] not in ALT_STATS or odds is None or not ALT_ODDS[0] <= odds <= ALT_ODDS[1]:
                continue
            if mismatched(row["fair"], odds) or expected_return(row["fair"], odds) < ALT_COST:
                continue
            found.append({
                "sport": game["sport"], "event": game["id"], "t": row["t"], "start": game["start"],
                "game": f"{game['away']['name']} at {game['home']['name']}", "player": player["name"], "espn": player.get("espn"),
                "stat": row["stat"], "line": row["line"], "book": "DraftKings", "odds": odds, "fair": row["fair"],
                "value": round(expected_return(row["fair"], odds), 4),
            })
    found.sort(key=lambda row: (-row["value"], -row["fair"], row["t"]))
    picked: list[dict[str, Any]] = []
    for row in found:
        # Three lines from one game win and lose together, and no night in the test had three.
        if row["player"] not in {item["player"] for item in picked} and sum(item["event"] == row["event"] for item in picked) < ALT_GAME_LIMIT:
            picked.append(row)
    return picked[:ALT_COUNT]


def central_day(moment: datetime) -> str:
    return moment.astimezone(CHICAGO).date().isoformat()


def todays(games: Iterable[dict[str, Any]], now: datetime, sport: str = "") -> list[dict[str, Any]]:
    return [game for game in games if sport in ("", game["sport"]) and central_day(instant(game["start"])) == central_day(now)]


def playable(games: Iterable[dict[str, Any]], now: datetime) -> list[dict[str, Any]]:
    """Games still to start whose prices were read in this run."""
    return [game for game in games if instant(game["start"]) > now and "at" not in game]


def post_alts(ledger: list[dict[str, Any]], games: Iterable[dict[str, Any]], now: datetime) -> int:
    """Post the day's lines once, from about an hour and a half before its first NBA game."""
    slate, today = todays(games, now, "NBA"), central_day(now)
    if not slate or now < min(instant(game["start"]) for game in slate) - ALT_LEAD or any(row["date"] == today for row in ledger):
        return 0
    rows = alt_lines(playable(slate, now))
    ledger.extend({"date": today, "posted": stamp(now), **row} for row in rows)
    return len(rows)


def simulator_reads(get: GetJson) -> dict[str, dict[str, Any]]:
    """Simulator's latest cover chance for each NBA game, by ESPN's game id."""
    try:
        payload = get(SIMULATOR_READS)
    except RuntimeError as error:
        print(f"[fair-prices] Simulator's forecasts: {error}")
        return {}
    rows = payload.get("rows") if isinstance(payload, dict) else None
    return {str(row["event_id"]): row for row in rows or []
            if isinstance(row, dict) and row.get("event_id") and instant(row.get("at")) and number(row.get("line")) is not None and 0 < (number(row.get("home")) or 0) < 1}


def simulator_sides(get: GetJson, now: datetime) -> dict[str, bool]:
    """The side of each game Simulator has posted today, by ESPN's game id. True is the home side."""
    try:
        payload = get(SIMULATOR_PICKS)
    except RuntimeError as error:
        print(f"[fair-prices] Simulator's picks: {error}")
        return {}
    sides = {}
    for row in (payload.get("picks") if isinstance(payload, dict) else None) or []:
        side = _dig(row, "settle", "side") if isinstance(row, dict) and row.get("date") == central_day(now) else None
        if side in ("home", "away") and _dig(row, "settle", "kind") == "spread":
            sides[str(row.get("eventId"))] = side == "home"
    return sides


def model_sides(get: GetJson, games: Iterable[dict[str, Any]], now: datetime) -> dict[str, bool]:
    """The side of each game PickLedger's own models have as a bet or a lean today, by the exchange's game id."""
    try:
        payload = get(MODEL_PICKS)
    except RuntimeError as error:
        print(f"[fair-prices] PickLedger's own picks: {error}")
        return {}
    models = payload.get("models") if isinstance(payload, dict) else None
    picks = [pick for model in (models or {}).values() if isinstance(model, dict) for pick in model.get("picks") or []
             if isinstance(pick, dict) and pick.get("date") == central_day(now) and pick.get("decision") in ("BET", "LEAN")
             and pick.get("market") in ("h2h", "spread") and pick.get("team") in (pick.get("home_team"), pick.get("away_team"))]
    picks.sort(key=lambda pick: pick["decision"])

    def named(side: dict[str, Any], label: Any) -> bool:
        words = f" {plain(label)} "
        return plain(label) == plain(side.get("code")) or bool(plain(side["name"])) and f" {plain(side['name'])} " in words

    sides: dict[str, bool] = {}
    for game in games:
        for pick in picks:
            ids = {str(pick.get(key)) for key in ("espn_event_id", "event_id", "game_id") if pick.get(key)}
            if str(game.get("event")) in ids or (
                pick.get("sport") == game["sport"] and named(game["home"], pick["home_team"]) and named(game["away"], pick["away_team"])
            ):
                sides.setdefault(game["id"], pick["team"] == pick["home_team"])
    return sides


def surest(read: dict[str, Any]) -> float:
    return max(read["home"], 1 - read["home"])


def spread_line(game: dict[str, Any], read: dict[str, Any], now: datetime) -> dict[str, Any] | None:
    """Simulator's side of one game at the alternate spread nearest the middle of the price range."""
    if not timedelta(0) <= now - instant(read["at"]) <= READ_AGE:
        return None
    spreads = [row for row in game["lines"] if row["kind"] == "spread"]
    current = next((row["line"] for row in spreads if row.get("dk")), None)
    # A spread that has moved since the forecast has news in it that the forecast doesn't.
    if current is None or abs(current - read["line"]) > 1:
        return None
    home = read["home"] > 0.5
    found = []
    for row in spreads:
        chance = row["fair"] if home else 1 - row["fair"]
        ask = chance + row["gap"]
        cost = ask + KALSHI_FEE * ask * (1 - ask)
        if SPREAD_COST[0] <= cost <= SPREAD_COST[1]:
            found.append((abs(cost - sum(SPREAD_COST) / 2), cost, chance, row))
    if not found:
        return None
    _, cost, chance, row = min(found, key=lambda item: item[0])
    side = game["home" if home else "away"]
    return {
        "sport": game["sport"], "event": game["id"], "t": row["t"], "yes": home, "start": game["start"],
        "game": f"{game['away']['name']} at {game['home']['name']}", "team": side["name"], "line": row["line"] if home else -row["line"],
        "book": "Kalshi", "odds": odds_at(cost), "fair": round(chance, 4), "limit": -5 * (-odds_at(min(SPREAD_COST[1], chance + SPREAD_ROOM)) // 5),
        "sure": round(surest(read), 4),
    }


def spread_lines(
    games: Iterable[dict[str, Any]], reads: dict[str, dict[str, Any]], now: datetime, posted: dict[str, bool] | None = None,
) -> list[dict[str, Any]]:
    """The day's alternate spreads: every game Simulator is sure enough of, or else its surest.

    A game where it has since changed its mind about a side it posted is left out.
    """
    today = [read for read in reads.values() if read.get("tip") and instant(read["tip"]) and central_day(instant(read["tip"])) == central_day(now)]
    bar = min(SURE_CHANCE, max((surest(read) for read in today), default=1.0))
    found = []
    for game in playable(todays(games, now, "NBA"), now):
        read = reads.get(str(game.get("event")))
        row = spread_line(game, read, now) if read and surest(read) >= bar else None
        if row and (posted or {}).get(str(game.get("event")), row["yes"]) == row["yes"]:
            found.append(row)
    return sorted(found, key=lambda row: (-row["sure"], row["event"]))


def post_spreads(ledger: list[dict[str, Any]], rows: Iterable[dict[str, Any]], now: datetime) -> int:
    """Lock each game's spread once, about an hour before it starts."""
    known = {row["event"] for row in ledger}
    due = [row for row in rows if row["event"] not in known and instant(row["start"]) - now <= SPREAD_LEAD]
    ledger.extend({"date": central_day(now), "posted": stamp(now), **row} for row in due)
    return len(due)


def free_bet(
    games: Iterable[dict[str, Any]], taken: dict[str, bool] | None = None, overs: Iterable[tuple[str, str]] = (),
) -> dict[str, Any] | None:
    """The most traded long shot at an ordinary DraftKings price: a winner or an everyday player stat, so most books have it.

    Never the other side of a game in `taken`, or the under on a player line in `overs`.
    """
    found, overs = [], set(overs)
    for game in games:
        for player, row in each_line(game):
            if row["stat"] not in ALT_STATS if player else row["kind"] != "winner":
                continue
            for yes, odds in zip((True, False), row.get("dk") or []):
                if (not yes and (plain(player["name"]), row["stat"]) in overs) if player else (taken or {}).get(game["id"], yes) != yes:
                    continue
                chance = row["fair"] if yes else 1 - row["fair"]
                if odds is not None and FREE_ODDS[0] <= odds <= FREE_ODDS[1] and FREE_VALUE[0] <= expected_return(chance, odds) <= FREE_VALUE[1]:
                    found.append((row.get("_traded", 0.0), game, player, row, yes, odds, chance))
    if not found:
        return None
    _, game, player, row, yes, odds, chance = max(found, key=lambda item: item[0])
    title = f"{player['name']} {math.ceil(row['line'])}+ {row['stat']}" if player and yes and row["line"] % 1 else side_title(game, player, row, yes)
    return {
        "sport": game["sport"], "event": game["id"], "t": row.get("t") or row["kind"], "yes": yes, "start": game["start"],
        "game": f"{game['away']['name']} at {game['home']['name']}", "title": title, "free": True,
        **({"player": player["name"], "espn": player.get("espn")} if player else {"team": game["home" if yes else "away"]["name"]}),
        "book": "DraftKings", "odds": odds, "fair": round(chance, 4),
    }


def free_is_due(ledger: list[dict[str, Any]], games: Iterable[dict[str, Any]], now: datetime) -> bool:
    """One a day, posted with the day's NBA lines, or before the first game of a day without the NBA."""
    slate = todays(games, now, "NBA") or todays(games, now)
    return bool(slate) and now >= min(instant(game["start"]) for game in slate) - ALT_LEAD and all(row["date"] != central_day(now) for row in ledger)


def post_free(
    ledger: list[dict[str, Any]], games: Iterable[dict[str, Any]], now: datetime,
    taken: dict[str, bool] | None = None, overs: Iterable[tuple[str, str]] = (),
) -> int:
    today = central_day(now)
    if not free_is_due(ledger, games, now):
        return 0
    row = free_bet(playable(todays(games, now), now), taken, overs)
    if row:
        ledger.append({"date": today, "posted": stamp(now), **row})
    return int(row is not None)


def band_of(chance: float) -> int | None:
    """Index of the band a favorite's chance falls in, or None past the last edge."""
    if not BANDS[0] <= chance < BANDS[-1]:
        return None
    return max(index for index, edge in enumerate(BANDS[:-1]) if chance >= edge)


def add_to_record(record: dict[str, Any], group: str, chance: float, happened: bool) -> None:
    """Count one settled line from its favorite's side."""
    if chance < 0.5:
        chance, happened = 1 - chance, not happened
    band = band_of(round(chance, 4))
    if band is None:
        return
    rows = record.setdefault("groups", {}).setdefault(group, [[0, 0.0, 0] for _ in BANDS[:-1]])
    rows[band][0] += 1
    rows[band][1] = round(rows[band][1] + chance, 4)
    rows[band][2] += int(happened)


def settle(
    game: dict[str, Any], results: dict[str, bool], winner: bool | None, record: dict[str, Any],
    ledger: list[dict[str, Any]], posted: Iterable[dict[str, Any]] = (),
) -> bool:
    """Read a finished game's lines into the record. False while most results are missing."""
    rows = list(each_line(game))
    outcome: dict[str, bool] = {}
    for _, row in rows:
        happened = winner if row.get("kind") == "winner" else results.get(row.get("t", ""))
        if happened is not None:
            outcome[row.get("t") or row["kind"]] = happened != bool(row.get("no"))
    if not rows or len(outcome) < 0.6 * len(rows):
        return False
    for player, row in rows:
        happened = outcome.get(row.get("t") or row["kind"])
        if happened is not None:
            add_to_record(record, f"{game['sport']} {'players' if player else 'games'}", row["fair"], happened)
    for row in ledger:
        identity, line, side, _ = row["key"].split("|")
        if identity == game["id"] and "result" not in row:
            happened = outcome.get(line)
            if happened is None:
                row["result"], row["units"] = "void", 0.0
            else:
                won = happened == (side == "yes")
                row["result"], row["units"] = ("win", round(payout(row["odds"]) - 1, 4)) if won else ("loss", -1.0)
    for row in posted:
        if row["event"] == game["id"] and "result" not in row:
            happened = outcome.get(row["t"])
            if happened is None:
                row["result"], row["units"] = "void", 0.0
            elif happened == row.get("yes", True):
                row["result"], row["units"] = "win", round(payout(row["odds"]) - 1, 4)
            else:
                # A lost free bet costs nothing.
                row["result"], row["units"] = "loss", 0.0 if row.get("free") else -1.0
    day = central_day(instant(game["start"]))
    record["from"] = min(record.get("from") or day, day)
    record["through"] = max(record.get("through") or day, day)
    return True


def settled_results(get: GetJson, games: list[dict[str, Any]]) -> tuple[dict[str, bool], dict[str, bool]]:
    """Kalshi's results for these games: by market ticker, and the home side's win by game id."""
    results: dict[str, bool] = {}
    home_won: dict[str, bool] = {}
    for sport in sorted({game["sport"] for game in games}):
        mine = [game for game in games if game["sport"] == sport]
        since = int(min(instant(game["start"]) for game in mine).timestamp())
        config = SPORTS[sport]
        for series in (config["game"], config["spread"], config["total"], *config["players"]):
            try:
                markets = list_markets(get, series, status="settled", min_close_ts=since)
            except RuntimeError as error:
                print(f"[fair-prices] results for {series}: {error}")
                continue
            for market in markets:
                if market.get("result") in {"yes", "no"}:
                    results[str(market["ticker"])] = market["result"] == "yes"
        for game in mine:
            code = game["id"].split("-", 1)[1]
            won = results.get(f"{config['game']}-{code}-{game['home']['code']}")
            if won is not None:
                home_won[game["id"]] = won
    return results, home_won


def collect(get: GetJson, now: datetime, sports: Iterable[str] = SPORTS, odds_key: str = "", missed: set[str] | None = None) -> list[dict[str, Any]]:
    """Every upcoming game's lines. A sport Kalshi didn't answer for is added to ``missed``."""
    collected: list[dict[str, Any]] = []
    for sport in sports:
        config = SPORTS[sport]
        try:
            games = read_games(sport, list_markets(get, config["game"], status="open"), now)
            if not games:
                continue
            grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
            for series in (config["spread"], config["total"], *config["players"]):
                for market in list_markets(get, series, status="open"):
                    grouped.setdefault(event_code(market), {}).setdefault(series, []).append(market)
        except RuntimeError as error:
            print(f"[fair-prices] {sport}: {error}")
            if missed is not None:
                missed.add(sport)
            continue
        dates = sorted({instant(game["start"]).astimezone(ZoneInfo("America/New_York")).date().isoformat() for game in games.values()})
        events = scoreboard_events(get, sport, dates)
        for code, game in games.items():
            mine = grouped.get(code, {})
            add_game_lines(game, mine.get(config["spread"], []), mine.get(config["total"], []))
            for series, stat in config["players"].items():
                add_player_lines(game, stat, mine.get(series, []))
            event = match_event(game, events)
            if event:
                game["event"], game["start"] = str(event.get("id")), stamp(instant(event.get("date")))
                for side, team in _competitors(event).items():
                    game[side]["name"] = str((team.get("location") if sport in {"CFB", "NCAAM"} else team.get("name")) or game[side]["name"])
                add_draftkings_game(game, event)
                if game["players"] and sport in DK_STATS:
                    try:
                        # The feed lists NFL players without odds some weeks.
                        prices = draftkings_player_prices(sport, read_draftkings_players(get, sport, game["event"]))
                        if prices:
                            add_draftkings_players(game, prices, read_rosters(get, sport, event))
                    except RuntimeError as error:
                        print(f"[fair-prices] {game['id']} player prices: {error}")
        ready = [game for game in games.values() if game["lines"] or game["players"]]
        if odds_key and ready:
            try:
                print(f"[fair-prices] {sport}: {add_other_books(get, odds_key, sport, ready)} Fliff and Novig prices")
            except RuntimeError as error:
                print(f"[fair-prices] {sport} other books: {error}")
        collected.extend(ready)
    for game in collected:
        for player in game["players"].values():
            player["lines"].sort(key=lambda row: (row["stat"], row["line"]))
        game["players"] = sorted(game["players"].values(), key=lambda player: (-max(row["line"] for row in player["lines"]), player["name"]))
    return sorted(collected, key=lambda game: (game["start"], game["id"]))


def merge(previous: Iterable[dict[str, Any]], fresh: list[dict[str, Any]], now: datetime, missed: Iterable[str] = (), read_at: str = "") -> list[dict[str, Any]]:
    """Fresh prices for games still to start; a started game keeps the last price it had.

    A missed sport keeps its upcoming games too, stamped with when they were last read.
    """
    current = {game["id"]: game for game in fresh if instant(game["start"]) > now}
    for game in previous:
        if game["id"] in current:
            # The other books are read once a day; carry them to the later runs.
            kept = {(row["kind"], row.get("line")): row["books"] for row in game["lines"] if row.get("books")}
            for row in current[game["id"]]["lines"]:
                if (row["kind"], row.get("line")) in kept:
                    row.setdefault("books", kept[(row["kind"], row.get("line"))])
        elif instant(game["start"]) <= now < instant(game["start"]) + GIVE_UP_AFTER:
            current[game["id"]] = game
        elif instant(game["start"]) > now and game["sport"] in missed:
            current[game["id"]] = {"at": read_at, **game}
    return sorted(current.values(), key=lambda game: (game["start"], game["id"]))


def read_json(path: Path, fallback: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return fallback


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8")


def run(get: GetJson, now: datetime, out: Path = OUT_DIR, odds_key: str = "") -> dict[str, int]:
    latest = read_json(out / "latest.json", {})
    record = read_json(out / "record.json", {})
    ledger = read_json(out / "good.json", [])
    nightly = {name: read_json(out / f"{name}.json", []) for name in ("alts", "spreads", "free")}
    # The free plan covers one read a day.
    today = central_day(now)
    use_key = odds_key if odds_key and latest.get("other_books") != today and now.astimezone(CHICAGO).hour >= 16 else ""
    missed: set[str] = set()
    fresh = collect(get, now, odds_key=use_key, missed=missed)
    games = merge(latest.get("games") or [], fresh, now, missed, latest.get("captured_at") or "")
    update_good(ledger, playable(games, now), now)
    post_alts(nightly["alts"], games, now)
    simulator = simulator_sides(get, now)
    spreads = spread_lines(games, simulator_reads(get), now, simulator) if todays(playable(games, now), now, "NBA") else []
    post_spreads(nightly["spreads"], spreads, now)
    if free_is_due(nightly["free"], games, now):
        # The strongest list's side of a game stands: the alternate spreads, then Simulator, then the models.
        taken = {**model_sides(get, games, now), **{game["id"]: simulator[str(game["event"])] for game in games if str(game.get("event")) in simulator}}
        taken.update({row["event"]: row["yes"] for row in [*spreads, *(row for row in nightly["spreads"] if row["date"] == today)]})
        overs = [(plain(row["player"]), row["stat"]) for row in nightly["alts"] if row["date"] == today]
        post_free(nightly["free"], games, now, taken, overs)
    locked = {row["event"] for row in nightly["spreads"]}
    waiting = [game for game in games if instant(game["start"]) + SETTLE_AFTER < now]
    done: set[str] = set()
    if waiting:
        results, home_won = settled_results(get, waiting)
        posted = [row for rows in nightly.values() for row in rows]
        done = {game["id"] for game in waiting if settle(game, results, home_won.get(game["id"]), record, ledger, posted)}
    games = [game for game in games if game["id"] not in done]
    for game in games:
        for _, row in each_line(game):
            row.pop("_traded", None)
    write_json(out / "latest.json", {
        "captured_at": stamp(now), "source": "Kalshi", "other_books": today if use_key else latest.get("other_books"),
        "spreads": [row for row in spreads if row["event"] not in locked], "games": games,
    })
    if done:
        write_json(out / "record.json", record)
    write_json(out / "good.json", ledger)
    for name, rows in nightly.items():
        write_json(out / f"{name}.json", rows)
    return {
        "games": len(games), "lines": sum(1 for game in games for _ in each_line(game)), "settled": len(done), "good": len(ledger),
        **{name: len(rows) for name, rows in nightly.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    summary = run(Client().get, datetime.now(timezone.utc), args.out, os.environ.get("ODDS_API_KEY", "").strip())
    print("[fair-prices]", json.dumps(summary))
    return 0 if summary["games"] or summary["settled"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
