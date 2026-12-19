from __future__ import annotations

import pytest

from scripts import market_odds
from scripts.merge_model_cache_payload import _preserve_pick_metadata


DATE = "2026-07-11"


def scoreboard_event(
    *,
    event_id: str = "401",
    state: str = "pre",
    home: str = "Pittsburgh Pirates",
    away: str = "Milwaukee Brewers",
    home_id: str = "23",
    away_id: str = "8",
    home_abbr: str | None = None,
    away_abbr: str | None = None,
    home_ml: str = "+109",
    away_ml: str = "-132",
    draw_ml: str | None = None,
    total_line: float = 9.0,
    over: str = "-107",
    under: str = "-112",
    spread: float = 1.5,
    spread_home: str = "-136",
    spread_away: str = "+113",
) -> dict:
    moneyline = {
        "home": {"close": {"odds": home_ml}},
        "away": {"close": {"odds": away_ml}},
    }
    if draw_ml is not None:
        moneyline["draw"] = {"close": {"odds": draw_ml}}
    return {
        "id": event_id,
        "date": f"{DATE}T20:05Z",
        "status": {"type": {"state": state}},
        "competitions": [
            {
                "competitors": [
                    {
                        "homeAway": "home",
                        "team": {
                            "id": home_id,
                            "displayName": home,
                            "abbreviation": home_abbr or home[:3].upper(),
                        },
                    },
                    {
                        "homeAway": "away",
                        "team": {
                            "id": away_id,
                            "displayName": away,
                            "abbreviation": away_abbr or away[:3].upper(),
                        },
                    },
                ],
                "odds": [
                    {
                        "provider": {"displayName": "DraftKings"},
                        "overUnder": total_line,
                        "spread": spread,
                        "moneyline": moneyline,
                        "total": {
                            "over": {"close": {"odds": over}},
                            "under": {"close": {"odds": under}},
                        },
                        "pointSpread": {
                            "home": {"close": {"odds": spread_home}},
                            "away": {"close": {"odds": spread_away}},
                        },
                    }
                ],
            }
        ],
    }


def make_fetch(events: list[dict], prop_items: list[dict] | None = None):
    def fetch(url: str, params: dict) -> dict:
        if "propBets" in url:
            return {"items": prop_items or []}
        return {"events": events}

    return fetch


def build_book(events: list[dict], prop_items: list[dict] | None = None, sport: str = "MLB"):
    from datetime import datetime, timezone

    # Fixtures are dated 2026-07-11; the capture clock must sit before kickoff
    # because the wall clock, not ESPN's state flag, decides what is pregame.
    return market_odds.fetch_market_odds_for_date(
        DATE, [sport], make_fetch(events, prop_items), now=datetime(2026, 7, 11, 12, 0, tzinfo=timezone.utc)
    )


def payload_with(bucket_key: str, picks: list[dict]) -> dict:
    return {"date": DATE, "models": {bucket_key: {"ok": True, "picks": picks}}}


def test_scoreboard_parse_skips_live_games_and_prefers_close_prices():
    book = build_book([
        scoreboard_event(event_id="live", state="in"),
        scoreboard_event(event_id="pre1"),
    ])
    games = book["MLB"]
    assert [game["eventId"] for game in games] == ["pre1"]
    markets = games[0]["markets"]
    assert markets["moneyline"] == {"home": 109, "away": -132, "draw": None}
    assert markets["total"] == {"line": 9.0, "over": -107, "under": -112}
    assert markets["spread"] == {"homeLine": 1.5, "home": -136, "away": 113}


def test_replace_assumed_price_clears_pending_price_without_rewriting_decision():
    pick = {
        "odds": None,
        "decision": "BET",
        "units": 0.89,
        "decision_basis": "model_conviction_pending_price",
        "pricing_type": "unpriced",
        "market_priced": False,
    }
    market_odds._replace_assumed_price(pick, -337, "espn_scoreboard:DraftKings")
    assert pick["odds"] == -337
    assert pick["market_priced"] is True
    assert pick["assumed_odds_replaced"] is True
    assert pick["decision"] == "BET"
    assert pick["units"] == 0.89
    assert pick["decision_basis"] == "model_conviction"


def test_reversed_matchup_still_prices_the_correct_side():
    book = build_book([scoreboard_event()])
    payload = payload_with(
        "sportsgambler_mlb",
        [
            {
                "date": DATE,
                "sport": "MLB",
                "pick": "Milwaukee Brewers to Win (Pittsburgh Pirates vs Milwaukee Brewers)",
                # The feed lists the matchup reversed relative to reality.
                "away_team": "Pittsburgh Pirates",
                "home_team": "Milwaukee Brewers",
                "odds": 102,
                "decision": "BET",
            }
        ],
    )
    summary = market_odds.apply_market_odds_to_payload(payload, book)
    pick = payload["models"]["sportsgambler_mlb"]["picks"][0]
    assert summary["attached"] == 1
    assert pick["selected_odds"] == -132  # Milwaukee is the real away side
    assert pick["opposite_odds"] == 109
    assert pick["odds"] == 102  # scraped executable price is never replaced
    assert "assumed_odds_replaced" not in pick
    assert pick["market_odds_provider"] == "espn_scoreboard:DraftKings"


def test_cfb_prefers_stable_event_id_over_ambiguous_team_names_and_uses_large_limit():
    captured: list[dict] = []
    events = [
        scoreboard_event(event_id="wrong", home="Miami Hurricanes", away="Ohio Bobcats"),
        scoreboard_event(event_id="right", home="Miami Hurricanes", away="Miami RedHawks"),
    ]

    def fetch(_url: str, params: dict) -> dict:
        captured.append(dict(params))
        return {"events": events}

    from datetime import datetime, timezone

    book = market_odds.fetch_market_odds_for_date(
        DATE, ["CFB"], fetch, now=datetime(2026, 7, 11, 12, 0, tzinfo=timezone.utc)
    )
    payload = payload_with(
        "cfb",
        [{
            "date": DATE,
            "sport": "CFB",
            "espn_event_id": "right",
            "away_team": "Miami",
            "home_team": "Miami",
            "team": "Miami RedHawks",
            "pick": "Miami RedHawks ML",
            "odds": -110,
            "pricing_type": "assumed",
            "decision": "LEAN",
        }],
    )
    summary = market_odds.apply_market_odds_to_payload(payload, book)
    assert captured == [{"dates": DATE.replace("-", ""), "limit": 1000, "groups": 80}]
    assert summary["attached"] == 1
    assert payload["models"]["cfb"]["picks"][0]["market_odds_provider"] == "espn_scoreboard:DraftKings"


def test_totals_require_an_exact_line_match():
    book = build_book([scoreboard_event(total_line=9.0)])
    payload = payload_with(
        "scores24_mlb",
        [
            {
                "date": DATE,
                "sport": "MLB",
                "pick": "Over 8.5 (Milwaukee Brewers @ Pittsburgh Pirates)",
                "away_team": "Milwaukee Brewers",
                "home_team": "Pittsburgh Pirates",
                "line": 8.5,
                "odds": -110,
                "decision": "BET",
            }
        ],
    )
    summary = market_odds.apply_market_odds_to_payload(payload, book)
    assert summary["attached"] == 0
    assert "market_over_odds" not in payload["models"]["scores24_mlb"]["picks"][0]


def test_assumed_model_price_is_replaced_even_when_market_priced_flag_lies():
    book = build_book([scoreboard_event()])
    payload = payload_with(
        "mlb_new",
        [
            {
                "date": DATE,
                "sport": "MLB",
                "pick": "Over 9.0 (Milwaukee Brewers vs Pittsburgh Pirates)",
                "away_team": "Milwaukee Brewers",
                "home_team": "Pittsburgh Pirates",
                "line": 9.0,
                "odds": -110,
                "assumed_odds": -110,
                "market_priced": True,
                "pricing_type": "user_assumed",
                "decision": "BET",
            }
        ],
    )
    summary = market_odds.apply_market_odds_to_payload(payload, book)
    pick = payload["models"]["mlb_new"]["picks"][0]
    assert summary["replacedAssumed"] == 1
    assert pick["odds"] == -107
    assert pick["model_assumed_odds"] == -110
    assert pick["assumed_odds_replaced"] is True
    assert pick["pricing_type"] == "market"
    assert "assumed_odds" not in pick
    assert pick["market_over_odds"] == -107
    assert pick["market_under_odds"] == -112


def test_three_way_market_publishes_exact_no_vig_instead_of_two_way_pair():
    book = build_book(
        [
            scoreboard_event(
                home="Norway",
                away="England",
                home_ml="+280",
                away_ml="-105",
                draw_ml="+265",
            )
        ],
        sport="FIFA WC",
    )
    payload = payload_with(
        "fifa_world_cup",
        [
            {
                "date": DATE,
                "sport": "FIFA WC",
                "pick": "England ML (England @ Norway)",
                "away_team": "England",
                "home_team": "Norway",
                "team": "England",
                "odds": -110,
                "assumed_odds": -110,
                "decision": "BET",
            }
        ],
    )
    market_odds.apply_market_odds_to_payload(payload, book)
    pick = payload["models"]["fifa_world_cup"]["picks"][0]
    assert pick["market_draw_odds"] == 265
    assert "selected_odds" not in pick
    implied = {
        "home": market_odds._implied(280),
        "away": market_odds._implied(-105),
        "draw": market_odds._implied(265),
    }
    expected = implied["away"] / sum(implied.values())
    assert pick["market_no_vig_selected_probability"] == pytest.approx(expected, abs=1e-6)
    assert pick["odds"] == -105  # replaced with the real observed price


def f5_prop_items() -> list[dict]:
    def item(type_name: str, price: str, team_id: str | None = None, line: float | None = None,
             selection: str | None = None) -> dict:
        odds: dict = {"american": {"value": price}}
        if line is not None:
            odds["total"] = {"value": str(line)}
        row = {"type": {"name": type_name}, "odds": odds}
        if selection is not None:
            row["selection"] = selection
        if team_id:
            row["team"] = {"$ref": f"http://example/teams/{team_id}?lang=en"}
        return row

    return [
        item("1st 5 Innings Moneyline", "-140", team_id="8"),
        item("1st 5 Innings Moneyline", "+110", team_id="23"),
        item("1st 5 Innings Run Line", "-115", team_id="8", line=-0.5),
        item("1st 5 Innings Run Line", "-105", team_id="23", line=0.5),
        item("1st 5 Innings Total Runs", "-145", line=4.5, selection="Over"),
        item("1st 5 Innings Total Runs", "+114", line=4.5, selection="Under"),
    ]


def test_first_five_markets_price_moneyline_and_labeled_total_pairs():
    book = build_book([scoreboard_event()], f5_prop_items())
    payload = payload_with(
        "mlb_first_five",
        [
            {
                "date": DATE,
                "sport": "MLB",
                "pick": "Milwaukee Brewers F5 ML",
                "line_source": "whole_game_moneyline_proxy",
                "away_team": "Milwaukee Brewers",
                "home_team": "Pittsburgh Pirates",
                "team": "Milwaukee Brewers",
                "odds": -110,
                "assumed_odds": -110,
                "decision": "BET",
            },
            {
                "date": DATE,
                "sport": "MLB",
                "pick": "Over 4.5 F5 (Milwaukee Brewers @ Pittsburgh Pirates)",
                "away_team": "Milwaukee Brewers",
                "home_team": "Pittsburgh Pirates",
                "line": 4.5,
                "direction": "Over",
                "odds": -130,
                "assumed_odds": -130,
                "decision": "BET",
            },
        ],
    )
    summary = market_odds.apply_market_odds_to_payload(payload, book)
    ml_pick, total_pick = payload["models"]["mlb_first_five"]["picks"]
    assert summary["replacedAssumed"] == 2
    assert ml_pick["line_source"] == "posted_f5_moneyline"
    assert ml_pick["odds"] == -140  # away team id 8 in the fixture
    assert ml_pick["selected_odds"] == -140
    assert ml_pick["opposite_odds"] == 110
    assert total_pick["odds"] == -145
    assert total_pick["market_over_odds"] == -145
    assert total_pick["market_under_odds"] == 114


def team_total_prop_items() -> list[dict]:
    def item(price: str, team_id: str, line: float, selection: str) -> dict:
        return {
            "type": {"name": "Team Total Runs"},
            "odds": {"american": {"value": price}, "total": {"value": str(line)}},
            "selection": selection,
            "team": {"$ref": f"http://example/teams/{team_id}?lang=en"},
        }

    return [
        item("-135", "23", 3.5, "Over"),
        item("+105", "23", 3.5, "Under"),
        item("-115", "8", 4.5, "Over"),
        item("-105", "8", 4.5, "Under"),
    ]


def test_mlb_prop_totals_use_labels_when_feed_order_reverses():
    game = {"homeTeamId": "23", "awayTeamId": "8", "markets": {}}
    items = list(reversed([*f5_prop_items()[-2:], *team_total_prop_items()]))

    market_odds._parse_f5_prop_items(game, items)

    assert game["markets"]["f5_totals"][4.5] == {"under": 114, "over": -145}
    assert game["markets"]["team_totals"]["away"][4.5] == {"under": -105, "over": -115}


def test_mlb_prop_totals_without_side_or_with_conflicting_quote_are_not_attached():
    game = {"homeTeamId": "23", "awayTeamId": "8", "markets": {}}
    unknown = [{**row, "selection": ""} for row in f5_prop_items()[-2:]]
    conflicting = team_total_prop_items() + [{**team_total_prop_items()[2],
                                               "odds": {"american": {"value": "+105"},
                                                        "total": {"value": "4.5"}}}]

    market_odds._parse_f5_prop_items(game, [*unknown, *conflicting])

    assert "f5_totals" not in game["markets"]
    assert not game["markets"].get("team_totals", {}).get("away")


def test_unlabeled_espn_total_rows_cannot_replace_assumed_mlb_prices():
    unlabeled = [
        {key: value for key, value in row.items() if key != "selection"}
        for row in [*f5_prop_items(), *team_total_prop_items()]
    ]
    book = build_book([scoreboard_event()], unlabeled)
    payload = {"date": DATE, "models": {
        "mlb_first_five": {"picks": [{
            "date": DATE, "sport": "MLB", "pick": "Over 4.5 F5",
            "away_team": "Milwaukee Brewers", "home_team": "Pittsburgh Pirates",
            "line": 4.5, "direction": "Over", "odds": -130,
            "assumed_odds": -130, "pricing_type": "user_assumed",
        }]},
        "mlb_team_total": {"picks": [{
            "date": DATE, "sport": "MLB", "pick": "Milwaukee Brewers Team Total Over 4.5",
            "away_team": "Milwaukee Brewers", "home_team": "Pittsburgh Pirates",
            "team": "Milwaukee Brewers", "market": "team_total",
            "line": 4.5, "direction": "Over", "odds": -110,
            "assumed_odds": -110, "pricing_type": "user_assumed",
        }]},
    }}

    summary = market_odds.apply_market_odds_to_payload(payload, book)

    assert summary["replacedAssumed"] == 0
    for bucket in payload["models"].values():
        pick = bucket["picks"][0]
        assert pick["pricing_type"] == "user_assumed"
        assert "market_odds_provider" not in pick


def test_team_total_markets_price_by_side_and_line():
    book = build_book([scoreboard_event()], team_total_prop_items())
    games = book["MLB"]
    assert games[0]["markets"]["team_totals"] == {
        "home": {3.5: {"over": -135, "under": 105}},
        "away": {4.5: {"over": -115, "under": -105}},
    }
    payload = payload_with(
        "mlb_team_total",
        [
            {
                "date": DATE,
                "sport": "MLB",
                "pick": "Milwaukee Brewers Team Total Over 4.5",
                "away_team": "Milwaukee Brewers",
                "home_team": "Pittsburgh Pirates",
                "team": "Milwaukee Brewers",
                "market": "team_total",
                "direction": "over",
                "line": 4.5,
                "odds": -110,
                "assumed_odds": -110,
                "pricing_type": "user_assumed",
                "market_priced": True,
                "decision": "LEAN",
            },
            {
                # No 5.5 market exists for the home side — stays assumed.
                "date": DATE,
                "sport": "MLB",
                "pick": "Pittsburgh Pirates Team Total Under 5.5",
                "away_team": "Milwaukee Brewers",
                "home_team": "Pittsburgh Pirates",
                "team": "Pittsburgh Pirates",
                "market": "team_total",
                "direction": "under",
                "line": 5.5,
                "odds": -110,
                "assumed_odds": -110,
                "pricing_type": "user_assumed",
                "market_priced": True,
                "decision": "PASS",
            },
        ],
    )
    summary = market_odds.apply_market_odds_to_payload(payload, book)
    priced, unpriced = payload["models"]["mlb_team_total"]["picks"]
    assert summary["replacedAssumed"] == 1
    assert priced["odds"] == -115  # away Over 4.5 real price
    assert priced["market_over_odds"] == -115
    assert priced["market_under_odds"] == -105
    assert priced["assumed_odds_replaced"] is True
    assert unpriced["odds"] == -110
    assert "assumed_odds_replaced" not in unpriced


def test_replaced_price_survives_a_merge_against_a_regenerated_assumed_pick():
    current_bucket = {
        "picks": [
            {
                "date": DATE,
                "sport": "MLB",
                "pick": "Over 9.0 (Milwaukee Brewers vs Pittsburgh Pirates)",
                "odds": -107,
                "model_assumed_odds": -110,
                "assumed_odds_replaced": True,
                "pricing_type": "market",
                "odds_source": "posted_market",
                "price_source": "espn_scoreboard:DraftKings",
                "market_priced": True,
                "market_over_odds": -107,
                "market_under_odds": -112,
                "market_updated_at": f"{DATE}T15:00:00Z",
                "market_odds_provider": "espn_scoreboard:DraftKings",
                "market_odds_captured_at": f"{DATE}T15:00:00Z",
            }
        ]
    }
    regenerated_bucket = {
        "picks": [
            {
                "date": DATE,
                "sport": "MLB",
                "pick": "Over 9.0 (Milwaukee Brewers vs Pittsburgh Pirates)",
                "odds": -110,
                "assumed_odds": -110,
                "pricing_type": "user_assumed",
            }
        ]
    }
    merged = _preserve_pick_metadata(current_bucket, regenerated_bucket)
    pick = merged["picks"][0]
    assert pick["odds"] == -107
    assert pick["pricing_type"] == "market"
    assert pick["market_over_odds"] == -107
    assert pick["assumed_odds_replaced"] is True
    assert pick["market_odds_captured_at"] == f"{DATE}T15:00:00Z"


def test_postgame_slates_and_foreign_dates_are_never_touched():
    book = build_book([scoreboard_event(state="in")])
    assert book == {}
    payload = payload_with(
        "scores24_mlb",
        [
            {
                "date": "2026-07-10",
                "sport": "MLB",
                "pick": "Pittsburgh Pirates ML",
                "away_team": "Milwaukee Brewers",
                "home_team": "Pittsburgh Pirates",
                "odds": -130,
                "decision": "BET",
            }
        ],
    )
    summary = market_odds.apply_market_odds_to_payload(payload, {"MLB": []})
    assert summary == {"attached": 0, "replacedAssumed": 0, "picksSeen": 0}


def test_soccer_handicap_line_is_read_from_the_per_side_nodes():
    """ESPN soccer scoreboards carry no top-level ``spread``; the handicap lives
    on ``pointSpread.<side>.close.line``. Without the fallback every MLS/FIFA
    handicap row lost its price provenance (0 of 165 MLS rows stamped)."""
    event = scoreboard_event(event_id="mls1", home="Columbus Crew", away="New York City FC", draw_ml="+270")
    odds = event["competitions"][0]["odds"][0]
    del odds["spread"]
    odds["pointSpread"] = {
        "home": {"close": {"odds": "-125", "line": "-0.5"}},
        "away": {"close": {"odds": "-105", "line": "+0.5"}},
    }
    book = build_book([event], sport="MLS")
    assert book["MLS"][0]["markets"]["spread"] == {"homeLine": -0.5, "home": -125, "away": -105}

    payload = payload_with("mls", [{
        "date": DATE, "sport": "MLS", "market": "spread",
        "pick": "Columbus Crew -0.5 (New York City FC @ Columbus Crew)",
        "home_team": "Columbus Crew", "away_team": "New York City FC", "team": "Columbus Crew",
        "line": -0.5, "odds": -125, "decision": "LEAN", "units": 0.25,
    }])
    summary = market_odds.apply_market_odds_to_payload(payload, book)
    pick = payload["models"]["mls"]["picks"][0]
    assert summary["attached"] == 1
    assert pick["selected_odds"] == -125 and pick["opposite_odds"] == -105
    assert pick["market_priced"] is True and pick["pricing_type"] == "market"
    assert pick["odds_source"] == "posted_market"

    # Only the away side node carries a line: derive the home line from it.
    event2 = scoreboard_event(event_id="mls2")
    odds2 = event2["competitions"][0]["odds"][0]
    del odds2["spread"]
    odds2["pointSpread"] = {"home": {"close": {"odds": "-140"}}, "away": {"close": {"odds": "+110", "line": "+1.5"}}}
    assert build_book([event2], sport="MLS")["MLS"][0]["markets"]["spread"]["homeLine"] == -1.5


def test_prices_are_not_captured_once_the_wall_clock_passes_kickoff():
    """ESPN's status flag lags kickoff; in-play prices were leaking into 26% of
    priced MLS rows. The wall clock decides, not the provider's state field."""
    from datetime import datetime, timezone

    events = [scoreboard_event(event_id="early"), scoreboard_event(event_id="late")]
    events[1]["date"] = f"{DATE}T23:10Z"
    at_2030z = datetime(2026, 7, 11, 20, 30, tzinfo=timezone.utc)
    book = market_odds.fetch_market_odds_for_date(DATE, ["MLB"], make_fetch(events), now=at_2030z)
    assert [game["eventId"] for game in book["MLB"]] == ["late"]
    before = datetime(2026, 7, 11, 19, 0, tzinfo=timezone.utc)
    assert [g["eventId"] for g in market_odds.fetch_market_odds_for_date(DATE, ["MLB"], make_fetch(events), now=before)["MLB"]] == ["early", "late"]


def test_nfl_nflverse_odds_are_replaced_with_live_pregame_quotes():
    from datetime import datetime, timezone

    event = scoreboard_event(
        home="Kansas City Chiefs",
        away="Cincinnati Bengals",
        home_abbr="KC",
        away_abbr="CIN",
        total_line=48.0,
        under="-108",
        over="-112",
    )
    book = market_odds.fetch_market_odds_for_date(
        DATE, ["NFL"], make_fetch([event]), now=datetime(2026, 7, 11, 12, 0, tzinfo=timezone.utc)
    )
    payload = payload_with(
        "nfl",
        [{
            "date": DATE,
            "sport": "NFL",
            "matchup": "CIN @ KC",
            "away_team": "CIN",
            "home_team": "KC",
            "market": "totals",
            "direction": "under",
            "pick": "Under 48 (CIN @ KC)",
            "line": 48.0,
            "odds": -115,
            "pricing_type": "market",
            "odds_source": "nflverse_posted_lines",
            "market_priced": True,
            "market_retrieved_at": "2026-07-11T11:00:00Z",
            "game_start_time": f"{DATE}T17:00:00Z",
            "decision": "BET",
            "units": 0.5,
        }],
    )
    summary = market_odds.apply_market_odds_to_payload(
        payload, book, now=datetime(2026, 7, 11, 12, 0, tzinfo=timezone.utc)
    )
    pick = payload["models"]["nfl"]["picks"][0]
    assert summary["attached"] == 1
    assert pick["odds"] == -108
    assert pick["odds_source"] == "posted_market"
    assert pick["assumed_odds_replaced"] is True
    assert pick["market_updated_at"]

    started = dict(payload["models"]["nfl"]["picks"][0])
    started["odds"] = -115
    started["odds_source"] = "nflverse_posted_lines"
    started.pop("assumed_odds_replaced", None)
    started["game_start_time"] = f"{DATE}T11:00:00Z"
    late = payload_with("nfl", [started])
    late_summary = market_odds.apply_market_odds_to_payload(
        late, book, now=datetime(2026, 7, 11, 12, 0, tzinfo=timezone.utc)
    )
    assert late_summary["attached"] == 0
    assert late["models"]["nfl"]["picks"][0]["odds"] == -115
    assert late["models"]["nfl"]["picks"][0]["odds_source"] == "nflverse_posted_lines"


def inning_quote(name="1st Inning Total Runs", selection="Under", price=-115, line=.5):
    return {"type": {"name": name}, "selection": selection,
            "odds": {"american": {"value": str(price)}, "total": {"value": line}}}


def test_inning_price_attaches_exact_period_and_restores_candidate():
    from datetime import datetime, timezone
    from scripts.merge_model_cache_payload import demote_unpriced_team_model_picks
    items = [inning_quote(), inning_quote(selection="Over", price=-105)]
    book = build_book([scoreboard_event()], items)
    pick = {"sport": "MLB", "game": "Milwaukee Brewers @ Pittsburgh Pirates", "market": "no_run_inning",
            "inning": 1, "odds": None, "assumed_odds": -120, "pricing_type": "assumed",
            "probability": .6, "source_decision": "LEAN", "decision": "PASS", "units": 0}
    other = {**pick, "inning": 2}
    payload = payload_with("mlb_inning", [pick, other])
    market_odds.apply_market_odds_to_payload(payload, book, now=datetime(2026, 7, 11, 12, tzinfo=timezone.utc))
    assert pick["odds"] == -115 and pick["opposite_odds"] == -105
    assert pick["assumed_odds_replaced"] and pick["market_priced"]
    assert pick["decision"] == "LEAN" and pick["units"] > 0
    assert other["odds"] is None and other["decision"] == "PASS"
    assert demote_unpriced_team_model_picks(payload) == 0
    # Real but prohibitively expensive prices must not stake.
    book["MLB"][0]["markets"]["inning_totals"][1]["under"] = -400
    market_odds.apply_market_odds_to_payload(payload, book)
    assert pick["decision"] == "PASS" and pick["units"] == 0
    assert pick["source_decision"] == "LEAN"


@pytest.mark.parametrize("items", [
    [inning_quote(name="1st 5 Innings Total Runs")],
    [inning_quote(line=1.5)],
    [inning_quote(selection="")],
    [{**inning_quote(), "team": {"$ref": "team"}}],
    [inning_quote(), inning_quote(price=-150)],
])
def test_inning_parser_rejects_ambiguous_or_wrong_scope_quotes(items):
    game = {}
    market_odds._parse_inning_prop_items(game, items)
    assert not game["markets"]["inning_totals"]


def test_nrfi_yes_no_selection_and_one_sided_quotes():
    game = {}
    market_odds._parse_inning_prop_items(game, [inning_quote(name="First Inning Run Scored", selection="No")])
    assert game["markets"]["inning_totals"] == {1: {"under": -115}}


@pytest.mark.parametrize("model", ["nhl", "mls"])
def test_frozen_candidate_keeps_the_quote_used_to_select_it(model):
    pick = {"staking_candidate_fingerprint": "frozen", "market_priced": True,
            "market_retrieved_at": "2026-07-11T10:00:00Z", "odds": -110}
    assert not market_odds._attach_pick(pick, {"markets": {}}, bucket_key=model, captured_at="2026-07-11T12:00:00Z")
    assert pick["market_retrieved_at"] == "2026-07-11T10:00:00Z"
    assert "market_updated_at" not in pick

def test_cfb_posted_odds_refresh_pregame_quote_when_the_line_matches():
    from datetime import datetime, timezone

    event = scoreboard_event(
        home="Texas A&M Aggies",
        away="Arizona State Sun Devils",
        total_line=52.5,
        under="-112",
        over="-108",
    )
    now = datetime(2026, 7, 11, 12, 0, tzinfo=timezone.utc)
    book = market_odds.fetch_market_odds_for_date(DATE, ["CFB"], make_fetch([event]), now=now)
    pick = {
        "date": DATE,
        "sport": "CFB",
        "espn_event_id": "401",
        "matchup": "Arizona State Sun Devils @ Texas A&M Aggies",
        "away_team": "Arizona State Sun Devils",
        "home_team": "Texas A&M Aggies",
        "market": "totals",
        "direction": "under",
        "pick": "Under 52.5 (Arizona State Sun Devils @ Texas A&M Aggies)",
        "line": 52.5,
        "odds": -115,
        "pricing_type": "market",
        "odds_source": "espn_scoreboard:DraftKings",
        "market_priced": True,
        "market_retrieved_at": "2026-07-11T11:00:00Z",
        "odds_updated_at": "2026-07-11T11:00:00Z",
        "staking_candidate_fingerprint": "cfb-not-frozen",
        "game_start_time": f"{DATE}T20:05:00Z",
        "decision": "BET",
        "units": 0.5,
    }
    summary = market_odds.apply_market_odds_to_payload(payload_with("cfb", [pick]), book, now=now)
    assert summary["attached"] == 1
    assert pick["odds"] == -112
    assert pick["odds_source"] == "posted_market"
    assert pick["market_updated_at"] == "2026-07-11T12:00:00Z"
    assert pick["market_retrieved_at"] == "2026-07-11T11:00:00Z"

    missed = {
        **pick,
        "line": 48.5,
        "odds": -115,
        "odds_source": "espn_scoreboard:DraftKings",
        "pick": "Under 48.5 (Arizona State Sun Devils @ Texas A&M Aggies)",
    }
    missed.pop("market_updated_at", None)
    missed.pop("assumed_odds_replaced", None)
    late = payload_with("cfb", [missed])
    late_summary = market_odds.apply_market_odds_to_payload(late, book, now=now)
    assert late_summary["attached"] == 0
    kept = late["models"]["cfb"]["picks"][0]
    assert kept["odds"] == -115
    assert kept["odds_source"] == "espn_scoreboard:DraftKings"
    assert kept["market_retrieved_at"] == "2026-07-11T11:00:00Z"
    assert "market_updated_at" not in kept
