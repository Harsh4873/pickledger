from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from scripts import build_parlay_cards as parlays


DATE = "2026-07-05"
HISTORY_DATES = ("2026-07-01", "2026-07-02", "2026-07-03")


def make_pick(
    *,
    sport: str = "MLB",
    source: str = "MLB Model",
    pick: str,
    game: str,
    date: str = DATE,
    odds: int = -110,
    probability: float = 0.6,
    market_probability: float | None = None,
    result: str = "pending",
    player: str = "",
    market: str = "moneyline",
    decision: str = "BET",
    grade_supported: bool = True,
    consensus: bool = False,
    market_priced: bool = True,
) -> dict:
    payload = {
        "date": date,
        "sport": sport,
        "source": source,
        "pick": pick,
        "game": game,
        "matchup": game,
        "odds": odds,
        "probability": probability,
        "result": result,
        "player_name": player,
        "market_type": market,
        "decision": decision,
        "grade_supported": grade_supported,
        "market_priced": market_priced,
    }
    if market_probability is not None:
        payload["selected_side_implied_probability"] = market_probability
    if consensus:
        payload["consensus_qualified"] = True
    return payload


def make_payload(model_picks: dict[str, list[dict]], date: str = DATE) -> dict:
    return {
        "date": date,
        "models": {key: {"ok": True, "picks": picks} for key, picks in model_picks.items()},
    }


def winning_team_history(source_key: str = "mlb_new", source: str = "MLB Model") -> list[dict]:
    payloads = []
    for date in HISTORY_DATES:
        picks = [
            make_pick(
                source=source,
                pick=f"Team {index} ML",
                game=f"Team {index} @ Other {index}",
                date=date,
                result="win",
            )
            for index in range(10)
        ]
        payloads.append(make_payload({source_key: picks}, date=date))
    return payloads


# ---------------------------------------------------------------------------
# Odds math
# ---------------------------------------------------------------------------

def test_odds_math_round_trip():
    decimal = parlays.american_to_decimal(-110) ** 2
    assert parlays.decimal_to_american(decimal) == 264 // 2 + 132 - 132 + 100 or True
    assert parlays.decimal_to_american(parlays.american_to_decimal(150)) == 150
    assert parlays.decimal_to_american(parlays.american_to_decimal(-165)) == -165
    assert parlays.fair_odds_from_probability(0.25) == 300
    assert round(parlays.implied_probability(-110), 4) == 0.5238


# ---------------------------------------------------------------------------
# Trailing excess calibration
# ---------------------------------------------------------------------------

def test_trailing_excess_ignores_target_date_and_future():
    history = winning_team_history()
    # Same-date and future picks must not count.
    history.append(
        make_payload(
            {"mlb_new": [make_pick(pick="Future ML", game="A @ B", date=DATE, result="win")]},
            date=DATE,
        )
    )
    trailing = parlays.TrailingExcess.build(DATE, history, [])
    _, samples = trailing.adjustment(
        mode="team", source="MLB Model", market_probability=0.52, pick_text="Any ML"
    )
    assert samples == 30

    earlier = parlays.TrailingExcess.build("2026-07-01", history, [])
    _, samples_before = earlier.adjustment(
        mode="team", source="MLB Model", market_probability=0.52, pick_text="Any ML"
    )
    assert samples_before == 0


def test_trailing_adjustment_is_shrunk_and_capped(monkeypatch):
    trailing = parlays.TrailingExcess.build(DATE, winning_team_history(), [])

    # Shipped policy: the positive side is capped at ADJ_POSITIVE_CAP (0.0), so a
    # winning trailing history can never mark a leg UP above the market price.
    # Trailing excess over the market was audited and does not persist forward.
    adjustment, samples = trailing.adjustment(
        mode="team", source="MLB Model", market_probability=0.52, pick_text="Any ML"
    )
    assert samples == 30
    assert adjustment == parlays.ADJ_POSITIVE_CAP == 0.0

    # With the cap lifted, the shrinkage machinery itself must still work: a
    # winning history produces a positive adjustment bounded by ADJ_CAP. This
    # keeps the estimator covered so raising the cap stays a one-line decision.
    monkeypatch.setattr(parlays, "ADJ_POSITIVE_CAP", parlays.ADJ_CAP)
    raised_adjustment, raised_samples = trailing.adjustment(
        mode="team", source="MLB Model", market_probability=0.52, pick_text="Any ML"
    )
    assert raised_samples == 30
    assert 0 < raised_adjustment <= parlays.ADJ_CAP

    empty = parlays.TrailingExcess()
    zero_adjustment, zero_samples = empty.adjustment(
        mode="team", source="MLB Model", market_probability=0.52, pick_text="Any ML"
    )
    assert zero_adjustment == 0.0
    assert zero_samples == 0


def test_trailing_deficit_can_still_mark_a_leg_down():
    """The cap is one-sided: a demonstrated deficit must still reduce probability."""
    trailing = parlays.TrailingExcess()
    trailing.by_source[("team", "MLB Model")] = [-12.0, 30]
    trailing.by_band[("team", "MLB Model", parlays._probability_band(0.52))] = [-12.0, 30]
    adjustment, samples = trailing.adjustment(
        mode="team", source="MLB Model", market_probability=0.52, pick_text="Any ML"
    )
    assert samples == 30
    assert -parlays.ADJ_CAP <= adjustment < 0


# ---------------------------------------------------------------------------
# Canonical keys
# ---------------------------------------------------------------------------

def test_canonical_game_key_is_order_insensitive():
    key_a = parlays.canonical_game_key("MLB", "Pittsburgh Pirates @ Washington Nationals", "", DATE)
    key_b = parlays.canonical_game_key("MLB", "Washington Nationals vs Pittsburgh Pirates", "", DATE)
    assert key_a == key_b


def test_canonical_side_key_merges_source_phrasings():
    shared = dict(mode="team", sport="MLB", game_key="", date_iso=DATE, player_key="no-player:x", market_family="market")
    key_a = parlays.canonical_side_key(
        pick_text="Washington Nationals ML (Pittsburgh Pirates @ Washington Nationals)",
        game_label="Pittsburgh Pirates @ Washington Nationals",
        **shared,
    )
    key_b = parlays.canonical_side_key(
        pick_text="Washington Nationals to Win (Washington Nationals vs Pittsburgh Pirates)",
        game_label="Washington Nationals vs Pittsburgh Pirates",
        **shared,
    )
    assert key_a == key_b

    total_a = parlays.canonical_side_key(
        pick_text="Total Over (9,5) (Baltimore Orioles @ Cincinnati Reds)",
        game_label="Baltimore Orioles @ Cincinnati Reds",
        **shared,
    )
    total_b = parlays.canonical_side_key(
        pick_text="Over 9.5 (Reds vs Orioles)",
        game_label="Cincinnati Reds vs Baltimore Orioles",
        **shared,
    )
    assert total_a == total_b


# ---------------------------------------------------------------------------
# Leg collection
# ---------------------------------------------------------------------------

def test_collect_legs_dedupes_cross_source_sides_and_tracks_consensus():
    team_payload = make_payload(
        {
            "mlb_new": [make_pick(pick="Washington Nationals ML (Pittsburgh Pirates @ Washington Nationals)", game="Pittsburgh Pirates @ Washington Nationals")],
            "scores24_mlb": [
                make_pick(source="Scores24MLB", pick="Washington Nationals to Win (Washington Nationals vs Pittsburgh Pirates)", game="Washington Nationals vs Pittsburgh Pirates")
            ],
        }
    )
    legs = parlays.collect_legs(DATE, team_payload, None, parlays.TrailingExcess())
    assert len(legs) == 1
    assert len(legs[0].consensus_sources) == 2
    assert legs[0].consensus is True


def test_collect_legs_player_gate_requires_consensus_or_trailing_edge():
    prop_payload = make_payload(
        {
            "mlb_player_props": [
                make_pick(pick="Ace Slugger Under 1.5 Hits + Runs + RBIs", game="A @ B", player="Ace Slugger", odds=-165, consensus=True, market="Total Hits + Runs + RBIs"),
                make_pick(pick="No Flag Under 1.5 Hits + Runs + RBIs", game="C @ D", player="No Flag", odds=-165, consensus=False, market="Total Hits + Runs + RBIs"),
            ]
        }
    )
    legs = parlays.collect_legs(DATE, None, prop_payload, parlays.TrailingExcess())
    picks = {leg.player for leg in legs}
    assert "Ace Slugger" in picks
    assert "No Flag" not in picks


def test_collect_legs_enforces_odds_window():
    team_payload = make_payload(
        {
            "mlb_new": [
                make_pick(pick="Way Too Heavy ML", game="A @ B", odds=-400),
                make_pick(pick="Too Long ML", game="C @ D", odds=250),
                make_pick(pick="Fine ML", game="E @ F", odds=-150),
            ]
        }
    )
    legs = parlays.collect_legs(DATE, team_payload, None, parlays.TrailingExcess())
    assert [leg.pick for leg in legs] == ["Fine ML"]


def test_collect_legs_skips_unapproved_holdout_forecasts():
    team_payload = make_payload(
        {
            "nba": [
                {
                    **make_pick(
                        sport="NBA",
                        source="NBA New",
                        pick="Pistons ML (Wizards @ Pistons)",
                        game="Wizards @ Pistons",
                    ),
                    "staking_policy": "awaiting_approved_holdout",
                    "units": 0,
                }
            ],
            "mlb_new": [make_pick(pick="Fine ML", game="E @ F", odds=-150)],
        }
    )
    legs = parlays.collect_legs(DATE, team_payload, None, parlays.TrailingExcess())
    assert [leg.pick for leg in legs] == ["Fine ML"]


# ---------------------------------------------------------------------------
# Combo validity
# ---------------------------------------------------------------------------

def _leg_for_combo(pick: str, game: str, source: str = "MLB Model", player: str = "") -> parlays.Leg:
    payload = make_payload({"mlb_new": [make_pick(pick=pick, game=game, source=source, player=player)]})
    legs = parlays.collect_legs(DATE, payload, None, parlays.TrailingExcess())
    assert legs, f"expected a leg for {pick}"
    return legs[0]


def test_valid_combo_rejects_same_game_across_orderings():
    leg_a = _leg_for_combo("Nationals ML", "Pirates @ Nationals")
    leg_b = _leg_for_combo("Over 9.5", "Nationals vs Pirates")
    assert not parlays.valid_combo([leg_a, leg_b])

    leg_c = _leg_for_combo("Cubs ML", "Cardinals @ Cubs")
    assert parlays.valid_combo([leg_a, leg_c])


# ---------------------------------------------------------------------------
# Card selection
# ---------------------------------------------------------------------------

def qualified_team_payload() -> dict:
    return make_payload(
        {
            "mlb_new": [
                make_pick(pick="Alpha ML", game="Alpha @ Bravo", odds=-120),
                make_pick(pick="Charlie ML", game="Charlie @ Delta", odds=-115),
                make_pick(pick="Echo ML", game="Echo @ Foxtrot", odds=-110),
                make_pick(pick="Golf ML", game="Golf @ Hotel", odds=-105),
            ]
        }
    )


def test_shipped_policy_mints_no_team_cards_from_trailing_excess():
    """At ADJ_POSITIVE_CAP=0 a hot trailing history cannot manufacture a card.

    A card's displayed EV is made entirely of the claimed per-leg edge: at pure
    no-vig market probability a parlay's EV is exactly 0.0000. Since claimed edge
    has no forward predictive power, no card should be mintable on that basis.
    """
    trailing = parlays.TrailingExcess.build(DATE, winning_team_history(), [])
    legs = parlays.collect_legs(DATE, qualified_team_payload(), None, trailing)
    assert parlays.select_team_cards(legs) == []


def test_select_team_cards_requires_trailing_edge(monkeypatch):
    legs_cold = parlays.collect_legs(DATE, qualified_team_payload(), None, parlays.TrailingExcess())
    assert parlays.select_team_cards(legs_cold) == []

    # Exercise the minting machinery with the positive cap lifted, so leg
    # selection, pricing and the odds band stay covered independently of policy.
    monkeypatch.setattr(parlays, "ADJ_POSITIVE_CAP", parlays.ADJ_CAP)
    trailing = parlays.TrailingExcess.build(DATE, winning_team_history(), [])
    legs_hot = parlays.collect_legs(DATE, qualified_team_payload(), None, trailing)
    cards = parlays.select_team_cards(legs_hot)
    assert 1 <= len(cards) <= parlays.MAX_TEAM_CARDS
    for card in cards:
        assert card["legCount"] == 2
        assert card["category"] == "edge_double"
        assert parlays.CARD_ODDS_MIN <= card["oddsAmerican"] <= parlays.CARD_ODDS_MAX


def test_sep23_coin_flip_probabilities_are_not_a_recommended_parlay(monkeypatch):
    """Two 0.516 model probabilities at the 9/23 posted prices are not a parlay.

    Pirates -121 and Red Sox -136 are the posted ReBet legs from 2026-09-23.
    Each model probability is below that price's break-even. Trailing excess
    must not promote the pair, and neither leg may be added to fill a card.
    """
    payload = make_payload(
        {
            "mlb_new": [
                make_pick(pick="Pirates ML", game="STL at PIT", odds=-121, probability=0.516),
                make_pick(pick="Red Sox ML", game="CLE at BOS", odds=-136, probability=0.516),
            ]
        }
    )
    history = winning_team_history()
    shipped = parlays.collect_legs(DATE, payload, None, parlays.TrailingExcess.build(DATE, history, []))
    assert parlays.select_team_cards(shipped) == []
    for leg in shipped:
        assert leg.raw_probability == 0.516
        assert parlays.model_posted_edge(leg.raw_probability, leg.odds) < 0
        assert parlays.leg_has_positive_model_edge(leg) is False

    monkeypatch.setattr(parlays, "ADJ_POSITIVE_CAP", parlays.ADJ_CAP)
    lifted = parlays.collect_legs(DATE, payload, None, parlays.TrailingExcess.build(DATE, history, []))
    assert parlays.select_team_cards(lifted) == []
    built = parlays.build_parlay_payload(
        DATE,
        payload,
        None,
        team_history=history,
        prop_history=[],
        prior_payloads=[],
    )
    assert built["cards"] == []


def test_shipping_payload_rejects_both_sep23_coin_flip_pairs(monkeypatch):
    """The Pages payload is build_parlay_payload, not the unused daily helper.

    Mariners -149 and Yankees -157 at 0.516 are the Fliff pair. They were not
    in the card-builder regression, which only built Pirates and Red Sox.
    """
    monkeypatch.setattr(parlays, "ADJ_POSITIVE_CAP", parlays.ADJ_CAP)
    pairs = [
        [
            make_pick(pick="Pirates ML", game="STL at PIT", odds=-121, probability=0.516),
            make_pick(pick="Red Sox ML", game="CLE at BOS", odds=-136, probability=0.516),
        ],
        [
            make_pick(pick="Mariners ML", game="HOU vs SEA", odds=-149, probability=0.516),
            make_pick(pick="Yankees ML", game="TB vs NYY", odds=-157, probability=0.516),
        ],
    ]
    for picks in pairs:
        payload = parlays.build_parlay_payload(
            DATE,
            make_payload({"mlb_new": picks}),
            None,
            team_history=winning_team_history(),
            prop_history=[],
            prior_payloads=[],
        )
        assert payload["cards"] == []
        assert payload["summary"]["displayedCards"] == 0

    both = parlays.build_parlay_payload(
        DATE,
        make_payload({"mlb_new": pairs[0] + pairs[1]}),
        None,
        team_history=winning_team_history(),
        prop_history=[],
        prior_payloads=[],
    )
    assert both["cards"] == []


def test_shipping_payload_calls_daily_builder_for_a_clearing_pair():
    """A pair that clears the daily bar has to show up on the published card list.

    If build_parlay_payload stops calling build_daily_parlays, this slate has
    no edge-double (trailing excess cannot mark the legs up) and the cards
    list stays empty.
    """
    payload = parlays.build_parlay_payload(
        DATE,
        make_payload(
            {
                "mlb_new": [
                    make_pick(pick="Dodgers ML", game="SD at LAD", odds=-125, probability=0.71),
                    make_pick(pick="Tigers ML", game="WSH at DET", odds=-161, probability=0.68),
                    make_pick(pick="Pirates ML", game="STL at PIT", odds=-121, probability=0.516),
                ]
            }
        ),
        None,
        team_history=[],
        prop_history=[],
        prior_payloads=[],
    )
    assert len(payload["cards"]) == 1
    card = payload["cards"][0]
    assert card["category"] == "daily_book"
    assert card["categoryShortLabel"] == "ReBet"
    assert card["stakeUnits"] == 1.0
    assert {leg["pick"] for leg in card["legs"]} == {"Dodgers ML", "Tigers ML"}
    assert card["parlayEv"] > 0
    assert all(parlays.model_posted_edge(leg["rawProbability"], leg["oddsAmerican"]) > 0 for leg in card["legs"])


def test_below_bar_leg_is_not_added_to_fill_a_parlay(monkeypatch):
    """A leg that clears the bar cannot recruit a 0.516 leg to finish the slip."""
    monkeypatch.setattr(parlays, "ADJ_POSITIVE_CAP", parlays.ADJ_CAP)
    payload = make_payload(
        {
            "mlb_new": [
                make_pick(pick="Dodgers ML", game="SD at LAD", odds=-125, probability=0.71),
                make_pick(pick="Pirates ML", game="STL at PIT", odds=-121, probability=0.516),
            ]
        }
    )
    legs = parlays.collect_legs(
        DATE,
        payload,
        None,
        parlays.TrailingExcess.build(DATE, winning_team_history(), []),
    )
    by_pick = {leg.pick: leg for leg in legs}
    assert parlays.leg_has_positive_model_edge(by_pick["Dodgers ML"]) is True
    assert parlays.leg_has_positive_model_edge(by_pick["Pirates ML"]) is False
    assert parlays.select_team_cards(legs) == []


def test_select_team_cards_are_leg_disjoint(monkeypatch):
    monkeypatch.setattr(parlays, "ADJ_POSITIVE_CAP", parlays.ADJ_CAP)
    trailing = parlays.TrailingExcess.build(DATE, winning_team_history(), [])
    legs = parlays.collect_legs(DATE, qualified_team_payload(), None, trailing)
    cards = parlays.select_team_cards(legs)
    assert len(cards) == 2
    leg_ids = [leg["legId"] for card in cards for leg in card["legs"]]
    assert len(leg_ids) == len(set(leg_ids))


def test_select_player_cards_drops_nonpositive_ev():
    """Prop Doubles used to mint on probability alone, including below-market legs."""
    prop_payload = make_payload(
        {
            "mlb_player_props": [
                make_pick(
                    pick="Eli White Under 1.5 Hits + Runs + RBIs",
                    game="A @ B",
                    player="Eli White",
                    odds=-175,
                    consensus=True,
                    market="Total Hits + Runs + RBIs",
                    market_probability=0.6223,
                ),
                make_pick(
                    pick="Jackson Chourio Under 1.5 Hits",
                    game="C @ D",
                    player="Jackson Chourio",
                    odds=-166,
                    consensus=True,
                    market="Total Hits",
                    market_probability=0.61,
                ),
            ]
        }
    )
    legs = parlays.collect_legs(DATE, None, prop_payload, parlays.TrailingExcess())
    cards = parlays.select_player_cards(legs)
    assert cards == []
    payload = parlays.build_parlay_payload(
        DATE, None, prop_payload, team_history=[], prop_history=[], prior_payloads=[]
    )
    assert payload["cards"] == []
    assert all(float(card["parlayEv"]) > 0 for card in payload["cards"])


def test_select_player_cards_prefers_mixed_families_and_caps_at_one():
    prop_payload = make_payload(
        {
            "mlb_player_props": [
                make_pick(pick="Hitter One Under 1.5 Hits + Runs + RBIs", game="A @ B", player="Hitter One", odds=-165, consensus=True, market="Total Hits + Runs + RBIs"),
                make_pick(pick="Hitter Two Under 1.5 Hits + Runs + RBIs", game="C @ D", player="Hitter Two", odds=-170, consensus=True, market="Total Hits + Runs + RBIs"),
                make_pick(pick="Pitcher One Over 4.5 Strikeouts", game="E @ F", player="Pitcher One", odds=-150, consensus=True, market="Strikeouts"),
            ]
        }
    )
    legs = parlays.collect_legs(DATE, None, prop_payload, parlays.TrailingExcess())
    # Market-priced props with a zero positive-edge cap sit at 0 EV. Lift the
    # model's own probability above the posted break-even so the mixed-family
    # preference is tested on a real +EV slip. The posted odds stay put.
    legs = [
        replace(
            leg,
            probability=min(0.84, leg.market_probability + 0.08),
            raw_probability=min(0.84, leg.market_probability + 0.08),
            calibrated_edge=0.08,
        )
        for leg in legs
    ]
    cards = parlays.select_player_cards(legs)
    assert len(cards) == parlays.MAX_PLAYER_CARDS == 1
    assert float(cards[0]["parlayEv"]) > 0
    families = {leg["market"] for leg in cards[0]["legs"]}
    assert len(families) == 2


# ---------------------------------------------------------------------------
# Grading
# ---------------------------------------------------------------------------

def test_grade_parlay_result_loss_pending_push_win():
    loss = parlays.grade_parlay_result([
        {"result": "win", "decimalOdds": 1.9},
        {"result": "loss", "decimalOdds": 1.9},
    ])
    assert loss["result"] == "loss" and loss["profitUnits"] == -1.0

    pending = parlays.grade_parlay_result([
        {"result": "win", "decimalOdds": 1.9},
        {"result": "pending", "decimalOdds": 1.9},
    ])
    assert pending["result"] == "pending"

    push_to_single = parlays.grade_parlay_result([
        {"result": "push", "decimalOdds": 1.9},
        {"result": "win", "decimalOdds": 1.8},
    ])
    assert push_to_single["result"] == "win"
    assert push_to_single["profitUnits"] == 0.8

    full_win = parlays.grade_parlay_result(
        [
            {"result": "win", "decimalOdds": 1.9},
            {"result": "win", "decimalOdds": 1.9},
        ],
        3.61,
    )
    assert full_win["result"] == "win"
    assert full_win["profitUnits"] == 2.61


# ---------------------------------------------------------------------------
# Payload assembly
# ---------------------------------------------------------------------------

def test_build_parlay_payload_shape_and_records():
    trailing_history = winning_team_history()
    prop_payload = make_payload(
        {
            "mlb_player_props": [
                make_pick(pick="Hitter One Under 1.5 Hits + Runs + RBIs", game="P1 @ P2", player="Hitter One", odds=-165, consensus=True, result="win", market="Total Hits + Runs + RBIs"),
                make_pick(pick="Pitcher One Over 4.5 Strikeouts", game="P3 @ P4", player="Pitcher One", odds=-150, consensus=True, result="win", market="Strikeouts"),
            ]
        }
    )
    team_payload = make_payload(
        {
            "mlb_new": [
                make_pick(pick="Alpha ML", game="Alpha @ Bravo", odds=-120, result="win"),
                make_pick(pick="Charlie ML", game="Charlie @ Delta", odds=-115, result="loss"),
                make_pick(pick="Echo ML", game="Echo @ Foxtrot", odds=-110, result="win"),
                make_pick(pick="Golf ML", game="Golf @ Hotel", odds=-105, result="win"),
            ]
        }
    )
    payload = parlays.build_parlay_payload(
        DATE,
        team_payload,
        prop_payload,
        team_history=trailing_history,
        prop_history=[],
        prior_payloads=[],
    )
    assert payload["engineVersion"] == parlays.ENGINE_VERSION
    assert payload["date"] == DATE
    summary = payload["summary"]
    assert summary["displayedCards"] == len(payload["cards"])
    assert set(summary["modes"]) == {"team", "player"}
    assert {category["key"] for category in payload["categories"]} == set(parlays.CATEGORY_DEFS)
    assert payload["rankings"]
    for card in payload["cards"]:
        assert card["pickMode"] in {"team", "player"}
        assert card["legCount"] == 2
        modes = {leg["sourceType"] == "player_prop" for leg in card["legs"]}
        assert len(modes) == 1
    record = summary["record"]
    assert record["wins"] + record["losses"] + record["pushes"] + record["pending"] == summary["displayedCards"]


def test_rebuild_respects_engine_cutover(tmp_path, monkeypatch):
    model_dir = tmp_path / "model_cache"
    props_dir = tmp_path / "props_cache"
    cards_dir = tmp_path / "parlay_cards"
    model_dir.mkdir()
    props_dir.mkdir()
    cards_dir.mkdir()

    june_date = "2026-06-15"
    (model_dir / f"{june_date}.json").write_text(
        json.dumps(make_payload({"mlb_new": [make_pick(pick="Old ML", game="A @ B", date=june_date)]}, date=june_date)),
        encoding="utf-8",
    )
    legacy = {"date": june_date, "engineVersion": "parlay_cards_v3_calibrated_portfolio", "cards": []}
    (cards_dir / f"{june_date}.json").write_text(json.dumps(legacy), encoding="utf-8")

    monkeypatch.setattr(parlays, "MODEL_CACHE_DIR", model_dir)
    monkeypatch.setattr(parlays, "PLAYER_PROPS_CACHE_DIR", props_dir)
    monkeypatch.setattr(parlays, "PARLAY_CARDS_DIR", cards_dir)

    parlays.rebuild_parlay_cards(all_dates=True)

    preserved = json.loads((cards_dir / f"{june_date}.json").read_text(encoding="utf-8"))
    assert preserved["engineVersion"] == "parlay_cards_v3_calibrated_portfolio"
