"""Three gradeable forecasts per eligible game, with a separate price screen."""
import json

from scripts.devig import american_implied_probability as implied, two_sided_no_vig
from . import cfb_form as model
from .cfb_core import anchored_vector

LABEL = {"h2h": "CFB ML", "spread": "CFB Spread", "totals": "CFB Total"}
ODDS = {"h2h": ("home_moneyline", "away_moneyline"),
        "spread": ("home_spread_odds", "away_spread_odds"), "totals": ("over_odds", "under_odds")}


def prices(game, market):
    pair = tuple(game.get(k) for k in ODDS[market])
    if not game.get("market_retrieved_at") or not game.get("odds_source"):
        return None
    if any(not isinstance(n, int) or abs(n) < 100 for n in pair):
        return None
    return pair if .99 <= sum(implied(x) for x in pair) <= 1.25 else None


def forecast(base, game, features, fit, m, projections, prior, fresh):
    margin, points, winner = projections
    total = m == "totals"
    line = game.get("total_line" if total else "home_line")
    if line is not None and (line % .5 or total and line <= 0):
        line = None
    reference = m != "h2h" and line is None
    if reference:
        line = 54.5 if total else -3.5 if margin >= 0 else 3.5
    pair = None if reference else prices(game, m)
    first, push = model.probability(fit, features, m, line, reference=reference)
    mode, probability = "retrained", first
    if m == "h2h" and prior is not None and line is not None:
        mode, probability = "previous", prior
    elif total and pair:
        mode, probability = "blend", (first+two_sided_no_vig(*pair))/2
    choose_first = probability >= .5
    selected = round(probability if choose_first else 1-probability, 6)
    side = "home" if choose_first else "away"
    team = game[side+"_team"]
    direction = "over" if choose_first else "under"
    if m == "spread" and not choose_first:
        line = -line
    if total:
        label = f"{direction.title()} {line:g}"
    elif m == "spread":
        label = f"{team} {line:+g}"
    else:
        label = f"{team} ML"
    pick = dict(base, source=LABEL[m], market_type=m, market=m, selection=direction.title() if total else team,
                pick=f"{label} ({base['matchup']})", probability=selected, push_probability=round(push, 7),
                raw_probability=round(first if choose_first else 1-first, 6), decision="PASS", units=0,
                decision_reason="research_only", actionability="research", probability_source=model.VERSION,
                pricing_type="unpriced", odds_source=None, market_priced=False, odds=None,
                expected_value=None, edge=None, result="pending", features=features,
                model_margin=round(margin, 3), model_total=round(points, 3),
                cfb_form=dict(version=model.VERSION, mode=mode, first=first, push=push,
                              previous=prior if m == "h2h" else None, history_current=fresh))
    if m == "h2h":
        pick.update(model_home_win_probability=probability, originator_probability=winner if choose_first else 1-winner)
    else:
        pick.update(line=line, line_source="reference" if reference else "posted_market")
        if reference:
            pick["reason"] = "Reference line only. No sportsbook price."
        else:
            pick["market_line"] = line
    if total:
        pick["direction"] = direction
    else:
        pick.update(side=side, team=team)
    if pair:
        odds, opposite = pair if choose_first else pair[::-1]
        fair = two_sided_no_vig(odds, opposite)
        required = implied(odds)
        provider, stamp = game["odds_source"], game["market_retrieved_at"]
        pick.update(odds=odds, selected_odds=odds, opposite_odds=opposite, market_priced=True,
                    market_no_vig_selected_probability=round(fair, 6), market_probability=round(fair, 6),
                    market_break_even_probability=required, expected_value=round((selected/required-1)*(1-push), 6),
                    edge=round(100*(selected-fair), 3), market_odds_provider=provider, price_source=provider,
                    pricing_type="market", odds_source="posted_market", market_retrieved_at=stamp,
                    market_updated_at=stamp, market_odds_captured_at=stamp)
        if total:
            pick.update(market_over_odds=pair[0], market_under_odds=pair[1])
        elif m == "h2h":
            pick.update(market_home_odds=pair[0], market_away_odds=pair[1])
    return pick


def publish(day, slate, coverage, previous, make_base):
    artifact = json.loads(model.FIT.read_text())
    if artifact["version"] != model.VERSION or artifact["through"] >= day:
        raise ValueError("Invalid CFB model for this slate")
    fit = artifact["fit"]
    picks, games = [], []
    for entry in slate:
        game = entry["game"]
        base = make_base(game, day, model.VERSION)
        f = dict(entry.get("form_features", entry["features"]))
        for k in ("home_line", "total_line"):
            if game.get(k) is not None:
                f["market_"+k] = game[k]
        prior = None
        fresh = not coverage.get("history_fallback")
        if previous is not None and game.get("home_line") is not None and fresh:
            vector = anchored_vector(entry["features"], game["home_line"])
            prior = min(.999, max(.001, float(previous.predict_proba([vector])[0][1])))
        projections = model.projections(fit, f)
        games.append(dict(game_id=game["game_id"], matchup=base["matchup"], start_time=game["start_time"],
                          model_margin=round(projections[0], 3), model_total=round(projections[1], 3),
                          features=f))
        for market in model.MARKETS:
            pick = forecast(base, game, f, fit, market, projections, prior, fresh)
            if pick["cfb_form"]["mode"] == "previous":
                pick["cfb_form"]["previous_features"] = entry["features"]
            picks.append(pick)
    coverage.update(staked_rows=0, reference_rows=sum(p.get("line_source") == "reference" for p in picks))
    return dict(ok=True, date=day, model="CFB Model", model_version=model.VERSION, shadow_mode=False,
                actionability="research", coverage=coverage, games=games, picks=picks,
                note=f"{len(games)} FBS games, {len(picks)} forecasts. Reference lines are for grading only.")
