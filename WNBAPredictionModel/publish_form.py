"""Set the WNBA board before the kickoff freeze, independently of price screening."""
from datetime import datetime, timezone
import json

from WNBAPredictionModel import team_form as model
from scripts.devig import american_implied_probability as implied, two_sided_no_vig
from scripts.market_odds import _american, _attach_pick, _parse_scoreboard_event, _number
from scripts.price_clock import aware_time


def scoreboard(event):
    """Normalize ESPN's unsigned favorite spreads and require complete pairs."""
    book = _parse_scoreboard_event(event)
    if not book or book["state"] != "pre":
        return {}
    markets = book["markets"]
    prices = (event["competitions"][0].get("odds") or [{}])[0]
    home, away = (prices.get(k) or {} for k in ("homeTeamOdds", "awayTeamOdds"))
    if "spread" not in markets and _number(prices.get("spread")) is not None:
        markets["spread"] = dict(homeLine=_number(prices["spread"]), home=_american(home.get("spreadOdds")),
                                 away=_american(away.get("spreadOdds")))
    if "total" not in markets and _number(prices.get("overUnder")) is not None:
        markets["total"] = dict(line=_number(prices["overUnder"]), over=_american(prices.get("overOdds")),
                                under=_american(prices.get("underOdds")))
    if "spread" in markets:
        spread = markets["spread"]
        if home.get("favorite") is True:
            spread["homeLine"] = -abs(spread["homeLine"])
        elif away.get("favorite") is True:
            spread["homeLine"] = abs(spread["homeLine"])
    for key, market in list(markets.items()):
        sides = ("over", "under") if key == "total" else ("home", "away")
        a, b = (implied(market.get(k)) for k in sides)
        line = market.get("homeLine", market.get("line", 0))
        if (not a or not b or not .99 <= a+b <= 1.25 or market.get("draw") is not None
                or line % .5 or key == "total" and line <= 0):
            del markets[key]
    return book


def previous(picks, row, market, line):
    """Archive the older probability only on the same selection threshold."""
    for p in picks:
        if p.get("wnba_form") or (p.get("market_type") or p.get("market")) != market:
            continue
        prob = p.get("probability")
        if not isinstance(prob, (float, int)) or not 0 < prob < 1:
            continue
        if market == "totals":
            side = str(p.get("selection") or p.get("direction")).lower()
            if side not in ("over", "under") or p.get("line") != line:
                continue
            return prob if side == "over" else 1-prob
        if p.get("team") not in (row["home_name"], row["away_name"]):
            continue
        home = p["team"] == row["home_name"]
        if market == "spread" and p.get("line") != (line if home else -line):
            continue
        return prob if home else 1-prob
    return None


def forecast(row, ctx, fit, market, old, book, stamp, fresh):
    means = model.projections(fit, ctx)
    key = {"h2h": "moneyline", "spread": "spread", "totals": "total"}[market]
    prices = book.get("markets", {}).get(key)
    total = market == "totals"
    line = None
    if market == "spread":
        line = prices["homeLine"] if prices else (-4.5 if means["spread"] >= 0 else 4.5)
    elif total:
        line = prices["line"] if prices else 160.5
    raw, push = model.predict(fit, means, market, line)
    prior = previous(old, row, market, line)
    probability, mode = raw, "retrained"
    if market == "h2h" and prior is not None:
        probability, mode = prior, "previous"
    if total and prices:
        fair = two_sided_no_vig(prices["over"], prices["under"])
        probability, mode = (raw+fair)/2, "blend"
    first = probability >= .5
    p = round(probability if first else 1-probability, 4)
    h, a = row["home_name"], row["away_name"]
    team = h if first else a
    direction = "over" if first else "under"
    if market == "spread" and not first:
        line = -line
    if total:
        label = f"{direction.title()} {line:.1f}"
    elif market == "spread":
        label = f"{team} {line:+.1f}"
    else:
        label = f"{team} ML"
    matchup = f"{a} @ {h}"
    pick = dict(source="WNBA Model", sport="WNBA", league="WNBA", date=row["day"],
                game_id=row["event"], espn_event_id=row["event"], home_team=h, away_team=a,
                start_time=row["start"], game_start_time=row["start"], matchup=matchup,
                season_type="postseason" if row["playoffs"] else "regular",
                market_type=market, market=market, line=line, pick=f"{label} ({matchup})",
                probability=p, push_probability=round(push, 6), units=0, decision="PASS", result="pending",
                odds=None, market_priced=False, calibration_excluded=True,
                feature_snapshot=ctx, projected_total=round(means["totals"], 2),
                wnba_form=dict(version=model.VERSION, mode=mode, first=raw, push=push, previous=prior,
                               home_margin=round(means["spread"], 2), history_current=fresh))
    if total:
        pick.update(direction=direction, selection=direction.title())
    else:
        pick.update(team=team, side="home" if first else "away", selection=team)
    if prices:
        _attach_pick(pick, book, bucket_key="wnba", captured_at=stamp)
        required = implied(pick["odds"])
        pick.update(line_source="posted_market", market_break_even_probability=required,
                    expected_value=round((p/required-1)*(1-push), 6))
    elif line is not None:
        pick.update(line_source="reference", reason="Reference line only. No posted price.")
    return pick


def publish(bucket, day, events, history, now, *, fresh=True):
    artifact = json.loads(model.FIT.read_text())
    if day <= artifact["through"] or artifact["version"] != model.VERSION:
        raise ValueError("Invalid WNBA fit for this date")
    old = list(bucket.get("picks") or [])
    targets, books = [], {}
    for event in events:
        # Legacy parser rows have no clock. Omit regenerated live/final
        # matchups so the daily cache merge retains the actual pregame call.
        start = aware_time(event.get("date"))
        if start and (start <= now or event["status"]["type"].get("state") in {"in", "post"}):
            teams = {t["homeAway"]: t["team"]["displayName"] for t in event["competitions"][0]["competitors"]}
            old = [p for p in old if (p.get("home_team"), p.get("away_team")) != (teams["home"], teams["away"])]
            continue
        row = model.game(event, final=False)
        if not row or row["day"] != day or aware_time(row["start"]) <= now or row["event"] in books:
            continue
        targets.append(row)
        books[row["event"]] = scoreboard(event)
    if not targets:
        bucket["picks"] = old
        return 0
    output = []
    stamp = now.isoformat().replace("+00:00", "Z")
    for row, ctx in model.walk(history, targets):
        relevant = [p for p in old if p.get("home_team") == row["home_name"] and p.get("away_team") == row["away_name"]]
        old = [p for p in old if p not in relevant]
        for m in model.MARKETS:
            output.append(forecast(row, ctx, artifact["fit"], m, relevant, books[row["event"]], stamp, fresh))
    bucket.update(ok=True, date=day, picks=old+output, team_form_version=model.VERSION)
    bucket.pop("note", None)
    return len(output)


def refresh(payload):
    day = payload["date"]
    bucket = payload["models"].get("wnba")
    if not isinstance(bucket, dict) or day < model.START or not "04" <= day[5:7] <= "11":
        return
    try:
        history = model.scores()
        fresh = True
        backups = {}
        try:
            for year in range(max(2027, int(day[:4])-1), int(day[:4])+1):
                season = model.schedule(str(year))
                if not season:
                    raise ValueError("Empty WNBA season")
                for event in season:
                    if (row := model.game(event)) and row["day"] < day:
                        history.append(row)
                    elif (row := model.game(event, final=False)) and row["day"] == day:
                        # The season response is schedule-only for this purpose.
                        comp = dict(event["competitions"][0], odds=[])
                        backups[row["event"]] = dict(event, competitions=[comp])
        except Exception as exc:
            print(f"[wnba] recent results incomplete: {exc}")
            fresh = False
        try:
            events = model.schedule(day.replace("-", ""))
        except Exception as exc:
            if not backups:
                raise
            print(f"[wnba] using season schedule without odds: {exc}")
            events = []
        seen = {str(e["id"]) for e in events}
        events = events + [e for key, e in backups.items() if key not in seen]
        now = datetime.now(timezone.utc)
        count = publish(bucket, day, events, history, now, fresh=fresh)
        if count:
            payload["generatedAt"] = payload["updatedAt"] = now.isoformat().replace("+00:00", "Z")
            print(f"[wnba] {count} forecasts, recent results available={fresh}")
    except Exception as exc:
        print(f"::warning title=WNBA fit unavailable::Keeping previous generator output. {exc}")
