"""Publish regular-season MLB forecasts, independently of quote availability."""
from datetime import date, datetime, timedelta, timezone
import json

from MLBPredictionModel import run_form as model
from scripts.devig import american_implied_probability as implied
from scripts.market_odds import _attach_pick, _names_match, _norm, fetch_market_odds_for_date
from scripts.price_clock import aware_time

SOURCES = {"mlb_new": "MLB Model", "mlb_first_five": "MLB First Five", "mlb_team_total": "MLB Team Total"}
SIDES = {"h2h", "spread", "f5_side"}


def line_for(m, markets, old, home, favored):
    """Return home spread or total. Reference lines can be graded but never priced."""
    if m in ("h2h", "f5_side"):
        return None, False
    if m == "spread":
        line = (markets.get("spread") or {}).get("homeLine")
        if line in (-1.5, 1.5):
            return line, False
        return -1.5 if favored else 1.5, True
    if m == "totals":
        line = (markets.get("total") or {}).get("line")
        if line and line > 0 and not line % .5:
            return line, False
    else:
        choices = (markets.get("f5_totals") if m == "f5_total" else
                   (markets.get("team_totals") or {}).get("home" if home else "away")) or {}
        lines = [k for k, pair in choices.items() if k > 0 and not k % .5 and pair.get("over") and pair.get("under")]
        if lines:
            def rank(k):
                pair = choices[k]
                return k != old.get("line"), abs(implied(pair["over"]) - implied(pair["under"])), k
            return min(lines, key=rank), False
    return (8.5 if m == "totals" else 4.5), True


def earlier(old, m, line, h, a):
    prob = old.get("probability")
    if not isinstance(prob, (int, float)) or not 0 < prob < 1 or old.get("line") != line:
        return None, None
    if m in SIDES:
        team = old.get("team")
        if not team or sum((" "+name).endswith(" "+team) for name in (h, a)) != 1:
            return None, None
        return prob, (" "+h).endswith(" "+team)
    direction = str(old.get("direction") or old.get("pick") or "").lower().split(" ")[0]
    return (prob, direction == "over") if direction in ("over", "under") else (None, None)


def forecast(heads, ctx, base, m, home, old, event, stamp):
    h, a = base["home_team"], base["away_team"]
    markets = event.get("markets", {})
    line, reference = line_for(m, markets, old, home, model.predict(heads, ctx, "h2h")[0] >= .5)
    raw, push = model.predict(heads, ctx, m, line, home)
    prior, previous_first = earlier(old, m, line, h, a)
    first, p, mode = raw >= .5, raw, "retrained"
    if prior is not None and m in ("h2h", "totals"):
        current = prior if previous_first else 1-prior
        if m == "h2h":
            first, p, mode = previous_first, current, "previous"
        else:
            p, mode = (current + raw)/2, "blend"
            first = p >= .5
    probability = round(p if first else 1-p, 4)
    team = (h if first else a) if m in SIDES else (h if home else a) if m == "team_total" else ""
    direction = "" if m in SIDES else "over" if first else "under"
    if m == "spread" and not first:
        line = -line
    if m == "spread":
        text = f"{team} {line:+g}"
    elif m in SIDES:
        text = team + (" F5 ML" if m == "f5_side" else " ML")
    else:
        text = f"{direction.title()} {line:g}"
        if m == "team_total":
            text = f"{team} Team Total {text}"
        if m == "f5_total":
            text += " F5"
    key = model.BUCKET[m]
    if key == "mlb_new":
        text += f" ({base['matchup']})"
    pick = dict(base, pick=text, source=SOURCES[key], market=m, market_type=m, team=team,
                side=("home" if team == h else "away") if team else "", direction=direction, line=line,
                line_source="reference" if reference else "posted_market" if line is not None else None,
                probability=probability, push_probability=round(push, 6), odds=None, market_priced=False,
                decision="PASS", units=0, result="pending", calibration_excluded=True,
                mlb_form=dict(version=model.VERSION, first=raw, push=push, previous=prior,
                              previous_first=previous_first, mode=mode))
    pick["feature_snapshot"] = dict(home_form=ctx[0], away_form=ctx[1], park=ctx[2],
                                    model=model.VERSION, previous=prior, previous_first=previous_first)
    pick["id"] = f"mlb-{base['game_id']}-{m}-{pick['side']}-{direction}-{line}"
    if m == "team_total":
        pick["selection"] = f"{team} {direction}"
    if event.get("eventId"):
        pick["mlb_scoreboard_id"] = event["eventId"]
    money = markets.get("f5_moneyline" if m == "f5_side" else "moneyline") or {}
    if event and not reference and not (m in ("h2h", "f5_side") and money.get("draw") is not None):
        _attach_pick(pick, event, bucket_key=key, captured_at=stamp)
    if pick["market_priced"]:
        required = implied(pick["odds"])
        pick.update(market_break_even_probability=required, expected_value=round((probability/required-1)*(1-push), 6))
    elif reference:
        pick["reason"] = "Reference line only. No posted price."
    return pick


def publish(models, day, games, book, history, now):
    fit = json.loads(model.FIT.read_text())
    if fit["version"] != model.VERSION or day <= fit["through"]:
        raise ValueError("MLB fit does not precede the requested slate")
    state = {}
    cutoff = str(date.fromisoformat(day) - timedelta(days=2))
    for row in sorted(history):
        if row[0] <= cutoff:
            model.observe(state, row)
    output = {k: list(models[k].get("picks") or []) for k in SOURCES if k in models}
    stamp = now.isoformat().replace("+00:00", "Z")
    count = 0
    for g in games:
        if (g["gameType"] != "R" or g["officialDate"] != day or g.get("resumedFrom")
                or g["status"]["abstractGameState"] != "Preview"
                or g["status"]["detailedState"] in ("Cancelled", "Postponed")
                or not (start := aware_time(g["gameDate"])) or start <= now):
            continue
        row = model.game_row(g)
        ctx = model.context(state, row)
        h, a = (g["teams"][s]["team"]["name"] for s in ("home", "away"))
        base = dict(sport="MLB", date=day, game_id=row[1], game_start_time=row[2], start_time=row[2],
                    home_team=h, away_team=a, matchup=f"{a} @ {h}", season_type="regular")
        matches = [e for e in book if aware_time(e.get("startTime")) == start
                   and _names_match(_norm(h), e["homeNames"]) and _names_match(_norm(a), e["awayNames"])]
        event = matches[0] if len(matches) == 1 else {}
        for m, key in model.BUCKET.items():
            if key not in output:
                continue
            for home in ([True, False] if m == "team_total" else [True]):
                candidates = [p for p in output[key] if (p.get("market") or p.get("market_type")) == m
                              and p.get("home_team") == h and p.get("away_team") == a
                              and (str(p["game_id"]) == row[1] if p.get("game_id") else
                                   aware_time(p.get("game_start_time") or p.get("start_time")) == start)
                              and (m != "team_total" or p.get("team") == (h if home else a))]
                old = candidates[0] if len(candidates) == 1 else {}
                for p in candidates:
                    output[key].remove(p)
                output[key].append(forecast(fit["heads"], ctx, base, m, home, old, event, stamp))
                count += 1
    if count:
        for key, picks in output.items():
            models[key].update(ok=True, picks=picks, date=day, run_form_version=model.VERSION)
    return count


def refresh(payload):
    """Keep legacy buckets intact on a schedule failure. Reuse the MLB book downstream."""
    day, models = payload["date"], payload["models"]
    if day < model.START or not "03" <= day[5:7] <= "10" or not SOURCES.keys() & models.keys():
        return None
    try:
        games = model.schedule(day, day)
        if not games:
            return None
        history = model.read_scores()
        cutoff = str(date.fromisoformat(day) - timedelta(days=2))
        start = max(model.START, str(int(day[:4])-1)+"-03-01")
        if start <= cutoff:
            try:
                recent = model.schedule(start, cutoff)
                history += [row for g in recent if (row := model.final(g))]
            except Exception as exc:
                print(f"[mlb-form] using frozen history: {exc}")
        try:
            book = fetch_market_odds_for_date(day, ["MLB"]).get("MLB", [])
        except Exception as exc:
            print(f"[mlb-form] no MLB prices: {exc}")
            book = []
        now = datetime.now(timezone.utc)
        count = publish(models, day, games, book, history, now)
        if count:
            payload["generatedAt"] = payload["updatedAt"] = now.isoformat().replace("+00:00", "Z")
            print(f"[mlb-form] published {count} pregame forecasts")
        return book
    except Exception as exc:
        print(f"::warning title=MLB form unavailable::Keeping original predictions. {exc}")
        return None
