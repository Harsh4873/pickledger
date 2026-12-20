"""Tie NBA New's winner pick to one shared game margin.

NBA New used to publish a winner probability from one layer of the model and a
projected margin from another, and Simulator posts its own NBA spread pick from
simulated margins. The three could disagree on the same game: Simulator would
take a team at +4.5 because it projected that team to lose narrowly, while NBA
New called the same team to win outright at 60%.

This module gives every NBA New winner row one home margin:

* A fitted score differential for the current season, falling back to
  NBA New's original projection when training coverage is unavailable.
  The margin is averaged with Simulator's projected margin when
  Simulator posted a spread for the same game (both were about equally accurate
  on the 29 settled games they shared, 12.5 RMSE, and the average was best).
* The winner is the side that margin favours. When that lands on the other
  side from Simulator's own projection, the models disagree about who wins:
  the row shows Simulator's side as a coin flip and is a PASS. Either way the
  winner row and Simulator's spread pick can no longer point at opposite teams.
* The win probability is read from the same margin, Phi(margin / 12.5), so the
  winner probability always agrees with the projected spread.

A second step runs after real prices attach. NBA New's own probability scored
worse than the no-vig market on 290 graded games (Brier 0.220 vs 0.206), and
its conviction-only BET/LEAN rule lost 8.8% on held-out games. The price check
therefore leans on the market: the call is the margin probability blended with
the no-vig price (model weight 0.25 on the log-odds scale), and a row is only a
BET or LEAN when that blend still beats the price's break-even. A margin that
sits more than 12 points of probability away from the price is treated as the
model being wrong and passed.

Both steps are idempotent: they always restart from NBA New's original output,
stored on the row the first time, and never touch a game that has started.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from NBAPredictionModel import score_margin
from scripts.price_clock import observed_quote_timing

REPO_ROOT = Path(__file__).resolve().parents[1]
SIMULATOR_LEDGER = REPO_ROOT / "data" / "simulator_research" / "ledger.json"

NBA_MARGIN_SD = 12.5
NBA_MODEL_WEIGHT = 0.25
NBA_MAX_PRICE_GAP = 0.12
NBA_LEAN_EDGE = 0.0
NBA_BET_EDGE = 0.03
NBA_MAX_UNITS = 1.0
LINK_VERSION = "nba-shared-margin-v2"

# Simulator writes ESPN abbreviations; NBA New writes team nicknames.
NBA_ABBREVIATIONS = {
    "ATL": "Hawks", "BOS": "Celtics", "BKN": "Nets", "CHA": "Hornets", "CHI": "Bulls", "CLE": "Cavaliers",
    "DAL": "Mavericks", "DEN": "Nuggets", "DET": "Pistons", "GS": "Warriors", "GSW": "Warriors", "HOU": "Rockets",
    "IND": "Pacers", "LAC": "Clippers", "LAL": "Lakers", "MEM": "Grizzlies", "MIA": "Heat", "MIL": "Bucks",
    "MIN": "Timberwolves", "NO": "Pelicans", "NOP": "Pelicans", "NY": "Knicks", "NYK": "Knicks", "OKC": "Thunder",
    "ORL": "Magic", "PHI": "76ers", "PHX": "Suns", "POR": "Trail Blazers", "SAC": "Kings", "SA": "Spurs",
    "SAS": "Spurs", "TOR": "Raptors", "UTAH": "Jazz", "UTA": "Jazz", "WSH": "Wizards", "WAS": "Wizards",
}
_PROJECTION = re.compile(r"^Model spread (\S+) ([+-]?\d+(?:\.\d+)?|PK)$")
_ORIGINAL_FIELDS = ("team", "pick", "predicted_spread", "probability")


def _norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().lower()


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _american(value: Any) -> int | None:
    number = _number(value)
    if number is None or number == 0 or -100 < number < 100:
        return None
    return int(number)


def break_even(odds: int) -> float:
    return 100 / (odds + 100) if odds > 0 else -odds / (-odds + 100)


def _phi(value: float) -> float:
    return 0.5 * (1 + math.erf(value / math.sqrt(2)))


def _logit(probability: float) -> float:
    probability = min(max(probability, 1e-6), 1 - 1e-6)
    return math.log(probability / (1 - probability))


def _sigmoid(value: float) -> float:
    return 1 / (1 + math.exp(-value))


def margin_probability(home_margin: float, sd: float = NBA_MARGIN_SD) -> float:
    """Home team's win probability from a projected home margin."""
    return _phi(home_margin / sd)


def blended_probability(model_probability: float, no_vig: float, weight: float = NBA_MODEL_WEIGHT) -> float:
    return _sigmoid(weight * _logit(model_probability) + (1 - weight) * _logit(no_vig))


def _parse_time(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        stamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return stamp if stamp.tzinfo else None


def _is_nba_new_winner_row(pick: Any) -> bool:
    return (
        isinstance(pick, dict)
        and str(pick.get("source") or "") == "NBA New"
        and " ML (" in str(pick.get("pick") or "")
        and bool(pick.get("home_team")) and bool(pick.get("away_team"))
    )


def _started(pick: Mapping[str, Any], now: datetime) -> bool:
    start = _parse_time(pick.get("game_start_time") or pick.get("start_time"))
    return start is not None and start <= now


def _settled(pick: Mapping[str, Any]) -> bool:
    return str(pick.get("result") or "").strip().lower() in {"win", "loss", "push"}


def _game_key(home: Any, away: Any, start: Any) -> tuple[str, str, str]:
    return _norm(home), _norm(away), str(start or "")[:10]


def load_simulator_margins(path: Path = SIMULATOR_LEDGER) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Simulator's projected home margin for each NBA game it posted a spread on."""
    try:
        ledger = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return simulator_margins(ledger.get("picks") or [])


def simulator_margins(picks: Iterable[Any]) -> dict[tuple[str, str, str], dict[str, Any]]:
    margins: dict[tuple[str, str, str], dict[str, Any]] = {}
    for pick in picks:
        if not isinstance(pick, dict) or pick.get("category") != "spread":
            continue
        settle = pick.get("settle") or {}
        match = _PROJECTION.match(str(pick.get("projectionLabel") or ""))
        home = NBA_ABBREVIATIONS.get(str(settle.get("home") or ""))
        away = NBA_ABBREVIATIONS.get(str(settle.get("away") or ""))
        if not match or not home or not away:
            continue
        projected = 0.0 if match.group(2) == "PK" else float(match.group(2))
        # A projected spread of -3 for a team means that team wins by 3.
        home_margin = -projected if match.group(1) == settle.get("home") else projected
        key = _game_key(home, away, pick.get("tip"))
        previous = margins.get(key)
        # Simulator can repost a game; the newest posting is its current view.
        if previous is None or str(pick.get("posted_at") or "") >= str(previous.get("posted_at") or ""):
            margins[key] = {
                "home_margin": home_margin,
                "title": str(pick.get("title") or ""),
                "projection": str(pick.get("projectionLabel") or ""),
                "posted_at": str(pick.get("posted_at") or ""),
            }
    return margins


def _original(pick: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(pick.get("nba_new_original"), dict):
        pick["nba_new_original"] = {field: pick.get(field) for field in _ORIGINAL_FIELDS}
    return pick["nba_new_original"]


def _select_side_prices(pick: dict[str, Any]) -> None:
    """Point the side-specific price fields at the current team, from the stored home/away pair."""
    home_odds, away_odds = _american(pick.get("market_home_odds")), _american(pick.get("market_away_odds"))
    for field in ("selected_odds", "opposite_odds", "market_no_vig_selected_probability", "market_implied_probability"):
        pick.pop(field, None)
    if home_odds is None or away_odds is None:
        pick.update(odds=None, market_priced=False)
        return
    is_home = _norm(pick.get("team")) == _norm(pick.get("home_team"))
    selected, opposite = (home_odds, away_odds) if is_home else (away_odds, home_odds)
    pick["selected_odds"], pick["opposite_odds"] = selected, opposite
    if pick.get("market_priced") is True or pick.get("assumed_odds_replaced") is True:
        pick["odds"] = selected
    fair = break_even(selected) / (break_even(selected) + break_even(opposite))
    pick["market_no_vig_selected_probability"] = round(fair, 6)


def link_nba_winner_to_margin(
    payload: dict[str, Any],
    simulator: Mapping[tuple[str, str, str], Mapping[str, Any]] | None = None,
    *,
    now: datetime | None = None,
    fit_context: tuple | None = None,
) -> dict[str, int]:
    """Set each upcoming NBA New winner row from the shared margin. Runs before prices attach."""
    clock = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    simulator = load_simulator_margins() if simulator is None else simulator
    bucket = (payload.get("models") or {}).get("nba")
    summary = {"linked": 0, "with_simulator": 0, "flipped": 0, "duplicates_dropped": 0}
    if not isinstance(bucket, dict) or not isinstance(bucket.get("picks"), list):
        return summary
    for pick in bucket["picks"]:
        if not _is_nba_new_winner_row(pick) or _started(pick, clock) or _settled(pick):
            continue
        original = _original(pick)
        nba_margin = _number(original.get("predicted_spread"))
        home, away = str(pick["home_team"]), str(pick["away_team"])
        original_team = str(original.get("team") or pick.get("team") or "")
        day = pick.get("date") or payload.get("date")
        model, played = score_margin.for_slate(day) if fit_context is None else fit_context
        estimate = score_margin.projection(model, played, day, home, away)
        if not estimate and nba_margin is None:
            continue
        # Keep monthly fits identifiable in the model and staking ledgers.
        version = str(pick.get("prediction_model_version") or "").split(":fit-")[0]
        if version:
            pick["prediction_model_version"] = version + (":fit-" + estimate["fit_id"] if estimate else "")
        if estimate:
            pick["nba_margin_fit"] = estimate
            nba_home_margin = estimate["home_margin"]
        else:
            pick.pop("nba_margin_fit", None)
            nba_home_margin = nba_margin if _norm(original_team) == _norm(home) else -nba_margin
        sim = simulator.get(_game_key(home, away, pick.get("game_start_time") or pick.get("start_time")))
        if sim and sim.get("posted_at"):
            posted = _parse_time(sim["posted_at"])
            if posted is None or posted > clock:
                sim = None
        sim_home_margin = _number(sim.get("home_margin")) if sim else None
        home_margin = nba_home_margin if sim_home_margin is None else (nba_home_margin + sim_home_margin) / 2
        # When the shared margin lands on the other side from Simulator's own
        # projection, the two models disagree about who wins: the row shows
        # Simulator's side as a coin flip and the price check makes it a PASS,
        # so the winner row can never contradict Simulator's spread pick.
        split = sim_home_margin is not None and sim_home_margin != 0 and (home_margin > 0) != (sim_home_margin > 0)
        if split:
            team = home if sim_home_margin > 0 else away
            team_margin, probability = 0.0, 0.5
        else:
            if home_margin == 0:
                team = original_team or home
            else:
                team = home if home_margin > 0 else away
            team_margin = home_margin if team == home else -home_margin
            probability = margin_probability(team_margin)
        flipped = _norm(team) != _norm(pick.get("team"))
        matchup = f"{away} @ {home}"
        pick.update(
            team=team,
            pick=f"{team} ML ({matchup})",
            matchup=pick.get("matchup") or matchup,
            predicted_spread=round(team_margin, 2),
            margin_probability=round(probability, 4),
            probability=round(probability, 4),
            prob=round(probability, 4),
            shared_margin={
                "version": score_margin.VERSION if estimate else LINK_VERSION,
                "home_margin": round(home_margin, 2),
                "nba_new_home_margin": round(nba_home_margin, 2),
                "simulator_home_margin": None if sim_home_margin is None else round(sim_home_margin, 2),
                "simulator_spread_pick": sim.get("title") if sim else None,
                "simulator_projection": sim.get("projection") if sim else None,
                "margin_sd": NBA_MARGIN_SD,
                "models_split_on_winner": split,
            },
        )
        if "raw_probability" in pick:
            pick["raw_probability"] = round(probability, 6)
        if flipped:
            _select_side_prices(pick)
            # The stored first-publication snapshot describes the other team.
            # The new side is a new selection and gets its own snapshot.
            pick.pop("pregame_snapshot", None)
            summary["flipped"] += 1
        summary["linked"] += 1
        summary["with_simulator"] += sim_home_margin is not None
    summary["duplicates_dropped"] = _drop_stale_duplicates(bucket, clock)
    return summary


def _drop_stale_duplicates(bucket: dict[str, Any], clock: datetime) -> int:
    """Keep one upcoming winner row per game: a side change must not leave the old side published."""
    newest: dict[tuple[str, str, str], tuple[str, int]] = {}
    picks = bucket["picks"]
    for index, pick in enumerate(picks):
        if not _is_nba_new_winner_row(pick) or _started(pick, clock) or _settled(pick):
            continue
        key = _game_key(pick["home_team"], pick["away_team"], pick.get("game_start_time") or pick.get("start_time"))
        stamp = str((pick.get("certification_timing") or {}).get("data_as_of") or "")
        if key not in newest or stamp >= newest[key][0]:
            newest[key] = (stamp, index)
    keep = {index for _, index in newest.values()}
    kept: list[Any] = []
    dropped = 0
    for index, pick in enumerate(picks):
        if (_is_nba_new_winner_row(pick) and not _started(pick, clock) and not _settled(pick)
                and index not in keep):
            dropped += 1
            continue
        kept.append(pick)
    # In place: the top-level alias of this bucket shares the same list.
    picks[:] = kept
    return dropped


def price_check_nba_winner(payload: dict[str, Any], *, now: datetime | None = None) -> dict[str, int]:
    """Decide BET / LEAN / PASS for each upcoming NBA New winner row at its attached price."""
    clock = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    bucket = (payload.get("models") or {}).get("nba")
    summary = {"checked": 0, "bet": 0, "lean": 0, "passed": 0, "no_price": 0}
    if not isinstance(bucket, dict):
        return summary
    for pick in bucket.get("picks") or []:
        if not _is_nba_new_winner_row(pick) or _started(pick, clock) or _settled(pick):
            continue
        if not isinstance(pick.get("shared_margin"), dict):
            continue
        summary["checked"] += 1
        probability = _number(pick.get("margin_probability", pick.get("probability")))
        selected = _american(pick.get("selected_odds"))
        opposite = _american(pick.get("opposite_odds"))
        decision, units, reason, blended, edge = "PASS", 0.0, "", None, None
        invalid_quote = pick.get("nba_margin_fit") and (
            _american(pick.get("odds")) != selected or pick.get("odds_source") != "posted_market"
            or observed_quote_timing(pick, published_at=clock,
                                     start_at=pick.get("game_start_time") or pick.get("start_time")))
        if probability is None or selected is None or opposite is None or pick.get("market_priced") is not True or invalid_quote:
            reason = "price_check:no_two_sided_price"
            summary["no_price"] += 1
        else:
            fair = break_even(selected) / (break_even(selected) + break_even(opposite))
            blended = round(blended_probability(probability, fair), 4)
            # Keep the linked side. A disagreement on the winning side is
            # a toss-up forecast, never an edge at the underdog price.
            edge = blended - break_even(selected)
            if pick["shared_margin"].get("models_split_on_winner"):
                reason = "price_check:models_split_on_winner"
            elif blended <= 0.5:
                reason = "price_check:market_opposes_winner"
            elif abs(probability - fair) > NBA_MAX_PRICE_GAP:
                reason = "price_check:model_too_far_from_price"
            elif edge >= NBA_BET_EDGE:
                decision, reason = "BET", "price_check:positive_expected_value"
            elif edge > NBA_LEAN_EDGE:
                decision, reason = "LEAN", "price_check:positive_expected_value"
            else:
                reason = "price_check:no_positive_expected_value"
            if decision != "PASS":
                # The stake policy sets the final size later; this is the model's own ask.
                units = NBA_MAX_UNITS if decision == "BET" else NBA_MAX_UNITS / 2
        # Publish the estimate used at the price check. The original model,
        # margin forecast and two-sided baseline remain independently auditable.
        if probability is not None:
            forecast = probability if blended is None else max(0.5, blended)
            if pick["shared_margin"].get("models_split_on_winner"):
                forecast = 0.5
            pick.pop("calibration", None)
            pick.update(probability=forecast, prob=forecast, raw_probability=probability,
                        calibrated_probability=forecast, calibration_excluded=True,
                        probability_source="linked_margin" if blended is None else pick["shared_margin"].get("version", LINK_VERSION),
                        edge=None if blended is None else round((forecast - break_even(selected)) * 100, 2))
        pick.update(
            decision=decision,
            units=units if decision != "PASS" else 0,
            decision_basis="shared_margin_price_check",
            decision_reason=reason,
            market_blended_probability=None if blended is None else round(blended, 4),
            price_check_edge=None if edge is None else round(edge * 100, 2),
        )
        # Every field that later steps or the site read as "the model's call"
        # must say the same thing, or a stale BET from an earlier refresh
        # survives on a row that is now a PASS.
        for field in ("raw_decision", "raw_units"):
            if field in pick:
                pick[field] = pick["decision"] if field == "raw_decision" else pick["units"]
        pick["source_decision"] = decision
        pick["source_units"] = pick["units"]
        pick["source_decision_reason"] = reason
        if decision == "PASS":
            for field in ("shadow_decision", "shadow_units", "staking_policy"):
                pick.pop(field, None)
        else:
            pick["shadow_decision"] = decision
            pick["shadow_units"] = pick["units"]
        summary[{"BET": "bet", "LEAN": "lean"}.get(decision, "passed")] += 1
    return summary
