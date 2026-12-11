"""Import Simulator's frozen offers and subsequent grades from its Git mainline."""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "simulator_research" / "ledger.json"
LEDGER_DIR = "data/daily-ledger"
SHARD = re.compile(r"data/daily-ledger/(\d{4}-\d{2}-\d{2})\.json")
# Simulator posts one pick per category per game. NBA, NFL, NHL and college
# basketball spreads settle on the home spread; NBA and NHL player props settle
# on the athlete's stat against the posted line.
SPREAD_CATEGORIES = frozenset({"spread", "nfl_spread", "nhl_spread", "cbb_spread"})
PROP_CATEGORIES = frozenset({"prop", "nhl_prop"})
TERMS = ("category", "date", "eventId", "title", "projectionLabel", "matchup", "tip",
         "pricedAt", "posted_at", "book", "odds", "modelProbability", "breakEven",
         "expectedReturn", "grade", "settle")


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def timestamp(value: str) -> datetime:
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError(f"Missing timezone in {value}")
    return stamp


def utc_string(stamp: datetime) -> str:
    return stamp.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def pick_key(pick: dict) -> tuple[str, str, str]:
    # Simulator allows one pick in each category per game on the given slate.
    return pick["date"], pick["category"], pick["eventId"]


def validate_offer(pick: dict, date: str) -> None:
    if any(pick.get(key) is None for key in TERMS):
        raise ValueError(f"Incomplete Simulator offer on {date}")
    category = pick["category"]
    settlement = pick["settle"]
    if pick["date"] != date or category not in SPREAD_CATEGORIES | PROP_CATEGORIES:
        raise ValueError(f"Invalid date or category on {date}")
    if pick["grade"] not in {"BET", "LEAN", "EDGE", "THIN", "TOP"}:
        raise ValueError(f"Unknown research grade for {pick_key(pick)}")
    if category in PROP_CATEGORIES:
        valid_market = (settlement["kind"] == category and settlement["side"] in {"over", "under"}
                        and settlement.get("athlete_id") and settlement.get("market")
                        and math.isfinite(settlement["line"]))
    else:
        valid_market = (settlement["kind"] == "spread" and settlement["side"] in {"home", "away"}
                        and settlement.get("home") and settlement.get("away")
                        and math.isfinite(settlement["home_spread"]))
    if not valid_market or not pick["eventId"] or not pick["book"]:
        raise ValueError(f"Unidentified market for {pick_key(pick)}")
    if not (timestamp(pick["pricedAt"]) <= timestamp(pick["posted_at"]) < timestamp(pick["tip"])):
        raise ValueError(f"Invalid source pregame times for {pick_key(pick)}")
    odds = pick["odds"]
    if (not math.isfinite(odds) or abs(odds) < 100 or not 0 <= pick["modelProbability"] <= 1
            or not 0 <= pick["breakEven"] <= 1 or not math.isfinite(pick["expectedReturn"])):
        raise ValueError(f"Invalid source price or probability for {pick_key(pick)}")


def validate_result(pick: dict, result: dict) -> None:
    outcome = result["outcome"]
    if outcome not in {"win", "loss", "push", "void"} or timestamp(result["settled_at"]) < timestamp(pick["tip"]):
        raise ValueError(f"Invalid settlement for {pick_key(pick)}")
    if outcome == "void":
        if result.get("reason") not in {"dnp", "no result"} or result.get("actual") is not None:
            raise ValueError(f"Unexplained void for {pick_key(pick)}")
    else:
        actual = result.get("actual")
        if not isinstance(actual, (float, int)) or not math.isfinite(actual):
            raise ValueError(f"Missing final margin or player stat for {pick_key(pick)}")
        settle = pick["settle"]
        diff = (actual + settle["home_spread"] if settle["kind"] == "spread"
                else actual - settle["line"])
        if settle["side"] in {"away", "under"}:
            diff = -diff
        expected = "win" if diff > 0 else "loss" if diff < 0 else "push"
        if outcome != expected:
            raise ValueError(f"Grade differs from frozen line for {pick_key(pick)}")
    odds = pick["odds"]
    payout = odds / 100 if odds > 0 else 100 / abs(odds)
    units = {"win": payout, "loss": -1, "push": 0, "void": 0}[outcome]
    if not math.isclose(result["units"], units, abs_tol=0.000051):
        raise ValueError(f"Grade differs from posted price for {pick_key(pick)}")


def include_day(rows: dict, day: dict, date: str, revision: str, committed: datetime, seen: datetime) -> None:
    if day.get("schema_version") != 1 or day.get("date") != date or not isinstance(day.get("picks"), list):
        raise ValueError(f"Invalid Simulator daily ledger at {revision} for {date}")
    for offer in day["picks"]:
        validate_offer(offer, date)
        key = pick_key(offer)
        result = offer.get("result")
        if result is not None:
            validate_result(offer, result)
        if key not in rows:
            tip = timestamp(offer["tip"])
            # posted_at can be reconstructed. The first commit containing the pick
            # is independent evidence of whether it existed before the game.
            upstream_pregame = committed < tip and result is None
            rows[key] = {
                **{field: offer[field] for field in TERMS},
                "evidence": offer.get("evidence"),
                "source_first_revision": revision,
                "source_first_committed_at": utc_string(committed),
                "source_origin": "pregame" if upstream_pregame else "retrospective",
                "first_seen_at": utc_string(seen),
                "ingestion": "pregame" if upstream_pregame and seen < tip else "after_start",
                "pickledger_units": 0,
                "result": None,
            }
        row = rows[key]
        if any(row[field] != offer[field] for field in TERMS):
            raise ValueError(f"Posted terms changed for {key} at {revision}")
        if result is not None and row["result"] != result:
            row["result"] = result
            row["result_revision"] = revision


def is_ancestor(repo: Path, older: str, newer: str) -> bool:
    return subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", older, newer],
                          capture_output=True).returncode == 0


def resume_point(repo: Path, previous: str, head: str) -> str:
    """Return the mainline commit that matches the recorded import revision.

    A history rewrite (for example a commit-identity cleanup) gives every
    commit a new hash while keeping its tree and commit time. Resume from the
    rewritten twin so the import keeps running; refuse anything else so a
    changed ledger can never be replayed silently.
    """
    if is_ancestor(repo, previous, head):
        return previous
    try:
        stamp, tree = git(repo, "show", "-s", "--format=%ct %T", previous).split()
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"Recorded Simulator revision {previous[:12]} is unavailable") from exc
    candidates = git(repo, "log", "--first-parent", "--format=%H %ct %T", head).splitlines()
    for line in candidates:
        commit, commit_stamp, commit_tree = line.split()
        if commit_stamp == stamp and commit_tree == tree:
            return commit
    raise ValueError(f"Recorded Simulator revision {previous[:12]} is not on the mainline and has no rewritten twin")


def sync(repo: Path, ref: str, output: Path) -> dict:
    if git(repo, "rev-parse", "--is-shallow-repository") == "true":
        raise ValueError("A full commit history is required to verify first publication")
    head = git(repo, "rev-parse", "--verify", f"{ref}^{{commit}}")
    ledger = json.loads(output.read_text()) if output.exists() else {
        "schema_version": 1, "source": "Simulator", "ledger_revision": None, "picks": [],
    }
    previous = ledger["ledger_revision"]
    if previous:
        previous = resume_point(repo, previous, head)
    span = f"{previous}..{head}" if previous else head
    history = git(repo, "log", "--reverse", "--first-parent", "--format=@%H %ct", "--name-only", span, "--", LEDGER_DIR)
    if not history:
        if not previous:
            raise ValueError(f"No daily ledger history at {ref}")
        return ledger

    seen = datetime.now(timezone.utc)
    rows = {pick_key(p): p for p in ledger["picks"]}
    revision = previous
    for line in history.splitlines():
        if line.startswith("@"):
            revision, epoch = line[1:].split()
            committed = datetime.fromtimestamp(int(epoch), timezone.utc)
        elif shard := SHARD.fullmatch(line):
            day = json.loads(git(repo, "show", f"{revision}:{line}"))
            include_day(rows, day, shard[1], revision, committed, seen)

    ledger.update(ledger_revision=revision, imported_at=utc_string(seen), picks=list(rows.values()))
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=output.parent, delete=False) as tmp:
        json.dump(ledger, tmp, indent=2, ensure_ascii=False, allow_nan=False)
        tmp.write("\n")
    Path(tmp.name).replace(output)
    return ledger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Local Simulator Git repository")
    parser.add_argument("--ref", default="HEAD")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = sync(args.repo, args.ref, args.output)
    print(f"Simulator research: {len(result['picks'])} picks through {result['ledger_revision'][:12]}")


if __name__ == "__main__":
    main()
