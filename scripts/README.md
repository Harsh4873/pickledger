# Automation Scripts

The active production automation uses GitHub Actions plus local Codex morning and afternoon upchecks, and writes committed JSON for the static GitHub Pages viewer.

| Script | Purpose |
| --- | --- |
| `refresh_model_cache.py` | Runs selected model directories, including NBA Summer League during the summer slate, and writes dated model-cache JSON. |
| `nfl_staking_approval.py` | NFL freeze/holdout status. Writes `staking_approvals.json` only when the unused holdout clears `_approved()`. |
| `refresh_external_feeds.py` | Refreshes sport-specific SportyTrader, SportsGambler, Scores24NBASummer, Scores24WNBA, Scores24MLB, Scores24FIFAWorldCup, and Scores24CFB cache buckets. |
| `merge_model_cache_payload.py` | Merges model output while preserving other buckets and grades. |
| `merge_external_feed_cache_payload.py` | Merges feed output while preserving model buckets and grades. |
| `build_player_prop_market_history.py` | Backfills immutable posted player-prop markets and final outcomes for season training (MLB, WNBA, NFL, CFB). |
| `build_player_prop_outcome_history.py` | Builds compact roster-aware MLB/WNBA/NFL/CFB game outcomes and workload features. |
| `train_player_prop_consensus_ml.py` | Trains the four season/history models. A market is published only if a rule chosen on one two-week window wins 70% and profits at the posted prices on the next. |
| `archive_player_prop_snapshot.py` | Freezes every published prop slate so later refreshes cannot rewrite its measured record. |
| `auto_grade_picks.py` | Grades completed games through ESPN and rebuilds the universal outcome ledger. |
| `settlement_support.py` | Keeps MLS total/handicap settlement restricted to verified whole and half goal lines. |
| `rebuild_pick_outcome_ledger.py` | Deduplicates all model and player-prop picks into daily shards in `data/calibration/outcome_ledger/`. |
| `train_pick_calibration.py` | Evaluates a shrinkage-based probability calibrator against the active champion. |
| `pick_calibration.py` | Preserves immutable pregame snapshots and applies the promoted calibrator to refresh payloads. |
| `team_prop_pregame_ledger.py` | Loads ordered certified history from daily shards; migrate with `python -m scripts.team_prop_pregame_ledger --migrate`. |
| `check_data_file_sizes.py` | Checks Git-visible `data/**/*.json` against 50 MB and team ledger shards against 10 MB before publication. |
| `cache_manifest.py` | Maintains `data/model_cache/index.json` for the static frontend. |
| `scrapers/scores24_publish_local.sh` | Mac wrapper for `scrapers/scores24_publish.sh` (Scores24 blocks GitHub-hosted runner IPs). |
| `scrapers/scores24_publish.sh` | Portable Scores24 publisher for local Mac or Cursor Cloud automations. |

Production refresh workflows pass `--skip-firestore`; committed JSON is the source of truth.

MLS .25/.75 total and handicap lines are research only. A quarter line splits the
stake between adjacent whole and half lines, so a final score can produce a
half win or half loss. The current grader stores only win/loss/push, and the
frozen ROI and calibration gates treat those labels as one binary wager. The
cache grader therefore leaves these results pending, records
`unsupported_fractional_settlement`, and excludes them from calibration and
frozen staking evidence. To enable them, the grader must retain the matched
official final score and selected line, record split-stake profit and partial
outcome, and teach the evaluators to score those returns without treating them
as full binary wins or losses. Whole and half goal lines keep the existing
win/loss/push path.

Useful local checks:

```bash
python3 scripts/auto_grade_picks.py
python3 scripts/rebuild_pick_outcome_ledger.py
python3 scripts/train_pick_calibration.py
python3 scripts/nfl_staking_approval.py --output /tmp/nfl-staking-status.json
python3 -m pytest tests/smoke/test_static_viewer.py -q
```

The outcome ledger lives in `data/calibration/outcome_ledger/`. Its index stores
the original root metadata, including schema and summary, and lists daily JSON
arrays with one compact record per line. Readers use
`scripts.outcome_ledger_store.load_outcome_ledger`; writers use
`write_outcome_ledger`. Records retain canonical `(date, model_key, id)` order.
Days exceeding 8 MB split into numbered parts; the repository size check caps
each shard at 10 MB. No sequence wrapper is needed.

Migrate a legacy monolith with `python -m scripts.outcome_ledger_store --migrate`.
Add `--merge-from ROOT` to union a saved repository's ledger, preserving current
settled rows and grader retractions. Both commands are idempotent. Reads also
union a late legacy file with indexed shards; successful writes remove the
monolith after installing the shards and index. Missing or corrupt indexed
history raises an error. Rebuilds remain authoritative replacements; publication
retries explicitly merge their saved output with current history before writing.

The scorecard keeps its historical `outcome_ledger.json` source identifier for
compatibility while reading through the store. Calibration state and player-prop
training fingerprints depend on counts or logical training rows, not shard paths.
