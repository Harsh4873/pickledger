from datetime import datetime, timezone

from scripts.auto_grade_picks import grade_payload
from scripts.football_prop_results import final_box, football_grade


def test_final_box_requires_event_match_and_settles_only_reported_stats():
    start = "2026-09-24T20:00:00Z"
    sections = [{"name": "receiving", "labels": ["REC", "YDS"], "athletes": [
        {"athlete": {"id": "42"}, "stats": ["1", "-2"]},
        {"athlete": {"id": "43"}, "stats": ["0", "0"]},
        {"athlete": {"id": "44"}, "didNotPlay": True, "stats": []},
    ]}]
    game = {"id": "123", "date": start, "status": {"type": {"completed": False, "name": "STATUS_FINAL"}}}
    summary = {"header": {"id": "123", "competitions": [game]},
               "boxscore": {"players": [{"statistics": sections}, {"statistics": [{"name": "receiving"}]}]}}
    assert final_box(summary, "123") is None
    game["status"]["type"]["completed"] = True
    assert final_box(summary, "124") is None
    boxes = {"NFL": {"123": final_box(summary, "123")}}
    pick = {"sport": "NFL", "game_id": "123", "player_id": "42", "stat_key": "receiving_yards",
            "selection": "Under", "line": 0, "decision": "PASS", "units": 0, "baseline_only": True}
    assert football_grade(pick, boxes) == ("win", -2)
    assert football_grade({**pick, "selection": "Over"}, boxes) == ("loss", -2)
    assert football_grade({**pick, "player_id": "43"}, boxes) == ("push", 0)
    assert football_grade({**pick, "player_id": "44"}, boxes) == ("void", None)
    assert football_grade({**pick, "player_id": "45"}, boxes) == ("pending", None)
    assert football_grade({**pick, "stat_key": "rushing_yards"}, boxes) == ("pending", None)
    assert football_grade(pick, boxes, datetime(2026, 9, 24, 20, tzinfo=timezone.utc)) == ("pending", None)

    payload = {"models": {"nfl_player_props": {"picks": [pick]}}}
    assert grade_payload(payload, ml_player_props_only=True, football_boxes=boxes) == 1
    assert (pick["result"], pick["actual_stat"], pick["decision"], pick["units"]) == ("win", -2, "PASS", 0)
    assert grade_payload(payload, ml_player_props_only=True, football_boxes=boxes) == 0
