import base64
import json

from mario.drill import PASS_RATE, WINDOW, Drill


def make(tmp_path, steps=(1.0, 2.0, 3.5)):
    pts = {"1-2": [{"lesson": "L1", "before": b, "x": 2900 - int(b * 100), "state": base64.b64encode(f"s{b}".encode()).decode()}
                   for b in steps]}
    path = tmp_path / "drill.json"
    path.write_text(json.dumps(pts))
    return Drill(path)


def attempt(before, reason):
    return {"level": "1-2", "drill": before, "reason": reason, "distance": 3000, "end_x": 3000}


def test_starts_nearest_the_warp(tmp_path):
    d = make(tmp_path)
    assert d.current("1-2") == 1.0
    w = d.for_workers(["1-1", "1-2"])
    assert list(w) == ["1-2"] and w["1-2"]["starts"][0][:2] == [1.0, 2800] and w["1-2"]["closer"] == []


def test_moves_back_only_when_it_warps_often_enough(tmp_path):
    d = make(tmp_path)
    for i in range(WINDOW):
        assert d.note(attempt(1.0, "exit")) is False  # no warps: stays
    for i in range(int(WINDOW * PASS_RATE)):
        moved = d.note(attempt(1.0, "warp"))
    assert moved is True and d.current("1-2") == 2.0
    w = d.for_workers(["1-2"])["1-2"]
    assert w["starts"][0][0] == 2.0 and w["closer"][0][0] == 1.0 and w["closer_share"] > 0


def test_only_drill_attempts_from_the_current_step_count(tmp_path):
    d = make(tmp_path)
    for _ in range(50):
        d.note({"level": "1-2", "drill": None, "reason": "warp"})  # a full run
        d.note(attempt(2.0, "warp"))  # not the current step
    assert d.current("1-2") == 1.0 and d.tries.get("1-2", 0) == 0


def test_stops_at_the_last_step_and_reports(tmp_path):
    d = make(tmp_path, steps=(1.0,))
    for _ in range(WINDOW):
        d.note(attempt(1.0, "warp"))
    assert d.current("1-2") == 1.0
    snap = d.snapshot()["1-2"]
    assert snap["step"] == 1 and snap["steps"] == 1 and snap["rate"] == 100.0 and snap["tries"] == WINDOW


def test_the_step_reached_survives_a_restart(tmp_path):
    d = make(tmp_path)
    d.step = {"1-2": 2}
    d2 = Drill(tmp_path / "drill.json", steps_reached=d.step)
    assert d2.current("1-2") == 3.5


def test_no_warp_lessons_no_drill(tmp_path):
    d = Drill(tmp_path / "missing.json")
    assert d.for_workers(["1-2"]) == {} and d.snapshot() == {} and not d.active("1-2")
