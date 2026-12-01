"""#90: keep what it has learned (its own lessons, practice by need, a quiet night)."""
import json
import sqlite3
import time
from types import SimpleNamespace

import numpy as np

from mario import lessons, replay
from mario import overnight as night
from mario.coach import validate
from mario.preprocess import ACTIONS, SENSES_SIZE


def _recording(d, level, frames, reason="flag", source="training", player="network", state=None):
    rec = replay.Recorder()
    for _ in range(frames):
        rec.add(frozenset({"RIGHT"}))
    return replay.save(cartridge="c", state=state or f"Level{level}", recorder=rec, level=level, distance=3000,
                       reason=reason, source=source, player=player, replays_dir=d)


def test_its_fastest_clears_of_each_level_are_picked(tmp_path):
    d = tmp_path / "replays"
    fast = [_recording(d, "2-1", n) for n in (900, 700, 800)]
    _recording(d, "2-1", 1000)  # the slowest of four: not kept
    _recording(d, "2-1", 500, reason="death")  # not a clear
    _recording(d, "2-1", 400, source="screen")  # the screen's, not training's
    _recording(d, "2-1", 300, state="some-lesson")  # not from the level's start
    _recording(d, "1-1", 1300)
    got = lessons.pick_own(["1-1", "2-1", "2-2"], d)
    assert got["2-1"] == [fast[1], fast[2], fast[0]] and len(got["1-1"]) == 1 and got["2-2"] == []


def test_own_lessons_follow_the_fastest_clears(tmp_path):
    d, ld = tmp_path / "replays", tmp_path / "lessons"
    a, b = _recording(d, "2-1", 900), _recording(d, "2-1", 800)
    made, built = [], []

    def make(rid):  # stands in for playing the recording back in an emulator
        rec = replay.Recorder()
        rec.add(frozenset({"RIGHT"}))
        for _ in range(300):
            rec.add(frozenset({"RIGHT"}))
        lid = lessons.save(cartridge="c", state=b"s", recorder=rec, level="2-1", start_x=40, end="recording",
                           lessons_dir=lessons.own_dir(ld), extra={"source": "own", "recording": rid})
        made.append(rid)
        return lid

    out = lessons.refresh_own(["2-1"], ld, d, make=make, builder=lambda dd: built.append(dd) or {})
    assert sorted(made) == sorted([a, b]) and out["own_lessons"] == 2 and built == [lessons.own_dir(ld)]
    assert lessons.listing(ld) == []  # The owner's list is only his
    c = _recording(d, "2-1", 600)  # faster than both
    for _ in range(2):
        _recording(d, "2-1", 650)
    out = lessons.refresh_own(["2-1"], ld, d, make=make, builder=lambda dd: built.append(dd) or {})
    kept = {r["recording"] for r in lessons.listing(lessons.own_dir(ld))}
    assert c in kept and a not in kept and b not in kept and out["removed"] == 2 and len(built) == 2
    # nothing changed: no remaking (its examples exist and fit)
    np.savez(lessons.own_dir(ld) / lessons.DATASET, held=np.zeros((0, SENSES_SIZE), np.float32))
    out = lessons.refresh_own(["2-1"], ld, d, make=make, builder=lambda dd: built.append(dd) or {})
    assert out["added"] == out["removed"] == 0 and "build" not in out and len(built) == 2


def _examples(path, levels, ats, per=10):
    n = len(levels) * per
    np.savez(path, frames=np.zeros((n, 4, 84, 84), np.uint8), held=np.zeros((n, SENSES_SIZE), np.float32),
             moves=np.zeros(n, np.int64), lesson=np.repeat(np.arange(len(levels)), per),
             lesson_level=np.array(levels), lesson_at=np.array(ats, dtype=np.float64))
    return path


def test_its_own_examples_pull_at_half_weight_and_by_need(tmp_path):
    owners = _examples(tmp_path / "d.npz", ["1-1", "1-3", "2-2"], [1.0, 2.0, 3.0])
    own = _examples(tmp_path / "o.npz", ["1-1", "2-1"], [9.0, 9.0])
    ls = lessons.LessonSet(owners, own=own)
    assert ls.lessons == 5 and ls.own_lessons == 2 and ls.own.sum() == 20
    ls.focus("2-2", ["1-1", "1-3", "2-1", "2-2"], needs={"1-1": 0.1, "1-3": 0.2, "2-1": 0.7})
    les = ls.lesson[ls.train_idx]
    lv, own_ex, p = ls.lesson_level[les], ls.lesson_own[les], ls._p
    assert abs(p[lv == "2-2"].sum() - 0.6) < 1e-9
    assert abs(p[lv == "2-1"].sum() - 0.4 * 0.7) < 1e-9  # learnt on its own: only its own examples there
    assert abs(p[lv == "1-3"].sum() - 0.4 * 0.2) < 1e-9
    one = lv == "1-1"
    assert abs(p[one & own_ex].mean() / p[one & ~own_ex].mean() - lessons.OWN_WEIGHT) < 1e-9
    assert len(ls.batch(np.random.default_rng(0), 32)[2]) == 32


def test_its_own_examples_alone_are_enough(tmp_path):
    own = _examples(tmp_path / "o.npz", ["2-1"], [9.0])
    ls = lessons.LessonSet(None, own=own)
    ls.focus("2-2", ["1-1", "2-1", "2-2"])
    assert ls._p is not None and abs(ls._p.sum() - 1) < 1e-9
    stale = tmp_path / "stale.npz"
    np.savez(stale, frames=np.zeros((10, 4, 84, 84), np.uint8), held=np.zeros((10, 3), np.float32),
             moves=np.zeros(10, np.int64), lesson=np.zeros(10, np.int64))
    assert len(lessons.LessonSet(None, own=stale)) == 0  # made for other moves: left out until remade


def test_the_coach_fills_in_from_its_own_problem():
    # #90: the note was about 2-1 x 1536; the request went to 2-2 x 1232
    cur = {"exploration": 0.02, "rewards": {}}
    unlocked = ["1-1", "2-1", "2-2"]
    problems = [{"level": "9-9", "x": 50}, {"level": "2-1", "x": 1536, "what": "a Koopa"}]
    c = validate({"type": "ask_lesson", "reason": "r"}, cur, unlocked, {"2-2": 1232}, problems)
    assert c.ok and (c.action["level"], c.action["x"]) == ("2-1", 1536)
    c = validate({"type": "practice_spot", "level": "2-2"}, cur, unlocked, {"2-2": 1232}, problems)
    assert (c.action["level"], c.action["x"]) == ("2-2", 1232)  # no problem named on 2-2: its worst spot


class _Trainer:
    def __init__(self):
        self._thread = None
        self.progress = SimpleNamespace(status="training")
        self.levels = {"1-1": {"clear_rate": 0.0, "rate_runs": 3}, "2-1": {"clear_rate": 40.0, "rate_runs": 200}}

    def start(self):
        pass

    def snapshot(self):
        return {"generation": 1, "unlocked": list(self.levels), "reached": "2-2", "levels": self.levels,
                "best_whole_run": None, "whole_runs": 0}


class _Coach:
    def __init__(self, path):
        self.notes_path, self.quiet, self.asked = path, False, []

    def check_in(self, level, x, reason):
        self.asked.append((level, x, reason))


def test_a_quiet_night_then_a_morning_help_list(tmp_path, monkeypatch):
    monkeypatch.setattr(night.shutil, "which", lambda _: None)
    coach = _Coach(tmp_path / "coach.jsonl")
    o = night.Overnight(_Trainer(), coach, runs_dir=tmp_path)
    o.turn_on()
    assert coach.quiet and o.start["clear_rates"] == {"1-1": None, "2-1": 40.0}  # 3 runs: too few to show
    now = time.time()
    notes = [{"at": now, "actions": [{"type": "ask_lesson", "ok": True, "result": "asks the owner for a lesson at 2-2 x 1184"}]},
             {"at": now, "actions": [{"type": "ask_lesson", "ok": True, "level": "2-2", "x": 1232, "result": ""},
                                     {"type": "ask_lesson", "ok": True, "level": "2-1", "x": 1536, "result": ""}]},
             {"at": now - 9999, "actions": [{"type": "ask_lesson", "ok": True, "level": "1-3", "x": 800}]},  # before tonight
             {"at": now, "actions": [{"type": "ask_lesson", "ok": False, "result": "x must be a place"}]}]
    coach.notes_path.write_text("\n".join(json.dumps(n) for n in notes) + "\n")
    db = sqlite3.connect(tmp_path / "mario.db")
    db.execute("CREATE TABLE episodes (at REAL, level TEXT, distance INTEGER)")
    db.executemany("INSERT INTO episodes VALUES (?, ?, ?)",
                   [(now, "2-2", 1230)] * 40 + [(now, "2-2", 2000)] + [(now, "2-2", 300)] * 5)
    db.commit()
    db.close()
    spots = o.help_spots(fresh=True)
    assert spots[0] == {"level": "2-2", "x": 1184, "asks": 2, "reached": 41, "passed": 1}
    assert spots[1]["level"] == "2-1" and len(spots) == 2
    o.turn_off()
    assert not coach.quiet
    assert coach.asked and coach.asked[0][:2] == ("2-2", 1184) and "1 of 41" in coach.asked[0][2]
    text = (tmp_path / night.REPORT_FILE).read_text()
    assert "## Where it wants your help" in text and "| 2-2 | x 1,184 | 2 | 41 | 1 |" in text
    assert "| 1-1 | - |" in text
