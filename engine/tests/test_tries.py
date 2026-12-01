import time

import numpy as np

from mario import romcheck, tries
from mario.game import Game
from mario.ram import MarioState
from mario.tries import LessonTries


def lesson(**kw):
    base = {"id": "L1", "state": b"S", "level": "1-3", "start_x": 600, "max_x": 900, "end": "handback", "seconds": 6.0}
    return {**base, **kw}


def test_a_lesson_sets_what_a_try_must_do():
    t = LessonTries.from_lesson(lesson())
    assert t.goal_x == 900 and t.phase == "studying" and t.limit == 20 * 60
    assert LessonTries.from_lesson(lesson(end="level")).goal_x is None  # he finished it: on into 1-4
    assert LessonTries.from_lesson(lesson(max_x=620)) is None  # too short to try
    assert LessonTries.from_lesson(lesson(seconds=12.0)).limit == 36 * 60


def test_judging_a_try():
    t = LessonTries.from_lesson(lesson())
    t.start_try()
    assert t.judge("1-3", 850, True, False, None, False) is None
    assert t.judge("1-3", 900, True, False, None, False) == "made"
    t.start_try()
    assert t.judge("1-3", 700, True, False, "death", False) == "fell"
    t.start_try()
    assert t.judge("1-3", 700, True, False, "stuck", False) == "stuck"
    t.start_try()
    assert t.judge("1-3", 999, False, False, None, False) is None  # not in play: doesn't count
    t.start_try()
    t.frames = t.limit - 1
    assert t.judge("1-3", 700, True, False, None, False) == "time"
    whole = LessonTries.from_lesson(lesson(end="level"))
    whole.start_try()
    assert whole.judge("1-3", 3000, True, False, None, False) is None
    assert whole.judge("1-3", 3100, True, True, None, False) == "made"  # the flag
    assert whole.judge("1-4", 40, True, False, None, False) == "made"


def test_five_tries_then_done():
    t = LessonTries.from_lesson(lesson())
    for r in ("made", "fell", "made", "time", "made"):
        assert not t.finished
        t.start_try()
        t.done_try(r)
        assert t.phase == "between"
    assert t.finished and t.made == 3
    v = t.view()
    assert v["try"] == 5 and v["last"] == "MADE IT!" and v["results"][1] == "fell"


def _teaching_game():
    g = Game()
    g.cartridge = romcheck.RomStatus(True, "", romcheck.COMBO)
    g._new_episode(frame=np.zeros((224, 240, 3), "uint8"))
    g.set_mode("teach")
    return g


def test_leaving_train_for_watch_starts_the_tries():
    g = _teaching_game()
    g._session_lessons = [lesson(id="A", max_x=610), lesson(id="B")]
    g.set_mode("watch")
    g._lesson_end_pending = None  # (the handback lesson was too short to keep)
    g._after_teach = "watch"
    g._start_tries()
    assert g.mode == "tries" and g.tries.lesson == "B" and g._reset_requested
    assert g.player is g.random  # no network yet: the stand-in tries
    assert g.snapshot()["tries"]["phase"] == "studying"
    g.set_mode("watch")  # WATCH stops them
    assert g.tries is None and g.mode == "watch"


def test_no_tries_when_nothing_to_try():
    g = _teaching_game()
    g._session_lessons = [lesson(max_x=610)]
    g.set_mode("watch")
    g._start_tries()
    assert g.mode == "watch" and g.tries is None


def test_the_tries_wait_for_the_lesson_to_be_studied(monkeypatch):
    g = Game()
    stage = ["building"]
    g.lesson_stage = lambda saved_at: stage[0]
    t = LessonTries.from_lesson(lesson())
    assert g._tries_next(t) is None and t.stage == "building"
    stage[0] = "studying"
    assert g._tries_next(t) is None
    stage[0] = "ready"
    assert g._tries_next(t) == "try"
    now = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    t.start_try()
    t.done_try("made")
    assert g._tries_next(t) is None
    now[0] += tries.BETWEEN_SECONDS
    assert g._tries_next(t) == "try"
    t.results = ["made"] * tries.TRIES
    t.set_phase("between")
    now[0] += tries.BETWEEN_SECONDS
    assert g._tries_next(t) is None and t.phase == "done"
    now[0] += tries.DONE_SECONDS
    assert g._tries_next(t) == "watch"


def test_a_lesson_keeps_how_far_the_owner_got(monkeypatch):
    monkeypatch.setattr("mario.lessons.save", lambda **kw: "L9")
    g = _teaching_game()
    g.lesson = {"state": b"S", "level": "1-3", "start_x": 600, "max_x": 600,
                "recorder": __import__("mario.replay", fromlist=["Recorder"]).Recorder()}
    for x in (650, 900, 870):
        g.state = MarioState(1, 3, x, 0, 2, 0, 300, 0, 0, False, False, False)
        g._teach_after_frame(False)
    g._end_lesson("handback")
    assert g._session_lessons[-1]["max_x"] == 900 and g.last_lesson_level == "1-3"


def test_train_me_here_teaches_at_the_asked_level():
    g = Game()
    g.teach_at("1-3")
    assert g.mode == "teach" and g._teach_level == "1-3" and g._reset_requested
