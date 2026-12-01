"""#76: training that learns from the owner's lessons."""
from collections import deque
from types import SimpleNamespace

import numpy as np

from mario import lessons
from mario.coach import validate, worst_spots
from mario.env import MarioEnv
from mario.game import Game
from mario.ram import MarioState
from mario.reward import RewardWeights, score_step


def st(x, level=(1, 3), dying=False, pit=False):
    return MarioState(level[0], level[1], x, 0, 2, 0, 300, 0, 0, dying, pit, False)


def test_idle_before_mario_moves_is_trimmed():
    assert lessons.trim_idle([0, 0, 0, 3, 0, 0, 2]) == 3  # standing later (a lift) stays
    assert lessons.trim_idle([0, 0]) == 2
    assert lessons.trim_idle([1, 0]) == 0


def _set(tmp_path, levels, ats, per=10):
    n = len(levels) * per
    np.savez(tmp_path / "d.npz", frames=np.zeros((n, 4, 84, 84), np.uint8), held=np.zeros((n, 13), np.float32),
             moves=np.zeros(n, np.int64), lesson=np.repeat(np.arange(len(levels)), per),
             lesson_level=np.array(levels), lesson_at=np.array(ats, dtype=np.float64))
    return lessons.LessonSet(tmp_path / "d.npz")


def test_copying_favours_the_level_being_learned(tmp_path):
    ls = _set(tmp_path, ["1-2", "1-3", "1-3", "4-1"], [1.0, 2.0, 3.0, 4.0])
    ls.focus("1-3", ["1-1", "1-2", "1-3"])
    lv = ls.lesson_level[ls.lesson[ls.train_idx]]
    p = ls._p
    assert abs(p[lv == "1-3"].sum() - 0.6) < 1e-9 and abs(p[lv == "1-2"].sum() - 0.4) < 1e-9
    assert p[lv == "4-1"].sum() == 0  # not being trained: not copied
    newer = ls.lesson[ls.train_idx] == 2
    older = ls.lesson[ls.train_idx] == 1
    assert p[newer].mean() > p[older].mean()  # the newer 1-3 lesson twice as often
    f, h, m = ls.batch(np.random.default_rng(0), 64)
    assert len(m) == 64


def test_old_example_files_copy_everything_alike(tmp_path):
    np.savez(tmp_path / "d.npz", frames=np.zeros((30, 4, 84, 84), np.uint8), held=np.zeros((30, 13), np.float32),
             moves=np.zeros(30, np.int64), lesson=np.zeros(30, np.int64))
    ls = lessons.LessonSet(tmp_path / "d.npz")
    ls.focus("1-3", ["1-3"])
    assert ls._p is None and len(ls.batch(np.random.default_rng(0), 8)[2]) == 8


def test_lesson_starts_are_picked_just_before_the_hard_spot():
    env = MarioEnv()
    env.np_random = np.random.default_rng(0)
    env.practice = {"1-3": {"spots": [[784, 90], [1500, 5]], "share": 0.5}}
    starts = [[40, b"a"], [450, b"b"], [700, b"c"], [1064, b"d"]]
    picks = [env._pick_lesson_start("1-3", starts)[0] for _ in range(1000)]
    near = picks.count(700) + picks.count(450)  # within 400 px before 784
    assert 1064 not in picks  # never past the spot
    assert near > 750 and picks.count(40) > 30  # mostly just before it; now and then from further back
    env.practice = None
    assert {env._pick_lesson_start("1-3", starts)[0] for _ in range(200)} == {40, 450, 700, 1064}


def test_a_death_gives_back_the_last_seconds_new_ground():
    w = RewardWeights()
    out = score_step(st(760), st(775), w, "1-3", furthest=760)
    assert out.progress == 15 * w.progress / w.scale  # the jump's new ground, counted apart
    env = MarioEnv()
    env._reset_counters()
    env._recent_ground = deque([0.5, 1.5], maxlen=15)
    assert sum(env._recent_ground) == 2.0  # what step() takes back when the attempt ends in a death


def test_the_coach_fills_in_a_missing_level_or_place():
    cur = {"practice_share": 0.5, "exploration": 0.02, "frontier_share": 0.6, "rewards": {}}
    unlocked = ["1-1", "1-2", "1-3"]
    hard = worst_spots({"1-3": [770, 775, 780, 790, 400]})
    assert hard == {"1-3": 784}
    c = validate({"type": "ask_lesson", "x": 0, "reason": "r"}, cur, unlocked, hard)
    assert c.ok and c.action["level"] == "1-3" and c.action["x"] == 784
    assert not validate({"type": "ask_lesson", "x": 0, "reason": "r"}, cur, unlocked).ok  # nothing to go on
    assert validate({"type": "exploration", "value": 0.03, "reason": "r"}, cur, unlocked).ok


def test_train_me_here_starts_before_the_spot():
    g = Game()
    g.saves["1-3"] = deque([(300, b"s300"), (650, b"s650"), (760, b"s760"), (900, b"s900")])
    assert g.save_before("1-3", 784) == b"s650"  # at least 64 px before 784
    assert g.save_before("1-3", 100) is None
    g.teach_at("1-3", 784)
    assert g.mode == "teach" and g._teach_state == b"s650" and g._reset_requested
    g.teach_at("1-3", 784, state=b"exact")
    assert g._teach_state == b"exact"


def test_weak_tries_check_in_again():
    from mario import tries

    asked = []
    g = Game()
    g.check_in = lambda *a: asked.append(a)
    t = tries.LessonTries("L", "1-3", b"state", 700, 1143, 10.0)
    t.results = ["made", "fell", "fell", "fell", "fell"]
    t.set_phase("between")
    t.phase_at -= tries.BETWEEN_SECONDS
    assert g._tries_next(t) is None and t.phase == "done"
    level, x, reason, png, state = asked[0]
    assert level == "1-3" and x == 1143 and state == b"state" and "1 of 5" in reason


def test_a_stalled_level_explores_more_until_it_improves():
    from mario.train import Trainer

    tr = Trainer.__new__(Trainer)
    tr.cfg = SimpleNamespace(entropy=0.02, stall_generations=300, stall_exploration=0.03)
    tr.progress = SimpleNamespace(generation=1000, message="")
    rate = [0.0]
    tr.route = SimpleNamespace(frontier="1-3", clear_rate=lambda lv: rate[0])
    tr._stall = {"level": None, "best": 0.0, "since": 0, "raised_from": None}
    tr._watch_stall()
    tr.progress.generation = 1299
    tr._watch_stall()
    assert tr.cfg.entropy == 0.02
    tr.progress.generation = 1300
    tr._watch_stall()
    assert tr.cfg.entropy == 0.03 and "exploring more" in tr.progress.message
    rate[0] = 5.0
    tr._watch_stall()
    assert tr.cfg.entropy == 0.02  # it got better: back


def test_exploration_stays_low_enough_not_to_forget():
    from mario.train import EXPLORATION_LIMITS, Trainer

    cur = {"practice_share": 0.5, "exploration": 0.02, "frontier_share": 0.6, "rewards": {}}
    assert not validate({"type": "exploration", "value": 0.05, "reason": "r"}, cur, ["1-1"]).ok  # over the cap (#86)
    assert validate({"type": "exploration", "value": 0.03, "reason": "r"}, cur, ["1-1"]).ok  # 1.5x
    cur["exploration"] = 0.01
    assert not validate({"type": "exploration", "value": 0.03, "reason": "r"}, cur, ["1-1"]).ok  # a 3x jump
    tr = Trainer.__new__(Trainer)
    tr.cfg = SimpleNamespace(practice_share=0.5, entropy=0.01)
    tr.route = SimpleNamespace(frontier_share=0.6)
    tr.weights = SimpleNamespace()
    tr.plans = {}
    tr.curiosity = SimpleNamespace(weight=0.01)
    tr.progress = SimpleNamespace(settings={"exploration": 0.05, "curiosity": 0.5})
    tr._restore_settings()
    assert tr.cfg.entropy == EXPLORATION_LIMITS[1]  # a saved 0.05 comes back as 0.03
    assert tr.curiosity.weight == 0.1  # ...and curiosity within its limits too (#112)
