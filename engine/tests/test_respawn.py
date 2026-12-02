"""Respawn starts (#111): tries that start where the game puts Mario back after a death."""

from types import SimpleNamespace

import numpy as np
import pytest

from mario import romcheck
from mario.overnight import respawn_lines
from mario.practice import PracticePlan


def ep(**kw):
    return {"level": "2-1", "distance": 3193, "end_x": 3193, "reason": "flag", "start_x": 1576,
            "practice": 1576, "respawn": True, **kw}


def test_a_respawn_try_isnt_a_hard_spots_practice():
    plan = PracticePlan()
    plan.note(ep())
    assert plan.attempts == 0 and plan.records == {}


def test_the_trainer_counts_respawn_tries_and_how_often_they_clear():
    from mario.train import Trainer

    tr = Trainer.__new__(Trainer)
    tr.progress = SimpleNamespace(respawn={})
    tr._respawn = {}
    for reason in ("death", "death", "flag", "death"):
        tr._note_respawn(ep(reason=reason))
    assert tr.progress.respawn["2-1"] == {"x": 1576, "tries": 4, "clear_rate": 25.0}


def test_the_morning_report_says_how_respawn_tries_went():
    lines = respawn_lines({"2-1": {"x": 1576, "tries": 340, "clear_rate": 35.0}})
    assert lines == ["- Tries from where the game puts Mario back after a death: 2-1 from x 1,576: 340 tries, clearing 35.0%"]
    assert respawn_lines({}) == []


def test_a_respawn_start_is_used_for_a_share_of_tries_and_counted_apart():
    from mario.env import RESPAWN_SHARE, MarioEnv

    env = MarioEnv.__new__(MarioEnv)
    env.respawns = {"2-1": (1576, b"state")}
    env.respawn_share = None  # (the trainer's per-level shares: none yet)
    env.buttons = [None] * 9
    loaded = []
    env.retro_env = SimpleNamespace(
        get_ram=lambda: _ram_for("2-1"),
        em=SimpleNamespace(set_state=loaded.append),
        step=lambda a: ("frame", 0, False, False, {}),
    )
    env.np_random = np.random.default_rng(1)
    starts = 0
    for _ in range(2000):
        env.practice_spot, env.from_respawn = 0, False
        env._maybe_respawn_start("first")
        starts += env.from_respawn
    assert abs(starts / 2000 - RESPAWN_SHARE) < 0.03
    assert loaded and loaded[0] == b"state" and env.practice_spot in (0, 1576)


def _ram_for(level):
    from mario import ram as R

    r = np.zeros(0x800, dtype=np.uint8)
    w, s = map(int, level.split("-"))
    r[R.WORLD], r[R.STAGE] = w - 1, s - 1
    return r


@pytest.mark.skipif(not romcheck.check().ok, reason="needs the owner's cartridge installed")
def test_a_death_before_halfway_respawns_at_the_start_and_isnt_kept(monkeypatch):
    from mario import env as env_mod
    from mario import ram as R
    from mario.env import MarioEnv

    monkeypatch.setattr(env_mod, "RESPAWN_MIN_X", 100)  # (to die early, before 1-1's first Goomba)
    from mario.preprocess import ACTION_NAMES

    env = MarioEnv(state="Level1-1")
    env.carry_on = False
    env.whole_run_share = 0.0
    env.reset(seed=0)
    run = ACTION_NAMES.index("RUN RIGHT")
    while env.state.x < 150:
        _, _, done, _, _ = env.step(run)
        if done:
            pytest.skip("died before x 150")
    for addr, digit in zip(R.TIME_DIGITS, (0, 0, 1)):  # TIME UP: the game takes the life
        env.retro_env.data.memory.assign(addr, "|u1", digit)
    done, reason = False, None
    while not done:
        _, _, done, trunc, info = env.step(ACTION_NAMES.index("NOOP"))
        done = done or trunc
        reason = (info.get("episode_end") or {}).get("reason")
    assert reason == "death"
    # 1-1's halfway is far beyond x 150: the game put him back at the start, so nothing is kept,
    # and deaths before here won't be tried again
    assert "1-1" not in env.respawns and env._no_halfway.get("1-1", 0) >= 150
    env.close()


def test_a_level_whose_respawn_tries_fall_behind_practises_there_more():
    from mario.env import RESPAWN_SHARE, RESPAWN_SHARE_BEHIND
    from mario.train import Trainer

    tr = Trainer.__new__(Trainer)
    tr.progress = SimpleNamespace(respawn={
        "2-1": {"x": 1576, "tries": 17, "clear_rate": 0.0},   # full runs clear 52%: far behind
        "2-2": {"x": 1320, "tries": 44, "clear_rate": 22.7},  # full runs 22%: level with them
        "1-1": {"x": 1320, "tries": 6, "clear_rate": 0.0},    # too few tries to say yet
    })
    rates = {"2-1": 52.0, "2-2": 22.0, "1-1": 90.0}
    tr.route = SimpleNamespace(clear_rate=rates.get)
    assert tr.respawn_shares() == {"2-1": RESPAWN_SHARE_BEHIND, "2-2": RESPAWN_SHARE, "1-1": RESPAWN_SHARE}


def test_respawn_tallies_carry_on_after_a_restart():
    from mario.train import Trainer

    tr = Trainer.__new__(Trainer)
    tr.progress = SimpleNamespace(respawn={"2-1": {"x": 1576, "tries": 17, "clear_rate": 0.0}})  # as saved
    tr._respawn = {}  # a fresh engine
    tr._note_respawn(ep(reason="flag"))
    assert tr.progress.respawn["2-1"] == {"x": 1576, "tries": 18, "clear_rate": round(100 / 18, 1)}
