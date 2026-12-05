"""The maze castles (#152): on the wrong path, 4-4, 7-4, and 8-4 send Mario back 4 screens (1,024
pixels). Training ends the try right there, so the cost lands where he took the wrong path."""

import pytest

from mario import romcheck
from mario.practice import PracticePlan
from mario.ram import MarioState
from mario.reward import HARD_ENDS, looped_back


def st(x, level="4-4", area=0x40, dying=False):
    w, s = map(int, level.split("-"))
    return MarioState(world=w, stage=s, x=x, y=176, lives=3, coins=0, time=300, score=0, powerup=0,
                      dying=dying, in_pit=False, on_flagpole=False, area_ptr=area)


def test_the_castle_sending_mario_back_four_screens_is_a_loop():
    assert looped_back(st(2350), st(2350 - 1024))
    assert looped_back(st(2350), st(2350 - 1024 + 3))  # (he moves a little in the same frames)


def test_other_ways_x_goes_back_are_not_a_loop():
    assert not looped_back(st(2350), st(2340))  # walking back
    assert not looped_back(st(2350), st(2350 - 1024, area=0x41))  # a pipe to another map
    assert not looped_back(st(2350), st(1326, level="4-1"))  # the next level
    assert not looped_back(st(2350), st(1326, dying=True))  # a death
    assert not looped_back(st(2350), st(40))  # put back at the start


def test_a_loop_is_a_hard_spot_like_a_death():
    assert "loop" in HARD_ENDS
    plan = PracticePlan()
    plan.note({"level": "4-4", "distance": 2350, "end_x": 2350, "reason": "loop", "start_x": 40, "practice": 0})
    assert list(plan.full_run_deaths) == [2350]


@pytest.mark.skipif(not romcheck.check().ok, reason="needs the owner's cartridge installed")
def test_training_ends_the_try_where_the_game_sent_mario_back(monkeypatch):
    import dataclasses

    from mario import env as env_mod
    from mario.env import MarioEnv
    from mario.preprocess import ACTION_NAMES

    # The game puts a hand-poked screen number right back, so the loop is made where training
    # reads Mario's place: from one frame on, 4 screens less, as a maze castle does.
    real, sent_back = env_mod.read_state, {"on": False}
    monkeypatch.setattr(env_mod, "read_state",
                        lambda ram: dataclasses.replace(real(ram), x=real(ram).x - 1024) if sent_back["on"] else real(ram))
    env = MarioEnv(state="Level1-1")
    env.carry_on, env.whole_run_share = False, 0.0
    env.reset(seed=0)
    run = ACTION_NAMES.index("RUN RIGHT")
    for _ in range(10):
        _, _, done, trunc, _ = env.step(run)
        assert not (done or trunc)  # running right is never a loop
    before = env.state.x
    sent_back["on"] = True
    _, reward, done, trunc, info = env.step(run)
    assert done and not trunc
    end = info["episode_end"]
    assert end["reason"] == "loop"
    assert end["end_x"] == before  # where he took the wrong path, not where he was sent back to
    assert reward < 0  # it costs, like being stuck
    env.close()
