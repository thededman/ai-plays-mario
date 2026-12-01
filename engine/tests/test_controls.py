"""#78: all the controls (a fireball move), and pipes that pay off."""
import numpy as np
import torch

from mario.agent import MODEL_VERSION, ActorCritic, grow
from mario.preprocess import ACTION_NAMES, ACTIONS, V3_ACTIONS
from mario.ram import MarioState
from mario.reward import RewardWeights, score_step


def at(x, area=0x25, level=(1, 1)):
    return MarioState(level[0], level[1], x, 0, 2, 0, 300, 0, 0, False, False, False, area_ptr=area)


def test_thirteen_moves_with_a_fireball():
    assert len(ACTIONS) == len(ACTION_NAMES) == 13 and MODEL_VERSION == 5
    assert ACTIONS[12] == {"B"} and ACTION_NAMES[12] == "FIREBALL"


def test_a_twelve_move_network_grows_and_keeps_what_it_learnt():
    torch.manual_seed(0)
    old = ActorCritic(n_actions=V3_ACTIONS)
    sd = {k: v for k, v in old.state_dict().items()}
    # the v3 body takes 12 one-hot moves + A held; build that shape by hand
    w = torch.randn(512, 64 * 7 * 7 + V3_ACTIONS + 1)
    sd["body.0.weight"] = w
    grown = grow(sd, V3_ACTIONS)
    new = ActorCritic()
    new.load_state_dict(grown)
    g = grown["body.0.weight"]
    n_eyes = 64 * 7 * 7
    assert torch.equal(g[:, : n_eyes + V3_ACTIONS], w[:, : n_eyes + V3_ACTIONS])  # eyes and old moves kept
    assert torch.equal(g[:, n_eyes + V3_ACTIONS], torch.zeros(512))  # the new move's column
    assert torch.equal(g[:, n_eyes + len(ACTIONS)], w[:, -1])  # how long A is held
    assert not g[:, n_eyes + len(ACTIONS) + 1 :].any()  # the danger sense starts unused (#93)
    aw, ab = sd["actor.weight"], sd["actor.bias"]
    assert torch.equal(grown["actor.weight"][:12], aw) and torch.equal(grown["actor.weight"][12], aw[0])
    assert torch.isclose(grown["actor.bias"][12], ab[0] - 1.5)  # the fireball starts as a rarer stand-still


def test_coming_out_of_a_pipe_ahead_pays_the_ground_skipped():
    w = RewardWeights()
    out = score_step(at(40, area=0xC0), at(2600, area=0x25), w, "1-1", furthest=900)
    assert out.progress == (2600 - 900) * w.progress / w.scale  # 1,700 px of shortcut, as if run
    normal = score_step(at(900), at(1700), w, "1-1", furthest=900)  # no pipe: the usual 15 px cap
    assert normal.progress == 15 * w.progress / w.scale


def test_going_down_a_pipe_pays_a_small_bonus():
    w = RewardWeights()
    plain = score_step(at(900), at(40, area=0xC0), w, "1-1", furthest=40)
    piped = score_step(at(900), at(40, area=0xC0), w, "1-1", furthest=40, new_map=True)
    assert round((piped.reward - plain.reward) * w.scale, 6) == w.pipe


def test_the_pipe_bonus_is_only_for_a_pipe_mario_chose():
    from dataclasses import replace

    from mario.ram import read_state

    r = np.zeros(0x800, np.uint8)
    r[0x000E] = 0x03  # going down a pipe
    assert read_state(r).piping
    r[0x000E] = 0x08
    assert not read_state(r).piping
    down = replace(at(900), pstate=0x03)
    assert down.piping and not at(900).piping
