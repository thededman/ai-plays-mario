"""Curiosity (#112): new screens pay a little, known ones less, never more than a death costs."""

from types import SimpleNamespace

import numpy as np
import torch

from mario.agent import ActorCritic, add_curious, keep_optimizer
from mario.coach import validate
from mario.curiosity import STEP_MAX, TRY_CAP, Curiosity, intrinsic_advantages, where_curious
from mario.preprocess import SENSES_SIZE
from mario.train import Trainer, curious_levels


def _screens(seed: int, n: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    base = torch.randint(0, 256, (84, 84), generator=g, dtype=torch.uint8)
    noise = torch.randint(0, 6, (n, 84, 84), generator=g, dtype=torch.uint8)
    return base[None] + noise  # one screen, seen n times with a little flicker


def test_a_screen_seen_often_pays_less_than_a_new_one():
    torch.manual_seed(112)  # (random screens: the same ones every run)
    c = Curiosity("cpu", lr=1e-3)
    known, new = _screens(1, 256), _screens(2, 64)
    c.see(torch.cat([known, new]))
    before = float(c.error(known).mean())
    for _ in range(40):
        c.learn(known, minibatches=2, share=1.0)
    assert float(c.error(known).mean()) < before / 4  # it learnt the screen it kept seeing
    assert float(c.error(new).mean()) > 3 * float(c.error(known).mean())  # the new one still pays


def test_the_bonus_stays_under_its_caps_and_only_pays_where_it_should():
    torch.manual_seed(112)  # (random screens: the same ones every run)
    c = Curiosity("cpu", weight=0.1)
    T, n = 1000, 3
    frames = torch.randint(0, 256, (T, n, 84, 84), dtype=torch.uint8)
    c.see(frames.reshape(T * n, 84, 84))
    where = np.full((T, n), "2-2", dtype=object)
    where[:, 2] = ""  # a worker on a level it already knows
    dones = np.zeros((T, n), dtype=bool)
    dones[500, 1] = True  # worker 1's try ends at decision 500, and a new one starts
    paid = np.zeros(n)
    r = c.bonus(frames, where, dones, paid)
    assert r.max() <= 0.1 * STEP_MAX + 1e-6
    assert abs(r[:, 0].sum() - TRY_CAP) < 1e-5  # one long try: capped
    assert abs(r[:501, 1].sum() - TRY_CAP) < 1e-5 and abs(r[501:, 1].sum() - TRY_CAP) < 1e-5  # each try its own cap
    assert r[:, 2].sum() == 0  # nothing where it doesn't pay
    assert TRY_CAP < 25.0 / 10.0  # always less than a death costs (RewardWeights.death / scale)
    # The cap carries over into the next generation for a try still going:
    more = c.bonus(frames[:10], where[:10], dones[:10], paid)
    assert more[:, 0].sum() == 0


def test_newness_is_judged_against_the_screens_where_curiosity_pays():
    torch.manual_seed(112)  # (random screens: the same ones every run)
    c = Curiosity("cpu", weight=0.05)
    T, n = 50, 2
    frames = torch.zeros((T, n, 84, 84), dtype=torch.uint8)
    frames[:, 1] = torch.randint(0, 256, (T, 84, 84), dtype=torch.uint8)  # a wild level where it doesn't pay
    c.see(frames.reshape(T * n, 84, 84))
    where = np.full((T, n), "", dtype=object)
    where[:, 0] = "2-2"
    c.bonus(frames, where, np.zeros((T, n), dtype=bool), np.zeros(n))
    mine = float(np.log(c.error(frames[:, 0]).numpy() + 1e-6).mean())
    assert set(c.errors) == {"2-2"} and abs(c.errors["2-2"].mean - mine) < 1e-4  # its errors, not the wild level's


def test_each_level_is_judged_against_its_own_screens():
    torch.manual_seed(112)  # (random screens: the same ones every run)
    c = Curiosity("cpu", weight=0.05)
    T = 200
    frames = torch.zeros((T, 2, 84, 84), dtype=torch.uint8)
    frames[:, 1] = torch.randint(0, 256, (T, 84, 84), dtype=torch.uint8)  # 1-2: much less known than 2-2
    frames[:, 0] = _screens(3, T)
    c.see(frames.reshape(T * 2, 84, 84))
    levels = np.array([["2-2", "1-2"]] * T, dtype=object)
    for _ in range(3):
        r = c.bonus(frames, levels, np.zeros((T, 2), dtype=bool), np.zeros(2))
    # 1-2's screens are all far less known, yet it doesn't take all the curiosity: each level pays
    # for what is new on it
    assert 0.0 < c.last_paying < 0.5
    assert r[:, 0].sum() > 0 and r[:, 1].sum() > 0


def test_curiosity_pays_on_the_level_being_learned_and_near_the_others_hard_spots():
    curious = {"2-2": None, "2-1": [1646]}
    assert where_curious("2-2", 40, curious) and where_curious("2-2", 3000, curious)
    assert where_curious("2-1", 1500, curious) and where_curious("2-1", 1700, curious)
    assert not where_curious("2-1", 900, curious) and not where_curious("2-1", 1800, curious)
    assert not where_curious("1-1", 500, curious) and not where_curious("2-2", 40, None)


def test_the_trainer_names_where_curiosity_pays():
    tr = Trainer.__new__(Trainer)
    rates = {"1-1": 94.0, "1-2": 86.5, "2-1": 38.5}
    runs = {"1-1": 200, "1-2": 200, "2-1": 200}
    tr.route = SimpleNamespace(unlocked=["1-1", "1-2", "2-1", "2-2"], frontier="2-2", clear_rate=rates.get,
                               runs=lambda lv: runs.get(lv, 0))
    plans = {
        "1-1": SimpleNamespace(spots=[[288, 30], [1120, 20]], coach_spots=[], walls=lambda: []),
        "1-2": SimpleNamespace(spots=[[928, 40]], coach_spots=[2592], walls=lambda: []),
        "2-1": SimpleNamespace(spots=[[1504, 49], [1646, 30]], coach_spots=[1200], walls=lambda: [1646]),
    }
    tr.plan = lambda lv: plans.get(lv)
    # 1-1 is learned: its hard spots don't pay; 1-2's only where the coach asked; 2-1 is shaky: all its spots
    assert tr.curious_where() == {"1-2": [2592], "2-1": [1200, 1504, 1646], "2-2": None}
    runs["2-1"] = 10  # just restarted: 10 runs don't say it's shaky yet
    assert tr.curious_where()["2-1"] == [1200, 1646]


def test_a_worker_whose_try_just_ended_says_nothing():
    info = {"curious": np.array(["2-2", "", "2-1"], dtype=object), "_curious": np.array([True, True, False])}
    assert curious_levels(info, 3) == ["2-2", "", ""]
    assert curious_levels({}, 2) == ["", ""]


def test_a_v5_network_grows_curiosity_and_plays_exactly_as_before():
    torch.manual_seed(5)
    v5 = {k: v for k, v in ActorCritic().state_dict().items() if not k.startswith("curious.")}
    old = ActorCritic()
    old.load_state_dict(add_curious(v5))
    old.eval()
    frames = torch.randint(0, 256, (6, 4, 84, 84), dtype=torch.uint8)
    held = torch.rand(6, SENSES_SIZE)
    grown = ActorCritic().eval()
    grown.load_state_dict(add_curious(v5))
    with torch.no_grad():
        logits, value, cval = grown.forward_all(frames, held)
        logits2, value2 = old(frames, held)
    assert torch.equal(logits, logits2) and torch.equal(value, value2)
    assert torch.all(cval == 0)  # curiosity's value starts at nothing
    assert all(torch.equal(v5[k], grown.state_dict()[k]) for k in v5)


def test_curiosity_isnt_cut_at_the_end_of_a_try():
    r = torch.tensor([[0.0], [0.0], [1.0]])
    v = torch.zeros(3, 1)
    adv, ret = intrinsic_advantages(r, v, torch.zeros(1), gamma=0.5, lam=1.0)
    assert torch.allclose(adv[:, 0], torch.tensor([0.25, 0.5, 1.0]))  # (no dones to stop it)


def test_the_coach_turns_curiosity_up_or_down_within_limits():
    cur = {"practice_share": 0.5, "exploration": 0.01, "frontier_share": 0.6, "curiosity": 0.05, "rewards": {}}
    assert validate({"type": "curiosity", "value": 0.07, "reason": "r"}, cur, ["2-2"]).ok
    assert validate({"type": "curiosity", "value": 0.03, "reason": "r"}, cur, ["2-2"]).ok
    assert not validate({"type": "curiosity", "value": 0.08, "reason": "r"}, cur, ["2-2"]).ok  # too big a step
    cur["curiosity"] = 0.01
    assert validate({"type": "curiosity", "value": 0.0, "reason": "r"}, cur, ["2-2"]).ok  # off
    assert not validate({"type": "curiosity", "value": -0.01, "reason": "r"}, cur, ["2-2"]).ok
    cur["curiosity"] = 0.09
    assert not validate({"type": "curiosity", "value": 0.11, "reason": "r"}, cur, ["2-2"]).ok  # over the cap


def test_the_optimizer_keeps_its_memory_when_the_network_grows():
    torch.manual_seed(6)
    v5 = ActorCritic()
    old_params = [p for n, p in v5.named_parameters() if not n.startswith("curious.")]
    opt = torch.optim.Adam(old_params, lr=1e-4)
    frames = torch.randint(0, 256, (4, 4, 84, 84), dtype=torch.uint8)
    held = torch.rand(4, SENSES_SIZE)
    for _ in range(3):
        logits, value = v5(frames, held)
        (logits.sum() + value.sum()).backward()
        opt.step()
        opt.zero_grad()
    saved = opt.state_dict()
    v6 = ActorCritic()
    v6.load_state_dict(add_curious({k: v for k, v in v5.state_dict().items() if not k.startswith("curious.")}))
    kept = keep_optimizer(saved, v6)
    new_opt = torch.optim.Adam(v6.parameters(), lr=1e-4)
    new_opt.load_state_dict(kept)
    params = list(v6.parameters())
    assert torch.equal(new_opt.state[params[0]]["exp_avg"], saved["state"][0]["exp_avg"])  # the eyes remember
    assert params[-1] not in new_opt.state  # the curiosity head starts with no memory
    logits, value, cval = v6.forward_all(frames, held)
    (logits.sum() + value.sum() + cval.sum()).backward()
    new_opt.step()  # and training carries on
    assert keep_optimizer(None, v6) is None
