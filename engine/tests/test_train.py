import pytest
import numpy as np

from mario.ram import MarioState
from mario.reward import RewardWeights, score_step
from mario.train import finished_attempts


def st(x=100, level=(1, 1), dying=False, pit=False, flag=False, lives=2, time=400):
    return MarioState(level[0], level[1], x, 0, lives, 0, time, 0, 0, dying, pit, flag)


def test_finished_attempts_reads_final_info():
    end = {"level": "1-1", "distance": 500, "end_x": 500, "reward": 1.0, "steps": 9, "reason": "death"}
    info = {
        "final_info": {"episode_end": np.array([None, end], dtype=object), "_episode_end": np.array([False, True])},
        "_final_info": np.array([False, True]),
    }
    assert finished_attempts(info) == [end]
    assert finished_attempts({}) == []


def test_finished_attempts_reads_field_by_field_batches():
    m = np.array([True, False])
    info = {
        "final_info": {
            "episode_end": {
                "level": np.array(["1-1", None], dtype=object), "_level": m,
                "distance": np.array([700, 0]), "_distance": m,
                "end_x": np.array([690, 0]), "_end_x": m,
                "reason": np.array(["death", None], dtype=object), "_reason": m,
            },
            "_episode_end": m,
        },
        "_final_info": m,
    }
    assert finished_attempts(info) == [{"level": "1-1", "distance": 700, "end_x": 690, "reason": "death"}]


def test_progress_is_rewarded_and_clipped():
    w = RewardWeights()
    assert score_step(st(100), st(105), w, "1-1").reward > 0
    assert score_step(st(100), st(100), w, "1-1").reward < 0  # standing still costs a little
    big = score_step(st(100), st(400), w, "1-1").reward
    assert big == (w.progress_clip - w.time_penalty) / w.scale


def test_death_and_flag_end_the_attempt():
    w = RewardWeights()
    d = score_step(st(), st(dying=True), w, "1-1")
    assert d.done and d.reason == "death" and d.reward < 0
    assert score_step(st(), st(pit=True), w, "1-1").reason == "death"
    assert score_step(st(lives=2), st(lives=1), w, "1-1").reason == "death"
    f = score_step(st(), st(flag=True), w, "1-1")
    assert f.done and f.reason == "flag" and f.reward > 0


def test_a_warp_to_another_world_ends_the_attempt_with_nothing():
    w = RewardWeights()
    out = score_step(st(3000, level=(1, 2)), st(40, level=(4, 1)), w, "1-2")
    assert out.reason == "warp" and out.done and out.reward == -w.time_penalty / w.scale


def test_held_tracker_counts_how_long_a_is_held():
    from mario.preprocess import ACTIONS, HeldTracker

    jump_right = ACTIONS.index(frozenset({"RIGHT", "A"}))
    right = ACTIONS.index(frozenset({"RIGHT"}))
    h = HeldTracker()
    assert h.features()[-1] == 0 and h.features()[0] == 1  # nothing held yet
    for _ in range(3):
        h.after(jump_right)
    f = h.features()
    assert f[jump_right] == 1 and f.sum() == 1 + f[-1]
    assert f[-1] == 12 / 32  # three moves of 4 frames
    for _ in range(20):
        h.after(jump_right)
    assert h.features()[-1] == 1.0  # capped: a full jump
    h.after(right)
    assert h.features()[-1] == 0  # let go


def test_old_checkpoint_is_set_aside_not_loaded(tmp_path):
    import torch

    from mario.train import Trainer

    run = tmp_path / "Level1-1"
    run.mkdir()
    torch.save({"model": {}, "optimizer": {}, "progress": {"generation": 105}}, run / "latest.pt")  # a v1 file
    t = Trainer(run_dir=run)
    assert t.progress.generation == 0
    assert (run / "latest.v1.pt").exists() and not (run / "latest.pt").exists()
    assert "starts again" in t.progress.message
    t.progress.generation = 3
    t.save()
    assert Trainer(run_dir=run).progress.generation == 3  # a v2 file loads


def test_only_one_engine_trains_a_run(tmp_path):
    from mario.train import Trainer

    a = Trainer(run_dir=tmp_path / "Level1-1")
    b = Trainer(run_dir=tmp_path / "Level1-1")
    held = a._claim()
    assert held is not None
    assert b._claim() is None  # refused while the first holds it
    b._run()
    assert b.progress.status == "error" and "already training" in b.progress.message
    held.close()
    again = b._claim()
    assert again is not None
    again.close()


def test_route_scoring():
    from mario.reward import ROUTE, cleared, route_next

    # every level, in order (#68): no warps
    assert len(ROUTE) == 32 and ROUTE[0] == "1-1" and ROUTE[-1] == "8-4"
    assert route_next("1-2") == "1-3" and route_next("1-4") == "2-1" and route_next("8-4") is None
    w = RewardWeights()
    # the flagpole is the way on, everywhere; the time left on the clock pays on top
    flag = score_step(st(3000, level=(1, 2)), st(3000, level=(1, 2), flag=True, time=300), w, "1-2")
    slow = score_step(st(3000, level=(1, 2)), st(3000, level=(1, 2), flag=True, time=100), w, "1-2")
    assert flag.reason == slow.reason == "flag" and flag.reward > slow.reward > 0
    assert flag.reward - slow.reward == pytest.approx(200 * w.time_bonus / w.scale)
    # into the next level through the end pipe or a castle's axe: the flag too
    assert score_step(st(3000, level=(1, 4)), st(40, level=(2, 1)), w, "1-4").reason == "flag"
    # 1-2's warp zone (any pipe) and 4-2's vine: nothing
    for to in ((2, 1), (3, 1), (4, 1)):
        assert score_step(st(3000, level=(1, 2)), st(40, level=to), w, "1-2").reason == "warp"
    assert score_step(st(2000, level=(4, 2)), st(40, level=(8, 1)), w, "4-2").reason == "warp"
    assert cleared("flag") and not cleared("warp") and not cleared("exit")


def test_growing_a_v2_network_keeps_what_it_learnt():
    import torch

    from mario.agent import ActorCritic, grow_v2
    from mario.preprocess import ACTIONS, SENSES_SIZE, V2_ACTIONS

    torch.manual_seed(0)
    # a stand-in v2 network: seven moves, 3136 + 8 inputs to its body
    v3 = ActorCritic()
    old = {k: v.clone() for k, v in v3.state_dict().items()}
    old["body.0.weight"] = torch.randn(512, 3136 + V2_ACTIONS + 1) * 0.01
    old["actor.weight"] = torch.randn(V2_ACTIONS, 512) * 0.1
    old["actor.bias"] = torch.randn(V2_ACTIONS)
    grown = grow_v2(old)
    m = ActorCritic()
    m.load_state_dict(grown)
    # Same picture and same hands (last move RIGHT, A held 8 frames) as the old network saw them:
    frames = torch.randint(0, 255, (1, 4, 84, 84), dtype=torch.uint8)
    held_old = torch.zeros(1, V2_ACTIONS + 1)
    held_old[0, 1], held_old[0, -1] = 1, 0.25
    held_new = torch.rand(1, SENSES_SIZE)  # (any danger: it starts unused, #93)
    held_new[0, : len(ACTIONS) + 1] = 0
    held_new[0, 1], held_new[0, len(ACTIONS)] = 1, 0.25
    seen = m.eyes(frames.float() / 255)
    h_old = torch.relu(torch.cat([seen, held_old], 1) @ old["body.0.weight"].T + old["body.0.bias"])
    logits_old = h_old @ old["actor.weight"].T + old["actor.bias"]
    logits_new, _ = m(frames, held_new)
    assert torch.allclose(logits_new[0, :V2_ACTIONS], logits_old[0], atol=1e-4)  # old moves unchanged
    left, jump_left = logits_new[0, 6], logits_new[0, 7]
    assert torch.isclose(jump_left, left - 1.5, atol=1e-4)  # new moves start as quieter copies


def test_new_ground_powerups_hits_and_points():
    w = RewardWeights()
    base = st(500)
    # backing up costs only time; coming back over old ground pays nothing until new ground
    back = score_step(base, st(480), w, "1-1", furthest=500)
    assert back.reward == -w.time_penalty / w.scale
    again = score_step(st(480), st(495), w, "1-1", furthest=500)
    assert again.reward == -w.time_penalty / w.scale
    new = score_step(st(500), st(505), w, "1-1", furthest=500)
    assert new.reward > 0
    big = MarioState(1, 1, 500, 0, 2, 0, 400, 0, 1, False, False, False)
    small = MarioState(1, 1, 500, 0, 2, 0, 400, 0, 0, False, False, False)
    assert score_step(small, big, w, "1-1", furthest=500).reward > 2  # a mushroom
    assert score_step(big, small, w, "1-1", furthest=500).reward < -0.5  # hit and shrunk
    brick = MarioState(1, 1, 500, 0, 2, 0, 400, 50, 1, False, False, False)
    assert score_step(big, brick, w, "1-1", furthest=500).reward > 0  # a brick broken: points


def test_warp_zone_pipes_are_told_apart_from_the_normal_way_on():
    from mario.reward import is_warp

    assert is_warp("1-2", "2-1") and is_warp("1-2", "3-1") and is_warp("4-2", "6-1")
    assert not is_warp("1-2", "1-3") and not is_warp("1-1", "1-2")


def test_the_viewer_snapshot_leaves_each_levels_chart_history_out(tmp_path):
    """#158: each level keeps up to 2,000 chart points. Copying and sending them 5 times a second
    to each viewer took most of the server's time, so the snapshot leaves them out."""
    from mario.train import Trainer

    t = Trainer(run_dir=tmp_path / "Level1-1")
    p = t.progress
    for lv in ("1-1", "1-2"):
        p.levels[lv] = {"attempts": 10, "clears": 4, "best": 900, "avg": 500.0, "clear_rate": 40.0,
                        "best_time": 21.2, "history": [[g, 500.0, 900, 40.0] for g in range(2000)]}
    p.history = [[g, 500.0, 900, 40.0] for g in range(2000)]
    p.unlocked = ["1-1", "1-2"]

    snap = t.snapshot()
    assert all("history" not in st for st in snap["levels"].values())
    assert snap["levels"]["1-2"]["best_time"] == 21.2 and snap["levels"]["1-1"]["clear_rate"] == 40.0
    assert len(snap["history"]) == 300 and snap["history"][-1][0] == 1999  # the headline chart's last 300
    assert snap["unlocked"] == ["1-1", "1-2"] and "device" in snap and "workers" in snap

    # A copy: changing it leaves training's own numbers (and the saved history) alone
    snap["levels"]["1-1"]["attempts"] = 0
    snap["unlocked"].append("9-9")
    assert p.levels["1-1"]["attempts"] == 10 and p.unlocked == ["1-1", "1-2"]
    assert len(p.levels["1-1"]["history"]) == 2000
