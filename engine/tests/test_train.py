import numpy as np

from mario.ram import MarioState
from mario.reward import RewardWeights, score_step
from mario.train import finished_attempts


def st(x=100, level=(1, 1), dying=False, pit=False, flag=False, lives=2):
    return MarioState(level[0], level[1], x, 0, lives, 0, 400, 0, 0, dying, pit, flag)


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


def test_warp_to_another_world_counts_as_a_clear_not_a_step_back():
    w = RewardWeights()
    out = score_step(st(3000, level=(1, 2)), st(40, level=(4, 1)), w, "1-2")
    assert out.reason == "flag" and out.reward > 0
