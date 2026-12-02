from mario.route import FRONTIER_SHARE, UNLOCK_MIN, Curriculum
from mario.train import Trainer


def test_starts_on_1_1_only():
    c = Curriculum()
    assert c.unlocked == ["1-1"] and c.weights() == [["1-1", 1.0]]


def test_unlocks_the_next_level_once_mastered():
    c = Curriculum()
    for i in range(UNLOCK_MIN):
        c.note("1-1", "flag" if i % 10 < 5 else "death")  # 50%: not yet
    assert c.maybe_unlock({"1-2"}) is None
    for _ in range(UNLOCK_MIN):
        c.note("1-1", "flag")
    assert c.maybe_unlock(set()) is None  # no start point for 1-2: wait
    assert c.maybe_unlock({"1-2"}) == "1-2"
    assert c.frontier == "1-2"
    w = dict(c.weights())
    assert w["1-2"] == FRONTIER_SHARE and abs(sum(w.values()) - 1) < 1e-9


def test_off_route_exit_is_not_a_clear():
    c = Curriculum(["1-1", "1-2"])
    for _ in range(UNLOCK_MIN):
        c.note("1-2", "exit")  # finishing 1-2 by its flagpole goes to 1-3, not world 4
    assert c.clear_rate("1-2") == 0.0 and c.maybe_unlock({"4-1"}) is None


def test_trainer_keeps_numbers_per_level(tmp_path):
    t = Trainer(run_dir=tmp_path / "Level1-1")
    t.route = Curriculum(["1-1", "1-2"])
    eps = [
        {"level": "1-1", "distance": 3161, "end_x": 3161, "reward": 1, "steps": 330, "reason": "flag"},
        {"level": "1-1", "distance": 3161, "end_x": 3165, "reward": 1, "steps": 300, "reason": "flag"},
        {"level": "1-2", "distance": 900, "end_x": 900, "reward": 1, "steps": 9, "reason": "death"},
        {"level": "1-2", "distance": 3000, "end_x": 40, "reward": 1, "steps": 9, "reason": "warp"},
        {"level": "1-2", "distance": 2900, "end_x": 2900, "reward": 1, "steps": 700, "reason": "flag"},
    ]
    t._record(eps, 1000.0)
    p = t.progress
    assert p.frontier == "1-2" and p.unlocked == ["1-1", "1-2"]
    assert p.levels["1-2"]["attempts"] == 3 and p.levels["1-2"]["warps"] == 1  # a warp taken: not a clear
    assert p.levels["1-2"]["clears"] == 1 and p.clears == 3
    # the speedrun: fastest clear from the start (300 decisions x 4 frames = 20 s), the flag's x, the sum
    assert p.levels["1-1"]["best_time"] == 20.0 and p.levels["1-1"]["flag_x"] == 3165
    assert p.sum_of_best == round(20.0 + 700 * 4 / 60, 2)
    assert p.death_x == {"1-2": [900]}
    assert p.history == p.levels["1-2"]["history"] and p.best_distance == 3000


def test_old_checkpoint_becomes_1_1(tmp_path):
    import torch

    from mario.agent import MODEL_VERSION

    t = Trainer(run_dir=tmp_path / "Level1-1")
    ck_progress = {"generation": 600, "episodes": 5000, "clears": 900, "best_distance": 3161,
                   "avg_distance": 2900.0, "history": [[600, 2900.0, 3161, 80.0]]}
    t.run_dir.mkdir(parents=True)
    torch.save({"model_version": MODEL_VERSION, "model": t.model.state_dict(),
                "optimizer": t.optimizer.state_dict(), "progress": ck_progress}, t.checkpoint_path)
    p = Trainer(run_dir=tmp_path / "Level1-1").progress
    assert p.generation == 600 and p.frontier == "1-1"
    assert p.levels["1-1"]["clears"] == 900 and p.history == [[600, 2900.0, 3161, 80.0]]


def test_learnt_levels_get_practice_by_need():
    # #90: 2-1 slid from 49% to 12% while an even split gave it 8% of the tries
    c = Curriculum(["1-1", "2-1", "2-2"])
    for i in range(UNLOCK_MIN):
        c.note("1-1", "flag" if i % 10 < 9 else "death")  # 90%
        c.note("2-1", "flag" if i % 10 < 1 else "death")  # 10%
    w = dict(c.weights())
    assert w["2-2"] == FRONTIER_SHARE and abs(sum(w.values()) - 1) < 1e-6
    # need: 0.1 + 0.1 = 0.2 for 1-1, 0.1 + 0.9 = 1.0 for 2-1
    assert abs(w["2-1"] / w["1-1"] - 5.0) < 0.01
    assert abs(sum(c.needs().values()) - 1) < 1e-9


def test_a_level_with_no_runs_yet_counts_as_needing_practice():
    c = Curriculum(["1-1", "1-2", "1-3"])
    for _ in range(50):
        c.note("1-1", "flag")
    w = dict(c.weights())
    assert w["1-2"] > w["1-1"] and c.runs("1-1") == 50 and c.runs("1-2") == 0


def test_a_lucky_window_does_not_unlock():
    # #90: about 45% really, 60% in one stretch of 100
    c = Curriculum()
    for i in range(UNLOCK_MIN // 2):
        c.note("1-1", "flag" if i % 10 < 3 else "death")  # 30%
    for i in range(UNLOCK_MIN // 2):
        c.note("1-1", "flag" if i % 10 < 6 else "death")  # 60%
    assert c.maybe_unlock({"1-2"}) is None  # 45% over the window


# --- moving on when stuck (#126) ------------------------------------------------------------


def stuck_at(c, level, pct):
    for i in range(UNLOCK_MIN):
        c.note(level, "flag" if i % 100 < pct else "death")


def test_a_stuck_level_lets_the_next_one_open_and_keeps_learning():
    c = Curriculum(["1-1", "1-2", "1-3", "1-4", "2-1", "2-2"])
    stuck_at(c, "2-2", 10)
    assert c.move_on({"2-3"}) is None  # 10%: under MOVE_ON_RATE, it stays
    stuck_at(c, "2-2", 21)
    assert c.move_on(set()) is None  # no start point for 2-3 yet
    assert c.move_on({"2-3"}) == "2-3"
    assert c.frontier == "2-3" and c.still_learning == ["2-2"] and c.learning() == ["2-2", "2-3"]
    w = dict(c.weights())
    assert w["2-2"] == w["2-3"] == FRONTIER_SHARE / 2  # 2-2 keeps half the frontier's training
    assert abs(sum(w.values()) - 1) < 1e-3
    assert all(w[lv] < FRONTIER_SHARE / 2 for lv in ("1-1", "1-2", "1-3", "1-4", "2-1"))


def test_no_more_than_two_levels_are_learned_at_once():
    c = Curriculum(["1-1", "1-2", "1-3"], still_learning=["1-2"])
    stuck_at(c, "1-3", 30)
    assert c.move_on({"1-4"}) is None  # 1-2 is still being learned: 1-4 waits
    stuck_at(c, "1-2", 70)
    assert c.graduate() == ["1-2"] and c.still_learning == []
    assert c.move_on({"1-4"}) == "1-4"


def test_mastering_the_frontier_still_opens_the_next_at_once():
    c = Curriculum(["2-1", "2-2"], still_learning=["2-1"])
    stuck_at(c, "2-2", 70)
    assert c.maybe_unlock({"2-3"}) == "2-3" and c.learning() == ["2-1", "2-3"]


def test_the_trainer_moves_on_once_the_level_has_been_stuck_long_enough(tmp_path):
    t = Trainer(run_dir=tmp_path / "Level1-1")
    t.route = Curriculum(["1-1", "1-2"])
    t._missing_starts = lambda: []
    stuck_at(t.route, "1-2", 25)
    told = []
    t._tell_workers = lambda envs: told.append(1)
    t._refresh_own = lambda force=False: None
    t.progress.generation = 5000
    t._stall = {"level": "1-2", "best": 25.0, "since": 5000 - t.cfg.move_on_generations + 1, "raised_from": None}
    t._move_on_when_stuck(None)
    assert t.route.unlocked == ["1-1", "1-2"] and not told  # not stuck long enough yet
    t._stall["since"] -= 1
    t._move_on_when_stuck(None)
    p = t.progress
    assert p.unlocked == ["1-1", "1-2", "1-3"] and p.still_learning == ["1-2"] and told
    assert "1-3 opens" in p.message and "1-2 keeps half" in p.message


def test_still_learning_survives_a_restart(tmp_path):
    t = Trainer(run_dir=tmp_path / "Level1-1")
    t.route = Curriculum(["1-1", "1-2", "1-3"], still_learning=["1-2"])
    t._frontier_view()
    t.save()
    back = Trainer(run_dir=tmp_path / "Level1-1")
    assert back.route.still_learning == ["1-2"] and back.route.frontier == "1-3"
