"""#90: near a wall (a spot almost no try gets past), new heights pay."""
from mario import env as env_mod
from mario import practice
from mario.env import MarioEnv
from mario.ram import MarioState


def st(x, y, level=(2, 2), dying=False):
    return MarioState(level[0], level[1], x, y, 2, 0, 300, 0, 0, dying, False, False)


def _env():
    e = MarioEnv()
    e._reset_counters()
    e.walls = {"2-2": [1232]}
    return e


def test_new_heights_near_a_wall_pay_less_the_more_they_are_tried():
    e = _env()
    scale = e.weights.scale
    e.state = st(1200, 40)
    assert e._depth_bonus() == env_mod.DEPTH_BONUS / scale  # a place no try has reached
    assert e._depth_bonus() == 0.0  # the same place again, this try: nothing
    e.state = st(1200, 120)  # lower down: a new place
    assert e._depth_bonus() > 0
    e.state = st(900, 120)  # far from the wall
    assert e._depth_bonus() == 0.0
    e.state = st(1200, 40, level=(2, 1))  # no wall on this level
    assert e._depth_bonus() == 0.0
    e._reset_counters()  # the next try: the top is worth less now, still something
    e.state = st(1200, 40)
    assert abs(e._depth_bonus() - env_mod.DEPTH_BONUS / 2 ** 0.5 / scale) < 1e-9


def test_a_try_never_earns_more_than_the_cap():
    e = _env()
    total = 0.0
    for x in range(1040, 1265, 8):
        for y in range(0, 240, 16):
            e.state = st(x, y)
            total += e._depth_bonus()
    assert abs(total - env_mod.DEPTH_CAP / e.weights.scale) < 1e-9
    e.state = st(1100, 30, dying=True)
    assert e._depth_bonus() == 0.0


def test_a_spot_almost_never_passed_is_a_wall():
    plan = practice.PracticePlan()
    plan.spots = [[1184, 900], [1504, 100]]
    for i in range(practice.WALL_TRIES // 2):  # full runs and practice alike count
        plan.note({"practice": 0, "start_x": 40, "distance": 1300 if i == 0 else 1200, "reason": "death", "end_x": 1200})
        plan.note({"practice": 1184, "start_x": 1024, "distance": 1200, "reason": "death", "end_x": 1200})
    for i in range(practice.WALL_TRIES):
        plan.note({"practice": 1504, "start_x": 1344, "distance": 1700 if i % 2 else 1500, "reason": "death", "end_x": 1500})
    plan.note({"practice": 0, "start_x": 40, "distance": 300, "reason": "death", "end_x": 300})  # never got there
    assert plan.reach[1184].tries.count(True) == 1 and len(plan.reach[1184].tries) == practice.WALL_TRIES
    assert plan.walls() == [1184]  # 1% passed; 1504 is passed half the time (tries from past 1184 don't count there)
    assert plan.snapshot()["walls"] == [1184]
    young = practice.PracticePlan()
    young.spots = [[1184, 50]]
    young.note({"practice": 1184, "start_x": 1024, "distance": 1200, "reason": "death", "end_x": 1200})
    assert young.walls() == []  # too few tries to call it a wall
