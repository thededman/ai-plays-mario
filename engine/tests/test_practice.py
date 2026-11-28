from mario import practice
from mario.practice import PracticePlan, hard_spots, pick_waypoint
from mario.store import Store


def test_no_spots_until_enough_deaths():
    assert hard_spots([640] * 50) == []


def test_hard_spots_are_where_deaths_pile_up():
    deaths = [640] * 60 + [1410] * 90 + [2430] * 30 + list(range(200, 3000, 50))  # plus scattered ones
    spots = hard_spots(deaths)
    xs = [x for x, _ in spots]
    assert xs[0] // 64 == 1410 // 64 and xs[1] // 64 == 640 // 64 and xs[2] // 64 == 2430 // 64
    assert len(spots) <= practice.MAX_SPOTS
    assert all(n >= 0.04 * len(deaths) for _, n in spots)


def test_deaths_right_at_the_start_are_not_a_spot():
    assert hard_spots([60] * 200) == []


def test_pick_waypoint_starts_a_little_before_the_spot():
    have = [0, 5, 10, 15, 20]  # save points at 0, 320, 640, 960, 1280 px
    assert pick_waypoint(have, 1410) == 15  # 1410-160=1250 -> the last save point at or before it: 960
    assert pick_waypoint(have, 700) == 5  # 540 -> 320
    assert pick_waypoint([30], 700) is None  # nothing before it


def test_plan_counts_practice_apart_and_tracks_pass_rates():
    plan = PracticePlan(share=0.5)
    for _ in range(150):
        plan.note({"practice": 0, "reason": "death", "end_x": 1410, "distance": 1410})
    plan.refresh()
    x = plan.spots[0][0]
    assert plan.for_workers() == {"spots": [[x, 150]], "share": 0.5}
    plan.note({"practice": x, "reason": "death", "end_x": x, "distance": x})  # failed
    plan.note({"practice": x, "reason": "flag", "end_x": 3161, "distance": 3161})  # passed
    snap = plan.snapshot()
    assert snap["attempts"] == 2 and snap["spots"][0]["pass_rate"] == 50.0
    assert len(plan.full_run_deaths) == 150  # practice deaths don't pick the spots


def test_store_keeps_practice_apart(tmp_path):
    db = Store(tmp_path / "m.db")
    e = {"level": "1-1", "distance": 700, "end_x": 690, "reward": 1.0, "steps": 9, "reason": "death"}
    db.add_episodes("Level1-1", 1, [e, {**e, "end_x": 1400, "practice": 1440}])
    assert db.recent_full_run_deaths("Level1-1") == [690]
