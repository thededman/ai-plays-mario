import numpy as np

from mario import lessons, replay
from mario.preprocess import ACTIONS


def move(*buttons):
    return ACTIONS[lessons.nearest_action(frozenset(buttons))]


def test_buttons_map_to_the_nearest_move():
    assert move() == frozenset()
    assert move("RIGHT", "A", "B") == {"RIGHT", "A", "B"}
    assert move("LEFT", "A") == {"LEFT", "A"}
    assert move("A") == {"A"}
    assert move("B") == frozenset()  # running on the spot is standing still
    assert move("DOWN") == {"DOWN"}  # into a pipe
    assert move("UP") == {"UP"}  # up a vine
    assert move("RIGHT", "DOWN") == {"RIGHT"}  # a sideways press wins over a stray down
    assert move("START") == frozenset()


def test_a_move_is_what_was_held_most_of_the_four_frames():
    r, ra = frozenset({"RIGHT"}), frozenset({"RIGHT", "A"})
    assert ACTIONS[lessons.group_action([ra, ra, ra, r])] == ra
    assert ACTIONS[lessons.group_action([r, r, r, ra])] == r
    assert ACTIONS[lessons.group_action([ra, ra, r, r])] == ra  # half counts


def test_trim_cuts_the_end():
    frames, n = lessons.trim([[1, 100], [2, 50], [3, 30]], 60)
    assert n == 120 and frames == [[1, 100], [2, 20]]


def rec(frames):
    r = replay.Recorder()
    for _ in range(frames):
        r.add({"RIGHT", "B"})
    return r


def test_save_trims_deaths_and_drops_short_lessons(tmp_path):
    kw = dict(cartridge="X", state=b"state", level="1-2", start_x=900, lessons_dir=tmp_path)
    assert lessons.save(recorder=rec(200), end="death", **kw) is None  # 200 - 120 is under 3 s
    lid = lessons.save(recorder=rec(400), end="death", **kw)
    meta, state = lessons.load(lid, tmp_path)
    assert meta["frame_count"] == 280 and state == b"state" and meta["start_x"] == 900
    assert [r["id"] for r in lessons.listing(tmp_path)] == [lid]
    assert lessons.starts_by_level(tmp_path) == {"1-2": [[900, b"state"]]}
    assert lessons.discard(lid, tmp_path) and lessons.listing(tmp_path) == []
    assert not lessons.discard("../x", tmp_path)


class FakeEm:
    def get_state(self):
        return b"saved"


class FakeEnv:
    em = FakeEm()

    placed = True  # Mario in play (after a death he isn't, for a moment)

    def get_ram(self):
        r = np.zeros(0x800, np.uint8)
        r[0x0772] = 3  # a level is running
        r[0x075F], r[0x075C] = 0, 1  # 1-2
        r[0x006D], r[0x0086] = 900 // 256, 900 % 256  # x 900
        r[0x000E] = 0x08 if self.placed else 0x00
        r[0x001D] = 0  # on the ground
        return r


def test_teach_mode_records_from_take_over_to_hand_back(monkeypatch, tmp_path):
    from mario import romcheck
    from mario.game import Game
    from mario.ram import MarioState

    monkeypatch.setattr(lessons, "LESSONS_DIR", tmp_path)
    saved = []
    g = Game()
    g.cartridge = romcheck.RomStatus(True, "", romcheck.COMBO)
    g.on_lesson = saved.append
    g.state = MarioState(1, 2, 900, 0, 2, 0, 300, 0, 0, False, False, False)
    g.set_mode("teach")
    assert g.player.name == "human"
    env = FakeEnv()
    for _ in range(300):
        g._teach_before_frame(env)
        g.lesson["recorder"].add({"RIGHT"})
        g._teach_after_frame(False)
    assert g.snapshot()["teach"]["recording"] is True
    g.set_mode("watch")  # hand back: the game thread saves it on the next frame
    g._teach_before_frame(env)
    assert g.lesson is None and len(saved) == 1 and g.lessons_saved == 1
    meta, state = lessons.load(saved[0], tmp_path)
    assert meta["level"] == "1-2" and meta["start_x"] == 900 and meta["end"] == "handback" and state == b"saved"


def test_a_one_frame_down_on_a_pipe_is_kept():
    n, d, r = frozenset(), frozenset({"DOWN"}), frozenset({"RIGHT"})
    assert ACTIONS[lessons.group_action([n, n, n, d])] == {"DOWN"}  # David's warp: one frame of DOWN
    assert ACTIONS[lessons.group_action([frozenset({"UP"}), n, n, n])] == {"UP"}  # a vine
    assert ACTIONS[lessons.group_action([r, r, r, d])] == {"RIGHT"}  # still running: the down was a slip


def test_listing_skips_files_that_are_not_lessons(tmp_path):
    lid = lessons.save(cartridge="X", state=b"s", recorder=rec(400), level="1-2", start_x=900, end="handback",
                       lessons_dir=tmp_path)
    (tmp_path / "drill.json").write_text('{"1-2": []}')  # an old engine once crashed on a file like this
    assert [r["id"] for r in lessons.listing(tmp_path)] == [lid]


def test_a_lesson_starts_only_once_mario_is_back_in_play():
    from mario import romcheck
    from mario.game import Game

    g = Game()
    g.cartridge = romcheck.RomStatus(True, "", romcheck.COMBO)
    g.state = None
    g.set_mode("teach")
    env = FakeEnv()
    env.placed = False  # the level runs, but Mario isn't put back yet (#76: x read 0, really 1064)
    g.state = g.state or __import__("mario.ram", fromlist=["MarioState"]).MarioState(1, 2, 0, 0, 2, 0, 300, 0, 0, False, False, False)
    g._teach_before_frame(env)
    assert g.lesson is None
    env.placed = True
    g._teach_before_frame(env)
    assert g.lesson["start_x"] == 900
