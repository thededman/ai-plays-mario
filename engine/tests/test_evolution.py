"""EVOLUTION VIDEO (#121): how the network learned a level, as one YouTube-ready MP4."""

import sqlite3

import pytest

from mario import evolution


def rec(rid, generation, frames, at=0.0):
    return {"id": rid, "generation": generation, "frame_count": frames, "seconds": frames / 60, "at": at}


def test_it_shows_the_first_clear_one_on_the_way_and_the_fastest():
    recs = [rec("a", 185, 1988), rec("b", 30000, 1500), rec("c", 50000, 1300), rec("d", 61390, 1290), rec("e", 60000, 1400)]
    picks = evolution.pick(recs)
    assert [(label, r["id"]) for label, r in picks] == [("FIRST CLEAR", "a"), ("ON THE WAY", "b"), ("FASTEST", "d")]


def test_two_clears_make_a_two_panel_video_and_one_is_refused():
    picks = evolution.pick([rec("a", 185, 1988), rec("d", 61390, 1290)])
    assert [label for label, _ in picks] == ["FIRST CLEAR", "FASTEST"]
    with pytest.raises(ValueError):
        evolution.pick([rec("a", 185, 1988)])


def test_the_learning_curve_comes_from_full_runs_on_a_log_scale(tmp_path):
    db = sqlite3.connect(tmp_path / "mario.db")
    db.execute("CREATE TABLE episodes (generation INT, level TEXT, distance INT, reason TEXT, practice INT)")
    rows = [(g, "1-1", 294 if g == 1 else 3000, "flag" if g >= 100 else "death", 0) for g in range(1, 10001) for _ in range(5)]
    rows += [(5000, "1-1", 100, "death", 1500)] * 50  # practice tries don't count
    db.executemany("INSERT INTO episodes VALUES (?, ?, ?, ?, ?)", rows)
    db.commit()
    db.close()
    c = evolution.curve("1-1", tmp_path / "mario.db", buckets=40)
    assert c["first_gen"] == 1 and c["last_gen"] == 10000 and c["first_best"] == 294
    early = [p for g, p in c["points"] if g < 50]
    late = [p for g, p in c["points"] if g > 1000]
    assert early and max(early) == 0 and late and min(late) == 100
    assert len([g for g, _ in c["points"] if g < 100]) >= 8  # the first 100 generations get room
    assert evolution.curve("8-4", tmp_path / "mario.db")["points"] == []


def test_the_video_is_one_picture_track_and_no_sound(tmp_path):
    parts = {"title": tmp_path / "t.png", "background": tmp_path / "b.png", "end": tmp_path / "e.png",
             "clips": [tmp_path / "c0.mkv", tmp_path / "c1.mkv", tmp_path / "c2.mkv"]}
    cmd = evolution.command(parts, [1988, 1290, 1300], tmp_path / "out.mp4")
    assert "-an" in cmd and cmd.count("-i") == 6
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "concat=n=3:v=1:a=0" in graph
    assert f"overlay={evolution.PANELS_X}:{evolution.PANELS_Y}" in graph
    assert "stop_duration=2.000" in graph  # the slowest clear holds its last frame for the hold
    # the three panels fit side by side on a 1920-wide frame
    assert evolution.PANELS_X * 2 + 3 * evolution.PANEL_W + 2 * evolution.GAP == evolution.W


def test_the_newest_video_of_a_level_is_found(tmp_path):
    (tmp_path / "evolution-1-1-20261201-1600.mp4").write_bytes(b"")
    (tmp_path / "evolution-1-1-20261201-1700.mp4").write_bytes(b"")
    (tmp_path / "evolution-1-2-20261201-1800.mp4").write_bytes(b"")
    assert evolution.latest("1-1", tmp_path).name == "evolution-1-1-20261201-1700.mp4"
    assert evolution.latest("2-2", tmp_path) is None


def test_the_pictures_are_full_hd():
    picks = [("FIRST CLEAR", rec("a", 185, 1988)), ("FASTEST", rec("d", 61390, 1290))]
    c = {"points": [(1, 0.0), (100, 50.0), (1000, 95.0)], "first_gen": 1, "last_gen": 1000, "first_best": 294}
    for im in (evolution.title_card("1-1", picks), evolution.background("1-1", picks, c), evolution.end_card()):
        assert im.size == (1920, 1080)
