"""GHOST RACE (#120): a level's saved clears, played back as tracks, run beside the fastest."""

import json

import pytest

from mario import ghosts, replay, romcheck


def rec(rid, generation, frames=100, level="1-1", source="training", reason="flag", at=0.0):
    return {"id": rid, "generation": generation, "frame_count": frames, "level": level,
            "state": romcheck.state_name(level), "source": source, "reason": reason, "at": at}


def test_a_race_is_the_levels_training_clears_from_its_own_start():
    listing = [
        rec("a", 900), rec("b", 185), rec("c", 50, level="1-2"),
        rec("d", 70, source="screen"), rec("e", 80, reason="warp"),
        {**rec("f", 90), "state": "Level1-1-mid"},
    ]
    assert [r["id"] for r in ghosts.recordings("1-1", listing)] == ["b", "a"]  # oldest generation first
    assert ghosts.levels(listing) == ["1-1"]  # 1-2 has one clear: no race


def test_tracks_are_made_again_when_the_recordings_change(tmp_path):
    listing = [rec("a", 1), rec("b", 2)]
    data = {"level": "1-1", "tracks": [{"id": "a"}, {"id": "b"}]}
    ghosts.cache_path("1-1", tmp_path).write_text(json.dumps(data))
    assert ghosts.cached("1-1", listing, tmp_path) == data
    assert ghosts.cached("1-1", listing + [rec("c", 3)], tmp_path) is None  # a new clear: stale
    assert ghosts.cached("1-2", listing, tmp_path) is None


def track(gen, xs, area=0, y=150):
    n = len(xs)
    return {"id": f"g{gen}", "generation": gen, "x": list(xs), "y": [y] * n, "area": [area] * n, "dead": [0] * n}


def test_ghosts_are_placed_in_the_picture_by_the_camera():
    tracks = [track(185, [300, 310, 320]), track(9000, [900, 905, 910]), track(50, [400, 400, 400], area=7)]
    got = ghosts.positions(tracks, 1, left=250, area=0)
    # gen 185 is 60 px into the picture; gen 9000 is off it to the right; gen 50 is in a bonus room
    assert got == [[185, 60, 150 + ghosts.SPRITE_DROP, 0]]
    assert ghosts.positions(tracks, 99, left=250, area=0)[0][1] == 70  # a finished run stays where it ended


def test_the_fastest_clear_leads():
    data = {"tracks": [track(185, range(300)), track(60000, range(200)), track(50000, range(200))]}
    assert ghosts.leader_of(data)["generation"] == 60000  # as fast as 50000: the newer leads


def test_too_few_clears_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(ghosts, "recordings", lambda level: [rec("a", 1)])
    with pytest.raises(ValueError):
        ghosts.build("1-1", tmp_path)


@pytest.mark.skipif(not romcheck.check().ok, reason="needs the owner's cartridge installed")
def test_a_track_follows_mario_through_a_recording():
    r = replay.Recorder()
    for _ in range(240):
        r.add({"RIGHT", "B"})
    cart = romcheck.check().cartridge
    t = ghosts.track({"id": "t", "generation": 1, "cartridge": cart.game, "state": "Level1-1",
                      "frames": r.frames, "frame_count": r.count})
    assert len(t["x"]) == 240 and max(t["x"]) > t["x"][0] + 100  # he ran right...
    assert t["dead"][0] == 0 and t["dead"][-1] == 1  # ...straight into the first Goomba
