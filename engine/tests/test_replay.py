import json

from mario import replay
from mario.players import ReplayPlayer


def test_mask_round_trip():
    for held in [frozenset(), frozenset({"RIGHT", "A", "B"}), frozenset({"START"})]:
        assert replay.unmask(replay.mask(held)) == held


def test_recorder_run_length_encodes():
    r = replay.Recorder()
    for held in [{"RIGHT"}] * 5 + [{"RIGHT", "A"}] * 3 + [{"RIGHT"}] * 2:
        r.add(held)
    assert r.count == 10
    assert [n for _, n in r.frames] == [5, 3, 2]
    assert list(replay.expand(r.frames))[5] == frozenset({"RIGHT", "A"})


def save(tmp_path, source="training", frames=10, state="Level1-1"):
    r = replay.Recorder()
    for _ in range(frames):
        r.add({"RIGHT"})
    return replay.save(
        cartridge="X", state=state, recorder=r, level="1-1", distance=3000, reason="flag",
        source=source, player="network", generation=5, replays_dir=tmp_path,
    )


def test_save_load_and_listing(tmp_path):
    rid = save(tmp_path)
    rec = replay.load(rid, tmp_path)
    assert rec["frame_count"] == 10 and rec["seconds"] == 0.2 and rec["end_level"] == "1-1"
    listed = replay.listing(tmp_path)
    assert [r["id"] for r in listed] == [rid] and "frames" not in listed[0]


def test_load_refuses_paths(tmp_path):
    import pytest

    with pytest.raises(ValueError):
        replay.load("../secrets", tmp_path)


def test_prune_keeps_first_fastest_latest_and_all_screen_runs(tmp_path):
    ids = []
    for i in range(40):
        rid = save(tmp_path, frames=100 + i)
        rec = json.loads((tmp_path / f"{rid}.json").read_text())
        rec["at"] = 1000 + i  # oldest first, and the oldest are also the fastest here
        (tmp_path / f"{rid}.json").write_text(json.dumps(rec))
        ids.append(rid)
    screen = save(tmp_path, source="screen", frames=999)
    removed = replay.prune("Level1-1", tmp_path)
    left = {r["id"] for r in replay.listing(tmp_path)}
    assert removed == 40 - 20
    assert ids[0] in left  # the first
    assert set(ids[:10]) <= left  # the fastest
    assert set(ids[-10:]) <= left  # the latest
    assert screen in left


def test_replay_player_plays_frames_then_idles():
    r = replay.Recorder()
    for held in [{"RIGHT"}] * 3:
        r.add(held)
    p = ReplayPlayer({"frame_count": r.count, "frames": r.frames}, tail=2)
    out = [p.act(None) for _ in range(5)]
    assert out == [frozenset({"RIGHT"})] * 3 + [frozenset()] * 2
    assert p.done and p.progress == 1.0


def test_an_empty_recording_is_left_out_and_never_kept_as_the_fastest(tmp_path):
    # Pressing a mode button while a replay stood at its flag saved recordings with no frames (#122)
    real = save(tmp_path, frames=50)
    empty = save(tmp_path, frames=0)
    assert [r["id"] for r in replay.listing(tmp_path)] == [real]
    assert (tmp_path / f"{empty}.json").exists()  # left on disk, just not listed


def test_the_screen_saves_no_recording_when_nothing_was_played():
    from types import SimpleNamespace

    from mario.game import Game

    g = Game.__new__(Game)
    g._players_used = {"replay"}  # only a replay played
    g.recorder = replay.Recorder()
    called = []
    replay_save, replay.save = replay.save, lambda **kw: called.append(kw) or "x"
    try:
        g._record_flag(SimpleNamespace(level="1-1", x=3161))
    finally:
        replay.save = replay_save
    assert called == []
