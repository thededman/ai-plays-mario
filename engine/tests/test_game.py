from mario import game as game_mod
from mario import romcheck
from mario.game import Game
from mario.ram import MarioState


def st(x, level=(1, 1), flag=False):
    return MarioState(level[0], level[1], x, 0, 2, 0, 300, 0, 0, False, False, flag)


def test_flag_on_screen_is_recorded_once_from_the_attempt_start(monkeypatch):
    saved = []
    monkeypatch.setattr(game_mod.replay, "save", lambda **kw: saved.append({**kw, "count": kw["recorder"].count}) or "rid-1")
    g = Game()
    g.cartridge = romcheck.RomStatus(True, "", romcheck.COMBO)
    g._new_episode(frame=__import__("numpy").zeros((224, 240, 3), "uint8"))
    for x in (40, 41, 42):
        g.recorder.add({"RIGHT"})
        g._players_used.add("human")
        g.state = st(x)
        g._track()
    for _ in range(3):  # the flag slide lasts many frames: one recording
        g.recorder.add(set())
        g.state = st(3160, flag=True)
        g._track()
    assert len(saved) == 1 and g.last_recording == "rid-1"
    rec = saved[0]
    assert rec["source"] == "screen" and rec["player"] == "human" and rec["generation"] is None
    assert rec["count"] == 4 and rec["level"] == "1-1"
    assert g.stats.clears == 1


def test_replay_mode_and_back(monkeypatch, tmp_path):
    from mario import replay

    monkeypatch.setattr(replay, "REPLAYS_DIR", tmp_path)
    r = replay.Recorder()
    r.add({"RIGHT"})
    rid = replay.save(cartridge="X", state="Level1-1", recorder=r, level="1-1", distance=1, reason="flag", source="training", player="network", generation=9)
    g = Game()
    g.set_mode("takeover")
    info = g.play_replay(rid)
    assert info["generation"] == 9 and "frames" not in info
    assert g.mode == "replay" and g.player.name == "replay"
    assert g.snapshot()["replay"]["id"] == rid
    g.set_mode("watch")  # any mode button ends the replay
    assert g.mode == "watch" and g.replaying is None
