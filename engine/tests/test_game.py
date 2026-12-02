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


def _game_at_1_1():
    import numpy as np

    g = Game()
    g.cartridge = romcheck.RomStatus(True, "", romcheck.COMBO)
    g._new_episode(frame=np.zeros((224, 240, 3), "uint8"))
    g.state = st(100)
    assert g._track() is None
    return g


def test_ai_carries_on_into_the_next_level(monkeypatch):
    monkeypatch.setattr(game_mod.replay, "save", lambda **kw: "rid")
    monkeypatch.setattr(game_mod.replay, "prune", lambda *a, **kw: 0)
    g = _game_at_1_1()
    g.state = st(3160, flag=True)
    assert g._track() is None
    g.state = st(40, level=(1, 2))  # the next level: no restart, the screen goes on
    assert g._track() is None
    assert g._start_level == "1-2"
    g.state = MarioState(1, 2, 300, 0, 2, 0, 300, 0, 0, True, False, False)  # dies in 1-2
    assert g._track() == "death"  # outside a run the AI starts over; in a run it costs a life


def test_off_route_level_asks_for_a_start_point(tmp_path, monkeypatch):
    monkeypatch.setattr(romcheck, "game_dir", lambda cart: tmp_path)
    g = _game_at_1_1()
    g.state = st(40, level=(1, 3))  # no Level1-3.state there
    g._track()
    assert g._capture_pending == "1-3"


def test_screen_prune_keeps_the_owners_runs(tmp_path):
    from mario import replay

    def save(player, frames):
        r = replay.Recorder()
        for _ in range(frames):
            r.add({"RIGHT"})
        return replay.save(cartridge="X", state="Level1-1", recorder=r, level="1-1", distance=1, reason="flag",
                           source="screen", player=player, generation=1, replays_dir=tmp_path)

    mine = [save("human", 500 + i) for i in range(3)]
    for i in range(30):
        save("network", 100 + i)
    removed = replay.prune("Level1-1", tmp_path, source="screen")
    left = {r["id"] for r in replay.listing(tmp_path)}
    assert removed > 0 and set(mine) <= left


def test_a_warp_on_screen_is_not_recorded(monkeypatch):
    saved = []
    monkeypatch.setattr(game_mod.replay, "save", lambda **kw: saved.append(kw) or "rid")
    monkeypatch.setattr(game_mod.replay, "prune", lambda *a, **kw: 0)
    g = _game_at_1_1()
    g._start_level = "1-2"
    g.state = st(3000, level=(1, 2))
    g._track()
    g.state = st(40, level=(2, 1))  # down the world-2 pipe in 1-2's warp zone
    g._track()
    assert saved == []  # no warps (#68): a warp isn't a run for the Hall of Fame


def test_sound_is_kept_at_1x_and_handed_out_in_order():
    import numpy as np

    class Em:
        def __init__(self):
            self.n = 0

        def get_audio(self):
            self.n += 1
            return np.full((534, 2), self.n, np.int16)

        def get_audio_rate(self):
            return 32040.5

    class E:
        em = Em()

    g = Game()
    env = E()
    for _ in range(3):
        g._keep_audio(env)
    assert g.audio_rate == 32040.5 and g.audio_seq == 3
    seq, pcm = g.audio_since(1)  # chunks 2 and 3
    assert seq == 3 and len(pcm) == 2 * 534 * 2
    assert np.frombuffer(pcm, "<i2")[0] == 2
    assert g.audio_since(3) == (3, b"")
    g.speed = 4
    g._keep_audio(env)  # sped up: no sound kept
    assert g.audio_seq == 3


def test_a_levels_ending_is_never_stuck():
    from mario.game import STUCK_FRAMES

    g = _game_at_1_1()
    g.state = st(3160, flag=True)
    g._track()
    for _ in range(STUCK_FRAMES + 120):  # 12 s at the castle: the count-down and fireworks
        g.state = st(3266)
        assert g._track() is None
    g.state = st(40, level=(1, 2))
    assert g._track() is None and g._start_level == "1-2"


def test_stuck_still_counts_before_the_flag():
    from mario.game import STUCK_FRAMES

    g = _game_at_1_1()
    out = [g._track() for _ in range(STUCK_FRAMES + 1) if not setattr(g, "state", st(100))]
    assert out[-2] == "stuck" and out.count("stuck") == 1  # then time for the life it costs


def test_pad_changes_are_logged_for_the_viewer():
    g = Game()
    g.state = st(40)
    for held in ({"RIGHT"}, {"RIGHT"}, {"RIGHT", "B", "A"}, {"A", "B", "RIGHT"}, set()):
        g._note_input(frozenset(held), "network")
    v = g.input_snapshot()
    assert v["type"] == "input" and v["player"] == "network" and v["frame"] == 5
    assert [e["frame"] for e in v["log"]] == [1, 3, 5]  # changes only
    assert v["log"][1]["held"] == ["RIGHT", "B", "A"]  # the viewer's order
    assert v["held"] == [] and g.input_seq == 3


def test_pad_log_keeps_the_latest_changes():
    g = Game()
    for i in range(game_mod.INPUT_LOG + 5):
        g._note_input(frozenset({"A"} if i % 2 else set()), "human")
    log = g.input_snapshot()["log"]
    assert len(log) == game_mod.INPUT_LOG and log[-1]["frame"] == game_mod.INPUT_LOG + 5


def test_pad_frames_count_from_each_attempt():
    g = Game()
    g.cartridge = romcheck.RomStatus(True, "", romcheck.COMBO)
    g._note_input(frozenset({"RIGHT"}), "network")
    g._new_episode(frame=__import__("numpy").zeros((224, 240, 3), "uint8"))
    assert g.input_snapshot()["log"] == [] and g.frame_no == 0
    g._note_input(frozenset({"RIGHT"}), "network")  # held across the restart: still logged as the first change
    assert [e["frame"] for e in g.input_snapshot()["log"]] == [1]


def test_a_lost_life_plays_out_before_stuck_counts_again():
    from mario.game import STUCK_FRAMES

    g = _game_at_1_1()
    g.state = st(700)
    g._track()
    g.state = MarioState(1, 1, 700, 0, 2, 0, 300, 0, 0, True, False, False)  # dies at x 700
    assert g._track() == "death"
    out = []
    for _ in range(STUCK_FRAMES):  # the death and "WORLD 1-1" (Mario still reads x 700)
        g.state = MarioState(1, 1, 700, 0, 1, 0, 300, 0, 0, False, False, False)
        out.append(g._track())
    for x in range(40, 140):  # back at the start: new ground from x 40 counts, though it's behind 700
        g.state = st(x)
        out.append(g._track())
    assert "stuck" not in out and g._attempt_best == 139


def test_a_new_level_counts_its_ground_once_it_is_running():
    from mario.game import STUCK_FRAMES

    g = _game_at_1_1()
    g._level_done = True
    g._live = False  # 1-1's ending: the level number turns 1-2 while x still reads 1-1's
    for _ in range(300):
        g.state = st(3266, level=(1, 2))
        assert g._track() is None
    g._live = True
    out = []
    for i in range(STUCK_FRAMES):
        g.state = st(40 + i // 4, level=(1, 2))
        out.append(g._track())
    assert "stuck" not in out and g._attempt_best == 40 + (STUCK_FRAMES - 1) // 4


def test_lives_setting_and_a_runs_last_try():
    from mario import screenrun

    g = Game()
    g.runbook = screenrun.RunBook(__import__("pathlib").Path(__import__("tempfile").mkdtemp()) / "r.json")
    g.state = st(500)
    run = g.runbook.new_run()
    run.go()
    out = [g._run_frame(run, "death", False) for _ in range(screenrun.STUCK_DEATHS)]
    assert out[-1] == "stuck" and out.count("stuck") == 1
    g.set_lives(True)
    assert g.runbook.lives_on and g._reset_requested and g.snapshot()["lives_on"] is True


def test_a_bonus_room_is_not_being_stuck():
    from mario.game import STUCK_FRAMES

    g = _game_at_1_1()

    def at(x, area):
        return MarioState(1, 1, x, 0, 2, 0, 300, 0, 0, False, False, False, area_ptr=area)

    for x in range(100, 900, 4):  # the main map
        g.state = at(x, 0x25)
        g._track()
    out = []
    for i in range(STUCK_FRAMES + 60):  # a coin room: x starts again at 40
        g.state = at(40 + i // 6, 0xC0)
        out.append(g._track())
    assert "stuck" not in out
    g.state = at(2600, 0x25)  # out of the exit pipe, far ahead: new ground
    assert g._track() is None and g._attempt_best == 2600


def test_a_run_keeps_going_where_training_hasnt_reached():
    # #126: it used to end there (CLEARED ALL IT HAS LEARNED, #84); now it tries the level until it
    # dies, as a person would
    from mario import screenrun

    g = Game()
    g.runbook = screenrun.RunBook(__import__("pathlib").Path(__import__("tempfile").mkdtemp()) / "r.json")
    g.focus = lambda: ("1-3", ["1-1", "1-2", "1-3"])
    run = g.runbook.new_run()
    run.go()
    run.level = "1-3"
    g.state = st(3000, level=(1, 3))
    assert g._run_frame(run, None, False) is None
    g.state = st(40, level=(1, 4))  # through 1-3's axe... into 1-4, which training hasn't unlocked
    assert g._run_frame(run, None, False) is None and run.level == "1-4"
    assert run.splits[-1]["level"] == "1-3"  # 1-3 counts as cleared
    old = screenrun.ScreenRun(number=1)
    old.finish("edge", None)  # a best run from before still reads as it did
    assert old.view(None)["end_text"] == "CLEARED ALL IT HAS LEARNED"
