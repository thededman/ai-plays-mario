from fastapi.testclient import TestClient

import pytest

from mario.game import Game
from mario.server import create_app, handle
from mario.train import Trainer


@pytest.fixture
def trainer(tmp_path):
    return Trainer(run_dir=tmp_path / "Level1-1")


def test_status_without_cartridge(trainer):
    game = Game()
    client = TestClient(create_app(game, trainer, start=False))
    body = client.get("/api/status").json()
    assert body["type"] == "status"
    assert body["mode"] == "watch"
    assert body["cartridge"]["ok"] is False
    assert body["training"]["generation"] == 0 and body["training"]["running"] is False


def test_controls(trainer):
    game = Game()
    handle(game, trainer, {"type": "mode", "mode": "takeover"})
    handle(game, trainer, {"type": "buttons", "buttons": ["RIGHT", "A"]})
    assert game.player.name == "human"
    assert game.human.act(None) == frozenset({"RIGHT", "A"})
    handle(game, trainer, {"type": "speed", "value": 4})
    assert game.speed == 4
    handle(game, trainer, {"type": "speed", "value": 3})  # not offered: ignored
    assert game.speed == 4
    handle(game, trainer, {"type": "mode", "mode": "watch"})
    assert game.player.name == "random"  # no trained network yet
    handle(game, trainer, {"type": "train", "action": "start"})  # no cartridge checked: refused
    assert trainer.progress.running is False
    assert game.human.act(None) == frozenset()  # pad let go when the owner hands back


def test_live_socket_sends_status(trainer):
    game = Game()
    client = TestClient(create_app(game, trainer, start=False))
    with client.websocket_connect("/ws/live") as ws:
        msg = ws.receive_json()
        assert msg["type"] == "status"  # no pad messages unless the viewer asks (older viewers can't read them)
        ws.send_json({"type": "mode", "mode": "takeover"})
        ws.receive_json()  # give the server a turn to read it
    assert game.mode == "takeover"


def test_live_socket_sends_the_pad_when_it_changes(trainer):
    game = Game()
    game._note_input(frozenset({"RIGHT", "B"}), "network")
    client = TestClient(create_app(game, trainer, start=False))
    with client.websocket_connect("/ws/live") as ws:
        ws.send_json({"type": "pad", "on": True})
        msgs = [ws.receive_json() for _ in range(3)]
    pad = next(m for m in msgs if m["type"] == "input")
    assert pad["held"] == ["RIGHT", "B"] and pad["log"][0]["frame"] == 1


def test_checkpoint_weights_go_to_the_showcase(tmp_path):
    t = Trainer(run_dir=tmp_path / "Level1-1")
    t.progress.generation = 7
    t.save()
    game = Game()
    create_app(game, Trainer(run_dir=tmp_path / "Level1-1"), start=False)
    assert game.policy.ready and game.policy.generation == 7
    assert game.player.name == "network"


def test_training_choice_is_remembered(tmp_path):
    t = Trainer(run_dir=tmp_path / "Level1-1")
    assert t.wanted is False
    t._set_wanted(True)
    assert Trainer(run_dir=tmp_path / "Level1-1").wanted is True
    t.pause()  # The owner pausing is remembered too
    assert t.wanted is False


def test_resume_waits_for_the_cartridge(tmp_path):
    import asyncio

    from mario import romcheck
    from mario.server import resume_training

    t = Trainer(run_dir=tmp_path / "Level1-1")
    started = []
    t.start = lambda remember=True: started.append(remember)
    game = Game()
    assert asyncio.run(resume_training(game, t, wait=0.6)) is False  # no cartridge: nothing
    game.cartridge = romcheck.RomStatus(True, "", romcheck.COMBO)
    assert asyncio.run(resume_training(game, t, wait=0.6)) is True
    assert started == [False]  # started without rewriting the owner's choice


def test_a_lesson_is_built_then_studied_before_the_tries():
    from types import SimpleNamespace

    from mario.server import lesson_stage

    b = SimpleNamespace(status="idle", built_at=100.0)
    waiting = [True]
    t = SimpleNamespace(lessons_waiting=lambda: waiting[0], can_study=lambda: True)
    assert lesson_stage(b, t, saved_at=150.0) == "building"  # its build hasn't run yet
    b.status = "building"
    assert lesson_stage(b, t, 150.0) == "building"
    b.status, b.built_at = "idle", 160.0
    assert lesson_stage(b, t, 150.0) == "studying"
    t.can_study = lambda: False
    assert lesson_stage(b, t, 150.0) == "unstudied"  # LEARN was never started
    waiting[0] = False
    assert lesson_stage(b, t, 150.0) == "ready"
