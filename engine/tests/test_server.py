from fastapi.testclient import TestClient

from mario.game import Game
from mario.server import create_app, handle


def test_status_without_cartridge():
    game = Game()
    client = TestClient(create_app(game, start=False))
    body = client.get("/api/status").json()
    assert body["type"] == "status"
    assert body["mode"] == "watch"
    assert body["cartridge"]["ok"] is False


def test_controls():
    game = Game()
    handle(game, {"type": "mode", "mode": "takeover"})
    handle(game, {"type": "buttons", "buttons": ["RIGHT", "A"]})
    assert game.player.name == "human"
    assert game.human.act(None) == frozenset({"RIGHT", "A"})
    handle(game, {"type": "speed", "value": 4})
    assert game.speed == 4
    handle(game, {"type": "speed", "value": 3})  # not offered: ignored
    assert game.speed == 4
    handle(game, {"type": "mode", "mode": "watch"})
    assert game.player.name == "random"
    assert game.human.act(None) == frozenset()  # pad let go when David hands back


def test_live_socket_sends_status():
    game = Game()
    client = TestClient(create_app(game, start=False))
    with client.websocket_connect("/ws/live") as ws:
        msg = ws.receive_json()
        assert msg["type"] == "status"
        ws.send_json({"type": "mode", "mode": "takeover"})
        ws.receive_json()  # give the server a turn to read it
    assert game.mode == "takeover"
