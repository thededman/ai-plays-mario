import base64
import io
import time

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from mario import netview
from mario.agent import ActorCritic
from mario.game import Game
from mario.players import PolicyPlayer
from mario.preprocess import ACTIONS, SENSES_SIZE
from mario.server import create_app
from mario.train import Trainer


def inputs(seed=0):
    rng = np.random.default_rng(seed)
    frames = rng.integers(0, 255, (4, 84, 84), dtype=np.uint8)
    held = np.zeros(SENSES_SIZE, dtype=np.float32)
    held[3] = 1
    return frames, held


def test_a_look_inside_has_every_layer():
    frames, held = inputs()
    v = netview.inspect(ActorCritic().eval(), frames, held, action=4)
    assert v["type"] == "net" and v["available"] and v["action"] == 4
    assert len(v["probs"]) == len(ACTIONS) == len(v["moves"]) and abs(sum(v["probs"]) - 1) < 1e-3
    assert v["moves"][4] == "▶+B+A" and v["moves"][0] == "·" and v["moves"][10] == "▼"
    assert Image.open(io.BytesIO(base64.b64decode(v["seen"]))).size == (4 * 84, 84)
    assert len(base64.b64decode(v["heat"]["data"])) == netview.HEAT**2
    assert [m["size"] for m in v["maps"]] == [20, 9, 7]
    for m in v["maps"]:
        assert len(m["ids"]) == netview.SHOW_MAPS
        assert len(base64.b64decode(m["data"])) == netview.SHOW_MAPS * m["size"] ** 2
    assert len(v["nodes"]["ids"]) == netview.SHOW_NODES
    links = v["links"]
    assert np.shape(links["c1_c2"]) == (8, 8) and np.shape(links["c2_c3"]) == (8, 8)
    assert np.shape(links["c3_nodes"]) == (16, 8) and np.shape(links["nodes_moves"]) == (16, 13)


def test_nodes_shown_are_the_ones_that_pushed_hardest():
    frames, held = inputs(1)
    model = ActorCritic().eval()
    v = netview.inspect(model, frames, held, action=2)
    pushes = [abs(row[2]) for row in v["links"]["nodes_moves"]]
    assert pushes == sorted(pushes, reverse=True)


def test_a_look_is_quick_and_leaves_the_weights_alone():
    frames, held = inputs()
    model = ActorCritic().eval()
    netview.inspect(model, frames, held, 1)  # warm up
    t0 = time.perf_counter()
    for _ in range(5):
        netview.inspect(model, frames, held, 1)
    assert (time.perf_counter() - t0) / 5 < 0.05  # well under a decision's 67 ms
    assert all(p.grad is None for p in model.parameters())


def test_the_policy_looks_once_per_decision():
    p = PolicyPlayer()
    p.set_weights(ActorCritic().state_dict(), generation=5)
    frame = np.zeros((224, 240, 3), dtype=np.uint8)
    p.reset(frame)
    assert p.insight() is None  # no decision yet
    p.act(None, frame)
    first = p.insight()
    assert first["generation"] == 5 and p.insight() is first  # cached until the next decision
    for _ in range(4):
        p.act(None, frame)
    assert p.insight() is not first


def test_viewers_get_a_look_only_when_they_ask(tmp_path):
    game = Game()  # no trained network: it says why
    client = TestClient(create_app(game, Trainer(run_dir=tmp_path / "Level1-1"), start=False))
    with client.websocket_connect("/ws/live") as ws:
        assert ws.receive_json()["type"] == "status"
        ws.send_json({"type": "net", "on": True})
        msgs = [ws.receive_json() for _ in range(3)]
    net = next(m for m in msgs if m["type"] == "net")
    assert net == {"type": "net", "available": False, "why": "NO TRAINED NETWORK YET"}
