"""QWEN PLAYS (#119): the local model plays turn by turn, and the game waits for it."""

import time
from types import SimpleNamespace

import numpy as np
import pytest

from mario import ram as R
from mario.llm_player import HOLDS, LLMPlayer, check, facts
from mario.preprocess import ACTION_NAMES, ACTIONS


def fake_ram(x=300, enemies=()):
    r = np.zeros(0x800, dtype=np.uint8)
    r[R.OPER_TASK], r[R.PLAYER_STATE] = 3, 0x08  # in play
    r[R.PAGE], r[R.X_ON_PAGE] = x // 256, x % 256
    r[R.Y_VIEWPORT], r[R.Y_ON_SCREEN] = 1, 176
    for i, (ex, ey) in enumerate(enemies):
        r[R.ENEMY_FLAG + i], r[R.ENEMY_ID + i] = 1, 0x06  # a Goomba
        r[R.ENEMY_PAGE + i], r[R.ENEMY_X + i] = ex // 256, ex % 256
        r[R.ENEMY_Y_HIGH + i], r[R.ENEMY_Y + i] = 1, ey
    return r


class FakeClient:
    def __init__(self, answers, delay=0.0, images_ok=True):
        self.answers = list(answers)
        self.delay = delay
        self.images_ok = images_ok
        self.asked = []

    def ask(self, system, text, images, schema, timeout=300):
        self.asked.append((system, text, images))
        time.sleep(self.delay)
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a


def player(client):
    p = LLMPlayer(lambda: (client, SimpleNamespace(model="qwen-test")), book="BOOK")
    p.start()
    frame = np.zeros((224, 240, 3), dtype=np.uint8)
    p.reset(frame)
    return p, frame


def wait_answer(p, frame, ram, limit=2.0):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if p.ready_to_act(frame, ram):
            return True
        time.sleep(0.005)
    return False


def test_an_answer_becomes_the_move_held_for_its_frames():
    p, frame = player(FakeClient([{"thought": "Jump the Goomba.", "move": "JUMP RIGHT", "frames": 24}], delay=0.1))
    ram = fake_ram()
    assert p.ready_to_act(frame, ram) is False and p.thinking  # it asks; the game waits
    assert wait_answer(p, frame, ram)
    held = [p.act(None, frame, ram) for _ in range(24)]
    assert all(h == ACTIONS[ACTION_NAMES.index("JUMP RIGHT")] for h in held)
    assert p.thought == "Jump the Goomba." and p.moves == 1 and p.view()["model"] == "qwen-test"
    assert p.ready_to_act(frame, ram) is False  # move played out: it asks again


def test_a_second_jump_lets_go_of_a_first():
    jump = {"thought": "Up.", "move": "JUMP", "frames": 6}
    p, frame = player(FakeClient([jump, jump]))
    ram = fake_ram()
    p.ready_to_act(frame, ram)
    assert wait_answer(p, frame, ram)
    first = [p.act(None, frame, ram) for _ in range(6)]
    assert "A" in first[0] and "A" in first[-1]
    p.ready_to_act(frame, ram)
    assert wait_answer(p, frame, ram)
    second = [p.act(None, frame, ram) for _ in range(6)]
    assert "A" not in second[0] and "A" in second[1]  # released for a frame, so the jump starts again


def test_while_mario_isnt_in_play_it_doesnt_ask():
    client = FakeClient([])
    p, frame = player(client)
    ram = fake_ram()
    ram[R.PLAYER_STATE] = 0x0B  # dying
    assert p.ready_to_act(frame, ram) and p.act(None, frame, ram) == frozenset()
    assert client.asked == []


def test_a_bad_answer_is_reported_and_it_asks_again_later():
    p, frame = player(FakeClient([{"thought": "x", "move": "FLY", "frames": 6}]))
    ram = fake_ram()
    p.ready_to_act(frame, ram)
    time.sleep(0.1)
    assert p.ready_to_act(frame, ram) is False
    assert p.error.startswith("NO ANSWER") and not p.thinking


def test_a_model_that_cant_see_stops_for_good():
    p, frame = player(FakeClient([{"thought": "?", "move": "RIGHT", "frames": 6}], images_ok=False))
    ram = fake_ram()
    p.ready_to_act(frame, ram)
    time.sleep(0.1)
    assert p.ready_to_act(frame, ram) is False and "VISION MODEL" in p.error


def test_no_model_set_says_so():
    p = LLMPlayer(lambda: (None, SimpleNamespace(model="")), book="")
    p.start()
    assert "COACH SETUP" in p.error and p.ready_to_act(np.zeros((2, 2, 3), np.uint8), fake_ram()) is False


def test_an_answer_about_an_old_screen_is_thrown_away():
    p, frame = player(FakeClient([{"thought": "late", "move": "RIGHT", "frames": 48}], delay=0.1))
    ram = fake_ram()
    p.ready_to_act(frame, ram)
    p.reset(frame)  # a new run started while it thought
    time.sleep(0.2)
    assert p.ready_to_act(frame, ram) is False and p.moves == 0


def test_the_model_is_told_where_the_enemies_are():
    text = facts(fake_ram(x=300, enemies=[(360, 176), (200, 120)]), [{"move": "RIGHT", "frames": 12}])
    assert "x 300" in text and "60 px ahead, level with Mario" in text and "100 px behind, 56 px above" in text
    assert "RIGHT for 12 frames" in text and "RUN JUMP RIGHT" in text
    assert "No enemies near Mario." in facts(fake_ram(), [])


def test_answers_are_made_safe():
    assert check({"thought": "  a\n b ", "move": "run right", "frames": 30}) == {"thought": "a b", "move": "RUN RIGHT", "frames": 24}
    assert check({"thought": "x", "move": "RIGHT", "frames": "many"})["frames"] == 12
    assert set(HOLDS) == {6, 12, 24, 48}
    with pytest.raises(ValueError):
        check({"move": "FLY"})


def test_qwens_best_run_is_kept_apart_from_the_networks(tmp_path):
    from mario.screenrun import RunBook

    book = RunBook(tmp_path / "runs.json")
    run = book.new_run(who="qwen")
    run.go()
    s = run.finish("game_over", book.best_for(run.mode))
    book.finished(s, run.new_best)
    assert run.mode == "qwen" and book.best_for("qwen")["number"] == run.number
    assert book.best_for("endless") is None and book.new_run().mode == "endless"
