"""COACH SETUP (#96): the coach's model on Ollama or any OpenAI-compatible local server."""
import json
import urllib.error

import pytest

from mario import lessons, llm
from mario.coach import Coach, Ollama, make_client
from mario.game import Game
from mario.train import Trainer


@pytest.fixture(autouse=True)
def own_runs(tmp_path, monkeypatch):
    """Settings are written to a test folder, never the owner's runs."""
    monkeypatch.setattr(llm, "RUNS_DIR", tmp_path)


def test_with_no_settings_it_is_the_owners_setup():
    s = llm.load_settings(env={})
    assert (s.on, s.kind, s.url, s.model) == (True, "ollama", "http://localhost:11434", "qwen3.6:35b-a3b")
    assert isinstance(make_client(s), Ollama)


def test_settings_are_saved_and_the_environment_wins(tmp_path):
    llm.save_settings(llm.CoachSettings(True, "openai", "http://localhost:1234/v1/", "qwen3-vl-8b"))
    s = llm.load_settings(env={})
    assert (s.kind, s.url, s.model) == ("openai", "http://localhost:1234", "qwen3-vl-8b")  # no /v1, no slash
    assert isinstance(make_client(s), llm.OpenAICompatible)
    s = llm.load_settings(env={"MARIO_COACH_URL": "http://localhost:8080", "MARIO_COACH_MODEL": "m"})
    assert (s.url, s.model) == ("http://localhost:8080", "m")
    with pytest.raises(ValueError):
        llm.CoachSettings(True, "openai", "localhost:1234", "m").clean()


def test_servers_are_found_with_their_models(monkeypatch):
    answers = {("ollama", "http://localhost:11434"): ["qwen3.6:35b-a3b"],
               ("openai", "http://localhost:1234"): ["qwen3-vl-8b", "gemma"]}
    monkeypatch.setattr(llm, "list_models", lambda kind, url, timeout=2.0: answers.get((kind, url)))
    found = llm.find_servers()
    assert [(f["name"], f["models"]) for f in found] == [("Ollama", ["qwen3.6:35b-a3b"]), ("LM Studio", ["qwen3-vl-8b", "gemma"])]


def test_advice_follows_memory():
    assert "qwen3.6:35b-a3b fits" in llm.advice(48)
    assert "qwen3-vl:8b" in llm.advice(16)
    assert "No coach is fine" in llm.advice(8)


def test_json_is_found_inside_a_chatty_answer():
    assert llm.parse_json('<think>hmm</think>Sure! ```json\n{"note": "ok"}\n```') == {"note": "ok"}
    with pytest.raises(ValueError):
        llm.parse_json("no json here")


def reply(content, tokens=(10, 5)):
    return {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": tokens[0], "completion_tokens": tokens[1]}}


def refused():
    return urllib.error.HTTPError("u", 400, "bad request", {}, None)


def test_a_server_without_json_schema_or_pictures_still_answers(monkeypatch):
    c = llm.OpenAICompatible("http://localhost:1234", "m")
    sent = []

    def post(body, timeout):
        sent.append(body)
        rf = (body.get("response_format") or {}).get("type")
        has_pic = isinstance(body["messages"][1]["content"], list)
        if rf == "json_schema" or has_pic:
            raise refused()
        return reply('{"note": "fine"}')

    monkeypatch.setattr(c, "_post", post)
    assert c.ask("sys", "facts", [b"png"], {"type": "object"}) == {"note": "fine"}
    assert c.format == "json_object" and not c.images_ok and c.last_tokens == {"in": 10, "out": 5}
    sent.clear()
    c.ask("sys", "facts", [b"png"], {"type": "object"})
    assert len(sent) == 1  # it remembers what this server takes


def test_an_answer_that_isnt_json_is_asked_once_more(monkeypatch):
    c = llm.OpenAICompatible("http://localhost:1234", "m")
    answers = iter([reply("I think it should jump."), reply('{"note": "jump"}')])
    monkeypatch.setattr(c, "_post", lambda body, timeout: next(answers))
    assert c.ask("sys", "facts", [], {"type": "object"}) == {"note": "jump"}


def test_ollama_without_pictures_drops_the_screenshots(monkeypatch):
    o = Ollama()
    calls = []

    def chat(body, timeout):
        calls.append("images" in body["messages"][1])
        if "images" in body["messages"][1]:
            raise refused()
        return {"message": {"content": json.dumps({"note": "ok"})}, "prompt_eval_count": 1, "eval_count": 1}

    monkeypatch.setattr(o, "_chat", chat)
    assert o.ask("s", "t", [b"png"], {}) == {"note": "ok"} and calls == [True, False] and not o.images_ok


def test_no_coach_is_a_fine_choice(tmp_path, monkeypatch):
    monkeypatch.setattr(lessons, "LESSONS_DIR", tmp_path / "lessons")
    c = Coach(Trainer(run_dir=tmp_path / "L"), Game(), notes_path=tmp_path / "n.jsonl")
    c.configure(llm.CoachSettings(on=False))
    assert c.client is None and c.review() is None and c.status == "off"
    assert c.snapshot()["setup"]["on"] is False
    assert json.loads((tmp_path / llm.SETTINGS_FILE).read_text())["on"] is False
    c.configure(llm.CoachSettings(True, "openai", "http://localhost:1234", "m"))
    assert isinstance(c.client, llm.OpenAICompatible) and c.snapshot()["model"] == "m"
