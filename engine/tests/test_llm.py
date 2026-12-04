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
    monkeypatch.setattr(llm, "probe", lambda kind, url, timeout=2.0, api_key="": (
        {"models": answers[(kind, url)]} if (kind, url) in answers else None))
    found = llm.find_servers()
    assert [(f["name"], f["models"]) for f in found] == [("Ollama", ["qwen3.6:35b-a3b"]), ("LM Studio", ["qwen3-vl-8b", "gemma"])]
    assert not any(f["needs_key"] for f in found)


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


# --- an API key, for servers that ask for one (#139) ---------------------------------------


def test_the_key_is_saved_for_the_owner_only_and_kept_out_of_logs(tmp_path):
    llm.save_settings(llm.CoachSettings(True, "openai", "http://localhost:8000", "m", " sk-secret "))
    p = tmp_path / llm.SETTINGS_FILE
    assert p.stat().st_mode & 0o777 == 0o600
    s = llm.load_settings(env={})
    assert s.api_key == "sk-secret" and "sk-secret" not in repr(s)
    assert llm.load_settings(env={"MARIO_COACH_API_KEY": "sk-env"}).api_key == "sk-env"


def http_error(code):
    return urllib.error.HTTPError("u", code, "no", {}, None)


def test_a_server_that_asks_for_a_key_is_listed_as_needing_one(monkeypatch):
    seen = []

    def get(url, timeout, api_key=""):
        seen.append((url, api_key))
        if url.startswith("http://localhost:8000"):
            if api_key != "sk-right":
                raise http_error(401)
            return {"data": [{"id": "Qwen3.6-35B-A3B-4bit"}]}
        raise OSError("nothing here")

    monkeypatch.setattr(llm, "_get", get)
    found = llm.find_servers()
    assert [(f["name"], f["models"], f["needs_key"]) for f in found] == [("vLLM", [], True)]
    assert all(key == "" for _, key in seen)  # no key saved: none sent
    seen.clear()
    found = llm.find_servers(llm.CoachSettings(True, "openai", "http://localhost:8000", "m", "sk-right"))
    assert found == [{"name": "vLLM", "kind": "openai", "url": "http://localhost:8000",
                      "models": ["Qwen3.6-35B-A3B-4bit"], "needs_key": False}]
    assert {url.split("/v1")[0].split("/api")[0] for url, key in seen if key} == {"http://localhost:8000"}  # only to its own address
    assert llm.list_models("openai", "http://localhost:8000") is None  # wants a key: no models


def test_the_key_goes_with_every_request_as_a_bearer_token(monkeypatch):
    sent = []

    class Answer:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(self.body).encode()

    def urlopen(req, timeout):
        sent.append((req.full_url, req.get_header("Authorization")))
        if req.full_url.endswith("/v1/models"):
            return Answer({"data": [{"id": "m"}]})
        return Answer(reply('{"note": "ok"}'))

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    c = make_client(llm.CoachSettings(True, "openai", "http://localhost:8000", "m", "sk-1"))
    assert c.available() == (True, "")
    assert c.ask("s", "t", [], {"type": "object"}) == {"note": "ok"}
    assert sent == [("http://localhost:8000/v1/models", "Bearer sk-1"),
                    ("http://localhost:8000/v1/chat/completions", "Bearer sk-1")]


def test_a_missing_or_wrong_key_says_so(monkeypatch):
    monkeypatch.setattr(llm, "_get", lambda url, timeout, api_key="": (_ for _ in ()).throw(http_error(401)))
    assert "asks for an API key" in llm.OpenAICompatible("http://localhost:8000", "m").available()[1]
    assert "wants a different API key" in llm.OpenAICompatible("http://localhost:8000", "m", "sk-x").available()[1]
    assert "asks for an API key" in Ollama("http://localhost:11434", "m", "").available()[1]


def test_the_viewer_learns_only_that_a_key_is_saved(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from mario.server import create_app

    monkeypatch.setattr(lessons, "LESSONS_DIR", tmp_path / "lessons")
    monkeypatch.setattr(llm, "find_servers", lambda extra=None, timeout=1.0: [])
    trainer, game = Trainer(run_dir=tmp_path / "L"), Game()
    coach = Coach(trainer, game, notes_path=tmp_path / "n.jsonl")
    client = TestClient(create_app(game, trainer, start=False, coach=coach))
    here = {"on": True, "kind": "openai", "url": "http://localhost:8000", "model": "m"}
    setup = client.post("/api/coach/setup", json=here | {"api_key": "sk-secret"}).json()
    assert setup["has_key"] is True and "sk-secret" not in json.dumps(setup)
    assert "sk-secret" not in client.get("/api/coach/setup").text and "sk-secret" not in client.get("/api/status").text
    client.post("/api/coach/setup", json=here | {"model": "m2"})  # no key sent: the saved one stays
    assert coach.settings.api_key == "sk-secret"
    client.post("/api/coach/setup", json=here | {"url": "http://localhost:1234"})  # another address: not sent there
    assert coach.settings.api_key == ""
    client.post("/api/coach/setup", json=here | {"api_key": "sk-secret"})
    client.post("/api/coach/setup", json=here | {"api_key": ""})  # removed
    assert coach.settings.api_key == "" and client.get("/api/coach/setup").json()["settings"]["has_key"] is False


# --- asking the model not to think out loud first (#141) -----------------------------------


def test_it_asks_the_model_not_to_think_and_drops_that_for_a_server_that_refuses_it(monkeypatch):
    c = llm.OpenAICompatible("http://localhost:8000", "m")
    sent = []

    def send(body, timeout):
        sent.append("chat_template_kwargs" in body)
        if "chat_template_kwargs" in body:
            assert body["chat_template_kwargs"] == {"enable_thinking": False}
            raise refused()
        return reply('{"note": "ok"}')

    monkeypatch.setattr(c, "_send", send)
    assert c.ask("s", "t", [], {"type": "object"}) == {"note": "ok"}
    assert sent == [True, False] and c.no_thinking is False and c.format == "json_schema"
    sent.clear()
    c.ask("s", "t", [], {"type": "object"})
    assert sent == [False]  # remembered: one request from now on


def test_a_refusal_for_another_reason_keeps_asking_not_to_think(monkeypatch):
    c = llm.OpenAICompatible("http://localhost:8000", "m")
    sent = []

    def send(body, timeout):
        rf = (body.get("response_format") or {}).get("type")
        sent.append((rf, "chat_template_kwargs" in body))
        if rf == "json_schema":
            raise refused()  # this server can't enforce a JSON shape, with or without the field
        return reply('{"note": "ok"}')

    monkeypatch.setattr(c, "_send", send)
    assert c.ask("s", "t", [], {"type": "object"}) == {"note": "ok"}
    assert c.no_thinking is True and c.format == "json_object"
    assert sent == [("json_schema", True), ("json_schema", False), ("json_object", True)]
