"""Where the coach's model runs (#96): Ollama, or any local server with an OpenAI-compatible
API (LM Studio, llama.cpp's server, Jan, LocalAI, vLLM).

The choice is kept in runs/coach_settings.json, set from the viewer's COACH SETUP: which kind
of server, its address, the model, an API key if the server asks for one (#139), or no coach at
all. MARIO_COACH_KIND, MARIO_COACH_URL, MARIO_COACH_MODEL and MARIO_COACH_API_KEY override the
file. The key never goes back to the viewer, and it is only sent to the address it was saved for. With neither, it is the owner's setup: Ollama on this
computer with qwen3.6:35b-a3b.

Both clients answer the same two questions the coach asks: is the model there
(`available`), and what does it say (`ask`, a JSON answer in the coach's shape).
"""

from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

from .store import RUNS_DIR

OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen3.6:35b-a3b"
SETTINGS_FILE = "coach_settings.json"
KINDS = ("ollama", "openai")

# Local servers and where they listen by default. (Ollama also speaks the OpenAI API, but its
# own is the better fit: it checks the answer's JSON shape itself.)
KNOWN_SERVERS = (
    {"name": "Ollama", "kind": "ollama", "url": OLLAMA_URL},
    {"name": "LM Studio", "kind": "openai", "url": "http://localhost:1234"},
    {"name": "llama.cpp", "kind": "openai", "url": "http://localhost:8080"},
    {"name": "Jan", "kind": "openai", "url": "http://localhost:1337"},
    {"name": "vLLM", "kind": "openai", "url": "http://localhost:8000"},
)


@dataclass
class CoachSettings:
    on: bool = True  # False: no coach; the AI learns on its own
    kind: str = "ollama"  # "ollama" (its own API) or "openai" (an OpenAI-compatible server)
    url: str = OLLAMA_URL
    model: str = DEFAULT_MODEL
    api_key: str = ""  # for a server that asks for one (oMLX, vLLM --api-key...): sent as a Bearer token

    def clean(self) -> CoachSettings:
        kind = self.kind if self.kind in KINDS else "ollama"
        url = base_url(self.url or OLLAMA_URL)
        if not url.startswith(("http://", "https://")):
            raise ValueError("The address should start with http:// (for example http://localhost:1234).")
        return CoachSettings(bool(self.on), kind, url, (self.model or "").strip(), (self.api_key or "").strip())

    def __repr__(self) -> str:  # the key stays out of logs and error messages
        return f"CoachSettings(on={self.on}, kind={self.kind!r}, url={self.url!r}, model={self.model!r}, api_key={'***' if self.api_key else ''!r})"


def base_url(url: str) -> str:
    """The server's own address: no trailing slash, no /v1 (the client adds the paths)."""
    url = url.strip().rstrip("/")
    return url[: -len("/v1")] if url.endswith("/v1") else url


def settings_path() -> Path:
    return RUNS_DIR / SETTINGS_FILE


def load_settings(path: Path | None = None, env: dict | None = None) -> CoachSettings:
    env = os.environ if env is None else env
    s = CoachSettings()
    try:
        saved = json.loads((path or settings_path()).read_text())
        s = CoachSettings(**{k: saved[k] for k in asdict(s) if k in saved})
    except (OSError, ValueError, TypeError):
        pass
    if env.get("MARIO_COACH_KIND"):
        s.kind = env["MARIO_COACH_KIND"]
    if env.get("MARIO_COACH_URL"):
        s.url = env["MARIO_COACH_URL"]
    if env.get("MARIO_COACH_MODEL"):
        s.model = env["MARIO_COACH_MODEL"]
    if env.get("MARIO_COACH_API_KEY"):
        s.api_key = env["MARIO_COACH_API_KEY"]
    try:
        return s.clean()
    except ValueError:
        return CoachSettings()


def save_settings(s: CoachSettings, path: Path | None = None) -> CoachSettings:
    s = s.clean()
    p = path or settings_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(s), indent=1))
    tmp.chmod(0o600)  # it can hold an API key: readable by the owner's account only
    tmp.replace(p)
    return s


def headers(api_key: str = "", json_body: bool = False) -> dict:
    h = {"Content-Type": "application/json"} if json_body else {}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


# --- finding servers and their models ------------------------------------------------------


def _get(url: str, timeout: float, api_key: str = "") -> dict:
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers(api_key)), timeout=timeout) as r:
        return json.load(r)


NEEDS_KEY = (401, 403)  # the server answered, but wants an API key (or a different one)


def probe(kind: str, url: str, timeout: float = 2.0, api_key: str = "") -> dict | None:
    """What a server says: {"models": [...]}, {"models": [], "needs_key": True} when it asks for
    an API key, or None if nothing answers there."""
    url = base_url(url)
    try:
        if kind == "ollama":
            return {"models": sorted(m["name"] for m in _get(f"{url}/api/tags", timeout, api_key).get("models", []))}
        return {"models": sorted(m["id"] for m in _get(f"{url}/v1/models", timeout, api_key).get("data", []))}
    except urllib.error.HTTPError as e:
        return {"models": [], "needs_key": True} if e.code in NEEDS_KEY else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def list_models(kind: str, url: str, timeout: float = 2.0, api_key: str = "") -> list[str] | None:
    """The models a server has, or None if nothing answers there (or it wants a key)."""
    found = probe(kind, url, timeout, api_key)
    return None if found is None or found.get("needs_key") else found["models"]


def find_servers(extra: CoachSettings | None = None, timeout: float = 1.0) -> list[dict]:
    """The local servers that answer, each with its models. `extra`: the settings in use: their
    address is added if it isn't one of the usual ones, and their API key is sent to that
    address only. A server that asks for a key is listed with `needs_key` and no models."""
    places = [dict(k) for k in KNOWN_SERVERS]
    if extra and not any(p["url"] == extra.url and p["kind"] == extra.kind for p in places):
        places.append({"name": "Your address", "kind": extra.kind, "url": extra.url})
    found = []
    for p in places:
        key = extra.api_key if extra and extra.url == p["url"] else ""
        answer = probe(p["kind"], p["url"], timeout, key)
        if answer is not None:
            found.append(p | {"models": answer["models"], "needs_key": bool(answer.get("needs_key"))})
    return found


def memory_gb() -> float | None:
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError, AttributeError):
        return None


def advice(gb: float | None) -> str:
    """Which model to get, for this computer's memory."""
    if gb is None:
        return f"With 32 GB of memory or more: {DEFAULT_MODEL}. With 16 GB: a smaller model that reads pictures, such as qwen3-vl:8b."
    if gb >= 32:
        return f"This computer has {gb:g} GB: {DEFAULT_MODEL} fits (a 24 GB download). It is what the coach was made with."
    if gb >= 16:
        return f"This computer has {gb:g} GB: pick a smaller model that reads pictures, such as qwen3-vl:8b (about 6 GB). {DEFAULT_MODEL} needs 32 GB."
    return f"This computer has {gb:g} GB: a coach model would crowd out training. No coach is fine; the AI still learns."


# --- the OpenAI-compatible client -----------------------------------------------------------


class OpenAICompatible:
    """A model behind an OpenAI-compatible /v1/chat/completions (LM Studio, llama.cpp, Jan...).

    Servers differ in what they take, so it tries the fullest request first and remembers what
    worked: the JSON shape enforced (json_schema), then any JSON (json_object), then just asked
    for in words; and the screenshots, which a model that can't read pictures refuses.

    It also asks the model not to think out loud first (#141), as the Ollama client does with
    `think: false`: a thinking model such as Qwen 3.6 otherwise writes a page of reasoning before
    each answer, which took a review from 10 s to 47 s on oMLX and left its reasoning as the note."""

    NO_THINKING = {"enable_thinking": False}  # chat_template_kwargs: oMLX, vLLM, llama.cpp's server

    def __init__(self, url: str, model: str, api_key: str = ""):
        self.url, self.model, self.api_key = base_url(url), model, api_key
        self.last_tokens: dict | None = None
        self.images_ok = True
        self.format = "json_schema"  # what this server last took: json_schema, json_object, words
        self.no_thinking = True  # False once the server has refused chat_template_kwargs

    def available(self) -> tuple[bool, str]:
        found = probe("openai", self.url, timeout=3, api_key=self.api_key)
        if found is None:
            return False, f"No server answers at {self.url} (start it, or pick another in COACH SETUP)."
        if found.get("needs_key"):
            return False, (f"{self.url} wants a different API key (check it in COACH SETUP)." if self.api_key
                           else f"{self.url} asks for an API key (add it in COACH SETUP).")
        models = found["models"]
        if not self.model:
            return False, f"Pick a model in COACH SETUP ({self.url} has {len(models)})."
        if self.model not in models:
            return False, f"{self.url} doesn't have {self.model} (load it there, or pick another in COACH SETUP)."
        return True, ""

    def _post(self, body: dict, timeout: float) -> dict:
        """Send one request, asking the model to skip its thinking. A server that refuses the
        request gets it again without that, and isn't asked again if that works."""
        if not self.no_thinking:
            return self._send(body, timeout)
        try:
            return self._send(body | {"chat_template_kwargs": self.NO_THINKING}, timeout)
        except urllib.error.HTTPError as e:
            if e.code not in (400, 422):
                raise
            reply = self._send(body, timeout)  # still refused: it was something else (the caller tries plainer)
            self.no_thinking = False
            return reply

    def _send(self, body: dict, timeout: float) -> dict:
        req = urllib.request.Request(f"{self.url}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers=headers(self.api_key, json_body=True))
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def _body(self, system: str, text: str, images: list[bytes], schema: dict, fmt: str) -> dict:
        if fmt == "words":
            system = f"{system}\n\nAnswer with only a JSON object in this shape, nothing else:\n{json.dumps(schema)}"
        content: list[dict] | str = text
        if images:
            content = [{"type": "text", "text": text}] + [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(i).decode()}}
                for i in images
            ]
        body = {"model": self.model, "temperature": 0.3, "stream": False,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
        if fmt == "json_schema":
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "coach", "schema": schema}}
        elif fmt == "json_object":
            body["response_format"] = {"type": "json_object"}
        return body

    def ask(self, system: str, text: str, images: list[bytes], schema: dict, timeout: float = 300) -> dict:
        formats = ["json_schema", "json_object", "words"]
        formats = formats[formats.index(self.format):]
        last: Exception | None = None
        for fmt in formats:
            for with_images in ([True, False] if images and self.images_ok else [False]):
                try:
                    reply = self._post(self._body(system, text, images if with_images else [], schema, fmt), timeout)
                except urllib.error.HTTPError as e:  # the server didn't take this request: try a plainer one
                    last = e
                    continue
                self.format = fmt
                if images and not with_images:
                    self.images_ok = False  # this model can't read pictures: the numbers alone, from now on
                usage = reply.get("usage") or {}
                self.last_tokens = {"in": usage.get("prompt_tokens", 0), "out": usage.get("completion_tokens", 0)}
                content = reply["choices"][0]["message"]["content"] or ""
                try:
                    return parse_json(content)
                except ValueError:
                    # once more, asked plainly (#96: a server that can't enforce the shape)
                    retry = self._body(system, text, [], schema, "words")
                    retry["messages"] += [{"role": "assistant", "content": content},
                                          {"role": "user", "content": "That wasn't valid JSON. Answer with only the JSON object."}]
                    reply = self._post(retry, timeout)
                    return parse_json(reply["choices"][0]["message"]["content"] or "")
        raise ValueError(f"{self.url} refused every way of asking: {last}")


def parse_json(content: str) -> dict:
    """The JSON object in a model's answer (some wrap it in ``` fences or add words around it)."""
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
    try:
        out = json.loads(content)
    except ValueError:
        m = re.search(r"\{.*\}", content, flags=re.S)
        if not m:
            raise ValueError("The answer had no JSON in it.") from None
        out = json.loads(m.group(0))
    if not isinstance(out, dict):
        raise ValueError("The answer wasn't a JSON object.")
    return out
