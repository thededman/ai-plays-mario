"""The coach: a local model (Qwen 3.6 in Ollama, as the owner runs it, or another local server: see
llm.py, #96) watches training and helps it along.

Every few minutes while training runs (or when the owner presses ASK COACH), the coach gets:
- training's numbers: each route level's clear rate, best and average distance, how recent
  runs ended (deaths, stuck, flags, warps), the hard spots and how often each is passed, the
  lessons the owner has taught, and the current training settings;
- screenshots from the live screen, taken just before the AI's recent deaths.

It answers in JSON (the server checks the shape where it can): a short note for the player in plain words, what is
going wrong where, and up to three actions. Actions only change training within the limits
below; anything else is refused. Notes, actions and refusals are shown in the viewer and kept
in runs/coach.jsonl.

If its server isn't running, the coach says so and training goes on without it. With no coach
set up, the AI learns on its own.
"""

from __future__ import annotations

import base64
import json
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

from . import llm
from .store import RUNS_DIR
from .train import EXPLORATION_LIMITS

OLLAMA = llm.OLLAMA_URL
MODEL = llm.DEFAULT_MODEL
INTERVAL = 300  # seconds between reviews while training runs
MAX_ACTIONS = 3
MAX_SHOTS = 3  # screenshots per review
NOTES_FILE = "coach.jsonl"

# What the coach may change, and how far. Rewards may also move at most 2x either way per review.
LIMITS = {
    "practice_share": (0.2, 0.7),  # share of attempts started before a hard spot
    "exploration": EXPLORATION_LIMITS,  # how much training tries other moves (entropy bonus); 0.05 made it forget (#86)
    "frontier_share": (0.4, 0.85),  # share of attempts on the level being learnt
}
REWARD_LIMITS = {
    "powerup": (0.0, 60.0),
    "hurt": (0.0, 25.0),
    "score": (0.0, 0.03),
    "stuck": (5.0, 30.0),
    "time_penalty": (0.02, 0.3),
    "death": (10.0, 40.0),
    "time_bonus": (0.05, 0.5),
}
ACTION_TYPES = ("practice_spot", "practice_share", "exploration", "frontier_share", "reward", "ask_lesson", "none")

SCHEMA = {
    "type": "object",
    "properties": {
        "note": {"type": "string"},
        "problems": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "level": {"type": "string"},
                    "x": {"type": "integer"},
                    "what": {"type": "string"},
                },
                "required": ["level", "x", "what"],
            },
        },
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": list(ACTION_TYPES)},
                    "level": {"type": "string"},
                    "x": {"type": "integer"},
                    "name": {"type": "string"},
                    "value": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["type", "reason"],
            },
        },
    },
    "required": ["note", "problems", "actions"],
}

# What the game's instruction booklet teaches, in our own words (the owner's wish, Nov 29 2026: "Let
# it learn as we did as children"). Facts about how the game plays, not the booklet's text.
GAME_BOOK = """How Super Mario Bros. plays (from the instruction book):
- 8 worlds of 4 levels; the 4th level of each world is a castle with Bowser (or a fake) at the end, crossed by reaching the axe. Other levels end at a flagpole: the higher Mario grabs it, the more points. Each level has a clock; running out of time loses a life. Halfway through a level, a lost life restarts from the middle.
- A jumps. Holding A longer jumps higher; Mario can steer left and right in mid-air. B runs (and throws fireballs once Mario has the fire flower); a running jump goes farther and higher. Down crouches (only as big Mario) and goes down pipes that can be entered. In water, each press of A swims up; sinking too far near the bottom pulls Mario under.
- A mushroom makes Mario big (Super Mario): a hit then only shrinks him instead of killing, with a moment of safety after. A fire flower gives fireballs. A star makes him invincible for a while. A green 1-up mushroom or 100 coins gives an extra life. Many blocks hide coins or power-ups, and some are invisible until hit from below.
- Touching an enemy from the side or below kills small Mario; landing on top of most enemies beats them. Underwater, any touch hurts. (The network senses the nearest enemies' places and motion directly, not only in the picture: when it dies to one, the fix is timing or keeping its distance, not seeing it.) Pits, lava, fire bars and the clock are deadly too.
- Enemies: Goomba (stomp it). Koopa Troopa (stomp it and it hides in its shell; a kicked shell knocks out other enemies but can bounce back and hurt). Paratroopas (stomp to clip their wings). Buzzy Beetle (stomp it; fireballs don't hurt it). Hammer Brothers (throw hammers; stomp or fireball). Lakitu (rides a cloud, throws Spinies). Spiny and its eggs (can't be stomped). Piranha Plants (pop out of pipes; can't be stomped; they stay down while Mario stands next to the pipe). Cheep-cheeps (fish; can't be stomped in water, can be when they fly). Bullet Bill (can be stomped). Blooper (squid in water; can't be stomped). Podoboo (lava fireballs in castles). Bowser (breathes fire; cross him or use the axe behind him).
- Springboards: jump on one and press A at the bottom of its bounce for a very high jump.
- Pipes: standing on top of a pipe that can be entered and pressing Down takes Mario down it; a \
pipe lying on its side at the end of an underground stretch is entered by walking into it. Many \
levels have a pipe down to a hidden room of coins, whose exit pipe comes back out further along \
the level: a shortcut. (Warp zone pipes are different: they lead to other worlds and are not \
used here.) Vines grow from some blocks when hit; pressing Up climbs them, often to a coin area \
in the sky. With the fire flower, each press of B throws a fireball.
- The network can press: nothing, Right, Right+A, Right+B, Right+A+B, A, Left, Left+A, Left+B, \
Left+A+B, Down, Up, and B alone (a fireball). It gets a small bonus for going down a pipe into \
a hidden room and is paid for the ground a pipe shortcut skips."""

SYSTEM = """You coach a small neural network that is teaching itself Super Mario Bros. by trial \
and error (reinforcement learning), the way children learned it: from the instruction book and \
by playing. The player's goal for it is a speedrun of the whole game, every level in order, with NO \
warps: 1-1, 1-2, 1-3, 1-4, 2-1 ... 8-4. Each level is learned from its own start; the next \
level unlocks once it clears the newest one in 60% of runs.

How it is scored: new ground to the right pays, every moment costs a little (so faster is \
better), getting stuck (no new ground for 10 seconds) costs, dying costs more, a mushroom or \
flower pays, getting hit costs. Finishing a level (flagpole, or a castle's axe) pays, plus a \
time bonus for the clock left on it, like the game's own score. Taking a warp zone pipe or vine \
ends the run with nothing: never suggest warps. "stuck" ends a run without a death. "loop" ends \
a run where a maze castle sent Mario back (see below).

""" + GAME_BOOK + """

What the book doesn't say: three castles are mazes, 4-4, 7-4 and 8-4. On the wrong path the \
castle quietly repeats itself: Mario is sent about 4 screens back and runs the same halls again, \
and the run ends there as "loop". In 4-4 and 7-4 the way through is being on the right path, \
the upper or the lower one, at certain points; in 8-4 it is going down the right pipes. A place \
where runs end in "loop" is a wrong turn, not a hard jump: say so, and a lesson from the player \
showing the way through helps there most.

You will get its numbers and screenshots taken just before recent deaths on the live screen. \
The numbers cover thousands of runs; the screenshots show only a few, so judge mainly by the \
numbers (the hard spots, how runs end, the clear rates, the fastest times) and use the \
pictures to see what is there; name enemies and dangers the way the instruction book does. \
Say "x" positions as given; x grows to the right; most levels end between x 2,500 and 3,500 \
(a few are longer). Write for the player, who owns it and is not a programmer: plain words, no \
jargon, 2 to 4 short sentences, saying what it is getting wrong, where, and what you are doing \
about it. Be concrete; never invent numbers. Then choose at most 3 actions, only if they will \
help; use "none" otherwise. Prefer "practice_spot" for a place it keeps failing, "exploration" \
up when it is stuck in one habit and down when it is doing well, and "ask_lesson" when a human \
showing it once would help (a hidden block, a tricky jump, a water stretch, a castle's maze). \
Never ask for a lesson that takes a warp. Only change rewards with a good reason, and only a \
little. Give every action a short reason. For "ask_lesson" the reason is shown to the player on the \
game screen as the network checking in with him, so write it in its voice, first person, one \
or two short sentences: what keeps happening and what he could show it, e.g. 'Hey, I \
need help: I keep falling into the second gap here. Could you show me the running jump?'"""


@dataclass
class Check:
    ok: bool
    action: dict
    result: str  # what happened, in plain words


def validate(action: dict, current: dict, unlocked: list[str], hard: dict[str, int] | None = None,
             problems: list[dict] | None = None) -> Check:
    """Is this action allowed? `current` holds the settings now: practice_share, exploration,
    frontier_share, and rewards (a dict). When a practice spot or lesson request leaves out its
    level or place, it is filled in from the review's own `problems` first (#90: a note about
    2-1 x 1536 became a request for 2-2 x 1232), then the level being learned and `hard`, each
    level's worst death spot (#76: 8 of 15 reviews had a request thrown away for that)."""
    t = action.get("type")
    if t not in ACTION_TYPES:
        return Check(False, action, f"unknown action {t!r}")
    if t == "none":
        return Check(True, action, "nothing to change")
    if t in LIMITS:
        lo, hi = LIMITS[t]
        v = action.get("value")
        if not isinstance(v, (int, float)) or not lo <= v <= hi:
            return Check(False, action, f"{t} must be between {lo} and {hi} (asked {v})")
        now = current.get(t)
        if t == "exploration" and now and not (now / 1.5 - 1e-9 <= v <= now * 1.5 + 1e-9):
            # big jumps unsettle what it has learned (#86: 0.02 -> 0.05 in one review)
            return Check(False, action, f"exploration may change at most 1.5x at a time ({now} -> {v})")
        return Check(True, action, f"{t} {now} -> {round(v, 4)}")
    if t == "reward":
        name, v = action.get("name"), action.get("value")
        if name not in REWARD_LIMITS:
            return Check(False, action, f"reward {name!r} can't be changed")
        lo, hi = REWARD_LIMITS[name]
        now = current.get("rewards", {}).get(name)
        if not isinstance(v, (int, float)) or not lo <= v <= hi:
            return Check(False, action, f"reward {name} must be between {lo} and {hi} (asked {v})")
        if now and not (now / 2 - 1e-9 <= v <= now * 2 + 1e-9):
            return Check(False, action, f"reward {name} may change at most 2x at a time ({now} -> {v})")
        return Check(True, action, f"reward {name} {now} -> {v}")
    if t in ("practice_spot", "ask_lesson"):
        level, x = action.get("level"), action.get("x")
        named = [pr for pr in (problems or []) if isinstance(pr, dict) and pr.get("level") in unlocked]
        if level is None and named:
            level = named[0]["level"]  # left out: the problem the review is about
        if level is None and unlocked:
            level = unlocked[-1]  # ...or the level being learned
        if not isinstance(x, int) or not 160 <= x <= 6000:
            for pr in named:
                if pr["level"] == level and isinstance(pr.get("x"), int) and 160 <= pr["x"] <= 6000:
                    x = pr["x"]  # the place the review named on that level
                    break
        if level not in unlocked:
            return Check(False, action, f"level {level!r} isn't being trained")
        if not isinstance(x, int) or not 160 <= x <= 6000:
            if not (hard or {}).get(level):
                return Check(False, action, f"x must be a place in the level (asked {x})")
            x = int(hard[level])  # left out or off the level: where it dies most
        action = {**action, "level": level, "x": x}
        if t == "ask_lesson":
            return Check(True, action, f"asks you for a lesson at {level} x {x}")
        return Check(True, action, f"practises {level} x {x}")
    return Check(False, action, "not allowed")


def worst_spots(death_x: dict, bucket: int = 32) -> dict[str, int]:
    """Each level's worst place: the middle of the 32-px stretch where most attempts ended."""
    out = {}
    for level, xs in death_x.items():
        if xs:
            b, _ = Counter(int(x) // bucket for x in xs).most_common(1)[0]
            out[level] = b * bucket + bucket // 2
    return out


def nearest_shot(death_shots, level: str, x: int, within: int = 600) -> bytes | None:
    """The picture from just before the recent death on `level` nearest to x, if one is close."""
    near = [s for s in death_shots if s["level"] == level and abs(s["x"] - x) <= within]
    return min(near, key=lambda s: abs(s["x"] - x))["png"] if near else None


def facts(training: dict, shots: list[dict], lessons: list[dict], current: dict) -> str:
    """Training's numbers, as text for the coach."""
    lines = [
        f"Generation {training.get('generation')}. Level being learnt: {training.get('frontier')}. "
        f"Levels unlocked: {', '.join(training.get('unlocked', []))}.",
        "Per level (full runs from the level's start; clear = finished the normal way, into the next level):",
    ]
    for lv, st in training.get("levels", {}).items():
        lines.append(
            f"- {lv}: {st.get('attempts')} runs, clears {st.get('clear_rate')}% of the last 100, "
            f"best x {st.get('best')}, average x {st.get('avg')}, "
            f"fastest clear {st.get('best_time') if st.get('best_time') else 'none yet'}"
            f"{' s' if st.get('best_time') else ''}, warp pipes taken (worth nothing) {st.get('warps', 0)}"
        )
    for lv, ends in (training.get("recent_ends") or {}).items():
        lines.append(f"- {lv}, how the last runs ended: " + ", ".join(f"{k} {v}" for k, v in ends.items()))
    for lv, pr in (training.get("practice") or {}).items():
        spots = "; ".join(
            f"x {sp['x']} ({sp['deaths']} deaths or stuck, passed {sp['pass_rate']}% in practice)" for sp in pr.get("spots", [])
        )
        lines.append(f"Hard spots in {lv} (where runs die or get stuck most): {spots}")
    if lessons:
        lines.append(
            "Lessons the player taught: "
            + "; ".join(f"{r['level']} from x {r['start_x']} ({r['seconds']} s)" for r in lessons[-8:])
        )
    ls = training.get("lessons") or {}
    if ls.get("copies") is not None:
        lines.append(f"It picks the same move as the player in {ls['copies']}% of lesson moments.")
    lines.append(
        f"Settings now: practice_share {current['practice_share']}, exploration {current['exploration']}, "
        f"frontier_share {current['frontier_share']}, rewards "
        + ", ".join(f"{k} {v}" for k, v in current["rewards"].items())
    )
    lines.append(
        "Limits: practice_share 0.2-0.7, exploration 0.005-0.03 (at most 1.5x a review), frontier_share 0.4-0.85, rewards: "
        + ", ".join(f"{k} {lo}-{hi}" for k, (lo, hi) in REWARD_LIMITS.items())
        + " (and at most 2x up or down at a time)."
    )
    if shots:
        lines.append(
            "Screenshots, in order, each taken about a third of a second before a death on the live screen: "
            + "; ".join(f"{s['level']} at x {s['x']} ({'fell in a pit' if s['how'] == 'pit' else 'hit'})" for s in shots)
        )
    return "\n".join(lines)


def trained_shots(death_shots, unlocked: list[str], n: int = MAX_SHOTS) -> list[dict]:
    """The latest screenshots from levels training is working on. The live screen follows the
    AI wherever it goes, off the route too (after 1-2's normal exit, into 1-3), and pictures
    from there misled the coach ("it is trying to advance before being ready")."""
    return [s for s in death_shots if s["level"] in unlocked][-n:]


class Ollama:
    def __init__(self, url: str = OLLAMA, model: str = MODEL, api_key: str = ""):
        self.url, self.model, self.api_key = url, model, api_key  # Ollama itself takes no key; a proxy in front can
        self.last_tokens: dict | None = None  # the last answer's tokens: {"in": prompt, "out": answer}
        self.images_ok = True  # False once the model has refused the screenshots

    def available(self) -> tuple[bool, str]:
        found = llm.probe("ollama", self.url, timeout=3, api_key=self.api_key)
        if found and found.get("needs_key"):
            return False, f"{self.url} asks for an API key (add it in COACH SETUP)."
        names = found["models"] if found else None
        if names is None:
            return False, "Ollama isn't running (start the Ollama app, or pick another server in COACH SETUP)."
        if self.model not in names:
            return False, f"Ollama doesn't have {self.model} (ollama pull {self.model}, or pick another in COACH SETUP)."
        return True, ""

    def ask(self, system: str, text: str, images: list[bytes], schema: dict, timeout: float = 300) -> dict:
        body = {
            "model": self.model,
            "stream": False,
            "think": False,
            "format": schema,
            "keep_alive": "15m",
            "options": {"temperature": 0.3},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": text, "images": [base64.b64encode(i).decode() for i in images]},
            ],
        }
        if not self.images_ok:
            body["messages"][1].pop("images")
        try:
            reply = self._chat(body, timeout)
        except urllib.error.HTTPError:
            if not body["messages"][1].pop("images", None):
                raise
            reply = self._chat(body, timeout)  # a model that can't read pictures: the numbers alone (#96)
            self.images_ok = False
        self.last_tokens = {"in": reply.get("prompt_eval_count", 0), "out": reply.get("eval_count", 0)}
        return json.loads(reply["message"]["content"])

    def _chat(self, body: dict, timeout: float) -> dict:
        req = urllib.request.Request(
            f"{self.url}/api/chat", data=json.dumps(body).encode(), headers=llm.headers(self.api_key, json_body=True)
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)


def make_client(s: llm.CoachSettings):
    """The client for these settings (None: no coach)."""
    if not s.on:
        return None
    if s.kind == "openai":
        return llm.OpenAICompatible(s.url, s.model, s.api_key)
    return Ollama(s.url, s.model, s.api_key)


class Coach:
    """Runs reviews in its own thread; the trainer applies accepted actions between generations."""

    def __init__(self, trainer, game, client: Ollama | None = None, interval: float = INTERVAL, notes_path: Path | None = None):
        self.trainer, self.game = trainer, game
        self.settings = llm.load_settings()  # where its model runs (#96)
        self.client = client if client is not None else make_client(self.settings)
        self.interval = interval
        self.notes_path = notes_path or RUNS_DIR / NOTES_FILE
        self.status = "waiting"  # waiting, thinking, offline, error, off (no coach set up)
        self.message = ""
        self.notes: deque[dict] = deque(self._load_notes(), maxlen=20)
        # The AI's check-ins ("Hey, I need help"): id, at, level, x, reason, png (the screen just
        # before a death near there), and whether the owner put it away or trained it there
        self.lesson_requests: deque[dict] = deque(maxlen=5)
        self._next_request = 1
        # OVERNIGHT (#90): nobody is there to answer, so its asks are kept for the morning report
        # instead of checking in (119 check-ins went unanswered on the night of Nov 29).
        self.quiet = False
        self.hold = None  # set by the server: () -> True while the same model plays the game (#119)
        self._ask = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last = 0.0

    # --- control ---------------------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="coach", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._ask.set()

    def ask_now(self) -> None:
        self._ask.set()

    def snapshot(self) -> dict:
        return {
            "status": self.status,
            "message": self.message,
            "model": self.client.model if self.client else "",
            "setup": {"on": self.settings.on and self.client is not None, "kind": self.settings.kind,
                      "url": self.settings.url, "model": self.settings.model,
                      "has_key": bool(self.settings.api_key)},  # the key itself never leaves the engine
            "last_at": self._last or None,
            "next_in": max(0, round(self._last + self.interval - time.time())) if self._last else None,
            "notes": list(self.notes)[-6:],
            # a check-in stays up for half an hour, or until the owner answers it or puts it away
            "lesson_requests": [
                {k: v for k, v in r.items() if k not in ("png", "state")} | {"picture": r.get("png") is not None}
                for r in self.lesson_requests
                if time.time() - r["at"] < 1800 and not r.get("closed")
            ],
        }

    def check_in(self, level: str, x: int, reason: str, png: bytes | None = None, state: bytes | None = None) -> dict:
        """The AI asks the owner for help ("Hey, I need help"): from the coach's review, or from the
        screen when its tries after a lesson mostly failed (with the exact place, `state`)."""
        req = {"id": self._next_request, "at": time.time(), "level": level, "x": int(x), "reason": reason,
               "png": png or nearest_shot(self.game.death_shots, level, x), "state": state}
        self._next_request += 1
        self.lesson_requests.append(req)
        return req

    def dismiss(self, rid) -> dict | None:
        """The owner answered a check-in (TRAIN ME HERE) or put it away (LATER)."""
        for r in self.lesson_requests:
            if r["id"] == rid:
                r["closed"] = True
                return r
        return None

    def answered(self, level: str | None) -> None:
        """The owner saved a lesson on `level`: check-ins there are answered."""
        for r in self.lesson_requests:
            if r["level"] == level:
                r["closed"] = True

    def picture(self, rid) -> bytes | None:
        for r in self.lesson_requests:
            if r["id"] == rid:
                return r.get("png")
        return None

    # --- the loop --------------------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            asked = self._ask.wait(timeout=15)
            self._ask.clear()
            if self._stop.is_set():
                return
            due = time.time() - self._last >= self.interval
            training = self.trainer.progress.status == "training"
            if self.hold is not None and self.hold() and not asked:
                continue  # QWEN PLAYS: the model is busy playing (#119); reviews wait
            if asked or (training and due):
                self.review(asked=asked)

    def configure(self, settings: llm.CoachSettings) -> llm.CoachSettings:
        """New settings from COACH SETUP: saved, and the next review uses them (#96)."""
        self.settings = llm.save_settings(settings)
        self.client = make_client(self.settings)
        self.status = "waiting" if self.client else "off"
        self.message = "" if self.client else "No coach: the AI learns on its own."
        return self.settings

    def review(self, asked: bool = False) -> dict | None:
        if self.client is None:
            self.status, self.message = "off", "No coach: the AI learns on its own. COACH SETUP adds one."
            self._last = time.time()
            return None
        ok, why = self.client.available()
        if not ok:
            self.status, self.message = "offline", why
            self._last = time.time()
            return None
        self.status, self.message = "thinking", "Looking at training..."
        try:
            from . import lessons

            training = self.trainer.snapshot()
            current = self.trainer.coach_settings()
            shots = trained_shots(self.game.death_shots, training.get("unlocked", []))
            text = facts(training, shots, lessons.listing(), current)
            t0 = time.time()
            answer = self.client.ask(SYSTEM, text, [s["png"] for s in shots], SCHEMA)
            seconds = round(time.time() - t0, 1)
        except (OSError, ValueError, KeyError, urllib.error.URLError) as e:
            self.status, self.message = "error", f"The coach couldn't answer: {e}"
            self._last = time.time()
            return None
        hard = worst_spots(training.get("death_x") or {})
        problems = answer.get("problems") or []
        checks = [validate(a, current, training.get("unlocked", []), hard, problems)
                  for a in answer.get("actions", [])[:MAX_ACTIONS]]
        for c in checks:
            if c.ok and c.action.get("type") == "ask_lesson" and not self.quiet:
                self.check_in(c.action["level"], c.action["x"], c.action.get("reason", ""))
        self.trainer.queue_coach([c.action for c in checks if c.ok and c.action.get("type") not in ("none", "ask_lesson")])
        note = {
            "at": time.time(),
            "generation": training.get("generation"),
            "asked": asked,
            "seconds": seconds,
            "tokens": getattr(self.client, "last_tokens", None),  # free (Qwen runs on this Mac), but counted
            "note": answer.get("note", "").strip(),
            "problems": answer.get("problems", [])[:4],
            "actions": [{"type": c.action.get("type"), "result": c.result, "ok": c.ok,
                         "reason": c.action.get("reason", ""),
                         **({"level": c.action["level"], "x": c.action["x"]}
                            if c.ok and c.action.get("type") in ("ask_lesson", "practice_spot") else {})}
                        for c in checks],
            "shots": [{"level": s["level"], "x": s["x"], "how": s["how"]} for s in shots],
        }
        self.notes.append(note)
        self._save_note(note)
        self.status, self.message = "waiting", ""
        self._last = time.time()
        return note

    def _load_notes(self) -> list[dict]:
        try:
            return [json.loads(line) for line in self.notes_path.read_text().splitlines()[-20:] if line.strip()]
        except OSError:
            return []

    def _save_note(self, note: dict) -> None:
        self.notes_path.parent.mkdir(parents=True, exist_ok=True)
        with self.notes_path.open("a") as f:
            f.write(json.dumps(note) + "\n")
