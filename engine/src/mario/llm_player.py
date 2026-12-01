"""QWEN PLAYS (#119): the local language model takes the controller itself.

Everywhere else the model only coaches, and a small trained network presses the buttons. Here the
model plays, turn by turn: it is shown the screen (now, and a fifth of a second before, so it can
see what moves) and plain facts from the game's memory (where Mario is, the nearest enemies), and
picks one of the network's moves and how long to hold it. The game holds still while it thinks,
so a slow model plays the same game as a fast one; only the watching takes longer.

A model that can't read pictures can't play: it stops and says so.
"""

from __future__ import annotations

import io
import threading
import time
from collections import deque

import numpy as np
from PIL import Image

from . import llm
from .preprocess import ACTION_NAMES, ACTIONS
from .ram import OPER_TASK, PLAYER_STATE, mario_y, read_enemies, read_state

HOLDS = (6, 12, 24, 48)  # frames a move may be held (60 a second): a longer jump goes higher
LOOK_BACK = 12  # frames between the two pictures it is shown
NEAREST = 4  # enemies described
RETRY_SECONDS = 5.0  # after a failed answer, before asking again
TIMEOUT = 120.0  # seconds one answer may take
THOUGHT_MAX = 100  # characters of its thought shown on screen

SYSTEM = """You are playing Super Mario Bros. yourself, one move at a time. The game is paused \
while you decide. Your goal: get Mario to the flagpole at the right end of the level without \
losing a life, then on through the next levels.

Each turn you get two pictures of the screen (the second is the newest; the first is a fifth of a \
second earlier, so you can see which way things move) and some facts read from the game's memory. \
Pick one move and how many frames to hold it (60 frames is one second). Holding a jump longer \
jumps higher: 6 frames is a hop, 48 is the highest jump. RUN moves are faster, and a running jump \
goes farther. Short holds are safer near enemies and pits; long holds cover ground.

""" + "{book}" + """

Answer with JSON: "thought" is one short sentence of at most 12 words, said as you, about what \
you see and why you chose the move (it is shown on screen to people watching, e.g. "Goomba \
ahead, jumping over it."); "move" is one of the moves listed; "frames" is one of 6, 12, 24, 48."""

SCHEMA = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "move": {"type": "string", "enum": list(ACTION_NAMES)},
        "frames": {"type": "integer", "enum": list(HOLDS)},
    },
    "required": ["thought", "move", "frames"],
}


def png(frame: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def in_play(ram) -> bool:
    """Mario is in play: a level is running and he isn't dying or between levels."""
    return int(ram[OPER_TASK]) == 3 and int(ram[PLAYER_STATE]) == 0x08


def facts(ram, last: list[dict]) -> str:
    """What the model is told besides the pictures."""
    st = read_state(ram)
    my = mario_y(ram)
    size = {0: "small", 1: "big", 2: "fire"}.get(st.powerup, "small")
    lines = [
        f"Level {st.level}. Mario is {size}, at x {st.x} (the level runs right to about x 3,000-3,500), "
        f"{'on the ground' if st.on_ground else 'in the air'}. Clock {st.time}. Lives left {st.lives}.",
    ]
    near = sorted(read_enemies(ram), key=lambda e: abs(e.x - st.x) + abs(e.y - my))[:NEAREST]
    if near:
        parts = []
        for e in near:
            dx, dy = e.x - st.x, my - e.y  # dy > 0: the enemy is higher up
            side = f"{abs(dx)} px {'ahead' if dx >= 0 else 'behind'}"
            height = "level with Mario" if abs(dy) < 12 else f"{abs(dy)} px {'above' if dy > 0 else 'below'}"
            parts.append(f"{side}, {height}")
        lines.append("Enemies nearest Mario: " + "; ".join(parts) + ".")
    else:
        lines.append("No enemies near Mario.")
    if last:
        lines.append("Your last moves: " + "; ".join(f"{m['move']} for {m['frames']} frames" for m in last[-3:]) + ".")
    lines.append("Moves: " + ", ".join(ACTION_NAMES) + ".")
    return "\n".join(lines)


class LLMPlayer:
    """Plays turn by turn. The game asks `ready_to_act` before each frame: False while the model
    is thinking (the game holds still), True when there is a move to play out; then `act` gives
    that frame's buttons."""

    name = "qwen"

    def __init__(self, make_client=None, book: str | None = None):
        # () -> (client or None, settings): the model set in COACH SETUP, read when play starts
        self._make_client = make_client
        self.system = SYSTEM.replace("{book}", book) if book is not None else None
        self.client = None
        self.model = ""
        self.thinking = False
        self.thought = ""
        self.move = ""
        self.frames = 0
        self.error = ""
        self.moves = 0
        self.seconds: deque[float] = deque(maxlen=20)  # how long recent answers took
        self._plan: list[frozenset[str]] = []  # the buttons for each frame of the move being played
        self._last_held: frozenset[str] = frozenset()
        self._history: deque[np.ndarray] = deque(maxlen=LOOK_BACK + 1)
        self._last: list[dict] = []
        self._answer: dict | None = None
        self._turn = 0  # bumped by reset, so an answer about an old screen is thrown away
        self._retry_at = 0.0
        self._lock = threading.Lock()

    # --- what the game calls ---------------------------------------------------------------

    def start(self) -> None:
        """QWEN PLAYS was pressed: pick up the model as COACH SETUP has it now."""
        self.error = ""
        self.client, self.model = None, ""
        if self.system is None:
            from .coach import GAME_BOOK  # the game's rules, as the coach knows them

            self.system = SYSTEM.replace("{book}", GAME_BOOK)
        if self._make_client is None:
            return
        client, settings = self._make_client()
        if client is None:
            self.error = "NO MODEL: TURN ONE ON IN COACH SETUP"
            return
        self.client, self.model = client, getattr(settings, "model", "") or ""

    def reset(self, frame: np.ndarray) -> None:
        with self._lock:
            self._turn += 1
            self._answer = None
            self.thinking = False
        self._plan = []
        self._last_held = frozenset()
        self._history.clear()
        if frame is not None:
            self._history.append(frame)

    def ready_to_act(self, frame: np.ndarray, ram) -> bool:
        if self._plan:
            return True
        if not in_play(ram):
            self._plan = [frozenset()]  # dying, between levels: nothing to decide
            return True
        with self._lock:
            answer, self._answer = self._answer, None
            if answer is not None:
                self._adopt(answer)
                return True
            if self.thinking:
                return False
        if self.client is None or (self.error and time.monotonic() < self._retry_at) or self.error.startswith("CAN'T"):
            return False  # no model (or a pause after a failed answer): the game holds still
        self._ask(frame, ram)
        return False

    def act(self, state, frame: np.ndarray | None, ram=None) -> frozenset[str]:
        if frame is not None:
            self._history.append(frame)
        held = self._plan.pop(0) if self._plan else frozenset()
        self._last_held = held
        return held

    def view(self) -> dict:
        s = list(self.seconds)
        return {
            "model": self.model,
            "thinking": self.thinking,
            "thought": self.thought,
            "move": self.move,
            "frames": self.frames,
            "moves": self.moves,
            "seconds": round(sum(s) / len(s), 1) if s else None,
            "error": self.error or None,
        }

    # --- asking the model ------------------------------------------------------------------

    def _ask(self, frame: np.ndarray, ram) -> None:
        now = frame if frame is not None else self._history[-1]
        before = self._history[0] if self._history else now
        images = [png(before), png(now)]
        text = facts(ram, self._last)
        with self._lock:
            self.thinking = True
            turn = self._turn
        threading.Thread(target=self._think, args=(turn, text, images), name="qwen-plays", daemon=True).start()

    def _think(self, turn: int, text: str, images: list[bytes]) -> None:
        t0 = time.monotonic()
        try:
            answer = self.client.ask(self.system, text, images, SCHEMA, timeout=TIMEOUT)
            if getattr(self.client, "images_ok", True) is False:
                self._fail(turn, "CAN'T SEE THE SCREEN: PICK A VISION MODEL IN COACH SETUP", permanent=True)
                return
            answer = check(answer)
        except Exception as e:  # a model or server problem: say so, and ask again in a moment
            self._fail(turn, f"NO ANSWER: {type(e).__name__}")
            return
        with self._lock:
            self.thinking = False
            if turn != self._turn:
                return  # the screen was reset while it thought
            self.seconds.append(time.monotonic() - t0)
            self.error = ""
            self._answer = answer

    def _fail(self, turn: int, message: str, permanent: bool = False) -> None:
        with self._lock:
            self.thinking = False
            if turn == self._turn:
                self.error = message
                self._retry_at = float("inf") if permanent else time.monotonic() + RETRY_SECONDS

    def _adopt(self, answer: dict) -> None:
        move, frames = answer["move"], answer["frames"]
        held = ACTIONS[ACTION_NAMES.index(move)]
        plan = [held] * frames
        if "A" in held and "A" in self._last_held:
            plan = [held - {"A"}] + plan[1:]  # let go of A for a frame, so a new jump starts
        self._plan = plan
        self.thought, self.move, self.frames = answer["thought"], move, frames
        self.moves += 1
        self._last = (self._last + [{"move": move, "frames": frames}])[-3:]


def check(answer: dict) -> dict:
    """The model's answer, made safe: a known move, an allowed hold (the nearest), a short thought."""
    if not isinstance(answer, dict):
        raise ValueError("not an object")
    move = str(answer.get("move", "")).strip().upper()
    if move not in ACTION_NAMES:
        raise ValueError(f"unknown move {move!r}")
    try:
        frames = int(answer.get("frames", 12))
    except (TypeError, ValueError):
        frames = 12
    frames = min(HOLDS, key=lambda h: abs(h - frames))
    thought = " ".join(str(answer.get("thought", "")).split())
    if len(thought) > THOUGHT_MAX:
        thought = thought[: THOUGHT_MAX - 1].rsplit(" ", 1)[0] + "…"  # (a long one is cut at a word)
    return {"thought": thought, "move": move, "frames": frames}


def default_client():
    """The model set in COACH SETUP, for playing (a client of its own, apart from the coach's)."""
    from .coach import make_client

    settings = llm.load_settings()
    return make_client(settings), settings
