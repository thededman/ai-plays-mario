"""What the network sees, and the buttons it can press.

The same code is used by the training workers and by the showcase game, so the network
sees exactly the same picture in both.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from PIL import Image

from .ram import PAGE, X_ON_PAGE, mario_y, read_enemies

SIZE = 84  # the network sees an 84x84 grayscale picture
STACK = 4  # ...the last 4 of them, so it can tell which way things move
FRAME_SKIP = 4  # one decision every 4 frames (15 a second)

# Button combinations the network chooses from. The first seven are the original set (and stay
# in this order, so a network trained on them keeps its meaning); the rest let it back up,
# jump back over or off things, duck into pipes and climb vines; the last throws a fireball
# (B on its own: with the fire flower, each new press of B throws one, #78).
ACTIONS: tuple[frozenset[str], ...] = (
    frozenset(),
    frozenset({"RIGHT"}),
    frozenset({"RIGHT", "A"}),
    frozenset({"RIGHT", "B"}),
    frozenset({"RIGHT", "A", "B"}),
    frozenset({"A"}),
    frozenset({"LEFT"}),
    frozenset({"LEFT", "A"}),
    frozenset({"LEFT", "B"}),
    frozenset({"LEFT", "A", "B"}),
    frozenset({"DOWN"}),
    frozenset({"UP"}),
    frozenset({"B"}),
)
ACTION_NAMES = (
    "NOOP", "RIGHT", "JUMP RIGHT", "RUN RIGHT", "RUN JUMP RIGHT", "JUMP", "LEFT",
    "JUMP LEFT", "RUN LEFT", "RUN JUMP LEFT", "DOWN", "UP", "FIREBALL",
)
V2_ACTIONS = 7  # how many moves the v2 network had (the first seven above)
V3_ACTIONS = 12  # ...and the v3 one


def to_small_gray(frame: np.ndarray) -> np.ndarray:
    """RGB game frame -> 84x84 uint8 grayscale."""
    img = Image.fromarray(frame).convert("L").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


class FrameStack:
    def __init__(self, n: int = STACK):
        self.frames: deque[np.ndarray] = deque(maxlen=n)
        self.n = n

    def reset(self, frame: np.ndarray) -> np.ndarray:
        small = to_small_gray(frame)
        for _ in range(self.n):
            self.frames.append(small)
        return self.array()

    def push(self, frame: np.ndarray) -> np.ndarray:
        self.frames.append(to_small_gray(frame))
        return self.array()

    def array(self) -> np.ndarray:
        return np.stack(self.frames, axis=0)  # (4, 84, 84) uint8


def button_array(held: frozenset[str], buttons) -> np.ndarray:
    """Buttons held -> the emulator's button array (in its core's order)."""
    return np.array([1 if b in held else 0 for b in buttons], dtype=np.int8)


# What the network knows about its own hands: which move it made last (one-hot) and how long
# it has been holding A. A jump goes higher the longer A is held, and a new jump needs A let
# go first; pictures alone can't tell "still holding" from "pressed again".
A_HOLD_MAX = 32  # frames; a full-height jump holds A about this long
HELD_SIZE = len(ACTIONS) + 1


class HeldTracker:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.prev_action = 0
        self.a_frames = 0

    def after(self, action: int, frames: int = FRAME_SKIP) -> None:
        """Note the move just made, held for `frames` frames."""
        self.a_frames = self.a_frames + frames if "A" in ACTIONS[action] else 0
        self.prev_action = int(action)

    def features(self) -> np.ndarray:
        v = np.zeros(HELD_SIZE, dtype=np.float32)
        v[self.prev_action] = 1.0
        v[-1] = min(self.a_frames, A_HOLD_MAX) / A_HOLD_MAX
        return v


# What it senses of danger (#93): the nearest enemies, read from the game's memory. In the
# pictures a Cheep-cheep is a few grey pixels on a grey-blue sea, the size of the coral; the game
# knows exactly where each one is. For each of the DANGER_NEAREST nearest (nearest first): in
# play (1/0), how far right and down of Mario it is (pixels / DANGER_FAR), and how it moved since
# the last decision (pixels / DANGER_FAST), all clipped to -1..1.
DANGER_NEAREST = 4
DANGER_EACH = 5
DANGER_SIZE = DANGER_NEAREST * DANGER_EACH
DANGER_FAR = 128.0
DANGER_FAST = 16.0
SENSES_SIZE = HELD_SIZE + DANGER_SIZE  # the hands, then the danger


class DangerSense:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._last: dict[tuple[int, int], tuple[int, int]] = {}  # (slot, kind) -> where it was
        self._now = np.zeros(DANGER_SIZE, dtype=np.float32)
        self.count = 0

    def after(self, ram) -> None:
        """Read the enemies now (once a decision)."""
        mx, my = int(ram[PAGE]) * 256 + int(ram[X_ON_PAGE]), mario_y(ram)
        enemies = read_enemies(ram)
        enemies.sort(key=lambda e: (e.x - mx) ** 2 + (e.y - my) ** 2)
        v = np.zeros(DANGER_SIZE, dtype=np.float32)
        seen = {}
        for e in enemies:
            seen[(e.slot, e.kind)] = (e.x, e.y)
        for n, e in enumerate(enemies[:DANGER_NEAREST]):
            px, py = self._last.get((e.slot, e.kind), (e.x, e.y))
            v[n * DANGER_EACH : (n + 1) * DANGER_EACH] = (
                1.0,
                np.clip((e.x - mx) / DANGER_FAR, -1, 1),
                np.clip((e.y - my) / DANGER_FAR, -1, 1),
                np.clip((e.x - px) / DANGER_FAST, -1, 1),
                np.clip((e.y - py) / DANGER_FAST, -1, 1),
            )
        self._last = seen
        self._now = v
        self.count = min(len(enemies), DANGER_NEAREST)

    def features(self) -> np.ndarray:
        return self._now.copy()


def senses(hands: HeldTracker, danger: DangerSense) -> np.ndarray:
    """Everything it gets besides the pictures: its hands, then the danger."""
    return np.concatenate([hands.features(), danger.features()])
