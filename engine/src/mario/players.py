"""Who is holding the controller.

A player turns the current game state into the set of NES buttons held this frame.
Milestone 1 has two: a random stand-in for the AI (training arrives in v0.2) and the human
(David's Xbox controller or keyboard, sent from the viewer).
"""

from __future__ import annotations

import random
import threading

from .ram import MarioState

NES_BUTTONS = ("A", "B", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT")


def clean(buttons) -> frozenset[str]:
    """Keep only real NES buttons; opposite directions cancel out as on a real pad."""
    held = {b for b in buttons if b in NES_BUTTONS}
    if {"LEFT", "RIGHT"} <= held:
        held -= {"LEFT", "RIGHT"}
    if {"UP", "DOWN"} <= held:
        held -= {"UP", "DOWN"}
    return frozenset(held)


class RandomPlayer:
    """Runs right and jumps at random. A stand-in so WATCH mode has something to show."""

    name = "random"

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)
        self.jump_frames = 0
        self.cooldown = 0

    def act(self, state: MarioState | None) -> frozenset[str]:
        held = {"RIGHT", "B"}
        if self.jump_frames > 0:
            self.jump_frames -= 1
            held.add("A")
        elif self.cooldown > 0:
            self.cooldown -= 1
        elif self.rng.random() < 0.08:
            self.jump_frames = self.rng.randint(6, 30)  # short hop to full jump
            self.cooldown = self.rng.randint(2, 10)  # A must be let go before the next jump
        if self.rng.random() < 0.03:
            held = {"LEFT"}
        return frozenset(held)


class HumanPlayer:
    """Holds whatever the viewer last sent from the gamepad or keyboard."""

    name = "human"

    def __init__(self):
        self._lock = threading.Lock()
        self._held: frozenset[str] = frozenset()

    def set_buttons(self, buttons) -> None:
        with self._lock:
            self._held = clean(buttons)

    def act(self, state: MarioState | None) -> frozenset[str]:
        with self._lock:
            return self._held
