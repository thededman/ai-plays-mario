"""Who is holding the controller.

A player turns the game (its state and the frame on screen) into the set of NES buttons held
this frame. There are three: the trained network, a random stand-in used until the network
has had its first lesson, and the human (the owner's Xbox controller or keyboard, sent from the
viewer).
"""

from __future__ import annotations

import random
import threading

import numpy as np

from .preprocess import ACTIONS, DANGER_EACH, FRAME_SKIP, HELD_SIZE, DangerSense, FrameStack, HeldTracker, senses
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

    def reset(self, frame: np.ndarray) -> None:
        pass

    def act(self, state: MarioState | None, frame: np.ndarray | None = None, ram=None) -> frozenset[str]:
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

    def reset(self, frame: np.ndarray) -> None:
        pass

    def act(self, state: MarioState | None, frame: np.ndarray | None = None, ram=None) -> frozenset[str]:
        with self._lock:
            return self._held


class PolicyPlayer:
    """The trained network, playing the way it trains: it looks at the last 4 pictures and
    picks a move every 4 frames. It samples its moves, so its occasional tries show."""

    name = "network"

    def __init__(self):
        import torch

        from .agent import ActorCritic

        self._torch = torch
        self.model = ActorCritic().eval()
        self.ready = False  # no weights until training has run once (or a checkpoint loads)
        self.generation = 0
        self.stack = FrameStack()
        self.held = HeldTracker()
        self.danger = DangerSense()  # (#93)
        self._lock = threading.Lock()
        self._frame_count = 0
        self._held: frozenset[str] = frozenset()
        self.last_action = 0
        # For the viewer's look inside (netview): the inputs of the latest decision, its number,
        # and the look last made (one per decision, however many viewers ask)
        self.decisions = 0
        self._last_inputs: tuple[np.ndarray, np.ndarray, int] | None = None
        self._insight: tuple[int, dict] | None = None
        self._insight_lock = threading.Lock()

    def set_weights(self, state_dict: dict, generation: int = 0) -> None:
        with self._lock:
            self.model.load_state_dict(state_dict)
            self.ready = True
            self.generation = generation

    def reset(self, frame: np.ndarray) -> None:
        self.stack.reset(frame)
        self.held.reset()
        self.danger.reset()
        self._frame_count = 0
        self._held = frozenset()

    def act(self, state: MarioState | None, frame: np.ndarray | None = None, ram=None) -> frozenset[str]:
        if frame is None:
            return self._held
        if self._frame_count % FRAME_SKIP == 0:
            if self._frame_count:
                self.held.after(self.last_action)  # the move just finished its 4 frames
            frames = self.stack.push(frame)
            if ram is not None:
                self.danger.after(ram)
            features = senses(self.held, self.danger)
            torch = self._torch
            with self._lock, torch.no_grad():
                logits, _ = self.model(torch.as_tensor(frames).unsqueeze(0), torch.as_tensor(features).unsqueeze(0))
                action = int(torch.distributions.Categorical(logits=logits).sample())
            self.last_action = action
            self._last_inputs = (frames, features, action)
            self.decisions += 1
            self._held = ACTIONS[action]
        self._frame_count += 1
        return self._held


    def insight(self) -> dict | None:
        """A look inside the network at its latest decision (see netview), made once per decision."""
        from . import netview

        with self._insight_lock:
            n, inputs = self.decisions, self._last_inputs
            if inputs is None or not self.ready:
                return None
            if self._insight and self._insight[0] == n:
                return self._insight[1]
            with self._lock:
                view = netview.inspect(self.model, *inputs)
            view["generation"] = self.generation
            view["danger"] = int(inputs[1][HELD_SIZE::DANGER_EACH].sum())  # enemies it senses (#93)
            self._insight = (n, view)
            return view


class ReplayPlayer:
    """Plays a recording back: the same buttons on the same frames, then a few idle seconds
    so the flag slide and the walk to the castle show."""

    name = "replay"

    def __init__(self, rec: dict, tail: int = 360):
        from .replay import expand

        self.rec = rec
        self.total = rec["frame_count"] + tail
        self.played = 0
        self._held = expand(rec["frames"])

    @property
    def done(self) -> bool:
        return self.played >= self.total

    @property
    def progress(self) -> float:
        return min(1.0, self.played / self.total)

    def reset(self, frame: np.ndarray) -> None:
        pass

    def act(self, state: MarioState | None, frame: np.ndarray | None = None, ram=None) -> frozenset[str]:
        self.played += 1
        return next(self._held, frozenset())
