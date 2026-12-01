"""After the owner trains it, the AI tries what he showed it, 5 times, on screen (#72).

His words: "then need it to try what I did after training so it knows what to do next few
times". When the owner finishes a TRAIN session (Teach mode), the lesson he just played is studied
first (made into examples, then copied by training), while the screen holds on where his lesson
began. Then the screen goes back there and the AI tries it 5 times. A try is MADE IT when the
AI gets as far as the owner did (or on into the next level, if he finished it), and FELL when it
dies, gets stuck, or runs out of time. Then the screen goes back to WATCH.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

FPS = 60
TRIES = 5
CHECK_IN_BELOW = 3  # fewer made than this: it checks in again for the same spot (#76)
MIN_DISTANCE = 48  # a lesson shorter than this (in pixels) has nothing to try
STUDY_WAIT = 120.0  # longest the screen waits for the lesson to be studied (seconds)
BETWEEN_SECONDS = 1.6  # MADE IT / FELL, before the next try
DONE_SECONDS = 6.0  # the summary, before WATCH
SAYS = {"made": "MADE IT!", "fell": "FELL", "stuck": "STUCK", "time": "TOO SLOW"}


@dataclass
class LessonTries:
    lesson: str  # the lesson's id
    level: str
    state: bytes  # the emulator where the owner's lesson began
    start_x: int
    goal_x: int | None  # how far the owner got; None: he finished the level, so on into the next
    seconds: float  # how long the owner's lesson was
    saved_at: float = field(default_factory=lambda: time.time())
    phase: str = "studying"  # studying, trying, between, done
    phase_at: float = field(default_factory=lambda: time.monotonic())
    stage: str = "building"  # the lesson: building (examples), studying (training), ready, unstudied
    results: list[str] = field(default_factory=list)
    frames: int = 0  # into this try
    x: int = 0  # farthest this try

    @classmethod
    def from_lesson(cls, lesson: dict) -> "LessonTries | None":
        """`lesson`: what the screen kept of a lesson it saved (see Game._end_lesson). None when
        there is nothing to try (too short)."""
        goal = None if lesson["end"] == "level" else lesson["max_x"]
        if goal is not None and goal - lesson["start_x"] < MIN_DISTANCE:
            return None
        return cls(lesson["id"], lesson["level"], lesson["state"], lesson["start_x"], goal, lesson["seconds"])

    @property
    def limit(self) -> int:
        """Frames a try may take: three times the owner's time, and at least 20 seconds."""
        return int(max(20.0, self.seconds * 3) * FPS)

    def waited(self) -> float:
        return time.monotonic() - self.phase_at

    def set_phase(self, phase: str) -> None:
        self.phase, self.phase_at = phase, time.monotonic()

    def start_try(self) -> None:
        self.frames, self.x = 0, 0
        self.set_phase("trying")

    def judge(self, level: str, x: int, live: bool, on_flag: bool, outcome: str | None, over: bool) -> str | None:
        """One frame of a try: its result once it has one."""
        self.frames += 1
        if level == self.level and live:
            self.x = max(self.x, x)
        if outcome == "death" or over:
            return "fell"
        if outcome == "stuck":
            return "stuck"
        if level != self.level or (self.goal_x is None and on_flag):
            return "made"  # on into the next level: past anything on this one
        if self.goal_x is not None and self.x >= self.goal_x:
            return "made"
        if self.frames >= self.limit:
            return "time"
        return None

    def done_try(self, result: str) -> None:
        self.results.append(result)
        self.set_phase("between")

    @property
    def finished(self) -> bool:
        return len(self.results) >= TRIES

    @property
    def made(self) -> int:
        return self.results.count("made")

    def view(self) -> dict:
        return {
            "lesson": self.lesson,
            "level": self.level,
            "start_x": self.start_x,
            "goal_x": self.goal_x,
            "phase": self.phase,
            "stage": self.stage,
            "try": min(len(self.results) + (1 if self.phase == "trying" else 0), TRIES) or 1,
            "tries": TRIES,
            "results": self.results,
            "last": SAYS.get(self.results[-1]) if self.results else None,
            "made": self.made,
            "x": self.x,
        }
