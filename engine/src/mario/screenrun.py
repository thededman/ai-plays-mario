"""A run on the screen: the AI plays the game the way a person does (the owner, Nov 29 2026, #70).

Lives (#77, a user's idea that the owner passed on): until the AI masters the game, lives never run
out on screen. Mario still dies and tries the level again, but there is no game over; after
STUCK_DEATHS lives lost on one level the run ends (STUCK AT 1-3) and a new one starts at 1-1.
The LIVES button brings back the game's own 3 lives. Each way keeps its own best run.

Every run starts at 1-1 with the game's 3 lives and goes on level after level until game over
(or the end of 8-4). A death costs a life and the game carries on as it does on the NES:
"WORLD 1-2", Mario's lives, and the level again (from its middle, if he got that far). People
watching see a start card before the run and a results card after it: how far it got, the run
clock, each level's split, and whether it was its best run.

Training is not changed by any of this: it learns level by level from each level's start.
This only decides what the screen's game shows.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .reward import route_next
from .store import RUNS_DIR

FPS = 60
START_SECONDS = 3.0  # the start card: RUN n, 1-1, GO
RESULT_SECONDS = 9.0  # the results card, before the next run
NOTICE_SECONDS = 4.0  # "STUCK": how long the screen says why a life is about to go (#94)
RUNS_FILE = "screen_runs.json"  # how many runs there have been, the best ones, and LIVES
STUCK_DEATHS = 10  # endless lives: this many lost on one level ends the run (STUCK AT)
MODES = ("endless", "lives")  # lives never run out / the game's own 3 lives

ENDS = {
    "game_over": "GAME OVER",
    "won": "THE END: 8-4 BEATEN",
    "warp": "A WARP PIPE (NOT ALLOWED)",
    "stuck": "STUCK AT {level}",
    # into a level training hasn't unlocked: the network has never played it, so the run ends
    # there as a good one instead of standing still until the clock runs out (#84)
    "edge": "CLEARED ALL IT HAS LEARNED",
}


def clock(seconds: float) -> str:
    """Seconds as a speedrun clock: 83.4 -> 1:23.40."""
    return f"{int(seconds // 60)}:{seconds % 60:05.2f}"


@dataclass
class ScreenRun:
    number: int
    lives_on: bool = False  # the game's own 3 lives (else they never run out)
    phase: str = "start"  # start (the start card), playing, over (the results card)
    phase_at: float = field(default_factory=lambda: time.monotonic())
    frames: int = 0  # frames played since GO: the run clock, at the NES's own 60 a second
    level: str = "1-1"
    level_from: int = 0  # the frame this level began on
    splits: list[dict] = field(default_factory=list)  # {"level", "seconds"} for each level finished
    deaths: int = 0
    lives: int = 3  # as the game counts them (its RAM holds one less)
    x: int = 0  # farthest on the level it is on
    end: str | None = None
    new_best: bool = False
    level_deaths: dict = field(default_factory=dict)  # level -> lives lost there this run
    notice: dict | None = None  # why a life is about to go, shown for a few seconds (#94)
    who: str = "network"  # who plays: the network, or the coach's model (QWEN PLAYS, #119)

    # --- what happens in a run ---------------------------------------------------------

    def go(self) -> None:
        self.phase, self.phase_at = "playing", time.monotonic()

    def tick(self, x: int | None, lives_ram: int) -> None:
        """One frame played (x None while Mario isn't in play)."""
        self.frames += 1
        if x is not None:
            self.x = max(self.x, x)
        self.lives = 0 if lives_ram >= 0x80 else lives_ram + 1  # after the last life it wraps round

    @property
    def mode(self) -> str:
        """Which best run this one competes with: Qwen's are kept apart from the network's."""
        if self.who == "qwen":
            return "qwen"
        return "lives" if self.lives_on else "endless"

    def died(self) -> bool:
        """A life lost. True when, with endless lives, it is the level's last try (STUCK AT)."""
        self.deaths += 1
        self.level_deaths[self.level] = self.level_deaths.get(self.level, 0) + 1
        return not self.lives_on and self.level_deaths[self.level] >= STUCK_DEATHS

    def stuck_here(self, level: str, x: int, seconds: float) -> None:
        """No new ground for `seconds`: the screen takes the life (by the game's own TIME UP) and
        says why, so the clock running out from 300 isn't a mystery (#94)."""
        self.notice = {"what": "stuck", "level": level, "x": x, "seconds": round(seconds),
                       "text": f"STUCK: {round(seconds)} S WITHOUT GETTING FARTHER", "at": time.monotonic()}

    def next_level(self, level: str) -> bool:
        """Mario is on a new level. False when it isn't the next one (a warp pipe): the run ends."""
        if level == self.level:
            return True
        ok = level == route_next(self.level)
        if ok:
            self.splits.append({"level": self.level, "seconds": round((self.frames - self.level_from) / FPS, 2)})
            self.level, self.level_from, self.x = level, self.frames, 0
        return ok

    def finish(self, end: str, best: dict | None) -> dict:
        """The run is over: the results card shows. Returns the run's summary."""
        if end == "won" and (not self.splits or self.splits[-1]["level"] != self.level):
            self.splits.append({"level": self.level, "seconds": round((self.frames - self.level_from) / FPS, 2)})
        self.end, self.phase, self.phase_at = end, "over", time.monotonic()
        s = self.summary()
        self.new_best = better(s, best)
        return s

    def phase_done(self) -> bool:
        wait = START_SECONDS if self.phase == "start" else RESULT_SECONDS if self.phase == "over" else None
        return wait is not None and time.monotonic() - self.phase_at >= wait

    # --- what the viewer and the best run need -----------------------------------------------

    @property
    def seconds(self) -> float:
        return round(self.frames / FPS, 2)

    def summary(self) -> dict:
        return {
            "number": self.number,
            "cleared": len(self.splits),
            "level": self.level,
            "x": self.x,
            "seconds": self.seconds,
            "deaths": self.deaths,
            "end": self.end,
            "splits": list(self.splits),
            "mode": self.mode,
            "at": time.time(),
        }

    def view(self, best: dict | None) -> dict:
        left = {"start": START_SECONDS, "over": RESULT_SECONDS}.get(self.phase)
        return {
            "number": self.number,
            "phase": self.phase,
            "phase_left": round(max(0.0, left - (time.monotonic() - self.phase_at)), 1) if left else None,
            "level": self.level,
            "x": self.x,
            "seconds": self.seconds,
            "level_seconds": round((self.frames - self.level_from) / FPS, 2),
            "lives": self.lives,
            "deaths": self.deaths,
            "splits": self.splits,
            "end": self.end,
            "end_text": ENDS[self.end].format(level=self.level) if self.end in ENDS else None,
            "lives_on": self.lives_on,
            "tries_left": None if self.lives_on else STUCK_DEATHS - self.level_deaths.get(self.level, 0),
            "new_best": self.new_best,
            "best": best,
            "notice": self._notice_view(),
            "who": self.who,
        }

    def _notice_view(self) -> dict | None:
        n = self.notice
        if not n or time.monotonic() - n["at"] > NOTICE_SECONDS:
            return None
        return {k: v for k, v in n.items() if k != "at"}


def rank(s: dict) -> tuple:
    """Which run went better: more levels cleared, then fewer lives lost, then farther on the
    last one, then faster."""
    won = s.get("end") == "won"
    return (s["cleared"], won, -s.get("deaths", 0), s["x"] if not won else 0, -s["seconds"])


def better(s: dict, best: dict | None) -> bool:
    return best is None or rank(s) > rank(best)


class RunBook:
    """How many runs there have been and the best one, kept between engine starts."""

    def __init__(self, path: Path | None = None):
        self.path = path or RUNS_DIR / RUNS_FILE
        self.count = 0
        self.bests: dict[str, dict] = {}  # mode -> its best run
        self.lives_on = False  # LIVES: the game's own 3 lives (False: they never run out)
        try:
            d = json.loads(self.path.read_text())
            self.count = int(d.get("count", 0))
            self.bests = d.get("bests") or ({"lives": d["best"]} if d.get("best") else {})  # before #77: 3 lives
            self.lives_on = bool(d.get("lives_on", False))
        except (OSError, ValueError):
            pass

    @property
    def mode(self) -> str:
        return "lives" if self.lives_on else "endless"

    @property
    def best(self) -> dict | None:
        """The best run with the lives as they are set now."""
        return self.bests.get(self.mode)

    def set_lives(self, on: bool) -> None:
        self.lives_on = bool(on)
        self._save()

    def best_for(self, mode: str) -> dict | None:
        return self.bests.get(mode)

    def new_run(self, who: str = "network") -> ScreenRun:
        self.count += 1
        self._save()
        return ScreenRun(number=self.count, lives_on=self.lives_on, who=who)

    def finished(self, summary: dict, new_best: bool) -> None:
        if new_best:
            self.bests[summary.get("mode", "lives")] = summary
        self._save()

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"count": self.count, "bests": self.bests, "lives_on": self.lives_on}, indent=1))
            tmp.replace(self.path)
        except OSError:
            pass  # a run that can't be counted still plays

