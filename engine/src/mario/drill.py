"""The warp drill: learn a hard route from David's lessons by starting at its end.

Trial and error never found 1-2's warp. From a lesson start 15 seconds before the warp, 1,464
attempts in an hour took the easy normal exit and none warped, so the warp's reward was never
seen and never learned. OpenAI solved Montezuma's Revenge from one demonstration the same way
this works (Salimans & Chen 2018; "Backplay", Edwards et al. 2018): start the agent right
before the demonstration's reward, and move the start back once it succeeds from there.

- From every lesson that ends in the route's warp (1-2 to world 4, 4-2 to world 8), save
  points are taken at set times before the warp: 1 s (standing at the pipe), 2 s, 3.5 s, and
  further back, up to the lesson's start. These are the drill's steps.
- A share of attempts on that level start at the current step's save points (one per lesson
  long enough to have it). Some start one step closer, so what was learned there stays.
- Once at least half of the last 20 attempts from the current step take the route's warp,
  the drill moves one step back. The last step is the lessons' starts.

Save points are made when lessons are built (`python -m mario.lessons build`, which needs an
emulator) and kept in runs/drill.json, beside the lessons folder.
"""

from __future__ import annotations

import base64
import json
from collections import deque
from pathlib import Path

from . import replay
from .reward import cleared, route_next, warps_after

STEPS = (1.0, 2.0, 3.5, 5.0, 7.0, 9.5, 12.5, 16.0, 20.0, 25.0, 31.0, 38.0, 46.0, 55.0)  # seconds before the warp
SHARE = 0.25  # share of attempts on the level that start in the drill
CLOSER = 0.3  # of those, the share that start one step closer (keeps what was learned there)
PASS_RATE = 0.5  # warps needed from the current step before moving back
WINDOW = 20  # attempts the pass rate is measured over
DRILL_FILE = "drill.json"


# --- save points (needs an emulator: run as part of `mario.lessons build`) ---------------


def lesson_save_points(rec: dict, state: bytes) -> tuple[str | None, list[dict]]:
    """Play a lesson; if it ends in its level's route warp, return (level, save points at
    the drill's steps before the end). Otherwise (level, [])."""
    import stable_retro as retro

    from . import romcheck
    from .preprocess import button_array
    from .ram import read_state

    romcheck.check()
    env = retro.make(rec["cartridge"], state=retro.State.NONE, inttype=romcheck.inttype(),
                     use_restricted_actions=retro.Actions.ALL, render_mode="rgb_array")
    try:
        env.reset()
        env.em.set_state(state)
        level = read_state(env.get_ram()).level
        held = list(replay.expand(rec["frames"]))
        n = len(held)
        wanted = {n - round(s * 60): s for s in STEPS if n - round(s * 60) >= 0}
        snaps = {}
        for i, h in enumerate(held):
            if i in wanted:
                st = read_state(env.get_ram())
                if st.level == level and not st.dying:
                    snaps[i] = {"before": wanted[i], "x": st.x, "state": env.em.get_state()}
            env.step(button_array(h, env.buttons))
        end = read_state(env.get_ram()).level
        if not (warps_after(level) and end == route_next(level)):
            return level, []
        return level, [snaps[i] for i in sorted(snaps, reverse=True)]  # nearest the warp first
    finally:
        env.close()


def build_save_points(lessons_meta: list[dict], load, path: Path) -> dict:
    """Save points from every lesson that ends in its route warp; written to drill.json."""
    out: dict[str, list[dict]] = {}
    for meta in lessons_meta:
        rec, state = load(meta["id"])
        level, points = lesson_save_points(rec, state)
        for p in points:
            out.setdefault(level, []).append(
                {"lesson": meta["id"], "before": p["before"], "x": p["x"], "state": base64.b64encode(p["state"]).decode()}
            )
    path.write_text(json.dumps(out))
    return {lv: len({p["lesson"] for p in pts}) for lv, pts in out.items()}


def load_save_points(path: Path) -> dict[str, dict[float, list[tuple[int, bytes]]]]:
    """{level: {seconds before the warp: [(x, state), ...]}}"""
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    out: dict[str, dict[float, list]] = {}
    for lv, pts in raw.items():
        for p in pts:
            out.setdefault(lv, {}).setdefault(p["before"], []).append((p["x"], base64.b64decode(p["state"])))
    return out


# --- the trainer's side --------------------------------------------------------------------


class Drill:
    def __init__(self, path: Path, steps_reached: dict[str, int] | None = None):
        self.path = path
        self.points = load_save_points(path)
        self.step = dict(steps_reached or {})  # level -> index into its steps (0 = nearest the warp)
        self.results: dict[str, deque] = {}
        self.tries: dict[str, int] = {}

    def reload(self) -> None:
        self.points = load_save_points(self.path)

    def steps(self, level: str) -> list[float]:
        return sorted(self.points.get(level, {}))

    def active(self, level: str) -> bool:
        return bool(self.points.get(level))

    def current(self, level: str) -> float | None:
        steps = self.steps(level)
        if not steps:
            return None
        return steps[min(self.step.get(level, 0), len(steps) - 1)]

    def for_workers(self, levels: list[str]) -> dict:
        """{level: {"share", "starts": [[before, x, state], ...], "closer": [...]}}"""
        out = {}
        for lv in levels:
            steps = self.steps(lv)
            if not steps:
                continue
            k = min(self.step.get(lv, 0), len(steps) - 1)
            here = [[steps[k], x, s] for x, s in self.points[lv][steps[k]]]
            closer = [[steps[k - 1], x, s] for x, s in self.points[lv][steps[k - 1]]] if k > 0 else []
            out[lv] = {"share": SHARE, "closer_share": CLOSER if closer else 0.0, "starts": here, "closer": closer}
        return out

    def note(self, episode: dict) -> bool:
        """Count a drill attempt. True when the drill moves a step back."""
        before = episode.get("drill")
        level = episode["level"]
        if before is None or before != self.current(level):
            return False  # not a drill attempt, or one from the closer step
        self.tries[level] = self.tries.get(level, 0) + 1
        r = self.results.setdefault(level, deque(maxlen=WINDOW))
        r.append(cleared(episode["reason"]))
        steps = self.steps(level)
        if len(r) >= WINDOW and sum(r) / len(r) >= PASS_RATE and self.step.get(level, 0) < len(steps) - 1:
            self.step[level] = self.step.get(level, 0) + 1
            r.clear()
            return True
        return False

    def snapshot(self) -> dict:
        out = {}
        for lv in self.points:
            r = self.results.get(lv) or []
            steps = self.steps(lv)
            out[lv] = {
                "step": min(self.step.get(lv, 0), len(steps) - 1) + 1,
                "steps": len(steps),
                "before": self.current(lv),
                "lessons": len(self.points[lv][steps[0]]),  # warp lessons drilled
                "rate": round(100 * sum(r) / len(r), 1) if r else None,
                "tries": self.tries.get(lv, 0),
            }
        return out
