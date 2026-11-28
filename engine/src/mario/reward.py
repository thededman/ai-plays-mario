"""How a training attempt is scored, step by step.

Getting farther right is good, standing around costs a little, dying costs a lot, and
finishing a level pays a bonus. Finishing the way the warp route goes pays most:

- "flag":  the level is cleared towards the next level on the route (the flagpole, or 8-4's
           axe), the normal way;
- "warp":  the next route level was reached by a warp pipe (1-2 to world 4, 4-2 to world 8):
           the flag bonus plus the warp bonus;
- "exit":  the level was finished off the route (1-2's flagpole leads to 1-3, not world 4):
           half the flag bonus. Better than dying, but not what the route wants.

The weights are kept in one place so the coach can nudge them within limits.
"""

from __future__ import annotations

from dataclasses import dataclass

from .ram import MarioState

ROUTE = ("1-1", "1-2", "4-1", "4-2", "8-1", "8-2", "8-3", "8-4")


def route_next(level: str) -> str | None:
    """The level the route goes to after `level` (None after 8-4, or off the route)."""
    if level not in ROUTE or level == ROUTE[-1]:
        return None
    return ROUTE[ROUTE.index(level) + 1]


def warps_after(level: str) -> bool:
    """True when the route leaves `level` by a warp zone rather than its flagpole."""
    nxt = route_next(level)
    return nxt is not None and nxt.split("-")[0] != level.split("-")[0]


@dataclass
class RewardWeights:
    progress: float = 1.0  # per pixel moved right (clipped per step)
    progress_clip: float = 15.0
    time_penalty: float = 0.1  # per decision, so standing still is never free
    death: float = 25.0
    flag: float = 50.0
    warp: float = 150.0  # on top of the flag bonus, for taking the route's warp zone
    scale: float = 10.0  # everything is divided by this, keeping rewards near 1


@dataclass
class StepOutcome:
    reward: float
    done: bool
    reason: str | None  # "death", "flag", "warp", "exit", or None


def score_step(prev: MarioState, cur: MarioState, w: RewardWeights, start_level: str) -> StepOutcome:
    dx = max(-w.progress_clip, min(w.progress_clip, float(cur.x - prev.x)))
    # When the level changes (flagpole, or a warp pipe) x jumps back to the start: no penalty.
    level_changed = cur.level != start_level
    if level_changed:
        dx = 0.0
    r = w.progress * dx - w.time_penalty
    nxt = route_next(start_level)
    reason = None
    if level_changed:
        if cur.level == nxt:
            reason = "warp" if warps_after(start_level) else "flag"
        else:
            reason = "exit"
    elif cur.on_flagpole or cur.victory:
        # A flagpole clears the level the route's way unless the route leaves it by a warp.
        reason = "exit" if warps_after(start_level) else "flag"
    elif (cur.dying or cur.in_pit) or cur.lives < prev.lives:
        reason = "death"
    if reason == "flag":
        r += w.flag
    elif reason == "warp":
        r += w.flag + w.warp
    elif reason == "exit":
        r += w.flag / 2
    elif reason == "death":
        r -= w.death
    return StepOutcome(r / w.scale, reason is not None, reason)


def cleared(reason: str) -> bool:
    """Did the attempt get on along the route?"""
    return reason in ("flag", "warp")
