"""How a training attempt is scored, step by step.

Reaching new ground is good: only getting further right than the attempt has been before pays,
so backing up to get round a wall costs nothing but time. Standing around costs a little,
getting stuck costs, dying costs a lot. A mushroom or flower (getting bigger) pays, getting hit
and shrinking costs, and points (bricks broken, coins, enemies) pay a little. Finishing a level
pays a bonus, and finishing the way the warp route goes pays most:

- "flag":  the level is cleared towards the next level on the route (the flagpole, or 8-4's
           axe), the normal way;
- "warp":  the next route level was reached by a warp pipe (1-2 to world 4, 4-2 to world 8):
           the flag bonus plus the warp bonus;
- "other_warp": a warp zone was reached but the wrong pipe taken (1-2's warp zone also goes
           to worlds 2 and 3): a flag's worth, a quarter of the route's warp. The AI found
           1-2's warp zone by itself on Nov 27 and took the world-2 pipe; this makes world 4
           the clear choice once it is there.
- "exit":  the level was finished off the route the normal way (1-2's flagpole leads to 1-3):
           nothing. It used to pay half a flag, and the network settled for it (1,464 exits and
           no warps in an hour from David's lesson). Like dgriff777/SuperMarioRL, whose agent
           went for warps by itself, only new ground pays on the way. (Costing as much as dying
           was tried too: it set 1-2 back from ~2,360 to ~800 average distance.)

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
    progress: float = 1.0  # per pixel of new ground (beyond the attempt's furthest), clipped per step
    progress_clip: float = 15.0
    time_penalty: float = 0.1  # per decision, so standing still is never free
    death: float = 25.0
    stuck: float = 15.0  # no new ground for 10 s: the attempt ends, and that costs
    powerup: float = 30.0  # a mushroom or a flower: bigger Mario survives a hit and breaks bricks
    hurt: float = 10.0  # hit and shrunk
    score: float = 0.01  # per game point (a brick 50, a coin 200, an enemy 100+), clipped per step
    score_clip: float = 1000.0
    flag: float = 50.0
    exit: float = 0.0  # finishing a warp level the normal way, off the route
    warp: float = 150.0  # on top of the flag bonus, for taking the route's warp zone
    scale: float = 10.0  # everything is divided by this, keeping rewards near 1


@dataclass
class StepOutcome:
    reward: float
    done: bool
    reason: str | None  # "death", "flag", "warp", "other_warp", "exit", or None


def score_step(
    prev: MarioState, cur: MarioState, w: RewardWeights, start_level: str, furthest: int | None = None
) -> StepOutcome:
    """`furthest` is how far right this attempt has been on the map Mario is on now (None: count
    every step right, the old way)."""
    level_changed = cur.level != start_level
    if furthest is None:
        gain = float(cur.x - prev.x)
    else:
        gain = float(max(0, cur.x - furthest))  # only new ground pays; going back costs nothing
    if level_changed:
        gain = 0.0  # x starts again in the next level
    r = w.progress * max(-w.progress_clip, min(w.progress_clip, gain)) - w.time_penalty
    if cur.powerup > prev.powerup:
        r += w.powerup
    elif cur.powerup < prev.powerup and not level_changed:
        r -= w.hurt
    r += w.score * max(0.0, min(w.score_clip, float(cur.score - prev.score)))
    nxt = route_next(start_level)
    reason = None
    if level_changed:
        if cur.level == nxt:
            reason = "warp" if warps_after(start_level) else "flag"
        elif is_warp(start_level, cur.level):
            reason = "other_warp"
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
    elif reason == "other_warp":
        r += w.flag
    elif reason == "exit":
        r += w.exit
    elif reason == "death":
        r -= w.death
    return StepOutcome(r / w.scale, reason is not None, reason)


def is_warp(from_level: str, to_level: str) -> bool:
    """A pipe to another world's first level: a warp zone (normal play goes to the next stage)."""
    fw, tw = from_level.split("-")[0], to_level.split("-")
    return tw[0] != fw and tw[1] == "1"


def cleared(reason: str) -> bool:
    """Did the attempt get on along the route?"""
    return reason in ("flag", "warp")
