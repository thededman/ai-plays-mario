"""How a training attempt is scored, step by step.

The goal is the owner's: every level from 1-1 to 8-4 in order, as a speedrun, no warps, the way we
learned it as children from the instruction book (Nov 29 2026, #68).

Reaching new ground is good: only getting further right than the attempt has been before pays,
so backing up to get round a wall costs nothing but time. Every decision costs a little, so
faster is better all the way; getting stuck costs, dying costs a lot. A mushroom or flower
(getting bigger) pays, getting hit and shrinking costs, and points (bricks broken, coins,
enemies) pay a little. How an attempt ends:

- "flag":  the level is finished the normal way (its flagpole, or a castle's axe) into the next
           level: the flag bonus, plus a time bonus for the clock left on it, as the game itself
           scores it. The sooner, the more.
- "warp":  a warp zone's pipe (or vine) to another world was taken: the attempt ends with
           nothing, so the flag is always worth more than the shortcut. (No extra penalty: a
           harsh one set 1-2 back before.)
- "exit":  the level was left some other way: nothing either.

The weights are kept in one place so the coach can nudge them within limits.
"""

from __future__ import annotations

from dataclasses import dataclass

from .ram import MarioState

ROUTE = tuple(f"{w}-{s}" for w in range(1, 9) for s in range(1, 5))  # every level, in order


def route_next(level: str) -> str | None:
    """The level after `level` (None after 8-4)."""
    if level not in ROUTE or level == ROUTE[-1]:
        return None
    return ROUTE[ROUTE.index(level) + 1]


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
    pipe: float = 10.0  # into a bonus room by a pipe (or a vine), once an attempt (#78)
    skip_clip: float = 3000.0  # coming out of a pipe ahead: the ground skipped pays, up to this
    flag: float = 50.0
    time_bonus: float = 0.2  # per tick left on the game's clock at the flag (300 left: +60)
    scale: float = 10.0  # everything is divided by this, keeping rewards near 1


@dataclass
class StepOutcome:
    reward: float
    done: bool
    reason: str | None  # "death", "flag", "warp", "exit", or None
    progress: float = 0.0  # the part of `reward` paid for new ground (scaled like it)


def score_step(
    prev: MarioState, cur: MarioState, w: RewardWeights, start_level: str, furthest: int | None = None,
    new_map: bool = False,
) -> StepOutcome:
    """`furthest` is how far right this attempt has been on the map Mario is on now (None: count
    every step right, the old way). `new_map`: Mario just started down a pipe (or into a sideways
    one, or up a vine) by his own choice: the pipe bonus."""
    level_changed = cur.level != start_level
    if furthest is None:
        gain = float(cur.x - prev.x)
    else:
        gain = float(max(0, cur.x - furthest))  # only new ground pays; going back costs nothing
    if level_changed:
        gain = 0.0  # x starts again in the next level
    clip = w.progress_clip
    if cur.area_ptr != prev.area_ptr and not level_changed:
        # Out of a pipe onto a map it had been on, further ahead (a bonus room's exit): the
        # ground skipped pays as if run, so a pipe shortcut is worth taking (#78). (Into a map
        # it hasn't been on, x starts there: nothing to pay.)
        clip = w.skip_clip
    ground = w.progress * max(-clip, min(clip, gain))
    r = ground - w.time_penalty
    if new_map and not level_changed:
        r += w.pipe
    if cur.powerup > prev.powerup:
        r += w.powerup
    elif cur.powerup < prev.powerup and not level_changed:
        r -= w.hurt
    r += w.score * max(0.0, min(w.score_clip, float(cur.score - prev.score)))
    nxt = route_next(start_level)
    reason = None
    if level_changed:
        if cur.level == nxt:
            reason = "flag"
        elif is_warp(start_level, cur.level):
            reason = "warp"
        else:
            reason = "exit"
    elif cur.on_flagpole or cur.victory:
        reason = "flag"
    elif (cur.dying or cur.in_pit) or cur.lives < prev.lives:
        reason = "death"
    if reason == "flag":
        r += w.flag + w.time_bonus * max(0, cur.time)
    elif reason == "death":
        r -= w.death
    return StepOutcome(r / w.scale, reason is not None, reason, ground / w.scale)


def is_warp(from_level: str, to_level: str) -> bool:
    """A pipe to another world's first level: a warp zone (normal play goes to the next stage)."""
    fw, tw = from_level.split("-")[0], to_level.split("-")
    return tw[0] != fw and tw[1] == "1"


# A maze castle (4-4, 7-4, 8-4) on the wrong path: the game takes 4 screens (1,024 pixels) off
# Mario's place and he runs the same stretch again (#152; the game's own table of checkpoints and
# the heights they need is at 0x407B in the cartridge). Training ends the try right there.
LOOP_DROP = (1000, 1050)  # the drop in x in one frame (he moves a little in the same frames)
HARD_ENDS = ("death", "stuck", "loop")  # endings whose place is a hard spot to practice


def looped_back(prev: MarioState, cur: MarioState) -> bool:
    """Did the game just send Mario back, as a maze castle does on the wrong path? (Not a death,
    a pipe or another map, or the next level: those move x too.)"""
    drop = prev.x - cur.x
    return (LOOP_DROP[0] <= drop <= LOOP_DROP[1] and cur.level == prev.level
            and cur.area_ptr == prev.area_ptr and not (cur.dying or prev.dying)
            and not (cur.piping or prev.piping))


def cleared(reason: str) -> bool:
    """Did the attempt finish its level the normal way?"""
    return reason == "flag"
