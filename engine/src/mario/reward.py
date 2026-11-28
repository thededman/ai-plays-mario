"""How a training attempt is scored, step by step.

Getting farther right is good, standing around costs a little, dying costs a lot, and
reaching the flagpole (or warping on to the next world) pays a bonus. The weights are kept
in one place so the coach (v0.3) can nudge them within limits.
"""

from __future__ import annotations

from dataclasses import dataclass

from .ram import MarioState


@dataclass
class RewardWeights:
    progress: float = 1.0  # per pixel moved right (clipped per step)
    progress_clip: float = 15.0
    time_penalty: float = 0.1  # per decision, so standing still is never free
    death: float = 25.0
    flag: float = 50.0
    scale: float = 10.0  # everything is divided by this, keeping rewards near 1


@dataclass
class StepOutcome:
    reward: float
    done: bool
    reason: str | None  # "death", "flag", "stuck", "timeout" or None


def score_step(prev: MarioState, cur: MarioState, w: RewardWeights, start_level: str) -> StepOutcome:
    dx = max(-w.progress_clip, min(w.progress_clip, float(cur.x - prev.x)))
    # When the level changes (flagpole, or a warp pipe) x jumps back to the start: no penalty.
    level_changed = cur.level != start_level
    if level_changed:
        dx = 0.0
    r = w.progress * dx - w.time_penalty
    reason = None
    if cur.on_flagpole or level_changed:
        r += w.flag
        reason = "flag"
    elif (cur.dying or cur.in_pit) or cur.lives < prev.lives:
        r -= w.death
        reason = "death"
    return StepOutcome(r / w.scale, reason is not None, reason)
