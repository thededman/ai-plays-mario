"""Training along the warp route: 1-1, 1-2 (warp to 4), 4-1, 4-2 (vine warp to 8), 8-1 to 8-4.

Training starts on 1-1 only. Once full runs of the newest level (the "frontier") clear it
the route's way in at least 60% of the last 100 tries, the next route level unlocks. Attempts
then start mostly on the frontier, with the rest spread over the levels already learnt, so
they aren't forgotten.
"""

from __future__ import annotations

from collections import deque

from .reward import ROUTE, cleared

UNLOCK_RATE = 0.6  # the frontier's recent clear rate that unlocks the next level
UNLOCK_MIN = 100  # full runs on the frontier before it can unlock the next level
FRONTIER_SHARE = 0.6  # share of attempts started on the frontier once more levels are open


class Curriculum:
    def __init__(self, unlocked: list[str] | None = None, frontier_share: float = FRONTIER_SHARE):
        self.unlocked = [lv for lv in (unlocked or [ROUTE[0]]) if lv in ROUTE] or [ROUTE[0]]
        self.frontier_share = frontier_share  # the coach may move it (0.4-0.85)
        self.outcomes: dict[str, deque] = {}

    @property
    def frontier(self) -> str:
        return self.unlocked[-1]

    def note(self, level: str, reason: str) -> None:
        self.outcomes.setdefault(level, deque(maxlen=UNLOCK_MIN)).append(cleared(reason))

    def clear_rate(self, level: str) -> float | None:
        o = self.outcomes.get(level)
        return round(100 * sum(o) / len(o), 1) if o else None

    def maybe_unlock(self, available) -> str | None:
        """Unlock the next route level if the frontier is mastered and its start point exists."""
        f = self.frontier
        o = self.outcomes.get(f)
        if f == ROUTE[-1] or not o or len(o) < UNLOCK_MIN or sum(o) / len(o) < UNLOCK_RATE:
            return None
        nxt = ROUTE[ROUTE.index(f) + 1]
        if nxt not in available:
            return None
        self.unlocked.append(nxt)
        return nxt

    def weights(self) -> list[list]:
        """[[level, weight], ...] for the training emulators."""
        if len(self.unlocked) == 1:
            return [[self.frontier, 1.0]]
        rest = (1 - self.frontier_share) / (len(self.unlocked) - 1)
        return [[lv, self.frontier_share if lv == self.frontier else rest] for lv in self.unlocked]
