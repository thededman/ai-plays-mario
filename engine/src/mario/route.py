"""Training along the route: every level, 1-1 to 8-4, in order (no warps; a speedrun, #68).

Training starts on 1-1 only. Once full runs of the newest level (the "frontier") clear it
the route's way in at least 65% of the last 200 tries, the next route level unlocks. Attempts
then start mostly on the frontier, with the rest spread over the levels already learnt, so
they aren't forgotten: more on the ones it clears least (#90: on Nov 29 2-1 went from 49% to
12% overnight while an even share left it 8% of the tries).
"""

from __future__ import annotations

from collections import deque

from .reward import ROUTE, cleared

UNLOCK_RATE = 0.65  # the frontier's recent clear rate that unlocks the next level
# ...over this many full runs. (It was 60% of 100: 2-1, really clearing about 45%, hit 60% in one
# lucky window and unlocked 2-2, #90.)
UNLOCK_MIN = 200
FRONTIER_SHARE = 0.6  # share of attempts started on the frontier once more levels are open
NEED_FLOOR = 0.1  # a learnt level's need for practice: this, plus the share of tries it fails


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

    def runs(self, level: str) -> int:
        """How many full runs the clear rate is made of (after a restart it starts again)."""
        return len(self.outcomes.get(level) or ())

    def need(self, level: str) -> float:
        """How much a learnt level needs practice: NEED_FLOOR plus the share of tries it fails (a
        level with no runs yet counts as failing them all)."""
        rate = self.clear_rate(level)
        return NEED_FLOOR + 1.0 - (rate or 0.0) / 100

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
        """[[level, weight], ...] for the training emulators: the frontier's share, and the rest
        split over the learnt levels by how much each needs practice."""
        if len(self.unlocked) == 1:
            return [[self.frontier, 1.0]]
        learnt = self.unlocked[:-1]
        needs = {lv: self.need(lv) for lv in learnt}
        total = sum(needs.values())
        rest = 1 - self.frontier_share
        return [[lv, round(rest * needs[lv] / total, 4)] for lv in learnt] + [[self.frontier, self.frontier_share]]

    def needs(self) -> dict[str, float]:
        """Each learnt level's share of the practice that isn't on the frontier (sums to 1)."""
        learnt = self.unlocked[:-1]
        total = sum(self.need(lv) for lv in learnt) or 1.0
        return {lv: self.need(lv) / total for lv in learnt}
