"""Training along the route: every level, 1-1 to 8-4, in order (no warps; a speedrun, #68).

Training starts on 1-1 only. Once full runs of the newest level (the "frontier") clear it
the route's way in at least 65% of the last 200 tries, the next route level unlocks. When the
frontier is stuck under that bar, clearing at least 15% but no better for about 1.5 hours of
training, the next level opens anyway (#126: 2-2 sat at about 21% while 2-3 stayed shut), and the
stuck one keeps half of the frontier's training until it reaches 65%. Attempts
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
# Moving on when stuck (#126): the frontier clears at least this % of its last UNLOCK_MIN runs...
MOVE_ON_RATE = 15.0
# ...and at most this many levels are being learned at once (the frontier and one stuck level):
# a third waits until one of them reaches the bar
MAX_LEARNING = 2
NEED_FLOOR = 0.1  # a learnt level's need for practice: this, plus the share of tries it fails


class Curriculum:
    def __init__(self, unlocked: list[str] | None = None, frontier_share: float = FRONTIER_SHARE,
                 still_learning: list[str] | None = None):
        self.unlocked = [lv for lv in (unlocked or [ROUTE[0]]) if lv in ROUTE] or [ROUTE[0]]
        self.frontier_share = frontier_share  # the coach may move it (0.4-0.85)
        self.outcomes: dict[str, deque] = {}
        # Levels it moved on from while still under the bar (#126): they share the frontier's
        # training until they reach it
        self.still_learning = [lv for lv in (still_learning or []) if lv in self.unlocked[:-1]]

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

    def learning(self) -> list[str]:
        """The levels being learned: any it moved on from, and the frontier."""
        return self.still_learning + [self.frontier]

    def move_on(self, available) -> str | None:
        """The frontier is stuck (the trainer says when): open the next level if it clears at
        least MOVE_ON_RATE of its last UNLOCK_MIN runs and fewer than MAX_LEARNING levels are
        being learned. The frontier keeps learning beside the new one (#126)."""
        f = self.frontier
        o = self.outcomes.get(f)
        if f == ROUTE[-1] or len(self.learning()) >= MAX_LEARNING:
            return None
        if not o or len(o) < UNLOCK_MIN or 100 * sum(o) / len(o) < MOVE_ON_RATE:
            return None
        nxt = ROUTE[ROUTE.index(f) + 1]
        if nxt not in available:
            return None
        self.still_learning.append(f)
        self.unlocked.append(nxt)
        return nxt

    def graduate(self) -> list[str]:
        """Levels it moved on from that have now reached the bar: learnt, like the rest."""
        done = []
        for lv in list(self.still_learning):
            o = self.outcomes.get(lv)
            if o and len(o) >= UNLOCK_MIN and sum(o) / len(o) >= UNLOCK_RATE:
                self.still_learning.remove(lv)
                done.append(lv)
        return done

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
        """[[level, weight], ...] for the training emulators: the frontier's share, split evenly
        between the levels being learned (#126: the frontier and any it moved on from), and the
        rest split over the learnt levels by how much each needs practice."""
        learning = self.learning()
        learnt = [lv for lv in self.unlocked if lv not in learning]
        if not learnt:
            return [[lv, round(1.0 / len(learning), 4)] for lv in learning]
        needs = {lv: self.need(lv) for lv in learnt}
        total = sum(needs.values())
        rest = 1 - self.frontier_share
        each = round(self.frontier_share / len(learning), 4)
        return [[lv, round(rest * needs[lv] / total, 4)] for lv in learnt] + [[lv, each] for lv in learning]

    def needs(self) -> dict[str, float]:
        """Each learnt level's share of the practice that isn't on the frontier (sums to 1)."""
        learnt = self.unlocked[:-1]
        total = sum(self.need(lv) for lv in learnt) or 1.0
        return {lv: self.need(lv) / total for lv in learnt}
