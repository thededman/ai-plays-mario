"""Hard-spot practice: train more on the places where the AI keeps dying.

Every attempt used to start at the beginning of the level, so the network spent most of its
time on the easy part it already knew and got only a few tries at each place it fails.
Now:

- each training emulator keeps save points as it plays: one per 64-pixel stretch of the
  level, taken while Mario is alive and standing on the ground;
- the trainer looks at where full runs (from the level's start) die, and picks the places
  where deaths pile up: the hard spots;
- a share of attempts start from a save point a little before a hard spot instead of the
  level's start, so the network gets many tries at exactly what it gets wrong.

A practice attempt counts as passed once it gets clearly beyond its spot. Training's
headline numbers (average, best, flags) count full runs only, so they still mean "from the
start of the level".
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

from .reward import HARD_ENDS

WAYPOINT = 64  # pixels between save points
LEAD = 160  # start a practice attempt this far before its hard spot
PASS_MARGIN = 96  # an attempt has passed its spot once it is this far beyond it
SPOT_BUCKET = 64  # deaths within this many pixels count as the same spot
MAX_SPOTS = 5
MIN_SHARE = 0.04  # a spot needs at least this share of recent deaths
MIN_DEATHS = 100  # practice starts once full runs have died this often
DEFAULT_SHARE = 0.5  # share of attempts that practise
# A wall (#90): a spot that tries starting before it reach this often (full runs and practice
# alike) and almost never get past. Near one, new heights pay (see env.DEPTH_BONUS), so tries look
# for another way through.
WALL_TRIES = 100
WALL_PASS = 5.0  # % of practice tries that got past


def hard_spots(death_xs, max_spots: int = MAX_SPOTS, min_share: float = MIN_SHARE) -> list[list[int]]:
    """Where deaths pile up: [[x, deaths], ...], the worst first. x is the middle of its bucket."""
    xs = list(death_xs)
    if len(xs) < MIN_DEATHS:
        return []
    counts = Counter(x // SPOT_BUCKET for x in xs if x > LEAD)  # nothing to practise before the start
    floor = max(1, int(min_share * len(xs)))
    top = [(b, n) for b, n in counts.most_common() if n >= floor][:max_spots]
    return [[b * SPOT_BUCKET + SPOT_BUCKET // 2, n] for b, n in top]


def pick_waypoint(available, spot_x: int, lead: int = LEAD) -> int | None:
    """The save point to start from for a spot: the last one at least `lead` pixels before it."""
    limit = (spot_x - lead) // WAYPOINT
    before = [w for w in available if w <= limit]
    return max(before) if before else None


def passed(spot_x: int, distance: int) -> bool:
    return distance >= spot_x + PASS_MARGIN


@dataclass
class SpotRecord:
    tries: deque = field(default_factory=lambda: deque(maxlen=200))  # recent results, True = passed

    def add(self, ok: bool) -> None:
        self.tries.append(ok)

    @property
    def pass_rate(self) -> float | None:
        return round(100 * sum(self.tries) / len(self.tries), 1) if self.tries else None


class PracticePlan:
    """The trainer's side: which spots to practise, and how each one is going."""

    def __init__(self, share: float = DEFAULT_SHARE):
        self.share = share
        self.full_run_deaths: deque[int] = deque(maxlen=2000)
        self.spots: list[list[int]] = []
        self.records: dict[int, SpotRecord] = {}
        self.attempts = 0
        self.coach_spots: list[int] = []  # places the coach asked to practise (newest last, at most 3)
        self.reach: dict[int, SpotRecord] = {}  # spot -> tries that got to it from before: passed or not (#90)

    def add_coach_spot(self, x: int) -> None:
        self.coach_spots = [s for s in self.coach_spots if abs(s - x) >= SPOT_BUCKET][-2:] + [x]

    def note(self, episode: dict) -> None:
        start = episode.get("start_x", 0) or 0
        for x in {x for x, _ in self.spots} | set(self.coach_spots):
            if start < x - SPOT_BUCKET and episode["distance"] >= x - SPOT_BUCKET:
                self.reach.setdefault(x, SpotRecord()).add(passed(x, episode["distance"]))
        if episode.get("from_lesson") or episode.get("respawn"):
            return  # started where a lesson began, or at the game's respawn (#111): not a hard spot's practice
        spot = episode.get("practice") or 0
        if spot:
            self.attempts += 1
            self.records.setdefault(spot, SpotRecord()).add(passed(spot, episode["distance"]))
        elif episode["reason"] in HARD_ENDS:  # stuck and loop spots need practice as much as deaths
            self.full_run_deaths.append(episode["end_x"])

    def refresh(self) -> None:
        self.spots = hard_spots(self.full_run_deaths)

    def walls(self) -> list[int]:
        """The spots (its own and the coach's) that are walls: reached WALL_TRIES times or more by
        tries that started before them, passed under WALL_PASS % of the time."""
        out = []
        for x in [x for x, _ in self.spots] + self.coach_spots:
            r = self.reach.get(x)
            if r is not None and len(r.tries) >= WALL_TRIES and r.pass_rate < WALL_PASS and x not in out:
                out.append(x)
        return out

    def has_spots(self) -> bool:
        return bool(self.spots or self.coach_spots)

    def for_workers(self) -> dict | None:
        """What each training emulator is told: the spots, weighted by deaths, and the share."""
        spots = [list(s) for s in self.spots]
        if self.coach_spots:
            weight = max([n for _, n in spots], default=50)  # as likely as the worst spot
            spots += [[x, weight] for x in self.coach_spots]
        if not spots:
            return None
        return {"spots": spots, "share": self.share}

    def snapshot(self) -> dict:
        walls = set(self.walls())
        return {
            "walls": sorted(walls),  # where new heights pay (#90)
            "share": self.share,
            "attempts": self.attempts,
            "spots": [
                {"x": x, "deaths": n, "pass_rate": self.records[x].pass_rate if x in self.records else None}
                for x, n in self.spots
            ]
            + [
                {"x": x, "deaths": 0, "from_coach": True,
                 "pass_rate": self.records[x].pass_rate if x in self.records else None}
                for x in self.coach_spots
            ],
        }
