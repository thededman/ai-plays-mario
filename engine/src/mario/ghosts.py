"""Ghost race (#120): a level's saved clears, from its first to its fastest, all at once.

The fastest plays on the screen; every other one runs beside it as a see-through marker with its
generation, so how the network got better shows in one go. Recordings hold buttons only, so each
one is played back in an emulator of its own (a child process: one emulator per process) to learn
where Mario was on every frame: its track. Tracks are kept in runs/ghosts/<level>.json and made
again when the level's recordings change.

    uv run python -m mario.ghosts build 1-1
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from . import replay, romcheck
from .store import RUNS_DIR

GHOSTS_DIR = RUNS_DIR / "ghosts"
MIN_RUNS = 2  # a race needs a leader and at least one ghost
# Where Mario is in the picture (240x224: the NES screen less 8 px on each side). Checked by playing
# back 1-1's first clear: his level x less his screen x (RAM 0x03AD) is the camera's left edge
# (0x071A/0x071C) on every frame, and his sprite's middle is at that screen x and about 16 px
# below his RAM height (0xCE).
SPRITE_DROP = 16


def recordings(level: str, listing: list[dict] | None = None) -> list[dict]:
    """The level's clears from training, each from the level's own start, oldest generation first."""
    state = romcheck.state_name(level)
    recs = [r for r in (listing if listing is not None else replay.listing())
            if r.get("source") == "training" and r.get("state") == state and r.get("level") == level
            and r.get("reason") == "flag" and r.get("frame_count")]
    return sorted(recs, key=lambda r: (r.get("generation") or 0, r["at"]))


def levels(listing: list[dict] | None = None) -> list[str]:
    """Levels with enough clears for a race, in route order."""
    listing = listing if listing is not None else replay.listing()
    out = [lv for lv in romcheck.ROUTE if len(recordings(lv, listing)) >= MIN_RUNS]
    return out


def cache_path(level: str, ghosts_dir: Path | None = None) -> Path:
    return (ghosts_dir or GHOSTS_DIR) / f"{level}.json"


def cached(level: str, listing: list[dict] | None = None, ghosts_dir: Path | None = None) -> dict | None:
    """The level's tracks, if they were made from exactly the recordings there are now."""
    ids = [r["id"] for r in recordings(level, listing)]
    try:
        data = json.loads(cache_path(level, ghosts_dir).read_text())
    except (OSError, ValueError):
        return None
    return data if [t["id"] for t in data.get("tracks", [])] == ids and len(ids) >= MIN_RUNS else None


def track(rec: dict) -> dict:
    """Where Mario was on every frame of a recording: x, height, map, and whether he was dying."""
    xs, ys, areas, dead = [], [], [], []
    for _, st in replay.play_back(rec, tail=0):
        xs.append(st.x)
        ys.append(st.y)
        areas.append(st.area_ptr)
        dead.append(1 if (st.dying or st.in_pit) else 0)
    return {"id": rec["id"], "generation": rec.get("generation") or 0, "seconds": rec.get("seconds"),
            "x": xs, "y": ys, "area": areas, "dead": dead}


def build(level: str, ghosts_dir: Path | None = None) -> dict:
    recs = recordings(level)
    if len(recs) < MIN_RUNS:
        raise ValueError(f"{level} has {len(recs)} saved clears; a race needs {MIN_RUNS}")
    data = {"level": level, "tracks": [track(replay.load(r["id"])) for r in recs]}
    path = cache_path(level, ghosts_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":")))
    tmp.replace(path)
    return data


def leader_of(data: dict) -> dict:
    """The race's leader: the fastest clear (it plays on the screen)."""
    return min(data["tracks"], key=lambda t: (len(t["x"]), -t["generation"]))


def positions(tracks: list[dict], i: int, left: int, area: int, width: int = 240) -> list[list[int]]:
    """Every ghost at frame i, in picture pixels: [generation, x, y, dying]. Only ghosts on the
    leader's map (not in a bonus room) and on the screen. A ghost whose run has ended stays where
    it finished."""
    out = []
    for t in tracks:
        j = min(i, len(t["x"]) - 1)
        if t["area"][j] != area:
            continue
        x = t["x"][j] - left
        if -8 <= x <= width + 8:
            out.append([t["generation"], x, t["y"][j] + SPRITE_DROP, t["dead"][j]])
    return out


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "build":
        data = build(argv[1])
        print(f"{argv[1]}: {len(data['tracks'])} tracks")
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
