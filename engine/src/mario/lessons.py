"""Teach mode: David plays, the network learns from it.

A lesson is a stretch of David's own play: the emulator's state when it began, plus the
buttons he held on every frame (run-length encoded, like a recording). It is saved in
runs/lessons/ as <id>.json and <id>.state. A lesson ends when he hands back, dies, reaches the
next level or runs a long time. When he dies, the last two seconds are cut, so the network
doesn't copy the mistake.

To learn from lessons, each is played back in an emulator exactly as he played it, and every
4 frames (one move, as the network plays) gives an example: what the network would have seen
then, and the move closest to what he pressed. The examples go to runs/lessons/dataset.npz:

    uv run python -m mario.lessons build     # remake the examples from all lessons
    uv run python -m mario.lessons list
    uv run python -m mario.lessons from-recording <recording id> --from-x 2300

A recording (a Hall of Fame run) can become a lesson too: it is played back until Mario first
stands at or past the given x, and the lesson starts there. That is how a run played in TAKE
OVER mode (not TEACH) can still teach: David's 1-2 warp to world 4 on Nov 28 was one.

The trainer loads the examples, first learns to copy them (behaviour cloning), then keeps a
copying term in every update so it doesn't drift from them, and starts some attempts where
lessons began.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import replay
from .preprocess import ACTIONS, FRAME_SKIP, FrameStack, HeldTracker
from .store import RUNS_DIR

LESSONS_DIR = RUNS_DIR / "lessons"
DATASET = "dataset.npz"
TRIM_BEFORE_DEATH = 120  # frames (2 s) cut from the end of a lesson that ends in a death
MIN_FRAMES = 180  # a lesson shorter than 3 s is not kept
MAX_FRAMES = 60 * 120  # a lesson ends after 2 minutes; the next one starts straight away


# --- buttons -> the network's moves --------------------------------------------------


def nearest_action(held: frozenset[str]) -> int:
    """The network move closest to what David held."""
    a, b = "A" in held, "B" in held
    if "DOWN" in held and not ({"LEFT", "RIGHT"} & held):
        return ACTIONS.index(frozenset({"DOWN"}))
    if "UP" in held and not ({"LEFT", "RIGHT"} & held):
        return ACTIONS.index(frozenset({"UP"}))
    for side in ("RIGHT", "LEFT"):
        if side in held:
            want = {side} | ({"A"} if a else set()) | ({"B"} if b else set())
            return ACTIONS.index(frozenset(want))
    if a:
        return ACTIONS.index(frozenset({"A"}))
    return 0  # nothing, or only B / START / SELECT: stand still


def group_action(frames_held: list[frozenset[str]]) -> int:
    """One move for a group of 4 frames: the buttons held in at least half of them. DOWN and
    UP count even for one frame (with no sideways press held most of the group): a one-frame
    tap is all a pipe or a vine needs, and it was the move that mattered most in David's 1-2
    warp (one frame of DOWN on the world-4 pipe), which the half-the-frames rule threw away."""
    counts = Counter(b for held in frames_held for b in held)
    need = (len(frames_held) + 1) // 2
    held = {b for b, n in counts.items() if n >= need}
    if not ({"LEFT", "RIGHT"} & held):
        for b in ("DOWN", "UP"):
            if counts.get(b):
                return ACTIONS.index(frozenset({b}))
    return nearest_action(frozenset(held))


# --- lesson files ----------------------------------------------------------------------


def save(
    *,
    cartridge: str,
    state: bytes,
    recorder: replay.Recorder,
    level: str,
    start_x: int,
    end: str,
    lessons_dir: Path | None = None,
) -> str | None:
    """Keep a lesson. `end` is how it ended: handback, death, level, long. Returns its id, or
    None when it was too short to keep (after trimming a death)."""
    frames = recorder.frames
    count = recorder.count
    if end == "death":
        frames, count = trim(frames, TRIM_BEFORE_DEATH)
    if count < MIN_FRAMES:
        return None
    d = lessons_dir or LESSONS_DIR
    d.mkdir(parents=True, exist_ok=True)
    lid = replay.new_id()
    with gzip.open(d / f"{lid}.state", "wb") as f:
        f.write(state)
    rec = {
        "id": lid,
        "at": time.time(),
        "cartridge": cartridge,
        "level": level,
        "start_x": start_x,
        "end": end,
        "frame_count": count,
        "seconds": round(count / 60, 1),
        "frames": frames,
    }
    (d / f"{lid}.json").write_text(json.dumps(rec, separators=(",", ":")))
    return lid


def trim(frames: list[list[int]], n: int) -> tuple[list[list[int]], int]:
    """Drop the last `n` frames of a run-length list."""
    out = [list(r) for r in frames]
    while n > 0 and out:
        m, c = out[-1]
        if c <= n:
            out.pop()
            n -= c
        else:
            out[-1][1] = c - n
            n = 0
    return out, sum(c for _, c in out)


def listing(lessons_dir: Path | None = None) -> list[dict]:
    d = lessons_dir or LESSONS_DIR
    out = []
    for p in sorted(d.glob("*.json")) if d.is_dir() else []:
        try:
            rec = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(rec, dict) or "frame_count" not in rec or "at" not in rec:
            continue  # not a lesson (another file that happens to be JSON)
        rec.pop("frames", None)
        out.append(rec)
    return sorted(out, key=lambda r: r["at"])


def load(lid: str, lessons_dir: Path | None = None) -> tuple[dict, bytes]:
    if not lid.replace("-", "").isalnum():
        raise ValueError("bad lesson id")
    d = lessons_dir or LESSONS_DIR
    rec = json.loads((d / f"{lid}.json").read_text())
    with gzip.open(d / f"{lid}.state", "rb") as f:
        return rec, f.read()


def discard(lid: str, lessons_dir: Path | None = None) -> bool:
    if not lid.replace("-", "").isalnum():
        return False
    d = lessons_dir or LESSONS_DIR
    found = (d / f"{lid}.json").exists()
    for ext in ("json", "state"):
        (d / f"{lid}.{ext}").unlink(missing_ok=True)
    return found


def starts_by_level(lessons_dir: Path | None = None, per_level: int = 20) -> dict[str, list[list]]:
    """Where lessons began, for training to start attempts there: {level: [[x, state], ...]}."""
    out: dict[str, list[list]] = {}
    for rec in reversed(listing(lessons_dir)):  # newest first
        lv = rec["level"]
        if len(out.setdefault(lv, [])) >= per_level:
            continue
        _, state = load(rec["id"], lessons_dir)
        out[lv].append([rec["start_x"], state])
    return out


# --- lessons -> training examples (needs an emulator: run as its own process) ---------


def examples(rec: dict, state: bytes):
    """Play a lesson back from its state and yield (frames stack, hands, move) every 4 frames."""
    import stable_retro as retro

    from . import romcheck
    from .preprocess import button_array

    romcheck.check()
    env = retro.make(
        rec["cartridge"],
        state=retro.State.NONE,
        inttype=romcheck.inttype(),
        use_restricted_actions=retro.Actions.ALL,
        render_mode="rgb_array",
    )
    try:
        env.reset()
        env.em.set_state(state)
        stack, hands = FrameStack(), HeldTracker()
        frames = stack.reset(env.em.get_screen())
        held = list(replay.expand(rec["frames"]))
        # every frame counts, the last few too (a lesson that ends by going down a pipe ends on
        # the DOWN press, often in a last group shorter than 4 frames)
        for g in range(0, len(held), FRAME_SKIP):
            group = held[g : g + FRAME_SKIP]
            move = group_action(group)
            yield frames, hands.features(), move
            for h in group:
                frame, *_ = env.step(button_array(h, env.buttons))
            frames = stack.push(frame)
            hands.after(move)
    finally:
        env.close()


def from_recording(rid: str, from_x: int, lessons_dir: Path | None = None) -> str:
    """Make a lesson from a recording, starting the first time Mario stands (alive, on the
    ground, in the recording's first level) at or past `from_x`. Needs an emulator: run it as
    its own process (the CLI). Returns the lesson's id."""
    import stable_retro as retro

    from . import romcheck
    from .preprocess import button_array
    from .ram import OPER_TASK, read_state

    rec = replay.load(rid)
    romcheck.check()
    env = retro.make(rec["cartridge"], state=rec["state"], inttype=romcheck.inttype(),
                     use_restricted_actions=retro.Actions.ALL, render_mode="rgb_array")
    try:
        env.reset()
        held = list(replay.expand(rec["frames"]))
        first_level = read_state(env.get_ram()).level
        for i, h in enumerate(held):
            st = read_state(env.get_ram())
            playable = env.get_ram()[OPER_TASK] == 3 and st.on_ground and not st.dying
            if st.level == first_level and st.x >= from_x and playable:
                rest = replay.Recorder()
                for h2 in held[i:]:
                    rest.add(h2)
                lid = save(cartridge=rec["cartridge"], state=env.em.get_state(), recorder=rest,
                           level=st.level, start_x=st.x, end="recording", lessons_dir=lessons_dir)
                if lid is None:
                    raise ValueError(f"from x {st.x} only {rest.count} frames are left: too short for a lesson")
                return lid
            env.step(button_array(h, env.buttons))
        raise ValueError(f"Mario never stood at or past x {from_x} in {first_level} in this recording")
    finally:
        env.close()


def build(lessons_dir: Path | None = None) -> dict:
    """Remake runs/lessons/dataset.npz from every lesson. Returns a summary."""
    d = lessons_dir or LESSONS_DIR
    xs, hs, ys, ls = [], [], [], []
    recs = listing(d)
    for i, meta in enumerate(recs):
        rec, state = load(meta["id"], d)
        for frames, hands, move in examples(rec, state):
            xs.append(frames)
            hs.append(hands)
            ys.append(move)
            ls.append(i)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "dataset.tmp.npz"
    np.savez_compressed(
        tmp,
        frames=np.array(xs, dtype=np.uint8).reshape(-1, 4, 84, 84),
        held=np.array(hs, dtype=np.float32).reshape(len(hs), -1) if hs else np.zeros((0, len(ACTIONS) + 1), np.float32),
        moves=np.array(ys, dtype=np.int64),
        lesson=np.array(ls, dtype=np.int64),
    )
    tmp.replace(d / DATASET)
    from . import drill

    # (kept beside the lessons folder, not in it: an engine from before the drill lists every
    # JSON file in lessons/ as a lesson)
    warp = drill.build_save_points(recs, lambda lid: load(lid, d), d.parent / drill.DRILL_FILE)
    return {"lessons": len(recs), "examples": len(ys), "minutes": round(sum(r["seconds"] for r in recs) / 60, 1),
            "warp_lessons": warp}


class LessonSet:
    """The trainer's side: the examples, a tenth of them held back to measure how closely the
    network copies David."""

    def __init__(self, path: Path):
        data = np.load(path)
        self.frames, self.held, self.moves = data["frames"], data["held"], data["moves"]
        self.lessons = int(data["lesson"].max()) + 1 if len(data["lesson"]) else 0
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(self.moves))
        cut = max(1, len(idx) // 10) if len(idx) >= 20 else 0
        self.check_idx, self.train_idx = idx[:cut], idx[cut:]

    def __len__(self) -> int:
        return len(self.train_idx)

    def batch(self, rng: np.random.Generator, n: int):
        i = rng.choice(self.train_idx, size=min(n, len(self.train_idx)), replace=len(self.train_idx) < n)
        return self.frames[i], self.held[i], self.moves[i]


def main() -> int:
    ap = argparse.ArgumentParser(description="Teach mode lessons.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("list")
    fr = sub.add_parser("from-recording", help="make a lesson from a Hall of Fame recording")
    fr.add_argument("id")
    fr.add_argument("--from-x", type=int, default=0, help="start the lesson where Mario first stands at or past this x")
    args = ap.parse_args()
    if args.cmd == "build":
        print(json.dumps(build()))
    elif args.cmd == "from-recording":
        lid = from_recording(args.id, args.from_x)
        meta = next(r for r in listing() if r["id"] == lid)
        print(f"lesson {lid}: {meta['level']} from x {meta['start_x']}, {meta['seconds']} s")
        print(json.dumps(build()))
    else:
        for r in listing():
            print(f"{r['id']}  {r['level']}  from x {r['start_x']:5d}  {r['seconds']:6}s  ended: {r['end']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
