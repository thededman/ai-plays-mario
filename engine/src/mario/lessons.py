"""Teach mode: the owner plays, the network learns from it.

A lesson is a stretch of the owner's own play: the emulator's state when it began, plus the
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
OVER mode (not TEACH) can still teach: the owner's 1-2 warp to world 4 on Nov 28 was one.

The trainer loads the examples, first learns to copy them (behaviour cloning), then keeps a
copying term in every update so it doesn't drift from them, and starts some attempts where
lessons began.

Its own lessons (#90): the network's fastest clears of each level it trains become lessons too,
kept apart in runs/lessons/self/ with their own examples. They pull at half the weight of
The owner's, so a level it learns on its own (2-1 overnight, with no lesson of the owner's) isn't lost
when training moves on to the next one. The trainer refreshes them as it goes:

    uv run python -m mario.lessons own 1-1 1-2 1-3 1-4 2-1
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
from .preprocess import ACTIONS, FRAME_SKIP, SENSES_SIZE, DangerSense, FrameStack, HeldTracker, senses
from .store import RUNS_DIR

LESSONS_DIR = RUNS_DIR / "lessons"
DATASET = "dataset.npz"
STARTS = "starts.npz"  # save points along every lesson, for training to start attempts at (#76)
START_EVERY = 60  # frames between save points along a lesson (1 s of the owner's play)
START_MOVED = 16  # ...and only once Mario has moved this far since the last one
MAX_IDLE_SHARE = 0.7  # a lesson that is more standing still than this teaches nothing: skipped
TRIM_BEFORE_DEATH = 120  # frames (2 s) cut from the end of a lesson that ends in a death
MIN_FRAMES = 180  # a lesson shorter than 3 s is not kept
MAX_FRAMES = 60 * 120  # a lesson ends after 2 minutes; the next one starts straight away
OWN_DIR = "self"  # under the lessons folder: the network's own lessons (#90)
OWN_PER_LEVEL = 3  # its fastest clears kept as lessons, per level
OWN_WEIGHT = 0.5  # how hard one of its own examples pulls, against one of the owner's oldest (1)


# --- buttons -> the network's moves --------------------------------------------------


def nearest_action(held: frozenset[str]) -> int:
    """The network move closest to what the owner held."""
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
    if b:
        return ACTIONS.index(frozenset({"B"}))  # B on its own: a fireball (#78)
    return 0  # nothing, or only START / SELECT: stand still


def group_action(frames_held: list[frozenset[str]]) -> int:
    """One move for a group of 4 frames: the buttons held in at least half of them. DOWN and
    UP count even for one frame (with no sideways press held most of the group): a one-frame
    tap is all a pipe or a vine needs, and it was the move that mattered most in the owner's 1-2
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
    extra: dict | None = None,
) -> str | None:
    """Keep a lesson. `end` is how it ended: handback, death, level, long. Returns its id, or
    None when it was too short to keep (after trimming a death). `extra`: more fields to keep
    with it (an own lesson's source recording)."""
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
        **(extra or {}),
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
    """Places along the owner's lessons, for training to start attempts there: {level: [[x, state],
    ...]}. From the save points the build keeps every second of each lesson (#76); before the
    first build with them, where each lesson began."""
    d = lessons_dir or LESSONS_DIR
    try:
        with np.load(d / STARTS) as z:
            levels, xs, offs, blob = z["level"], z["x"], z["offset"], z["blob"]
        out: dict[str, list[list]] = {}
        for i, (lv, x) in enumerate(zip(levels, xs)):
            out.setdefault(str(lv), []).append([int(x), blob[offs[i] : offs[i + 1]].tobytes()])
        if out:
            return out
    except (OSError, KeyError, ValueError):
        pass
    out = {}
    for rec in reversed(listing(lessons_dir)):  # newest first
        lv = rec["level"]
        if len(out.setdefault(lv, [])) >= per_level:
            continue
        _, state = load(rec["id"], lessons_dir)
        out[lv].append([rec["start_x"], state])
    return out


# --- lessons -> training examples (needs an emulator: run as its own process) ---------


def examples(rec: dict, state: bytes, starts: list | None = None):
    """Play a lesson back from its state and yield (frames stack, hands, move, x) every 4 frames.
    With `starts`, also keep [x, state] every second where Mario stands alive on the lesson's
    level: places training can start from."""
    import stable_retro as retro

    from . import romcheck
    from .preprocess import button_array
    from .ram import OPER_TASK, PLAYER_STATE, read_state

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
        stack, hands, danger = FrameStack(), HeldTracker(), DangerSense()
        frames = stack.reset(env.em.get_screen())
        held = list(replay.expand(rec["frames"]))
        # every frame counts, the last few too (a lesson that ends by going down a pipe ends on
        # the DOWN press, often in a last group shorter than 4 frames)
        last_start = -START_EVERY
        n = 0
        for g in range(0, len(held), FRAME_SKIP):
            group = held[g : g + FRAME_SKIP]
            move = group_action(group)
            r = env.get_ram()
            st = read_state(r)
            if starts is not None and n - last_start >= START_EVERY and st.level == rec["level"]:
                moved = not starts or abs(st.x - starts[-1][0]) >= START_MOVED  # not one per second of standing still
                if moved and r[OPER_TASK] == 3 and r[PLAYER_STATE] == 0x08 and st.on_ground and not (st.dying or st.in_pit):
                    starts.append([st.x, env.em.get_state()])
                    last_start = n
            danger.after(r)
            yield frames, senses(hands, danger), move, st.x
            for h in group:
                frame, *_ = env.step(button_array(h, env.buttons))
                n += 1
            frames = stack.push(frame)
            hands.after(move)
    finally:
        env.close()


def from_recording(rid: str, from_x: int, lessons_dir: Path | None = None, extra: dict | None = None,
                   replays_dir: Path | None = None) -> str:
    """Make a lesson from a recording, starting the first time Mario stands (alive, on the
    ground, in the recording's first level) at or past `from_x`. Needs an emulator: run it as
    its own process (the CLI). Returns the lesson's id."""
    import stable_retro as retro

    from . import romcheck
    from .preprocess import button_array
    from .ram import OPER_TASK, read_state

    rec = replay.load(rid, replays_dir)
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
                           level=st.level, start_x=st.x, end="recording", lessons_dir=lessons_dir, extra=extra)
                if lid is None:
                    raise ValueError(f"from x {st.x} only {rest.count} frames are left: too short for a lesson")
                return lid
            env.step(button_array(h, env.buttons))
        raise ValueError(f"Mario never stood at or past x {from_x} in {first_level} in this recording")
    finally:
        env.close()


# --- its own lessons (#90) -------------------------------------------------------------


def own_dir(lessons_dir: Path | None = None) -> Path:
    return (lessons_dir or LESSONS_DIR) / OWN_DIR


def pick_own(levels: list[str], replays_dir: Path | None = None, per_level: int = OWN_PER_LEVEL) -> dict[str, list[str]]:
    """The network's fastest clears of each level, from training tries that started at the
    level's own start (the recordings training keeps): {level: [recording id, ...]}."""
    from . import romcheck
    from .reward import cleared

    out: dict[str, list[str]] = {}
    for lv in levels:
        recs = [
            r for r in replay.listing(replays_dir)
            if r.get("source") == "training" and r.get("player") == "network" and r.get("level") == lv
            and r.get("state") == romcheck.state_name(lv) and cleared(r.get("reason", ""))
        ]
        out[lv] = [r["id"] for r in sorted(recs, key=lambda r: (r["frame_count"], r["at"]))[:per_level]]
    return out


def refresh_own(levels: list[str], lessons_dir: Path | None = None, replays_dir: Path | None = None,
                make=None, builder=None) -> dict:
    """Keep the network's own lessons in step with its fastest clears: make a lesson from each
    new one, drop those no longer among the fastest (or on a level not trained any more), and
    remake its examples when anything changed. Needs an emulator: run it as its own process.
    (`make` and `builder` stand in for the emulator in tests.)"""
    d = own_dir(lessons_dir)
    make = make or (lambda rid: from_recording(rid, 0, d, extra={"source": "own", "recording": rid},
                                               replays_dir=replays_dir))
    builder = builder or build
    want = {rid for rids in pick_own(levels, replays_dir).values() for rid in rids}
    have = {r.get("recording"): r["id"] for r in listing(d)}
    added, removed, failed = [], [], []
    for rec_id, lid in have.items():
        if rec_id not in want:
            discard(lid, d)
            removed.append(lid)
    for rid in sorted(want - set(have)):
        try:
            added.append(make(rid))
        except (OSError, ValueError, KeyError) as e:
            failed.append(f"{rid}: {e}")
    out = {"own_lessons": len(listing(d)), "added": len(added), "removed": len(removed), "failed": failed}
    if added or removed or not (d / DATASET).exists() or not fits(d / DATASET):
        out["build"] = builder(d)
    return out


def trim_idle(moves: list[int]) -> int:
    """How many moves to drop from a lesson's start: the standing still before Mario first moves.
    (Standing still later is kept: waiting for a lift or a fire bar is part of the lesson.)"""
    i = 0
    while i < len(moves) and moves[i] == 0:
        i += 1
    return i


def build(lessons_dir: Path | None = None) -> dict:
    """Remake runs/lessons/dataset.npz (and starts.npz, the save points along each lesson) from
    every lesson. Returns a summary."""
    d = lessons_dir or LESSONS_DIR
    xs, hs, ys, ls = [], [], [], []
    recs = listing(d)
    kept, skipped, trimmed = [], [], 0
    start_lv, start_x, start_states = [], [], []
    for meta in recs:
        rec, state = load(meta["id"], d)
        starts: list = []
        got = list(examples(rec, state, starts))
        moves = [m for _, _, m, _ in got]
        cut = trim_idle(moves)
        rest = moves[cut:]
        if not rest or sum(m == 0 for m in rest) / len(rest) > MAX_IDLE_SHARE:
            skipped.append(meta["id"])  # mostly standing still: nothing to copy
            continue
        trimmed += cut
        i = len(kept)
        kept.append(meta)
        for frames, hands, move, _x in got[cut:]:
            xs.append(frames)
            hs.append(hands)
            ys.append(move)
            ls.append(i)
        for x, st in starts:
            start_lv.append(meta["level"])
            start_x.append(x)
            start_states.append(st)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "dataset.tmp.npz"
    np.savez_compressed(
        tmp,
        frames=np.array(xs, dtype=np.uint8).reshape(-1, 4, 84, 84),
        held=np.array(hs, dtype=np.float32).reshape(len(hs), -1) if hs else np.zeros((0, SENSES_SIZE), np.float32),
        moves=np.array(ys, dtype=np.int64),
        lesson=np.array(ls, dtype=np.int64),
        # each lesson's level and when it was made: copying favours the level being learned,
        # and newer lessons on it (#76)
        lesson_level=np.array([m["level"] for m in kept], dtype=str),
        lesson_at=np.array([m["at"] for m in kept], dtype=np.float64),
    )
    tmp.replace(d / DATASET)
    offsets = np.cumsum([0] + [len(b) for b in start_states]).astype(np.int64)
    blob = np.frombuffer(b"".join(start_states), dtype=np.uint8) if start_states else np.zeros(0, np.uint8)
    tmp = d / "starts.tmp.npz"
    np.savez(tmp, level=np.array(start_lv, dtype=str), x=np.array(start_x, dtype=np.int64), offset=offsets, blob=blob)
    tmp.replace(d / STARTS)
    return {"lessons": len(kept), "skipped_idle": skipped, "idle_moves_trimmed": trimmed, "examples": len(ys),
            "minutes": round(sum(r["seconds"] for r in kept) / 60, 1), "start_points": len(start_x)}


def fits(path: Path) -> bool:
    """Were these examples made for today's inputs? (The hands input is one wider per move, and
    the danger sense (#93) came after.)"""
    try:
        with np.load(path) as z:
            return z["held"].shape[1] == SENSES_SIZE
    except (OSError, KeyError, ValueError):
        return True  # nothing to remake


class LessonSet:
    """The trainer's side: the examples, a tenth of them held back to measure how closely the
    network copies the owner. With `own`, the network's own lessons' examples too (#90), marked so
    they pull at OWN_WEIGHT and don't count in how closely it copies the owner."""

    def __init__(self, path: Path | None, own: Path | None = None):
        parts = []
        for src, is_own in ((path, False), (own, True)):
            if src is None or not Path(src).exists():
                continue
            if is_own and not fits(Path(src)):
                continue  # made for other moves: the next refresh remakes them (the owner's: see Trainer._study)
            with np.load(src) as z:
                d = {k: z[k] for k in z.files}
            n_lessons = len(d["lesson_level"]) if "lesson_level" in d else (int(d["lesson"].max()) + 1 if len(d["lesson"]) else 0)
            d["_own"] = np.full(n_lessons, is_own)
            parts.append(d)
        frames, held, moves, lesson, levels, ats, own_l = [], [], [], [], [], [], []
        offset = 0
        for d in parts:
            frames.append(d["frames"])
            held.append(d["held"])
            moves.append(d["moves"])
            lesson.append(d["lesson"] + offset)
            n = len(d["_own"])
            levels.append(d["lesson_level"] if "lesson_level" in d else np.full(n, ""))
            ats.append(d["lesson_at"] if "lesson_at" in d else np.zeros(n))
            own_l.append(d["_own"])
            offset += n
        cat = lambda xs, empty: np.concatenate(xs) if xs else empty  # noqa: E731
        self.frames = cat(frames, np.zeros((0, 4, 84, 84), np.uint8))
        self.held = cat(held, np.zeros((0, SENSES_SIZE), np.float32))
        self.moves = cat(moves, np.zeros(0, np.int64))
        self.lesson = cat(lesson, np.zeros(0, np.int64))
        self.lesson_level = cat(levels, np.zeros(0, str))
        self.lesson_at = cat(ats, np.zeros(0))
        self.lesson_own = cat(own_l, np.zeros(0, bool))
        self.lessons = offset
        self.own_lessons = int(self.lesson_own.sum())
        self.own = self.lesson_own[self.lesson] if len(self.lesson) else np.zeros(0, bool)  # per example
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(self.moves))
        cut = max(1, len(idx) // 10) if len(idx) >= 20 else 0
        self.check_idx, self.train_idx = idx[:cut], idx[cut:]
        self._p: np.ndarray | None = None  # sampling weights over train_idx (see focus)

    def __len__(self) -> int:
        return len(self.train_idx)

    def focus(self, frontier: str | None, unlocked: list[str], share: float = 0.6,
              needs: dict[str, float] | None = None) -> None:
        """Copy mostly from the level being learned (`share` of each batch), newer lessons of
        the owner's there up to twice as often as his oldest; the rest from the other unlocked levels,
        split by `needs` (each level's need for practice, #90; else alike); none from levels not
        being trained (#76). Within a level, one of its own examples pulls OWN_WEIGHT against one
        of the owner's (#90)."""
        if not len(self.train_idx) or not len(self.lesson_level):
            self._p = None
            return
        les = self.lesson[self.train_idx]
        lv, at, own = self.lesson_level[les], self.lesson_at[les], self.lesson_own[les]
        others = [u for u in unlocked if u != frontier and (lv == u).any()]
        level_share: dict[str, float] = {}
        if frontier in unlocked and (lv == frontier).any():
            level_share[frontier] = share if others else 1.0
        rest = 1.0 - sum(level_share.values())
        if others:
            raw = {u: max(0.0, (needs or {}).get(u, 1.0)) for u in others}
            total = sum(raw.values()) or float(len(raw))
            for u in others:
                level_share[u] = rest * (raw[u] / total if sum(raw.values()) else 1 / len(raw))
        w = np.zeros(len(lv))
        for u, part in level_share.items():
            on = lv == u
            owners = on & ~own
            raw = np.where(own, OWN_WEIGHT, 1.0)
            if u == frontier and owners.any():
                lo, hi = at[owners].min(), at[owners].max()
                newer = 1.0 + ((at - lo) / (hi - lo) if hi > lo else 1.0)  # 1 (oldest) to 2 (newest)
                raw = np.where(owners, newer, raw)
            raw = np.where(on, raw, 0.0)
            if raw.sum() > 0:
                w += part * raw / raw.sum()
        self._p = w / w.sum() if w.sum() > 0 else None

    def batch(self, rng: np.random.Generator, n: int):
        replace = len(self.train_idx) < n or self._p is not None
        i = rng.choice(self.train_idx, size=min(n, len(self.train_idx)) if not replace else n, replace=replace, p=self._p)
        return self.frames[i], self.held[i], self.moves[i]


def main() -> int:
    ap = argparse.ArgumentParser(description="Teach mode lessons.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("list")
    own = sub.add_parser("own", help="refresh the network's own lessons from its fastest clears (#90)")
    own.add_argument("levels", nargs="+")
    fr = sub.add_parser("from-recording", help="make a lesson from a Hall of Fame recording")
    fr.add_argument("id")
    fr.add_argument("--from-x", type=int, default=0, help="start the lesson where Mario first stands at or past this x")
    args = ap.parse_args()
    if args.cmd == "build":
        print(json.dumps(build()))
    elif args.cmd == "own":
        print(json.dumps(refresh_own(args.levels)))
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
