"""Recordings of runs: the start point plus the buttons held on every frame.

The emulator is deterministic, so that is all it takes to play a run back exactly, or to turn
it into a video. A recording is a small JSON file in runs/replays/ (gitignored):

    {"id": ..., "cartridge": "SuperMarioBrosDuckHunt-Nes", "state": "Level1-1",
     "frames": [[mask, count], ...], "source": "training" | "screen", ...}

`frames` is run-length encoded: each NES button is one bit of `mask`.

    uv run python -m mario.replay list
    uv run python -m mario.replay video <id>      # writes runs/videos/<id>.mp4
    uv run python -m mario.replay check <id>      # plays it back headless, says where it ends
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path

from .players import NES_BUTTONS
from .store import RUNS_DIR

REPLAYS_DIR = RUNS_DIR / "replays"
VIDEOS_DIR = RUNS_DIR / "videos"
TAIL_FRAMES = 360  # after the last input, keep going 6 s: the flag slide and the walk to the castle
KEEP_FASTEST = 10  # training recordings kept per start point: the fastest ten...
KEEP_LATEST = 10  # ...the latest ten, and the very first


def mask(held) -> int:
    return sum(1 << i for i, b in enumerate(NES_BUTTONS) if b in held)


def unmask(m: int) -> frozenset[str]:
    return frozenset(b for i, b in enumerate(NES_BUTTONS) if m >> i & 1)


class Recorder:
    """Collects the buttons held on each frame, run-length encoded as it goes."""

    def __init__(self):
        self.frames: list[list[int]] = []
        self.count = 0

    def add(self, held) -> None:
        m = mask(held)
        if self.frames and self.frames[-1][0] == m:
            self.frames[-1][1] += 1
        else:
            self.frames.append([m, 1])
        self.count += 1

    def clear(self) -> None:
        self.frames, self.count = [], 0


def expand(frames: list[list[int]]):
    """Yield the buttons held on each frame."""
    for m, n in frames:
        held = unmask(m)
        for _ in range(n):
            yield held


def new_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)


def save(
    *,
    cartridge: str,
    state: str,
    recorder: Recorder,
    level: str,
    distance: int,
    end_level: str | None = None,
    reason: str,
    source: str,
    player: str,
    generation: int | None = None,
    replays_dir: Path | None = None,
) -> str:
    d = replays_dir or REPLAYS_DIR
    d.mkdir(parents=True, exist_ok=True)
    rid = new_id()
    rec = {
        "id": rid,
        "at": time.time(),
        "cartridge": cartridge,
        "state": state,
        "level": level,
        "end_level": end_level or level,
        "distance": distance,
        "reason": reason,
        "source": source,  # training: a background emulator; screen: the live screen
        "player": player,  # network, human or random
        "generation": generation,
        "frame_count": recorder.count,
        "seconds": round(recorder.count / 60, 1),
        "frames": recorder.frames,
    }
    tmp = d / f".{rid}.tmp"
    tmp.write_text(json.dumps(rec, separators=(",", ":")))
    tmp.replace(d / f"{rid}.json")
    return rid


def load(rid: str, replays_dir: Path | None = None) -> dict:
    if not rid.replace("-", "").isalnum():
        raise ValueError("bad recording id")
    return json.loads(((replays_dir or REPLAYS_DIR) / f"{rid}.json").read_text())


def listing(replays_dir: Path | None = None) -> list[dict]:
    """Every recording without its frames, newest first. Empty ones (no frames: #122) are left
    out: there is nothing to play, and as the "fastest" they kept a real one from being kept."""
    d = replays_dir or REPLAYS_DIR
    out = []
    for p in d.glob("*.json") if d.is_dir() else []:
        try:
            rec = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not rec.get("frame_count") or not rec.get("frames"):
            continue
        rec.pop("frames", None)
        rec["video"] = (VIDEOS_DIR / f"{rec['id']}.mp4").exists()
        out.append(rec)
    return sorted(out, key=lambda r: r["at"], reverse=True)


def prune(state: str, replays_dir: Path | None = None, source: str = "training") -> int:
    """Keep the AI's recordings of one start point, from training or from the screen, to the
    first, the fastest and the latest. The owner's own runs are always kept. Returns how many
    were removed."""
    d = replays_dir or REPLAYS_DIR
    recs = [
        r for r in listing(d)
        if r["source"] == source and r["state"] == state and r.get("player") != "human"
    ]
    if len(recs) <= KEEP_FASTEST + KEEP_LATEST + 1:
        return 0
    keep = {min(recs, key=lambda r: r["at"])["id"]}
    keep |= {r["id"] for r in sorted(recs, key=lambda r: r["frame_count"])[:KEEP_FASTEST]}
    keep |= {r["id"] for r in recs[:KEEP_LATEST]}
    removed = 0
    for r in recs:
        if r["id"] not in keep:
            (d / f"{r['id']}.json").unlink(missing_ok=True)
            removed += 1
    return removed


# --- playing back, headless (its own process: one emulator per process) -----------------


def play_back(rec: dict, tail: int = TAIL_FRAMES):
    """Yield (frame, MarioState) for every frame of the recording, then `tail` idle frames."""
    import stable_retro as retro

    from . import romcheck
    from .preprocess import button_array
    from .ram import read_state

    romcheck.check()
    env = retro.make(
        rec["cartridge"],
        state=rec["state"],
        inttype=romcheck.inttype(),
        use_restricted_actions=retro.Actions.ALL,
        render_mode="rgb_array",
    )
    try:
        frame, _ = env.reset()
        idle = frozenset()
        held_iter = expand(rec["frames"])
        for i in range(rec["frame_count"] + tail):
            held = next(held_iter, idle)
            frame, *_ = env.step(button_array(held, env.buttons))
            yield frame, read_state(env.get_ram())
    finally:
        env.close()


def render_video(rid: str, out: Path | None = None, scale: int = 4) -> Path:
    rec = load(rid)
    out = out or VIDEOS_DIR / f"{rid}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.stem}.tmp.mp4")
    proc = None
    try:
        for frame, _ in play_back(rec):
            if proc is None:
                h, w = frame.shape[:2]
                proc = subprocess.Popen(
                    [
                        "ffmpeg", "-y", "-loglevel", "error",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "60", "-i", "-",
                        "-vf", f"scale=iw*{scale}:ih*{scale}:flags=neighbor",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(tmp),
                    ],
                    stdin=subprocess.PIPE,
                )
            proc.stdin.write(frame.tobytes())
    finally:
        if proc is not None:
            proc.stdin.close()
            proc.wait()
    if proc is None or proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("ffmpeg could not write the video")
    tmp.replace(out)
    return out


def check(rid: str) -> dict:
    rec = load(rid)
    flag_at = last = None
    for i, (_, st) in enumerate(play_back(rec, tail=0)):
        last = st
        if flag_at is None and st.on_flagpole:
            flag_at = i
    return {"id": rid, "recorded": rec["reason"], "end_level": last.level, "end_x": last.x, "flag_frame": flag_at}


def main() -> int:
    ap = argparse.ArgumentParser(description="Recordings of runs.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    v = sub.add_parser("video")
    v.add_argument("id")
    c = sub.add_parser("check")
    c.add_argument("id")
    args = ap.parse_args()
    if args.cmd == "list":
        for r in listing():
            print(f"{r['id']}  {r['level']}  {r['reason']:5}  {r['seconds']:6}s  {r['source']:8}  gen {r['generation']}")
    elif args.cmd == "video":
        print(render_video(args.id))
    elif args.cmd == "check":
        print(json.dumps(check(args.id)))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    sys.exit(main())
