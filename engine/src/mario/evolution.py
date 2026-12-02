"""Evolution video (#121): a YouTube-ready MP4 of how the network learned a level, in one click.

Three of the level's saved clears play side by side: its first clear, one from the generations
between, and its fastest, each with its generation and time. Below them, the learning curve from
the episode history: how often full runs cleared the level, generation by generation. A title card
before and an end card after. 1920x1080, 60 frames a second, and no sound: game music is what
gets a video claimed on YouTube, so it is left out.

Recordings hold buttons only, so each clear is played back in an emulator (one per process: run
this as a child process, as the server does).

    uv run python -m mario.evolution 1-1
"""

from __future__ import annotations

import math
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from . import ghosts, replay
from .store import RUNS_DIR

W, H = 1920, 1080
FPS = 60
SCALE = 2  # the 240x224 game picture, doubled (nearest neighbour): 480x448
PANEL_W, PANEL_H = 240 * SCALE, 224 * SCALE
GAP = 80
PANELS_X = (W - 3 * PANEL_W - 2 * GAP) // 2
PANELS_Y = 170
CHART = (PANELS_X, 700, W - PANELS_X, 990)  # left, top, right, bottom
CARD_SECONDS = 3
HOLD_SECONDS = 2  # the last frames stay on screen after the slowest clear ends
REPO = "github.com/thededman/ai-plays-mario"

# The cabinet's colours (web/src/index.css)
VOID, INK, DIM = (11, 10, 15), (233, 228, 216), (140, 135, 152)
AMBER, PHOSPHOR, CYAN, RED = (255, 179, 71), (77, 255, 166), (63, 216, 255), (255, 77, 94)
COLOURS = (RED, AMBER, CYAN)  # first clear, between, fastest
FONT_FILES = ("/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/SFNSMono.ttf")


def font(size: int) -> ImageFont.ImageFont:
    for f in FONT_FILES:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


# --- what goes in it ------------------------------------------------------------------------


def pick(recs: list[dict]) -> list[tuple[str, dict]]:
    """The clears to show, as (label, recording): the first clear (oldest generation), the
    fastest, and between them the one nearest the middle generation."""
    if len(recs) < ghosts.MIN_RUNS:
        raise ValueError(f"a video needs at least {ghosts.MIN_RUNS} saved clears, not {len(recs)}")
    first = min(recs, key=lambda r: (r.get("generation") or 0, r["at"]))
    fastest = min(recs, key=lambda r: (r["frame_count"], -(r.get("generation") or 0)))
    out = [("FIRST CLEAR", first)]
    rest = [r for r in recs if r["id"] not in (first["id"], fastest["id"])]
    if rest:
        lo, hi = first.get("generation") or 0, fastest.get("generation") or 0
        mid = (lo + hi) / 2
        out.append(("ON THE WAY", min(rest, key=lambda r: abs((r.get("generation") or 0) - mid))))
    if fastest["id"] != first["id"]:
        out.append(("FASTEST", fastest))
    return out


def curve(level: str, db_path: Path | None = None, buckets: int = 120) -> dict:
    """How often full runs cleared the level, by generation, and how far its first generation got.
    Buckets are even on a log scale: most of the learning happens in the first few hundred
    generations (1-1 went from 15% to 90% by about 500, of 62,000), which an even scale squeezes
    into a sliver."""
    db = sqlite3.connect(db_path or RUNS_DIR / "mario.db")
    try:
        rows = db.execute(
            "SELECT generation, reason = 'flag', distance FROM episodes WHERE level = ? AND practice = 0 ORDER BY generation",
            (level,),
        ).fetchall()
    finally:
        db.close()
    if not rows:
        return {"points": [], "first_gen": None, "first_best": None}
    g0, g1 = rows[0][0], rows[-1][0]
    lo, hi = math.log10(max(1, g0)), math.log10(max(g1, g0 + 1))
    width = (hi - lo) / buckets
    sums: dict[int, list[int]] = {}
    for gen, flag, _ in rows:
        b = sums.setdefault(min(buckets - 1, int((math.log10(max(1, gen)) - lo) / width)), [0, 0])
        b[0] += flag
        b[1] += 1
    points = [(10 ** (lo + (b + 0.5) * width), 100 * c / n) for b, (c, n) in sorted(sums.items()) if n >= 5]
    first_best = max(d for gen, _, d in rows if gen == g0)
    return {"points": points, "first_gen": g0, "last_gen": g1, "first_best": first_best}


# --- the pictures -----------------------------------------------------------------------------


def _centre(d: ImageDraw.ImageDraw, y: int, text: str, f, fill) -> None:
    w = d.textlength(text, font=f)
    d.text(((W - w) / 2, y), text, font=f, fill=fill)


def title_card(level: str, picks: list[tuple[str, dict]]) -> Image.Image:
    im = Image.new("RGB", (W, H), VOID)
    d = ImageDraw.Draw(im)
    _centre(d, 330, "AI PLAYS MARIO", font(96), AMBER)
    _centre(d, 480, "A small neural network teaches itself, on one Mac.", font(40), INK)
    gens = " → ".join(f"generation {r.get('generation') or 0:,}" for _, r in picks)
    _centre(d, 600, f"LEVEL {level}: {gens}", font(34), CYAN)
    _centre(d, 680, "No game sound in this video.", font(26), DIM)
    return im


def end_card() -> Image.Image:
    im = Image.new("RGB", (W, H), VOID)
    d = ImageDraw.Draw(im)
    _centre(d, 400, REPO, font(56), AMBER)
    _centre(d, 520, "Open source. Runs locally, coached by a local LLM. Bring your own ROM.", font(32), INK)
    return im


def background(level: str, picks: list[tuple[str, dict]], c: dict) -> Image.Image:
    """Everything that stays still while the clears play: labels, frames, the learning curve."""
    im = Image.new("RGB", (W, H), VOID)
    d = ImageDraw.Draw(im)
    _centre(d, 40, f"AI PLAYS MARIO · LEVEL {level} · HOW IT LEARNED", font(44), AMBER)
    for i, (label, r) in enumerate(picks):
        x = PANELS_X + i * (PANEL_W + GAP)
        col = COLOURS[i] if len(picks) == 3 else (RED, CYAN)[i]
        d.text((x, PANELS_Y - 60), label, font=font(30), fill=col)
        d.text((x, PANELS_Y - 26), f"GEN {r.get('generation') or 0:,} · {r['seconds']:.1f} S", font=font(22), fill=INK)
        d.rectangle((x - 4, PANELS_Y - 4, x + PANEL_W + 3, PANELS_Y + PANEL_H + 3), outline=col, width=4)
    _chart(d, level, picks, c)
    d.text((PANELS_X, H - 50), REPO, font=font(22), fill=DIM)
    return im


def _chart(d: ImageDraw.ImageDraw, level: str, picks, c: dict) -> None:
    left, top, right, bottom = CHART
    d.text((left, top - 44), f"CLEARS OF {level} FROM ITS START, BY GENERATION (LOG SCALE)", font=font(26), fill=INK)
    d.rectangle((left, top, right, bottom), outline=(42, 38, 51), width=2)
    for pct in (25, 50, 75, 100):
        y = bottom - (bottom - top) * pct / 100
        d.line((left, y, right, y), fill=(30, 28, 38), width=1)
        d.text((left - 64, y - 12), f"{pct}%", font=font(18), fill=DIM)
    pts = c.get("points") or []
    if not pts:
        d.text((left + 20, top + 20), "No history for this level.", font=font(22), fill=DIM)
        return
    g0, g1 = max(1, c["first_gen"]), max(c["last_gen"], c["first_gen"] + 1)
    lo, hi = math.log10(g0), math.log10(g1)

    def gx(g: float) -> float:
        return left + (right - left) * (math.log10(max(g0, g)) - lo) / (hi - lo)

    tick = 10
    while tick < g1:  # 10, 100, 1,000...: where each power of ten falls
        if tick > g0:
            x = gx(tick)
            d.line((x, bottom, x, bottom - 8), fill=DIM, width=2)
            d.text((x - d.textlength(f"{tick:,}", font=font(16)) / 2, bottom - 30), f"{tick:,}", font=font(16), fill=DIM)
        tick *= 10

    for i, (label, r) in enumerate(picks):
        col = COLOURS[i] if len(picks) == 3 else (RED, CYAN)[i]
        x = gx(r.get("generation") or g0)
        d.line((x, top, x, bottom), fill=col, width=2)
    line = [(gx(g), bottom - (bottom - top) * p / 100) for g, p in pts]
    if len(line) > 1:
        d.line(line, fill=PHOSPHOR, width=4)
    d.text((left, bottom + 10), f"GEN {g0:,}", font=font(18), fill=DIM)
    end = f"GEN {g1:,}"
    d.text((right - d.textlength(end, font=font(18)), bottom + 10), end, font=font(18), fill=DIM)
    if c.get("first_best") is not None:
        note = f"Generation {g0:,} got as far as x {c['first_best']:,}."
        d.text(((left + right - d.textlength(note, font=font(20))) / 2, bottom + 10), note, font=font(20), fill=DIM)


# --- the video --------------------------------------------------------------------------------


def _clip(rec: dict, out: Path) -> int:
    """Play a clear back into a lossless clip at the game's own size. Returns its frame count."""
    proc, n = None, 0
    try:
        for frame, _ in replay.play_back(rec, tail=0):
            if proc is None:
                h, w = frame.shape[:2]
                proc = subprocess.Popen(
                    ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                     "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-c:v", "ffv1", str(out)],
                    stdin=subprocess.PIPE,
                )
            proc.stdin.write(frame.tobytes())
            n += 1
    finally:
        if proc is not None:
            proc.stdin.close()
            proc.wait()
    if proc is None or proc.returncode != 0:
        raise RuntimeError("ffmpeg could not write a clip")
    return n


def command(parts: dict, lengths: list[int], out: Path) -> list[str]:
    """The ffmpeg command that puts it together: title card, the clears over the background,
    end card. No audio track."""
    main = max(lengths) / FPS + HOLD_SECONDS
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-loop", "1", "-framerate", str(FPS), "-t", f"{CARD_SECONDS}", "-i", str(parts["title"]),
           "-loop", "1", "-framerate", str(FPS), "-t", f"{main:.3f}", "-i", str(parts["background"])]
    for clip in parts["clips"]:
        cmd += ["-i", str(clip)]
    cmd += ["-loop", "1", "-framerate", str(FPS), "-t", f"{CARD_SECONDS}", "-i", str(parts["end"])]
    n = len(parts["clips"])
    chains, last = [], "[1:v]"
    for i, frames in enumerate(lengths):
        hold = main - frames / FPS
        x = PANELS_X + i * (PANEL_W + GAP)
        chains.append(f"[{i + 2}:v]scale={PANEL_W}:{PANEL_H}:flags=neighbor,"
                      f"tpad=stop_mode=clone:stop_duration={hold:.3f}[c{i}]")
        chains.append(f"{last}[c{i}]overlay={x}:{PANELS_Y}:shortest=0[m{i}]")
        last = f"[m{i}]"
    chains.append(f"{last}trim=duration={main:.3f},setsar=1[main]")
    chains.append(f"[0:v]setsar=1[t];[{n + 2}:v]setsar=1[e];[t][main][e]concat=n=3:v=1:a=0,format=yuv420p[out]")
    cmd += ["-filter_complex", ";".join(chains), "-map", "[out]", "-an",
            "-c:v", "libx264", "-crf", "18", "-r", str(FPS), "-movflags", "+faststart", str(out)]
    return cmd


def make(level: str, out: Path | None = None) -> Path:
    recs = ghosts.recordings(level)
    picks = pick(recs)
    c = curve(level)
    out = out or replay.VIDEOS_DIR / f"evolution-{level}-{time.strftime('%Y%m%d-%H%M')}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out.with_name(f".{out.stem}.tmp.mp4")
    with tempfile.TemporaryDirectory(prefix="evolution-") as tmp:
        t = Path(tmp)
        parts = {"title": t / "title.png", "background": t / "background.png", "end": t / "end.png", "clips": []}
        title_card(level, picks).save(parts["title"])
        background(level, picks, c).save(parts["background"])
        end_card().save(parts["end"])
        lengths = []
        for i, (_, r) in enumerate(picks):
            clip = t / f"clip{i}.mkv"
            lengths.append(_clip(replay.load(r["id"]), clip))
            parts["clips"].append(clip)
        res = subprocess.run(command(parts, lengths, tmp_out), capture_output=True, text=True)
        if res.returncode != 0:
            tmp_out.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg could not put the video together: {res.stderr[-500:]}")
    tmp_out.replace(out)
    return out


def latest(level: str, videos_dir: Path | None = None) -> Path | None:
    """The newest evolution video made for a level."""
    found = sorted((videos_dir or replay.VIDEOS_DIR).glob(f"evolution-{level}-*.mp4"))
    return found[-1] if found else None


def main(argv: list[str]) -> int:
    if len(argv) == 1:
        print(make(argv[0]))
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
