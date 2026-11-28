"""What building this project has cost in Claude tokens, at Claude API prices.

Claude Code keeps a log of every session on this Mac (~/.claude/projects/<folder>/*.jsonl, one
folder per project, subagents in subfolders). Each reply Claude sent carries its token usage:
fresh input, cache writes (5-minute and 1-hour), cache reads, and output. This adds them up for
this project's folders and prices each reply at its model's API rates, so the viewer can show
what the AI cost to build. A subscription pays for it differently; this is what the same work
would cost on the API.

Each release's share is the tokens between its git tag and the one before. The Qwen coach's
tokens are counted too (from runs/coach.jsonl); it runs on this Mac, so they cost nothing.

On a Mac without the session logs (a follower's), the panel says so.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

# $ per million tokens: input, output, 5-minute cache write, 1-hour cache write, cache read.
# Anthropic's API prices, Nov 2026. Longest matching model-name prefix wins.
PRICES: dict[str, tuple[float, float, float, float, float]] = {
    "claude-fable-5-2": (8, 40, 10, 16, 0.20),
    "claude-mythos-5-2": (8, 40, 10, 16, 0.20),
    "claude-fable-5-1": (10, 50, 12.5, 20, 0.25),
    "claude-mythos-5-1": (10, 50, 12.5, 20, 0.25),
    "claude-fable-5": (10, 50, 12.5, 20, 1.00),
    "claude-mythos-5": (10, 50, 12.5, 20, 1.00),
    "claude-opus-5-5": (4, 20, 5, 8, 0.20),
    "claude-opus-5": (5, 25, 6.25, 10, 0.50),
    "claude-opus-4": (5, 25, 6.25, 10, 0.50),  # 4.6, 4.7, 4.8
    "claude-sonnet-5-5": (2, 10, 2.5, 4, 0.10),
    "claude-sonnet-5": (2, 10, 2.5, 4, 0.20),
    "claude-sonnet-4": (3, 15, 3.75, 6, 0.30),
    "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.20, 0.01),
    "claude-haiku-4": (1, 5, 1.25, 2, 0.10),
}
HAIKU_55_LONG = (0.50, 2.50, 0.625, 1.00, 0.05)  # Haiku 5.5 when the prompt is over 100K tokens
FAST = 2.0  # fast mode bills twice the standard rates
REFRESH = 60  # seconds between looks at the logs

CLAUDE_LOGS = Path(os.environ.get("MARIO_CLAUDE_LOGS", "~/.claude/projects")).expanduser()
REPO = Path(__file__).resolve().parents[3]


def project_name() -> str:
    """This repository's folder name, also from a git worktree (where the folder is named otherwise)."""
    if os.environ.get("MARIO_CLAUDE_PROJECT"):
        return os.environ["MARIO_CLAUDE_PROJECT"]
    try:
        common = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True, timeout=5).stdout.strip()
        if common:
            return Path(common).parent.name
    except (OSError, subprocess.SubprocessError):
        pass
    return REPO.name


def price(model: str, usage: dict) -> float:
    """What one reply cost at API prices, in dollars."""
    keys = [k for k in PRICES if model.startswith(k)]
    if not keys:
        return 0.0  # a model with no listed price (e.g. "<synthetic>" placeholder replies)
    rates = PRICES[max(keys, key=len)]
    inp = usage.get("input_tokens", 0) or 0
    out = usage.get("output_tokens", 0) or 0
    read = usage.get("cache_read_input_tokens", 0) or 0
    written = usage.get("cache_creation_input_tokens", 0) or 0
    split = usage.get("cache_creation") or {}
    w1h = split.get("ephemeral_1h_input_tokens", 0) or 0
    w5m = split.get("ephemeral_5m_input_tokens", written - w1h) or 0
    if model.startswith("claude-haiku-5-5") and inp + read + written > 100_000:
        rates = HAIKU_55_LONG
    r_in, r_out, r_5m, r_1h, r_read = rates
    usd = (inp * r_in + out * r_out + w5m * r_5m + w1h * r_1h + read * r_read) / 1e6
    return usd * (FAST if usage.get("speed") == "fast" else 1.0)


def tokens_of(usage: dict) -> dict[str, int]:
    return {
        "input": usage.get("input_tokens", 0) or 0,
        "cache_write": usage.get("cache_creation_input_tokens", 0) or 0,
        "cache_read": usage.get("cache_read_input_tokens", 0) or 0,
        "output": usage.get("output_tokens", 0) or 0,
    }


def _when(ts: str | None) -> float:
    try:
        return datetime.fromisoformat((ts or "").replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def releases(repo: Path = REPO) -> list[dict]:
    """Git tags, oldest first: [{tag, at, title}]."""
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "for-each-ref", "--sort=creatordate",
             "--format=%(refname:short)%09%(creatordate:unix)%09%(contents:subject)", "refs/tags"],
            capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    tags = []
    for line in out.splitlines():
        parts = line.split("\t", 2)
        if len(parts) >= 2 and parts[1].isdigit():
            title = parts[2] if len(parts) > 2 else ""
            title = re.sub(rf"^{re.escape(parts[0])}:\s*", "", title)  # "v0.14.0: warp drill" -> "warp drill"
            tags.append({"tag": parts[0], "at": float(parts[1]), "title": title})
    return tags


class Tally:
    """Reads the session logs as they grow (only the new part of each file) in its own thread."""

    def __init__(self, logs: Path = CLAUDE_LOGS, project: str | None = None, coach_notes: Path | None = None,
                 repo: Path = REPO):
        self.logs, self.repo, self.coach_notes = logs, repo, coach_notes
        self.project = re.sub(r"[^A-Za-z0-9-]", "-", project or project_name())
        self._offsets: dict[Path, int] = {}
        self._partial: dict[Path, str] = {}
        self._replies: dict[tuple, tuple[float, str, dict]] = {}  # (message id, request id) -> (when, model, usage)
        self._summary: dict = {"available": False, "message": "Counting Claude's tokens..."}
        self._lock = threading.Lock()
        self._stop = threading.Event()

    # --- reading ---------------------------------------------------------------------------

    def folders(self) -> list[Path]:
        if not self.logs.is_dir():
            return []
        return sorted(p for p in self.logs.iterdir() if p.is_dir() and (p.name.endswith("-" + self.project)
                                                                         or f"-{self.project}-" in p.name))

    def read(self) -> None:
        for folder in self.folders():
            for f in folder.rglob("*.jsonl"):
                self._read_file(f)

    def _read_file(self, f: Path) -> None:
        start = self._offsets.get(f, 0)
        try:
            size = f.stat().st_size
            if size < start:  # rewritten: read it again
                start, self._partial[f] = 0, ""
            if size == start:
                return
            with f.open("rb") as fh:
                fh.seek(start)
                data = fh.read()
        except OSError:
            return
        self._offsets[f] = start + len(data)
        text = self._partial.get(f, "") + data.decode("utf-8", errors="replace")
        lines = text.split("\n")
        self._partial[f] = lines.pop()  # an unfinished last line waits for the rest
        for line in lines:
            if '"usage"' not in line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            msg = rec.get("message") if isinstance(rec, dict) else None
            if rec.get("type") != "assistant" or not isinstance(msg, dict) or not msg.get("usage"):
                continue
            # A reply is logged once per content block, with the same usage: keep one (the last).
            key = (msg.get("id"), rec.get("requestId"))
            self._replies[key] = (_when(rec.get("timestamp")), msg.get("model") or "", msg["usage"])

    # --- adding up ---------------------------------------------------------------------------

    def summary(self) -> dict:
        with self._lock:
            return self._summary

    def refresh(self) -> dict:
        self.read()
        replies = list(self._replies.values())
        tags = releases(self.repo)
        total = {"input": 0, "cache_write": 0, "cache_read": 0, "output": 0}
        usd = 0.0
        models: dict[str, float] = {}
        per_tag = [{"tag": t["tag"], "title": t["title"], "tokens": 0, "usd": 0.0} for t in tags]
        since = {"tokens": 0, "usd": 0.0}
        bounds = [t["at"] for t in tags]
        for when, model, usage in replies:
            t = tokens_of(usage)
            cost = price(model, usage)
            for k in total:
                total[k] += t[k]
            usd += cost
            models[model] = models.get(model, 0.0) + cost
            n = sum(t.values())
            i = next((j for j, b in enumerate(bounds) if when <= b), None)  # the first release at or after it
            bucket = per_tag[i] if i is not None else since
            bucket["tokens"] += n
            bucket["usd"] += cost
        tokens = sum(total.values())
        summary = {
            "available": bool(replies),
            "message": "" if replies else f"No Claude Code session logs for {self.project} on this Mac.",
            "tokens": tokens,
            "usd": round(usd, 2),
            "parts": total,
            "replies": len(replies),
            "models": {m: round(v, 2) for m, v in sorted(models.items(), key=lambda kv: -kv[1]) if m},
            "latest": _rounded(per_tag[-1]) if per_tag else None,
            "since": _rounded(since),
            "releases": [_rounded(r) for r in per_tag[-12:]],
            "coach": coach_tokens(self.coach_notes) if self.coach_notes else None,
            "at": time.time(),
        }
        with self._lock:
            self._summary = summary
        return summary

    # --- the thread ----------------------------------------------------------------------------

    def start(self) -> None:
        threading.Thread(target=self._run, name="token-tally", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.refresh()
            except Exception as e:  # never take the engine down over a log file
                with self._lock:
                    self._summary = {**self._summary, "message": f"Couldn't count tokens: {e}"}
            self._stop.wait(REFRESH)


def _rounded(r: dict) -> dict:
    return {**r, "usd": round(r["usd"], 2)}


def coach_tokens(notes: Path) -> dict:
    """The Qwen coach's tokens, from its notes (only reviews made since it began counting them)."""
    reviews = counted = tin = tout = 0
    try:
        lines = notes.read_text().splitlines()
    except OSError:
        lines = []
    for line in lines:
        try:
            note = json.loads(line)
        except ValueError:
            continue
        reviews += 1
        t = note.get("tokens")
        if t:
            counted += 1
            tin += t.get("in", 0)
            tout += t.get("out", 0)
    return {"reviews": reviews, "counted": counted, "tokens": tin + tout, "in": tin, "out": tout}
