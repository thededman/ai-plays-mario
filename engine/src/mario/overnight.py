"""OVERNIGHT: leave it learning on its own, and see in the morning how far it got (#88).

The owner, Nov 29 2026: "I want to run this over night to see how far this can get on it's own then
repeat until I check in the morning."

While it's on:
- training runs (non-stop tries, whole runs from 1-1) and the coach keeps checking every 5 min;
- the Mac is kept awake (macOS `caffeinate`, for as long as the engine runs);
- a watchdog brings training back if it stops (an error, or anything else), and counts it;
- the report is written to runs/overnight-report.md every 10 minutes and when it is turned off,
  and the viewer shows it: the night's generations, levels unlocked, clear rates then and now,
  the furthest level any try reached, and the best whole run with its splits;
- the coach doesn't check in (nobody is there to answer): where it asked for help goes in the
  report instead, with how many tries got there and past, and the top spot becomes one check-in
  when the night ends (#90).

It is remembered across an engine restart (runs/overnight.json), so it carries on.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import subprocess
import threading
import time
from collections import Counter
from pathlib import Path

from .store import RUNS_DIR

STATE_FILE = "overnight.json"
REPORT_FILE = "overnight-report.md"
CHECK_EVERY = 30.0  # seconds between the watchdog's looks
REPORT_EVERY = 600.0  # seconds between writing the report
MIN_RATE_RUNS = 20  # a clear rate from fewer runs than this (just after a restart) isn't shown (#90)
HELP_SPOTS = 3  # places in the report where it wants the owner's help
SPOT = 128  # px: asks this close together are one place
PAST = 64  # px: a try "got past" a place when it went this far beyond it
HELP_EVERY = 60.0  # seconds the help spots are kept before looking again (the database is big)
_ASKED = re.compile(r"lesson at (\d+-\d+) x (\d+)")


def _clock(seconds: float) -> str:
    h, m = divmod(int(seconds) // 60, 60)
    return f"{h}:{m:02d}"


def snapshot(training: dict) -> dict:
    """What to compare against in the morning."""
    levels = training.get("levels") or {}
    return {
        "generation": training.get("generation", 0),
        "unlocked": list(training.get("unlocked") or []),
        "reached": training.get("reached"),
        "clear_rates": {lv: (None if st.get("rate_runs") is not None and st["rate_runs"] < MIN_RATE_RUNS
                             else st.get("clear_rate")) for lv, st in levels.items()},
        "best_whole_run": training.get("best_whole_run"),
        "whole_runs": training.get("whole_runs", 0),
        "respawn": training.get("respawn") or {},  # tries from each level's halfway respawn (#111)
    }


class Overnight:
    def __init__(self, trainer, coach=None, runs_dir: Path | None = None):
        self.trainer, self.coach = trainer, coach
        self.dir = runs_dir or RUNS_DIR
        self.on = False
        self.started_at: float | None = None
        self.start: dict | None = None
        self.restarts: list[float] = []
        self.stopped_at: float | None = None
        self._awake: subprocess.Popen | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_report = 0.0
        self._help: tuple[float, list[dict]] = (0.0, [])
        self._load()

    # --- on and off ------------------------------------------------------------------

    def turn_on(self) -> None:
        if self.on:
            return
        self.on, self.started_at, self.stopped_at = True, time.time(), None
        self.start = snapshot(self.trainer.snapshot())
        self.restarts = []
        self._save()
        self._quiet(True)
        self._go()

    def turn_off(self) -> None:
        if not self.on:
            return
        self.on, self.stopped_at = False, time.time()
        self._sleep_allowed()
        self._save()
        self._quiet(False)
        spots = self.help_spots(fresh=True)
        self.write_report()
        if spots and self.coach is not None:  # the morning's one check-in: where it needs him most
            top = spots[0]
            self.coach.check_in(top["level"], top["x"],
                                f"Overnight I asked {top['asks']} times for help here: "
                                f"{top['passed']:,} of {top['reached']:,} tries got past it.")

    def resume(self) -> None:
        """The engine started with OVERNIGHT on (it was restarted in the night): carry on. (The
        engine resumes training itself once the cartridge is in; the watchdog makes sure.)"""
        if self.on:
            self._quiet(True)
            self._go(start_training=False)

    def _go(self, start_training: bool = True) -> None:
        if start_training:
            self.trainer.start()
        self._keep_awake()
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._watch, name="overnight", daemon=True)
            self._thread.start()

    def close(self) -> None:
        """The engine is shutting down: let the Mac sleep again (OVERNIGHT stays remembered)."""
        self._stop.set()
        self._sleep_allowed()
        if self.on:
            self.write_report()

    def _quiet(self, on: bool) -> None:
        if self.coach is not None:
            self.coach.quiet = on

    # --- where it wants help (#90) ----------------------------------------------------------

    def _asks(self) -> list[tuple[str, int]]:
        """(level, x) of each lesson the coach asked for tonight, from its notes file."""
        if self.started_at is None:
            return []
        end = self.stopped_at or time.time()
        path = getattr(self.coach, "notes_path", None) or self.dir / "coach.jsonl"
        out = []
        try:
            lines = Path(path).read_text().splitlines()
        except OSError:
            return []
        for line in lines:
            try:
                note = json.loads(line)
            except ValueError:
                continue
            if not self.started_at <= note.get("at", 0) <= end:
                continue
            for a in note.get("actions") or []:
                if a.get("type") != "ask_lesson" or not a.get("ok"):
                    continue
                if a.get("level") and isinstance(a.get("x"), int):
                    out.append((a["level"], a["x"]))
                elif m := _ASKED.search(a.get("result", "")):
                    out.append((m.group(1), int(m.group(2))))
        return out

    def help_spots(self, fresh: bool = False) -> list[dict]:
        """The places it asked for help most tonight, each with how many tries reached it and how
        many got past it: [{level, x, asks, reached, passed}]. Looked up at most once a minute."""
        at, spots = self._help
        if not fresh and time.time() - at < HELP_EVERY:
            return spots
        spots = self._find_help()
        self._help = (time.time(), spots)
        return spots

    def _find_help(self) -> list[dict]:
        asks = self._asks()
        if not asks:
            return []
        places = Counter((lv, x // SPOT) for lv, x in asks)
        spots = []
        for (lv, b), n in places.most_common(HELP_SPOTS):
            x = Counter(x for l2, x in asks if l2 == lv and x // SPOT == b).most_common(1)[0][0]
            reached, passed = self._tries_past(lv, x)
            spots.append({"level": lv, "x": x, "asks": n, "reached": reached, "passed": passed})
        return spots

    def _tries_past(self, level: str, x: int) -> tuple[int, int]:
        end = self.stopped_at or time.time()
        try:
            db = sqlite3.connect(f"file:{self.dir / 'mario.db'}?mode=ro", uri=True)
            try:
                row = db.execute(
                    "SELECT SUM(distance >= ?), SUM(distance > ?) FROM episodes WHERE level = ? AND at BETWEEN ? AND ?",
                    (x - PAST, x + PAST, level, self.started_at, end),
                ).fetchone()
            finally:
                db.close()
        except sqlite3.Error:
            return 0, 0
        return int(row[0] or 0), int(row[1] or 0)

    # --- keeping the Mac awake -------------------------------------------------------------

    def _keep_awake(self) -> None:
        """macOS: `caffeinate` keeps the Mac from sleeping (on mains power) while this engine
        runs. Elsewhere, nothing: the power settings decide."""
        if self._awake and self._awake.poll() is None:
            return
        tool = shutil.which("caffeinate")
        if tool:
            self._awake = subprocess.Popen([tool, "-ims", "-w", str(os.getpid())])

    def _sleep_allowed(self) -> None:
        if self._awake and self._awake.poll() is None:
            self._awake.terminate()
        self._awake = None

    @property
    def awake(self) -> bool:
        return bool(self._awake and self._awake.poll() is None)

    # --- the watchdog ---------------------------------------------------------------------

    def _watch(self) -> None:
        while not self._stop.wait(CHECK_EVERY):
            if not self.on:
                return
            self.check()
            if time.time() - self._last_report >= REPORT_EVERY:
                self.write_report()

    def check(self) -> bool:
        """Training stopped (an error, a crash, paused by something other than the owner)? Start it
        again. True when it did."""
        t = self.trainer
        alive = bool(t._thread and t._thread.is_alive())
        status = t.progress.status
        if alive and status not in ("error", "paused", "idle"):
            return False
        t.start()  # (the owner's own PAUSE turns OVERNIGHT off first; see server.handle)
        self.restarts.append(time.time())
        self._save()
        return True

    # --- the report -----------------------------------------------------------------------

    def report(self) -> dict | None:
        """The night so far (or the last one), for the viewer."""
        if self.started_at is None:
            return None
        now = snapshot(self.trainer.snapshot())
        start = self.start or {}
        end = self.stopped_at or time.time()
        rates = {}
        for lv in sorted(set(now["clear_rates"]) | set(start.get("clear_rates") or {}), key=_level_key):
            rates[lv] = [(start.get("clear_rates") or {}).get(lv), now["clear_rates"].get(lv)]
        return {
            "on": self.on,
            "started_at": self.started_at,
            "hours": round((end - self.started_at) / 3600, 2),
            "generations": now["generation"] - start.get("generation", now["generation"]),
            "unlocked_start": start.get("unlocked", []),
            "unlocked_now": now["unlocked"],
            "reached_start": start.get("reached"),
            "reached_now": now["reached"],
            "clear_rates": rates,  # level -> [at the start, now]
            "best_whole_run": now["best_whole_run"],
            "best_whole_run_start": start.get("best_whole_run"),
            "whole_runs": now["whole_runs"] - start.get("whole_runs", 0),
            "restarts": len(self.restarts),
            "awake": self.awake,
            "help": self.help_spots(),  # where it wants the owner's help (#90)
            "respawn": now["respawn"],
            "file": str(self.dir / REPORT_FILE),
        }

    def write_report(self) -> None:
        """runs/overnight-report.md: the same report, to read in the morning."""
        r = self.report()
        self._last_report = time.time()
        if not r:
            return
        started = time.strftime("%a %b %d, %H:%M", time.localtime(r["started_at"]))
        lines = [
            "# Overnight report",
            "",
            f"Started {started}; {'still running' if r['on'] else 'stopped'} after {_clock(r['hours'] * 3600)} "
            f"(hours:minutes), {r['generations']:,} generations.",
            "",
            f"- Levels being trained: {', '.join(r['unlocked_start']) or '-'} → {', '.join(r['unlocked_now'])}",
            f"- Furthest level any try reached: {r['reached_start'] or '-'} → {r['reached_now']}",
            f"- Whole runs from 1-1 tonight: {r['whole_runs']:,}",
            f"- Training restarted by the watchdog: {r['restarts']} time{'' if r['restarts'] == 1 else 's'}",
            *respawn_lines(r.get("respawn") or {}),
            "",
            "| Level | Clear rate at the start | Now |",
            "|---|---:|---:|",
        ]
        for lv, (a, b) in r["clear_rates"].items():
            lines.append(f"| {lv} | {'-' if a is None else f'{a}%'} | {'-' if b is None else f'{b}%'} |")
        best = r["best_whole_run"]
        lines += ["", "## Best whole run from 1-1", ""]
        if best:
            lines.append(f"{best['cleared']} levels cleared, reached {best['level']} x {best['x']}, "
                         f"{best['seconds']} s, generation {best['generation']}.")
            if best.get("splits"):
                lines += ["", "| Level | Split (s) |", "|---|---:|"] + [f"| {lv} | {s} |" for lv, s in best["splits"]]
        else:
            lines.append("None yet.")
        lines += ["", "## Where it wants your help", ""]
        if r["help"]:
            lines += ["| Level | Place | Asked | Tries that got there | Got past |", "|---|---:|---:|---:|---:|"]
            lines += [f"| {h['level']} | x {h['x']:,} | {h['asks']} | {h['reached']:,} | {h['passed']:,} |" for h in r["help"]]
            lines += ["", "Press TRAIN on the first one to show it how."]
        else:
            lines.append("It didn't ask for help tonight.")
        try:
            (self.dir / REPORT_FILE).write_text("\n".join(lines) + "\n")
        except OSError:
            pass

    # --- remembered across engine restarts --------------------------------------------------

    def _save(self) -> None:
        d = {"on": self.on, "started_at": self.started_at, "stopped_at": self.stopped_at,
             "start": self.start, "restarts": self.restarts}
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            (self.dir / STATE_FILE).write_text(json.dumps(d))
        except OSError:
            pass

    def _load(self) -> None:
        try:
            d = json.loads((self.dir / STATE_FILE).read_text())
        except (OSError, ValueError):
            return
        self.on = bool(d.get("on"))
        self.started_at, self.stopped_at = d.get("started_at"), d.get("stopped_at")
        self.start, self.restarts = d.get("start"), list(d.get("restarts") or [])


def respawn_lines(respawn: dict) -> list[str]:
    """The report's line on respawn starts (#111): per level, where the game puts Mario back, how
    many tries started there since the engine started, and how often they clear the level."""
    if not respawn:
        return []
    parts = [f"{lv} from x {r.get('x') or 0:,}: {r.get('tries', 0):,} tries, clearing {r.get('clear_rate')}%"
             for lv, r in sorted(respawn.items(), key=lambda kv: _level_key(kv[0]))]
    return ["- Tries from where the game puts Mario back after a death: " + "; ".join(parts)]


def _level_key(level: str) -> tuple:
    w, s = level.split("-")
    return int(w), int(s)
