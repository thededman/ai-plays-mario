"""OVERNIGHT: leave it learning on its own, and see in the morning how far it got (#88).

David, Nov 29 2026: "I want to run this over night to see how far this can get on it's own then
repeat until I check in the morning."

While it's on:
- training runs (non-stop tries, whole runs from 1-1) and the coach keeps checking every 5 min;
- the Mac is kept awake (macOS `caffeinate`, for as long as the engine runs);
- a watchdog brings training back if it stops (an error, or anything else), and counts it;
- the report is written to runs/overnight-report.md every 10 minutes and when it is turned off,
  and the viewer shows it: the night's generations, levels unlocked, clear rates then and now,
  the furthest level any try reached, and the best whole run with its splits.

It is remembered across an engine restart (runs/overnight.json), so it carries on.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

from .store import RUNS_DIR

STATE_FILE = "overnight.json"
REPORT_FILE = "overnight-report.md"
CHECK_EVERY = 30.0  # seconds between the watchdog's looks
REPORT_EVERY = 600.0  # seconds between writing the report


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
        "clear_rates": {lv: st.get("clear_rate") for lv, st in levels.items()},
        "best_whole_run": training.get("best_whole_run"),
        "whole_runs": training.get("whole_runs", 0),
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
        self._load()

    # --- on and off ------------------------------------------------------------------

    def turn_on(self) -> None:
        if self.on:
            return
        self.on, self.started_at, self.stopped_at = True, time.time(), None
        self.start = snapshot(self.trainer.snapshot())
        self.restarts = []
        self._save()
        self._go()

    def turn_off(self) -> None:
        if not self.on:
            return
        self.on, self.stopped_at = False, time.time()
        self._sleep_allowed()
        self._save()
        self.write_report()

    def resume(self) -> None:
        """The engine started with OVERNIGHT on (it was restarted in the night): carry on. (The
        engine resumes training itself once the cartridge is in; the watchdog makes sure.)"""
        if self.on:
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
        """Training stopped (an error, a crash, paused by something other than David)? Start it
        again. True when it did."""
        t = self.trainer
        alive = bool(t._thread and t._thread.is_alive())
        status = t.progress.status
        if alive and status not in ("error", "paused", "idle"):
            return False
        t.start()  # (David's own PAUSE turns OVERNIGHT off first; see server.handle)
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


def _level_key(level: str) -> tuple:
    w, s = level.split("-")
    return int(w), int(s)
