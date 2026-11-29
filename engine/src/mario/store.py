"""Training history on disk: one SQLite file, runs/mario.db (gitignored).

Everything training writes (history, checkpoints, recordings, videos) goes under RUNS_DIR:
runs/ in the repo, or MARIO_RUNS_DIR if set (test runs use that to stay apart from David's),
or runs/ in the desktop app's data folder (see paths.py).
"""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path

from .paths import RUNS_DIR  # noqa: E402  (kept importable from here)

SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY,
    at REAL NOT NULL,
    run TEXT NOT NULL,          -- the start state trained on, e.g. Level1-1
    generation INTEGER NOT NULL,
    level TEXT NOT NULL,
    distance INTEGER NOT NULL,  -- farthest x reached
    end_x INTEGER NOT NULL,     -- where the attempt ended (where Mario died, if he did)
    reward REAL NOT NULL,
    steps INTEGER NOT NULL,
    reason TEXT NOT NULL,       -- death, flag, stuck or timeout
    practice INTEGER NOT NULL DEFAULT 0  -- the hard spot practised (x), 0 for a full run
);
CREATE INDEX IF NOT EXISTS episodes_run ON episodes(run, generation);
"""


class Store:
    def __init__(self, path: Path | None = None):
        path = path or RUNS_DIR / "mario.db"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript(SCHEMA)
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(episodes)")}
        if "practice" not in cols:  # a history file from before hard-spot practice
            self.db.execute("ALTER TABLE episodes ADD COLUMN practice INTEGER NOT NULL DEFAULT 0")
            self.db.commit()

    def add_episodes(self, run: str, generation: int, episodes: list[dict]) -> None:
        now = time.time()
        self.db.executemany(
            "INSERT INTO episodes (at, run, generation, level, distance, end_x, reward, steps, reason, practice)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (now, run, generation, e["level"], e["distance"], e["end_x"], e["reward"], e["steps"], e["reason"],
                 int(e.get("practice") or 0))
                for e in episodes
            ],
        )
        self.db.commit()

    def recent_full_run_deaths(self, run: str, level: str = "1-1", n: int = 2000) -> list[int]:
        rows = self.db.execute(
            "SELECT end_x FROM episodes WHERE run = ? AND level = ? AND reason IN ('death', 'stuck') AND practice = 0"
            " ORDER BY id DESC LIMIT ?",
            (run, level, n),
        ).fetchall()
        return [r[0] for r in reversed(rows)]

    def count(self, run: str) -> int:
        return self.db.execute("SELECT COUNT(*) FROM episodes WHERE run = ?", (run,)).fetchone()[0]

    def close(self) -> None:
        self.db.close()
