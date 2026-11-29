"""Where the engine keeps things.

In David's checkout: the repo's own folders (roms/, runs/, engine/integrations/, web/dist/).
In the desktop app for fans (#73) the app's own files are read-only, so it sets MARIO_DATA_DIR
to the fan's data folder and everything the engine writes goes there: the ROM they add, the
emulator's start points, and training's runs.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = ENGINE_DIR.parent
DATA_DIR = Path(os.environ["MARIO_DATA_DIR"]).expanduser() if os.environ.get("MARIO_DATA_DIR") else None

RUNS_DIR = Path(os.environ.get("MARIO_RUNS_DIR") or (DATA_DIR or REPO_DIR) / "runs")
ROMS_DIR = (DATA_DIR / "roms") if DATA_DIR else REPO_DIR / "roms"
BUNDLED_INTEGRATIONS = ENGINE_DIR / "integrations"  # the cartridge descriptions that ship with the engine
CUSTOM_DIR = (DATA_DIR / "integrations") if DATA_DIR else BUNDLED_INTEGRATIONS
WEB_DIST = Path(os.environ.get("MARIO_WEB_DIST") or REPO_DIR / "web" / "dist")


def seed_integrations() -> None:
    """In a data folder: copy the cartridge descriptions (not ROMs or start points) it lacks."""
    if CUSTOM_DIR == BUNDLED_INTEGRATIONS or not BUNDLED_INTEGRATIONS.is_dir():
        return
    for game in BUNDLED_INTEGRATIONS.iterdir():
        if not game.is_dir():
            continue
        dest = CUSTOM_DIR / game.name
        dest.mkdir(parents=True, exist_ok=True)
        for f in game.iterdir():
            if f.suffix in (".json", ".sha") and not (dest / f.name).exists():
                shutil.copy2(f, dest / f.name)
