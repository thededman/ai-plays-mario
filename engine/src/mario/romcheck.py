"""Find David's ROM in roms/, check it is a cartridge the engine knows, and install it.

    uv run python -m mario.romcheck

Two cartridges are known:

- the plain release, "Super Mario Bros. (World)": stable-retro's own integration, with its
  own level start points;
- the "Super Mario Bros. + Duck Hunt" two-game cartridge (David's dump): our integration in
  engine/integrations/. It boots to a game menu, so the level 1-1 start point is made here,
  by driving the menu and the title screen once and saving the emulator's state.

Hashes are SHA-1 of the file without its 16-byte iNES header, as stable-retro computes them.
The ROM and the saved states stay on this Mac (gitignored).
"""

from __future__ import annotations

import gzip
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parents[2]
ROMS_DIR = ENGINE_DIR.parent / "roms"
CUSTOM_DIR = ENGINE_DIR / "integrations"
START_STATE = "Level1-1"


@dataclass(frozen=True)
class Cartridge:
    game: str
    label: str
    custom: bool  # our integration (engine/integrations) rather than stable-retro's own


PLAIN = Cartridge("SuperMarioBros-Nes-v0", "Super Mario Bros. (World)", custom=False)
COMBO = Cartridge("SuperMarioBrosDuckHunt-Nes", "Super Mario Bros. + Duck Hunt", custom=True)
CARTRIDGES = (PLAIN, COMBO)


@dataclass
class RomStatus:
    ok: bool
    message: str
    cartridge: Cartridge | None = None


def nes_sha1(data: bytes) -> str:
    """SHA-1 of a .nes file's body, as the emulator computes it (header skipped)."""
    return hashlib.sha1(data[16:]).hexdigest()


def _retro():
    import stable_retro as retro

    retro.data.Integrations._init()
    if str(CUSTOM_DIR) not in retro.data.Integrations.CUSTOM_PATHS:
        retro.data.Integrations.add_custom_path(str(CUSTOM_DIR))
    return retro


def inttype():
    return _retro().data.Integrations.ALL


def game_dir(cart: Cartridge) -> Path:
    if cart.custom:
        return CUSTOM_DIR / cart.game
    retro = _retro()
    return Path(retro.data.get_file_path(cart.game, "rom.sha", inttype=retro.data.Integrations.STABLE)).parent


def expected_hashes(cart: Cartridge) -> set[str]:
    text = (game_dir(cart) / "rom.sha").read_text()
    return {line.strip() for line in text.splitlines() if line.strip()}


def is_ready(cart: Cartridge) -> bool:
    d = game_dir(cart)
    return (d / "rom.nes").exists() and (d / f"{START_STATE}.state").exists()


def find_roms(roms_dir: Path = ROMS_DIR) -> list[Path]:
    if not roms_dir.is_dir():
        return []
    return sorted(p for p in roms_dir.iterdir() if p.suffix.lower() == ".nes")


def identify(data: bytes) -> Cartridge | None:
    sha = nes_sha1(data)
    return next((c for c in CARTRIDGES if sha in expected_hashes(c)), None)


def install(cart: Cartridge, data: bytes) -> None:
    (game_dir(cart) / "rom.nes").write_bytes(data)
    if cart.custom and not (game_dir(cart) / f"{START_STATE}.state").exists():
        make_start_state(cart)


def make_start_state(cart: Cartridge, max_frames: int = 3000) -> None:
    """Boot the cartridge, pick Super Mario Bros on its menu, start a 1-player game, and save
    the state on the first frame Mario can move in 1-1."""
    import numpy as np

    from . import ram

    retro = _retro()
    env = retro.make(
        cart.game,
        state=retro.State.NONE,
        inttype=inttype(),
        use_restricted_actions=retro.Actions.ALL,
        render_mode="rgb_array",
    )
    try:
        env.reset()
        start = np.array([1 if b == "START" else 0 for b in env.buttons], np.int8)
        idle = np.zeros(len(env.buttons), np.int8)
        for frame in range(max_frames):
            r = env.get_ram()
            in_level = r[ram.OPER_MODE] == 1 and r[ram.OPER_TASK] == 3 and r[ram.PLAYER_STATE] == 0x08
            if in_level:
                state = env.em.get_state()
                with gzip.open(game_dir(cart) / f"{START_STATE}.state", "wb") as f:
                    f.write(state)
                return
            # Tap START every 40 frames: it moves the game menu on to Super Mario Bros, then
            # starts a 1-player game once the title screen is listening.
            env.step(start if frame % 40 < 2 else idle)
        raise RuntimeError("Could not reach level 1-1 from the cartridge's menu.")
    finally:
        env.close()


def check(roms_dir: Path = ROMS_DIR) -> RomStatus:
    """Make sure a known cartridge is installed in the emulator, installing it from roms/ if needed."""
    for cart in CARTRIDGES:
        if is_ready(cart):
            return RomStatus(True, f"Cartridge in: {cart.label}.", cart)
    roms = find_roms(roms_dir)
    if not roms:
        return RomStatus(False, f"No .nes file in {roms_dir}. Copy your own Super Mario Bros. ROM there.")
    for rom in roms:
        data = rom.read_bytes()
        cart = identify(data)
        if cart:
            install(cart, data)
            return RomStatus(True, f"Cartridge in: {cart.label} (from {rom.name}).", cart)
    names = ", ".join(r.name for r in roms)
    known = " or ".join(c.label for c in CARTRIDGES)
    return RomStatus(False, f"{names}: not a cartridge the engine knows. It needs {known}.")


def main() -> int:
    status = check()
    print(status.message)
    return 0 if status.ok else 1


if __name__ == "__main__":
    sys.exit(main())
