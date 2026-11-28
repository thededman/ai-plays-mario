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


# The way to the end of the game with the warp zones: 1-2's warp to world 4, 4-2's vine warp
# to world 8. Each level gets a start point, so training can practise any of them.
from .reward import ROUTE  # noqa: E402  (one list, shared with the scoring)


def state_name(level: str) -> str:
    return f"Level{level}"


def area_for(world: int, stage: int) -> int:
    """The game's area number for a level (both 1-based in, 0-based out). Levels that open with
    the walk into a pipe (x-2 in worlds 1, 2, 4 and 7) have that scene as an area of its own;
    we start after it, where Mario can move."""
    return stage - 1 + (1 if stage >= 2 and world in (1, 2, 4, 7) else 0)


def missing_route_states(cart: Cartridge) -> list[str]:
    d = game_dir(cart)
    return [lv for lv in ROUTE if not (d / f"{state_name(lv)}.state").exists()]


def make_level_state(cart: Cartridge, level: str, max_frames: int = 4000) -> None:
    """Boot the cartridge, start a 1-player game on `level`, and save the state on the first
    frame Mario can move there.

    START is tapped every 40 frames: on the two-game cartridge it picks Super Mario Bros on the
    menu, then starts a game once the title screen is listening. From the title screen on, the
    level is written into the game's memory every frame, before the game looks up which map to
    load, and the pre-level pause is skipped. (Writing it only after START is too late: the
    level number changes but 1-1's map is drawn.)"""
    import numpy as np

    from . import ram

    world, stage = (int(n) for n in level.split("-"))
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
        mem = env.data.memory
        start = np.array([1 if b == "START" else 0 for b in env.buttons], np.int8)
        idle = np.zeros(len(env.buttons), np.int8)
        for frame in range(max_frames):
            r = env.get_ram()
            in_level = r[ram.OPER_MODE] == 1 and r[ram.OPER_TASK] == 3
            if in_level and r[ram.PLAYER_STATE] == 0x08:
                st = ram.read_state(r)
                if st.level != level:
                    raise RuntimeError(f"Asked for {level}, the game started {st.level}.")
                with gzip.open(game_dir(cart) / f"{state_name(level)}.state", "wb") as f:
                    f.write(env.em.get_state())
                return
            if frame > 60 and not in_level and level != "1-1":
                mem.assign(ram.WORLD, "|u1", world - 1)
                mem.assign(ram.STAGE, "|u1", stage - 1)
                mem.assign(ram.AREA, "|u1", area_for(world, stage))
                mem.assign(ram.PRELEVEL_TIMER, "|u1", 0)
            env.step(start if frame % 40 < 2 else idle)
        raise RuntimeError(f"Could not reach level {level} from the cartridge's menu.")
    finally:
        env.close()


def make_start_state(cart: Cartridge) -> None:
    make_level_state(cart, "1-1")


def make_route_states(cart: Cartridge) -> list[str]:
    """Make any missing route start points. Uses an emulator: run it in a process that has none
    open (the server runs `python -m mario.romcheck` for this before its own opens)."""
    made = []
    for level in missing_route_states(cart):
        make_level_state(cart, level)
        made.append(level)
    return made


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
    if status.ok:
        made = make_route_states(status.cartridge)
        if made:
            print("Start points made for " + ", ".join(made) + ".")
    return 0 if status.ok else 1


if __name__ == "__main__":
    sys.exit(main())
