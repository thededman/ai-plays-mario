"""Read Super Mario Bros' state from the NES's 2 KB of work RAM.

Addresses are the game's well-known RAM map. Everything here works on a plain
sequence of bytes, so it is testable without the emulator.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

WORLD = 0x075F  # 0-based world number
STAGE = 0x075C  # 0-based stage within the world
AREA = 0x0760  # 0-based area (differs from STAGE in levels with a pipe intro)
AREA_POINTER = 0x0750  # which map is loaded: changes for bonus rooms and a level's later parts
OPER_MODE = 0x0770  # 0 title screen, 1 playing, 2 victory, 3 game over
OPER_TASK = 0x0772  # 3 once a level is running
PRELEVEL_TIMER = 0x07A0  # counts down on the "WORLD 1-1" screen before a level
LIVES = 0x075A
COINS = 0x075E
SCREEN_X = 0x03AD  # Mario's x on the screen: his level x less this is the camera's left edge (#120)
PLAYER_STATE = 0x000E  # 0x06 dying, 0x0B dying (after hit), 0x08 normal play
PLAYER_FLOAT = 0x001D  # 0x00 on the ground, 0x01 jumping, 0x02 falling, 0x03 sliding down the flagpole
PAGE = 0x006D  # which 256-pixel screen Mario is on
X_ON_PAGE = 0x0086
Y_VIEWPORT = 0x00B5  # > 1 means Mario is below the bottom of the screen (a pit)
Y_ON_SCREEN = 0x00CE
POWERUP = 0x0756  # 0 small, 1 big, 2 fire
TIME_DIGITS = (0x07F8, 0x07F9, 0x07FA)
SCORE_DIGITS = (0x07DD, 0x07DE, 0x07DF, 0x07E0, 0x07E1, 0x07E2)

# The game's five enemy slots (#93): each slot's byte is at base + slot (0-4).
ENEMY_FLAG = 0x000F  # non-zero: the slot is in use
ENEMY_ID = 0x0016  # what it is (0x06 Goomba, 0x07 Blooper, 0x0A/0x0B Cheep-cheeps, ...)
ENEMY_PAGE = 0x006E
ENEMY_X = 0x0087
ENEMY_Y_HIGH = 0x00B6
ENEMY_Y = 0x00CF
ENEMY_SLOTS = 5
# Slot contents that can't hurt Mario: fireworks, the frenzy controllers (no body of their own),
# lifts and platforms, power-ups, the vine, the flags, the springboard, the retainer.
HARMLESS_IDS = frozenset({0x16, 0x17, 0x18, *range(0x24, 0x2D), 0x2E, 0x2F, 0x30, 0x31, 0x32, 0x34, 0x35})

STATE_DYING = (0x06, 0x0B)
STATE_PIPE = (0x01, 0x02, 0x03)  # climbing a vine, into a sideways pipe, down a pipe
FLOAT_FLAGPOLE = 0x03


def _digits(ram, addrs) -> int:
    value = 0
    for a in addrs:
        value = value * 10 + (int(ram[a]) & 0x0F)
    return value


@dataclass(frozen=True)
class MarioState:
    world: int  # 1-based, as the game shows it
    stage: int  # 1-based
    x: int  # pixels from the level's start
    y: int
    lives: int
    coins: int
    time: int
    score: int
    powerup: int
    dying: bool
    in_pit: bool
    on_flagpole: bool
    on_ground: bool = False
    victory: bool = False  # the game is won (Bowser beaten in 8-4)
    area_ptr: int = 0
    pstate: int = 0x08  # the player's state byte (PLAYER_STATE): 0x08 normal play, see STATE_*

    @property
    def piping(self) -> bool:
        """Going down a pipe, into a sideways one, or up a vine (#78)."""
        return self.pstate in STATE_PIPE

    @property
    def level(self) -> str:
        return f"{self.world}-{self.stage}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["level"] = self.level
        return d


@dataclass(frozen=True)
class Enemy:
    slot: int
    kind: int  # the game's enemy ID
    x: int  # pixels from the level's start, like Mario's
    y: int  # pixels down from the top of the screen (+256 per screen below it)


def read_enemies(ram) -> list[Enemy]:
    """The enemies in play now (#93): what could hurt Mario, not lifts or power-ups."""
    out = []
    for i in range(ENEMY_SLOTS):
        if not int(ram[ENEMY_FLAG + i]):
            continue
        kind = int(ram[ENEMY_ID + i])
        if kind in HARMLESS_IDS:
            continue
        x = int(ram[ENEMY_PAGE + i]) * 256 + int(ram[ENEMY_X + i])
        y = (int(ram[ENEMY_Y_HIGH + i]) - 1) * 256 + int(ram[ENEMY_Y + i])
        out.append(Enemy(i, kind, x, y))
    return out


def mario_y(ram) -> int:
    """Mario's height on the same scale as an enemy's y."""
    return (int(ram[Y_VIEWPORT]) - 1) * 256 + int(ram[Y_ON_SCREEN])


def read_state(ram) -> MarioState:
    return MarioState(
        world=int(ram[WORLD]) + 1,
        stage=int(ram[STAGE]) + 1,
        x=int(ram[PAGE]) * 256 + int(ram[X_ON_PAGE]),
        y=int(ram[Y_ON_SCREEN]),
        lives=int(ram[LIVES]),
        coins=int(ram[COINS]),
        time=_digits(ram, TIME_DIGITS),
        score=_digits(ram, SCORE_DIGITS) * 10,
        powerup=int(ram[POWERUP]),
        dying=int(ram[PLAYER_STATE]) in STATE_DYING,
        in_pit=int(ram[Y_VIEWPORT]) > 1,
        on_flagpole=int(ram[PLAYER_FLOAT]) == FLOAT_FLAGPOLE,
        on_ground=int(ram[PLAYER_FLOAT]) == 0,
        victory=int(ram[OPER_MODE]) == 2,
        area_ptr=int(ram[AREA_POINTER]),
        pstate=int(ram[PLAYER_STATE]),
    )
