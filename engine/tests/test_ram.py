from mario import ram
from mario.ram import read_state


def blank():
    return bytearray(0x800)


def test_level_and_position():
    r = blank()
    r[ram.WORLD], r[ram.STAGE] = 3, 1  # world 4, stage 2
    r[ram.PAGE], r[ram.X_ON_PAGE] = 3, 0x40
    st = read_state(r)
    assert st.level == "4-2"
    assert st.x == 3 * 256 + 0x40


def test_digits_time_and_score():
    r = blank()
    r[0x07F8], r[0x07F9], r[0x07FA] = 3, 9, 8
    for a, d in zip(ram.SCORE_DIGITS, (0, 1, 2, 3, 4, 5)):
        r[a] = d
    st = read_state(r)
    assert st.time == 398
    assert st.score == 123450  # the game's last digit is always 0


def test_dying_pit_and_flagpole():
    r = blank()
    assert not read_state(r).dying
    r[ram.PLAYER_STATE] = 0x0B
    assert read_state(r).dying
    r[ram.Y_VIEWPORT] = 2
    assert read_state(r).in_pit
    r[ram.PLAYER_FLOAT] = 0x03
    assert read_state(r).on_flagpole


def test_to_dict_has_level():
    assert read_state(blank()).to_dict()["level"] == "1-1"
