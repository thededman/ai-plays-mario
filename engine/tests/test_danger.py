"""The danger sense (#93): where the nearest enemies are, and how they move, read from RAM."""
import numpy as np
import torch

from mario import lessons
from mario.agent import ActorCritic, grow
from mario.preprocess import ACTIONS, DANGER_SIZE, HELD_SIZE, SENSES_SIZE, DangerSense
from mario.ram import read_enemies


def ram_with(mario=(1, 100, 176), enemies=()):
    """A fake 2 KB of RAM: Mario at (page, x on page, y), enemies as (slot, kind, page, x, y)."""
    r = np.zeros(2048, np.uint8)
    r[0x6D], r[0x86], r[0xCE], r[0xB5] = mario[0], mario[1], mario[2], 1
    for slot, kind, page, x, y in enemies:
        r[0x0F + slot], r[0x16 + slot], r[0x6E + slot], r[0x87 + slot] = 1, kind, page, x
        r[0xB6 + slot], r[0xCF + slot] = 1, y
    return r


def test_it_reads_enemies_and_leaves_out_lifts_and_empty_slots():
    r = ram_with(enemies=[(0, 0x06, 1, 200, 176), (2, 0x0B, 4, 10, 100), (3, 0x24, 1, 150, 120)])
    r[0x0F + 4] = 0  # slot 4 empty
    got = read_enemies(r)
    assert [(e.slot, e.kind, e.x, e.y) for e in got] == [(0, 0x06, 456, 176), (2, 0x0B, 1034, 100)]


def test_nearest_first_with_place_and_motion():
    d = DangerSense()
    far, near = (0, 0x0B, 2, 0, 100), (1, 0x07, 1, 140, 150)  # a Cheep-cheep far right, a Blooper near
    d.after(ram_with(enemies=[far, near]))
    v = d.features()
    assert v.shape == (DANGER_SIZE,) and d.count == 2
    assert v[0] == 1 and np.isclose(v[1], 40 / 128) and np.isclose(v[2], -26 / 128)  # the Blooper first
    assert v[3] == 0 and v[4] == 0  # no motion seen yet
    assert v[5] == 1 and v[6] == 1  # the Cheep-cheep, 412 px right: clipped
    near2 = (1, 0x07, 1, 132, 142)  # the Blooper came 8 px left and 8 up
    d.after(ram_with(enemies=[far, near2]))
    v = d.features()
    assert np.isclose(v[3], -8 / 16) and np.isclose(v[4], -8 / 16)
    assert not v[10:].any()  # only two enemies


def test_no_enemies_means_all_zeros_and_reset_forgets_motion():
    d = DangerSense()
    d.after(ram_with(enemies=[(0, 0x06, 1, 150, 176)]))
    d.reset()
    assert not d.features().any() and d.count == 0
    d.after(ram_with(enemies=[(0, 0x06, 1, 130, 176)]))
    assert d.features()[3] == 0  # not a 20 px move: it hasn't seen it before this reset


def test_a_v4_network_grows_and_plays_exactly_as_before():
    torch.manual_seed(0)
    v4 = ActorCritic()
    sd = v4.state_dict()
    sd["body.0.weight"] = torch.randn(512, 64 * 7 * 7 + HELD_SIZE) * 0.01  # v4: no danger columns
    new = ActorCritic()
    new.load_state_dict(grow(sd, len(ACTIONS)))
    frames = torch.randint(0, 255, (3, 4, 84, 84), dtype=torch.uint8)
    hands = torch.rand(3, HELD_SIZE)
    danger = torch.rand(3, DANGER_SIZE) * 2 - 1
    # what the v4 network would say, computed by hand
    seen = new.eyes(frames.float() / 255)
    h = torch.relu(torch.cat([seen, hands], 1) @ sd["body.0.weight"].T + sd["body.0.bias"])
    old_logits = h @ sd["actor.weight"].T + sd["actor.bias"]
    logits, _ = new(frames, torch.cat([hands, danger], 1))
    assert torch.allclose(logits, old_logits, atol=1e-5)  # the danger changes nothing until it learns


def test_lessons_made_without_the_danger_sense_are_remade(tmp_path):
    old = tmp_path / "old.npz"
    np.savez(old, held=np.zeros((2, HELD_SIZE), np.float32))
    new = tmp_path / "new.npz"
    np.savez(new, held=np.zeros((2, SENSES_SIZE), np.float32))
    assert not lessons.fits(old) and lessons.fits(new)
