from mario.players import HumanPlayer, RandomPlayer, clean


def test_clean_drops_unknown_and_opposites():
    assert clean(["A", "TURBO", "LEFT", "RIGHT"]) == frozenset({"A"})
    assert clean(["UP", "DOWN", "B"]) == frozenset({"B"})


def test_human_holds_last_buttons():
    h = HumanPlayer()
    h.set_buttons(["RIGHT", "A"])
    assert h.act(None) == frozenset({"RIGHT", "A"})
    h.set_buttons([])
    assert h.act(None) == frozenset()


def test_random_player_releases_a_between_jumps():
    p = RandomPlayer(seed=1)
    held = [("A" in p.act(None)) for _ in range(2000)]
    assert any(held) and not all(held)
    # every jump ends with at least one frame of A let go before the next one
    assert any(a and not b for a, b in zip(held, held[1:]))


def test_policy_player_decides_every_fourth_frame():
    import numpy as np

    from mario.agent import ActorCritic
    from mario.players import PolicyPlayer
    from mario.preprocess import ACTIONS

    p = PolicyPlayer()
    assert not p.ready
    p.set_weights(ActorCritic().state_dict(), generation=3)
    assert p.ready and p.generation == 3
    frame = np.zeros((224, 240, 3), np.uint8)
    p.reset(frame)
    moves = [p.act(None, frame) for _ in range(8)]
    assert all(m in ACTIONS for m in moves)
    assert moves[0] == moves[1] == moves[2] == moves[3]  # held for the frame skip
