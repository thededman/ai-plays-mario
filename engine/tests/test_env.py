from mario.env import MarioEnv


def test_constructing_opens_no_emulator():
    # The vector env builds one copy in the main process to read the spaces; it must not take
    # the process's only emulator (the showcase game's).
    env = MarioEnv()
    assert env.retro_env is None
    assert env.observation_space["frames"].shape == (4, 84, 84)
    assert env.observation_space["held"].shape == (14 + 20,)  # the hands, then the danger (#93)
    assert env.action_space.n == 13
    env.close()
