"""The training environment: one emulator, one attempt at a level per episode.

Each training worker process holds one of these (the emulator allows one per process).
The emulator is opened on the first reset, not in the constructor: the vector env builds one
copy in the main process just to read the spaces, and the main process's emulator belongs
to the showcase game.

An episode ends when Mario dies, reaches the flagpole, stops making progress, or runs long.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from . import replay, romcheck
from .preprocess import ACTIONS, FRAME_SKIP, HELD_SIZE, SIZE, STACK, FrameStack, HeldTracker, button_array
from .ram import read_state
from .reward import RewardWeights, score_step

STUCK_STEPS = 150  # decisions (10 s of game time) without beating the attempt's best x
MAX_STEPS = 4000  # decisions per attempt (~4.5 min of game time)


class MarioEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, state: str = romcheck.START_STATE, weights: RewardWeights | None = None):
        super().__init__()
        self.start_state = state
        self.retro_env = None
        self.buttons = None
        self.cartridge_game = None
        self.generation: int | None = None  # set by the trainer, stamped on recordings
        self.recorder = replay.Recorder()
        self.weights = weights or RewardWeights()
        self.stack = FrameStack()
        self.held = HeldTracker()
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.observation_space = gym.spaces.Dict(
            {
                "frames": gym.spaces.Box(0, 255, (STACK, SIZE, SIZE), np.uint8),
                "held": gym.spaces.Box(0.0, 1.0, (HELD_SIZE,), np.float32),
            }
        )
        self._reset_counters()

    def _reset_counters(self):
        self.steps = 0
        self.best_x = 0
        self.since_best = 0
        self.total_reward = 0.0
        self.state = None
        self.start_level = None

    def _open(self):
        status = romcheck.check()
        if not status.ok:
            raise RuntimeError(status.message)
        import stable_retro as retro

        self.retro_env = retro.make(
            status.cartridge.game,
            state=self.start_state,
            inttype=romcheck.inttype(),
            use_restricted_actions=retro.Actions.ALL,
            render_mode="rgb_array",
        )
        self.buttons = self.retro_env.buttons
        self.cartridge_game = status.cartridge.game

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.retro_env is None:
            self._open()
        frame, _ = self.retro_env.reset()
        self._reset_counters()
        self.recorder.clear()
        self.state = read_state(self.retro_env.get_ram())
        self.start_level = self.state.level
        self.held.reset()
        return {"frames": self.stack.reset(frame), "held": self.held.features()}, {}

    def step(self, action: int):
        buttons = ACTIONS[int(action)]
        held = button_array(buttons, self.buttons)
        reward, done, reason, frame = 0.0, False, None, None
        for _ in range(FRAME_SKIP):
            self.recorder.add(buttons)
            frame, _, terminated, truncated, _ = self.retro_env.step(held)
            cur = read_state(self.retro_env.get_ram())
            out = score_step(self.state, cur, self.weights, self.start_level)
            self.state = cur
            reward += out.reward
            if out.done or terminated or truncated:
                done, reason = True, out.reason or "death"
                break
        self.held.after(int(action))
        self.steps += 1
        self.total_reward += reward
        x = self.state.x
        if x > self.best_x:
            self.best_x, self.since_best = x, 0
        else:
            self.since_best += 1
        truncated = False
        if not done and self.since_best >= STUCK_STEPS:
            truncated, reason = True, "stuck"
        elif not done and self.steps >= MAX_STEPS:
            truncated, reason = True, "timeout"
        info = {}
        if done or truncated:
            rid = ""
            if reason == "flag":  # made it: keep the run so it can be watched again
                rid = replay.save(
                    cartridge=self.cartridge_game,
                    state=self.start_state,
                    recorder=self.recorder,
                    level=self.start_level,
                    distance=self.best_x,
                    reason=reason,
                    source="training",
                    player="network",
                    generation=self.generation,
                )
            info["episode_end"] = {
                "level": self.start_level,
                "distance": self.best_x,
                "end_x": x,
                "reward": round(self.total_reward, 3),
                "steps": self.steps,
                "reason": reason,
                "replay": rid,
            }
        obs = {"frames": self.stack.push(frame), "held": self.held.features()}
        return obs, reward, done, truncated, info

    def close(self):
        if self.retro_env is not None:
            self.retro_env.close()
            self.retro_env = None


def make_env(state: str = romcheck.START_STATE):
    """Factory for the vector env (must be importable from a worker process)."""

    def thunk():
        return MarioEnv(state=state)

    return thunk
