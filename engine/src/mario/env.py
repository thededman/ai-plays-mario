"""The training environment: one emulator, one attempt at a level per episode.

Each training worker process holds one of these (the emulator allows one per process).
The emulator is opened on the first reset, not in the constructor: the vector env builds one
copy in the main process just to read the spaces, and the main process's emulator belongs
to the showcase game.

An episode ends when Mario dies, reaches the flagpole, stops making progress, or runs long.
"""

from __future__ import annotations

import gzip

import gymnasium as gym
import numpy as np

from . import practice, replay, romcheck
from .preprocess import ACTIONS, FRAME_SKIP, HELD_SIZE, SIZE, STACK, FrameStack, HeldTracker, button_array
from .ram import read_state
from collections import deque

from .reward import RewardWeights, cleared, score_step

LESSON_SHARE = 0.2  # share of attempts on a level started along one of David's lessons
PIPE_AFTER = 200  # px into the level before going down a pipe counts as a choice (#78)
CLAWBACK_STEPS = 15  # a death gives back the new ground of the last second (15 decisions)
LESSON_LEAD = (32, 400)  # lesson starts this far before the hard spot are the ones to practise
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
        # Set by the trainer: which route levels to start attempts on, with weights, and the
        # hard spots to practise in each: {"1-2": {"spots": [[x, deaths]...], "share": 0.5}}.
        self.levels: list[list] | None = None
        self.practice: dict | None = None
        self.waypoints: dict[tuple[str, int], bytes] = {}  # save points: (level, 64-px stretch) -> state
        self._starts: dict[str, bytes] = {}  # each level's start point, read once
        self.lesson_starts: dict[str, list] | None = None  # set by the trainer: {level: [[x, state], ...]}
        self.lesson_share: dict[str, float] | None = None  # set by the trainer: more on the level being learned
        self.from_lesson = False
        self.practice_spot = 0  # the hard spot this attempt practises (0: a full run)
        self.start_x = 0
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
        self.furthest: dict[int, int] = {}  # map (area pointer) -> furthest x this attempt
        self.steps = 0
        self.best_x = 0
        self.since_best = 0
        self.total_reward = 0.0
        self.state = None
        self.start_level = None
        self._recent_ground: deque[float] = deque(maxlen=CLAWBACK_STEPS)
        self._piped = False  # the pipe bonus is paid once an attempt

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

    def _pick_start(self) -> None:
        """Choose this attempt's level from the trainer's list (weighted), or stay on ours."""
        if not self.levels:
            return
        names = [lv for lv, _ in self.levels]
        weights = np.array([w for _, w in self.levels], dtype=np.float64)
        level = names[self.np_random.choice(len(names), p=weights / weights.sum())]
        name = romcheck.state_name(level)
        if name == self.start_state:
            return
        if level not in self._starts:
            path = romcheck.game_dir(romcheck.check().cartridge) / f"{name}.state"
            with gzip.open(path, "rb") as f:
                self._starts[level] = f.read()
        self.retro_env.initial_state = self._starts[level]
        self.start_state = name

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.retro_env is None:
            self._open()
        self._pick_start()
        frame, _ = self.retro_env.reset()
        self._reset_counters()
        self.recorder.clear()
        self.practice_spot = 0
        self.from_lesson = False
        frame = self._maybe_start_at_lesson(frame)
        if not self.from_lesson:
            frame = self._maybe_practise(frame)
        self.state = read_state(self.retro_env.get_ram())
        self.start_x = self.state.x
        self.start_level = self.state.level
        self._start_area = self.state.area_ptr
        self._captured = {self.state.x // practice.WAYPOINT}
        self.held.reset()
        return {"frames": self.stack.reset(frame), "held": self.held.features()}, {}

    def step(self, action: int):
        buttons = ACTIONS[int(action)]
        held = button_array(buttons, self.buttons)
        reward, done, reason, frame = 0.0, False, None, None
        ground = 0.0
        new_ground = False
        for _ in range(FRAME_SKIP):
            self.recorder.add(buttons)
            frame, _, terminated, truncated, _ = self.retro_env.step(held)
            cur = read_state(self.retro_env.get_ram())
            self._capture(cur)
            furthest = self.furthest.get(cur.area_ptr, cur.x if cur.area_ptr != self.state.area_ptr else self.state.x)
            # Down a pipe, into a sideways one, or up a vine: the pipe bonus, once a try (#78). The
            # game says so itself (the player state); a map change alone doesn't (2-1 changes map
            # at x 825 by itself). Only once Mario has got PIPE_AFTER into the level himself: 1-2's
            # opening walk into its pipe isn't a choice.
            new_map = (cur.piping and not self.state.piping and not self._piped
                       and self.best_x - self.start_x >= PIPE_AFTER)
            self._piped = self._piped or new_map
            out = score_step(self.state, cur, self.weights, self.start_level, furthest, new_map)
            if cur.x > furthest:
                new_ground = True
            self.furthest[cur.area_ptr] = max(furthest, cur.x)
            self.state = cur
            reward += out.reward
            ground += out.progress
            if out.done or terminated or truncated:
                done, reason = True, out.reason or "death"
                break
        self._recent_ground.append(ground)
        if reason == "death":
            # The fatal jump earned its own new ground on the way down: give the last second's
            # back, so dying always costs the full death penalty (#76: at 1-3's gap it cost 0.6).
            reward -= sum(self._recent_ground)
        self.held.after(int(action))
        self.steps += 1
        self.total_reward += reward
        x = self.state.x
        self.best_x = max(self.best_x, x)  # furthest on any map, for the numbers
        # "Stuck" counts from the last new ground on the map Mario is on, so a bonus room or a
        # level's later part (where x starts again) isn't mistaken for standing still.
        self.since_best = 0 if new_ground else self.since_best + 1
        truncated = False
        if not done and self.since_best >= STUCK_STEPS:
            # Stuck: no new ground for 10 s. It ends the attempt and costs, so the network learns
            # that standing against a wall is worse than backing up to find a way round.
            done, reason = True, "stuck"
            penalty = self.weights.stuck / self.weights.scale
            reward -= penalty
            self.total_reward -= penalty
        elif not done and self.steps >= MAX_STEPS:
            truncated, reason = True, "timeout"
        info = {}
        if done or truncated:
            rid = ""
            if cleared(reason) and not self.practice_spot:  # made it: keep the run so it can be watched again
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
                "practice": self.practice_spot,
                "from_lesson": self.from_lesson,
                "time_left": self.state.time,  # the game's clock: what a flag's time bonus counts
                "start_x": self.start_x,
                "piped": self._piped,  # went down a pipe (or up a vine) into another map (#78)
            }
        obs = {"frames": self.stack.push(frame), "held": self.held.features()}
        return obs, reward, done, truncated, info


    def _maybe_start_at_lesson(self, frame):
        """Start along one of David's lessons on this level, now and then: what he showed there
        (a tricky jump, a hidden block) gets tried over and over. Mostly just before where
        training keeps dying (#76), so it practises what he did there, not the easy start."""
        level = read_state(self.retro_env.get_ram()).level
        starts = (self.lesson_starts or {}).get(level)
        share = (self.lesson_share or {}).get(level, LESSON_SHARE)
        if not starts or self.np_random.random() >= share:
            return frame
        x, state = self._pick_lesson_start(level, starts)
        self.retro_env.em.set_state(state)
        frame, *_ = self.retro_env.step(np.zeros(len(self.buttons), np.int8))
        self.practice_spot = max(1, int(x))  # counted apart from full runs, like practice
        self.from_lesson = True
        return frame

    def _pick_lesson_start(self, level: str, starts: list) -> list:
        """A lesson start just before the level's worst hard spot (7 times in 10), else one before
        it, else any."""
        spots = ((self.practice or {}).get(level) or {}).get("spots") or []
        if spots:
            hard = int(max(spots, key=lambda s: s[1])[0])
            lo, hi = hard - LESSON_LEAD[1], hard - LESSON_LEAD[0]
            near = [s for s in starts if lo <= s[0] <= hi]
            before = [s for s in starts if s[0] < hard]
            if near and self.np_random.random() < 0.7:
                return near[self.np_random.integers(len(near))]
            if before:
                return before[self.np_random.integers(len(before))]
        return starts[self.np_random.integers(len(starts))]

    def _maybe_practise(self, frame):
        """Start this attempt before a hard spot, if the trainer asked for practice and the dice
        say so. Returns the frame to start from."""
        plan = (self.practice or {}).get(read_state(self.retro_env.get_ram()).level)
        if not plan or not plan.get("spots") or self.np_random.random() >= plan.get("share", 0):
            return frame
        spots = plan["spots"]
        weights = np.array([n for _, n in spots], dtype=np.float64)
        spot_x = int(spots[self.np_random.choice(len(spots), p=weights / weights.sum())][0])
        level = read_state(self.retro_env.get_ram()).level
        w = practice.pick_waypoint([b for lv, b in self.waypoints if lv == level], spot_x)
        if w is None:
            return frame  # no save point there yet: a full run, which will make some
        self.retro_env.em.set_state(self.waypoints[(level, w)])
        frame, *_ = self.retro_env.step(np.zeros(len(self.buttons), np.int8))
        self.practice_spot = spot_x
        return frame

    def _capture(self, st) -> None:
        """Keep a save point for each 64-px stretch of a level's main map, taken alive and on the
        ground. The newest one wins, so save points follow wherever the network is playing now.
        (Bonus rooms and a level's later maps restart x, so they are left out.)"""
        w = st.x // practice.WAYPOINT
        if w in self._captured or st.dying or st.in_pit or not st.on_ground:
            return
        if st.level != self.start_level or st.area_ptr != self._start_area:
            return
        self._captured.add(w)
        self.waypoints[(st.level, w)] = self.retro_env.em.get_state()

    def close(self):
        if self.retro_env is not None:
            self.retro_env.close()
            self.retro_env = None


def make_env(state: str = romcheck.START_STATE):
    """Factory for the vector env (must be importable from a worker process)."""

    def thunk():
        return MarioEnv(state=state)

    return thunk
