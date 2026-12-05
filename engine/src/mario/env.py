"""The training environment: one emulator, one attempt at a level per episode.

Each training worker process holds one of these (the emulator allows one per process).
The emulator is opened on the first reset, not in the constructor: the vector env builds one
copy in the main process just to read the spaces, and the main process's emulator belongs
to the showcase game.

An episode ends when Mario dies, reaches the flagpole, stops making progress, or runs long.
"""

from __future__ import annotations

import gzip

import math

import gymnasium as gym
import numpy as np

from . import practice, replay, romcheck
from .preprocess import ACTIONS, FRAME_SKIP, SENSES_SIZE, SIZE, STACK, DangerSense, FrameStack, HeldTracker, button_array, senses
from .ram import OPER_TASK, read_state
from collections import deque

from .reward import RewardWeights, cleared, looped_back, route_next, score_step

LESSON_SHARE = 0.2  # share of attempts on a level started along one of the owner's lessons
PIPE_AFTER = 200  # px into the level before going down a pipe counts as a choice (#78)
CLAWBACK_STEPS = 15  # a death gives back the new ground of the last second (15 decisions)
LESSON_LEAD = (32, 400)  # lesson starts this far before the hard spot are the ones to practise
STUCK_STEPS = 150  # decisions (10 s of game time) without beating the attempt's best x
MAX_STEPS = 4000  # decisions per level of an attempt (~4.5 min of game time)
WHOLE_RUN_SHARE = 0.2  # tries started at 1-1 as a whole run (#88; the trainer may set it)
# Walls (#90): a hard spot almost no try gets past. On Nov 29, 2-2 had one under water at x 1,234:
# every try swam at the top, against a coral overhang, and in 7 hours none tried the gap lower
# down (a script that sank to mid-depth there got through). Near a wall, each new place an attempt
# reaches (a 32-px square: how far along, and how high or deep) pays a bonus, less the more often
# tries have been there, so the rarely tried heights pay most.
DEPTH_LEAD = 192  # px before a wall where new heights pay
DEPTH_PAST = 32  # ...and just beyond it
DEPTH_CELL = 32  # px: the size of a "place"
DEPTH_BONUS = 15.0  # a place no try has reached yet (the same units as RewardWeights: /scale)
DEPTH_CAP = 30.0  # at most this much a try, so it never pays more than the death it may risk
# Respawn starts (#111): after a death past a level's halfway point, the game puts Mario back there,
# small and standing still. Screen runs carry on from there after every lost life, but training never
# started a try there: on 2-1 the network cleared 17 of 20 tries running through x 1,586 and 0 of 20
# from the respawn at x 1,576. Now and then, when a try dies, the worker lets the game play on until
# Mario is back (only the halfway respawn is kept: the level's start is trained already), and a
# share of tries on that level starts there.
RESPAWN_SHARE = 0.1  # tries on a level with a known respawn start that start there...
RESPAWN_SHARE_BEHIND = 0.3  # ...or this many, where those tries clear far less than the level's full runs
RESPAWN_BEHIND = 20.0  # points of clear rate that count as far less (the trainer decides, #111)
RESPAWN_REFRESH = 0.02  # deaths past it that take a fresh one (the network moves on)
RESPAWN_MIN_X = 300  # a death this early can't be past a halfway point
RESPAWN_START_X = 100  # a respawn here is the level's start: not kept
RESPAWN_WAIT = 900  # frames a lost life may take to play out (TIME UP, "WORLD 2-1", the level again)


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
        # Non-stop (#88): a try that clears its level carries straight on into the next one, and
        # some tries are whole runs from 1-1. Set by the trainer.
        self.carry_on = True
        self.whole_run_share = WHOLE_RUN_SHARE
        self.whole_run = False
        self.from_lesson = False
        self.practice_spot = 0  # the hard spot this attempt practises (0: a full run)
        self.from_respawn = False  # started where the game puts Mario back after a death (#111)
        self.respawns: dict[str, tuple[int, bytes]] = {}  # level -> (x, state) of its halfway respawn
        self.respawn_share: dict[str, float] | None = None  # set by the trainer: level -> share (#111)
        self._no_halfway: dict[str, int] = {}  # level -> furthest death that respawned at the start
        self.start_x = 0
        self.recorder = replay.Recorder()
        self.weights = weights or RewardWeights()
        self.walls: dict[str, list[int]] | None = None  # set by the trainer: {level: [x, ...]} (#90)
        self._depth_counts: dict[tuple, int] = {}  # (level, wall, x cell, y cell) -> tries that got there
        self.stack = FrameStack()
        self.held = HeldTracker()
        self.danger = DangerSense()  # where the nearest enemies are, and how they move (#93)
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.observation_space = gym.spaces.Dict(
            {
                "frames": gym.spaces.Box(0, 255, (STACK, SIZE, SIZE), np.uint8),
                "held": gym.spaces.Box(-1.0, 1.0, (SENSES_SIZE,), np.float32),
            }
        )
        self._reset_counters()

    def _reset_counters(self):
        self.furthest: dict[int, int] = {}  # map (area pointer) -> furthest x this attempt
        self.steps = 0  # decisions this try (every level of it)
        self.level_steps = 0  # ...on the level it is on
        self.best_x = 0
        self.since_best = 0
        self.total_reward = 0.0
        self.state = None
        self.start_level = None
        self.first_level = None  # the level the try began on
        self.carried = False  # the level it is on was reached by carrying on past a flag
        self.splits: list[list] = []  # [level, decisions] for each level cleared this try
        self._between = False  # a flag reached: the level's ending plays out before the next
        self._entering = False  # ...and then the next level's opening, until Mario is in play
        self._done_levels: list[dict] = []  # levels cleared this step, for the trainer
        self._recent_ground: deque[float] = deque(maxlen=CLAWBACK_STEPS)
        self._piped = False  # the pipe bonus is paid once an attempt
        self._depth_seen: set[tuple] = set()  # places near a wall this try has reached (#90)
        self._depth_paid = 0.0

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
        """Choose this attempt's level from the trainer's list (weighted), or stay on ours. A
        fifth of tries are whole runs from 1-1 (#88)."""
        self.whole_run = False
        if not self.levels:
            return
        names = [lv for lv, _ in self.levels]
        weights = np.array([w for _, w in self.levels], dtype=np.float64)
        level = names[self.np_random.choice(len(names), p=weights / weights.sum())]
        if self.carry_on and self.np_random.random() < self.whole_run_share:
            level, self.whole_run = "1-1", True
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
        self.from_respawn = False
        if not self.whole_run:  # a whole run starts at 1-1's start, always
            frame = self._maybe_start_at_lesson(frame)
            if not self.from_lesson:
                frame = self._maybe_practise(frame)
            if not (self.from_lesson or self.practice_spot):
                frame = self._maybe_respawn_start(frame)
        self.state = read_state(self.retro_env.get_ram())
        self.start_x = self.state.x
        self.start_level = self.first_level = self.state.level
        self._start_area = self.state.area_ptr
        self._captured = {self.state.x // practice.WAYPOINT}
        self.held.reset()
        self.danger.reset()
        self.danger.after(self.retro_env.get_ram())
        return {"frames": self.stack.reset(frame), "held": senses(self.held, self.danger)}, {}

    def step(self, action: int):
        buttons = ACTIONS[int(action)]
        held = button_array(buttons, self.buttons)
        reward, done, reason, frame = 0.0, False, None, None
        ground = 0.0
        new_ground = False
        self._done_levels = []
        for _ in range(FRAME_SKIP):
            self.recorder.add(buttons)
            frame, _, terminated, truncated, _ = self.retro_env.step(held)
            cur = read_state(self.retro_env.get_ram())
            if self._between or self._entering:
                # A flag was reached: the level's ending (the slide, the walk to the castle), the
                # "WORLD 1-2" screen and the next level's opening play out, unscored, until Mario
                # is in play there (#88). (For a few frames the game still says x 3266, 1-1's: as
                # the level's furthest point, that made all of 1-2 look like no new ground.)
                if self._between and cur.level != self.start_level:
                    self._next_level(cur)
                if self._entering and self._in_play(cur):
                    self._entering = False
                    self.furthest = {cur.area_ptr: cur.x}
                    self.best_x = self.start_x = cur.x
                    self._start_area = cur.area_ptr
                    self._captured = {cur.x // practice.WAYPOINT}
                self.state = cur
                if terminated or truncated:
                    done, reason = True, "death"
                    break
                continue
            if looped_back(self.state, cur):
                # A maze castle's wrong path (#152): the game sent him back 4 screens. The try ends
                # here, costing what being stuck does, so the cost lands where he chose the path
                # (not 10 s later); and the place is kept (self.state isn't moved), so practice
                # gathers just before the castle's checkpoint.
                done, reason = True, "loop"
                reward -= self.weights.stuck / self.weights.scale
                break
            self._capture(cur)
            furthest = self.furthest.get(cur.area_ptr, cur.x if cur.area_ptr != self.state.area_ptr else self.state.x)
            # Down a pipe, into a sideways one, or up a vine: the pipe bonus, once a level (#78). The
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
                reason = out.reason or "death"
                if reason == "flag" and self.carry_on and route_next(self.start_level) and not (terminated or truncated):
                    # Cleared: on into the next level, non-stop (#88).
                    self.best_x = max(self.best_x, cur.x)
                    self._done_levels.append(self._summary("flag", self._save_replay("flag")))
                    self.splits.append([self.start_level, self.level_steps + 1])
                    if cur.level != self.start_level:  # a castle's axe: already in the next level
                        self._next_level(cur)
                    else:
                        self._between = True
                    reason = None
                    continue
                done = True
                break
        self._recent_ground.append(ground)
        if not (self._between or self._entering or reason in ("death", "loop")):
            reward += self._depth_bonus()
        if reason == "death":
            # The fatal jump earned its own new ground on the way down: give the last second's
            # back, so dying always costs the full death penalty (#76: at 1-3's gap it cost 0.6).
            reward -= sum(self._recent_ground)
        self.held.after(int(action))
        self.danger.after(self.retro_env.get_ram())
        self.steps += 1
        self.level_steps += 1
        self.total_reward += reward
        x = self.state.x
        if not (self._between or self._entering):
            self.best_x = max(self.best_x, x)  # furthest on any map, for the numbers
        # "Stuck" counts from the last new ground on the map Mario is on, so a bonus room or a
        # level's later part (where x starts again) isn't mistaken for standing still.
        self.since_best = 0 if (new_ground or self._between or self._entering) else self.since_best + 1
        truncated = False
        if not done and self.since_best >= STUCK_STEPS:
            # Stuck: no new ground for 10 s. It ends the attempt and costs, so the network learns
            # that standing against a wall is worse than backing up to find a way round.
            done, reason = True, "stuck"
            penalty = self.weights.stuck / self.weights.scale
            reward -= penalty
            self.total_reward -= penalty
        elif not done and self.level_steps >= MAX_STEPS:
            truncated, reason = True, "timeout"
        info = {}
        if self._done_levels:
            info["level_done"] = self._done_levels[-1]  # (one level a step: a flag takes seconds)
        if done or truncated:
            info["episode_end"] = {**self._summary(reason, self._save_replay(reason)), "final": True}
        obs = {"frames": self.stack.push(frame), "held": senses(self.held, self.danger)}
        if reason == "death":
            self._maybe_capture_respawn()  # (the try is over: the game may play on, unseen)
        return obs, reward, done, truncated, info

    def _depth_bonus(self) -> float:
        """A new place near a wall (#90): DEPTH_BONUS / sqrt(1 + tries that got there before),
        once a try, at most DEPTH_CAP a try. Scaled like every other reward."""
        st = self.state
        walls = (self.walls or {}).get(st.level) if st is not None else None
        if not walls or st.dying or self._depth_paid >= DEPTH_CAP:
            return 0.0
        for wall in walls:
            if wall - DEPTH_LEAD <= st.x <= wall + DEPTH_PAST:
                place = (st.level, wall, st.x // DEPTH_CELL, st.y // DEPTH_CELL)
                if place in self._depth_seen:
                    return 0.0
                self._depth_seen.add(place)
                n = self._depth_counts.get(place, 0)
                self._depth_counts[place] = n + 1
                bonus = min(DEPTH_BONUS / math.sqrt(1 + n), DEPTH_CAP - self._depth_paid)
                self._depth_paid += bonus
                return bonus / self.weights.scale
        return 0.0

    def _save_replay(self, reason: str) -> str:
        """A clear from a level's own start point: keep it so it can be watched again. (Not one
        reached by carrying on, which has no start point to play back from.)"""
        if not cleared(reason) or self.practice_spot or self.carried:
            return ""
        return replay.save(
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

    def _summary(self, reason: str, rid: str) -> dict:
        """How the level ended, for the trainer (one per level of a try)."""
        return {
            "level": self.start_level,
            "distance": self.best_x,
            "end_x": self.state.x,
            "reward": round(self.total_reward, 3),
            "steps": self.level_steps,
            "reason": reason,
            "replay": rid,
            "practice": self.practice_spot,
            "from_lesson": self.from_lesson,
            "respawn": self.from_respawn,  # started at the level's halfway respawn (#111)
            "time_left": self.state.time,  # the game's clock: what a flag's time bonus counts
            "start_x": self.start_x,
            "piped": self._piped,  # went down a pipe (or up a vine) into another map (#78)
            # Non-stop (#88): reached by carrying on past a flag (not from the level's start
            # point: kept apart from its clear rate), and a whole run's levels so far
            "carried": self.carried,
            "whole_run": self.whole_run,
            "first_level": self.first_level,
            "splits": [list(sp) for sp in self.splits],
            "total_steps": self.steps,
        }

    def _in_play(self, cur) -> bool:
        """Mario is in play: the level is running and he is under control (not the "WORLD 1-2"
        screen, not a level's opening walk)."""
        r = self.retro_env.get_ram()
        return r[OPER_TASK] == 3 and cur.pstate == 0x08

    def _next_level(self, cur) -> None:
        """Carrying on: the next level starts, with its own ground, numbers and pipe bonus (its
        furthest point is set once Mario is in play there)."""
        self._between = False
        self._entering = True
        self.start_level = cur.level
        self.carried = True
        self.practice_spot = 0
        self.from_lesson = False
        self.from_respawn = False
        self.furthest = {}
        self.best_x = self.start_x = cur.x
        self.since_best = 0
        self.level_steps = 0
        self._piped = False
        self._recent_ground.clear()
        self._start_area = cur.area_ptr
        self._captured = {cur.x // practice.WAYPOINT}
        self.recorder.clear()

    def _maybe_start_at_lesson(self, frame):
        """Start along one of the owner's lessons on this level, now and then: what he showed there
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

    def _maybe_respawn_start(self, frame):
        """Start this attempt where the game puts Mario back after a death past the level's
        halfway point (#111), if there is one for this level and the dice say so."""
        level = read_state(self.retro_env.get_ram()).level
        known = self.respawns.get(level)
        share = (self.respawn_share or {}).get(level, RESPAWN_SHARE)
        if known is None or self.np_random.random() >= share:
            return frame
        x, state = known
        self.retro_env.em.set_state(state)
        frame, *_ = self.retro_env.step(np.zeros(len(self.buttons), np.int8))
        self.practice_spot = max(1, int(x))  # counted apart from full runs, like practice
        self.from_respawn = True
        return frame

    def _maybe_capture_respawn(self) -> None:
        """A try just died: now and then, let the game play on (the try is over; nothing is
        scored) until Mario is back, and keep that state if it's the level's halfway respawn."""
        st = self.state
        if st is None:
            return
        level, x = st.level, st.x
        known = self.respawns.get(level)
        if known is not None:
            if x < known[0] or self.np_random.random() >= RESPAWN_REFRESH:
                return
        elif x < max(RESPAWN_MIN_X, self._no_halfway.get(level, 0)):
            return
        noop = np.zeros(len(self.buttons), np.int8)
        away = False
        for _ in range(RESPAWN_WAIT):
            self.retro_env.step(noop)
            cur = read_state(self.retro_env.get_ram())
            if not self._in_play(cur):
                away = True
            elif away:
                break
        else:
            return  # no life left (game over), or it took too long: nothing kept
        for _ in range(10):  # let him land
            self.retro_env.step(noop)
        cur = read_state(self.retro_env.get_ram())
        if cur.level != level or cur.dying:
            return
        if cur.x < RESPAWN_START_X:
            self._no_halfway[level] = max(self._no_halfway.get(level, 0), x)  # not past halfway yet
            return
        self.respawns[level] = (cur.x, self.retro_env.em.get_state())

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
