"""PPO training: parallel emulators in worker processes, the network on the Mac's GPU.

Runs inside the engine server as a background thread (start and pause it from the viewer),
or alone with no viewer:

    uv run python -m mario.train --minutes 30

Each "generation" is one PPO update: every worker plays N_STEPS decisions, then the network
learns from all of them. Checkpoints go to runs/<state>/latest.pt and training picks up
from there next time.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import threading
import time
import sys
import subprocess
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from . import curiosity as curiosity_mod
from . import lessons as lessons_mod
from . import replay, romcheck
from .practice import PracticePlan
from .preprocess import ACTIONS, FRAME_SKIP
from .reward import RewardWeights, cleared
from .route import UNLOCK_RATE, Curriculum
from .agent import MODEL_VERSION, MOVES_IN, ActorCritic, add_curious, keep_optimizer, pick_device
from .curiosity import Curiosity
from .env import make_env
from .store import RUNS_DIR, Store


# How much training tries other moves (the entropy bonus). Above 0.03 it presses random buttons
# often enough to forget levels it had mastered: at 0.05, 1-2 fell from 88% to 61% (#86).
EXPLORATION_LIMITS = (0.005, 0.03)


@dataclass
class PPOConfig:
    n_envs: int = 8
    n_steps: int = 256  # decisions per worker per generation
    epochs: int = 4
    minibatches: int = 8
    lr: float = 1e-4
    gamma: float = 0.95  # looks a little further ahead: backing out of a trap pays off seconds later
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    checkpoint_every: int = 5  # generations
    practice_share: float = 0.5  # share of attempts started just before a hard spot
    practice_every: int = 10  # generations between choosing the hard spots again
    # Teach mode: copying the owner's lessons
    # Studying lessons must not unlearn the rest. On Nov 27, 1.8 minutes of lessons from 1-3 and
    # 1-4 studied at full strength knocked 1-1 from 91% to 5%; even 22 gentle steps took it to 0%,
    # because training's optimizer, used to small steady updates, made the lesson updates huge.
    # Now studying uses its own fresh optimizer and must keep the network's old answers on
    # screens from recent training: tested, it copies the owner 65% and keeps 1-1 at 92% (was 90%).
    copy_start: float = 0.3  # weight of the copying term in training right after new lessons
    # ...easing to this, so the lessons are never forgotten. At 0.97 a generation the pull was
    # gone in about 2 minutes (#76); at 0.995 it takes about 20 to reach a floor twice as high.
    copy_floor: float = 0.1
    copy_ease: float = 0.995  # per generation
    frontier_lesson_share: float = 0.35  # attempts on the level being learned started along lessons
    # When the level being learned hasn't improved for this many generations (about 10 min),
    # exploration goes up to `stall_exploration` (the coach can still set it).
    stall_generations: int = 300
    stall_exploration: float = 0.03
    # Non-stop (#88): tries carry on past each flag into the next level, and a fifth are whole
    # runs from 1-1, as a speedrun is played.
    carry_on: bool = True
    whole_run_share: float = 0.2
    copy_batch: int = 128  # lesson examples per update
    study_steps: int = 120
    study_keep: float = 2.0  # weight of "keep your old answers on recent screens" while studying
    # Its own lessons (#90): every this many generations (about 15 minutes), and when a level
    # unlocks, its fastest clears of each level are made into lessons (a child process).
    own_every: int = 500


@dataclass
class Progress:
    """What the viewer shows about training."""

    running: bool = False
    status: str = "idle"  # idle, starting, training, paused, error
    message: str = ""
    run: str = ""
    generation: int = 0
    steps: int = 0  # decisions taken across all workers, all time
    steps_per_sec: float = 0.0
    episodes: int = 0  # full runs from a level's start, all levels (practice is counted apart)
    clears: int = 0  # full runs that got on along the route (flag or warp), all levels
    recordings: int = 0  # cleared runs recorded this session (the best are kept in runs/replays)
    unlocked: list = field(default_factory=lambda: ["1-1"])  # route levels training plays
    frontier: str = "1-1"  # the newest of them: the one being learnt now
    # Per level: attempts, clears, warps, exits, best, avg, clear_rate (last 100), history
    # (one point per generation: [generation, average distance, best this gen, clear %]).
    levels: dict = field(default_factory=dict)
    # The frontier's numbers, for the headline and the chart:
    best_distance: int = 0
    avg_distance: float = 0.0
    history: list = field(default_factory=list)
    death_x: dict = field(default_factory=dict)  # level -> where recent full runs died
    practice: dict = field(default_factory=dict)  # level -> hard spots and their pass rates
    # Teach mode: {count, examples, minutes, copies (% of held-back lesson moves it picks the
    # same as the owner), weight (of the copying term now)}
    lessons: dict = field(default_factory=dict)
    # The settings the coach may change (saved with the checkpoint, so they survive a restart)
    settings: dict = field(default_factory=dict)
    recent_ends: dict = field(default_factory=dict)  # level -> how its last 100 full runs ended
    sum_of_best: float = 0.0  # the speedrun: each level's fastest clear, added up (seconds)
    # Non-stop (#88): whole runs from 1-1, the best of them, and the furthest level any try reached
    whole_runs: int = 0
    best_whole_run: dict | None = None
    reached: str = "1-1"
    # Curiosity (#112): its weight, where it pays, and what it paid lately per level (a
    # generation's worth, smoothed), with how far the predictor is from the target on average.
    curiosity: dict = field(default_factory=dict)


class Trainer:
    def __init__(self, state: str = romcheck.START_STATE, config: PPOConfig | None = None, run_dir: Path | None = None):
        self.state = state
        self.cfg = config or PPOConfig()
        self.run_dir = run_dir or RUNS_DIR / state
        self.progress = Progress(run=state)
        self.device = pick_device()
        self.model = ActorCritic().to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr, eps=1e-5)
        self.curiosity = Curiosity(self.device)  # (#112)
        self._curious_paid = np.zeros(self.cfg.n_envs)  # what each worker's current try has earned
        self._curious_by_level: dict[str, float] = {}
        self.on_weights = None  # callback(state_dict on CPU) after each generation
        self.route = Curriculum()
        self.plans: dict[str, PracticePlan] = {}  # level -> hard-spot practice
        # The level being learned: its best clear rate lately, and since when (see _watch_stall)
        self._stall: dict = {"level": None, "best": 0.0, "since": 0, "raised_from": None}
        self._recent: dict[str, deque] = {}  # level -> distances of recent full runs
        self.lesson_set: lessons_mod.LessonSet | None = None
        self._lessons_seen = 0.0  # the examples file's time when last loaded
        self._own_seen = 0.0  # ...and its own lessons' examples file's (#90)
        self._own_job: subprocess.Popen | None = None  # remaking its own lessons, in a child process
        self._copy_weight = 0.0
        self._rng = np.random.default_rng(0)
        self._recent_screens: tuple | None = None  # (frames, hands) from the last generation, on the GPU
        self.weights = RewardWeights()
        self._coach_queue: list[dict] = []
        self._ends: dict[str, deque] = {}
        self._deaths: dict[str, deque] = {}  # level -> where recent full runs died
        self._go = threading.Event()  # set while training should run
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.load()

    # --- checkpoints ---------------------------------------------------------------

    @property
    def checkpoint_path(self) -> Path:
        return self.run_dir / "latest.pt"

    def load(self) -> bool:
        if not self.checkpoint_path.exists():
            return False
        ck = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        version = ck.get("model_version", 1)
        if version == 5:
            # Curiosity's value added (#112), at zero: it plays exactly as before. The optimizer
            # keeps its memory of every older part; the new one starts with none.
            self.model.load_state_dict(add_curious(ck["model"]))
            ck["optimizer"] = keep_optimizer(ck["optimizer"], self.model)
            self.progress.message = "The network grew curiosity: new screens now pay a little. What it learnt is kept."
        elif version in MOVES_IN and version < MODEL_VERSION:
            # Fewer moves than today, or no danger sense (#93): grow the network, keep what it learnt. The optimizer's
            # memory doesn't fit the new shapes, so it starts fresh.
            from .agent import grow

            self.model.load_state_dict(grow(ck["model"], MOVES_IN[version]))
            ck["optimizer"] = None
            self.progress.message = (
                "The network grew a danger sense: it now feels where enemies are and how they move. What it learnt is kept."
                if MOVES_IN[version] == len(ACTIONS) else
                f"The network grew to {len(ACTIONS)} moves (now with fireballs); what it learnt is kept.")
        elif version != MODEL_VERSION:
            # The network's shape changed: this checkpoint can't be loaded into it. Keep it to one
            # side and start from generation 0; the episode history in runs/mario.db stays.
            old = self.checkpoint_path.with_name(f"latest.v{version}.pt")
            self.checkpoint_path.replace(old)
            self.progress.message = f"New network (v{MODEL_VERSION}): training starts again. The old run is kept as {old.name}."
            return False
        if version == MODEL_VERSION:
            self.model.load_state_dict(ck["model"])
        if ck["optimizer"] is not None:
            self.optimizer.load_state_dict(ck["optimizer"])
        if ck.get("curiosity"):
            self.curiosity.load_state_dict(ck["curiosity"])
        p = self.progress
        saved = ck["progress"]
        for k in ("generation", "steps", "episodes", "clears", "levels", "unlocked", "settings",
                  "whole_runs", "best_whole_run", "reached"):
            if k in saved:
                setattr(p, k, saved[k])
        if "levels" not in saved:  # a checkpoint from before the route: it was all 1-1
            p.levels = {"1-1": {"attempts": saved.get("episodes", 0), "clears": saved.get("clears", 0),
                                "warps": 0, "exits": 0, "best": saved.get("best_distance", 0),
                                "avg": saved.get("avg_distance", 0.0), "clear_rate": None,
                                "history": saved.get("history", [])}}
        self.route = Curriculum(p.unlocked)
        self._restore_settings()
        self._frontier_view()
        return True

    # --- what the coach may change -------------------------------------------------------

    def coach_settings(self) -> dict:
        return {
            "practice_share": self.cfg.practice_share,
            "exploration": self.cfg.entropy,
            "frontier_share": self.route.frontier_share,
            "curiosity": self.curiosity.weight,
            "rewards": {k: getattr(self.weights, k) for k in ("powerup", "hurt", "score", "stuck", "time_penalty", "death", "time_bonus")},
        }

    def queue_coach(self, actions: list[dict]) -> None:
        """Accepted coach actions; applied between generations, in the training thread."""
        with self._lock:
            self._coach_queue += actions

    def _apply_coach(self, envs) -> None:
        with self._lock:
            todo, self._coach_queue = self._coach_queue, []
        if not todo:
            return
        for a in todo:
            t = a["type"]
            if t == "practice_share":
                self.cfg.practice_share = float(a["value"])
                for plan in self.plans.values():
                    plan.share = self.cfg.practice_share
            elif t == "exploration":
                self.cfg.entropy = float(a["value"])
            elif t == "frontier_share":
                self.route.frontier_share = float(a["value"])
            elif t == "curiosity":
                self.curiosity.weight = float(a["value"])
            elif t == "reward":
                setattr(self.weights, a["name"], float(a["value"]))
            elif t == "practice_spot":
                self.plan(a["level"]).add_coach_spot(int(a["x"]))
        self._save_settings()
        envs.set_attr("weights", self.weights)
        self._tell_workers(envs)

    def _save_settings(self) -> None:
        s = self.coach_settings()
        s["coach_spots"] = {lv: plan.coach_spots for lv, plan in self.plans.items() if plan.coach_spots}
        self.progress.settings = s

    def _restore_settings(self) -> None:
        s = self.progress.settings or {}
        self.cfg.practice_share = s.get("practice_share", self.cfg.practice_share)
        lo, hi = EXPLORATION_LIMITS
        self.cfg.entropy = min(hi, max(lo, s.get("exploration", self.cfg.entropy)))  # a saved 0.05 comes back as 0.03 (#86)
        self.route.frontier_share = s.get("frontier_share", self.route.frontier_share)
        lo, hi = curiosity_mod.CURIOSITY_LIMITS
        self.curiosity.weight = min(hi, max(lo, s.get("curiosity", self.curiosity.weight)))
        for k, v in (s.get("rewards") or {}).items():
            if hasattr(self.weights, k):  # rewards that no longer exist (the warp's) are dropped
                setattr(self.weights, k, v)
        for lv, xs in (s.get("coach_spots") or {}).items():
            self.plan(lv).coach_spots = list(xs)

    def plan(self, level: str) -> PracticePlan:
        if level not in self.plans:
            self.plans[level] = PracticePlan(share=self.cfg.practice_share)
        return self.plans[level]

    def _level(self, level: str) -> dict:
        return self.progress.levels.setdefault(
            level,
            {"attempts": 0, "clears": 0, "warps": 0, "exits": 0, "best": 0, "avg": 0.0, "clear_rate": None, "history": []},
        )

    def _frontier_view(self) -> None:
        p = self.progress
        p.unlocked = list(self.route.unlocked)
        p.frontier = self.route.frontier
        f = self._level(p.frontier)
        p.best_distance, p.avg_distance, p.history = f["best"], f["avg"], f["history"]

    def save(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        p = asdict(self.progress)
        tmp = self.checkpoint_path.with_suffix(".tmp")
        torch.save(
            {
                "model_version": MODEL_VERSION,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "curiosity": self.curiosity.state_dict(),
                "progress": p,
            },
            tmp,
        )
        tmp.replace(self.checkpoint_path)

    def cpu_weights(self) -> dict:
        return {k: v.detach().to("cpu").clone() for k, v in self.model.state_dict().items()}

    # --- control -----------------------------------------------------------------------

    # Whether the owner left training on, kept on disk so an engine restart picks it up again.
    @property
    def wanted_path(self) -> Path:
        return self.run_dir / "training.json"

    @property
    def wanted(self) -> bool:
        try:
            return bool(json.loads(self.wanted_path.read_text()).get("running"))
        except (OSError, ValueError):
            return False

    def _set_wanted(self, running: bool) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.wanted_path.write_text(json.dumps({"running": running, "at": time.time()}))

    def start(self, remember: bool = True) -> None:
        if remember:
            self._set_wanted(True)
        self._go.set()
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="trainer", daemon=True)
            self._thread.start()

    def pause(self, remember: bool = True) -> None:
        if remember:
            self._set_wanted(False)
        self._go.clear()

    def stop(self) -> None:
        """The engine is shutting down: save and end, but remember training as the owner left it."""
        self._stop.set()
        self._go.set()
        if self._thread:
            self._thread.join(timeout=30)

    def snapshot(self) -> dict:
        with self._lock:
            d = asdict(self.progress)
        d["history"] = d["history"][-300:]
        d["device"] = str(self.device)
        d["workers"] = self.cfg.n_envs
        return d

    # --- the loop --------------------------------------------------------------------

    def _claim(self):
        """Only one engine may train a run at a time: two would overwrite each other's
        checkpoint. Returns the open lock file, or None when another engine holds it."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        f = open(self.run_dir / "train.lock", "w")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            return None
        return f

    def _run(self) -> None:
        p = self.progress
        lock = self._claim()
        if lock is None:
            p.status, p.running = "error", False
            p.message = "Another engine is already training this run; stop it first."
            return
        try:
            self._train()
        finally:
            lock.close()

    def _train(self) -> None:
        p = self.progress
        p.status, p.running, p.message = "starting", True, f"Starting {self.cfg.n_envs} emulators..."
        self._told = False  # new emulators: tell them the levels and hard spots before the first generation
        store = Store()
        for level in self.route.unlocked:  # practice can start at once
            self.plan(level).full_run_deaths.extend(store.recent_full_run_deaths(self.state, level))
        envs = None
        try:
            envs = gym.vector.AsyncVectorEnv(
                [make_env(self.state) for _ in range(self.cfg.n_envs)],
                autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
            )
            obs, _ = envs.reset()
            if self.on_weights:
                self.on_weights(self.cpu_weights())
            self._refresh_own(force=True)  # its own lessons, up to date from the start (#90)
            while not self._stop.is_set():
                if not self._go.is_set():
                    p.status, p.message = "paused", "Paused."
                    self.save()
                    while not self._go.wait(timeout=2) and not self._stop.is_set():
                        if self._new_lessons() and self._recent_screens is not None:
                            # A lesson while learning is paused: study it anyway, so the tries
                            # on screen after it use what the owner showed (#72).
                            self._study(envs)
                            p.status, p.message = "paused", "Paused."
                    continue
                p.status, p.message = "training", ""
                self._apply_coach(envs)
                if self._new_lessons() and self._recent_screens is not None:
                    self._study(envs)  # (after the first generation: it needs recent screens)
                self._own_lessons(envs)
                envs.set_attr("generation", p.generation + 1)
                if p.generation % self.cfg.practice_every == 0 or not getattr(self, "_told", False):
                    self._tell_workers(envs)
                t0 = time.perf_counter()
                obs, episodes = self._generation(envs, obs)
                dt = time.perf_counter() - t0
                with self._lock:
                    self._record(episodes, self.cfg.n_envs * self.cfg.n_steps / dt)
                store.add_episodes(self.state, p.generation, episodes)
                for level in {e["level"] for e in episodes if e.get("replay")}:
                    replay.prune(romcheck.state_name(level))
                unlocked = self.route.maybe_unlock(set(romcheck.ROUTE) - set(self._missing_starts()))
                if unlocked:
                    with self._lock:
                        self._frontier_view()
                        p.message = f"{unlocked} unlocked: training moves on along the route."
                    self._focus()
                    self._tell_workers(envs)
                    self._refresh_own(force=True)  # what it can clear now pulls while it learns the next
                if self.on_weights:
                    self.on_weights(self.cpu_weights())
                if p.generation % self.cfg.checkpoint_every == 0:
                    self.save()
        except Exception as e:  # shown in the viewer rather than lost in a log
            p.status, p.message = "error", f"{type(e).__name__}: {e}"
            raise
        finally:
            p.running = False
            if p.status != "error":
                p.status = "idle"
            self.save()
            if envs is not None:
                envs.close()
            store.close()

    def _missing_starts(self) -> list[str]:
        status = romcheck.check()
        return romcheck.missing_route_states(status.cartridge) if status.ok else list(romcheck.ROUTE)

    def _tell_workers(self, envs) -> None:
        """Send the emulators the levels to start on and each level's hard spots."""
        for level in self.route.unlocked:
            self.plan(level).refresh()
        # set_attr reads a list as one value per emulator, so each gets its own copy of the list
        envs.set_attr("levels", [self.route.weights()] * self.cfg.n_envs)
        self._focus()  # copying follows the same needs as the tries (#90)
        envs.set_attr("lesson_share", {self.route.frontier: self.cfg.frontier_lesson_share})
        envs.set_attr("carry_on", self.cfg.carry_on)  # non-stop: on past each flag (#88)
        envs.set_attr("whole_run_share", self.cfg.whole_run_share if self.cfg.carry_on else 0.0)
        envs.set_attr("practice", {lv: self.plan(lv).for_workers() for lv in self.route.unlocked if self.plan(lv).has_spots()})
        # Walls (#90): near a spot almost no try gets past, new heights pay, so tries look for
        # another way through (2-2's coral: the gap is lower down than tries ever swam).
        envs.set_attr("walls", {lv: w for lv in self.route.unlocked if (w := self.plan(lv).walls())})
        envs.set_attr("curious", self.curious_where())  # where new screens pay (#112)
        if not getattr(self, "_told", False):
            envs.set_attr("weights", self.weights)  # new emulators: the rewards as they stand
        self._told = True

    def curious_where(self) -> dict:
        """Where curiosity pays (#112): all of the level being learned; near the walls and the
        coach's spots of the levels before it; and near the hard spots of those it doesn't clear
        well yet (under the unlock bar). Elsewhere the route is known: new screens there would
        only pull it off a route that works (world 1's hard spots cover most of 1-1)."""
        out: dict = {}
        for lv in self.route.unlocked:
            if lv == self.route.frontier:
                out[lv] = None
                continue
            plan = self.plan(lv)
            rate = self.route.clear_rate(lv) if self.route.runs(lv) >= 50 else None  # (a few runs say little)
            shaky = rate is not None and rate < 100 * UNLOCK_RATE
            spots = sorted({x for x, _ in plan.spots if shaky} | set(plan.coach_spots) | set(plan.walls()))
            if spots:
                out[lv] = spots
        return out

    def _record(self, episodes: list[dict], sps: float) -> None:
        p = self.progress
        p.generation += 1
        p.steps += self.cfg.n_envs * self.cfg.n_steps
        p.steps_per_sec = round(sps, 1)
        by_level: dict[str, list[dict]] = {}
        for e in episodes:
            level = e["level"]
            if level in romcheck.ROUTE and romcheck.ROUTE.index(level) > romcheck.ROUTE.index(p.reached):
                p.reached = level  # the furthest any try has got (#88)
            if e.get("final") and e.get("whole_run"):
                self._note_whole_run(e)
            if e.get("carried"):
                # Reached by carrying on past a flag: counted apart, so a level's clear rate (and
                # when the next one unlocks) stays about tries from its own start (#88).
                st = self._level(level)
                st["carried_tries"] = st.get("carried_tries", 0) + 1
                st["carried_clears"] = st.get("carried_clears", 0) + (e["reason"] == "flag")
                st["carried_best"] = max(st.get("carried_best", 0), e["distance"])
                continue
            self.plan(level).note(e)
            if e.get("piped"):
                st_all = self._level(level)
                st_all["pipes"] = st_all.get("pipes", 0) + 1  # tries that went down a pipe (#78)
            if e.get("practice"):
                continue  # practice attempts don't start at the level's start: kept apart
            by_level.setdefault(level, []).append(e)
            self.route.note(level, e["reason"])
            self._ends.setdefault(level, deque(maxlen=100)).append(e["reason"])
            st = self._level(level)
            st["attempts"] += 1
            p.episodes += 1
            self._recent.setdefault(level, deque(maxlen=100)).append(e["distance"])
            st["best"] = max(st["best"], e["distance"])
            if cleared(e["reason"]):
                st["clears"] += 1
                p.clears += 1
                # The speedrun's numbers: the fastest clear from the level's start, in seconds
                # (4 frames a decision, 60 frames a second), and where the flag (or axe) is.
                secs = round(e["steps"] * FRAME_SKIP / 60, 2)
                if st.get("best_time") is None or secs < st["best_time"]:
                    st["best_time"] = secs
                st["flag_x"] = max(st.get("flag_x", 0), e["end_x"])
            if e["reason"] == "warp":
                st["warps"] += 1  # warp pipes taken: no reward, and the attempt ends
            if e["reason"] == "exit":
                st["exits"] += 1
            if e.get("replay"):
                p.recordings += 1
            if e["reason"] in ("death", "stuck"):
                self._deaths.setdefault(level, deque(maxlen=200)).append(e["end_x"])
        for level, full in by_level.items():
            st = self._level(level)
            st["avg"] = round(float(np.mean(self._recent[level])), 1)
            st["clear_rate"] = self.route.clear_rate(level)
            st["rate_runs"] = self.route.runs(level)  # how many runs that rate is made of
            gen_best = max(e["distance"] for e in full)
            clear_pct = round(100 * sum(cleared(e["reason"]) for e in full) / len(full), 1)
            st["history"] = (st["history"] + [[p.generation, st["avg"], gen_best, clear_pct]])[-2000:]
        p.death_x = {lv: list(d) for lv, d in self._deaths.items()}
        p.practice = {lv: plan.snapshot() for lv, plan in self.plans.items() if plan.has_spots()}
        p.recent_ends = {lv: dict(Counter(d)) for lv, d in self._ends.items()}
        p.settings = {**self.coach_settings(), "coach_spots": {lv: pl.coach_spots for lv, pl in self.plans.items() if pl.coach_spots}}
        p.sum_of_best = round(sum(st["best_time"] for st in p.levels.values() if st.get("best_time")), 2)
        self._watch_stall()
        self._frontier_view()

    def _note_whole_run(self, e: dict) -> None:
        """A whole run from 1-1 ended: keep the best (most levels, then farthest, then fastest)."""
        p = self.progress
        p.whole_runs += 1
        secs = lambda steps: round(steps * FRAME_SKIP / 60, 2)  # noqa: E731
        run = {
            "cleared": len(e.get("splits") or []),
            "level": e["level"],
            "x": e["distance"],
            "seconds": secs(e.get("total_steps", e["steps"])),
            "splits": [[lv, secs(n)] for lv, n in (e.get("splits") or [])],
            "reason": e["reason"],
            "generation": p.generation,
            "at": time.time(),
        }
        best = p.best_whole_run
        if best is None or (run["cleared"], run["x"], -run["seconds"]) > (best["cleared"], best["x"], -best["seconds"]):
            p.best_whole_run = run

    def _watch_stall(self) -> None:
        """The level being learned hasn't got better for a while: explore more, until it does
        (#76: on 1-3 the same move was tried over and over at the lowest exploration)."""
        p, cfg, st = self.progress, self.cfg, self._stall
        level = self.route.frontier
        rate = float(self.route.clear_rate(level) or 0.0)
        if level != st["level"] or rate >= st["best"] + 1.0:  # a new level, or one point better
            if st["raised_from"] is not None and cfg.entropy == cfg.stall_exploration:
                cfg.entropy = st["raised_from"]  # it got better: back to what it was
            st.update(level=level, best=max(rate, st["best"]) if level == st["level"] else rate,
                      since=p.generation, raised_from=None)
        elif p.generation - st["since"] >= cfg.stall_generations and cfg.entropy < cfg.stall_exploration:
            st["raised_from"] = cfg.entropy
            cfg.entropy = cfg.stall_exploration
            p.message = (f"{level} hasn't improved for {cfg.stall_generations} generations: "
                         f"exploring more ({st['raised_from']} -> {cfg.entropy}).")

    def _generation(self, envs, obs):
        """Play N_STEPS in every worker, then one PPO update. Returns (next obs, finished attempts)."""
        cfg, dev, model = self.cfg, self.device, self.model
        n, T = cfg.n_envs, cfg.n_steps
        frames_buf = torch.zeros((T, n, *obs["frames"].shape[1:]), dtype=torch.uint8, device=dev)
        held_buf = torch.zeros((T, n, *obs["held"].shape[1:]), dtype=torch.float32, device=dev)
        act_buf = torch.zeros((T, n), dtype=torch.long, device=dev)
        logp_buf = torch.zeros((T, n), device=dev)
        val_buf = torch.zeros((T, n), device=dev)
        rew_buf = torch.zeros((T, n), device=dev)
        done_buf = torch.zeros((T, n), device=dev)
        cval_buf = torch.zeros((T, n), device=dev)  # curiosity's value (#112)
        where: list[list[str]] = []  # per decision, per worker: the level, where curiosity pays ("" elsewhere)
        episodes: list[dict] = []

        model.eval()
        for t in range(T):
            f, h = torch.as_tensor(obs["frames"], device=dev), torch.as_tensor(obs["held"], device=dev)
            with torch.no_grad():
                logits, value, cval = model.forward_all(f, h)
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()
                logp = dist.log_prob(action)
            frames_buf[t], held_buf[t], act_buf[t], logp_buf[t], val_buf[t] = f, h, action, logp, value
            cval_buf[t] = cval
            obs, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
            where.append(curious_levels(info, n))
            reward = reward.astype(np.float32)
            # A cut-off attempt (stuck, too long) wasn't a failure: bootstrap from its last view.
            if truncated.any() and "final_obs" in info:
                idx = np.where(truncated & ~terminated)[0]
                if len(idx):
                    finals = [info["final_obs"][i] for i in idx]
                    ff = torch.as_tensor(np.stack([o["frames"] for o in finals]), device=dev)
                    fh = torch.as_tensor(np.stack([o["held"] for o in finals]), device=dev)
                    with torch.no_grad():
                        _, v_final = model(ff, fh)
                    reward[idx] += cfg.gamma * v_final.cpu().numpy()
            rew_buf[t] = torch.as_tensor(reward, device=dev)
            done_buf[t] = torch.as_tensor(terminated | truncated, dtype=torch.float32, device=dev)
            episodes += levels_done(info) + finished_attempts(info)

        last_frames = torch.as_tensor(obs["frames"], device=dev)
        with torch.no_grad():
            _, next_value, next_cval = model.forward_all(last_frames, torch.as_tensor(obs["held"], device=dev))
        cur_adv, cur_ret = self._curiosity(frames_buf, last_frames, where, done_buf, cval_buf, next_cval)
        adv = torch.zeros_like(rew_buf)
        last = torch.zeros(n, device=dev)
        for t in reversed(range(T)):
            nv = next_value if t == T - 1 else val_buf[t + 1]
            not_done = 1.0 - done_buf[t]
            delta = rew_buf[t] + cfg.gamma * nv * not_done - val_buf[t]
            last = delta + cfg.gamma * cfg.gae_lambda * not_done * last
            adv[t] = last
        returns = adv + val_buf

        b_frames = frames_buf.reshape(T * n, *frames_buf.shape[2:])
        b_held = held_buf.reshape(T * n, *held_buf.shape[2:])
        b_act, b_logp = act_buf.reshape(-1), logp_buf.reshape(-1)
        b_ret = returns.reshape(-1)
        b_adv = (adv + cur_adv).reshape(-1)  # the game's advantage and curiosity's, together (#112)
        b_cret = cur_ret.reshape(-1)
        model.train()
        batch = T * n
        mb = batch // cfg.minibatches
        for _ in range(cfg.epochs):
            perm = torch.randperm(batch, device=dev)
            for start in range(0, batch, mb):
                i = perm[start : start + mb]
                logp, entropy, value, cval = model.evaluate(b_frames[i], b_held[i], b_act[i])
                a = b_adv[i]
                a = (a - a.mean()) / (a.std() + 1e-8)
                ratio = torch.exp(logp - b_logp[i])
                policy_loss = -torch.min(ratio * a, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * a).mean()
                value_loss = 0.5 * (b_ret[i] - value).pow(2).mean() + 0.5 * (b_cret[i] - cval).pow(2).mean()
                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy * entropy.mean()
                if self.lesson_set is not None and len(self.lesson_set) and self._copy_weight > 0:
                    loss = loss + self._copy_weight * self._copy_loss()
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                self.optimizer.step()
        self.curiosity.learn(self._newest, cfg.minibatches)  # seen now: they pay less next time
        keep = torch.randperm(len(b_frames), device=dev)[:4096]
        self._recent_screens = (b_frames[keep], b_held[keep])
        self._copy_weight = max(cfg.copy_floor, self._copy_weight * cfg.copy_ease) if self.lesson_set else 0.0
        if self.lesson_set is not None and self.progress.generation % 10 == 0:
            self._measure_copying()
        return obs, episodes

    def _curiosity(self, frames_buf, last_frames, where, done_buf, cval_buf, next_cval):
        """Curiosity for this generation (#112): what each decision earned by the picture it led
        to, where curiosity pays, then its advantages and returns (not cut at a try's end)."""
        T, n = cval_buf.shape
        # The picture each decision led to: the next decision's newest frame (after the last
        # decision, the frames the workers show now). After a try's last decision that is the new
        # try's first picture, one it knows well: no curiosity for dying.
        newest = torch.cat([frames_buf[1:, :, -1], last_frames[None, :, -1]], dim=0)
        self._newest = newest.reshape(T * n, *newest.shape[2:])
        self.curiosity.see(self._newest)
        levels = np.array(where, dtype=object)
        if self.curiosity.weight > 0 and (levels != "").any():
            r = self.curiosity.bonus(newest, levels, done_buf.bool().cpu().numpy(), self._curious_paid)
        else:
            r = np.zeros((T, n), dtype=np.float32)
        self._note_curiosity(levels, r)
        rewards = torch.as_tensor(r, device=self.device)
        return curiosity_mod.intrinsic_advantages(rewards, cval_buf, next_cval)

    def _note_curiosity(self, levels: np.ndarray, r: np.ndarray) -> None:
        """What curiosity paid this generation, per level, smoothed over about 20 generations."""
        paid: dict[str, float] = {}
        for lv in set(levels.ravel()) - {""}:
            paid[lv] = float(r[levels == lv].sum())
        smooth = self._curious_by_level
        for lv in set(smooth) | set(paid):
            smooth[lv] = round(0.95 * smooth.get(lv, 0.0) + 0.05 * paid.get(lv, 0.0), 3)
            if smooth[lv] < 0.001 and lv not in paid:
                del smooth[lv]
        self.progress.curiosity = {
            "weight": self.curiosity.weight,
            "where": {lv: spots for lv, spots in self.curious_where().items()},
            "paid": dict(smooth),  # per generation, in reward units (a death is 2.5)
            # the predictor's typical error lately, per level: it falls as a level becomes known
            "error": {lv: round(float(np.exp(st.mean)), 4) for lv, st in self.curiosity.errors.items()},
            "paying": round(self.curiosity.last_paying, 3),  # share of curious decisions new enough to pay
        }

    # --- teach mode -------------------------------------------------------------------

    @property
    def lessons_path(self) -> Path:
        return lessons_mod.LESSONS_DIR / lessons_mod.DATASET

    def lessons_waiting(self) -> bool:
        """New lessons not studied yet."""
        return self._new_lessons()

    def can_study(self) -> bool:
        """Training is running (or paused) and will study new lessons soon."""
        return bool(self._thread and self._thread.is_alive() and self._recent_screens is not None)

    def _new_lessons(self) -> bool:
        try:
            mtime = self.lessons_path.stat().st_mtime
        except OSError:
            return False
        return mtime > self._lessons_seen

    def _study(self, envs) -> None:
        """New lessons: load the examples, learn to copy them, and tell the emulators where
        lessons began so some attempts start there."""
        p = self.progress
        if not lessons_mod.fits(self.lessons_path):
            # Made for a network with fewer moves (#78): make the examples again, in a child
            # process (it needs an emulator, and this process's one is the screen's).
            p.message = "Remaking the lesson examples for the network's new moves..."
            subprocess.run([sys.executable, "-m", "mario.lessons", "build"], capture_output=True, check=False)
        self._lessons_seen = self.lessons_path.stat().st_mtime
        self._load_lessons()
        if len(self.lesson_set):
            p.status, p.message = "studying", f"Studying your lessons ({len(self.lesson_set)} moves)..."
            old = copy.deepcopy(self.model).eval()
            study = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr, eps=1e-5)  # sized for this job
            rf, rh = self._recent_screens
            F = torch.nn.functional
            self.model.train()
            for _ in range(self.cfg.study_steps):
                i = torch.randint(0, len(rf), (256,), device=self.device)
                with torch.no_grad():
                    old_logits, _ = old(rf[i], rh[i])
                new_logits, _ = self.model(rf[i], rh[i])
                keep = F.kl_div(F.log_softmax(new_logits, 1), F.log_softmax(old_logits, 1), log_target=True, reduction="batchmean")
                loss = self._copy_loss() + self.cfg.study_keep * keep
                study.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                study.step()
            self._copy_weight = self.cfg.copy_start
            p.status, p.message = "training", ""
        envs.set_attr("lesson_starts", self._lesson_starts())
        self._measure_copying()
        if self.on_weights:
            self.on_weights(self.cpu_weights())

    # --- its own lessons (#90) ---------------------------------------------------------

    @property
    def own_path(self) -> Path:
        return lessons_mod.own_dir() / lessons_mod.DATASET

    def _load_lessons(self) -> None:
        """The owner's examples and its own, as one set, focused like the tries."""
        owners = self.lessons_path if self.lessons_path.exists() else None
        self.lesson_set = lessons_mod.LessonSet(owners, own=self.own_path)
        self._focus()

    def _focus(self) -> None:
        if self.lesson_set is not None:
            self.lesson_set.focus(self.route.frontier, list(self.route.unlocked), needs=self.route.needs())

    def _lesson_starts(self) -> dict[str, list]:
        """Where lessons pass, the owner's and its own: places training starts tries from."""
        out = lessons_mod.starts_by_level()
        if self.own_path.exists():
            for lv, starts in lessons_mod.starts_by_level(lessons_mod.own_dir()).items():
                out.setdefault(lv, []).extend(starts)
        return out

    def _refresh_own(self, force: bool = False) -> None:
        """Remake its own lessons from its fastest clears, in a child process (it needs an
        emulator). One at a time; due every `own_every` generations, or now with `force`."""
        if self._own_job is not None and self._own_job.poll() is None:
            return
        if not force and self.progress.generation % self.cfg.own_every != 0:
            return
        self._own_job = subprocess.Popen(
            [sys.executable, "-m", "mario.lessons", "own", *self.route.unlocked],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    def _own_lessons(self, envs) -> None:
        """Start a refresh when one is due; when one has finished with new examples, take them in
        quietly: no studying round, and the copying pull is left as it is (they are its own
        moves, not something new to learn)."""
        self._refresh_own()
        if self._own_job is not None and self._own_job.poll() is None:
            return
        try:
            mtime = self.own_path.stat().st_mtime
        except OSError:
            return
        if mtime <= self._own_seen:
            return
        self._own_seen = mtime
        first = self.lesson_set is None
        self._load_lessons()
        if first and len(self.lesson_set):
            self._copy_weight = self.cfg.copy_floor  # no lessons of the owner's: its own still pull
        envs.set_attr("lesson_starts", self._lesson_starts())
        self._measure_copying()

    def _copy_loss(self) -> torch.Tensor:
        f, h, m = self.lesson_set.batch(self._rng, self.cfg.copy_batch)
        dev = self.device
        logits, _ = self.model(torch.as_tensor(f, device=dev), torch.as_tensor(h, device=dev))
        return torch.nn.functional.cross_entropy(logits, torch.as_tensor(m, device=dev))

    def _measure_copying(self) -> None:
        ls = self.lesson_set
        p = self.progress
        copies = None
        idx = ls.check_idx if len(ls.check_idx) else ls.train_idx
        idx = idx[~ls.own[idx]] if len(idx) else idx  # how closely it copies the owner, not itself
        if len(idx):
            right = 0
            self.model.eval()
            with torch.no_grad():
                for k in range(0, len(idx), 512):
                    j = idx[k : k + 512]
                    logits, _ = self.model(torch.as_tensor(ls.frames[j], device=self.device),
                                           torch.as_tensor(ls.held[j], device=self.device))
                    right += int((logits.argmax(1).cpu().numpy() == ls.moves[j]).sum())
            copies = round(100 * right / len(idx), 1)
        listed = lessons_mod.listing()
        p.lessons = {
            "count": len(listed),
            "examples": int(len(ls.moves)),
            "minutes": round(sum(r["seconds"] for r in listed) / 60, 1),
            "copies": copies,
            "weight": round(self._copy_weight, 2),
            "own": ls.own_lessons,  # its own fastest clears, kept as lessons (#90)
        }


def levels_done(info: dict) -> list[dict]:
    """Levels cleared this step by tries that carry on into the next one (#88): "level_done",
    batched field by field like "episode_end" (in "final_info" when the try also ended)."""
    out = []
    for src, mask_key in ((info, "_level_done"), (info.get("final_info") or {}, "_level_done")):
        done = src.get("level_done")
        if done is None:
            continue
        mask = src.get(mask_key)
        if isinstance(done, dict):
            keys = [k for k in done if not k.startswith("_")]
            n = len(done[keys[0]])
            idx = np.where(mask)[0] if mask is not None else range(n)
            out += [{k: _plain(done[k][i]) for k in keys} for i in idx]
        else:
            idx = np.where(mask)[0] if mask is not None else range(len(done))
            out += [done[i] for i in idx if done[i] is not None]
    return out


def curious_levels(info: dict, n: int) -> list[str]:
    """Per worker, the level where curiosity pays at the picture this step led to, or "" (#112).
    A worker whose try just ended was reset in the same step: its info is the new try's, which
    says nothing, so it counts as "" (that picture is a level's start, well known anyway)."""
    v, mask = info.get("curious"), info.get("_curious")
    if v is None:
        return [""] * n
    return [str(v[i]) if (mask is None or mask[i]) and v[i] else "" for i in range(n)]


def finished_attempts(info: dict) -> list[dict]:
    """The "episode_end" summaries of workers whose attempt ended this step. With same-step
    autoreset the vector env files the last step's info under "final_info"."""
    final = info.get("final_info") or {}
    ends = final.get("episode_end")
    if ends is None:
        return []
    mask = final.get("_episode_end", info.get("_final_info"))
    if isinstance(ends, dict):  # batched field by field: {"distance": array, "_distance": mask, ...}
        keys = [k for k in ends if not k.startswith("_")]
        n = len(ends[keys[0]])
        idx = np.where(mask)[0] if mask is not None else range(n)
        return [{k: _plain(ends[k][i]) for k in keys} for i in idx]
    idx = np.where(mask)[0] if mask is not None else range(len(ends))
    return [ends[i] for i in idx if ends[i] is not None]


def _plain(v):
    return v.item() if hasattr(v, "item") else v


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the player network with no viewer.")
    ap.add_argument("--state", default=romcheck.START_STATE)
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--workers", type=int, default=PPOConfig.n_envs)
    args = ap.parse_args()
    trainer = Trainer(args.state, PPOConfig(n_envs=args.workers))
    trainer.start(remember=False)  # the viewer's TRAIN / PAUSE choice stays as the owner left it
    end = time.time() + args.minutes * 60
    try:
        while time.time() < end and trainer.progress.status != "error":
            time.sleep(10)
            s = trainer.progress
            print(
                f"gen {s.generation:5d}  steps {s.steps:9d}  {s.steps_per_sec:6.0f}/s  "
                f"attempts {s.episodes:6d}  avg {s.avg_distance:7.1f}  best {s.best_distance:5d}  clears {s.clears}",
                flush=True,
            )
            levels = "  ".join(
                f"{lv}:{st['clear_rate']}%" + (f" {st['best_time']}s" if st.get("best_time") else "")
                for lv, st in s.levels.items() if lv in s.unlocked
            )
            print(f"           frontier {s.frontier}   clear rates {levels}", flush=True)
            for lv, pr in (s.practice or {}).items():
                spots = "  ".join(f"x{sp['x']}:{sp['pass_rate']}%" for sp in pr["spots"])
                print(f"           practice {lv} {pr['attempts']:5d} tries   {spots}", flush=True)
    finally:
        trainer.stop()
        if trainer.progress.status == "error":
            print(trainer.progress.message, flush=True)


if __name__ == "__main__":
    main()
