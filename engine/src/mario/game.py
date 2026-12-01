"""The showcase game: one emulator in a background thread, streamed to the viewer.

The emulator allows one instance per process, so it lives here alone. Training runs its own
emulators in worker processes; this one is what the owner watches and plays. In WATCH mode the
latest trained network plays it (a random stand-in until there is one), so the learning shows
on screen as it happens: whole runs from 1-1 with 3 lives, as a person plays (see screenrun.py).
"""

from __future__ import annotations

import gzip
import io
from collections import deque
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from . import ghosts, lessons, replay, romcheck, screenrun, tries as tries_mod
from .preprocess import ACTION_NAMES
from .players import HumanPlayer, PolicyPlayer, RandomPlayer, ReplayPlayer
from .llm_player import LLMPlayer, default_client
from . import ram as ram_map
from .ram import MarioState, read_state

FPS = 60
RESPAWN_FRAMES = 900  # longest a lost life takes to play out (TIME UP, "WORLD 1-1", the level again)
STUCK_FRAMES = 600  # watch mode: restart an attempt after 10 s without getting farther
# (never during a level's ending: from 1-1's flag to 1-2 takes 13.5 s, 10.8 s of it with no new
# ground, and counting that as stuck sent fast clears back to the start of 1-1)
SPEEDS = (1, 2, 4, 8)
PAD_ORDER = ("LEFT", "RIGHT", "UP", "DOWN", "B", "A", "SELECT", "START")  # how the viewer lists them
INPUT_LOG = 8  # button changes kept for the viewer's frame stream
SAVE_EVERY = 120  # frames between the screen's save points in WATCH (2 s), for TRAIN ME HERE
SAVES_PER_LEVEL = 60
SAVE_LEAD = 64  # TRAIN ME HERE starts at least this far before the spot asked about


def encode_png(frame: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


@dataclass
class Stats:
    episodes: int = 0
    deaths: int = 0
    clears: int = 0
    best_x: dict[str, int] = field(default_factory=dict)  # level -> farthest x reached
    death_x: dict[str, list[int]] = field(default_factory=dict)  # level -> where Mario died


class Game:
    def __init__(self, start_state: str = romcheck.START_STATE):
        self.start_state = start_state
        self.random = RandomPlayer()
        self.human = HumanPlayer()
        self.policy = PolicyPlayer()
        self.qwen = LLMPlayer(default_client)  # QWEN PLAYS: the local model takes the controller (#119)
        # watch: the AI plays; takeover: the owner plays; teach (TRAIN in the viewer): the owner plays and
        # it's saved as lessons; tries: the AI tries his newest lesson 5 times; replay: a recording;
        # qwen: the coach's model plays, turn by turn (#119)
        self.mode = "watch"
        self.speed = 1
        self.stats = Stats()
        self.state: MarioState | None = None
        self.cartridge = romcheck.RomStatus(False, "Not checked yet.")
        self.fps = 0.0
        self.frame_png: bytes | None = None
        self.frame_id = 0
        self._lock = threading.Lock()
        self._reset_requested = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._was_dying = False
        self._attempt_best = 0
        self._map_best: dict[int, int] = {}
        self._area = None
        self._since_best = 0
        self._respawn_wait = 0  # frames left for a lost life to play out (Mario not back yet)
        self._live = True  # Mario is in play: a level is running and he isn't dying
        self._death_x = 0
        self._start_level: str | None = None
        self._on_flag = False
        self._level_done = False  # the flag (or the axe) was reached: the ending plays out
        # Set by the server: () -> (level being learned, levels unlocked). RESET in Take over and
        # Teach goes to the level training is learning.
        self.focus = None
        # WATCH: the run on the screen, from 1-1 with 3 lives (None while the owner plays, or after
        # he hands back mid-level: the next run starts when that attempt ends)
        self.runbook = screenrun.RunBook()
        self.run: screenrun.ScreenRun | None = None
        self._episode_start_level: str | None = None
        self.recorder = replay.Recorder()  # every frame of the attempt on screen
        self._players_used: set[str] = set()
        self.replaying: ReplayPlayer | None = None
        # GHOST RACE (#120): the level's other saved clears, run beside the replay on the screen
        self.ghost_race: dict | None = None
        self.ghost_view: dict | None = None  # where each ghost is on the latest frame, for the viewer
        self.ghost_seq = 0
        self._mode_before_replay = "watch"
        self.last_recording: str | None = None
        self.episode_state = start_state  # the start point this attempt began from
        self._capture_pending: str | None = None  # a new level reached that has no start point yet
        # Teach mode: the lesson being recorded (state when it began, level, x, buttons)
        self.lesson: dict | None = None
        self._lesson_end_pending: str | None = None
        self.lessons_saved = 0  # this session
        self.last_lesson: str | None = None
        self.last_lesson_level: str | None = None
        self._teach_level: str | None = None  # TRAIN ME HERE: the level to teach at
        self._teach_state: bytes | None = None  # ...or the exact place, when there is one
        # Save points from WATCH: {level: deque([x, state])}, so TRAIN ME HERE can start near
        # the spot the AI asked about instead of at the level's start (#76)
        self.saves: dict[str, deque] = {}
        self._save_frame = 0
        # Set by the server: (level, x, reason, png, state) -> a new check-in, when the tries
        # after a lesson mostly fail
        self.check_in = None
        self._session_lessons: list[dict] = []  # lessons of this TRAIN session, for the tries after it
        self._after_teach = "watch"  # where the owner went when he left TRAIN
        # After a TRAIN session: the AI tries the newest lesson on screen (see tries.py)
        self.tries: tries_mod.LessonTries | None = None
        # Set by the server: (lesson saved at) -> building, studying, ready or unstudied
        self.lesson_stage = None
        self.on_lesson = None  # callback(lesson id) when one is saved (the server rebuilds the examples)
        # The game's sound, frame by frame (mono 16-bit), for viewers that turned sound on.
        # Only at 1x speed: sped up, it would be noise.
        self.audio: deque[tuple[int, bytes]] = deque(maxlen=240)
        self.audio_seq = 0
        self.audio_rate = 0.0
        # For the coach: what the screen looked like just before the AI's recent deaths
        self._recent_frames: deque = deque(maxlen=40)
        self._death_pending: tuple[str, int, str] | None = None
        self.death_shots: deque[dict] = deque(maxlen=12)
        # The buttons the game gets, whoever presses them (the AI, the owner, a replay): the held
        # set and its latest changes, for the viewer's pad. input_seq counts the changes;
        # frame_no counts frames into the attempt on screen.
        self.frame_no = 0
        self.held: frozenset[str] = frozenset()
        self.input_seq = 0
        self._input_log: deque[dict] = deque(maxlen=INPUT_LOG)
        self._input_view: dict = self._make_input_view()

    # --- control from the server -------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="showcase-game", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def set_mode(self, mode: str) -> None:
        if mode in ("watch", "takeover", "teach", "qwen"):
            if mode == "qwen" and self.mode != "qwen":
                self.qwen.start()  # the model as COACH SETUP has it now
                self._reset_requested = True  # a run of its own, from 1-1
            elif self.mode == "qwen" and mode == "watch":
                self._reset_requested = True  # the network's run starts over
            if self.mode == "replay":
                self._end_replay(to=mode)
            if self.mode == "tries":
                self.tries = None  # The owner moved on: the tries stop
                self._reset_requested = mode == "watch"
            if self.mode == "teach" and mode != "teach":
                self._lesson_end_pending = "handback"  # the game thread saves it
                self._after_teach = mode
            if mode == "teach" and self.mode != "teach":
                self._session_lessons = []
            self.mode = mode
            if mode == "watch":
                self.human.set_buttons(())

    def play_replay(self, rid: str) -> dict:
        """Show a recording on the screen. Any mode button (or its end) goes back."""
        rec = replay.load(rid)
        if self.mode != "replay":
            self._mode_before_replay = self.mode
        self._clear_ghosts()  # (a ghost race sets its ghosts again after this)
        self.replaying = ReplayPlayer(rec)
        self.mode = "replay"
        self._reset_requested = True
        return {k: v for k, v in rec.items() if k != "frames"}

    def set_lives(self, on: bool) -> None:
        """LIVES: the game's own 3 lives, or lives that never run out. A WATCH run starts over."""
        if bool(on) == self.runbook.lives_on:
            return
        self.runbook.set_lives(on)
        if self.mode == "watch":
            self._reset_requested = True

    def teach_at(self, level: str, x: int | None = None, state: bytes | None = None) -> None:
        """TRAIN ME HERE: Teach mode just before the spot the AI asked for help with: the exact
        place when the check-in carries one (after the tries), else the newest WATCH save point
        on that level at least SAVE_LEAD before x, else the level's start."""
        self._teach_level = level
        self._teach_state = state or (self.save_before(level, x) if x else None)
        self.set_mode("teach")
        self._reset_requested = True

    def save_before(self, level: str, x: int) -> bytes | None:
        """The save point on `level` closest before x - SAVE_LEAD (None: none there yet)."""
        best = None
        for sx, state in self.saves.get(level, ()):
            if sx <= x - SAVE_LEAD and (best is None or sx > best[0]):
                best = (sx, state)
        return best[1] if best else None

    def _keep_save(self, env) -> None:
        """WATCH: keep a save point every 2 s where Mario stands alive, for TRAIN ME HERE."""
        self._save_frame += 1
        st = self.state
        if self._save_frame < SAVE_EVERY or st is None or not self._live or not st.on_ground:
            return
        self._save_frame = 0
        self.saves.setdefault(st.level, deque(maxlen=SAVES_PER_LEVEL)).append((st.x, env.em.get_state()))

    def start_ghost_race(self, level: str, data: dict) -> dict:
        """GHOST RACE (#120): the level's fastest clear plays on the screen, and every other saved
        clear of it runs beside it as a ghost."""
        leader = ghosts.leader_of(data)
        others = [t for t in data["tracks"] if t["id"] != leader["id"]]
        info = self.play_replay(leader["id"])
        gens = sorted(t["generation"] for t in data["tracks"])
        self.ghost_race = {"level": level, "tracks": others, "leader_gen": leader["generation"],
                           "count": len(others), "from_gen": gens[0], "to_gen": gens[-1]}
        return info

    def _clear_ghosts(self) -> None:
        if self.ghost_race or self.ghost_view:
            self.ghost_race = self.ghost_view = None
            self.ghost_seq += 1

    def _move_ghosts(self, env) -> None:
        """Each frame of a ghost race: where every ghost is now, in the picture's pixels."""
        race, st = self.ghost_race, self.state
        if not race or not self.replaying or st is None:
            return
        left = st.x - int(env.get_ram()[ram_map.SCREEN_X])  # the camera's left edge
        items = ghosts.positions(race["tracks"], self.replaying.played - 1, left, st.area_ptr)
        self.ghost_view = {"type": "ghosts", "frame": self.replaying.played, "items": items}
        self.ghost_seq += 1

    def _end_replay(self, to: str | None = None) -> None:
        self._clear_ghosts()
        self.replaying = None
        self.mode = to or self._mode_before_replay
        self._reset_requested = True

    def set_speed(self, speed: int) -> None:
        if speed in SPEEDS:
            self.speed = speed

    def request_reset(self) -> None:
        self._reset_requested = True

    def check_cartridge(self) -> romcheck.RomStatus:
        self.cartridge = romcheck.check()
        return self.cartridge

    @property
    def player(self):
        if self.mode == "replay" and self.replaying:
            return self.replaying
        if self.mode in ("takeover", "teach"):
            return self.human
        if self.mode == "qwen":
            return self.qwen
        return self.policy if self.policy.ready else self.random  # watch, tries

    def snapshot(self) -> dict:
        """What the viewer's panels show, sent a few times a second."""
        s = self.stats
        level = self.state.level if self.state else None
        return {
            "type": "status",
            "cartridge": {"ok": self.cartridge.ok, "message": self.cartridge.message},
            "mode": self.mode,
            "player": self.player.name,
            "generation_playing": self.policy.generation if self.player is self.policy else None,
            "speed": self.speed,
            "fps": round(self.fps, 1),
            "audio_rate": self.audio_rate,
            "state": self.state.to_dict() if self.state else None,
            "episodes": s.episodes,
            "deaths": s.deaths,
            "clears": s.clears,
            "best_x": s.best_x,
            "death_x": s.death_x.get(level, [])[-50:] if level else [],
            "replay": self._replay_snapshot(),
            "ghost_race": {k: v for k, v in self.ghost_race.items() if k != "tracks"} if self.ghost_race else None,
            "teach": {
                "recording": self.lesson is not None,
                "seconds": round(self.lesson["recorder"].count / 60, 1) if self.lesson else 0,
                "level": self.lesson["level"] if self.lesson else None,
                "saved": self.lessons_saved,
                "last": self.last_lesson,
            },
            "last_recording": self.last_recording,
            "moves": list(ACTION_NAMES),  # every move the network can choose (#78)
            "run": self.run.view(self.runbook.best_for(self.run.mode)) if self.run else None,
            "qwen": self.qwen.view() if self.mode == "qwen" else None,
            "qwen_best": self.runbook.bests.get("qwen"),
            "lives_on": self.runbook.lives_on,
            "tries": self.tries.view() if self.tries and self.mode == "tries" else None,
        }

    def input_snapshot(self) -> dict:
        """The pad as the game sees it, sent to the viewer when the buttons change."""
        return self._input_view  # built in the game thread, so the server never reads a deque mid-change

    def _note_input(self, held: frozenset[str], who: str) -> None:
        self.frame_no += 1
        if held == self.held and self._input_log:
            return
        self.held = held
        self._input_log.append({"frame": self.frame_no, "held": pad_list(held), "x": self.state.x if self.state else 0})
        self._input_view = self._make_input_view(who)
        self.input_seq += 1

    def _make_input_view(self, who: str = "") -> dict:
        return {"type": "input", "player": who, "held": pad_list(self.held), "frame": self.frame_no,
                "log": list(self._input_log)}

    def _replay_snapshot(self) -> dict | None:
        r = self.replaying
        if not r:
            return None
        info = {k: r.rec.get(k) for k in ("id", "level", "end_level", "source", "player", "generation", "seconds")}
        return {**info, "progress": round(r.progress, 3)}

    # --- the loop ------------------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            if not self.check_cartridge().ok:
                self._stop.wait(2.0)  # wait for the owner to drop a ROM in roms/
                continue
            if romcheck.missing_route_states(self.cartridge.cartridge):
                # Start points for the route's levels are made with an emulator of their own,
                # in a child process: this process's one emulator is the screen's.
                subprocess.run([sys.executable, "-m", "mario.romcheck"], check=False, capture_output=True)
            self._play()

    def _play(self) -> None:
        import stable_retro as retro

        env = retro.make(
            self.cartridge.cartridge.game,
            state=self.start_state,
            inttype=romcheck.inttype(),
            use_restricted_actions=retro.Actions.ALL,
            render_mode="rgb_array",
        )
        buttons = env.buttons  # this core's order, e.g. B, None, SELECT, START, UP, ...
        loaded_state = self.start_state

        def load(name: str):
            nonlocal loaded_state
            if name != loaded_state:
                env.load_state(name, romcheck.inttype())
                loaded_state = name
            return env.reset()

        def have(name: str) -> bool:
            return (romcheck.game_dir(self.cartridge.cartridge) / f"{name}.state").exists()

        def reset():
            # A recording starts from its own start point. In WATCH a new run starts at 1-1 (the
            # start card shows first); in Take over and Teach, RESET goes to the start of the
            # level training is learning.
            nonlocal loaded_state
            self.run = None
            if self.mode == "replay" and self.replaying:
                return load(self.replaying.rec["state"])
            if self.mode == "tries" and self.tries:
                # Where the owner's lesson began (the emulator as it was then)
                env.em.set_state(self.tries.state)
                loaded_state = None  # the next start point loads afresh
                frame, *_ = env.step(np.zeros(len(buttons), np.int8))
                return frame, {}
            if self.mode in ("watch", "qwen"):
                self.run = self.runbook.new_run(who="qwen" if self.mode == "qwen" else "network")
                self.episode_state = self.start_state
                return load(self.start_state)
            if self.mode == "teach" and self._teach_state:
                env.em.set_state(self._teach_state)  # TRAIN ME HERE, near the spot
                self._teach_state = self._teach_level = None
                loaded_state = None
                frame, *_ = env.step(np.zeros(len(buttons), np.int8))
                return frame, {}
            focus = self._teach_level or self._focus_level()
            self._teach_level = None
            name = romcheck.state_name(focus) if focus else self.start_state
            self.episode_state = name if have(name) else self.start_state
            return load(self.episode_state)

        def restart_level():
            """After a game over (or, for the AI outside a run, a death or getting stuck): for the
            AI a new run from 1-1; for the owner the start of the level Mario is on."""
            if self.mode in ("watch", "qwen"):
                return reset()
            level = self.state.level if self.state else None
            name = romcheck.state_name(level) if level else self.start_state
            if not have(name):
                name = self.start_state
            self.episode_state = name
            return load(name)

        try:
            frame, _ = reset()
            self._new_episode(frame)
            tick = time.perf_counter()
            frames, fps_t0 = 0, tick
            card_shown = False  # the picture under a start or results card has been sent
            while not self._stop.is_set():
                if self._reset_requested:
                    self._reset_requested = False
                    if self.lesson is not None:
                        # A lesson can't run across a jump to another start: keep what was played
                        self._end_lesson("handback")
                    frame, _ = reset()
                    self._new_episode(frame)
                    card_shown = False
                run = self.run
                if run and self.mode not in ("watch", "qwen"):
                    self.run = run = None  # The owner took over (or a recording plays): the run is set aside
                tr = self.tries if self.mode == "tries" else None
                if self.mode == "tries" and tr is None:
                    self.mode = "watch"  # (stopped)
                    self._reset_requested = True
                    continue
                if tr and tr.phase != "trying":
                    # Under a card (studying, MADE IT / FELL, the summary) the game holds still.
                    nxt = self._tries_next(tr)
                    if nxt == "try":
                        if tr.results:  # try 1 starts where the studying card showed; the rest go back
                            frame, _ = reset()
                            self._new_episode(frame)
                        tr.start_try()
                    elif nxt == "watch":
                        self.tries = None
                        self.mode = "watch"
                        frame, _ = reset()  # a new run
                        self._new_episode(frame)
                    if nxt:
                        card_shown = False
                    if not card_shown:
                        self.frame_png = encode_png(frame)
                        self.frame_id += 1
                        card_shown = True
                    self._stop.wait(1 / FPS)
                    tick = time.perf_counter()
                    continue
                if run and run.phase != "playing":
                    # Under the start or the results card the game holds still.
                    if run.phase_done():
                        if run.phase == "start":
                            run.go()
                        else:
                            frame, _ = reset()  # the next run
                            self._new_episode(frame)
                            card_shown = False
                    if not card_shown:
                        self.frame_png = encode_png(frame)
                        self.frame_id += 1
                        card_shown = True
                    self._stop.wait(1 / FPS)
                    tick = time.perf_counter()
                    continue
                stepped = 0
                for _ in range(self.speed):
                    if self.mode == "qwen" and not self.qwen.ready_to_act(frame, env.get_ram()):
                        break  # Qwen is thinking: the game holds still (#119)
                    stepped += 1
                    self._teach_before_frame(env)
                    player = self.player
                    held = player.act(self.state, frame, ram=env.get_ram())
                    self._note_input(held, player.name)
                    if self.lesson is not None:
                        self.lesson["recorder"].add(held)
                    if self.mode != "replay":
                        self.recorder.add(held)
                        self._players_used.add(player.name)
                    action = np.array([1 if b in held else 0 for b in buttons], dtype=np.int8)
                    frame, _, terminated, truncated, _ = env.step(action)
                    self._keep_audio(env)
                    self._recent_frames.append(frame)
                    self.state = read_state(env.get_ram())
                    if self.mode == "replay":
                        self._move_ghosts(env)
                        if self.replaying is None or self.replaying.done:
                            self._end_replay()
                            break
                        continue
                    self._teach_after_frame(terminated)
                    r = env.get_ram()  # x counts only in play (not across a level's change)
                    self._live = r[ram_map.OPER_TASK] == 3 and r[ram_map.PLAYER_STATE] == 0x08
                    outcome = self._track()
                    self._keep_death_shot()
                    if self.mode == "watch":
                        self._keep_save(env)
                    self._maybe_capture_level_start(env)
                    if self.mode == "tries":
                        tr = self.tries
                        if tr and tr.phase == "trying":
                            st = self.state
                            result = tr.judge(st.level, st.x, self._live, st.on_flagpole or st.victory, outcome,
                                              terminated or truncated)
                            if result:
                                tr.done_try(result)
                        if not tr or tr.phase != "trying":
                            card_shown = False
                            break  # to the card (or to the lesson's start, just after TRAIN)
                        continue
                    run = self.run
                    if run and run.phase == "playing":
                        if not run.lives_on:
                            # Lives never run out (#77): keep the game's count topped up, so it
                            # never reaches game over. A death still costs the try.
                            lives = int(env.get_ram()[ram_map.LIVES])
                            if lives < 2 or lives >= 0x80:
                                env.data.memory.assign(ram_map.LIVES, "|u1", 2)
                        end = self._run_frame(run, outcome, terminated or truncated, self._live)
                        if outcome == "stuck" and not end:
                            # Stuck for 10 s costs a life, as the clock running out would: one
                            # tick left on it, and the game's own TIME UP takes the life. The
                            # screen says so (#94): it looked like the clock jumped from 300.
                            run.stuck_here(self.state.level, self.state.x, STUCK_FRAMES / FPS)
                            for addr, digit in zip(ram_map.TIME_DIGITS, (0, 0, 1)):
                                env.data.memory.assign(addr, "|u1", digit)
                        if end:
                            self._end_run(run, end)
                            card_shown = False
                            break
                        continue
                    if outcome or terminated or truncated:
                        frame, _ = restart_level()
                        self._new_episode(frame)
                        card_shown = False
                        break
                if not stepped and self.mode == "qwen":
                    self._stop.wait(1 / FPS)  # (the picture on screen is already this one)
                    tick = time.perf_counter()
                    continue
                self.frame_png = encode_png(frame)
                self.frame_id += 1
                frames += 1
                now = time.perf_counter()
                if now - fps_t0 >= 1.0:
                    self.fps = frames * self.speed / (now - fps_t0)
                    frames, fps_t0 = 0, now
                tick += 1 / FPS
                delay = tick - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                else:
                    tick = time.perf_counter()
        finally:
            env.close()

    def _new_episode(self, frame: np.ndarray) -> None:
        self.frame_no = 0  # the frame stream counts from the start of each attempt
        self._input_log.clear()
        self._input_view = self._make_input_view()
        self.input_seq += 1
        self.stats.episodes += 1
        self._was_dying = False
        self._attempt_best = 0
        self._map_best: dict[int, int] = {}  # each map's furthest x (bonus rooms start x again)
        self._area = None
        self._since_best = 0
        self._respawn_wait = 0
        self._start_level = None
        self._on_flag = False
        self._level_done = False
        self._episode_start_level = None
        self.recorder.clear()
        self._players_used = set()
        self.state = None
        for p in (self.policy, self.random, self.human, self.qwen):
            p.reset(frame)

    def _run_frame(self, run: screenrun.ScreenRun, outcome: str | None, over: bool, live: bool = True) -> str | None:
        """One frame of a run: how it is going, and how it ended if it just did. `live`: Mario is
        in play (his x is the level's, not the last one's while the next loads)."""
        st = self.state
        run.tick(st.x if live else None, st.lives)
        if outcome == "death" and run.died():
            return "stuck"  # endless lives: the level's last try (STUCK AT 1-3)
        if over:
            return "game_over"  # the last life is gone
        if not run.next_level(st.level):
            return "warp"  # off the speedrun: a warp pipe isn't allowed
        unlocked = (self.focus() or (None, None))[1] if self.focus else None
        if unlocked and run.level not in unlocked and run.who != "qwen":  # (Qwen goes as far as it can)
            return "edge"  # a level training hasn't unlocked: never played, so the run ends here (#84)
        if st.victory and st.level == "8-4":
            return "won"
        return None

    def _end_run(self, run: screenrun.ScreenRun, end: str) -> None:
        """The results card shows; the best run is kept, and so is its recording."""
        summary = run.finish(end, self.runbook.best_for(run.mode))
        self.runbook.finished(summary, run.new_best)
        if run.new_best and summary["cleared"] and self.state:
            self._record_flag(self.state, reason="run")

    def _tries_next(self, tr: tries_mod.LessonTries) -> str | None:
        """Under a card: "try" when the next try should start, "watch" when the tries are over."""
        if tr.phase == "studying":
            tr.stage = self.lesson_stage(tr.saved_at) if self.lesson_stage else "ready"
            if tr.stage in ("ready", "unstudied") or tr.waited() >= tries_mod.STUDY_WAIT:
                return "try"
            return None
        if tr.phase == "between" and tr.waited() >= tries_mod.BETWEEN_SECONDS:
            if tr.finished:
                tr.set_phase("done")
                if tr.made < tries_mod.CHECK_IN_BELOW and self.check_in:
                    # It still can't: it asks again, at the same place (#76)
                    self.check_in(tr.level, tr.goal_x or tr.start_x + SAVE_LEAD,
                                  f"Hey, I only made it {tr.made} of {tries_mod.TRIES} times. Could you show me once more?",
                                  self.frame_png, tr.state)
                return None
            return "try"
        if tr.phase == "done" and tr.waited() >= tries_mod.DONE_SECONDS:
            return "watch"
        return None

    def _start_tries(self) -> None:
        """The owner left TRAIN for WATCH: the AI tries his newest lesson (that has something to try)."""
        lessons_kept, self._session_lessons = self._session_lessons, []
        for les in reversed(lessons_kept):
            t = tries_mod.LessonTries.from_lesson(les)
            if t:
                self.tries = t
                self.mode = "tries"
                self._reset_requested = True
                return

    def _keep_death_shot(self) -> None:
        """The AI just died on screen: keep the picture from about a third of a second earlier."""
        if not self._death_pending or not self._recent_frames:
            return
        level, x, how = self._death_pending
        self._death_pending = None
        frames = list(self._recent_frames)
        before = frames[max(0, len(frames) - 20)]
        self.death_shots.append(
            {"at": time.time(), "level": level, "x": x, "how": how, "png": encode_png(before),
             "generation": self.policy.generation}
        )

    def _keep_audio(self, env) -> None:
        samples = env.em.get_audio()  # this frame's sound: (n, 2) int16, stereo
        if self.speed != 1 or not len(samples):
            return
        if not self.audio_rate:
            self.audio_rate = float(env.em.get_audio_rate())
        mono = ((samples[:, 0].astype(np.int32) + samples[:, 1]) // 2).astype("<i2")
        self.audio_seq += 1
        self.audio.append((self.audio_seq, mono.tobytes()))

    def audio_since(self, seq: int) -> tuple[int, bytes]:
        """The sound after chunk `seq`, joined, and the newest chunk's number."""
        chunks = [(n, b) for n, b in list(self.audio) if n > seq]
        if not chunks:
            return seq, b""
        return chunks[-1][0], b"".join(b for _, b in chunks)

    # --- teach mode ----------------------------------------------------------------------

    def _teach_before_frame(self, env) -> None:
        """Save a lesson the owner handed back, and start one when he is teaching and Mario can move."""
        if self._lesson_end_pending:
            self._end_lesson(self._lesson_end_pending)
            self._lesson_end_pending = None
            if self._after_teach == "watch" and self.mode == "watch":
                self._start_tries()
            self._session_lessons = [] if self.mode != "teach" else self._session_lessons
        if self.mode != "teach" or self.lesson is not None or self.state is None:
            return
        r = env.get_ram()
        st = read_state(r)
        # Mario in play: after a death the level is running (task 3) a moment before he is put
        # back, and his x then read 0 though he started at 1064 (#76)
        if st.dying or st.in_pit or r[ram_map.OPER_TASK] != 3 or r[ram_map.PLAYER_STATE] != 0x08:
            return
        self.lesson = {
            "state": env.em.get_state(),  # before this frame's buttons: playback starts here
            "level": st.level,
            "start_x": st.x,
            "max_x": st.x,  # how far the owner got: what the tries after it aim for
            "recorder": replay.Recorder(),
        }

    def _teach_after_frame(self, terminated: bool) -> None:
        les, st = self.lesson, self.state
        if les is None or st is None:
            return
        if st.level == les["level"] and self._live and not (st.dying or st.in_pit):
            les["max_x"] = max(les["max_x"], st.x)
        if st.dying or st.in_pit or terminated:
            self._end_lesson("death")
        elif st.level != les["level"]:
            self._end_lesson("level")  # the next level gets a lesson of its own
        elif les["recorder"].count >= lessons.MAX_FRAMES:
            self._end_lesson("long")

    def _end_lesson(self, end: str) -> None:
        les, self.lesson = self.lesson, None
        if les is None:
            return
        lid = lessons.save(
            cartridge=self.cartridge.cartridge.game,
            state=les["state"],
            recorder=les["recorder"],
            level=les["level"],
            start_x=les["start_x"],
            end=end,
        )
        if lid:
            self.lessons_saved += 1
            self.last_lesson = lid
            self.last_lesson_level = les["level"]
            self._session_lessons.append(
                {"id": lid, "state": les["state"], "level": les["level"], "start_x": les["start_x"],
                 "max_x": les["max_x"], "end": end, "seconds": round(les["recorder"].count / 60, 1)}
            )
            if self.on_lesson:
                self.on_lesson(lid)

    def _maybe_capture_level_start(self, env) -> None:
        """A level reached on screen that has no start point yet (one off the route, like 1-3)
        gets one, taken on its first playable frame, so it can be restarted and recorded."""
        lv = self._capture_pending
        st = self.state
        if not lv or st is None or st.level != lv:
            return
        r = env.get_ram()
        if r[ram_map.OPER_TASK] != 3 or st.dying or not st.on_ground:
            return
        path = romcheck.game_dir(self.cartridge.cartridge) / f"{romcheck.state_name(lv)}.state"
        if not path.exists():
            with gzip.open(path, "wb") as f:
                f.write(env.em.get_state())
        self._capture_pending = None

    def _record_flag(self, st: MarioState, reason: str = "flag") -> None:
        """A run on screen reached a flag (the owner's), or was the AI's best run so far: keep it,
        from the start of the attempt."""
        players = self._players_used - {"replay"}
        if not players or not self.recorder.count:
            # Nothing was played since the attempt began: a replay at its flag when a mode button
            # was pressed, and the mode changed mid-frame. It made empty recordings (#122).
            return
        player = "human" if players == {"human"} else "network" if players == {"network"} else "+".join(sorted(players))
        self.last_recording = replay.save(
            cartridge=self.cartridge.cartridge.game,
            state=self.episode_state,
            recorder=self.recorder,
            level=self._episode_start_level or st.level,
            end_level=st.level,
            distance=st.x,
            reason=reason,
            source="screen",
            player=player,
            generation=self.policy.generation if "network" in players else None,
        )
        if player != "human":  # the AI clears levels all the time now: keep its best, not all
            replay.prune(self.episode_state, source="screen")

    def _focus_level(self) -> str | None:
        f = self.focus() if self.focus else None
        return f[0] if f else None

    def _track(self) -> str | None:
        """Record progress and deaths. "death" or "stuck" when the AI's attempt has one (outside a
        run it then restarts; in a run it costs a life)."""
        st = self.state
        if st is None:
            return None
        level = st.level
        if self._start_level is None:
            self._start_level = level
        if self._episode_start_level is None:
            self._episode_start_level = level
        watching = self.mode in ("watch", "tries", "qwen")
        if st.on_flagpole or st.victory:
            if not self._on_flag:
                self.stats.clears += 1
                self._on_flag = True
                if self.run is None and self.mode != "tries":  # a run is kept whole, at its end, if it was the best
                    self._record_flag(st)
            self._level_done = True
            return None
        self._on_flag = False
        if level != self._start_level:
            # On into the next level (a flagpole, or a warp pipe now and then): the screen carries on there,
            # with the AI or with the owner, and a death from now on restarts this level.
            self._start_level, self._attempt_best, self._since_best = level, 0, 0
            self._map_best, self._area = {}, None
            self._was_dying = False
            self._level_done = False
            if not (romcheck.game_dir(self.cartridge.cartridge) / f"{romcheck.state_name(level)}.state").exists():
                self._capture_pending = level
        if self._live and st.area_ptr != self._area:
            # Into a bonus room, or back out (#77): new ground counts on each map from its own
            # furthest x, as in training, so a coin room isn't 10 s of being stuck.
            if self._area is not None:
                self._map_best[self._area] = self._attempt_best
            self._area = st.area_ptr
            self._attempt_best, self._since_best = self._map_best.get(st.area_ptr, 0), 0
        if not self._live:
            pass  # a level changing, a death, "WORLD 1-2": Mario's x isn't the level's yet
        elif self._respawn_wait:
            # A life was lost: wait for Mario to be back (at the level's start or its middle,
            # behind where he died), then new ground counts from there.
            self._respawn_wait -= 1
            if (st.x < self._death_x and not (st.dying or st.in_pit)) or not self._respawn_wait:
                self._respawn_wait = 0
                self._attempt_best, self._since_best = st.x, 0
        elif st.x > self._attempt_best:
            self._attempt_best, self._since_best = st.x, 0
        else:
            self._since_best += 1
            if watching and not self._level_done and self._since_best >= STUCK_FRAMES:
                self._since_best = -STUCK_FRAMES  # (time for the life it costs to play out)
                return "stuck"
        if self._live and st.x > self.stats.best_x.get(level, 0):
            self.stats.best_x[level] = st.x
        died = (st.dying or st.in_pit) and not self._was_dying
        self._was_dying = st.dying or st.in_pit
        if died:
            if watching and self.mode != "qwen":  # (the coach's death pictures are the network's)
                self._death_pending = (level, st.x, "pit" if st.in_pit else "hit")
            self.stats.deaths += 1
            self.stats.death_x.setdefault(level, []).append(st.x)
            # Mario comes back at the level's start or its middle: ground counts anew once he's
            # back, and the death and the "WORLD 1-2" screen aren't being stuck.
            self._respawn_wait, self._death_x = RESPAWN_FRAMES, st.x
            # In a run the game plays on through its lives; outside one the AI starts over.
            return "death" if watching else None
        return None


def pad_list(held) -> list[str]:
    """Held buttons in the viewer's order (the emulator also has buttons the NES pad lacks)."""
    return [b for b in PAD_ORDER if b in held]
