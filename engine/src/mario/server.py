"""The engine's server: streams the showcase game to the viewer and takes its controls.

    uv run python -m mario.server        # http://localhost:8765

WebSocket /ws/live sends binary PNG frames and JSON status messages; it receives
{"type": "buttons", "buttons": [...]}, {"type": "mode", "mode": "watch"|"takeover"},
{"type": "speed", "value": n}, {"type": "reset"}, {"type": "train", "action": "start"|"pause"}
{"type": "replay", "id": ...}, {"type": "lesson", "action": "discard_last"} and
{"type": "sound", "on": true|false}; mode can also be "teach" (the owner plays and it is saved as
lessons). Binary messages are PNG frames (they start with the PNG signature, byte 0x89) or,
for a viewer with sound on, the game's sound: b"A" then mono 16-bit little-endian samples.

Recordings: GET /api/replays lists them; POST /api/replays/{id}/video makes an MP4 in a child
process (the server's one emulator belongs to the live screen); GET /api/replays/{id}/video
downloads it.

Training runs in the same process (a background thread driving worker processes). After each
generation the new weights go straight to the showcase game's network player.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import evolution, ghosts, lessons, llm, replay, romcheck
from .coach import Coach, make_client
from .overnight import Overnight
from .game import Game
from .train import Trainer

HOST, PORT = "127.0.0.1", 8765
WEB_DIST = Path(__file__).resolve().parents[3] / "web" / "dist"
STATUS_EVERY = 0.2  # seconds between status messages
NET_EVERY = 0.1  # at most this often: a look inside the network, for viewers that asked
INPUT_EVERY = 1 / 30  # at most this often: the pad's changes (at 8x speed they come faster than a screen can show)


def create_app(game: Game | None = None, trainer: Trainer | None = None, start: bool = True, coach: Coach | None = None) -> FastAPI:
    game = game or Game()
    trainer = trainer or Trainer()
    coach = coach or Coach(trainer, game)
    coach.hold = lambda: game.mode == "qwen"  # the model is playing (#119): reviews wait
    trainer.on_weights = lambda weights: game.policy.set_weights(weights, trainer.progress.generation)
    game.focus = lambda: (trainer.progress.frontier, list(trainer.progress.unlocked))
    if trainer.progress.generation > 0:  # a checkpoint was loaded: show what it has learned
        game.policy.set_weights(trainer.cpu_weights(), trainer.progress.generation)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        resume = None
        if start:
            game.start()
            coach.start()
            if trainer.wanted:
                resume = asyncio.create_task(resume_training(game, trainer))
            overnight.resume()  # OVERNIGHT was on when the engine stopped: it carries on (#88)
        yield
        if resume:
            resume.cancel()
        overnight.close()
        coach.stop()
        trainer.stop()
        game.stop()

    app = FastAPI(title="AI Plays Mario engine", lifespan=lifespan)
    app.state.game = game
    app.state.trainer = trainer
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    builder = LessonBuilder()
    overnight = Overnight(trainer, coach)
    app.state.overnight = overnight

    def lesson_saved(lid: str) -> None:
        builder.request()
        coach.answered(game.last_lesson_level)  # The owner trained it there: its check-in is answered

    game.on_lesson = lesson_saved
    game.check_in = coach.check_in  # the screen asks again when its tries after a lesson mostly fail
    game.lesson_stage = lambda saved_at: lesson_stage(builder, trainer, saved_at)
    app.state.builder = builder
    app.state.coach = coach

    night = {"at": 0.0, "report": None}

    def snapshot() -> dict:
        snap = {**game.snapshot(), "training": trainer.snapshot()}
        snap["teach"]["building"] = builder.status
        snap["coach"] = coach.snapshot()
        if time.time() - night["at"] > 2.0:  # (the report reads training's numbers: not 5 times a second)
            night["at"], night["report"] = time.time(), overnight.report()
        snap["overnight"] = night["report"]
        return snap

    @app.get("/api/status")
    def status():
        return snapshot()


    # --- COACH SETUP (#96): which local server the coach's model runs on ---------------------

    def _setup_body(body: dict) -> llm.CoachSettings:
        """Settings from the viewer. `api_key` (#139): a string sets the key ("" removes it); left
        out, the saved key is kept, but only for the address it was saved for."""
        key = body.get("api_key")
        try:
            s = llm.CoachSettings(on=bool(body.get("on", True)), kind=str(body.get("kind", "ollama")),
                                  url=str(body.get("url", "")), model=str(body.get("model", "")),
                                  api_key=str(key or "")).clean()
        except ValueError as e:
            raise HTTPException(400, str(e))
        if key is None and s.url == coach.settings.url:
            s.api_key = coach.settings.api_key
        return s

    @app.get("/api/coach/setup")
    def coach_setup():
        """What the coach uses now, the local servers that answer (with their models), and which
        model suits this computer."""
        gb = llm.memory_gb()
        return {"settings": coach.snapshot()["setup"], "servers": llm.find_servers(coach.settings),
                "memory_gb": gb, "advice": llm.advice(gb)}

    @app.post("/api/coach/models")
    def coach_models(body: dict):
        """One server's models, asked with the API key typed in COACH SETUP (#139). (In a POST, so
        the key never goes in an address.)"""
        s = _setup_body(body)
        return llm.probe(s.kind, s.url, timeout=3, api_key=s.api_key) or {"models": [], "none": True}

    @app.post("/api/coach/setup")
    def coach_save(body: dict):
        coach.configure(_setup_body(body))
        return coach.snapshot()["setup"]

    @app.post("/api/coach/test")
    def coach_test(body: dict):
        """One short question to the chosen model, with the game's screen: does it answer, and
        can it read pictures? Nothing is saved."""
        s = _setup_body(body)
        client = make_client(s)
        if client is None:
            return {"ok": True, "says": "No coach: the AI learns on its own.", "seconds": 0}
        ok, why = client.available()
        if not ok:
            return {"ok": False, "why": why}
        schema = {"type": "object", "properties": {"says": {"type": "string"}}, "required": ["says"]}
        shot = [game.frame_png] if game.frame_png else []
        t0 = time.time()
        try:
            answer = client.ask("You are checking that you can coach an AI that plays an old video game.",
                                "In one short sentence, say what you see on this game screen. Answer as JSON.",
                                shot, schema, timeout=180)
        except (OSError, ValueError, KeyError) as e:
            return {"ok": False, "why": f"It didn't answer: {e}"}
        return {"ok": True, "says": str(answer.get("says", ""))[:300], "seconds": round(time.time() - t0, 1),
                "pictures": bool(shot) and getattr(client, "images_ok", True)}

    videos: dict[str, str] = {}  # recording id -> making, error (ready ones are on disk)

    def known(rid: str) -> dict:
        try:
            return replay.load(rid)
        except (ValueError, OSError):
            raise HTTPException(404, "No such recording.")

    @app.get("/api/help/{rid}.png")
    def help_picture(rid: int):
        """The AI's check-in: the screen just before a death near where it asks for help."""
        png = coach.picture(rid)
        if png is None:
            raise HTTPException(404, "No picture for that check-in.")
        return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/replays")
    def replays():
        recs = replay.listing()
        for r in recs:
            r["video_status"] = "ready" if r["video"] else videos.get(r["id"], "none")
        return recs

    @app.post("/api/replays/{rid}/play")
    def play(rid: str):
        known(rid)
        return game.play_replay(rid)

    @app.post("/api/replays/{rid}/video")
    async def make_video(rid: str):
        known(rid)
        if (replay.VIDEOS_DIR / f"{rid}.mp4").exists():
            return {"status": "ready"}
        if videos.get(rid) == "making":
            return {"status": "making"}
        videos[rid] = "making"

        async def run():
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "mario.replay", "video", rid,
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
            )
            _, err = await proc.communicate()
            videos[rid] = "ready" if proc.returncode == 0 else "error"
            if proc.returncode != 0:
                print(f"video {rid} failed: {err.decode(errors='replace')[-500:]}", flush=True)

        asyncio.create_task(run())
        return {"status": "making"}

    races: dict[str, str] = {}  # level -> making, error: GHOST RACE tracks being made (#120)

    @app.get("/api/ghosts")
    def ghost_levels():
        """The levels with enough saved clears for a ghost race, and any being made."""
        return {"levels": ghosts.levels(), "making": races}

    @app.post("/api/ghosts/{level}")
    async def ghost_race(level: str):
        if level not in romcheck.ROUTE:
            raise HTTPException(404, "No such level.")
        data = ghosts.cached(level)
        if data:
            game.start_ghost_race(level, data)
            return {"status": "playing"}
        if len(ghosts.recordings(level)) < ghosts.MIN_RUNS:
            raise HTTPException(409, f"{level} needs at least {ghosts.MIN_RUNS} saved clears for a race.")
        if races.get(level) == "making":
            return {"status": "making"}
        races[level] = "making"

        async def run():
            # The tracks need an emulator to play each clear back: a child process, as for videos
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "mario.ghosts", "build", level,
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
            )
            _, err = await proc.communicate()
            made = ghosts.cached(level) if proc.returncode == 0 else None
            if made:
                races.pop(level, None)
                game.start_ghost_race(level, made)
            else:
                races[level] = "error"
                print(f"ghost race {level} failed: {err.decode(errors='replace')[-500:]}", flush=True)

        asyncio.create_task(run())
        return {"status": "making"}

    evolutions: dict[str, str] = {}  # level -> making, error: EVOLUTION VIDEOS being made (#121)

    @app.get("/api/evolution")
    def evolution_videos():
        """Levels an evolution video can be made for, which are being made, and which are ready."""
        levels = ghosts.levels()
        ready = {lv: p.name for lv in levels if (p := evolution.latest(lv))}
        return {"levels": levels, "making": evolutions, "ready": ready}

    @app.post("/api/evolution/{level}")
    async def make_evolution(level: str):
        if level not in romcheck.ROUTE:
            raise HTTPException(404, "No such level.")
        if len(ghosts.recordings(level)) < ghosts.MIN_RUNS:
            raise HTTPException(409, f"{level} needs at least {ghosts.MIN_RUNS} saved clears for a video.")
        if evolutions.get(level) == "making":
            return {"status": "making"}
        evolutions[level] = "making"

        async def run():
            # The clears are played back in an emulator: a child process, as for the MP4s
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "mario.evolution", level,
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
            )
            _, err = await proc.communicate()
            if proc.returncode == 0:
                evolutions.pop(level, None)
            else:
                evolutions[level] = "error"
                print(f"evolution video {level} failed: {err.decode(errors='replace')[-500:]}", flush=True)

        asyncio.create_task(run())
        return {"status": "making"}

    @app.get("/api/evolution/{level}/video")
    def get_evolution(level: str):
        if level not in romcheck.ROUTE:
            raise HTTPException(404, "No such level.")
        path = evolution.latest(level)
        if path is None:
            raise HTTPException(404, "No video yet.")
        return FileResponse(path, media_type="video/mp4", filename=f"ai-plays-mario-{path.stem}.mp4")

    @app.get("/api/replays/{rid}/video")
    def get_video(rid: str):
        known(rid)
        path = replay.VIDEOS_DIR / f"{rid}.mp4"
        if not path.exists():
            raise HTTPException(404, "No video yet.")
        return FileResponse(path, media_type="video/mp4", filename=f"ai-plays-mario-{rid}.mp4")

    @app.post("/api/cartridge/check")
    def cartridge_check():
        st = game.check_cartridge()
        return {"ok": st.ok, "message": st.message}

    @app.websocket("/ws/live")
    async def live(ws: WebSocket):
        await ws.accept()

        sound = {"on": False}
        # The pad's changes go only to viewers that ask for them: an older viewer page would
        # take one for a status message and stop drawing.
        pad = {"on": False}
        net = {"on": False}  # the look inside the network: only while this viewer shows it

        async def receive():
            while True:
                msg = json.loads(await ws.receive_text())
                if msg.get("type") == "sound":
                    sound["on"] = bool(msg.get("on"))  # this viewer only
                    continue
                if msg.get("type") == "pad":
                    pad["on"] = bool(msg.get("on"))  # this viewer only
                    continue
                if msg.get("type") == "net":
                    net["on"] = bool(msg.get("on"))  # this viewer only
                    continue
                if msg.get("type") == "coach" and msg.get("action") == "ask":
                    coach.ask_now()
                    continue
                handle(game, trainer, msg, builder, coach, overnight)

        async def send():
            last_frame, last_status = -1, 0.0
            last_input, last_input_t = -1, 0.0
            last_ghosts = game.ghost_seq
            last_net, last_net_t, net_off = -1, 0.0, ""
            last_audio = game.audio_seq
            loop = asyncio.get_running_loop()
            while True:
                if sound["on"]:
                    last_audio, pcm = game.audio_since(last_audio)
                    if pcm:
                        await ws.send_bytes(b"A" + pcm)
                else:
                    last_audio = game.audio_seq
                if game.frame_id != last_frame and game.frame_png:
                    last_frame = game.frame_id
                    await ws.send_bytes(game.frame_png)
                now = loop.time()
                if game.ghost_seq != last_ghosts:
                    last_ghosts = game.ghost_seq
                    await ws.send_text(json.dumps(game.ghost_view or {"type": "ghosts", "frame": 0, "items": []}))
                if pad["on"] and game.input_seq != last_input and now - last_input_t >= INPUT_EVERY:
                    last_input, last_input_t = game.input_seq, now
                    await ws.send_text(json.dumps(game.input_snapshot()))
                if net["on"] and now - last_net_t >= NET_EVERY:
                    last_net_t = now
                    policy = game.policy
                    if game.player is policy and policy.decisions != last_net:
                        last_net, net_off = policy.decisions, ""
                        view = await loop.run_in_executor(None, policy.insight)  # a few ms, off the loop
                        if view:
                            await ws.send_text(json.dumps(view))
                    elif game.player is not policy:
                        why = {"human": "YOU HAVE CONTROL", "replay": "A REPLAY IS PLAYING",
                               "qwen": "QWEN IS PLAYING: IT HAS NO NETWORK TO SHOW"}.get(
                            game.player.name, "NO TRAINED NETWORK YET")
                        if why != net_off:
                            net_off, last_net = why, -1
                            await ws.send_text(json.dumps({"type": "net", "available": False, "why": why}))
                if now - last_status >= STATUS_EVERY:
                    last_status = now
                    await ws.send_text(json.dumps(snapshot()))
                await asyncio.sleep(1 / 120)

        tasks = [asyncio.create_task(receive()), asyncio.create_task(send())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
            for t in done:
                t.result()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            for t in tasks:
                t.cancel()
            if game.mode in ("takeover", "teach"):
                game.human.set_buttons(())  # let go of the pad if the viewer closes

    if WEB_DIST.is_dir():
        app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="viewer")
    return app


async def resume_training(game: Game, trainer: Trainer, wait: float = 30.0) -> bool:
    """Training was on when the engine last stopped: turn it back on once the cartridge is in."""
    loop = asyncio.get_running_loop()
    end = loop.time() + wait
    while loop.time() < end:
        if game.cartridge.ok:
            trainer.start(remember=False)
            return True
        await asyncio.sleep(0.5)
    return False


class LessonBuilder:
    """Turns lessons into training examples in a child process (it needs an emulator, and this
    process's one belongs to the screen). One build at a time; a request during a build runs
    one more after it."""

    def __init__(self):
        self.status = "idle"  # idle, building, error
        self.built_at = 0.0  # when the last build ended
        self._lock = threading.Lock()
        self._again = False
        self._running = False

    def request(self) -> None:
        with self._lock:
            if self._running:
                self._again = True
                return
            self._running = True
        threading.Thread(target=self._run, name="lesson-builder", daemon=True).start()

    def _run(self) -> None:
        while True:
            self.status = "building"
            done = subprocess.run([sys.executable, "-m", "mario.lessons", "build"], capture_output=True, text=True)
            self.status = "idle" if done.returncode == 0 else "error"
            self.built_at = time.time()
            if done.returncode != 0:
                print("lesson build failed:", done.stderr[-500:], flush=True)
            with self._lock:
                if not self._again:
                    self._running = False
                    return
                self._again = False


def lesson_stage(builder: LessonBuilder, trainer: Trainer, saved_at: float) -> str:
    """How far a lesson saved at `saved_at` has got: building (examples), studying (training will
    copy it), ready, or unstudied (training isn't running, so it won't be studied for now)."""
    if builder.status == "building" or (builder.status != "error" and builder.built_at < saved_at):
        return "building"
    if trainer.lessons_waiting():
        return "studying" if trainer.can_study() else "unstudied"
    return "ready"


def handle(game: Game, trainer: Trainer, msg: dict, builder: "LessonBuilder | None" = None, coach: "Coach | None" = None,
           overnight: "Overnight | None" = None) -> None:
    kind = msg.get("type")
    if kind == "buttons":
        game.human.set_buttons(msg.get("buttons", []))
    elif kind == "mode":
        game.set_mode(msg.get("mode", ""))
    elif kind == "speed":
        game.set_speed(int(msg.get("value", 1)))
    elif kind == "reset":
        game.request_reset()
    elif kind == "replay":
        try:
            game.play_replay(str(msg.get("id", "")))
        except (ValueError, OSError):
            pass
    elif kind == "lesson" and msg.get("action") == "discard_last":
        if game.last_lesson and lessons.discard(game.last_lesson):
            game.lessons_saved = max(0, game.lessons_saved - 1)
            game.last_lesson = None
            if builder:
                builder.request()
    elif kind == "help" and coach:
        # The AI's check-in ("Hey, I need help"): LATER puts it away; TRAIN ME HERE opens Teach
        # mode at the start of that level.
        req = coach.dismiss(msg.get("id"))
        if req and msg.get("action") == "train" and game.cartridge.ok:
            game.teach_at(req["level"], req.get("x"), req.get("state"))  # near the spot it asked about
    elif kind == "lives":
        game.set_lives(bool(msg.get("on")))  # the game's own 3 lives, or lives that never run out (#77)
    elif kind == "overnight" and overnight:
        # OVERNIGHT (#88): training non-stop, the Mac kept awake, a watchdog, a morning report
        if msg.get("on") and game.cartridge.ok:
            overnight.turn_on()
        elif not msg.get("on"):
            overnight.turn_off()
    elif kind == "train":
        if msg.get("action") == "start":
            if game.cartridge.ok:
                trainer.start()
        elif msg.get("action") == "pause":
            if overnight:
                overnight.turn_off()  # The owner paused it: the night is over
            trainer.pause()


def main() -> None:
    import uvicorn

    uvicorn.run(create_app(), host=HOST, port=PORT, log_level="info")


if __name__ == "__main__":
    main()
