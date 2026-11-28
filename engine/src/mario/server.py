"""The engine's server: streams the showcase game to the viewer and takes its controls.

    uv run python -m mario.server        # http://localhost:8765

WebSocket /ws/live sends binary PNG frames and JSON status messages; it receives
{"type": "buttons", "buttons": [...]}, {"type": "mode", "mode": "watch"|"takeover"},
{"type": "speed", "value": n}, {"type": "reset"}, {"type": "train", "action": "start"|"pause"}
and {"type": "replay", "id": ...}.

Recordings: GET /api/replays lists them; POST /api/replays/{id}/video makes an MP4 in a child
process (the server's one emulator belongs to the live screen); GET /api/replays/{id}/video
downloads it.

Training runs in the same process (a background thread driving worker processes). After each
generation the new weights go straight to the showcase game's network player.
"""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import replay
from .game import Game
from .train import Trainer

HOST, PORT = "127.0.0.1", 8765
WEB_DIST = Path(__file__).resolve().parents[3] / "web" / "dist"
STATUS_EVERY = 0.2  # seconds between status messages


def create_app(game: Game | None = None, trainer: Trainer | None = None, start: bool = True) -> FastAPI:
    game = game or Game()
    trainer = trainer or Trainer()
    trainer.on_weights = lambda weights: game.policy.set_weights(weights, trainer.progress.generation)
    if trainer.progress.generation > 0:  # a checkpoint was loaded: show what it has learned
        game.policy.set_weights(trainer.cpu_weights(), trainer.progress.generation)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        resume = None
        if start:
            game.start()
            if trainer.wanted:
                resume = asyncio.create_task(resume_training(game, trainer))
        yield
        if resume:
            resume.cancel()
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

    def snapshot() -> dict:
        return {**game.snapshot(), "training": trainer.snapshot()}

    @app.get("/api/status")
    def status():
        return snapshot()

    videos: dict[str, str] = {}  # recording id -> making, error (ready ones are on disk)

    def known(rid: str) -> dict:
        try:
            return replay.load(rid)
        except (ValueError, OSError):
            raise HTTPException(404, "No such recording.")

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

        async def receive():
            while True:
                handle(game, trainer, json.loads(await ws.receive_text()))

        async def send():
            last_frame, last_status = -1, 0.0
            loop = asyncio.get_running_loop()
            while True:
                if game.frame_id != last_frame and game.frame_png:
                    last_frame = game.frame_id
                    await ws.send_bytes(game.frame_png)
                now = loop.time()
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
            if game.mode == "takeover":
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


def handle(game: Game, trainer: Trainer, msg: dict) -> None:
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
    elif kind == "train":
        if msg.get("action") == "start":
            if game.cartridge.ok:
                trainer.start()
        elif msg.get("action") == "pause":
            trainer.pause()


def main() -> None:
    import uvicorn

    uvicorn.run(create_app(), host=HOST, port=PORT, log_level="info")


if __name__ == "__main__":
    main()
