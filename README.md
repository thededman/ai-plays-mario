# AI Plays Mario

A small neural network learns to play Super Mario Bros on your Mac, and a local Qwen model
(through Ollama) coaches it: it watches the screen, explains why Mario keeps dying, and picks
the warp route. Watch it all live in a retro CRT viewer, and take over with an Xbox controller.

## You need

- A Mac with Apple Silicon, [uv](https://docs.astral.sh/uv/), Node 20+
- [Ollama](https://ollama.com) with `qwen3.6:35b-a3b` (`ollama pull qwen3.6:35b-a3b`)
- Your own Super Mario Bros. NES ROM, copied into `roms/` (never committed)
- Optional: an Xbox controller paired over Bluetooth (System Settings › Bluetooth)

## Start

    cd engine && uv sync && uv run python -m mario.server
    cd web && npm install && npm run dev

Then open http://localhost:5173 and press **TRAIN**. The screen shows the newest network
playing; the chart and the route bar show it improving. **PAUSE TRAINING** saves a checkpoint,
and training picks up from it next time.

Train without the viewer (say, overnight):

    cd engine && uv run python -m mario.train --minutes 480

Every run that reaches a flag is recorded. Play it again from the **Hall of Fame** panel,
or press **MAKE MP4** to save it as a video.

Training history, checkpoints, recordings and videos are kept in `runs/` (never committed).
