# AI Plays Mario

A local Ollama model (`qwen3.6:35b-a3b`) coaches a small reinforcement-learning network that
learns Super Mario Bros, shown live in a retro CRT viewer. Personal project, runs on the owner's
Mac (Apple Silicon).

## Layout

- `engine/`: Python 3.12 (uv). Emulator, training (PyTorch, MPS), the Qwen coach, and a
  FastAPI server that streams the game to the viewer. Python here is a one-off exception to
  the NestJS rule (the owner, Nov 27 2026): the emulator and training tools only exist in Python.
- `web/`: the viewer, React + Vite + TypeScript. CRT arcade cabinet look. Our own art only:
  no Nintendo logos or characters in the app's design; the game feed is the only game imagery.
- `roms/`: the owner's own ROM. **Never commit, attach or upload it.**

## How a change goes out

- An issue for each request (who asked, when, their words, done when).
- One request, one PR (`Closes #n`), one CHANGELOG entry, one tag `vX.Y.Z`.
- The owner's approval recorded on the PR before merge (his comment, or his chat words copied
  into a comment marked as recorded from the session, with the date).
- The PR says how it was tested.
- TIMELOG.md: one line per working day; cross-check at each release with
  `python3 ~/.claude/scripts/claude-hours.py AI-Plays-Mario`.

## Run it

    cd engine && uv run python -m mario.server     # engine on http://localhost:9000
    cd web && npm run dev                           # viewer on http://localhost:1985
    cd engine && uv run python -m mario.train       # training alone, no viewer

## Things to know

- stable-retro allows **one emulator per process**. The showcase game owns the server
  process's emulator; training emulators live in worker processes, and `MarioEnv` opens its
  emulator on first reset (gymnasium builds a throwaway copy in the main process).
- With same-step autoreset, a finished attempt's summary arrives under
  `info["final_info"]["episode_end"]`, batched field by field (`train.finished_attempts`).
- Switching git branches can restart Vite's dev server without its `/api` proxy; restart it.
- The owner often has the engine and viewer running (and may be teaching): don't edit `web/src` in
  his checkout mid-session (the viewer reloads). Work in a git worktree and test against a
  separate engine (`MARIO_RUNS_DIR=<scratch>`, port 8766) and viewer
  (`MARIO_ENGINE=http://127.0.0.1:8766 npx vite --port 5174`).
