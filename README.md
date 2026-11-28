<p align="center">
  <img src="docs/images/banner.png" alt="AI Plays Mario: a neural net learns to play, coached by Qwen" width="100%">
</p>

<p align="center">
  A small neural network teaches itself <b>Super Mario Bros.</b> on a Mac, and you watch it learn
  live on a retro CRT arcade screen. It aims for the end of the game by the warp-zone route.
  <br>
  Everything runs on your own machine: no cloud and no account.
</p>

<p align="center">
  <img src="docs/images/ai-clears-1-1.gif" alt="The AI clearing World 1-1 in 21.6 seconds" width="480">
  <br>
  <sub>The AI cleared World 1-1 in 21.6 seconds at generation 928. It learned this from nothing in under an hour of training.</sub>
</p>

---

## Watch it learn

![The viewer on a TV: training numbers on the left, the live game in the middle, the warp route, learning chart and Hall of Fame on the right](docs/images/viewer-tv.png)

The viewer is built to sit on a TV. Everything fits on one screen, and **⛶ FULL SCREEN** hides the browser around it.

| | |
|---|---|
| **The live game** | The newest network plays on the CRT screen. It is swapped in after every round of training, so you see it improve as it happens. |
| **Training** | Generation, the level it is learning, how often it clears it, average distance, flags reached, and moves per second across 8 emulators. |
| **Warp route** | The way to the end: 1-1 › 1-2 ⇒ 4-1 › 4-2 ⇒ 8-1 › 8-2 › 8-3 › 8-4. Each level shows as locked, open with its clear rate, or being learned. The bar marks where training dies (red) and the hard spots it is practicing (▼). |
| **Learning chart** | Average distance per generation, with each generation's best run and the flagpole. |
| **Coach** | Qwen's latest note in plain words, the problems it sees, what it changed (✓) or wasn't allowed to (✗), and any lesson it asks you for. **ASK** for a look now. |
| **Hall of Fame** | Every run that reaches a flag is recorded. Press ▶ to replay it on the CRT, or **MAKE MP4** to save a video. |
| **Take over** | Press **Y** on an Xbox controller (or **T**) and play yourself. Hand back the same way. |
| **Teach** | Press **TEACH** (or **View + Y**, or **L**) and show it how. Your play is saved as lessons; it learns to copy them, then practices from where you began. |

<p align="center">
  <img src="docs/images/training-panels.png" alt="Training, on-screen and controller panels" width="300">
  &nbsp;&nbsp;
  <img src="docs/images/progress-panels.png" alt="Warp route, practice spots, learning chart, Hall of Fame and coach panels" width="300">
</p>

## How it learns

```mermaid
flowchart LR
    E["8 emulators<br/>play in the background"] -->|"what they saw, what they did,<br/>what it earned"| N["Neural network<br/>on the Mac's GPU"]
    N -->|"a better network,<br/>every ~2 seconds"| E
    N -->|"the newest network"| S["The CRT screen<br/>you watch"]
    D["Where runs keep dying"] -->|"practice there"| E
    R["The warp route"] -->|"unlock the next level"| E
    T["Your lessons<br/>(Teach mode)"] -->|"copy these moves"| N
    T -->|"start attempts here"| E
    Q["Qwen 3.6 coach<br/>(local, in Ollama)"] -->|"explains deaths, tunes<br/>training within limits"| N
    Q -.->|"asks you for a lesson"| T
```

- **It learns by trying.** It's rewarded for getting further right and for reaching the flag (most of all for taking a warp zone), and penalised for dying. Nobody tells it how to play. It uses PPO, a standard reinforcement-learning method.
- **It sees what you see**, the last four frames of the screen, plus its own hands: the move it just made, and how long it has held jump. The second part is how it learned that holding A longer makes it jump higher.
- **It practices the hard parts.** It saves the game as it plays, notices where runs keep dying, and starts half of its attempts just before those spots.
- **It follows the route.** When it clears a level reliably (60% of runs), the next level on the warp route unlocks. It keeps playing the earlier levels so it doesn't forget them.
- **You can teach it.** In Teach mode, your play is saved as lessons. The network first learns to pick the move you picked on the same screen, then keeps a pull towards your moves while it trains, and starts some attempts exactly where your lessons began. Show it a warp once, and it gets hundreds of tries from there.
- **A coach keeps an eye on it.** A local **Qwen 3.6** model (through [Ollama](https://ollama.com)) checks training every 5 minutes, or when you press ASK. It sees training's numbers and screenshots from just before recent deaths. It explains in plain words what's going wrong and where. It can point practice at a spot, turn exploration up or down, nudge a reward a little, or ask you for a lesson. Every change is checked against fixed limits, and anything outside them is refused and shown.

## How far it has got

*Updated Nov 27, 2026, 22:30 (generation 3,410, about two hours of training on an Apple M5 Pro).*

| Level | Status | Runs | Clears | Best · average | What the coach says |
|---|---|---:|---:|---|---|
| 1-1 | ✅ learned | 11,208 | 93% (fastest 21.6 s) | flag · x 3,090 | Mastered. |
| 1-2 | 🟢 learning now | 5,529 | not yet | x 3,161 · x 2,926 | Stuck at the moving lifts around x 2,600, never passed: *asks David for a lesson there.* |
| 4-1 → 8-4 | 🔒 unlock in turn | | | | |

- **1-2's warp zone:** the AI found it by itself once, over the ceiling, and took the world-2 pipe. The route needs the **left-most pipe, to world 4**, which now pays four times as much.
- **Taught:** 4 lessons (1.3 minutes of play). It picks the same move as David 85% of the time.
- **Coach:** Qwen 3.6 looks at training every 5 minutes and writes its notes in the COACH panel.

Every release is in the [changelog](CHANGELOG.md), and what's planned is in the [issues](../../issues).

## How it compares

People have taught computers to play *Super Mario Bros.* before, but mostly one piece at a time. Here's what we found in November 2026:

| | Others | This project |
|---|---|---|
| **A neural network that learns by trying (PPO)** | Common. The furthest result we found, [numz/Super-mario-bros-PPO-pytorch](https://github.com/numz/Super-mario-bros-PPO-pytorch), cleared 29 of 32 levels, with a separate network for each level. Most projects, such as [ppo_mario](https://github.com/BSP36/ppo_mario) and [a Hugging Face 1-1 model](https://huggingface.co/tsilva/SuperMarioBros-NES_Level1), stop at 1-1 or world 1. | One network, from 1-1 toward 8-4 along the warp route, with levels unlocking in turn. |
| **An LLM that plays Mario itself** | A newer research topic. [A Stanford student project](https://cs224r.stanford.edu/projects/pdfs/CS_224R__Final_Project_Report.pdf) trained a Qwen vision model with PPO, [VL-RL](https://github.com/Vxtzq/VL-RL) has Qwen 3.6 play directly, and the [Orak benchmark](https://arxiv.org/pdf/2506.03610) tests LLMs on Mario. Their common finding ([ICLR 2026](https://iclr.cc/media/iclr-2026/Slides/10007223.pdf)): an LLM can *say* "jump over the pipe" but can't time the jump. | The LLM doesn't play. Qwen **coaches** a fast network that does. |
| **An LLM coaching the player** | Not found. | Qwen reads training's numbers and screenshots, explains what's going wrong, adjusts training within fixed limits, and asks you for lessons. |
| **Learning from a person** | Not found in the Mario projects we looked at. | **Teach mode**: it copies your play, then practices from where you began. |
| **Practicing the hard parts** | The idea comes from research (Go-Explore: return to promising places and try again). | Save points as it plays, and half its attempts start just before where it keeps failing. |
| **Going for the warp zones** | Not found. | Rewards for the route's warp (the world-4 pipe in 1-2), and less for the wrong pipe. |
| **Watching it live** | Usually a training log or a video afterward. | A CRT viewer with live training, a Hall of Fame of replays, sound, and a TV layout. |

The methods themselves are known. As far as we could find, this combination isn't. That comes from a web search, not a full survey, so something similar could exist unpublished. Recent research is moving toward agents that handle many levels, for example [a 2026 NYU paper on generalizing Mario agents](https://arxiv.org/pdf/2611.16175). A possible next step for this project is a "world model" learner (such as DreamerV3), which practices inside its own model of the game and needs fewer real attempts.

## Run it yourself

**You need:** a Mac with Apple Silicon, [uv](https://docs.astral.sh/uv/), Node 20+, and your own copy of the Super Mario Bros. NES ROM. That can be the plain release or the *Super Mario Bros. + Duck Hunt* two-game cartridge. [Ollama](https://ollama.com) with `qwen3.6:35b-a3b` is only needed for the coach. An Xbox controller paired over Bluetooth is optional.

### The first time

```bash
git clone https://github.com/thededman/ai-plays-mario.git
cd ai-plays-mario
cp "/path/to/your/Super Mario Bros.nes" roms/
```

### Start

Use two Terminal windows, in this order.

**1. The engine:** the emulators, training, the coach, and the live stream.

```bash
cd ai-plays-mario/engine && uv sync && uv run python -m mario.server
```

**2. The viewer:**

```bash
cd ai-plays-mario/web && npm install && npm run dev
```

Then open **http://localhost:5173**.

- **First start ever:** the engine recognizes your cartridge and makes a start point for every level on the route. Press **TRAIN** once.
- **Every start after that:** training picks up exactly where it stopped, and switches itself back on if it was on. You don't need to press anything. If the screen says **TRAINING IS OFF**, it was paused, so press TRAIN.
- **For a long run** (overnight), stop the Mac from sleeping, since sleep pauses training. Start the engine like this instead:

  ```bash
  cd ai-plays-mario/engine && caffeinate -i uv run python -m mario.server
  ```

- **To train without the viewer:**

  ```bash
  cd ai-plays-mario/engine && uv run python -m mario.train --minutes 480
  ```

  Run it while the engine isn't running. Only one can train at a time, and a second one is refused.

### Stop without losing anything

- **Press Ctrl+C in the engine's window.** It saves the network and its history, remembers whether training was on, and stops within a few seconds. Tested: stopped at generation 3,398, it saved generation 3,399.
- **PAUSE TRAINING** in the viewer saves too.
- **It also saves on its own every 5 generations** (every 10–15 seconds), so a crash or power cut loses only the last few seconds.
- **Closing the viewer is harmless.** Training runs in the engine.
- **If the engine was started from Claude Code** (its preview), it stops when that session closes, and it saves as it stops. To keep training independent of Claude Code, start it in your own Terminal as above.

**What does lose progress:**
- Deleting the `runs/` folder.
- `git clean -x`, which deletes ignored folders, and `runs/` is ignored on purpose.
- Copying `runs/` back over itself while the engine is running.

A force quit (`kill -9`) loses at most the last 10–15 seconds.

### Where the progress is

Everything is in `runs/` on your Mac. It is never put in git, so **back it up**.

| In `runs/` | What it is |
|---|---|
| `Level1-1/latest.pt` | **the network**: everything it has learned, plus training's numbers and the coach's settings |
| `Level1-1/training.json` | whether training was on (so it switches back on after a restart) |
| `Level1-1/latest.v1.pt`, `latest.v2.pt` | older networks, kept when the network changed shape |
| `mario.db` | every run's result (where it died, how far it got) |
| `lessons/` | your Teach mode lessons |
| `replays/`, `videos/` | Hall of Fame recordings and MP4s |
| `coach.jsonl` | the coach's notes |

### Back up and restore

```bash
cd ai-plays-mario && scripts/backup.sh
```

This copies `runs/` into `~/AI-Plays-Mario-backups/runs-<date-time>/`. Add a folder to back up elsewhere, for example `scripts/backup.sh /Volumes/MyDrive`. It's safe while training runs. Time Machine also covers it if you use it.

**To restore:**
1. Stop the engine (Ctrl+C).
2. Rename `runs/` to keep it, for example `mv runs runs-old`.
3. Copy the backup in, for example `cp -R ~/AI-Plays-Mario-backups/runs-2026-11-27-2232 runs`.
4. Start the engine.

**Controls when you take over:**

| | Xbox controller | Keyboard |
|---|---|---|
| Move | D-pad or left stick | Arrows or WASD |
| Jump (hold for higher) | B | X or K |
| Run | A or X | Z or J |
| Start / Select | Menu / View | Enter / Shift |
| Take over / hand back | Y | T |
| Teach (play, saved as lessons) | View + Y | L |

The pad uses the NES layout: jump on the right-hand button (B), run on the bottom and left ones (A, X), as on the NES pad. To jump on A instead, press **JUMP ON B ⇄** in the controller panel. The choice is remembered.

## What's inside

```
engine/   Python: the emulator (stable-retro), training (PyTorch on the Mac's GPU),
          recordings, and a FastAPI server that streams the game to the viewer
web/      React + TypeScript: the CRT cabinet viewer
roms/     your own ROM (never committed)
runs/     training progress, recordings, and videos (never committed)
```

## Credits and notes

- Built with [stable-retro](https://github.com/Farama-Foundation/stable-retro), [PyTorch](https://pytorch.org), [Gymnasium](https://gymnasium.farama.org), [FastAPI](https://fastapi.tiangolo.com), [React](https://react.dev) and [Vite](https://vite.dev). The pixel fonts are *Press Start 2P* and *VT323* (SIL Open Font License).
- **Not affiliated with or endorsed by Nintendo.** *Super Mario Bros.* is a trademark of Nintendo. This repository contains **no game ROM and no game assets**. Bring your own legally owned copy. The game pictures above are screenshots of the AI playing.
- Made with [Claude Code](https://claude.com/claude-code).
