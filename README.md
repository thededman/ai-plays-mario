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
| **Warp route** | The way to the end: 1-1 › 1-2 ⇒ 4-1 › 4-2 ⇒ 8-1 › 8-2 › 8-3 › 8-4. Each level shows as locked, open with its clear rate, or being learnt. The bar marks where training dies (red) and the hard spots it is practicing (▼). |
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
    D["Where runs keep dying"] -->|"practise there"| E
    R["The warp route"] -->|"unlock the next level"| E
    T["Your lessons<br/>(Teach mode)"] -->|"copy these moves"| N
    T -->|"start attempts here"| E
    Q["Qwen 3.6 coach<br/>(local, in Ollama)"] -->|"explains deaths, tunes<br/>training within limits"| N
    Q -.->|"asks you for a lesson"| T
```

- **It learns by trying.** It's rewarded for getting further right and for reaching the flag (most of all for taking a warp zone), and penalised for dying. Nobody tells it how to play. It uses PPO, a standard reinforcement-learning method.
- **It sees what you see**, the last four frames of the screen, plus its own hands: the move it just made, and how long it has held jump. The second part is how it learned that holding A longer makes it jump higher.
- **It practises the hard parts.** It saves the game as it plays, notices where runs keep dying, and starts half of its attempts just before those spots.
- **It follows the route.** When it clears a level reliably (60% of runs), the next level on the warp route unlocks. It keeps playing the earlier levels so it doesn't forget them.
- **You can teach it.** In Teach mode, your play is saved as lessons. The network first learns to pick the move you picked on the same screen, then keeps a pull towards your moves while it trains, and starts some attempts exactly where your lessons began. Show it a warp once, and it gets hundreds of tries from there.
- **A coach keeps an eye on it.A local **Qwen 3.6** model (through [Ollama](https://ollama.com)) checks training every 5 minutes, or when you press ASK. It sees training's numbers and screenshots from just before recent deaths. It explains in plain words what's going wrong and where. It can point practice at a spot, turn exploration up or down, nudge a reward a little, or ask you for a lesson. Every change is checked against fixed limits, and anything outside them is refused and shown.

## How far it has got

*Updated Nov 27, 2026, on an Apple M5 Pro.*

| Level | Status | Runs | Clears | Best |
|---|---|---:|---:|---:|
| 1-1 | ✅ learned | 7,993 | 85% (fastest 21.6 s) | flag |
| 1-2 | 🟢 learning now: next goal, the warp to world 4 | 762 | not yet | x 1,203 |
| 4-1 → 8-4 | 🔒 unlock in turn | | | |

Every release is in the [changelog](CHANGELOG.md), and what's planned is in the [issues](../../issues).

## Run it yourself

**You need:** a Mac with Apple Silicon, [uv](https://docs.astral.sh/uv/), Node 20+, and your own copy of the Super Mario Bros. NES ROM. That can be the plain release or the *Super Mario Bros. + Duck Hunt* two-game cartridge. [Ollama](https://ollama.com) with `qwen3.6:35b-a3b` is only needed for the coach. An Xbox controller paired over Bluetooth is optional.

```bash
git clone https://github.com/thededman/ai-plays-mario.git
cd ai-plays-mario
cp "/path/to/your/Super Mario Bros.nes" roms/
```

Start the engine (emulators, training, live stream):

```bash
cd engine && uv sync && uv run python -m mario.server
```

Start the viewer in a second terminal:

```bash
cd web && npm install && npm run dev
```

Open **http://localhost:5173** and press **TRAIN**.

The engine recognizes your cartridge and makes a start point for every level on the route. Training remembers where it left off and switches itself back on after a restart. To train without the viewer, overnight, for example:

```bash
cd engine && uv run python -m mario.train --minutes 480
```

Checkpoints, history, recordings, and videos stay in `runs/` on your Mac.

**Controls when you take over:**

| | Xbox controller | Keyboard |
|---|---|---|
| Move | D-pad or left stick | Arrows or WASD |
| Jump (hold for higher) | A | X or K |
| Run | X or B | Z or J |
| Start / Select | Menu / View | Enter / Shift |
| Take over / hand back | Y | T |
| Teach (play, saved as lessons) | View + Y | L |

## What's inside

```
engine/   Python: the emulator (stable-retro), training (PyTorch on the Mac's GPU),
          recordings, and a FastAPI server that streams the game to the viewer
web/      React + TypeScript: the CRT cabinet viewer
roms/     your own ROM (never committed)
runs/     training progress, recordings and videos (never committed)
```

## Credits and notes

- Built with [stable-retro](https://github.com/Farama-Foundation/stable-retro), [PyTorch](https://pytorch.org), [Gymnasium](https://gymnasium.farama.org), [FastAPI](https://fastapi.tiangolo.com), [React](https://react.dev) and [Vite](https://vite.dev). The pixel fonts are *Press Start 2P* and *VT323* (SIL Open Font License).
- **Not affiliated with or endorsed by Nintendo.** *Super Mario Bros.* is a trademark of Nintendo. This repository contains **no game ROM and no game assets**. Bring your own legally owned copy. The game pictures above are screenshots of the AI playing.
- Made with [Claude Code](https://claude.com/claude-code).
