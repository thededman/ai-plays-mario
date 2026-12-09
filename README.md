<p align="center">
  <img src="docs/images/banner.png" alt="AI Plays Mario: a neural net learns to play, coached by Qwen" width="100%">
</p>

<p align="center">
  <img src="docs/images/hero.jpg" alt="A round chrome robot with one glowing red eye sits in a red armchair with a game controller, playing a platformer on an old wood-grain TV under an AI PLAYS neon sign" width="100%">
</p>

<p align="center">
  A small neural network teaches itself <b>Super Mario Bros.</b> on a Mac, and you watch it learn
  live on a retro CRT arcade screen. It plays every level from 1-1 to 8-4 as a speedrun, with no
  warps, learning the way we did as kids: by playing, with the instruction book.
  <br>
  Everything runs on your own machine: no cloud and no account.
</p>

<p align="center">
  <img src="docs/images/ghost-race-1-1.gif" alt="Ghost race on World 1-1: the AI's fastest clear plays while its other saved clears run beside it as see-through markers labelled with their generation, a red one for generation 185 and a cyan pack around 62,000" width="480">
  <br>
  <sub>Ghost race on World 1-1: its fastest clear plays, and every other saved clear runs beside it, from generation 185 (red) to about 62,000 (cyan). Press GHOST RACE in the viewer to watch any level this way.</sub>
</p>

---

## Watch it learn

![The viewer on a TV: training numbers, buttons and frame stream on the left, the live game in the middle, the speedrun route, the live network diagram and the coach on the right](docs/images/viewer-tv.png)

The viewer is built to sit on a TV. Everything fits on one screen, and **⛶ FULL SCREEN** hides the browser around it. On a laptop it switches to desk-size text (**VIEW: TV / LAPTOP** in the marquee), and every side panel folds to its title bar with **HIDE ▴**, so the panels you want get the room.

![The viewer on a MacBook in the laptop view: smaller text in the same three columns, with OVERNIGHT and HALL OF FAME folded to their title bars, the AI running across 2-3's bridges with Cheep-cheeps leaping in the middle, and the coach's latest note at the bottom right](docs/images/viewer-laptop.png)

**The journey, in three buttons:** **LEARN** and the AI plays on its own in 8 emulators, figuring the game out. When it gets stuck, it checks in: **HEY, I NEED HELP**. Press **TRAIN** and show it how; when you press **DONE TRAINING** it studies what you did and tries it 5 times on the screen. **WATCH** shows what it has learned so far: whole runs from 1-1.

| | |
|---|---|
| **The live game** | The newest network plays on the CRT screen, whole runs from 1-1 with 3 lives, the way a person plays, until game over. A start card comes before each run, a run clock shows in the corner, and a results card comes after: how far it got, the run clock, each level's split, and whether it beat its best run. The network is swapped in after every round of training, so you see it improve as it happens. |
| **Training** | Generation, the level it is learning, how often it clears it, average distance, flags reached, and moves per second across 8 emulators. |
| **Controller** | A pad that lights up with the buttons the game is getting right now, whoever is playing (the AI, you, or a replay), and what they do: **AI · RUN-JUMP RIGHT**, **DUCK / DOWN A PIPE**. Beside it, a frame stream of the latest presses: the frame, the buttons, Mario's x, and how many frames they were held. |
| **Speedrun** | All 32 levels, 8 worlds across and their 4 levels down, no warps. Each shows as locked, open with its clear rate, or with its fastest clear; the level being learned is outlined and the one on screen is lit. **SUM OF BEST** adds up the fastest clear of every level: the best full run it could do so far. The bar marks where training dies (red) and the hard spots it is practicing (▼). |
| **Learning chart** | Average distance per generation, with each generation's best run and the flagpole. |
| **Network** | **◉ NETWORK** under the game (or the tab beside the learning chart) shows or hides the network as it decides, drawn like the diagram in [Chrispresso's SuperMarioBros-AI](https://github.com/Chrispresso/SuperMarioBros-AI): the frames it sees, the busiest filter maps in each of its 3 picture layers, the 16 nodes that pushed hardest, and the 12 moves lit by how likely each was, the chosen one green. Cyan lines helped the move; red ones held it back. |
| **Eyes** | **◉ EYES** under the game lays a heat map over it: where the network looked, meaning the pixels that moved its choice most. In the corner, **IT SEES** shows the small gray picture it is given. |
| **Coach** | Qwen's latest note in plain words, the problems it sees, and what it changed (✓) or wasn't allowed to (✗). **ASK** for a look now. |
| **Hey, I need help** | When Qwen sees it stuck, the AI checks in over the game: where, in its own words, and the picture from just before it died there. **TRAIN ME HERE** opens TRAIN at the start of that level; **LATER** puts it away. **🔔 ALERTS** under the game adds a desktop notification (your browser asks first). |
| **Hall of Fame** | Every run that reaches a flag is recorded. Press ▶ to replay it on the CRT, or **MAKE MP4** to save a video. **HIDE** folds it to its title bar so the other panels get its room. |
| **Qwen plays** | **QWEN PLAYS** hands the controller to the coach's local model itself ([#119](../../issues/119)). Each turn it gets the screen (two pictures, a fifth of a second apart, so it can see what moves) and plain facts from the game's memory: where Mario is, and how far away the nearest enemies are. It picks one of the network's 13 moves and how long to hold it. The game waits while it thinks, so a slow model plays the same game as a fast one. Its one-line thought, its move, and its seconds per move show over the game, and its best run is kept apart from the network's. It uses the model set in **COACH SETUP**, which must be able to read pictures. Press it again to go back to WATCH. |
| **Ghost race** | In the Hall of Fame, **GHOST RACE** and a level ([#120](../../issues/120)): its fastest saved clear plays on the CRT, and every other saved clear of that level runs beside it as a see-through marker with its generation, red the oldest, cyan the newest. You see in one go how its runs changed, from its first clear to today's. The first race on a level takes a few seconds while each clear is played back to learn its track. |
| **Evolution video** | In the Hall of Fame, **🎬 VIDEO** and a level makes a 1920×1080 MP4 of how it learned that level ([#121](../../issues/121)), ready for YouTube. It shows the level's first clear, one from on the way, and its fastest side by side, each with its generation and time, over the learning curve from the training history. There's a title card and an end card with the repo's address, and no game sound, so the game's music can't get the video claimed. It takes a few seconds; **⬇** downloads it. Only clears are saved, so the video starts at the level's first clear, and the curve shows what came before. |
| **Take over** | Press **Y** on an Xbox controller (or **T**) and play yourself. Hand back the same way. |
| **Train** | Press **TRAIN** (or **View + Y**, or **L**) and show it how. Your play is saved as lessons. Press **DONE TRAINING**: it studies them (THANKS! STUDYING WHAT YOU SHOWED ME), then tries your newest lesson 5 times from where you began, each **MADE IT!** or **FELL**, and goes back to WATCH. Training keeps practicing from there too. |
| **Engine off** | The screen turns to snow, like an old TV on a dead channel, with the command to start the engine. |

<p align="center">
  <img src="docs/images/pad-panel.png" alt="The controller panel: a pad with the D-pad's right and B lit, AI RUN RIGHT, and a frame stream of the latest presses" width="400">
  &nbsp;
  <img src="docs/images/route-panel.png" alt="The speedrun panel: 32 levels in 8 world columns, the fastest clears of the first levels, the sum of best, and the practice spots" width="400">
</p>
<p align="center">
  <img src="docs/images/network-panel.png" alt="The NETWORK tab: the frames it sees, 3 columns of filter maps, 16 nodes, and 12 moves with RUN RIGHT lit green at 95%" width="400">
  &nbsp;
  <img src="docs/images/eyes.jpg" alt="EYES: a heat map over the game, brightest on the pipe Mario is jumping at and the bricks ahead, with the network's small gray view in the corner" width="400">
</p>
<p align="center">
  <img src="docs/images/tv-snow.jpg" alt="The screen with the engine off: TV snow, CH 03, and the command to start the engine" width="300">
</p>

## How it learns

```mermaid
flowchart LR
    E["8 emulators<br/>play in the background"] -->|"what they saw, what they did,<br/>what it earned"| N["Neural network<br/>on the Mac's GPU"]
    N -->|"a better network,<br/>every ~2 seconds"| E
    N -->|"the newest network"| S["The CRT screen<br/>you watch"]
    D["Where runs keep dying"] -->|"practice there"| E
    R["Every level in order<br/>(no warps)"] -->|"unlock the next level"| E
    T["Your lessons<br/>(TRAIN)"] -->|"copy these moves"| N
    T -->|"start attempts here"| E
    Q["Qwen coach<br/>(local, in Ollama or oMLX)"] -->|"explains deaths, tunes<br/>training within limits"| N
    Q -.->|"Hey, I need help"| T
```

- **It learns by trying.** It's rewarded for getting further right and for reaching the flag, more the more time is left on the clock (as the game scores it), and penalized for dying. A warp pipe ends the try with nothing. Nobody tells it how to play. It uses PPO, a standard reinforcement-learning method.
- **It sees what you see**, the last four frames of the screen (shrunk to 84×84 in gray: it reads pixels, not the game's level map), plus its own hands: the move it just made, and how long it has held jump. The second part is how it learned that holding A longer makes it jump higher.
- **It senses danger:** where the 4 nearest enemies are and how they're moving, read from the game's memory ([#93](../../issues/93)). In the gray picture a fish under water is a few pixels the size of the coral; now it knows which moving things can kill it.
- **It practices the hard parts.** It saves the game as it plays, notices where runs keep dying, and starts half of its attempts just before those spots. It also practises from where the game puts Mario back after a death past a level's halfway point, small and standing still, because that's where a run on the screen carries on from after a lost life ([#111](../../issues/111)).
- **It follows the route.** When it clears a level reliably (65% of the last 200 runs), the next level unlocks. If it's stuck below that, clearing at least 15% but no better for about 1.5 hours, the next level opens anyway and the stuck one keeps half the learning until it gets there ([#126](../../issues/126)). The levels go 1-1, 1-2, 1-3, 1-4, 2-1, and on to 8-4. It keeps playing the earlier levels so it doesn't forget them, most of all the ones it clears least. Its own fastest clears of each level become lessons too, so a level it learned on its own stays learned.
- **You can train it.** In TRAIN, your play is saved as lessons. The network first learns to pick the move you picked on the same screen, then keeps a pull toward your moves while it trains, and starts some attempts exactly where your lessons began. Show it a hard jump once, and it gets hundreds of tries from there, and 5 on the screen right away so you can see if it got it.
- **A coach keeps an eye on it.** A local **Qwen** model (through [Ollama](https://ollama.com) or [oMLX](https://github.com/jundot/omlx); the owner's runs Qwen 4 now) checks training every 5 minutes, or when you press ASK. It knows the game the way the instruction book teaches it (the controls, the power-ups, which enemies can be stomped), written into its instructions in our own words. It sees training's numbers and screenshots from just before recent deaths. It explains in plain words what's going wrong and where. It can point practice at a spot, turn exploration up or down, nudge a reward a little, or check in with you for a lesson ("Hey, I need help"). Every change is checked against fixed limits, and anything outside them is refused and shown.

## How far it has got

*Updated Dec 9, 2026, at generation 154,533, after 12 days of training on an Apple M5 Pro. The goal is a speedrun of every level in order, no warps ([#68](../../issues/68)).*

**It reached World 4-2 on its own.** Overnight on Dec 8 it cleared 3-3 for the first time, and then 3-4 and 4-1 in the same night. *Learned* means it reached 65% of its runs; *passed* means training moved on, and still practices it where it needs to.

| Level | Status | Runs from its start | Clears (last 3,000 generations) | Fastest clear | Where it stands |
|---|---|---:|---:|---:|---|
| 1-1 | ✅ learned | 112,288 | 84% | 19.3 s | Held since the first night. |
| 1-2 | ✅ learned | 26,002 | 49% | 23.9 s | Slipped from 75% while training spread over 14 levels. |
| 1-3 | ✅ learned | 17,868 | 46% | 16.2 s | Slipped from 73%, the same way. |
| 1-4 | ✅ learned | 7,934 | 65% | 15.1 s | Held. |
| 2-1 | ✅ passed | 14,822 | 8% | 23.5 s | Down from 37% on Dec 8. Its failed tries end all along the level, with no one spot that stops it. |
| 2-2 | 🟢 still learning | 46,388 | 21% | 39.3 s | The underwater level. Training moved on when it stalled ([#126](../../issues/126)), and 2-2 keeps a share of the learning until it reaches 65%. |
| 2-3 | ✅ passed | 10,215 | 15% | 24.7 s | Down from 50%. The Cheep-cheeps that leap over the bridges are its hard part. |
| 2-4 | ✅ learned | 6,173 | 62% | 15.8 s | The first castle. |
| 3-1 | ✅ passed | 6,615 | 30% | 24.5 s | Down from 49%. |
| 3-2 | ✅ passed | 2,685 | 60% | 24.6 s | First cleared Dec 5 at 3 a.m. (generation 119,322). |
| 3-3 | ✅ learned | 4,735 | 65% | 16.7 s | Opened Dec 5. After 0 clears in about 6,900 tries, its first clear came Dec 9 at 12:03 a.m. (generation 136,174). By 1 a.m. it cleared two runs in three. |
| 3-4 | ✅ passed | 2,522 | 47% | 16.5 s | The third castle. Opened Dec 9 at 12:42 a.m., first cleared at 1:09 a.m. |
| 4-1 | ✅ learned | 581 | 66% | 24.0 s | Opened Dec 9 at 3:24 a.m., first cleared six minutes later. |
| 4-2 | 🟢 learning now | 2,945 | 0% | | Opened Dec 9 at 3:54 a.m., no clear yet. Most runs die between x 1,180 and x 1,340, and the furthest got to x 2,496. Practice is aimed there. |
| 4-3 → 8-4 | 🔒 unlock in turn | | | | |

- **Checked, not a miscount.** Every 3-3 clear overnight (2,296 of them, counting practice) ended at the same place, its flagpole at x 2,409. Its saved clears, and those of 3-4 and 4-1, were played back in the emulator from the level's start with their recorded buttons, and each one reaches the flagpole or the castle's axe. There was no lesson and no code change overnight.
- **The best whole run** (generation 129,619) still went from 1-1 through 3-2 without dying, 10 levels in 287.6 seconds, and died on 3-3 at x 1,773. With 2-1 down to 8%, no whole run in training has got further yet.
- **On the screen**, a WATCH run with endless lives cleared 11 levels, 3-3 included, and reached 3-4.
- **The sum of its fastest clears** (1-1 to 4-1, 13 levels) is 284.2 seconds.
- **Whole runs from 1-1:** 83,224 in training.
- **Taught:** 62 lessons (21 minutes of play) from the owner, plus 39 of its own fastest clears kept as lessons. The owner's last lesson was on Nov 30: everything since, it learned on its own.
- **Coach:** Qwen 4 (35B-A3B) looks at training every 5 minutes, on [oMLX](https://github.com/jundot/omlx) since Dec 8. Qwen 3.6 (35B-A3B) coached it up to 3-3.
- **2-2 took the longest.** The first night it cleared once in about 22,000 tries. After the next day's fixes (its own lessons and practice by need, new depths paying at a wall, [#90](../../issues/90); and a danger sense that feels where enemies are, [#93](../../issues/93)), it cleared 2,797 times the second night. On the third night, training moved on to 2-3, and 2-4 and 3-1 followed. 3-2 was cleared for the first time on Dec 5, and 3-3 opened. 3-3 held out for four days, then fell on the night of Dec 8, with 3-4 and 4-1 right behind it.
- **Tried and not kept yet:** a curiosity bonus for screens it hasn't seen ([#112](../../issues/112)) didn't beat this in two 45-minute tests. It waits as a draft.

Every release is in the [changelog](CHANGELOG.md), and what's planned is in the [issues](../../issues).

## How it compares

People have taught computers to play *Super Mario Bros.* before, but mostly one piece at a time. Here's what we found in November 2026:

| | Others | This project |
|---|---|---|
| **A neural network that learns by trying (PPO)** | Common. The furthest result we found, [numz/Super-mario-bros-PPO-pytorch](https://github.com/numz/Super-mario-bros-PPO-pytorch), cleared 29 of 32 levels, with a separate network for each level. Most projects, such as [ppo_mario](https://github.com/BSP36/ppo_mario) and [a Hugging Face 1-1 model](https://huggingface.co/tsilva/SuperMarioBros-NES_Level1), stop at 1-1 or world 1. | One network, every level from 1-1 to 8-4 in order (no warps), with levels unlocking in turn. |
| **An LLM that plays Mario itself** | A newer research topic. [A Stanford student project](https://cs224r.stanford.edu/projects/pdfs/CS_224R__Final_Project_Report.pdf) trained a Qwen vision model with PPO, [VL-RL](https://github.com/Vxtzq/VL-RL) has Qwen 3.6 play directly, and the [Orak benchmark](https://arxiv.org/pdf/2506.03610) tests LLMs on Mario. Their common finding ([ICLR 2026](https://iclr.cc/media/iclr-2026/Slides/10007223.pdf)): an LLM can *say* "jump over the pipe" but can't time the jump. | The LLM doesn't play. Qwen **coaches** a fast network that does. |
| **An LLM coaching the player** | Not found. | Qwen reads training's numbers and screenshots, explains what's going wrong, adjusts training within fixed limits, and asks you for lessons. |
| **Learning from a person** | Not found in the Mario projects we looked at. | **TRAIN**: it copies your play, tries it 5 times on screen, then practices from where you began. It checks in when it needs you. |
| **Practicing the hard parts** | The idea comes from research (Go-Explore: return to promising places and try again). | Save points as it plays, and half its attempts start just before where it keeps failing. |
| **Speedrunning every level** | Speedrun projects usually go for warps and glitches; RL projects usually stop at a level or a world. | All 32 levels in order with no warps, scored by the game's own time bonus, with each level's fastest clear and the sum of best. |
| **Watching it live** | Usually a training log or a video afterward. | A CRT viewer with live training, a Hall of Fame of replays, sound, and a TV layout. |
| **Seeing inside the network** | [Chrispresso's SuperMarioBros-AI](https://github.com/Chrispresso/SuperMarioBros-AI) draws its whole network: 789 weights reading the level's tile map from memory. | A network of 1.7 million weights that reads pixels, shown live: where it looked, its busiest layers, and the moves it weighed. |

The methods themselves are known. As far as we could find, this combination isn't. That comes from a web search, not a full survey, so something similar could exist unpublished. Recent research is moving toward agents that handle many levels, for example [a 2026 NYU paper on generalizing Mario agents](https://arxiv.org/pdf/2611.16175). A possible next step for this project is a "world model" learner (such as DreamerV3), which practices inside its own model of the game and needs fewer real attempts.

### Leave it learning overnight

Press **☾ OVERNIGHT** and leave it.
- Training runs non-stop: tries carry on past every flag, and a fifth are whole runs from 1-1.
- The Mac is kept awake while the engine runs. Keep it on mains power.
- Training starts itself again if anything stops it.
- It doesn't check in during the night. In the morning, the **OVERNIGHT** panel (or `runs/overnight-report.md`) shows how far it got and the places it wants your help, and the top one is waiting as a check-in.
- **PAUSE LEARNING** ends the night.

## Run it yourself

**You need:** a Mac with Apple Silicon, [uv](https://docs.astral.sh/uv/), Node 20+, and your own copy of the Super Mario Bros. NES ROM. That can be the plain release or the *Super Mario Bros. + Duck Hunt* two-game cartridge. A local model server is only needed for the coach (see below). An Xbox controller paired over Bluetooth is optional.

**The coach's model** runs on your computer, on a server of your choice. In the viewer, press **⚙ SETUP** on the COACH panel. It finds the servers that are running, lists their models, suggests one for your computer's memory, and **TEST** asks it one question about the game screen before you **SAVE** ([#96](../../issues/96)).
- **[Ollama](https://ollama.com)** (the simplest to set up): `ollama pull qwen3.6:35b-a3b` with 32 GB of memory or more, or a smaller model that reads pictures, such as `qwen3-vl:8b`, with 16 GB.
- **Any server with an OpenAI-compatible API:** [LM Studio](https://lmstudio.ai) (start its server, port 1234), llama.cpp's `llama-server` (port 8080), [Jan](https://jan.ai) (port 1337), or vLLM and [oMLX](https://github.com/jundot/omlx) (port 8000; what the owner runs now, about 60 tokens a second on an M5 Pro). The coach asks the model not to think out loud first ([#141](../../issues/141)), as it does on Ollama. A server that ignores that lets a thinking model such as Qwen 3.6 write its reasoning first, and a look then takes a minute or two instead of seconds.
- **A server that asks for an API key** (oMLX does by default) shows as *asks for an API key*. Type the key in **API KEY** and press **FIND MODELS** ([#139](../../issues/139)). The key is sent only to that server's address, and the viewer never gets it back.
- **No coach** is fine too: the AI still learns.
- The choice is kept in `runs/coach_settings.json`, readable only by your account. `MARIO_COACH_KIND` (`ollama` or `openai`), `MARIO_COACH_URL`, `MARIO_COACH_MODEL`, and `MARIO_COACH_API_KEY` override it.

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

Then open **http://localhost:1985**.

- **First start ever:** the engine recognizes your cartridge and makes a start point for each of the 32 levels. Press **LEARN** once.
- **Every start after that:** training picks up exactly where it stopped, and switches itself back on if it was on. You don't need to press anything. If the screen says **LEARN IS OFF**, it was paused, so press LEARN.
- **For a long run** (overnight), stop the Mac from sleeping, since sleep pauses training. Start the engine like this instead:

  ```bash
  cd ai-plays-mario/engine && caffeinate -i uv run python -m mario.server
  ```

- **To train without the viewer:**

  ```bash
  cd ai-plays-mario/engine && uv run python -m mario.train --minutes 480
  ```

  Run it while the engine isn't running. Only one can train at a time, and a second one is refused.

### Stream it live

`http://localhost:1985/?stream` is the viewer for a live stream ([#104](../../issues/104)). It leaves out everything only the person at the Mac uses (the buttons, the controller panel, and FULL SCREEN), shows the network diagram, and puts the repo's address in the marquee.
- **In [OBS Studio](https://obsproject.com):** add a **Browser** source with that URL, **1920 × 1080** (the viewer's TV layout), and **Control audio via OBS** ticked.
- **Add `&sound`** (`/?stream&sound`) for the game's sound without a click. It plays at 1× speed only. If a browser still waits for a click, right-click the source, choose **Interact**, and click once.
- **Add `&eyes`** to show where the network looks, over the game.
- **Stream settings:** the Apple VT H264 hardware encoder at 6,000 kbps for 1080p at 30 fps leaves training nearly alone. Keep **☾ OVERNIGHT** on for an all-night stream, so the Mac stays awake.
- The stream shows the game and its music. Start with an **Unlisted** stream to see how YouTube treats it.

### Stop without losing anything

- **Press Ctrl+C in the engine's window.** It saves the network and its history, remembers whether training was on, and stops within a few seconds. Tested: stopped at generation 3,398, it saved generation 3,399.
- **PAUSE LEARNING** in the viewer saves too.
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
| `lessons/` | your lessons (from TRAIN) |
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
| Train it (play, saved as lessons) | View + Y | L |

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

## License

The code is [MIT-licensed](LICENSE): use it, change it, and share it, keeping the copyright notice.
The license covers this project's own code, documents, and artwork. It doesn't cover the game: no
ROM is included, and the game pictures in this README are screenshots of the game, which belongs to
Nintendo.
