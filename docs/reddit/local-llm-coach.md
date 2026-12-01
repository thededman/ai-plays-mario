# Reddit post: a local Qwen coach for a Mario-playing RL network

For r/LocalLLaMA and r/ollama (#79). Post the same body to both, with the title for each sub.
Attach `docs/images/viewer-tv.png` as the post's image, or link the GIF in the README.
Numbers are from the run on Nov 29 2026.

---

**r/LocalLLaMA title:** I gave Qwen3.6-35B-A3B a job on my Mac: coaching a tiny RL network that's learning Super Mario Bros. It reads the death screenshots, tunes training, and asks me for help.

**r/ollama title:** Qwen 3.6 in Ollama as a game coach: it watches a small network learn Mario, explains what goes wrong, and checks in when it needs a human

---

I've been running a side project on one Mac (M5 Pro, 48 GB): a small neural network teaches itself Super Mario Bros. (NES, my own cartridge), and a local LLM coaches it. Everything runs on the machine: the emulators, the training, and the model.

**The split: a fast player and a slow coach**

An LLM is far too slow to play at 60 frames a second, so it doesn't play. The player is a small PPO network (about 1.7M parameters). It looks at four 84×84 gray frames, picks one of 13 button combinations, and trains in 8 emulators at about 1,200 decisions a second.

The coach is **Qwen 3.6 35B-A3B in Ollama** (the 23 GB build, nvfp4). Every 5 minutes, or when I press ASK, it gets a review packet:

- **Training's numbers for each level:** clear rate, how runs end (deaths, stuck, flags), where the deaths pile up (x positions), the fastest clears, and the settings as they stand.
- **Up to 3 screenshots** taken just before recent deaths on the live screen. This is where the vision matters: it can see that the pit at x 784 in 1-3 is a gap you cross on a moving lift.
- **How the game works, from the instruction booklet,** rewritten in our own words: the controls, the power-ups, which enemies can be stomped, how pipes and vines work.

It answers in **structured JSON** (Ollama's `format` with a schema, thinking off, temperature 0.3):

- a short note in plain English;
- the problems it sees, each with a level and an x;
- up to 3 actions.

The actions are deliberately boring:

- practice a spot;
- turn exploration up or down;
- change how much training goes to the newest level;
- nudge a reward weight;
- or ask me for a lesson.

Every action is checked against fixed limits: rewards may only move 2× at a time, exploration stays between 0.005 and 0.05, and so on. Anything outside is refused, and the refusal is shown in the viewer next to its reason. A review takes **4 to 7 seconds**, and the model stays loaded between reviews (`keep_alive`).

**"Hey, I need help"**

When the coach decides a human showing it once would help (a hidden block, a tricky jump), it checks in. A banner appears over the game with its words, in the AI's voice, and the screenshot from just before it died there. I press TRAIN ME HERE, play that bit with an Xbox pad, and my play is saved as a lesson. The network studies it, then tries what I did 5 times on screen while I watch (MADE IT / FELL). If it still can't, it asks again.

**What didn't work, at first**

Level 1-3 was the honest failure. After thousands of runs it was at 0% clear, dying at the same gap 187 times out of 200. It asked for help, I trained it several times, and it kept doing the same thing. Digging in (with Claude Code, which built this project with me):

- **My lessons weren't teaching it much:**
  - 39% of the lesson examples were me standing still.
  - The "copy the owner" pull faded in about 2 minutes.
  - Most attempts that started from a lesson started at the level's easy beginning, not at the gap.
- **The reward made dying cheap:** the jump into the pit earned its own "new ground" on the way down, so a death there cost almost nothing.
- **It only looked about 1 second ahead,** so waiting on a lift looked like wasted time.
- **The coach's requests got lost:** about half of them were thrown away because it left out the level or the x.

After fixing those, in a 25-minute test on a copy of the run, 1-3 went from **1.1% to 79%** of full runs cleared (getting past the gap: 1.3% to 87%), and 1-4 unlocked for the first time. One fix backfired: having it look further ahead (discount 0.95 to 0.99) also cracked the gap, but made it forget 1-1 (94% fell to about 50–70%), so that one was left out.

**What I've learned about the LLM's part**

- **Keep it out of the hot loop.** The coach steers; it never plays. Five minutes between reviews is plenty: training changes slowly.
- **Bound everything it can touch, and show the refusals.** Early on it asked for exploration of 0.04–0.05 three times while the cap was 0.03. It was right, so the cap moved.
- **Make it name places, not vibes.** Problems come back as level + x, which can be checked against where training actually dies.
- **The screenshots matter less than the numbers.** Three screenshots cover three deaths; the numbers cover thousands. The prompt tells it to judge by the numbers and use the pictures to see *what* is there.
- **It's wrong sometimes.** Once its reason said "increase exploration" while its action lowered it. That's why the actions are checked and logged, not trusted.

**The viewer**

A CRT arcade cabinet in the browser:
- the live game, with a run clock;
- a heat map of where the network looks;
- a live diagram of the network deciding;
- the 32-level speedrun board;
- the coach's terminal.

Lives never run out on screen until it masters the game (a user's idea); a LIVES button brings the real 3 back.

Repo (bring your own ROM: none is included): https://github.com/thededman/ai-plays-mario

A desktop app for fans (macOS, Windows, Linux) is in the works. The emulator now builds on Windows.

Happy to answer questions about the coach prompt, the JSON schema, or running a 35B MoE next to a training job on 48 GB.
