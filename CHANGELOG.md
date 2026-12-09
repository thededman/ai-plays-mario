# Changelog

All notable changes to AI Plays Mario. Format follows
[Keep a Changelog](https://keepachangelog.com); versions follow
[Semantic Versioning](https://semver.org). Each version is a git tag (`vX.Y.Z`).

## [0.41.1] — 2026-12-09

### Changed
- **README: it reached World 4-2** (#164). Overnight on Dec 8 it cleared 3-3 for the first time,
  then 3-4 and 4-1, and 4-2 opened. The table has the Dec 9 numbers, including the older levels
  that slipped while training spread over 14 levels (2-1 is down to 8%). The clears were checked:
  the saved 3-3, 3-4 and 4-1 clears were played back in the emulator and each reaches its flagpole
  or axe.

## [0.41.0] — 2026-12-08

### Changed
- **New ports: the viewer is at http://localhost:1985, and the engine listens on port 9000** (#162),
  in place of 5173 and 8765, on the owner's choice. Open the viewer at the new address; a
  bookmark or an OBS Browser Source for stream mode (`/?stream`) needs updating too. A test
  engine still works with `MARIO_ENGINE`.

## [0.40.4] — 2026-12-08

### Fixed
- **The Hall of Fame no longer asks for the ghost race list in a loop** (#160). Its race buttons
  reloaded the list each time it arrived, so the viewer asked for it about 33 times a second, as
  fast as the engine could answer. Each answer reads every saved replay, and training waited on
  it. The list is now asked for every 15 seconds, and every 1.5 seconds while a race is being made.

## [0.40.3] — 2026-12-08

### Fixed
- **Training is no longer slowed by the viewer** (#158). Since Dec 4, training ran at about half
  speed (about 1,100 generations an hour, against 2,200). The status message the viewer gets 5
  times a second carried every level's learning-chart history, 2,000 points a level: 657 KB a
  message, which the engine copied, encoded, and compressed for each viewer. That kept its main
  thread about 80% busy, and training waited on it. The viewer never used those histories, so
  they are left out: the message is now about 13 KB, and the main thread is about 5% busy with two
  viewers open. The saved history and the headline chart are unchanged.

## [0.40.2] — 2026-12-08

### Changed
- **The README's progress section is up to date: it reached World 3-3** (#156). As of generation
  130,346, after 11 days of training: all 10 levels from 1-1 to 3-2 cleared in one run without
  dying (287.6 s), 3-2 first cleared on Dec 5, 3-3 opened with no clear yet, and a sum of best of
  229.9 s over 10 levels. Each level's runs, recent clear rate, and fastest clear are in the table.
  The README names the coach's model as it is now, Qwen 4 (35B-A3B), in place of Qwen 3.6.

## [0.40.1] — 2026-12-05

### Changed
- **The coach knows the maze castles** (#153). Its instructions now say that 4-4, 7-4, and 8-4 are
  mazes, and that on the wrong path the castle sends Mario about 4 screens back. A run that ends as
  `loop` (#152) is a wrong turn, not a hard jump. In 4-4 and 7-4 the way through is the upper or
  lower path at certain points, and in 8-4 the right pipes. That's where it should ask you for a
  lesson.

## [0.40.0] — 2026-12-04

### Added
- **Training sees the maze castles' wrong turns** (#152). In 4-4, 7-4, and 8-4, the wrong path
  makes the game quietly send Mario 4 screens (1,024 pixels) back. The game's own table of
  checkpoints is in the cartridge. Before, training saw nothing until he got back past his old
  best, about 7 seconds later, or the stuck rule ended the try.
  - Now the try ends right where the game sent him back, as `loop`, costing what being stuck
    does. The lesson lands where he chose the path.
  - The place counts as a hard spot, like a death, so practice and save points gather just before
    the castle's checkpoint.
  - Nothing changes on other levels: a check with the latest network over every unlocked level
    (80 tries, through pipes and into the next level) had no `loop` endings.

## [0.39.4] — 2026-12-04

### Changed
- **The README's progress section is up to date: it reached World 3-1** (#150). As of generation
  112,754, after six days of training: worlds 1 and 2 all cleared in one run without dying
  (226.5 s), 3-1 cleared 9 times from its start, tries reaching 3-2, and a sum of best of 213.9 s
  over 9 levels. Each level's runs, recent clear rate, and fastest clear are in the table. The
  README also says the coach can run on oMLX, as the owner's does now.

## [0.39.3] — 2026-12-03

### Changed
- **The README shows the laptop view** (#146): a screenshot of the viewer in a MacBook window,
  with OVERNIGHT and HALL OF FAME folded, under the sentence about the laptop view (#143). It was
  taken after the laptop view's fixes (#148), and replaces an unused day-one picture of the old
  layout.
## [0.39.2] — 2026-12-03

### Fixed
- **The laptop view's first rough edges** (#148), seen in the README screenshot on a MacBook:
  - **TRAINING:** the numbers no longer wrap ("2-2 + 2-4" broke over two lines). The panel's HIDE
    button hung below its title bar and took 70 px from the numbers; the title bar now holds it.
  - **COACH:** the model name no longer runs into the NEXT IN countdown. The title and its buttons
    sit on one line, and the model and the countdown on the next.
  - **SPEEDRUN:** the tiles show their whole fastest time ("21.2S", not "21.2…"), and the
    subtitle is left out, as on the TV. A fastest time of 100 seconds or more shows whole seconds
    ("105S"), so it fits on any screen.
  - The TV view is unchanged.

## [0.39.1] — 2026-12-03

### Fixed
- **The coach on oMLX (or another OpenAI-compatible server) answers in seconds again, with a
  real note** (#141). The Ollama client always told the model not to think out loud first; the
  OpenAI-compatible client didn't, so Qwen 3.6 on oMLX spent its answer reasoning. The first
  review on oMLX took 47 s and 1,240 tokens, and its note was the model's reasoning ("The user
  wants me to act as a coach…") with no actions.
  - Now it asks the server to skip thinking (`enable_thinking: false`). On the owner's oMLX, the
    same question went from 9–20 s with reasoning as the note to about 5 s with a coaching note.
  - A server that refuses that field gets the request again without it, and is remembered.
  - QWEN PLAYS uses the same client and gets the same fix.
## [0.39.0] — 2026-12-03

### Added
- **A laptop view, and side panels that fold** (#143). On a MacBook the viewer used its TV layout,
  sized to be read from the couch: the left column held twice what fits and scrolled, and the coach
  got a sliver of the right column.
  - **VIEW: LAPTOP** sets desk-size text in the same three columns. The viewer picks it on a
    laptop's screen and keeps the TV view on a TV; the **VIEW** button in the marquee switches
    between them, and the browser remembers your choice.
  - **Every side panel folds to its title bar** with **HIDE ▴**, and opens again with **SHOW ▾**.
    Each view remembers its own folds. On the laptop, OVERNIGHT and HALL OF FAME start folded, so
    the coach gets room: on a 1512 × 760 window it goes from 90 px to 230 px, and the game screen
    grows from 618 px to 698 px wide.
  - The TV view looks as it did. The Hall of Fame's own fold button (#60) is now one of these, and
    a Hall of Fame you had folded stays folded.

## [0.38.0] — 2026-12-03

### Added
- **COACH SETUP takes an API key, for model servers that ask for one** (#139). oMLX, a fast
  MLX model server for Apple Silicon, refuses every request without a key, and the coach sent none.
  - A server that asks for a key now shows as *asks for an API key* instead of not showing at all.
    Type the key, press **FIND MODELS**, then **TEST** and **SAVE** as before. A wrong key says so.
  - The coach sends the key with every request (the model list, the test, each review, and
    QWEN PLAYS) as a Bearer token, and only to the address it was saved for.
  - The key is kept in `runs/coach_settings.json`, readable only by your account, and never sent
    back to the viewer: the panel shows *SAVED · TYPE TO REPLACE* and a **REMOVE** button.
    `MARIO_COACH_API_KEY` overrides it.

## [0.37.1] — 2026-12-02

### Fixed
- **Installing the viewer leaves the folder clean** (#136). The MIT license (#133) was added to the
  viewer's `package.json` but not its lockfile, so every `npm install` changed
  `web/package-lock.json`. The lockfile now matches.

## [0.37.0] — 2026-12-02

### Added
- **Respawn practice: it trains from where the game puts Mario back after a death** (#111).
  - **The problem, measured first:** after a death past a level's halfway point, the game puts Mario
    back there, small and standing still. Screen runs carry on from there after every lost life, but
    training never started a try there.
    - On 2-1 the network cleared 17 of 20 tries running through x 1,586, but **0 of 20** from the
      game's respawn at x 1,576. Most died just past the Piranha Plant pipe, at x 1,790–1,840.
    - A death *at* the pipe (x 1,646) sends Mario back to the level's start, not its middle. That
      corrects what #108 said.
  - **Now:** when a training try dies, each emulator now and then lets the game play on until Mario
    is back, and keeps the state if it's a halfway respawn (the level's start is trained already).
    10% of tries on that level then start there, or **30% where those tries clear 20 or more points
    less than the level's full runs**. On 2-1 a second Piranha Plant's timing is different after a
    respawn, and 10% gave it only 17 tries an hour. The tallies are kept across engine restarts.
  - **Respawn tries are counted apart,** like practice, so clear rates stay about full runs. The
    PRACTICE line shows them (↺1576 35%), and the overnight report says how they went.

## [0.36.3] — 2026-12-01

### Added
- **An MIT license** (#133). The public repo had no license, so by default nobody could reuse its
  code. It's MIT now: use it, change it, and share it, keeping the notice. It covers the project's
  own code, documents, and art, not the game: no ROM is included.

## [0.36.2] — 2026-12-01

### Fixed
- **No black strip beside the game screen** (#131). In the wide TV layout, the bezel had 18–30 px
  more room than it used, and the screen sat at its left with a black strip on its right (17 px
  left, 47 px right in a 2000×840 window). The bezel now fits the screen exactly, evenly on both
  sides, at every TV size.

## [0.36.1] — 2026-12-01

### Changed
- **The README opens with a ghost race** (#129). The GIF under the intro is now 12 seconds of 1-1's
  ghost race: the fastest clear, with every other saved clear beside it from generation 185 to
  about 62,000. It was drawn from the replays, not recorded from the screen. The GIF of the
  generation 928 clear stays in docs/images.

## [0.36.0] — 2026-12-01

### Added
- **Evolution video: a YouTube-ready MP4 in one click** (#121), the third of the owner's "make
  this more EPIC" ideas.
  - **🎬 VIDEO** and a level, in the Hall of Fame, make a 1920×1080, 60 fps MP4 of how it learned
    that level:
    - the level's first clear, one from on the way, and its fastest, side by side, each with its
      generation and time;
    - the learning curve below them, from the training history, on a log scale. Most of the
      learning happens in the first few hundred generations: 1-1 went from 15% to 90% by about
      generation 500, of 62,000.
    - a title card, and an end card with the repo's address.
  - **No game sound,** because the game's music is what gets a video claimed on YouTube.
  - **It takes a few seconds:** 1-1's 41-second video took about 5. **⬇** downloads the newest
    one, and they're kept in runs/videos.
  - Only clears are saved, so a video starts at the level's first clear (1-1's is generation 185).
    The curve shows what came before.

## [0.35.0] — 2026-12-01

### Changed
- **It keeps going past the level it's stuck on** (#126). The owner: "We need to ensure the AI can
  continue once it passes that level; we need it to keep learning more levels on its own."
  - **Training moves on when stuck.**
    - The next level used to open only when the newest one cleared 65% of its last 200 runs.
      2-2 sat at about 21%, so 2-3 never opened.
    - Now, when the newest level clears at least 15% but hasn't improved for about 1.5 hours of
      training, the next level opens anyway.
    - The stuck level keeps half of the new level's training until it reaches 65%, so it isn't
      left behind. On the first night, 2-1 slid from 49% to 12% after handing over.
    - At most two levels are learned at once. 65% still opens the next level straight away.
  - **The screen keeps going.**
    - A run that clears the last level training has opened carries on into the next one and tries
      it until it dies there.
    - It no longer ends with "CLEARED ALL IT HAS LEARNED" and goes back to 1-1.
  - **The speedrun panel** outlines every level being learned, and the training panel says
    "LEARNING 2-2 + 2-3". A locked level's tooltip gives both rules (it said 60%; the bar has been
    65% since 0.27.0).

## [0.34.0] — 2026-12-01

### Added
- **GHOST RACE** (#120), the second of the owner's "make this more EPIC" ideas.
  - **In the Hall of Fame,** GHOST RACE and a level play that level's fastest saved clear on the
    screen. Every other saved clear runs beside it as a see-through marker with its generation:
    red the oldest, cyan the newest.
  - **How:** recordings hold only button presses, so each clear is played back once in an emulator
    of its own to learn where Mario was on every frame. That takes about 5 seconds for 1-1's 22
    clears. The tracks are kept in runs/ghosts and made again when the level's clears change.
  - **Ghosts are placed by the camera** (Mario's level x less his screen x), checked frame by frame
    on 1-1. A ghost in a bonus room, or off the screen, isn't drawn.
  - Saved clears are the first, the 10 fastest, and the 10 latest. On 1-1 that's generation 185
    against a pack from about 57,000 to 62,000.

### Fixed
- The QWEN PLAYS card's code shared its file with a helper, which stopped the viewer's hot reload
  for it while developing (a lint warning since 0.33.0).

## [0.33.1] — 2026-12-01

### Fixed
- **No more empty recordings in the Hall of Fame** (#122). Pressing a mode button while a replay
  stood at its flag saved a "recording" with no frames and no player. 1-1 had 10 of them. They're
  left out of the list now, so they can't take a place among the fastest runs, and no new ones are
  made. The 10 files are still in runs/replays.

## [0.33.0] — 2026-12-01

### Added
- **QWEN PLAYS: the local model takes the controller** (#119). The owner: "make this more EPIC… I
  think it's amazing that LOCAL LLM is trying to play the game."
  - Until now Qwen only coached, and the small trained network pressed the buttons. **QWEN PLAYS**
    hands the controller to the model itself, for a run from 1-1.
  - **Each turn it gets:**
    - two pictures of the screen, a fifth of a second apart, so it can see what moves;
    - plain facts from the game's memory: where Mario is, his size, the clock, and how far ahead
      or behind, above or below, the nearest enemies are.
  - **It answers with** a one-line thought, one of the network's 13 moves, and how long to hold
    it (a tenth of a second to most of one). A longer jump goes higher, and A is let go for a frame
    between two jumps so the second one starts.
  - **The game waits while it thinks**, so a slow model plays the same game as a fast one.
    Running into a wall for 10 seconds of game time still costs a life, as for the network.
  - **On screen:** its thought, its move, how many moves it has made, and its seconds per move. The
    bezel says who's playing ("QWEN3.6 PLAYING"), and the run card says "QWEN · RUN 12".
  - **Its best run is kept apart** from the network's.
  - It uses the model set in COACH SETUP. A model that can't read pictures stops and says so.
    Coach reviews wait while it plays, so the two don't queue at the same model.

## [0.32.2] — 2026-12-01

### Changed
- **The README's progress section is up to date** (#117). It was from Nov 29, when 1-2 was the
  level being learned. It now shows the second night's report: 1-1 to 1-4 learned, 2-1 and 2-2
  being learned, the best whole run through 2-2 to 2-3, and the fastest clears.

## [0.32.1] — 2026-11-30

### Changed
- **Undone: the screen gives up after 10 tries on a level again** (#108). The owner: "this was a
  bad idea. now stuck on 2-1. OVER 50 TRIES NOW".
  - **Why staying didn't help:** 49 of the last 50 deaths on 2-1 were at the same pipe, with the
    Piranha Plant at x 1,646. After a death the game puts Mario back at the level's middle,
    small, so every retry started from the same place, and the network made the same mistake.
  - Training cleared 2-1 81% of the time over the same stretch, but a training try ends at its
    first death, so it never practises carrying on from the game's own respawn.
  - With lives that never run out, 10 lives lost on one level end the run again (STUCK AT),
    and a new run starts at 1-1.

## [0.32.0] — 2026-11-30

### Changed
- **The screen stays on a level until it clears it** (#106). The owner: "when AI is stuck on a
  level, leave it there to learn, let is reset the level until it's completed it."
  - With lives that never run out, a run used to give up after 10 lives lost on one level
    (STUCK AT 2-2) and start over at 1-1. Now it tries the level as long as it takes.
  - The screen plays the newest network, so it gets better there as training learns, and the
    run carries on to the next level once it's cleared.
  - The run bar says which try it's on ("TRY 37") instead of "TRIES LEFT".
  - With the real 3 lives (LIVES), nothing changes: game over still ends the run.

## [0.31.0] — 2026-11-30

### Added
- **Stream mode** (#104). The owner: "Add the stream mode", for a YouTube live stream of the
  viewer with OBS.
  - **`/?stream`** leaves out what only the person at the Mac uses: every button, the controller
    panel, and FULL SCREEN. It shows the network diagram and puts the repo's address in the
    marquee. At 1920 × 1080 it uses the TV layout, with the game in the middle.
  - **`&sound`** plays the game's sound without a click (OBS's browser allows it). In a browser
    that waits for one, the first click starts it.
  - **`&eyes`** shows where the network looks, over the game.
  - The normal viewer is unchanged.

## [0.30.2] — 2026-11-30

### Changed
- **The owner's first name is out of the project** (#102). The changelog, time log, README, the
  project's instructions, code comments, and the coach's prompt now say "the owner". The coach
  writes for "the player", and a check-in reads "asks you for a lesson".

## [0.30.1] — 2026-11-30

### Changed
- **The robot gamer** (#97). The owner's picture of a red-eyed chrome robot in an armchair, playing on
  an old TV under an AI PLAYS sign, is now the GitHub page's header.
  - The robot's head is the viewer's tab icon and its home-screen icon.
  - `docs/images/` keeps a 1280×640 social preview and the icon for the desktop apps (#73,
    on hold).
  - Like the rest of the project's own art, it has no Nintendo logos or characters: the game
    feed is the only game imagery.

## [0.30.0] — 2026-11-30

### Added
- **COACH SETUP: the coach runs on any local model server** (#96). The owner: "need to provide setup
  process to link to Ollama or other Local LLMs to run".
  - **⚙ SETUP on the COACH panel** finds the servers running on this computer, on their usual
    ports: Ollama (11434), LM Studio (1234), llama.cpp (8080), Jan (1337), and vLLM (8000). You
    can also type another address.
    - It lists each server's models and suggests one for the computer's memory.
    - **TEST** asks the model one question about the game screen and shows its answer, how
      long it took, and whether it can read pictures.
    - **SAVE** puts it to work from the next look at training.
    - **NO COACH** is a choice too: the AI still learns.
  - **Servers with an OpenAI-compatible API** work as well as Ollama.
    - The coach asks for its JSON shape first, then any JSON, then asks in words, and checks
      the answer either way.
    - A model that can't read pictures coaches from the numbers alone.
  - **The owner's setup is unchanged:** Ollama with `qwen3.6:35b-a3b`. The choice is kept in
    `runs/coach_settings.json`, and environment variables can override it.

## [0.29.1] — 2026-11-30

### Fixed
- **A stuck try on the screen now says so** (#94). The owner: "mario got to end on he own then
  stopped at the pipe did not move the 300 seconds left and time-up? what fuck did that happened".
  - **What happened:** at the end of 2-2's water, the pipe's mouth is one block above the
    sea floor. The network sometimes sinks under it and pushes into the block below.
  - **Why it looked wrong:** after 10 s without new ground, the screen takes the life by
    running the game's clock out, but it never said why. The clock seemed to jump from 300
    to TIME UP.
  - **Now:** "STUCK: 10 S WITHOUT GETTING FARTHER" shows over the game for 4 seconds, with
    the level, the x, and "TIME UP TAKES THE LIFE".

## [0.29.0] — 2026-11-30

### Added
- **A danger sense** (#93). The owner: "it needs to learn that moving objects are death."
  - **The problem:** the network only saw a small gray picture. In 2-2, a Cheep-cheep or a
    Blooper is a few gray pixels on a gray-blue sea, the size of the coral.
  - **What it senses now,** read from the game's memory: the 4 enemies nearest to Mario,
    each with how far right and down of him it is and how it moved since the last decision.
    - This covers Goombas, Koopas, fish, squid, Bullet Bills, fire bars, Hammer Bros, and Bowser.
    - Lifts, power-ups, and springboards are left out.
  - **Nothing is lost:** the network grows to version 5 with the new inputs switched off at
    first, so it plays exactly as before until it learns to use them.
  - **Lessons rebuild themselves** with the danger sense when training starts.
  - **The NETWORK panel** says how many enemies it senses: "SENSES 3 ENEMIES".
  - **The coach knows** it can sense enemies, so a death to one means timing or distance, not
    sight.

## [0.28.0] — 2026-11-30

### Added
- **New heights pay at a wall** (#90), for 2-2 under water. The owner chose this after the test of
  the planned SWIM move.
  - **What the test found:**
    - Tapping A keeps Mario at the top of the water, where a coral overhang at x 1,234 blocks
      him.
    - The network already swims there with the moves it has; it just never sank to the gap
      lower down.
    - A script that held Mario at mid-depth got through.
  - **A wall** is a hard spot practised at least 100 times and passed less than 5% of the
    time.
  - **Near a wall** (from 192 px before it to 32 px past), each new place a try reaches pays.
    A place is a 32-px square: how far along, and how high or deep.
    - The pay is less the more often tries have been there, so the heights it never tries pay
      most.
    - At most 3 a try (the same scale as other rewards), less than a death costs.
  - **It stops by itself** once the spot is passed 5% of the time or more.
  - **The practice line marks a wall** with ↕ instead of ▼.

## [0.27.0] — 2026-11-30

### Changed
- **It keeps what it has learned** (#90). The owner, after the first night: "This barely made past
  the level, very disappointed in the learning curve."
  - **What the night showed:**
    - 1-1 to 1-4 held at 83–91% all night.
    - 2-1 rose from 1% to 49%, then a lucky stretch unlocked 2-2, and 2-1 slid back to 12%.
    - 2-2 (under water) got 1 clear in about 22,000 tries.
    - The levels that held all have the owner's lessons; 2-1 had almost none.
  - **Its own fastest clears become lessons:**
    - The 3 fastest of each level it trains, remade about every 15 minutes and when a level
      unlocks.
    - They pull at half the weight of the owner's, so a level it learned on its own isn't lost
      while it works on the next.
    - The controller panel shows them: LESSONS … + 15 OF ITS OWN. They aren't in the owner's list,
      and COPIES YOU still counts only his.
  - **Levels it clears least get the most practice:** the tries not on the level being learned
    are split by need, not evenly. 2-1 at 12% gets about four times 1-1's share. Copying
    lessons follows the same split.
  - **The next level unlocks at 65% of the last 200 runs** (it was 60% of 100), so a lucky
    stretch can't move training on too early.
  - **The coach's requests match its notes:** a request without a level or place takes them
    from the problem the coach just described. (A note about 2-1 x 1536 had become a request
    for 2-2 x 1232.)
- **OVERNIGHT is quiet, and the morning report says where it needs help** (#90):
  - **No check-ins in the night** (119 went unanswered on Nov 29). The coach still asks; the
    asks are kept.
  - **"Where it wants your help"** in the report and the OVERNIGHT panel: the 3 places it asked
    about most, with how many tries got there and how many got past.
  - **When the night ends, the top place becomes one check-in** (HEY, I NEED HELP), ready for
    TRAIN.
  - **A clear rate from fewer than 20 runs shows as "-"**, not 0%: just after a restart there
    are too few.

## [0.26.0] — 2026-11-29

### Added
- **Non-stop training** (#88). The owner: "we need the TRAINING MODE to play the whole game until
  it is completed... for speedruns."
  - **A try that clears its level carries straight on into the next one** until it loses a
    life, as in a real run.
  - **1 try in 5 is a whole run from 1-1.**
  - **Tries reached by carrying on are counted apart**, so a level's clear rate, and when the
    next level unlocks, are still about tries from its own start.
  - **The training panel shows the best whole run** (levels cleared, how far, its time) and the
    furthest level any try has reached.
- **OVERNIGHT** (#88): "I want to run this over night to see how far this can get on it's own
  then repeat until I check in the morning."
  - **One button:** training runs non-stop and the coach keeps checking every 5 minutes.
  - **The Mac is kept awake** while the engine runs (macOS `caffeinate`).
  - **A watchdog starts training again** if it stops for any reason, and counts each restart.
  - **It carries on after an engine restart.** PAUSE LEARNING ends the night.
  - **The morning report:**
    - **In the viewer**, the OVERNIGHT panel shows the hours, generations, the furthest level
      reached, the level being learned, the best whole run with its splits, and each level's
      clear rate then and now.
    - **As a file**, `runs/overnight-report.md`, written every 10 minutes and at the end.

### Fixed
- Carrying into a new level, the game still reports the old level's x for a few frames (3,266
  after 1-1). Training now waits until Mario is in play on the new level before scoring it;
  otherwise all of 1-2 looked like no new ground, and the try ended "stuck".

## [0.25.2] — 2026-11-29

### Fixed
- **Exploration is capped at 0.03 again** (#86). The owner: "don't seem to be learning from memory
  and this is getting stuck in world 1-2 some times?"
  - #76 let the coach set exploration up to 0.05, and right after the restart it went from 0.02
    to 0.05. At that level the network presses random buttons often enough to undo what it had
    mastered: 1-2 fell from about 88% to 61%, with stuck runs, and 1-1 to 85%.
  - It never lost its memory; it was trying random moves too often.
  - The limit is 0.03 again, which is what the #76 tests ran at. The coach may change it at most
    1.5× per review, and a saved 0.05 comes back as 0.03 on start.
## [0.25.1] — 2026-11-29

### Fixed
- **On screen, a run no longer stands still in a level training hasn't reached** (#84). The owner:
  "when on world 1-4 the AI stands there and then time runs out and dies?"
  - The network had never played 1-4: training was still on 1-3. It stood still, and the
    screen's stuck rule ran the clock out, up to 10 times with endless lives.
  - Now a WATCH run that reaches a level training hasn't unlocked ends there with a green
    results card: **CLEARED ALL IT HAS LEARNED**, and which level comes next.

## [0.25.0] — 2026-11-29

### Added
- **All the controls, and pipes** (#78). The owner: "The AI needs to know all of the controls too,
  about pipes and going down them."
  - **A 13th move, B on its own: a fireball** (with the fire flower). It already had DOWN (into
    pipes) and UP (vines).
  - **The network grows from 12 moves to 13 and keeps everything it learned.** The fireball
    starts as a rarer copy of standing still. An older 7-move network grows straight to 13.
  - **Your lesson examples are remade for the new moves on the next start.** B held on its own
    in a lesson now counts as the fireball.
  - **Pipes pay off:**
    - Going down a pipe, into a sideways pipe, or up a vine earns a small bonus, once per try,
      once Mario has got 200 px into the level himself. The game's own "Mario is in a pipe"
      signal decides; a map change doesn't, since 2-1 changes map by itself.
    - Coming out of its exit pipe further along pays for the ground skipped, as if Mario had run
      it. Before, a shortcut was worth 15 px.
    - Warp zone pipes still end the try with nothing.
  - **The coach knows the controls:** how pipes are entered (Down on top, walking into sideways
    ones), hidden rooms and their exit pipes, vines (Up), fireballs (B), and every move the
    network can press.
  - **The controller panel shows MOVES IT KNOWS:** all 13.
  - **Tested on a copy of the owner's run for 20 minutes** (with the #76 training under it):
    - The network grew to 13 moves, scoring the old 12 exactly as before, and the lesson
      examples were remade.
    - 1-1 held at 90% and 1-2 at 89%; 1-3 cleared 61% and 1-4 41%, and 2-1 unlocked.
    - In 12 more minutes it went down 2-1's pipes and vines 17 times. It hasn't yet chosen
      1-1's bonus pipe.

## [0.24.1] — 2026-11-29

### Added
- **A Reddit post for r/LocalLLaMA and r/ollama** (#79): `docs/reddit/local-llm-coach.md`.
  - Its angle is the local Qwen 3.6 coach: what it sees, its bounded JSON actions, how it checks
    in, the 4–7 s reviews, and the 23 GB model next to training on one Mac.
  - It tells the 1-3 story honestly, including the fix that backfired.
  - It has a title for each subreddit, and only real numbers from the run.
## [0.24.0] — 2026-11-29

### Changed
- **Lives never run out on the WATCH screen** (#77), a user's idea the owner passed on: "disable
  the deaths until the AI can master the game then have button for enable lives."
  - Mario still dies and tries the level again, as the game does, but there is no game over.
  - After 10 lives lost on one level the run ends **STUCK AT 1-3**, and a new run starts at 1-1.
  - **LIVES: ∞ / LIVES: 3** in the controls brings back the game's own 3 lives (and back again).
    Switching starts a new run.
  - Each way keeps its own best run. A run that loses fewer lives ranks higher. The 3-lives best
    from before is kept.
  - The run cards show **MARIO × ∞**, and the corner shows the tries left on the level.
  - Training is unchanged: a death there still ends the attempt.

### Fixed
- On screen, a bonus room no longer counts as being stuck. Coming out of its pipe far ahead
  counts as new ground. New ground is counted on each map from its own furthest point, as
  training does; before, 10 s in a coin room cost Mario a life.
## [0.23.0] — 2026-11-29

### Changed
- **Training learns from your lessons** (#76). The owner: "I have trained the AI a few times on
  levels 1-3, but it continues to do the same thing over and over. It asked for help but did
  not take it." In his run, 1-3 was 0% clear with nearly every death at the lift gap (x 768–799).
  - **Lessons teach what matters:**
    - Standing still before Mario first moves is cut from each lesson.
    - A lesson that is mostly standing still is skipped. Standing still later stays: waiting on
      a lift is part of the lesson.
  - **Copying favors the level being learned:** 60% of what it copies comes from there, newer
    lessons twice as often, and none from levels not being trained.
  - **The pull to copy lasts:** about 20 minutes to settle, at twice the strength. Before, it
    faded in about 2 minutes.
  - **Attempts start along the lesson:** a save point every second of your play, mostly just
    before where training keeps dying. Before, most lesson starts were the level's own start.
  - **Dying costs what it should:** a death gives back the last second of new ground. Before,
    the jump into 1-3's pit earned almost what the death cost.
  - **Not changed: how far ahead it looks** (about 1 second). A test that had it look about 6
    seconds ahead made it forget 1-1 (94% fell to 45–70%), so that change was left out.
  - **It explores more when stuck:** when the level being learned hasn't improved for about 10
    minutes, exploration goes up until it does. The coach may set it up to 0.05 (was 0.03).
- **The help loop:**
  - **TRAIN ME HERE starts near the spot** the AI asked about, from a save point taken while it
    played, not at the level's start.
  - When Qwen leaves out the level or the place in a request, the level being learned and its
    worst spot are used. Before, 8 of its last 15 reviews had a request thrown away for that.
  - If the AI makes fewer than 3 of its 5 tries after a lesson, it checks in again for the same
    place.

- **Tested on a copy of the owner's run for 25 minutes:**
  - 1-3 full runs cleared went from 1.1% to 79%, and past the gap from 1.3% to 87%.
  - 1-4 unlocked for the first time.
  - 1-1 held at 91% (was 94%). 1-2 dipped to 77% (was 89%) as training moved on to 1-4.

### Fixed
- A lesson started just after a death recorded Mario at x 0 when he was really at 1064: its
  start is now read once he is back in play.

## [0.22.0] — 2026-11-29

### Added
- **The learning journey: LEARN, TRAIN, WATCH** (#72), in the owner's words: the AI plays on its
  own to figure out the game, checks in when it needs help, tries what he showed it, and
  shows what it has learned so far.
  - **The buttons** are now **LEARN** (it plays on its own in 8 emulators; was TRAIN),
    **TRAIN** (you play, saved as lessons; was TEACH), and **WATCH** (whole runs from 1-1).
    TAKE OVER and RESET stay.
  - **"Hey, I need help":** when Qwen asks for a lesson, the AI checks in over the game: the
    level and place, Qwen's words in the AI's voice, and the picture from just before a death
    there. **TRAIN ME HERE** opens TRAIN at the start of that level; **LATER** puts it away.
    A lesson saved on that level answers it.
  - **🔔 ALERTS** under the game: a desktop notification when it checks in (the browser asks
    first).
  - **5 tries after TRAIN:** press DONE TRAINING and the screen says THANKS! while the lesson
    is made into examples and studied. Then the AI tries your newest lesson 5 times from where
    you began. A try is MADE IT once it gets as far as you did (or into the next level, if you
    finished it), and FELL, STUCK, or TOO SLOW otherwise. A summary follows (3 OF 5…), then
    WATCH.
  - Training now studies a new lesson even while LEARN is paused, so the tries use it.

### Fixed
- A lesson being recorded is ended cleanly when the screen jumps to another start (RESET or
  TRAIN ME HERE while training it). Before, its moves ran on past the jump and no longer
  matched where it began.

## [0.21.0] — 2026-11-29

### Changed
- **The screen plays whole runs, from 1-1 with 3 lives** (#70). The owner asked why the screen
  started at 1-2: it had always shown the level being learned. Now, in WATCH, every run starts
  at 1-1 and goes on level after level, the way a person plays, until game over (or the end
  of 8-4).
  - **A lost life** plays out as it does on the NES: "WORLD 1-2", Mario's lives, then the
    level again, from its middle if he got that far. Getting stuck for 10 seconds costs a life
    too, through the game's own TIME UP.
  - **A start card** shows before each run: its number, WORLD 1-1, Mario × 3, and the best run
    to beat, with a 3-2-1 countdown.
  - **A results card** shows after it for 9 seconds: how far it got, the run clock, each
    level's split, the lives lost, and NEW BEST RUN or the best so far. Then the next run
    starts. The run count and the best run are kept between engine starts, and the best run's
    recording goes to the Hall of Fame (shown as 1-1→1-3, for example).
  - **The run clock** shows in the corner of the screen while it plays: the run's time, the
    level's time, and the lives left.
  - RESET in WATCH starts a new run. Take over, Teach, and replays work as before.
  - Training doesn't change: it still learns level by level, from each level's start.

### Fixed
- When a level ended, the screen read the next level's number before Mario's position had
  reset, so the new level began with the old level's x (3,266 after 1-1's flag). That counted
  10 seconds of 1-2 as being stuck and inflated 1-2's best x. Position now counts only while a
  level is being played.

## [0.20.0] — 2026-11-29

### Changed
- **A speedrun of every level, no warps** (#68), as the owner asked: "Let it learn as we did as
  children."
  - **The route** is all 32 levels in order, 1-1 to 8-4. Each is learned from its own
    start, and the next unlocks once the one before clears 60% of the time. Every level now
    has a start point made from a fresh game (small Mario, no score); the 6 that had been
    caught from the screen are remade the same way (5-1's had caught the "WORLD 5-1" card).
  - **Scoring:** finishing a level pays the flag bonus plus a time bonus for the clock left on
    it, as the game itself scores it. A warp pipe (or vine) ends the try with nothing.
  - **The coach** knows the game the way the instruction book teaches it: the controls (hold A
    to jump higher, B to run), the power-ups, the castles, which enemies can be stomped. It's
    written into its instructions in our own words. It never suggests warps.
  - **The viewer's SPEEDRUN panel** shows all 32 levels, 8 worlds across, with their clear
    rates and fastest clears, and the **SUM OF BEST**, which adds up every level's fastest
    clear.

### Removed
- **The warp drill** and the **warp bonus**, along with the lessons that ended in a warp.

## [0.19.1] — 2026-11-29

### Changed
- **The README shows the viewer as it is now** (#54): a fresh TV screenshot with the live
  NETWORK diagram, and close-ups of the controller's pad and frame stream, the warp route
  with its WARP DRILL line, the NETWORK tab, EYES, and the TV snow. The panels table adds
  the network (and its ◉ NETWORK button), EYES, and the Hall of Fame's HIDE; "How it
  learns" explains the warp drill; "How far it has got" is brought up to generation 7,841
  (1-2's first warps from whole runs, 32 lessons); and "How it compares" adds seeing inside
  the network.

## [0.19.0] — 2026-11-29

### Added
- **◉ NETWORK beside ◉ EYES** (#65): one press under the game shows the network diagram
  (the layers and paths from what it sees to the move it picks) in the learning panel, and
  the next hides it again, back to the chart. It lights while the diagram shows, is
  remembered, and stays in step with the panel's own LEARNING / NETWORK tabs. In a window
  where the page scrolls, it brings the panel into view.

## [0.18.1] — 2026-11-29

### Fixed
- **The NETWORK diagram** (#63): the frames it sees could go missing (they were drawn last,
  after their picture loaded, and the next update could clear them first); now the whole
  diagram is drawn at once. Its column titles and the moves' percentages no longer crowd or
  get cut off in the TV layout's narrow column.

## [0.18.0] — 2026-11-29

### Added
- **Hide the Hall of Fame** (#60): **HIDE ▴** in its title bar folds it away to just the
  title (with how many runs it holds), so the other panels get its room: in the TV layout
  the coach grows by about 90 px. **SHOW ▾** brings it back. The choice is remembered.

## [0.17.1] — 2026-11-29

### Removed
- **The CLAUDE TOKENS panel** (#59), no longer needed. The engine no longer reads Claude
  Code's session logs (no background tally, no `/api/cost`), so the right column has more
  room. The coach still notes Qwen's token counts in its own notes.

## [0.17.0] — 2026-11-29

### Added
- **A look inside the network** (#57), like the network diagram in Chrispresso's
  SuperMarioBros-AI, for a network that reads the screen's pixels:
  - **◉ EYES** (under the game) lays a heat map over the game of where it looked: the pixels
    that moved its choice most. In the corner, **IT SEES** shows the small gray picture it is
    actually given.
  - The learning panel gets a **NETWORK** tab that draws its layers live: the 4 frames it sees,
    the 8 strongest filter maps in each of its 3 picture layers, the 16 of its 512 nodes that
    pushed hardest, and the 12 moves lit by how likely each was, the chosen one green. Lines
    are the strongest links right now: cyan helped the move, red held it back. Below it:
    the move, how sure it was, and the reward it expects. In the TV layout it takes the Hall
    of Fame's room.
  - The engine works this out only while a viewer shows one of them, at most 10 times a
    second (about 1.5 ms each), so the game and training don't slow down. When you have the
    pad or a replay is playing, both say so.

## [0.16.1] — 2026-11-28

### Fixed
- **The TV layout fits a full 1080-high window again** (#55): since the pad and the CLAUDE
  TOKENS panel, both side columns ran over and scrolled, the controller panel was cut off,
  and the coach was squeezed to a sliver. The frame stream now sits beside the pad, the
  tokens fit on one line, and in windows 901 to 1200 high the legends and the third Hall of
  Fame run make room for the coach.

## [0.16.0] — 2026-11-28

### Added
- **What Claude spent building this** (#49): a CLAUDE TOKENS panel shows the tokens Claude
  has used on this project (every Claude Code session for this repo, read from the session
  logs on this Mac) and what they would cost at Claude's API prices, priced reply by reply
  for the model that wrote it. Below it: the latest release's share (the tokens between its
  tag and the one before), what has been spent since, and the Qwen coach's tokens, which are
  free because it runs on the Mac (counted from its next look). Hover for the breakdown:
  fresh input, cache writes, cache reads, output, and cost per model. It updates every
  minute; `/api/cost` lists every release's share. Without session logs (on a follower's
  Mac) the panel says so.

## [0.15.0] — 2026-11-28

### Added
- **The button presses, live** (#48): the CONTROLLER panel draws a pad that lights the
  buttons the game is getting right now, whoever is playing (the AI, you in take-over or
  teach, or a replay), says what they do (**AI · RUN-JUMP RIGHT**, **DUCK / DOWN A PIPE**),
  and keeps a frame stream of the latest changes: the frame into the attempt, the buttons,
  Mario's x, and how many frames they were held. It updates up to 30 times a second, at any
  speed.

## [0.14.1] — 2026-11-28

### Changed
- **TV snow when the engine is off** (#50): instead of the NO SIGNAL text, the screen shows
  moving static like an old set on a dead channel, with a dark band rolling down it and a
  green CH 03 in the corner. How to start the engine is still shown, smaller, at the bottom.
  The snow goes as soon as the game comes back. (With reduced motion turned on in the
  Mac's settings, the snow stands still.)

## [0.14.0] — 2026-11-28

### Added
- **The warp drill** (#45): it learns a hard route from your lessons by starting at its
  end. From each lesson that ends in the route's warp (1-2 to world 4), save points are taken
  counting back from the warp: 1 second before (on the pipe), 2, 3.5, 5, 7, 9.5, 12.5
  seconds and on back to the lesson's start. A quarter of the attempts on that level start
  at the current step, and some start one step closer so what's learned there stays. Once at
  least half of the last 20 attempts from the current step take the world-4 warp, the drill
  moves one step back. The route panel shows **WARP DRILL: step, seconds before the warp,
  warp rate**, and the coach is told about it.

  Why: trial and error never found the warp. From a lesson start 15 seconds before it,
  1,464 attempts in an hour took the normal exit and none warped, so the warp's reward was
  never seen. OpenAI solved Montezuma's Revenge from one demonstration the same way:
  start near the end, then move back (Salimans & Chen 2018; "Backplay", Edwards et al.).

### Changed
- **The normal exit on a warp level pays nothing** (it paid half a flag), so the network
  stops settling for it. Only new ground pays on the way, as in dgriff777/SuperMarioRL,
  whose agent went for warps by itself. It is not a penalty: that was tried and it set 1-2
  back.

## [0.13.1] — 2026-11-28

### Fixed
- **The screen no longer keeps going back to 1-1** (#43). From 1-1's flag to 1-2 takes
  13.5 seconds, 10.8 of them with Mario not moving right (into the castle, the time count-down,
  fireworks). The screen restarts an AI attempt after 10 seconds without new ground, so the
  faster the AI cleared 1-1 (more time left, a longer count-down), the more often it was sent
  back to the start of 1-1 just before 1-2 loaded. A level's ending now never counts as stuck.

### Changed
- **The screen shows the level being learned.** When the AI dies or gets stuck on a level
  it has mastered (1-1) or one off the route (1-3, after 1-2's normal exit), the screen
  restarts at the level training is learning (1-2 now). **RESET**, and the engine's start,
  go there too. If the AI gets ahead of training (a warp to 4-1), the screen stays there.
  Your own play (TAKE OVER, TEACH) still restarts the level you're on.

## [0.13.0] — 2026-11-28

### Added
- **A recording can become a lesson** (#41):
  `uv run python -m mario.lessons from-recording <id> --from-x <x>` plays a Hall of Fame run
  back to where Mario first stands at or past x, and makes the rest of it a lesson. A run
  played in TAKE OVER mode can still teach. The owner's 1-2 warp to world 4 (Nov 28, 09:24) is
  now a lesson from x 2,343: over the ceiling, into the warp zone, back left to the first
  pipe, and down. Training studied it, and a share of its 1-2 attempts now start there.

### Fixed
- **A short DOWN or UP press in a lesson is kept.** A lesson becomes one move per 4 frames
  (what's held in most of them), and the owner's one-frame DOWN on the world-4 pipe was outvoted.
  DOWN and UP now count even for one frame, and the last few frames of a lesson count too
  (they were dropped, and that's where the DOWN was).

## [0.12.4] — 2026-11-28

### Changed
- **Jump and run are swapped on the Xbox pad** (#39) to the NES layout. **B** (the right-hand
  button) jumps, and **A** or **X** runs, as on the NES pad (A on the right, B on the left)
  and as most NES emulators set it up. **JUMP ON B ⇄** in the controller panel switches back
  to jump on A, and the choice is remembered. The keyboard keys don't change.
- For testing, `MARIO_ENGINE` points a second viewer at another engine, for example
  `MARIO_ENGINE=http://127.0.0.1:8766 npx vite --port 5174`.

## [0.12.3] — 2026-11-27

### Changed
- **README: how it compares** (#37). A short section comparing this project with published
  Mario AI work, with links: PPO projects (the furthest cleared 29 of 32 levels, one network
  per level), LLMs that play Mario directly, and recent research. It says plainly what we
  didn't find elsewhere (an LLM coaching the player, Teach mode, the warp route, the live
  viewer) and that the search was a web search, not a full survey.

## [0.12.2] — 2026-11-27

### Fixed
- **The coach only sees screenshots from levels training is working on** (#35). After 1-2's
  normal exit, the live screen follows the AI into 1-3, off the route, and its deaths there
  were sent to the coach. The coach then wrote that the AI was "trying to advance before being
  ready for the next stage." Pictures from off-route levels are now left out.

## [0.12.1] — 2026-11-27

### Added
- **`scripts/backup.sh`** (#33) copies everything training has learnt (`runs/`) into a dated
  folder, `~/AI-Plays-Mario-backups/` by default. It's safe while training runs.

### Changed
- **README:** the progress table has today's numbers and what the coach says about each level.
  A new guide covers how to start and stop without losing progress: where it's kept, how
  often it's saved (Ctrl+C saves, PAUSE saves, and it saves every 5 generations on its own),
  what loses it, keeping the Mac awake for long runs, and how to back up and restore.

## [0.12.0] — 2026-11-27

### Added
- **The Qwen coach** (#31). Qwen 3.6, running locally in Ollama, looks at training every 5
  minutes while it runs, or when you press **ASK** in the COACH panel.
  - It sees training's numbers (each level's clear rate, best and average, how recent runs
    ended, the hard spots and how often each is passed, your lessons, the settings) and
    screenshots from the live screen taken just before recent deaths.
  - It writes a short, plain-words note: what's going wrong, where, and what it's doing
    about it.
  - It may change training, within fixed limits only:
    - practise a spot
    - the share of attempts that practise (0.2–0.7)
    - exploration (0.005–0.03)
    - how much the newest level is played (0.4–0.85)
    - a reward nudge (each within its own range, and at most 2× up or down at a time)
    - **asking you for a lesson** at a spot
  - Anything else is refused. The panel shows each change as ✓ done or ✗ refused, and a
    lesson request stands out for half an hour. Notes are kept in `runs/coach.jsonl`.
    Changed settings are saved with training and survive a restart.
  - If Ollama isn't running, the panel says so and training carries on without it.
  - Its first look at the live run, in 4 seconds: stuck in 1-2 around x 2,600 (the moving
    lifts), never passed. It asked for a lesson there.
- The live screen keeps a picture from just before each of the AI's deaths, for the coach.

## [0.11.3] — 2026-11-27

### Added
- **The game's sound** (#27). A **SOUND** button plays the game's own music and effects in the
  viewer, in time with the screen. It starts off (browsers need a click before playing sound)
  and remembers your choice. When remembered on, it starts with your first click or key
  press. Sound plays at 1× speed only; sped up it would just be noise, so the button says
  SOUND AT 1X. The engine only sends sound to a viewer that has it on.

## [0.11.2] — 2026-11-27

### Added
- **Double-click the game for full screen** (#26). Just the game fills the screen, sharp,
  with its scanlines and banners and black bars at the sides. Double-click again or press
  Esc to go back. The controller keeps working.

## [0.11.1] — 2026-11-27

### Changed
- **World 4 is the warp worth taking** (#25). The AI found 1-2's warp zone by itself and went
  down the world-2 pipe (the three pipes go to worlds 4, 3 and 2). Now, from 1-2's warp zone:
  - world 4, the route's warp: a flag plus the warp bonus (200), and it counts as clearing 1-2;
  - worlds 2 or 3: a flag's worth (50), not a clear;
  - the normal exit to 1-3: half a flag (25), as before.

  (Costing the normal exit as much as dying was tried first. In a 12-minute test it nearly
  stopped the exits but set 1-2 back from ~2,360 to ~800 average distance, so it was
  dropped.)
- The route's tooltip counts warps on the route, warps elsewhere and normal exits.

### Added
- **Warps on screen are recorded**, like flagpole finishes, so a warp can be replayed from the
  Hall of Fame. The first warp, on Nov 27, wasn't kept, since only flagpoles were recorded.

## [0.11.0] — 2026-11-27

### Added
- **Teach mode** (#11). Press **TEACH** (or **View + Y** on the pad, or **L**) and play. A red
  **● REC LESSON** banner shows while a lesson records.
  - A lesson runs from when Mario can move until you hand back, die, reach the next level, or
    after 2 minutes. When you die, the last 2 seconds are cut, so it doesn't copy the mistake.
    Lessons under 3 seconds aren't kept.
  - **The network studies your lessons first**: it learns to pick the move you picked on the
    same screen. In a test, an untrained network went from 0% to 84% after 5 seconds of
    study.
  - **It keeps them in mind.** Every training update includes a pull towards your moves,
    strong right after new lessons and easing to a steady background reminder.
  - **It practises where you taught.** On a level with lessons, 20% of attempts start exactly
    where one of your lessons began.
  - The controller panel shows **LESSONS**: how many, minutes, and how often it now picks
    the same move as you (measured on lesson moments it didn't train on). **DISCARD LAST**
    throws away a lesson you didn't mean.
  - Lessons are kept in `runs/lessons/`. `uv run python -m mario.lessons list` shows them.
  - **Studying doesn't unlearn the rest.** It uses its own optimizer and must keep giving its
    old answers on screens from recent training. (Found on the owner's first lessons: studying
    them at full strength knocked 1-1 from 91% to 5%. Tested now: it copies him 65% and keeps
    1-1 at 92%.)

## [0.10.0] — 2026-11-27

### Fixed
- **No longer stuck in 1-2's U-shaped wall** (#22). Mario kept walking onto a brick ledge
  inside a U of bricks (x ≈ 980) and jumping at the wall. The way on is back left, off the
  ledge and under it. 1,104 of 1,500 runs ended there. In a 10-minute test with the changes
  below, runs trapped there fell from 92% to 1%, runs getting past it rose from 2% to 90%,
  and the average distance in 1-2 rose from ~970 to ~1,700. 1-1 stayed at 95%.

### Added
- **Five new moves:** jump left, run left, run-jump left, down (pipes) and up (vines), 12 in
  all. The network was grown to fit, not restarted: it keeps everything it had learnt, and
  the new moves start as quieter copies of LEFT and NOOP.
- **Getting big pays.** A mushroom or flower earns a bonus, getting hit and shrinking costs,
  and game points (bricks broken, coins, enemies, a high flagpole grab) earn a little.

### Changed
- **Only new ground pays.** Progress is rewarded for getting further right than the attempt
  has been before on that map. Backing up to get round a wall costs nothing but time.
- **Getting stuck costs.** An attempt with no new ground for 10 seconds ends with a penalty
  (it used to end with none). "Stuck" now counts from new ground on the map Mario is on, so
  bonus rooms and a level's later parts aren't mistaken for standing still.
- **Hard-spot practice includes stuck spots**, not only deaths. The route bar's red marks now
  show where training dies or gets stuck.
- Training looks a little further ahead (γ 0.9 → 0.95), so backing out of a trap that pays
  off seconds later is worth learning.

## [0.9.1] — 2026-11-27

### Changed
- **The repo's front page** (#20): a header in the viewer's style, a clip of the AI clearing
  1-1 in 21.6 seconds, screenshots of the viewer on a TV, a plain-words diagram of how it
  learns, how far it has got, how to run it, and a clear note that it isn't affiliated with
  Nintendo and includes no ROM.
- Viewer polish found while taking the screenshots: legends wrap between items instead of
  mid-label, Hall of Fame rows always show the whole generation number ("GEN 1350", not "G…"),
  and the training panel says **● ON** instead of repeating "LEARNING".

## [0.9.0] — 2026-11-27

### Changed
- **The screen follows Mario through the levels** (#10). After a flagpole or a warp, the
  screen carries on into the next level, with the AI or with you. After the AI dies (or gets
  stuck, or after a game over) it restarts the level it is on, not 1-1, so you watch it work
  on the level it reached. **RESET** still goes back to the start of 1-1.
- A level reached on screen that has no start point yet (one off the route, like 1-3) gets
  one, taken on its first playable frame.
- The AI's runs on screen are trimmed like training's (its first, 10 fastest and 10 latest
  per level), now that it clears 1-1 all the time. Your own runs are all kept.

### Fixed
- Below TV size, the ⛶ FULL SCREEN button no longer sits on top of the title.

## [0.8.0] — 2026-11-27

### Added
- **Training moves along the warp route** (#17): 1-1, 1-2, 4-1, 4-2, 8-1, 8-2, 8-3, 8-4.
  Once training clears the newest level (the one being learnt) in 60% of its last 100 full
  runs, the next route level unlocks. Attempts then start mostly on the new level (60%), the
  rest on the levels already learnt, so they aren't forgotten. 1-2 unlocked on the owner's run
  at generation 1,154, with 1-1 cleared 91% of the time.
- **Start points for every route level**, made from your cartridge at startup: the game is
  told which level to load as it starts (1-2 and 4-2 open underground, after the pipe
  scene).
- **The warp pays.** Reaching the next route level by the warp zone earns the flag bonus plus
  a warp bonus three times as big. Finishing a level off the route (1-2's flagpole leads to
  1-3, not world 4) earns half a flag bonus and doesn't count as a clear.
- Hard-spot practice and save points are kept per level.
- The route panel shows each level as locked, open (with its clear rate) or being learnt
  (green outline); hover a level for its runs, clears, best, warps and off-route exits. The
  training panel shows the level being learnt, how often it is cleared, and warps taken.
  The learning chart follows the level being learnt.

### Changed
- Training's headline numbers are per level; FLAGS counts clears along the route on all
  levels.

## [0.7.0] — 2026-11-27

### Added
- **The screen says when training is off** (#14). A banner across the game screen reads
  TRAINING IS OFF (or PAUSED, or STOPPED) · THIS NETWORK IS NOT LEARNING · PRESS TRAIN, and
  the tag under the screen adds NOT LEARNING. A frozen network repeats the same mistakes,
  which looked like the AI never learns.
- **Training comes back after an engine restart** if it was on when the engine stopped.
  TRAIN and PAUSE TRAINING are remembered (`runs/<start>/training.json`).
- **Only one engine trains a run at a time.** A second one (another engine, or
  `mario.train` while the viewer's engine is training) is refused with a message, instead of
  overwriting the checkpoint as happened once on Nov 27. `mario.train` doesn't change the
  viewer's TRAIN / PAUSE choice.

## [0.6.0] — 2026-11-27

### Added
- **Hard-spot practice** (#13). Training finds the places where runs keep dying and starts
  half of its attempts from a save point just before them. The network gets many tries at
  exactly what it gets wrong, instead of replaying the easy start of the level every time.
  Save points are taken as it plays (every 64 pixels, alive and on the ground), so they
  follow wherever it is playing now. Practice starts as soon as runs have died 100 times,
  and straight away after a restart (the spots come from the history file).
- The route bar marks the hard spots (▼). A **PRACTICE** line shows each spot and how often
  practice attempts now get past it. The training panel counts practice tries.

### Changed
- Training's headline numbers (attempts, average, best, flags) and its death marks count
  full runs from the level's start only; practice attempts are counted apart. Flag runs
  from practice are not recorded, since they don't start at the beginning.

## [0.5.0] — 2026-11-27

### Changed
- **The AI now feels its own hands** (#5). Besides the last 4 pictures, the network sees
  which move it made last and how long it has been holding jump. It can now learn "keep
  holding A to go higher" and "let go of A to jump again", which pictures alone can't show.
  In a 6-minute test it reached the 1-1 flag 52 times (2 for the old network in the same
  time), and its average distance rose from ~790 to ~1,730.
- Because the network has a new shape, training starts a new run. The old checkpoint is
  kept beside it as `latest.v1.pt`, and the viewer says so.

### Added
- `MARIO_RUNS_DIR` puts everything training writes in another folder, so test runs stay
  apart from the real one.

## [0.4.0] — 2026-11-27

### Changed
- **Fits a TV screen** (#7). On a wide screen, or any wide and short browser window (a TV
  with the browser zoomed in), the viewer is three columns that fill exactly one screen, with
  nothing to scroll. On a short window the panels tighten and the least-needed lines (the
  legends, the controller hints) are left out. Numbers and controls
  are on the left, the game in the middle as tall as the screen allows, and the route,
  learning chart, Hall of Fame and coach on the right. Labels are larger so they read from
  across the room. Smaller screens keep the scrolling layout; on a laptop, the numbers and
  controls sit beside the game and the progress panels below it.
- Hall of Fame rows are shorter: who, level, time and clock time. Hover a row for where and
  when it was recorded.

### Added
- **⛶ FULL SCREEN** button in the marquee (it hides the browser's tabs and bars on the TV).

## [0.3.0] — 2026-11-27

### Added
- **Recordings: every run that reaches a flag is kept** (#6). That covers training's
  background emulators and the live screen (the AI, you, or both taking turns). A recording is
  the start point plus the buttons held on each frame, a few KB, and plays back exactly the
  same every time.
- **Hall of Fame** panel: the latest runs that reached a flag, with who played (generation
  number or YOU), the level, how long it took, and when. **▶** plays a run on the CRT screen,
  including the flag slide and the walk to the castle, then hands back to WATCH (any mode
  button stops it early; the speed buttons work during playback).
- **MAKE MP4** turns a recording into a video (60 fps, 4× size, sharp pixels) to keep or
  share; **⬇ MP4** downloads it. Videos are in `runs/videos/`.
- Training keeps its first flag run, its 10 fastest and its 10 latest; runs on the live
  screen are all kept. From the terminal: `uv run python -m mario.replay list`, `video <id>`
  and `check <id>`.

## [0.2.0] — 2026-11-27

### Added
- **The AI learns 1-1** (#3). Press **TRAIN**: 8 emulators play level 1-1 in the background
  while a neural network on the Mac's GPU learns from every attempt (reinforcement learning,
  PPO). Getting farther right is rewarded, dying is punished, and reaching the flagpole pays a
  bonus. In a first test it averaged ~780 pixels at the start, ~1,000 after four minutes, and
  reached the flag twice.
- **Watch it learn.** In WATCH mode the screen shows the newest network playing, updated after
  every generation (the tag under the screen says which one). Before any training, a random
  stand-in plays, marked UNTRAINED.
- **Training panel:** generation, attempts, average distance (last 100 attempts), best
  distance, flags reached, and moves per second.
- **Learning chart:** average distance per generation as a stepped line, with each generation's
  best as dots, against the flagpole.
- **Where training dies:** the route bar now marks where recent training attempts died,
  so the hard spots stand out.
- **PAUSE TRAINING** saves a checkpoint. Training and the network on screen pick up from it
  after a restart. Every attempt is kept in `runs/mario.db` (stays on this Mac).
- Training without the viewer: `uv run python -m mario.train --minutes 60`.

### Changed
- The scoreboard is now **ON SCREEN** (the one game you are watching), beside **TRAINING**.
- An AI attempt on screen restarts after 10 seconds without getting farther.

## [0.1.0] — 2026-11-27

### Added
- **The CRT cabinet viewer** (#1). Watch Super Mario Bros play live at 60 frames a second
  inside an arcade-cabinet screen with scanlines, a scoreboard (world, distance, best
  distance, lives, time, attempts, deaths), the warp route to the end of the game
  (1-1 › 1-2 ⇒ 4-1 › 4-2 ⇒ 8-1 › 8-4) with a progress bar marking every death, and a coach
  panel waiting for Qwen in v0.3.
- **Your cartridge works as it is.** The engine recognises the Super Mario Bros. + Duck Hunt
  two-game cartridge as well as the plain release. Put your ROM in `roms/` and it is
  installed by itself, and the level 1-1 start point is made from it on your Mac. With no
  ROM, the screen says INSERT CARTRIDGE and where to put one.
- **Take over.** Press Y on the Xbox controller (or T on the keyboard), or TAKE OVER, to
  play; press it again to hand back. Pad: A jumps, X or B runs, D-pad or stick moves.
  Keyboard: X jumps, Z runs, arrows move. Letting go of the window lets go of the buttons.
- **Speed 1× to 8×** and **Reset**.
- For now the "AI" is a stand-in that runs right and jumps at random, so there is something
  to watch; the learning player arrives in v0.2.
