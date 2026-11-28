# Changelog

All notable changes to AI Plays Mario. Format follows
[Keep a Changelog](https://keepachangelog.com); versions follow
[Semantic Versioning](https://semver.org). Each version is a git tag (`vX.Y.Z`).

## [Unreleased]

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
