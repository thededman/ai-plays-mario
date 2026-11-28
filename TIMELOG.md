# Time log

One line per working day. Hours come from Claude session timestamps where they can
(`python3 ~/.claude/scripts/claude-hours.py AI-Plays-Mario`), plus time outside sessions
(training watched, testing with the controller).

| Date | Hours | What was done |
|---|---|---|
| 2026-11-27 | 1.4 | Plan (Qwen as coach, a PPO network as player; Python engine + React viewer; CRT cabinet look); private GitHub repo, changelog, time log, templates. v0.1.0: the engine on stable-retro (emulator checked on the M5), David's two-game cartridge recognised and its 1-1 start point made, RAM reader, live stream; the CRT viewer with scoreboard, warp route, death marks, take-over by pad or keyboard, speeds; tried in the browser. v0.1.0 approved by David after testing his Xbox pad; merged and tagged. v0.2.0: PPO training on 1-1 (8 worker emulators, MPS), the network playing the live screen, training panel, learning chart, where training dies, pause/resume with checkpoints and SQLite history; tried from the viewer (two flags inside four minutes). David's questions: why the AI can't get over the tall pipes (#5: all 41 stuck attempts ended at the two tallest pipes); v0.3.0 recordings (#6): flag runs kept, played back on the screen, made into MP4; the TV layout (#7, v0.4.0), fixed for David's zoomed TV browser; the network sees its held buttons (#5, v0.5.0: 52 flags in a 6-minute test against 2); logged the restart-at-1-1 problem (#10) and Teach mode (#11). The AI cleared 1-1 on its own. v0.6.0 hard-spot practice (#13); v0.7.0 training-off banner, resume after restart, one trainer per run (#14). (Session time.) |
