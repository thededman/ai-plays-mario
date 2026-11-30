import type { WholeRun } from './live'

// The route: every level from 1-1 to 8-4, in order, no warps (a speedrun, #68).

export type Stop = { level: string }

export const ROUTE: Stop[] = Array.from({ length: 32 }, (_, i) => ({ level: `${Math.floor(i / 4) + 1}-${(i % 4) + 1}` }))

// Rough length of some levels in pixels, for the progress bar (the flagpole or the axe). Once
// training has cleared a level, where its flag was is used instead.
export const LEVEL_LENGTH: Record<string, number> = {
  '1-1': 3260,
  '1-2': 3200,
  '4-1': 3700,
  '4-2': 3350,
  '8-1': 6200,
  '8-2': 3650,
  '8-3': 3600,
  '8-4': 4600,
}

export const levelLength = (level: string, flagX?: number) => (flagX && flagX > 500 ? flagX : (LEVEL_LENGTH[level] ?? 3400))

/** Seconds as a speedrun clock: 21.6 -> 0:21.60, 83.4 -> 1:23.40. */
export const runClock = (s: number) => `${Math.floor(s / 60)}:${(s % 60).toFixed(2).padStart(5, '0')}`

/** The best whole run from 1-1, as one line: "3 LEVELS · TO 1-4 X 900 · 2:20.20". */
export function wholeRunLine(b: WholeRun | null | undefined) {
  if (!b) return 'NONE YET'
  return `${b.cleared} ${b.cleared === 1 ? 'LEVEL' : 'LEVELS'} · TO ${b.level} X ${b.x} · ${runClock(b.seconds)}`
}

