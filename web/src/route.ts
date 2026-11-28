// The route to the end of the game, warp zones taken: 1-2's warp to world 4, 4-2's vine warp
// to world 8. A warp is drawn between the level it leaves and the level it lands in.

export type Stop = { level: string; warpAfter?: boolean }

export const ROUTE: Stop[] = [
  { level: '1-1' },
  { level: '1-2', warpAfter: true },
  { level: '4-1' },
  { level: '4-2', warpAfter: true },
  { level: '8-1' },
  { level: '8-2' },
  { level: '8-3' },
  { level: '8-4' },
]

// Rough length of each level in pixels, for the progress bar (the flagpole or the axe).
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

export const levelLength = (level: string) => LEVEL_LENGTH[level] ?? 3400
