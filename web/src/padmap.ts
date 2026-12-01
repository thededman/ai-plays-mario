// Which Xbox button does what. The NES pad has B on the left and A (jump) on the right, so
// the "nes" layout puts jump on the Xbox pad's right-hand button (B), and run on the bottom
// (A) and left (X) ones, as most NES emulators do. "xbox" is the first layout: jump on A.
// The owner mixed them up in play (Nov 28 2026) and asked for the swap; "nes" is the default.

export type PadLayout = 'nes' | 'xbox'

export const PAD_LAYOUTS: Record<PadLayout, Record<number, string>> = {
  nes: { 0: 'B', 1: 'A', 2: 'B', 8: 'SELECT', 9: 'START', 12: 'UP', 13: 'DOWN', 14: 'LEFT', 15: 'RIGHT' },
  xbox: { 0: 'A', 1: 'B', 2: 'B', 8: 'SELECT', 9: 'START', 12: 'UP', 13: 'DOWN', 14: 'LEFT', 15: 'RIGHT' },
}

export const JUMP_RUN_LABELS: Record<PadLayout, { jump: string; run: string }> = {
  nes: { jump: 'PAD B', run: 'PAD A/X' },
  xbox: { jump: 'PAD A', run: 'PAD X/B' },
}

const DEADZONE = 0.5

/** The NES buttons held, from the pad's pressed buttons (by standard index) and stick. */
export function padButtons(pressed: boolean[], axes: readonly number[], layout: PadLayout): Set<string> {
  const map = PAD_LAYOUTS[layout]
  const held = new Set<string>()
  pressed.forEach((down, i) => {
    if (down && map[i]) held.add(map[i])
  })
  const [x = 0, y = 0] = axes
  if (x < -DEADZONE) held.add('LEFT')
  if (x > DEADZONE) held.add('RIGHT')
  if (y < -DEADZONE) held.add('UP')
  if (y > DEADZONE) held.add('DOWN')
  return held
}

export function loadLayout(): PadLayout {
  return localStorage.getItem('padLayout') === 'xbox' ? 'xbox' : 'nes'
}

export function saveLayout(layout: PadLayout): void {
  localStorage.setItem('padLayout', layout)
}
