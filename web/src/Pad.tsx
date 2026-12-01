// The pad as the game sees it: which buttons are held right now, what that does, and the
// latest changes frame by frame. Whoever is playing: the AI, the owner, or a replay.

import { usePadInput } from './live'

const SYMBOL: Record<string, string> = {
  LEFT: '◀',
  RIGHT: '▶',
  UP: '▲',
  DOWN: '▼',
  B: 'B',
  A: 'A',
  SELECT: 'SEL',
  START: 'STA',
}
const WHO: Record<string, string> = { network: 'AI', random: 'RANDOM', human: 'YOU', replay: 'REPLAY' }

const symbols = (held: string[]) => (held.length ? held.map((b) => SYMBOL[b] ?? b).join('+') : '·')

/** What the buttons do in the game, in a few words (B runs, A jumps, DOWN enters pipes). */
function meaning(held: string[]): string {
  const h = new Set(held)
  const dir = h.has('RIGHT') && !h.has('LEFT') ? 'RIGHT' : h.has('LEFT') && !h.has('RIGHT') ? 'LEFT' : ''
  if (h.has('DOWN') && !dir) return h.has('A') ? 'JUMP, DUCKING' : 'DUCK / DOWN A PIPE'
  if (h.has('A')) return dir ? `${h.has('B') ? 'RUN-JUMP' : 'JUMP'} ${dir}` : 'JUMP'
  if (dir) return `${h.has('B') ? 'RUN' : 'WALK'} ${dir}`
  if (h.has('UP')) return 'UP (CLIMB A VINE)'
  if (h.has('START')) return 'PAUSE'
  if (h.has('B')) return 'B (FIREBALL WHEN FIERY)'
  return 'NOTHING HELD'
}

export function PadView({ fallback }: { fallback: string[] }) {
  const input = usePadInput()
  const held = input ? input.held : fallback
  const on = (b: string) => (held.includes(b) ? 'lit' : '')
  const log = input?.log.slice(-5) ?? []
  return (
    <div className="pad-view">
      <div className="pad-left">
        <svg viewBox="0 0 160 66" className="pad-svg" role="img" aria-label={`Pad: ${held.join(', ') || 'nothing held'}`}>
          <rect className="body" x="2" y="4" width="156" height="58" rx="7" />
          <rect className="key" x="28" y="29" width="12" height="12" />
          <rect className={`key dir ${on('LEFT')}`} x="16" y="29" width="12" height="12" rx="1.5" />
          <rect className={`key dir ${on('RIGHT')}`} x="40" y="29" width="12" height="12" rx="1.5" />
          <rect className={`key dir ${on('UP')}`} x="28" y="17" width="12" height="12" rx="1.5" />
          <rect className={`key dir ${on('DOWN')}`} x="28" y="41" width="12" height="12" rx="1.5" />
          <rect className={`key pill ${on('SELECT')}`} x="57" y="36" width="16" height="6" rx="3" />
          <rect className={`key pill ${on('START')}`} x="85" y="36" width="16" height="6" rx="3" />
          <text x="65" y="53">SEL</text>
          <text x="93" y="53">START</text>
          <circle className={`key btn ${on('B')}`} cx="116" cy="36" r="9" />
          <circle className={`key btn ${on('A')}`} cx="140" cy="36" r="9" />
          <text x="116" y="55">B</text>
          <text x="140" y="55">A</text>
          <text className="does" x="116" y="20">RUN</text>
          <text className="does" x="140" y="20">JUMP</text>
        </svg>
        <p className="holding">
          <span className="who">{WHO[input?.player ?? ''] ?? 'PAD'}</span> {meaning(held)}
        </p>
      </div>
      <ol className="frame-stream" aria-label="Latest button changes">
        {log.length === 0 && <li className="dim">NO PRESSES YET</li>}
        {log.map((e, i) => {
          const next = log[i + 1]
          return (
            <li key={e.frame} className={next ? '' : 'now'}>
              <span className="f">F{e.frame}</span>
              <span className="b">{symbols(e.held)}</span>
              <span className="x">x{e.x}</span>
              <span className="d">{next ? `${next.frame - e.frame}F` : 'NOW'}</span>
            </li>
          )
        })}
      </ol>
    </div>
  )
}
