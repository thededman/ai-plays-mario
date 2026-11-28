import { useCallback, useRef, useState } from 'react'
import { useController } from './controller'
import { useLive, type Status } from './live'
import { levelLength, ROUTE } from './route'

const SPEEDS = [1, 2, 4, 8]

export default function App() {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [hasFrame, setHasFrame] = useState(false)

  const draw = useCallback((frame: ImageBitmap) => {
    const c = canvas.current
    if (!c) return
    if (c.width !== frame.width || c.height !== frame.height) {
      c.width = frame.width
      c.height = frame.height
    }
    c.getContext('2d')!.drawImage(frame, 0, 0)
    frame.close()
    setHasFrame(true)
  }, [])

  const { status, connected, send } = useLive(draw)
  const takeover = status?.mode === 'takeover'
  const toggle = useCallback(() => {
    send({ type: 'mode', mode: takeover ? 'watch' : 'takeover' })
  }, [send, takeover])

  const { padName, held } = useController({
    active: takeover,
    onButtons: (buttons) => send({ type: 'buttons', buttons }),
    onToggle: toggle,
  })

  return (
    <div className="cabinet">
      <header className="marquee">
        <h1>
          AI PLAYS <span className="accent">MARIO</span>
        </h1>
        <p>A NEURAL NET LEARNS TO PLAY · COACHED BY QWEN</p>
      </header>

      <main className="body">
        <section className="screen-column">
          <div className="bezel">
            <div className={`crt ${hasFrame && status?.cartridge.ok ? 'on' : ''}`}>
              <canvas ref={canvas} width={240} height={224} aria-label="Live game" />
              <div className="scanlines" aria-hidden />
              <div className="vignette" aria-hidden />
              <ScreenOverlay status={status} connected={connected} />
            </div>
            <div className="bezel-foot">
              <span className={`led ${connected ? 'lit' : ''}`} />
              <span>{connected ? 'ENGINE LINKED' : 'NO SIGNAL'}</span>
              <span className="mode-tag">{takeover ? '● YOU HAVE CONTROL' : '● AI PLAYING'}</span>
            </div>
          </div>
          <RouteStrip status={status} />
          <ControlDeck status={status} send={send} toggle={toggle} />
        </section>

        <aside className="side">
          <Scoreboard status={status} />
          <CoachPanel />
          <PadPanel padName={padName} held={held} takeover={takeover} />
        </aside>
      </main>
    </div>
  )
}

function ScreenOverlay({ status, connected }: { status: Status | null; connected: boolean }) {
  if (!connected)
    return (
      <div className="overlay">
        <p className="blink">NO SIGNAL</p>
        <p className="small">START THE ENGINE:</p>
        <code>cd engine && uv run python -m mario.server</code>
      </div>
    )
  if (status && !status.cartridge.ok)
    return (
      <div className="overlay">
        <p className="blink">INSERT CARTRIDGE</p>
        <p className="small">{status.cartridge.message}</p>
        <p className="small">THE ENGINE CHECKS AGAIN EVERY 2 SECONDS.</p>
      </div>
    )
  return null
}

function Scoreboard({ status }: { status: Status | null }) {
  const st = status?.state
  const level = st?.level ?? '-'
  const rows: [string, string | number][] = [
    ['WORLD', level],
    ['DISTANCE', st ? st.x : '-'],
    ['BEST HERE', st ? (status?.best_x[level] ?? 0) : '-'],
    ['LIVES', st ? st.lives + 1 : '-'],
    ['TIME', st ? st.time : '-'],
    ['ATTEMPTS', status?.episodes ?? 0],
    ['DEATHS', status?.deaths ?? 0],
    ['EMU FPS', status ? Math.round(status.fps) : 0],
  ]
  return (
    <div className="panel scoreboard">
      <h2>SCOREBOARD</h2>
      <dl>
        {rows.map(([k, v]) => (
          <div key={k}>
            <dt>{k}</dt>
            <dd>{v}</dd>
          </div>
        ))}
      </dl>
    </div>
  )
}

function CoachPanel() {
  const lines = [
    '> COACH: QWEN3.6 35B',
    '> STATUS: WAITING',
    '> THE COACH JOINS IN v0.3:',
    '>  WATCHES THE SCREEN,',
    '>  EXPLAINS EACH DEATH,',
    '>  PICKS THE WARP ROUTE.',
  ]
  return (
    <div className="panel coach">
      <h2>COACH</h2>
      <div className="terminal">
        {lines.map((l) => (
          <div key={l}>{l}</div>
        ))}
        <div className="cursor">_</div>
      </div>
    </div>
  )
}

function PadPanel({ padName, held, takeover }: { padName: string | null; held: string[]; takeover: boolean }) {
  const pad = padName ? padName.replace(/\(.*?\)/g, '').trim().toUpperCase().slice(0, 28) : null
  return (
    <div className="panel pad">
      <h2>CONTROLLER</h2>
      <p className={pad ? 'ok' : 'dim'}>{pad ?? 'NO PAD: PRESS A BUTTON ON IT'}</p>
      <div className="buttons-held">
        {['LEFT', 'RIGHT', 'UP', 'DOWN', 'B', 'A', 'SELECT', 'START'].map((b) => (
          <span key={b} className={held.includes(b) ? 'down' : ''}>
            {b === 'LEFT' ? '◀' : b === 'RIGHT' ? '▶' : b === 'UP' ? '▲' : b === 'DOWN' ? '▼' : b.slice(0, 3)}
          </span>
        ))}
      </div>
      <p className="hint">
        {takeover ? 'Y / T: HAND BACK TO THE AI' : 'Y / T: TAKE OVER'}
        <br />
        JUMP: PAD A · KEY X &nbsp; RUN: PAD X · KEY Z
      </p>
    </div>
  )
}

function RouteStrip({ status }: { status: Status | null }) {
  const level = status?.state?.level
  const here = ROUTE.findIndex((s) => s.level === level)
  const best = status?.best_x ?? {}
  const length = level ? levelLength(level) : 1
  const x = status?.state?.x ?? 0
  return (
    <div className="panel route">
      <h2>WARP ROUTE</h2>
      <ol className="stops">
        {ROUTE.map((s, i) => (
          <li key={s.level} className={i === here ? 'here' : best[s.level] ? 'seen' : ''}>
            <span className="tile">{s.level}</span>
            {s.warpAfter && <span className="warp" title="warp zone">⇒ WARP</span>}
            {!s.warpAfter && i < ROUTE.length - 1 && <span className="step">›</span>}
          </li>
        ))}
      </ol>
      <div className="progress" aria-label={`Progress in ${level ?? 'no level'}`}>
        <div className="best" style={{ width: pct((level && best[level]) || 0, length) }} />
        <div className="now" style={{ width: pct(x, length) }} />
        {(status?.death_x ?? []).map((d, i) => (
          <span key={i} className="death" style={{ left: pct(d, length) }} />
        ))}
        <span className="flag">⚑</span>
      </div>
      <div className="legend">
        <span>
          <i className="sw now" /> NOW
        </span>
        <span>
          <i className="sw best" /> BEST
        </span>
        <span>
          <i className="sw death" /> DEATHS
        </span>
      </div>
    </div>
  )
}

function ControlDeck({
  status,
  send,
  toggle,
}: {
  status: Status | null
  send: ReturnType<typeof useLive>['send']
  toggle: () => void
}) {
  const takeover = status?.mode === 'takeover'
  const speed = status?.speed ?? 1
  return (
    <div className="deck">
      <button className={`arcade ${!takeover ? 'pressed' : ''}`} onClick={() => takeover && toggle()}>
        WATCH AI
      </button>
      <button className={`arcade red ${takeover ? 'pressed' : ''}`} onClick={() => !takeover && toggle()}>
        TAKE OVER
      </button>
      <button className="arcade grey" onClick={() => send({ type: 'reset' })}>
        RESET
      </button>
      <div className="speed" role="group" aria-label="Game speed">
        <span>SPEED</span>
        {SPEEDS.map((s) => (
          <button key={s} className={s === speed ? 'on' : ''} onClick={() => send({ type: 'speed', value: s })}>
            {s}X
          </button>
        ))}
      </div>
    </div>
  )
}

const pct = (v: number, of: number) => `${Math.max(0, Math.min(100, (v / of) * 100))}%`
