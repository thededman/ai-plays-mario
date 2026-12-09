import { useCallback, useEffect, useRef, useState } from 'react'
import { useController } from './controller'
import { shortName, useLive, type Recording, type Status, type Training } from './live'
import { GameSound } from './sound'
import { JUMP_RUN_LABELS, loadLayout, saveLayout, type PadLayout } from './padmap'
import { levelLength, ROUTE, runClock, wholeRunLine } from './route'
import { PadView } from './Pad'
import { Static } from './Static'
import { EyesOverlay, NetDiagram } from './Net'
import { Inf, RunCard } from './Run'
import { GhostButtons, GhostLayer } from './Ghosts'
import { EvolutionButtons } from './Evolution'
import { QwenCard } from './Qwen'
import { CoachSetup } from './CoachSetup'
import { HelpBanner, TriesCard } from './Journey'
import { OvernightPanel } from './Overnight'
import { useCheckInAlerts } from './alerts'
import { FoldButton, Foldable, ViewButton } from './fold'
import { useFolded, useView } from './view'

const SPEEDS = [1, 2, 4, 8]

// Stream mode (#104): http://localhost:1985/?stream for a live stream (an OBS Browser Source at
// 1920x1080). Everything only the person at the Mac uses is left out: the buttons, the controller
// panel, FULL SCREEN. The network diagram shows. &sound plays the game's sound without a click
// (OBS's browser allows it); &eyes shows where the network looks over the game.
const query = new URLSearchParams(window.location.search)
const STREAM = query.has('stream')
const STREAM_SOUND = STREAM && query.has('sound')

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

  const [sound] = useState(() => new GameSound())
  const playSound = useCallback((pcm: Int16Array) => sound.push(pcm), [sound])
  const { status, connected, send } = useLive(draw, playSound)

  // The look inside the network: EYES over the game, NETWORK in the learning panel. Both
  // remembered; the engine works it out only while one of them is showing.
  const [eyes, setEyes] = useState(() => (STREAM ? query.has('eyes') : localStorage.getItem('eyes') === 'on'))
  const [chartTab, setChartTab] = useState<ChartTab>(() =>
    STREAM || localStorage.getItem('chartTab') === 'network' ? 'network' : 'learning',
  )
  const toggleEyes = useCallback(() => {
    setEyes((on) => {
      localStorage.setItem('eyes', on ? 'off' : 'on')
      return !on
    })
  }, [])
  const pickTab = useCallback((tab: ChartTab) => {
    localStorage.setItem('chartTab', tab)
    setChartTab(tab)
  }, [])
  // The NETWORK button under the game: shows the diagram in the learning panel, or hides it
  // (back to the chart), and brings the panel into view on a page that scrolls.
  const toggleNetwork = useCallback(() => {
    const show = chartTab !== 'network'
    pickTab(show ? 'network' : 'learning')
    if (show) requestAnimationFrame(() => document.querySelector('.panel.chart')?.scrollIntoView({ block: 'nearest', behavior: 'smooth' }))
  }, [chartTab, pickTab])
  useEffect(() => {
    if (connected) send({ type: 'net', on: eyes || chartTab === 'network' })
  }, [send, connected, eyes, chartTab])

  // TV or laptop (#143): the text size for how far away the screen is; and which side panels
  // are folded to their title bars, remembered for each view.
  const [view, switchView] = useView()
  useEffect(() => {
    if (status?.audio_rate) sound.setRate(status.audio_rate)
  }, [status?.audio_rate, sound])
  const takeover = status?.mode === 'takeover' || status?.mode === 'teach' // The owner has the pad
  const toggle = useCallback(() => {
    send({ type: 'mode', mode: takeover ? 'watch' : 'takeover' })
  }, [send, takeover])
  const teaching = status?.mode === 'teach'
  const toggleTeach = useCallback(() => {
    send({ type: 'mode', mode: teaching ? 'watch' : 'teach' })
  }, [send, teaching])

  // The AI's check-in ("Hey, I need help"): the newest open one
  const ask = status?.coach?.lesson_requests.at(-1)
  const alerts = useCheckInAlerts(ask)

  const [padLayout, setPadLayout] = useState<PadLayout>(loadLayout)
  const swapPad = useCallback(() => {
    setPadLayout((l) => {
      const next = l === 'nes' ? 'xbox' : 'nes'
      saveLayout(next)
      return next
    })
  }, [])

  const { padName, held } = useController({
    layout: padLayout,
    active: takeover,
    onButtons: (buttons) => send({ type: 'buttons', buttons }),
    onToggle: toggle,
    onTeach: toggleTeach,
  })

  return (
    <div className={`cabinet ${STREAM ? 'stream' : view}`}>
      <header className="marquee">
        <h1>
          AI PLAYS <span className="accent">MARIO</span>
        </h1>
        <p>A NEURAL NET LEARNS TO PLAY · COACHED BY QWEN</p>
        {STREAM ? (
          <p className="stream-link">GITHUB.COM/THEDEDMAN/AI-PLAYS-MARIO</p>
        ) : (
          <div className="marquee-tools">
            <ViewButton view={view} switchView={switchView} />
            <FullScreenButton />
          </div>
        )}
        {STREAM_SOUND && <StreamSound sound={sound} send={send} connected={connected} />}
      </header>

      <main className="body">
        <section className="col col-center" aria-label="Game screen">
          <div className="bezel">
            <div
              className={`crt ${hasFrame && status?.cartridge.ok ? 'on' : ''}`}
              onDoubleClick={toggleGameFullScreen}
              title="Double-click for full screen"
            >
              <canvas ref={canvas} width={240} height={224} aria-label="Live game" />
              {(!connected || !hasFrame) && <Static />}
              {eyes && connected && hasFrame && (
                <div className="eyes">
                  <EyesOverlay />
                </div>
              )}
              {connected && hasFrame && status?.mode === 'replay' && status.ghost_race && (
                <GhostLayer race={status.ghost_race} />
              )}
              <div className="scanlines" aria-hidden />
              <div className="vignette" aria-hidden />
              {connected && hasFrame && (status?.mode === 'watch' || status?.mode === 'qwen') && <RunCard run={status.run} />}
              {connected && hasFrame && status?.mode === 'qwen' && status.run?.phase === 'playing' && (
                <QwenCard qwen={status.qwen} best={status.qwen_best} />
              )}
              {connected && hasFrame && status?.mode === 'tries' && <TriesCard tries={status.tries} />}
              {connected && hasFrame && status?.mode === 'watch' && status.run?.phase === 'playing' && (
                <HelpBanner ask={ask} send={send} />
              )}
              <ScreenOverlay status={status} connected={connected} />
              <TrainingOffBanner status={status} />
              <TeachBanner status={status} />
            </div>
            <div className="bezel-foot">
              <span className={`led ${connected ? 'lit' : ''}`} />
              <span>{connected ? 'ENGINE LINKED' : 'NO SIGNAL'}</span>
              <button
                className={`eyes-toggle ${eyes ? 'on' : ''}`}
                onClick={toggleEyes}
                aria-pressed={eyes}
                title="Where the network looks: a heat map of the pixels that moved its choice most, and the small gray picture it is given"
              >
                ◉ EYES
              </button>
              <button
                className={`eyes-toggle ${chartTab === 'network' ? 'on' : ''}`}
                onClick={toggleNetwork}
                aria-pressed={chartTab === 'network'}
                title="The network's layers and paths, from what it sees to the move it picks (shown in the learning panel)"
              >
                ◉ NETWORK
              </button>
              {alerts.supported && (
                <button
                  className={`eyes-toggle ${alerts.on ? 'on' : ''}`}
                  onClick={() => void alerts.toggle()}
                  aria-pressed={alerts.on}
                  title="A desktop notification when the AI checks in for help (your browser asks first)"
                >
                  🔔 ALERTS
                </button>
              )}
              <span className="mode-tag">{playerLabel(status)}</span>
            </div>
          </div>
        </section>

        <section className="col col-left" aria-label="Numbers and controls">
          <Foldable id="training" name="the training numbers" view={view}>
            <TrainingPanel training={status?.training} />
          </Foldable>
          <Foldable id="overnight" name="the overnight report" view={view}>
            <OvernightPanel report={status?.overnight} send={send} />
          </Foldable>
          <Foldable id="screen" name="the screen's numbers" view={view}>
            <Scoreboard status={status} />
          </Foldable>
          {!STREAM && (
            <>
              <ControlDeck status={status} send={send} toggle={toggle} toggleTeach={toggleTeach} sound={sound} />
              <Foldable id="controller" name="the controller" view={view}>
                <PadPanel
                  padName={padName}
                  held={held}
                  takeover={takeover}
                  status={status}
                  send={send}
                  layout={padLayout}
                  swap={swapPad}
                />
              </Foldable>
            </>
          )}
        </section>

        <section className="col col-right" aria-label="Progress">
          <Foldable id="speedrun" name="the speedrun" view={view}>
            <RouteStrip status={status} />
          </Foldable>
          <Foldable id="chart" name="the learning chart" view={view}>
            <LearningChart training={status?.training} tab={chartTab} pickTab={pickTab} />
          </Foldable>
          <Foldable id="fame" name="the Hall of Fame" view={view}>
            <HallOfFame status={status} send={send} />
          </Foldable>
          <Foldable id="coach" name="the coach" view={view}>
            <CoachPanel status={status} send={send} />
          </Foldable>
        </section>
      </main>
    </div>
  )
}

function ScreenOverlay({ status, connected }: { status: Status | null; connected: boolean }) {
  if (!connected)
    // Snow fills the screen (see Static); just a TV's channel number, and how to tune in.
    return (
      <div className="overlay snow" role="status" aria-label="No signal: the engine is not running">
        <p className="osd">CH 03</p>
        <p className="tune">
          ENGINE OFF · START IT: <code>cd engine && uv run python -m mario.server</code>
        </p>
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

// Double-click the game: just the game, full screen (scanlines and banners come along).
// Double-click again, or Esc, to go back.
function toggleGameFullScreen(e: React.MouseEvent<HTMLDivElement>) {
  if (!document.fullscreenEnabled) return
  if (document.fullscreenElement) void document.exitFullscreen()
  else void e.currentTarget.requestFullscreen()
}

/** Stream mode with &sound: the game's sound on from the start, with no SOUND button to press. */
function StreamSound({ sound, send, connected }: { sound: GameSound; send: ReturnType<typeof useLive>['send']; connected: boolean }) {
  const [playing, setPlaying] = useState(false)
  useEffect(() => {
    void sound.start().then(setPlaying)
    // A browser that waits for a click before sound (OBS's doesn't): the first click starts it,
    // e.g. through OBS's Interact window.
    const go = () => void sound.start().then(setPlaying)
    window.addEventListener('pointerdown', go, { once: true })
    return () => window.removeEventListener('pointerdown', go)
  }, [sound])
  useEffect(() => {
    if (connected) send({ type: 'sound', on: playing })
  }, [send, connected, playing])
  return null
}

function FullScreenButton() {
  const [full, setFull] = useState(false)
  useEffect(() => {
    const on = () => setFull(!!document.fullscreenElement)
    document.addEventListener('fullscreenchange', on)
    return () => document.removeEventListener('fullscreenchange', on)
  }, [])
  if (!document.fullscreenEnabled) return null
  return (
    <button
      className="fullscreen"
      onClick={() => (full ? document.exitFullscreen() : document.documentElement.requestFullscreen())}
      aria-label={full ? 'Leave full screen' : 'Full screen'}
    >
      {full ? '▣ EXIT' : '⛶ FULL SCREEN'}
    </button>
  )
}

const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`

function TeachBanner({ status }: { status: Status | null }) {
  if (status?.mode !== 'teach') return null
  const t = status.teach
  return (
    <div className={`teach-banner ${t.recording ? 'rec' : ''}`} role="status">
      {t.recording
        ? `● REC LESSON ${clock(t.seconds)} · PLAY IT THE WAY YOU WANT IT LEARNT`
        : 'TRAIN · SHOW IT HOW · THE LESSON STARTS WHEN MARIO CAN MOVE'}
    </div>
  )
}

function TrainingOffBanner({ status }: { status: Status | null }) {
  // Watching a network that isn't training looks like "it never learns": say so.
  if (!status?.cartridge.ok || status.mode !== 'watch') return null
  const t = status.training
  if (t.status === 'training' || t.status === 'starting' || t.status === 'studying') return null
  const why = t.status === 'error' ? 'LEARNING STOPPED' : t.status === 'paused' ? 'LEARNING PAUSED' : 'LEARN IS OFF'
  return (
    <div className="off-banner" role="status">
      {why} · THIS NETWORK IS NOT LEARNING · PRESS LEARN
    </div>
  )
}

function playerLabel(status: Status | null) {
  if (!status) return ''
  if (status.mode === 'replay' && status.replay) {
    const r = status.replay
    const who = r.player === 'human' ? 'YOUR RUN' : r.generation ? `GEN ${r.generation}` : 'AI RUN'
    if (status.ghost_race) return `▶ GHOST RACE · ${status.ghost_race.level} · ${who} LEADS · ${Math.round(r.progress * 100)}%`
    return `▶ REPLAY · ${who} · ${Math.round(r.progress * 100)}%`
  }
  if (status.mode === 'teach') return status.teach.recording ? `● TRAINING IT · ${clock(status.teach.seconds)}` : '● TRAINING IT'
  if (status.mode === 'tries') return `● TRYING YOUR LESSON · GEN ${status.generation_playing ?? 0}`
  if (status.mode === 'takeover') return '● YOU HAVE CONTROL'
  if (status.mode === 'qwen') return `● ${shortName(status.qwen?.model || 'qwen')} PLAYING · NO NETWORK`
  if (status.player === 'network') {
    const frozen = status.training.status !== 'training' && status.training.status !== 'starting'
    return `● AI PLAYING · GEN ${status.generation_playing ?? 0}${frozen ? ' · NOT LEARNING' : ''}`
  }
  return '● AI PLAYING · UNTRAINED'
}

const fmt = (n: number) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e4 ? `${Math.round(n / 1e3)}K` : `${n}`)

function TrainingPanel({ training: t }: { training?: Training }) {
  const state = !t ? 'OFFLINE' : t.status === 'training' ? '● ON' : t.status.toUpperCase()
  const f = t ? t.levels[t.frontier] : undefined
  const rows: [string, string | number][] = [
    ['GENERATION', t?.generation ?? 0],
    ['LEARNING', t ? [...(t.still_learning ?? []), t.frontier].join(' + ') : '-'],
    ['CLEARS IT', f?.clear_rate == null ? '-' : `${Math.round(f.clear_rate)}%`],
    ['AVG DIST', Math.round(t?.avg_distance ?? 0)],
    ['FLAGS', fmt(t?.clears ?? 0)],
    ['MOVES/S', t?.running ? Math.round(t.steps_per_sec) : 0],
  ]
  const practiceTries = Object.values(t?.practice ?? {}).reduce((n, pr) => n + (pr.attempts ?? 0), 0)
  return (
    <div className="panel scoreboard training">
      <h2>
        <FoldButton />
        TRAINING <span className={`state ${t?.status ?? ''}`}>{state}</span>
      </h2>
      <dl>
        {rows.map(([k, v]) => (
          <div key={k}>
            <dt>{k}</dt>
            <dd>{v}</dd>
          </div>
        ))}
      </dl>
      <p className="note">
        {t?.message && t.status !== 'training'
          ? t.message
          : t
            ? `${t.workers} EMULATORS · ${fmt(t.episodes)} RUNS${practiceTries ? ` · ${fmt(practiceTries)} PRACTICE TRIES` : ''}`
            : ''}
      </p>
      {t && (t.whole_runs ?? 0) > 0 && (
        <p className="note whole" title="Non-stop: whole runs from 1-1, carrying on past every flag until a life is lost">
          BEST WHOLE RUN: {wholeRunLine(t.best_whole_run)} · FURTHEST {t.reached}
        </p>
      )}
    </div>
  )
}

function Scoreboard({ status }: { status: Status | null }) {
  const st = status?.state
  const level = st?.level ?? '-'
  const rows: [string, string | number][] = [
    ['WORLD', level],
    ['DISTANCE', st ? st.x : '-'],
    ['LIVES', st ? st.lives + 1 : '-'],
    ['TIME', st ? st.time : '-'],
    ['ATTEMPTS', status?.episodes ?? 0],
    ['FLAGS', status?.clears ?? 0],
  ]
  return (
    <div className="panel scoreboard">
      <h2>
        <FoldButton />
        ON SCREEN
      </h2>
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

function CoachPanel({ status, send }: { status: Status | null; send: ReturnType<typeof useLive>['send'] }) {
  const c = status?.coach
  const [setup, setSetup] = useState(false)
  const note = c?.notes.at(-1)
  const ask = c?.lesson_requests.at(-1) // the engine sends only the last half hour's
  const off = c?.status === 'off' // no coach set up (#96)
  const state = !c
    ? 'OFFLINE'
    : off
      ? 'NO COACH'
      : c.status === 'thinking'
        ? 'THINKING…'
        : c.status === 'offline' || c.status === 'error'
          ? 'OFFLINE'
          : c.next_in != null
            ? `NEXT IN ${clock(c.next_in)}`
            : 'READY'
  if (setup) {
    return (
      <div className="panel coach">
        <h2>
          <FoldButton />
          COACH <span className="sub">SETUP</span>
        </h2>
        <div className="terminal">
          <CoachSetup onClose={() => setSetup(false)} />
        </div>
      </div>
    )
  }
  return (
    <div className="panel coach">
      <h2>
        <FoldButton />
        COACH <span className="sub">{(c ? c.model || 'NONE' : 'QWEN').toUpperCase()}</span>
        <button
          className="ask"
          onClick={() => send({ type: 'coach', action: 'ask' })}
          disabled={c?.status === 'thinking' || off}
          title="Ask the coach to look at training now"
        >
          ASK
        </button>
        <button
          className="ask setup"
          onClick={() => setSetup(true)}
          title="Which local model server the coach uses: Ollama, LM Studio, llama.cpp, Jan... or none"
        >
          ⚙ SETUP
        </button>
        <span className={`state ${c?.status ?? ''}`}>{state}</span>
      </h2>
      <div className="terminal" aria-live="polite">
        {c && (c.status === 'offline' || c.status === 'error' || off) && (
          <div className={off ? 'note' : 'warn'}>&gt; {c.message}</div>
        )}
        {ask && (
          <div className="request">
            ★ CHECKS IN: TRAIN IT AT {ask.level} X {ask.x}. {ask.reason}
          </div>
        )}
        {note ? (
          <>
            <div className="note">&gt; {note.note}</div>
            {note.problems.map((p, i) => (
              <div key={`p${i}`} className="problem">
                ▸ {p.level} x {p.x}: {p.what}
              </div>
            ))}
            {note.actions
              .filter((a) => a.type !== 'none')
              .map((a, i) => (
                <div key={`a${i}`} className={a.ok ? 'done' : 'refused'} title={a.reason}>
                  {a.ok ? '✓' : '✗'} {a.result}
                </div>
              ))}
            <div className="when">
              GEN {note.generation} · {new Date(note.at * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
              {' · '}
              {note.seconds}S TO THINK<span className="cursor"> _</span>
            </div>
          </>
        ) : (
          c?.status !== 'offline' &&
          !off && (
            <div className="note">
              &gt; THE COACH LOOKS AT TRAINING EVERY 5 MINUTES WHILE IT RUNS. PRESS ASK FOR A LOOK NOW.
              <span className="cursor"> _</span>
            </div>
          )
        )}
      </div>
    </div>
  )
}

function PadPanel({
  padName,
  held,
  takeover,
  status,
  send,
  layout,
  swap,
}: {
  padName: string | null
  held: string[]
  takeover: boolean
  status: Status | null
  send: ReturnType<typeof useLive>['send']
  layout: PadLayout
  swap: () => void
}) {
  const keys = JUMP_RUN_LABELS[layout]
  const pad = padName ? padName.replace(/\(.*?\)/g, '').trim().toUpperCase().slice(0, 28) : null
  const ls = status?.training.lessons ?? {}
  const teach = status?.teach
  return (
    <div className="panel pad">
      <h2>
        <FoldButton />
        CONTROLLER
        <button
          className="swap"
          onClick={swap}
          title={layout === 'nes' ? 'Jump is on the pad\'s B (right) button, like the NES. Click to jump on A instead.' : 'Jump is on the pad\'s A button. Click for the NES layout (jump on B).'}
        >
          JUMP ON {layout === 'nes' ? 'B' : 'A'} ⇄
        </button>
      </h2>
      <p className={pad ? 'ok' : 'dim'}>{pad ?? 'NO PAD: PRESS A BUTTON ON IT'}</p>
      <PadView fallback={held} />
      <p className="hint">
        {takeover ? 'Y / T: HAND BACK TO THE AI' : 'Y / T: TAKE OVER · VIEW+Y / L: TRAIN'}
        <br />
        JUMP: {keys.jump} · KEY X &nbsp; RUN: {keys.run} · KEY Z
      </p>
      {status?.moves && (
        <p className="moves-known" title="Every button combination the network can choose from">
          <span className="lbl">MOVES IT KNOWS</span> {status.moves.length}: {status.moves.join(' · ')}
        </p>
      )}
      <div className="lessons-line">
        <span className="lbl">LESSONS</span>
        <span>
          {ls.count ?? 0} · {ls.minutes ?? 0} MIN
          {(ls.own ?? 0) > 0 && (
            <span title="Its own fastest clears of each level, kept as lessons so it doesn't forget a level it learned on its own">
              {' '}+ {ls.own} OF ITS OWN
            </span>
          )}
          {ls.copies != null && ` · COPIES YOU ${Math.round(ls.copies)}%`}
          {teach?.building === 'building' && ' · STUDYING…'}
        </span>
        {teach?.last && !teach.recording && (
          <button className="discard" onClick={() => send({ type: 'lesson', action: 'discard_last' })}>
            DISCARD LAST
          </button>
        )}
      </div>
    </div>
  )
}

function RouteStrip({ status }: { status: Status | null }) {
  const level = status?.state?.level
  const here = ROUTE.findIndex((s) => s.level === level)
  const best = status?.best_x ?? {}
  const training = status?.training
  const length = level ? levelLength(level, training?.levels?.[level]?.flag_x) : 1
  const x = status?.state?.x ?? 0
  // Training's deaths say far more than the one game on screen, once there are any.
  const trainedDeaths = (level && training?.death_x?.[level]) || []
  const fromTraining = trainedDeaths.length > 0
  const deaths = fromTraining ? trainedDeaths : (status?.death_x ?? [])
  const trained = level ? training?.levels?.[level] : undefined
  const bestHere = Math.max((level && best[level]) || 0, trained?.best ?? 0)
  const spots = (level && training?.practice?.[level]?.spots) || []
  const walls = new Set((level && training?.practice?.[level]?.walls) || [])
  const respawn = (level && training?.respawn?.[level]) || null // (#111)
  const unlocked = new Set(training?.unlocked ?? ['1-1'])
  const frontier = training?.frontier
  const learning = new Set([...(training?.still_learning ?? []), ...(frontier ? [frontier] : [])])
  const timed = ROUTE.filter((s) => training?.levels?.[s.level]?.best_time).length
  return (
    <div className="panel route">
      <h2>
        <FoldButton />
        SPEEDRUN <span className="sub">EVERY LEVEL · NO WARPS</span>
      </h2>
      {/* 8 worlds side by side, their 4 levels down each column */}
      <ol className="stops speedrun">
        {ROUTE.map((s, i) => {
          const st = training?.levels?.[s.level]
          const open = unlocked.has(s.level)
          return (
            <li
              key={s.level}
              className={[i === here ? 'here' : '', open ? 'open' : 'locked', learning.has(s.level) ? 'frontier' : ''].join(' ')}
              title={routeTitle(s.level, training, unlocked)}
            >
              <span className="tile">
                {s.level}
                <small>{st?.best_time ? `${st.best_time >= 100 ? Math.round(st.best_time) : st.best_time.toFixed(1)}S` : open && st?.clear_rate != null ? `${Math.round(st.clear_rate)}%` : ' '}</small>
              </span>
            </li>
          )
        })}
      </ol>
      <p className="splits" title="Each level's fastest clear from its start, added up: the speedrun's best possible time so far">
        <span className="lbl">SUM OF BEST</span>
        <span>
          {timed ? runClock(training?.sum_of_best ?? 0) : '-'} · {timed} OF 32 LEVELS TIMED
        </span>
      </p>
      <div className="progress" aria-label={`Progress in ${level ?? 'no level'}`}>
        <div className="best" style={{ width: pct(bestHere, length) }} />
        <div className="now" style={{ width: pct(x, length) }} />
        {deaths.map((d, i) => (
          <span key={i} className="death" style={{ left: pct(d, length) }} />
        ))}
        {spots.map((sp) => (
          <span key={sp.x} className="spot" style={{ left: pct(sp.x, length) }} title={`Hard spot x≈${sp.x}`} />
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
          <i className="sw death" /> {fromTraining ? 'WHERE TRAINING DIES OR STICKS' : 'DEATHS'}
        </span>
        <span>
          <i className="sw spot" /> PRACTISED
        </span>
      </div>
      {(spots.length > 0 || respawn) && (
        <p className="practice-line" aria-label="Hard spots being practised and how often each is passed">
          <span className="lbl">PRACTICE</span>
          {respawn && (
            <span
              className={`spot-chip ${respawn.clear_rate >= 65 ? 'good' : ''}`}
              title={`Tries from where the game puts Mario back after a death past halfway: x ${respawn.x}, ${respawn.tries} tries, ${respawn.clear_rate}% clear the level`}
            >
              ↺{respawn.x} {Math.round(respawn.clear_rate)}%
            </span>
          )}
          {[...spots]
            .sort((a, b) => a.x - b.x)
            .map((sp) => (
              <span
                key={sp.x}
                className={`spot-chip ${(sp.pass_rate ?? 0) >= 90 ? 'good' : ''} ${walls.has(sp.x) ? 'wall' : ''}`}
                title={walls.has(sp.x) ? 'A wall: almost no try gets past, so reaching a new height here pays' : undefined}
              >
                {walls.has(sp.x) ? '↕' : '▼'}
                {sp.x} {sp.pass_rate === null ? '…' : `${Math.round(sp.pass_rate)}%`}
              </span>
            ))}
        </p>
      )}
    </div>
  )
}

function ControlDeck({
  status,
  send,
  toggle,
  toggleTeach,
  sound,
}: {
  status: Status | null
  send: ReturnType<typeof useLive>['send']
  toggle: () => void
  toggleTeach: () => void
  sound: GameSound
}) {
  // Sound: off at first (browsers need a click before playing it), remembered after that.
  const [wantSound, setWantSound] = useState(() => localStorage.getItem('sound') === 'on')
  const [soundPlaying, setSoundPlaying] = useState(false)
  const connected = !!status
  useEffect(() => {
    send({ type: 'sound', on: wantSound && soundPlaying })
  }, [send, wantSound, soundPlaying, connected])
  useEffect(() => {
    if (!wantSound || soundPlaying) return
    // Remembered as on: start on the first click or key press anywhere.
    const go = () => void sound.start().then(setSoundPlaying)
    window.addEventListener('pointerdown', go, { once: true })
    window.addEventListener('keydown', go, { once: true })
    return () => {
      window.removeEventListener('pointerdown', go)
      window.removeEventListener('keydown', go)
    }
  }, [wantSound, soundPlaying, sound])
  const toggleSound = async () => {
    if (wantSound) {
      await sound.stop()
      setSoundPlaying(false)
      setWantSound(false)
      localStorage.setItem('sound', 'off')
    } else {
      setSoundPlaying(await sound.start())
      setWantSound(true)
      localStorage.setItem('sound', 'on')
    }
  }
  const soundLabel = !wantSound
    ? '🔇 SOUND'
    : !soundPlaying
      ? '🔈 CLICK TO HEAR'
      : (status?.speed ?? 1) > 1
        ? '🔈 SOUND AT 1X'
        : '🔊 SOUND ON'
  const takeover = status?.mode === 'takeover'
  const speed = status?.speed ?? 1
  const training = status?.training.running && status.training.status !== 'paused'
  const canTrain = !!status?.cartridge.ok
  return (
    <div className="deck">
      <button
        className={`arcade green ${training ? 'pressed' : ''}`}
        disabled={!canTrain}
        onClick={() => send({ type: 'train', action: training ? 'pause' : 'start' })}
        title="LEARN: the AI plays on its own in 8 emulators and figures the game out"
      >
        {training ? 'PAUSE LEARNING' : 'LEARN'}
      </button>
      <button
        className={`arcade ${status?.mode === 'watch' ? 'pressed' : ''}`}
        onClick={() => status?.mode !== 'watch' && send({ type: 'mode', mode: 'watch' })}
        title="WATCH: the AI plays what it has learned so far, whole runs from 1-1"
      >
        WATCH
      </button>
      <button className={`arcade red ${takeover ? 'pressed' : ''}`} onClick={() => !takeover && toggle()}>
        TAKE OVER
      </button>
      <button
        className={`arcade qwen ${status?.mode === 'qwen' ? 'pressed' : ''}`}
        disabled={!status?.cartridge.ok}
        onClick={() => send({ type: 'mode', mode: status?.mode === 'qwen' ? 'watch' : 'qwen' })}
        aria-pressed={status?.mode === 'qwen'}
        title="QWEN PLAYS: the coach's local model plays itself, one move at a time; the game waits while it thinks. Press again to go back to WATCH."
      >
        {status?.mode === 'qwen' ? 'QWEN PLAYING' : 'QWEN PLAYS'}
      </button>
      <button
        className={`arcade teach ${status?.mode === 'teach' ? 'pressed' : ''}`}
        onClick={toggleTeach}
        title="TRAIN: you play and it is saved as a lesson; press DONE TRAINING and the AI tries what you did, 5 times"
      >
        {status?.mode === 'teach' ? 'DONE TRAINING' : 'TRAIN'}
      </button>
      <button
        className={`arcade sound ${wantSound ? 'on' : ''}`}
        onClick={() => void toggleSound()}
        aria-pressed={wantSound}
        title="The game's sound (1x speed only)"
      >
        {soundLabel}
      </button>
      <button
        className={`arcade overnight ${status?.overnight?.on ? 'pressed' : ''}`}
        disabled={!canTrain}
        onClick={() => send({ type: 'overnight', on: !status?.overnight?.on })}
        aria-pressed={!!status?.overnight?.on}
        title="OVERNIGHT: learns on its own, non-stop, with the Mac kept awake; training restarts itself if it stops; a report in the morning"
      >
        {status?.overnight?.on ? '☾ OVERNIGHT ON' : '☾ OVERNIGHT'}
      </button>
      <button
        className={`arcade grey ${status?.lives_on ? 'pressed' : ''}`}
        onClick={() => send({ type: 'lives', on: !status?.lives_on })}
        aria-pressed={!!status?.lives_on}
        title={
          status?.lives_on
            ? "LIVES: the game's own 3 lives, then game over. Press for lives that never run out."
            : 'LIVES: they never run out while it learns (10 tries a level). Press for the real 3 lives. A WATCH run starts over.'
        }
      >
        LIVES: {status?.lives_on ? '3' : <Inf />}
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

function routeTitle(level: string, t: Training | undefined, unlocked: Set<string>) {
  if (!unlocked.has(level))
    return `${level}: locked until the level before it clears 65% of the time, or is stuck at 15% or more for about 1.5 hours`
  const st = t?.levels?.[level]
  if (!st) return `${level}: unlocked`
  const still = t?.still_learning?.includes(level) ? ' · still learning: it moved on to the next level, and keeps training here until 65%' : ''
  const fastest = st.best_time ? ` · fastest clear ${runClock(st.best_time)}` : ''
  const warps = st.warps ? ` · ${st.warps} warp pipes taken (worth nothing)` : ''
  return `${level}: ${st.attempts} runs · clears ${st.clear_rate ?? 0}% · best x ${st.best}${fastest}${warps}${still}`
}

type ChartTab = 'learning' | 'network'

function LearningChart({ training: t, tab, pickTab }: { training?: Training; tab: ChartTab; pickTab: (t: ChartTab) => void }) {
  if (tab === 'network')
    return (
      <div className="panel chart network">
        <ChartTabs tab={tab} pickTab={pickTab} frontier={t?.frontier} />
        <NetDiagram />
      </div>
    )
  return <LearningPanel training={t} tab={tab} pickTab={pickTab} />
}

function ChartTabs({ tab, pickTab, frontier }: { tab: ChartTab; pickTab: (t: ChartTab) => void; frontier?: string }) {
  return (
    <h2 className="tabs" role="tablist">
      <button role="tab" aria-selected={tab === 'learning'} className={tab === 'learning' ? 'on' : ''} onClick={() => pickTab('learning')}>
        LEARNING {frontier ?? '1-1'}
      </button>
      <button role="tab" aria-selected={tab === 'network'} className={tab === 'network' ? 'on' : ''} onClick={() => pickTab('network')}>
        NETWORK
      </button>
      <FoldButton />
    </h2>
  )
}

function LearningPanel({ training: t, tab, pickTab }: { training?: Training; tab: ChartTab; pickTab: (t: ChartTab) => void }) {
  const W = 600
  const H = 150
  const pad = 6
  const hist = t?.history ?? []
  const flag = levelLength(t?.frontier ?? '1-1', t?.levels?.[t?.frontier ?? '1-1']?.flag_x)
  const top = Math.max(flag, ...hist.map((h) => h[2]))
  const sx = (i: number) => pad + (hist.length <= 1 ? 0 : (i / (hist.length - 1)) * (W - 2 * pad))
  const sy = (v: number) => H - pad - (v / top) * (H - 2 * pad)
  // a stepped line: chunky, like an old score graph
  const avg = hist
    .map((h, i) => (i ? `H${sx(i).toFixed(1)} V${sy(h[1]).toFixed(1)}` : `M${sx(i).toFixed(1)} ${sy(h[1]).toFixed(1)}`))
    .join(' ')
  return (
    <div className="panel chart">
      <ChartTabs tab={tab} pickTab={pickTab} frontier={t?.frontier} />
      {hist.length < 2 ? (
        <p className="empty">PRESS LEARN. EACH GENERATION ADDS A POINT HERE.</p>
      ) : (
        <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label="Average and best distance per generation">
          <line className="flagline" x1={pad} x2={W - pad} y1={sy(flag)} y2={sy(flag)} />
          {hist.map((h, i) => (
            <rect key={h[0]} className="bestdot" x={sx(i) - 2} y={sy(h[2]) - 2} width={4} height={4} />
          ))}
          <path className="avgline" d={avg} />
        </svg>
      )}
      <div className="legend">
        <span>
          <i className="sw avg" /> AVG OF LAST 100
        </span>
        <span>
          <i className="sw best" /> GEN BEST
        </span>
        <span>
          <i className="sw flagsw" /> FLAG
        </span>
      </div>
    </div>
  )
}

function HallOfFame({ status, send }: { status: Status | null; send: ReturnType<typeof useLive>['send'] }) {
  const folded = useFolded()
  const [recs, setRecs] = useState<Recording[]>([])
  const refresh = useCallback(async () => {
    try {
      const r = await fetch('/api/replays')
      if (r.ok) setRecs(await r.json())
    } catch {
      // engine not up yet; the next refresh tries again
    }
  }, [])
  const making = recs.some((r) => r.video_status === 'making')
  const marker = `${status?.last_recording ?? ''}|${status?.training.recordings ?? 0}`
  useEffect(() => {
    const first = window.setTimeout(refresh, 0)
    const t = window.setInterval(refresh, making ? 1500 : 8000)
    return () => {
      window.clearTimeout(first)
      window.clearInterval(t)
    }
  }, [refresh, marker, making])

  const makeVideo = async (id: string) => {
    await fetch(`/api/replays/${id}/video`, { method: 'POST' })
    void refresh()
  }
  const playing = status?.replay?.id
  const shown = recs.slice(0, 8)
  return (
    <div className={`panel fame ${folded ? 'folded' : ''}`}>
      <h2>
        <FoldButton />
        HALL OF FAME{' '}
        {folded ? (
          <span className="sub">{recs.length ? `${recs.length} RUNS` : 'NO FLAGS YET'}</span>
        ) : (
          <span className="sub">EVERY RUN THAT REACHED A FLAG</span>
        )}
      </h2>
      {!folded && <GhostButtons />}
      {!folded && <EvolutionButtons />}
      {folded ? null : shown.length === 0 ? (
        <p className="empty">NO FLAGS YET. THE FIRST ONE IS RECORDED HERE.</p>
      ) : (
        <ol className="runs">
          {shown.map((r) => (
            <li
              key={r.id}
              className={r.id === playing ? 'playing' : ''}
              title={`${r.source === 'screen' ? 'On screen' : 'Training'} · ${new Date(r.at * 1000).toLocaleString()}`}
            >
              <button className="play" onClick={() => send({ type: 'replay', id: r.id })} aria-label={`Play run ${r.id}`}>
                ▶
              </button>
              <span className="who">{r.player === 'human' ? 'YOU' : r.generation ? `GEN ${r.generation}` : 'AI'}</span>
              <span className="lvl">{r.end_level && r.end_level !== r.level ? `${r.level}→${r.end_level}` : r.level}</span>
              <span className="time">{r.seconds.toFixed(1)}S</span>
              <span className="when">{new Date(r.at * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</span>
              {r.video_status === 'ready' ? (
                <a className="vid ready" href={`/api/replays/${r.id}/video`} download>
                  ⬇ MP4
                </a>
              ) : r.video_status === 'making' ? (
                <span className="vid making">MAKING…</span>
              ) : (
                <button className="vid" onClick={() => makeVideo(r.id)}>
                  {r.video_status === 'error' ? 'RETRY' : 'MAKE MP4'}
                </button>
              )}
            </li>
          ))}
        </ol>
      )}
    </div>
  )
}

const pct = (v: number, of: number) => `${Math.max(0, Math.min(100, (v / of) * 100))}%`
