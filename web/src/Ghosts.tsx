// GHOST RACE (#120): a level's saved clears, from its first to its fastest, at once. The fastest
// plays on the screen; the others run beside it as see-through markers (our own, not the game's
// sprites), each with its generation: red the oldest, cyan the newest.
import { useEffect, useRef, useState } from 'react'
import { useGhosts, type GhostRace } from './live'

const W = 240 // the game picture: the NES screen less 8 px on each side
const H = 224

/** The ghosts over the game: one canvas in the picture's own pixels, stretched with it. */
export function GhostLayer({ race }: { race: GhostRace }) {
  const g = useGhosts()
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const c = canvas.current
    if (!c) return
    const ctx = c.getContext('2d')!
    ctx.clearRect(0, 0, W, H)
    if (!g) return
    const span = Math.max(1, race.to_gen - race.from_gen)
    // the oldest drawn first, so the newest are on top
    for (const [gen, x, y, dead] of [...g.items].sort((a, b) => a[0] - b[0])) {
      const t = (gen - race.from_gen) / span
      const [r, gr, b] = mix(t)
      ctx.globalAlpha = dead ? 0.2 : 0.4
      ctx.fillStyle = `rgb(${r} ${gr} ${b})`
      ctx.strokeStyle = `rgb(${r} ${gr} ${b})`
      ctx.beginPath()
      ctx.roundRect(x - 6, y - 9, 12, 18, 4)
      ctx.fill()
      ctx.globalAlpha = dead ? 0.3 : 0.9
      ctx.lineWidth = 1
      ctx.stroke()
      ctx.font = '6px "Press Start 2P", monospace'
      ctx.textAlign = 'center'
      ctx.fillStyle = '#fff'
      ctx.fillText(short(gen), x, y - 12)
    }
    ctx.globalAlpha = 1
  }, [g, race])
  return (
    <>
      <canvas ref={canvas} className="ghost-layer" width={W} height={H} aria-hidden />
      <div className="ghost-caption" role="status">
        GHOST RACE · {race.level} · GEN {race.leader_gen.toLocaleString('en-US')} LEADS {race.count}{' '}
        {race.count === 1 ? 'GHOST' : 'GHOSTS'} · GEN {race.from_gen.toLocaleString('en-US')} →{' '}
        {race.to_gen.toLocaleString('en-US')}
      </div>
    </>
  )
}

/** Red (oldest) to amber to cyan (newest), the cabinet's own colours. */
function mix(t: number): [number, number, number] {
  const stops: [number, number, number][] = [
    [255, 77, 94],
    [255, 179, 71],
    [63, 216, 255],
  ]
  const s = Math.min(1, Math.max(0, t)) * 2
  const i = Math.min(1, Math.floor(s))
  const f = s - i
  const [a, b] = [stops[i], stops[i + 1]]
  return [0, 1, 2].map((k) => Math.round(a[k] + (b[k] - a[k]) * f)) as [number, number, number]
}

const short = (gen: number) => (gen >= 10000 ? `${Math.round(gen / 1000)}K` : `${gen}`)

/** The Hall of Fame's race buttons: one per level with enough saved clears. */
export function GhostButtons() {
  const [levels, setLevels] = useState<string[]>([])
  const [making, setMaking] = useState<Record<string, string>>({})
  // Poll faster only while a race is being made. The effect hangs on this yes/no, not on
  // `making` itself: each load sets a new `making` object, and depending on that re-ran the
  // effect, which loaded again at once, in a loop as fast as the engine answered (#160).
  const busy = Object.values(making).includes('making')
  useEffect(() => {
    let stop = false
    const load = async () => {
      try {
        const r = await fetch('/api/ghosts')
        if (r.ok && !stop) {
          const d = await r.json()
          setLevels(d.levels)
          setMaking(d.making)
        }
      } catch {
        // engine not up yet
      }
    }
    void load()
    const t = window.setInterval(load, busy ? 1500 : 15000)
    return () => {
      stop = true
      window.clearInterval(t)
    }
  }, [busy])
  if (!levels.length) return null
  const race = async (lv: string) => {
    const r = await fetch(`/api/ghosts/${lv}`, { method: 'POST' })
    if (r.ok) {
      const d = await r.json()
      if (d.status === 'making') setMaking((m) => ({ ...m, [lv]: 'making' }))
    }
  }
  return (
    <p className="ghost-row" title="GHOST RACE: the level's fastest saved clear plays, and every other one runs beside it as a ghost">
      <span className="lbl">GHOST RACE</span>
      {levels.map((lv) => (
        <button key={lv} onClick={() => void race(lv)} disabled={making[lv] === 'making'}>
          {making[lv] === 'making' ? `${lv}…` : making[lv] === 'error' ? `${lv} ✗` : lv}
        </button>
      ))}
    </p>
  )
}
