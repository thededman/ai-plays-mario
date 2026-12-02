// EVOLUTION VIDEO (#121): one click makes a YouTube-ready MP4 of how the network learned a level:
// its first clear, one on the way, and its fastest, side by side over the learning curve. No game
// sound, so the music doesn't get it claimed.
import { useEffect, useState } from 'react'

type State = { levels: string[]; making: Record<string, string>; ready: Record<string, string> }

export function EvolutionButtons() {
  const [st, setSt] = useState<State>({ levels: [], making: {}, ready: {} })
  const busy = Object.values(st.making).includes('making')
  useEffect(() => {
    let stop = false
    const load = async () => {
      try {
        const r = await fetch('/api/evolution')
        if (r.ok && !stop) setSt(await r.json())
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
  if (!st.levels.length) return null
  const make = async (lv: string) => {
    const r = await fetch(`/api/evolution/${lv}`, { method: 'POST' })
    if (r.ok) setSt((s) => ({ ...s, making: { ...s.making, [lv]: 'making' } }))
  }
  return (
    <p
      className="ghost-row evo-row"
      title="VIDEO: a 1920x1080 MP4 of how it learned the level (first clear, one on the way, fastest), with the learning curve; no game sound"
    >
      <span className="lbl">🎬 VIDEO</span>
      {st.levels.map((lv) =>
        st.making[lv] === 'making' ? (
          <button key={lv} disabled>
            {lv}…
          </button>
        ) : (
          <span key={lv} className="evo-level">
            <button onClick={() => void make(lv)} title={st.ready[lv] ? 'Make it again, with the newest runs' : 'Make it'}>
              {st.making[lv] === 'error' ? `${lv} ✗` : lv}
            </button>
            {st.ready[lv] && (
              <a href={`/api/evolution/${lv}/video`} download title={`Download ${st.ready[lv]}`}>
                ⬇
              </a>
            )}
          </span>
        ),
      )}
    </p>
  )
}
