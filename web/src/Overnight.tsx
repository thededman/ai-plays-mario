// OVERNIGHT (#88): training left on its own, and the morning report of how far it got.
import type { Control, OvernightReport } from './live'
import { runClock, wholeRunLine } from './route'
import { FoldButton } from './fold'

const hm = (h: number) => `${Math.floor(h)}:${String(Math.round((h % 1) * 60)).padStart(2, '0')}`

export function OvernightPanel({ report, send }: { report: OvernightReport | null | undefined; send: (c: Control) => void }) {
  if (!report) return null
  const r = report
  const levels = Object.entries(r.clear_rates)
  const pct = (v: number | null) => (v == null ? '-' : `${Math.round(v)}%`)
  return (
    <div className={`panel overnight ${r.on ? 'on' : ''}`}>
      <h2>
        <FoldButton />
        {r.on ? 'OVERNIGHT' : 'LAST NIGHT'}{' '}
        <span className="sub">
          {hm(r.hours)} · GEN +{r.generations.toLocaleString()}
          {r.on && (r.awake ? ' · MAC KEPT AWAKE' : ' · MAC MAY SLEEP')}
        </span>
      </h2>
      <p className="night-line">
        <span className="lbl">REACHED</span> {r.reached_start ?? '-'} → {r.reached_now}
        {'  '}
        <span className="lbl">LEARNING</span> {r.unlocked_start.at(-1) ?? '-'} → {r.unlocked_now.at(-1)}
      </p>
      <p className="night-line">
        <span className="lbl">BEST WHOLE RUN</span> {wholeRunLine(r.best_whole_run)}
        {r.whole_runs > 0 && ` · ${r.whole_runs.toLocaleString()} TONIGHT`}
      </p>
      {r.best_whole_run && r.best_whole_run.splits.length > 0 && (
        <ol className="night-splits" aria-label="The best whole run's splits">
          {r.best_whole_run.splits.map(([lv, s]) => (
            <li key={lv}>
              {lv} {runClock(s)}
            </li>
          ))}
        </ol>
      )}
      {levels.length > 0 && (
        <table className="night-table">
          <thead>
            <tr>
              <th>LEVEL</th>
              <th>START</th>
              <th>NOW</th>
            </tr>
          </thead>
          <tbody>
            {levels.map(([lv, [a, b]]) => (
              <tr key={lv} className={b != null && (a == null || b > a) ? 'up' : b != null && a != null && b < a ? 'down' : ''}>
                <td>{lv}</td>
                <td>{pct(a)}</td>
                <td>{pct(b)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {r.help && r.help.length > 0 && (
        <div className="night-help">
          <span className="lbl">WANTS YOUR HELP</span>
          <ol>
            {r.help.map((h) => (
              <li key={`${h.level}-${h.x}`}>
                {h.level} X {h.x.toLocaleString()} · ASKED {h.asks}× · {h.passed.toLocaleString()} OF{' '}
                {h.reached.toLocaleString()} GOT PAST
              </li>
            ))}
          </ol>
        </div>
      )}
      <p className="night-foot">
        {r.restarts > 0 ? `TRAINING RESTARTED ${r.restarts}× BY THE WATCHDOG · ` : ''}
        REPORT FILE: runs/overnight-report.md
        {!r.on && (
          <button className="night-again" onClick={() => send({ type: 'overnight', on: true })}>
            START ANOTHER NIGHT
          </button>
        )}
      </p>
    </div>
  )
}
