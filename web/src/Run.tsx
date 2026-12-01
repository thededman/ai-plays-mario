// A run on the screen (#70): the AI plays from 1-1 with 3 lives, like a person, until game over.
// A start card before it, a results card after it, and the run clock while it plays.
import type { RunBest, ScreenRun } from './live'
import { runClock } from './route'

export function RunCard({ run }: { run: ScreenRun | null | undefined }) {
  if (!run) return null
  if (run.phase === 'start') return <StartCard run={run} />
  if (run.phase === 'over') return <ResultsCard run={run} />
  return <RunHud run={run} />
}

function StartCard({ run }: { run: ScreenRun }) {
  const count = Math.ceil(run.phase_left ?? 0)
  return (
    <div className="run-card start" role="status" aria-live="polite">
      <p className="run-no">
        {run.who === 'qwen' ? 'QWEN · ' : ''}RUN {run.number}
      </p>
      <p className="run-title">WORLD 1-1</p>
      <p className="run-lives">MARIO × {endless(run) ? <Inf /> : run.lives}</p>
      <p className="run-rules">
        {run.who === 'qwen' ? 'THE LOCAL MODEL PLAYS · ONE MOVE AT A TIME · ' : 'EVERY LEVEL · NO WARPS · '}
        {endless(run) ? `LIVES NEVER RUN OUT · ${STUCK} TRIES A LEVEL` : '3 LIVES'}
      </p>
      {run.best && <p className="run-best">TO BEAT: {bestLine(run.best)}</p>}
      <p className="run-count">{count > 0 ? count : 'GO!'}</p>
    </div>
  )
}

function ResultsCard({ run }: { run: ScreenRun }) {
  const next = Math.ceil(run.phase_left ?? 0)
  const cleared = run.splits.length
  return (
    <div className={`run-card over ${run.end === 'edge' || run.end === 'won' ? 'good' : ''}`} role="status" aria-live="polite">
      <p className="run-end">{run.end_text ?? 'RUN OVER'}</p>
      <p className="run-no">RUN {run.number}</p>
      <p className="run-reached">
        {run.end === 'won'
          ? 'ALL 32 LEVELS'
          : run.end === 'edge'
            ? `${run.level} COMES NEXT: TRAINING HASN'T REACHED IT YET`
            : `REACHED ${run.level} · X ${run.x}`}
      </p>
      <p className="run-cleared">
        {cleared} {cleared === 1 ? 'LEVEL' : 'LEVELS'} CLEARED
      </p>
      <p className="run-clock">
        <span className="lbl">RUN CLOCK</span> {runClock(run.seconds)}
      </p>
      {cleared > 0 && (
        <ol className="run-splits" aria-label="Splits: each level's time in this run">
          {run.splits.map((s) => (
            <li key={s.level}>
              <span>{s.level}</span>
              <span>{runClock(s.seconds)}</span>
            </li>
          ))}
        </ol>
      )}
      <p className="run-deaths">
        {run.deaths} {run.deaths === 1 ? 'LIFE' : 'LIVES'} LOST
      </p>
      {run.new_best ? (
        <p className="run-best new">★ NEW BEST RUN ★</p>
      ) : (
        run.best && <p className="run-best">BEST: {bestLine(run.best)}</p>
      )}
      <p className="run-next">NEXT RUN IN {next}</p>
    </div>
  )
}

function RunHud({ run }: { run: ScreenRun }) {
  return (
    <>
      {run.notice && (
        <div className="run-notice" role="status" aria-live="polite">
          <p className="run-notice-what">{run.notice.text}</p>
          <p className="run-notice-why">
            {run.notice.level} · X {run.notice.x.toLocaleString('en-US')} · TIME UP TAKES THE LIFE
          </p>
        </div>
      )}
      <RunBar run={run} />
    </>
  )
}

function RunBar({ run }: { run: ScreenRun }) {
  return (
    <div className="run-hud" aria-label="This run">
      <span>
        {run.who === 'qwen' ? 'QWEN · ' : ''}RUN {run.number}
      </span>
      <span className="clock">{runClock(run.seconds)}</span>
      <span>
        {run.level} · {runClock(run.level_seconds)}
      </span>
      <span>
        × {endless(run) ? <Inf /> : run.lives}
        {endless(run) && ` · ${run.tries_left ?? STUCK} TRIES LEFT`}
      </span>
    </div>
  )
}

/** ∞ in a font that has it (the pixel font doesn't). */
export const Inf = () => <span className="inf">∞</span>

const STUCK = 10 // lives lost on one level that end an endless run (engine: screenrun.STUCK_DEATHS)
const endless = (run: ScreenRun) => run.lives_on === false

function bestLine(b: RunBest) {
  const where = b.end === 'won' ? 'ALL 32 LEVELS' : b.end === 'edge' ? `ALL ${b.cleared} IT KNOWS` : `${b.level} X ${b.x}`
  return `RUN ${b.number} · ${where} · ${b.deaths} LOST · ${runClock(b.seconds)}`
}
