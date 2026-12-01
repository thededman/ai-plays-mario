// The learning journey (#72): the AI checks in when it needs help, and tries what the owner showed it.
import type { CheckIn, Control, LessonTries } from './live'

/** "Hey, I need help": Qwen's check-in, over the game while the AI plays. */
export function HelpBanner({ ask, send }: { ask: CheckIn | undefined; send: (c: Control) => void }) {
  if (!ask) return null
  return (
    <div className="help-banner" role="alert">
      {ask.picture && <img src={`/api/help/${ask.id}.png`} alt={`The screen just before a death in ${ask.level}`} />}
      <div className="help-text">
        <p className="help-title">HEY, I NEED HELP</p>
        <p className="help-where">
          {ask.level} · AROUND X {ask.x}
        </p>
        {ask.reason && <p className="help-reason">“{ask.reason}”</p>}
        <p className="help-buttons">
          <button className="help-train" onClick={() => send({ type: 'help', action: 'train', id: ask.id })}>
            TRAIN ME HERE
          </button>
          <button className="help-later" onClick={() => send({ type: 'help', action: 'later', id: ask.id })}>
            LATER
          </button>
        </p>
      </div>
    </div>
  )
}

const STAGE: Record<string, string> = {
  building: 'TURNING YOUR PLAY INTO LESSONS…',
  studying: 'STUDYING WHAT YOU SHOWED ME…',
  ready: 'GOT IT. MY TURN!',
  unstudied: "LEARN IS OFF, SO I HAVEN'T STUDIED IT. TRYING ANYWAY!",
}

/** After a TRAIN session: studying, then 5 tries from where the owner's lesson began. */
export function TriesCard({ tries }: { tries: LessonTries | null | undefined }) {
  if (!tries) return null
  const marks = (
    <span className="tries-marks" aria-label={`${tries.made} made of ${tries.results.length}`}>
      {Array.from({ length: tries.tries }, (_, i) => {
        const r = tries.results[i]
        return (
          <span key={i} className={r ? (r === 'made' ? 'made' : 'fell') : 'todo'}>
            {r ? (r === 'made' ? '✓' : '✗') : '·'}
          </span>
        )
      })}
    </span>
  )
  const goal = tries.goal_x == null ? `TO THE END OF ${tries.level}` : `FROM X ${tries.start_x} TO X ${tries.goal_x}`
  if (tries.phase === 'studying')
    return (
      <div className="run-card tries" role="status" aria-live="polite">
        <p className="run-end tries-thanks">THANKS!</p>
        <p className="run-reached">YOUR LESSON · {tries.level}</p>
        <p className="run-rules">{goal}</p>
        <p className="tries-stage">{STAGE[tries.stage] ?? STAGE.studying}</p>
        <p className="run-rules">THEN I GET {tries.tries} TRIES</p>
      </div>
    )
  if (tries.phase === 'between')
    return (
      <div className="run-card tries flash" role="status" aria-live="polite">
        <p className={`tries-result ${tries.results.at(-1) === 'made' ? 'made' : 'fell'}`}>{tries.last}</p>
        <p className="run-reached">
          TRY {tries.results.length} OF {tries.tries}
        </p>
        {marks}
      </div>
    )
  if (tries.phase === 'done')
    return (
      <div className="run-card tries" role="status" aria-live="polite">
        <p className="run-end tries-thanks">YOUR LESSON</p>
        <p className="run-clock">
          {tries.made} OF {tries.tries}
        </p>
        {marks}
        <p className="run-reached">{verdict(tries.made, tries.tries)}</p>
        <p className="run-next">BACK TO WATCH</p>
      </div>
    )
  return (
    <div className="tries-banner" role="status">
      MY TURN · {tries.level} · TRY {tries.try} OF {tries.tries} · {marks}
    </div>
  )
}

function verdict(made: number, of: number) {
  if (made === of) return 'I GOT IT EVERY TIME!'
  if (made >= of / 2) return "GETTING THERE. I'LL KEEP PRACTICING IT."
  if (made > 0) return "I'M STARTING TO GET IT. IT'S IN MY PRACTICE NOW."
  return "NOT YET. IT'S IN MY PRACTICE NOW; MAYBE SHOW ME ONCE MORE."
}
