// QWEN PLAYS (#119): the local model has the controller. Its last thought, the move it chose and
// how long it holds it, over the game; "THINKING…" while the game waits for it.
import type { QwenView, RunBest } from './live'

export function QwenCard({ qwen, best }: { qwen: QwenView | null | undefined; best: RunBest | null | undefined }) {
  if (!qwen) return null
  const model = shortName(qwen.model)
  return (
    <div className={`qwen-card ${qwen.thinking ? 'thinking' : ''}`} role="status" aria-live="polite">
      <p className="qwen-title">
        {model} PLAYS{qwen.thinking && <span className="qwen-dots"> · THINKING…</span>}
      </p>
      {qwen.error ? (
        <p className="qwen-error">{qwen.error}</p>
      ) : qwen.thought ? (
        <p className="qwen-thought">“{qwen.thought}”</p>
      ) : (
        <p className="qwen-thought">LOOKING AT THE SCREEN…</p>
      )}
      {qwen.move && (
        <p className="qwen-move">
          <span className="lbl">MOVE</span> {qwen.move} · {qwen.frames} FRAMES
        </p>
      )}
      <p className="qwen-stats">
        {qwen.moves} {qwen.moves === 1 ? 'MOVE' : 'MOVES'}
        {qwen.seconds !== null && ` · ${qwen.seconds} S A MOVE`}
      </p>
      {best && (
        <p className="qwen-best">
          QWEN'S BEST: {best.cleared ? `${best.cleared} CLEARED, ` : ''}
          {best.level} · X {best.x}
        </p>
      )}
    </div>
  )
}

/** "qwen3.6:35b-a3b" -> "QWEN3.6": the model's name without its size, for the card's title. */
export function shortName(model: string) {
  return (model.split(':')[0] || 'THE MODEL').toUpperCase()
}
