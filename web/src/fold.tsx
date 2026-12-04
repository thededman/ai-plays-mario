// The laptop view and folding side panels (#143): the fold wrapper and the buttons. The view
// itself, and what starts folded, are in view.ts.
import { useCallback, useContext, useState, type ReactNode } from 'react'
import { FoldContext, foldKey, startsFolded, type View } from './view'

/** Wraps one side panel. It adds no box of its own (display: contents), so the columns lay the
 * panel out as before; folded, the panel shows its title bar only. */
export function Foldable({ id, name, view, children }: { id: string; name: string; view: View; children: ReactNode }) {
  return (
    // keyed by view, so switching views reads that view's folds afresh
    <FoldState key={view} id={id} name={name} view={view}>
      {children}
    </FoldState>
  )
}

function FoldState({ id, name, view, children }: { id: string; name: string; view: View; children: ReactNode }) {
  const [folded, setFolded] = useState(() => startsFolded(view, id))
  const toggle = useCallback(() => {
    setFolded((f) => {
      localStorage.setItem(foldKey(view, id), f ? 'open' : 'folded')
      return !f
    })
  }, [view, id])
  return (
    <div className={`foldable ${folded ? 'folded' : ''}`}>
      <FoldContext.Provider value={{ folded, toggle, name }}>{children}</FoldContext.Provider>
    </div>
  )
}

/** The HIDE / SHOW button at the right of a panel's title bar. */
export function FoldButton() {
  const f = useContext(FoldContext)
  if (!f) return null
  return (
    <button
      className="fold"
      onClick={f.toggle}
      aria-expanded={!f.folded}
      title={f.folded ? `Show ${f.name}` : `Fold ${f.name} away, so the other panels get its room`}
    >
      {f.folded ? 'SHOW ▾' : 'HIDE ▴'}
    </button>
  )
}

/** The VIEW button in the marquee: TV (big text, for the couch) or LAPTOP (desk-size text). */
export function ViewButton({ view, switchView }: { view: View; switchView: () => void }) {
  return (
    <button
      className="view-switch"
      onClick={switchView}
      title={view === 'tv' ? 'Switch to the laptop view: desk-size text' : 'Switch to the TV view: big text, for the couch'}
    >
      VIEW: {view === 'tv' ? 'TV' : 'LAPTOP'}
    </button>
  )
}
