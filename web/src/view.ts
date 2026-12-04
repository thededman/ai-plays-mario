// The laptop view and folding side panels (#143): the view, and what is folded in it.
//
// The three-column layout was made for a TV and the couch: big text, every panel open. On a
// laptop's screen (a MacBook's 1512×760 browser window) that left half the panels out of sight.
// - The view: TV or LAPTOP. Picked by the screen it opens on (a laptop's screen has fine pixels and
//   is under 1800 points wide; a TV is wider), and switched with the VIEW button, remembered.
// - Any side panel folds to its title bar with its HIDE button, remembered for each view: the same
//   browser can show the viewer on the Mac and on the TV. On the laptop, OVERNIGHT and HALL OF
//   FAME start folded, so the coach has room.
import { createContext, useCallback, useContext, useState } from 'react'

export type View = 'tv' | 'laptop'

const VIEW_KEY = 'view'

/** A laptop's own screen: fine pixels (2× on a MacBook) and under 1800 points wide. A TV, even a
 * 4K one shown at 2×, is 1920 or wider. */
export function guessView(): View {
  return window.devicePixelRatio >= 1.5 && window.screen.width < 1800 ? 'laptop' : 'tv'
}

export function useView(): [View, () => void] {
  const [view, setView] = useState<View>(() => {
    const saved = localStorage.getItem(VIEW_KEY)
    return saved === 'tv' || saved === 'laptop' ? saved : guessView()
  })
  const switchView = useCallback(() => {
    setView((v) => {
      const next = v === 'tv' ? 'laptop' : 'tv'
      localStorage.setItem(VIEW_KEY, next)
      return next
    })
  }, [])
  return [view, switchView]
}

/** Panels that start folded in each view, before the owner folds or opens anything. */
const FOLDED_AT_FIRST: Record<View, string[]> = { tv: [], laptop: ['overnight', 'fame'] }

export const foldKey = (view: View, id: string) => `fold.${view}.${id}`

export function startsFolded(view: View, id: string): boolean {
  const saved = localStorage.getItem(foldKey(view, id))
  if (saved) return saved === 'folded'
  if (view === 'tv' && id === 'fame') return localStorage.getItem('fame') === 'folded' // the Hall of Fame's own fold (#60)
  return FOLDED_AT_FIRST[view].includes(id)
}

export type Fold = { folded: boolean; toggle: () => void; name: string }
export const FoldContext = createContext<Fold | null>(null)

/** Whether the panel this is inside is folded (false outside a Foldable). */
export const useFolded = () => useContext(FoldContext)?.folded ?? false

