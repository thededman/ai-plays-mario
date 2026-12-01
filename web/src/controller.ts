// The owner's controls: an Xbox controller through the browser's Gamepad API, or the keyboard.
//
// Xbox pad (standard mapping)      Keyboard
//   B ............ NES A (jump)      X or K       (NES layout, the default; see padmap.ts:
//   A or X ....... NES B (run/fire)  Z or J        the "xbox" layout puts jump on A)
//   D-pad / stick  directions        arrows or WASD
//   Menu ......... START             Enter
//   View ......... SELECT            Shift
//   Y ............ take over / hand back to the AI   T
//   View + Y ..... teach (play, saved as lessons)     L

import { useEffect, useRef, useState } from 'react'
import { padButtons, type PadLayout } from './padmap'

const PAD_TOGGLE = 3 // Y
const PAD_VIEW = 8 // held with Y: teach

const KEYS: Record<string, string> = {
  ArrowUp: 'UP',
  ArrowDown: 'DOWN',
  ArrowLeft: 'LEFT',
  ArrowRight: 'RIGHT',
  KeyW: 'UP',
  KeyS: 'DOWN',
  KeyA: 'LEFT',
  KeyD: 'RIGHT',
  KeyX: 'A',
  KeyK: 'A',
  KeyZ: 'B',
  KeyJ: 'B',
  Enter: 'START',
  ShiftLeft: 'SELECT',
  ShiftRight: 'SELECT',
}
const KEY_TOGGLE = 'KeyT'
const KEY_TEACH = 'KeyL'


export function useController(opts: {
  active: boolean // The owner has control: send what he holds
  onButtons: (buttons: string[]) => void
  onToggle: () => void
  onTeach: () => void
  layout: PadLayout
}) {
  const [padName, setPadName] = useState<string | null>(null)
  const [held, setHeld] = useState<string[]>([])
  const optsRef = useRef(opts)
  useEffect(() => {
    optsRef.current = opts
  })

  useEffect(() => {
    const keys = new Set<string>()
    let last = ''
    let toggleDown = false
    let raf = 0

    const isTyping = (e: KeyboardEvent) =>
      e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement

    const onKeyDown = (e: KeyboardEvent) => {
      if (isTyping(e)) return
      if (e.code === KEY_TOGGLE && !e.repeat) optsRef.current.onToggle()
      if (e.code === KEY_TEACH && !e.repeat) optsRef.current.onTeach()
      if (KEYS[e.code] && optsRef.current.active) {
        keys.add(KEYS[e.code])
        e.preventDefault() // arrows must not scroll the page while playing
      }
    }
    const onKeyUp = (e: KeyboardEvent) => {
      if (KEYS[e.code]) keys.delete(KEYS[e.code])
    }
    const onBlur = () => {
      // Window left: let go of everything so Mario doesn't run on by himself.
      keys.clear()
      last = ''
      optsRef.current.onButtons([])
    }

    const tick = () => {
      const pad = [...navigator.getGamepads()].find((p): p is Gamepad => !!p)
      setPadName((prev) => (prev === (pad?.id ?? null) ? prev : (pad?.id ?? null)))
      const now = new Set(keys)
      if (pad) {
        padButtons(pad.buttons.map((b) => b.pressed), pad.axes, optsRef.current.layout).forEach((b) => now.add(b))
        const t = pad.buttons[PAD_TOGGLE]?.pressed ?? false
        if (t && !toggleDown) {
          if (pad.buttons[PAD_VIEW]?.pressed) optsRef.current.onTeach()
          else optsRef.current.onToggle()
        }
        toggleDown = t
      }
      const buttons = optsRef.current.active ? [...now].sort() : []
      const key = buttons.join(',')
      if (key !== last) {
        last = key
        setHeld(buttons)
        optsRef.current.onButtons(buttons)
      }
      raf = requestAnimationFrame(tick)
    }

    window.addEventListener('keydown', onKeyDown)
    window.addEventListener('keyup', onKeyUp)
    window.addEventListener('blur', onBlur)
    raf = requestAnimationFrame(tick)
    return () => {
      window.removeEventListener('keydown', onKeyDown)
      window.removeEventListener('keyup', onKeyUp)
      window.removeEventListener('blur', onBlur)
      cancelAnimationFrame(raf)
    }
  }, [])

  return { padName, held }
}
