// Desktop notifications when the AI checks in for help (#72).
import { useEffect, useState } from 'react'
import type { CheckIn } from './live'

/** Desktop notifications for check-ins, once the owner turns them on (the browser asks first). */
export function useCheckInAlerts(ask: CheckIn | undefined) {
  const supported = typeof Notification !== 'undefined'
  const [on, setOn] = useState(() => supported && Notification.permission === 'granted' && localStorage.getItem('alerts') === 'on')
  const toggle = async () => {
    if (!supported) return
    if (on) {
      localStorage.setItem('alerts', 'off')
      setOn(false)
      return
    }
    const p = Notification.permission === 'default' ? await Notification.requestPermission() : Notification.permission
    localStorage.setItem('alerts', p === 'granted' ? 'on' : 'off')
    setOn(p === 'granted')
  }
  useEffect(() => {
    if (!on || !ask) return
    const key = `${ask.id}@${Math.round(ask.at)}` // ids start again when the engine restarts
    if (localStorage.getItem('alerted') === key) return
    localStorage.setItem('alerted', key)
    const n = new Notification('AI Plays Mario: Hey, I need help', {
      body: `${ask.level} around x ${ask.x}. ${ask.reason}`.trim(),
      tag: 'check-in',
    })
    n.onclick = () => {
      window.focus()
      n.close()
    }
  }, [on, ask])
  return { supported, on, toggle }
}
