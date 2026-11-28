// The live link to the engine: PNG frames and status messages in, controls out.

import { useCallback, useEffect, useRef, useState } from 'react'

export type MarioState = {
  world: number
  stage: number
  level: string
  x: number
  y: number
  lives: number
  coins: number
  time: number
  score: number
  powerup: number
  dying: boolean
  in_pit: boolean
  on_flagpole: boolean
}

export type Training = {
  running: boolean
  status: 'idle' | 'starting' | 'training' | 'paused' | 'error'
  message: string
  run: string
  generation: number
  steps: number
  steps_per_sec: number
  episodes: number
  clears: number
  best_distance: number
  avg_distance: number
  history: [number, number, number, number][] // generation, avg distance, best this gen, clear %
  death_x: number[]
  device: string
  workers: number
}

export type Status = {
  type: 'status'
  cartridge: { ok: boolean; message: string }
  mode: 'watch' | 'takeover'
  player: 'network' | 'random' | 'human'
  generation_playing: number | null
  speed: number
  fps: number
  state: MarioState | null
  episodes: number
  deaths: number
  clears: number
  best_x: Record<string, number>
  death_x: number[]
  training: Training
}

export type Control =
  | { type: 'buttons'; buttons: string[] }
  | { type: 'mode'; mode: 'watch' | 'takeover' }
  | { type: 'speed'; value: number }
  | { type: 'reset' }
  | { type: 'train'; action: 'start' | 'pause' }

export function useLive(onFrame: (frame: ImageBitmap) => void) {
  const [status, setStatus] = useState<Status | null>(null)
  const [connected, setConnected] = useState(false)
  const ws = useRef<WebSocket | null>(null)
  const frameCb = useRef(onFrame)
  useEffect(() => {
    frameCb.current = onFrame
  }, [onFrame])

  useEffect(() => {
    let closed = false
    let retry: number | undefined
    const open = () => {
      const proto = location.protocol === 'https:' ? 'wss' : 'ws'
      const sock = new WebSocket(`${proto}://${location.host}/ws/live`)
      sock.binaryType = 'blob'
      ws.current = sock
      sock.onopen = () => setConnected(true)
      sock.onmessage = async (ev) => {
        if (typeof ev.data === 'string') {
          setStatus(JSON.parse(ev.data))
        } else {
          frameCb.current(await createImageBitmap(ev.data as Blob))
        }
      }
      sock.onclose = () => {
        setConnected(false)
        if (!closed) retry = window.setTimeout(open, 1000)
      }
    }
    open()
    return () => {
      closed = true
      window.clearTimeout(retry)
      ws.current?.close()
    }
  }, [])

  const send = useCallback((msg: Control) => {
    if (ws.current?.readyState === WebSocket.OPEN) ws.current.send(JSON.stringify(msg))
  }, [])

  return { status, connected, send }
}
