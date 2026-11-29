// The live link to the engine: PNG frames and status messages in, controls out.

import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react'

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
  status: 'idle' | 'starting' | 'training' | 'studying' | 'paused' | 'error'
  message: string
  run: string
  generation: number
  steps: number
  steps_per_sec: number
  episodes: number
  clears: number
  recordings: number
  unlocked: string[]
  frontier: string
  levels: Record<string, LevelStats>
  best_distance: number // the frontier's
  avg_distance: number // the frontier's
  history: [number, number, number, number][] // the frontier's: generation, avg distance, best this gen, clear %
  death_x: Record<string, number[]>
  practice: Record<string, Practice>
  lessons: { count?: number; examples?: number; minutes?: number; copies?: number | null; weight?: number }
  drill?: Record<string, { step: number; steps: number; before: number | null; lessons: number; rate: number | null; tries: number }>
  device: string
  workers: number
}

export type LevelStats = {
  attempts: number
  clears: number
  warps: number
  exits: number
  other_warps?: number
  best: number
  avg: number
  clear_rate: number | null
}

export type Practice = {
  share?: number
  attempts?: number
  spots?: { x: number; deaths: number; pass_rate: number | null }[]
}

export type Status = {
  type: 'status'
  cartridge: { ok: boolean; message: string }
  mode: 'watch' | 'takeover' | 'teach' | 'replay'
  player: 'network' | 'random' | 'human' | 'replay'
  generation_playing: number | null
  speed: number
  fps: number
  audio_rate: number
  state: MarioState | null
  episodes: number
  deaths: number
  clears: number
  best_x: Record<string, number>
  death_x: number[]
  training: Training
  replay: (Omit<Recording, 'at' | 'distance' | 'reason' | 'cartridge' | 'state' | 'frame_count' | 'video' | 'video_status'> & { progress: number }) | null
  last_recording: string | null
  teach: { recording: boolean; seconds: number; level: string | null; saved: number; last: string | null; building: string }
  coach?: Coach
  cost?: Cost
}

// Claude's tokens building this project (from Claude Code's session logs), at API prices
export type Cost = {
  available: boolean
  message: string
  tokens?: number
  usd?: number
  parts?: { input: number; cache_write: number; cache_read: number; output: number }
  replies?: number
  models?: Record<string, number>
  latest?: { tag: string; title: string; tokens: number; usd: number } | null
  since?: { tokens: number; usd: number }
  coach?: { reviews: number; counted: number; tokens: number } | null
}

export type CoachNote = {
  at: number
  generation: number
  asked: boolean
  seconds: number
  note: string
  problems: { level: string; x: number; what: string }[]
  actions: { type: string; result: string; ok: boolean; reason: string }[]
}

export type Coach = {
  status: 'waiting' | 'thinking' | 'offline' | 'error'
  message: string
  model: string
  last_at: number | null
  next_in: number | null
  notes: CoachNote[]
  lesson_requests: { at: number; level: string; x: number; reason: string }[]
}

export type Recording = {
  id: string
  at: number
  cartridge: string
  state: string
  level: string
  end_level: string
  distance: number
  reason: string
  source: 'training' | 'screen'
  player: string
  generation: number | null
  frame_count: number
  seconds: number
  video: boolean
  video_status: 'none' | 'making' | 'ready' | 'error'
}

// The buttons the game is getting (whoever presses them), sent when they change: up to 30 times
// a second, so it is kept out of React state and read by the pad panel alone.
export type PadInput = {
  type: 'input'
  player: string // network, random, human, replay
  held: string[] // LEFT RIGHT UP DOWN B A SELECT START, in that order
  frame: number // frames into the attempt on screen
  log: { frame: number; held: string[]; x: number }[] // the latest changes, oldest first
}

let padInput: PadInput | null = null
const padListeners = new Set<() => void>()
const subscribePad = (fn: () => void) => {
  padListeners.add(fn)
  return () => padListeners.delete(fn)
}
export const usePadInput = () => useSyncExternalStore(subscribePad, () => padInput)

// A look inside the network at its latest decision (engine: netview.py), up to 10 a second,
// only while this viewer shows the EYES overlay or the NETWORK panel.
export type NetView =
  | { type: 'net'; available: false; why: string }
  | {
      type: 'net'
      available: true
      generation: number
      action: number
      moves: string[] // ▶+B+A ... in the network's move order
      probs: number[]
      value: number // the reward it expects from here
      seen: string // PNG, base64: the 4 frames it was given, 84x84 gray, oldest first, side by side
      heat: { size: number; data: string } // where it looked: size x size bytes, base64
      maps: { size: number; ids: number[]; data: string }[] // 8 strongest maps per picture layer
      nodes: { ids: number[]; act: number[] } // 16 of the 512 that pushed hardest
      links: { c1_c2: number[][]; c2_c3: number[][]; c3_nodes: number[][]; nodes_moves: number[][] }
    }

let netView: NetView | null = null
const netListeners = new Set<() => void>()
const subscribeNet = (fn: () => void) => {
  netListeners.add(fn)
  return () => netListeners.delete(fn)
}
export const useNetView = () => useSyncExternalStore(subscribeNet, () => netView)

export type Control =
  | { type: 'buttons'; buttons: string[] }
  | { type: 'mode'; mode: 'watch' | 'takeover' | 'teach' }
  | { type: 'lesson'; action: 'discard_last' }
  | { type: 'sound'; on: boolean }
  | { type: 'pad'; on: boolean }
  | { type: 'net'; on: boolean }
  | { type: 'coach'; action: 'ask' }
  | { type: 'speed'; value: number }
  | { type: 'reset' }
  | { type: 'train'; action: 'start' | 'pause' }
  | { type: 'replay'; id: string }

export function useLive(onFrame: (frame: ImageBitmap) => void, onSound?: (pcm: Int16Array) => void) {
  const [status, setStatus] = useState<Status | null>(null)
  const [connected, setConnected] = useState(false)
  const ws = useRef<WebSocket | null>(null)
  const frameCb = useRef(onFrame)
  const soundCb = useRef(onSound)
  useEffect(() => {
    frameCb.current = onFrame
    soundCb.current = onSound
  }, [onFrame, onSound])

  useEffect(() => {
    let closed = false
    let retry: number | undefined
    const open = () => {
      const proto = location.protocol === 'https:' ? 'wss' : 'ws'
      const sock = new WebSocket(`${proto}://${location.host}/ws/live`)
      sock.binaryType = 'arraybuffer'
      ws.current = sock
      sock.onopen = () => {
        setConnected(true)
        sock.send(JSON.stringify({ type: 'pad', on: true })) // ask for the pad's changes too
      }
      sock.onmessage = async (ev) => {
        if (typeof ev.data === 'string') {
          const msg = JSON.parse(ev.data)
          if (msg.type === 'input') {
            padInput = msg
            padListeners.forEach((fn) => fn())
          } else if (msg.type === 'net') {
            netView = msg
            netListeners.forEach((fn) => fn())
          } else setStatus(msg)
          return
        }
        const buf = ev.data as ArrayBuffer
        if (new Uint8Array(buf, 0, 1)[0] === 0x41) {
          // "A": the game's sound, mono 16-bit samples after the tag byte
          soundCb.current?.(new Int16Array(buf.slice(1)))
        } else {
          frameCb.current(await createImageBitmap(new Blob([buf], { type: 'image/png' })))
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
