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
  still_learning?: string[] // levels it moved on from while still under the bar; they keep learning (#126)
  levels: Record<string, LevelStats>
  best_distance: number // the frontier's
  avg_distance: number // the frontier's
  history: [number, number, number, number][] // the frontier's: generation, avg distance, best this gen, clear %
  death_x: Record<string, number[]>
  practice: Record<string, Practice>
  // tries from where the game puts Mario back after a death past halfway (#111): level -> where, how many, clears
  respawn?: Record<string, { x: number; tries: number; clear_rate: number }>
  lessons: { count?: number; examples?: number; minutes?: number; copies?: number | null; weight?: number; own?: number }
  sum_of_best?: number // the speedrun: each level's fastest clear, added up (seconds)
  whole_runs?: number // non-stop (#88): whole runs from 1-1 so far
  best_whole_run?: WholeRun | null
  reached?: string // the furthest level any try has reached
  device: string
  workers: number
}

export type LevelStats = {
  attempts: number
  clears: number
  warps: number // warp pipes taken: worth nothing, the attempt ends
  exits: number
  best_time?: number // fastest clear from the level's start, seconds
  flag_x?: number // where its flag (or axe) is, from clears
  best: number
  avg: number
  clear_rate: number | null
}

export type Practice = {
  share?: number
  attempts?: number
  spots?: { x: number; deaths: number; pass_rate: number | null }[]
  walls?: number[] // spots almost never passed, where new heights pay (#90)
}

export type Status = {
  type: 'status'
  cartridge: { ok: boolean; message: string }
  mode: 'watch' | 'takeover' | 'teach' | 'replay' | 'tries' | 'qwen' // teach: TRAIN; tries: it tries the owner's lesson; qwen: QWEN PLAYS (#119)
  player: 'network' | 'random' | 'human' | 'replay' | 'qwen'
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
  overnight?: OvernightReport | null // OVERNIGHT (#88)
  moves?: string[] // every move the network can choose (#78)
  run?: ScreenRun | null // WATCH: the run on the screen, from 1-1 (#70)
  lives_on?: boolean // the game's own 3 lives; false: they never run out on screen (#77)
  tries?: LessonTries | null // after TRAIN: it tries what the owner showed it, 5 times (#72)
  ghost_race?: GhostRace | null // GHOST RACE: the level's other saved clears run beside the replay (#120)
  qwen?: QwenView | null // QWEN PLAYS: the local model has the controller (#119)
  qwen_best?: RunBest | null // its best run, kept apart from the network's
}

/** "qwen3.6:35b-a3b" -> "QWEN3.6": the model's name without its size (QWEN PLAYS, #119). */
export function shortName(model: string) {
  return (model.split(':')[0] || 'THE MODEL').toUpperCase()
}

/** QWEN PLAYS (#119): what the model is doing. */
export type QwenView = {
  model: string
  thinking: boolean // the game holds still while it decides
  thought: string // its last one-line thought
  move: string
  frames: number // how long it holds the move (60 a second)
  moves: number
  seconds: number | null // average seconds per answer lately
  error: string | null
}

/** The AI checking in: "Hey, I need help" (a lesson asked for by the coach). */
/** A whole run from 1-1 (#88). */
export type WholeRun = {
  cleared: number
  level: string
  x: number
  seconds: number
  splits: [string, number][]
  reason: string
  generation: number
}

/** OVERNIGHT (#88): the night so far, against where it started. */
export type OvernightReport = {
  on: boolean
  started_at: number
  hours: number
  generations: number
  unlocked_start: string[]
  unlocked_now: string[]
  reached_start: string | null
  reached_now: string
  clear_rates: Record<string, [number | null, number | null]>
  best_whole_run: WholeRun | null
  best_whole_run_start: WholeRun | null
  whole_runs: number
  restarts: number
  awake: boolean
  file: string
  help?: HelpSpot[] // where it asked for help tonight (#90)
}

/** A place the coach asked the owner for help overnight, with how many tries got there and past it (#90). */
export type HelpSpot = { level: string; x: number; asks: number; reached: number; passed: number }

export type CheckIn = { id: number; at: number; level: string; x: number; reason: string; picture: boolean }

export type LessonTries = {
  lesson: string
  level: string
  start_x: number
  goal_x: number | null // how far the owner got; null: he finished the level
  phase: 'studying' | 'trying' | 'between' | 'done'
  stage: 'building' | 'studying' | 'ready' | 'unstudied'
  try: number
  tries: number
  results: ('made' | 'fell' | 'stuck' | 'time')[]
  last: string | null
  made: number
  x: number
}

export type RunBest = {
  number: number
  cleared: number
  level: string
  x: number
  seconds: number
  deaths: number
  end: 'game_over' | 'won' | 'warp' | 'stuck' | 'edge' | null
  mode?: 'endless' | 'lives' | 'qwen'
}

export type ScreenRun = {
  number: number
  phase: 'start' | 'playing' | 'over' // the start card, the run, the results card
  phase_left: number | null // seconds left on a card
  level: string
  x: number
  seconds: number // the run clock
  level_seconds: number
  lives: number
  deaths: number
  splits: { level: string; seconds: number }[] // each level finished in this run
  end: 'game_over' | 'won' | 'warp' | 'stuck' | 'edge' | null // edge: reached a level not learned yet (#84)
  end_text: string | null
  lives_on?: boolean // false: lives never run out (#77)
  tries_left?: number | null // lives never run out: tries left on this level before STUCK AT
  new_best: boolean
  best: RunBest | null
  // why a life is about to go, for a few seconds (#94): stuck 10 s, so the game's TIME UP takes it
  notice?: { what: 'stuck'; level: string; x: number; seconds: number; text: string } | null
  who?: 'network' | 'qwen' // who plays this run (#119)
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
  status: 'waiting' | 'thinking' | 'offline' | 'error' | 'off' // off: no coach set up (#96)
  message: string
  model: string
  setup?: { on: boolean; kind: 'ollama' | 'openai'; url: string; model: string } // COACH SETUP (#96)
  last_at: number | null
  next_in: number | null
  notes: CoachNote[]
  lesson_requests: CheckIn[]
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
      danger?: number // how many enemies it senses near Mario (#93), up to 4
      seen: string // PNG, base64: the 4 frames it was given, 84x84 gray, oldest first, side by side
      heat: { size: number; data: string } // where it looked: size x size bytes, base64
      maps: { size: number; ids: number[]; data: string }[] // 8 strongest maps per picture layer
      nodes: { ids: number[]; act: number[] } // 16 of the 512 that pushed hardest
      links: { c1_c2: number[][]; c2_c3: number[][]; c3_nodes: number[][]; nodes_moves: number[][] }
    }

/** GHOST RACE (#120): the race on the screen. */
export type GhostRace = { level: string; count: number; leader_gen: number; from_gen: number; to_gen: number }

/** Where each ghost is on the latest frame: [generation, x, y, dying] in the picture's pixels. */
export type GhostView = { type: 'ghosts'; frame: number; items: [number, number, number, number][] }

let ghostView: GhostView | null = null
const ghostListeners = new Set<() => void>()
const subscribeGhosts = (fn: () => void) => {
  ghostListeners.add(fn)
  return () => ghostListeners.delete(fn)
}
export const useGhosts = () => useSyncExternalStore(subscribeGhosts, () => ghostView)

let netView: NetView | null = null
const netListeners = new Set<() => void>()
const subscribeNet = (fn: () => void) => {
  netListeners.add(fn)
  return () => netListeners.delete(fn)
}
export const useNetView = () => useSyncExternalStore(subscribeNet, () => netView)

export type Control =
  | { type: 'buttons'; buttons: string[] }
  | { type: 'mode'; mode: 'watch' | 'takeover' | 'teach' | 'qwen' }
  | { type: 'lesson'; action: 'discard_last' }
  | { type: 'sound'; on: boolean }
  | { type: 'pad'; on: boolean }
  | { type: 'net'; on: boolean }
  | { type: 'coach'; action: 'ask' }
  | { type: 'speed'; value: number }
  | { type: 'reset' }
  | { type: 'train'; action: 'start' | 'pause' }
  | { type: 'overnight'; on: boolean }
  | { type: 'lives'; on: boolean }
  | { type: 'help'; action: 'train' | 'later'; id: number }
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
          } else if (msg.type === 'ghosts') {
            ghostView = msg
            ghostListeners.forEach((fn) => fn())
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
