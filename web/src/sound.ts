// The game's sound, played as it streams in from the engine.
//
// Each frame's samples (mono, 16-bit) are queued right after the previous ones, a little ahead
// of now, so they play gaplessly and stay in time with the picture. Browsers only start sound
// after a click or key press, so turning it on has to happen in one.

const LEAD = 0.06 // seconds of sound kept queued ahead: enough to ride out network jitter
const MAX_AHEAD = 0.3 // further ahead than this and the queue is dropped: sound would lag the picture

export class GameSound {
  private ctx: AudioContext | null = null
  private next = 0
  private gain: GainNode | null = null
  private rate = 32040.5

  setRate(rate: number): void {
    this.rate = rate
  }

  get playing(): boolean {
    return this.ctx?.state === 'running'
  }

  /** Call from a click or key press. */
  async start(): Promise<boolean> {
    if (!this.ctx) {
      this.ctx = new AudioContext()
      this.gain = this.ctx.createGain()
      this.gain.gain.value = 0.6
      this.gain.connect(this.ctx.destination)
    }
    await this.ctx.resume()
    this.next = 0
    return this.playing
  }

  async stop(): Promise<void> {
    await this.ctx?.suspend()
  }

  push(pcm: Int16Array): void {
    const ctx = this.ctx
    if (!ctx || ctx.state !== 'running' || !this.gain || pcm.length === 0) return
    const buf = ctx.createBuffer(1, pcm.length, this.rate)
    const ch = buf.getChannelData(0)
    for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768
    const now = ctx.currentTime
    if (this.next < now + 0.01 || this.next > now + MAX_AHEAD) this.next = now + LEAD
    const src = ctx.createBufferSource()
    src.buffer = buf
    src.connect(this.gain)
    src.start(this.next)
    this.next += buf.duration
  }
}
