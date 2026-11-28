// TV snow: what an old set showed on a dead channel. Drawn while there is no game feed.

import { useEffect, useRef } from 'react'

const W = 256 // the NES screen's width: one grain per game pixel
const H = 224
const FPS = 30
const ROWS = H * 4 // a long strip of noise; each frame shows a window of it at a random row

function makeNoise(): Uint32Array {
  const px = new Uint32Array(W * ROWS)
  for (let i = 0; i < px.length; i++) {
    const r = Math.random()
    const v = Math.floor(255 * r * r * 0.9 + (r > 0.97 ? 25 : 0)) // mostly dark grains, a few bright
    const b = Math.min(255, v + 12) // a touch of blue, like a cold tube
    px[i] = (255 << 24) | (b << 16) | (v << 8) | v // ABGR in memory (little-endian)
  }
  return px
}

export function Static() {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const c = canvas.current
    const ctx = c?.getContext('2d')
    if (!c || !ctx) return
    const noise = makeNoise()
    const img = ctx.createImageData(W, H)
    const view = new Uint32Array(img.data.buffer)
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    let raf = 0
    let last = 0
    let roll = 0 // the slow dark band that drifts down the picture
    const draw = (t: number) => {
      raf = requestAnimationFrame(draw)
      if (t - last < 1000 / FPS) return
      last = t
      const row = Math.floor(Math.random() * (ROWS - H))
      view.set(noise.subarray(row * W, (row + H) * W))
      ctx.putImageData(img, 0, 0)
      roll = (roll + 2.5) % (H + 80)
      const g = ctx.createLinearGradient(0, roll - 80, 0, roll)
      g.addColorStop(0, 'rgb(0 0 0 / 0)')
      g.addColorStop(0.5, 'rgb(0 0 0 / 0.35)')
      g.addColorStop(1, 'rgb(0 0 0 / 0)')
      ctx.fillStyle = g
      ctx.fillRect(0, roll - 80, W, 80)
    }
    if (still) {
      view.set(noise.subarray(0, W * H))
      ctx.putImageData(img, 0, 0)
    } else {
      raf = requestAnimationFrame(draw)
    }
    return () => cancelAnimationFrame(raf)
  }, [])
  return <canvas ref={canvas} className="static" width={W} height={H} aria-hidden />
}
