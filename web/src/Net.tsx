// A look inside the network as it plays (engine: netview.py), drawn two ways:
// - EYES: over the game, where it looked (a heat map), and in the corner the small gray picture it sees;
// - NETWORK: its layers from picture to move, like Chrispresso's diagram: the frames it sees, the
//   8 strongest filter maps in each picture layer, the 16 nodes that pushed hardest, and the 12
//   moves lit by how likely each was, the chosen one green. Lines are the strongest links right
//   now: cyan helped the move, red held it back.

import { useEffect, useRef, useState } from 'react'
import { useNetView, type NetView } from './live'

const bytes = (b64: string) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0))

/** size x size gray bytes (n of them stacked) -> a canvas, tinted. */
function grayCanvas(data: Uint8Array, size: number, n: number, tint: [number, number, number]) {
  const c = document.createElement('canvas')
  c.width = size
  c.height = size * n
  const img = c.getContext('2d')!.createImageData(size, size * n)
  for (let i = 0; i < size * size * n; i++) {
    const v = data[i]
    img.data[i * 4] = v * tint[0]
    img.data[i * 4 + 1] = v * tint[1]
    img.data[i * 4 + 2] = v * tint[2]
    img.data[i * 4 + 3] = 255
  }
  c.getContext('2d')!.putImageData(img, 0, 0)
  return c
}

/** Heat bytes -> a see-through canvas: dark blue, then cyan, yellow and red where it looked hardest. */
function heatCanvas(data: Uint8Array, size: number) {
  const c = document.createElement('canvas')
  c.width = c.height = size
  const img = c.getContext('2d')!.createImageData(size, size)
  for (let i = 0; i < size * size; i++) {
    const t = data[i] / 255
    const r = t < 0.5 ? 0 : (t - 0.5) * 2 * 255
    const g = t < 0.5 ? t * 2 * 230 : 230 - (t - 0.5) * 2 * 150
    const b = t < 0.5 ? 255 - t * 2 * 120 : 135 * (1 - t)
    const a = Math.max(0, (t - 0.3) / 0.7) // the weaker two-thirds stay clear
    img.data.set([r, g, b, Math.min(235, a ** 1.4 * 300)], i * 4)
  }
  c.getContext('2d')!.putImageData(img, 0, 0)
  return c
}

export function EyesOverlay() {
  const v = useNetView()
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const c = canvas.current
    if (!c || !v?.available) return
    const ctx = c.getContext('2d')!
    ctx.clearRect(0, 0, c.width, c.height)
    ctx.imageSmoothingEnabled = true
    ctx.drawImage(heatCanvas(bytes(v.heat.data), v.heat.size), 0, 0, c.width, c.height)
  }, [v])
  if (!v) return <div className="eyes-note">EYES: WAITING FOR THE NETWORK…</div>
  if (!v.available) return <div className="eyes-note">EYES: {v.why}</div>
  return (
    <>
      <canvas ref={canvas} className="eyes-heat" width={168} height={168} aria-hidden />
      <div className="eyes-inset" title="What the network is given: the screen shrunk to 84x84, in gray">
        <div className="eyes-seen" style={{ backgroundImage: `url(data:image/png;base64,${v.seen})` }} />
        <span>IT SEES</span>
      </div>
    </>
  )
}

type Live = Extract<NetView, { available: true }>

export function NetDiagram() {
  const v = useNetView()
  const canvas = useRef<HTMLCanvasElement>(null)
  const [size, setSize] = useState({ w: 0, h: 0 })

  useEffect(() => {
    const c = canvas.current
    if (!c) return
    const ro = new ResizeObserver(() => setSize({ w: c.clientWidth, h: c.clientHeight }))
    ro.observe(c)
    return () => ro.disconnect()
  }, [])

  useEffect(() => {
    const c = canvas.current
    if (!c || !size.w || !v?.available) return
    // Decode the frames first, then draw everything at once: drawn later on their own, the
    // next update could clear the canvas before they arrived (#63).
    let stale = false
    const seen = new Image()
    seen.src = `data:image/png;base64,${v.seen}`
    seen
      .decode()
      .then(() => {
        if (stale) return
        const dpr = window.devicePixelRatio || 1
        c.width = Math.round(size.w * dpr)
        c.height = Math.round(size.h * dpr)
        const ctx = c.getContext('2d')!
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
        draw(ctx, size.w, size.h, v, seen)
      })
      .catch(() => {}) // a newer look is on its way
    return () => {
      stale = true
    }
  }, [v, size])

  const live = v?.available ? v : null
  const sure = live ? Math.round(live.probs[live.action] * 100) : 0
  return (
    <div className="net">
      <canvas ref={canvas} className="net-canvas" aria-label="The network's layers, from what it sees to the move it picks" />
      {!v && <p className="empty">WAITING FOR THE NETWORK…</p>}
      {v && !v.available && <p className="empty">{v.why}</p>}
      {live && (
        <p className="net-line">
          <span className="lbl">CHOSE</span> {live.moves[live.action]} · {sure}% SURE · EXPECTS {live.value >= 0 ? '+' : ''}
          {live.value.toFixed(1)}
          {live.curious !== undefined && ` · CURIOUS ${live.curious >= 0 ? '+' : ''}${live.curious.toFixed(1)}`}
          {live.danger !== undefined && ` · SENSES ${live.danger || 'NO'} ${live.danger === 1 ? 'ENEMY' : 'ENEMIES'}`} · GEN{' '}
          {live.generation}
        </p>
      )}
    </div>
  )
}

const CYAN = '63, 216, 255'
const RED = '255, 77, 94'
const GREEN = '#4dffa6'

function draw(ctx: CanvasRenderingContext2D, W: number, H: number, v: Live, img: HTMLImageElement) {
  ctx.clearRect(0, 0, W, H)
  const top = 14 // room for the column titles
  const usable = H - top - 4
  const n = 8
  const thumb = Math.max(8, Math.min(usable / n - 3, W * 0.075))
  const colX = [0.02, 0.25, 0.37, 0.49, 0.62, 0.75].map((f) => f * W) // the moves' labels need the last quarter
  const ys = (count: number, h: number) => {
    const g = count > 1 ? (usable - h * count) / (count - 1) : 0
    return Array.from({ length: count }, (_, i) => top + i * (h + g))
  }

  // titles
  ctx.font = `${Math.max(6, Math.min(9, W / 50))}px "Press Start 2P", monospace` // titles fit a narrow column
  ctx.fillStyle = '#8c8798'
  ctx.textBaseline = 'top'
  ;['SEES', 'EYES', '', '', 'THINKS', 'MOVES'].forEach((t, i) => ctx.fillText(t, colX[i], 0))

  // the frames it sees: the newest in front, the 3 before it stacked behind
  const seenSize = Math.min(usable * 0.62, colX[1] - colX[0] - 18)
  const seenY = top + (usable - seenSize) / 2
  const drawSeen = () => {
    ctx.imageSmoothingEnabled = false
    for (let k = 0; k < 4; k++) {
      const off = (3 - k) * 4
      ctx.globalAlpha = k === 3 ? 1 : 0.45
      ctx.drawImage(img, k * 84, 0, 84, 84, colX[0] + off, seenY - off, seenSize, seenSize)
    }
    ctx.globalAlpha = 1
    ctx.strokeStyle = '#2a2633'
    ctx.strokeRect(colX[0] + 0.5, seenY + 0.5, seenSize, seenSize)
  }

  // the 3 picture layers: 8 maps each
  const layerY = ys(n, thumb)
  v.maps.forEach((m, li) => {
    const strip = grayCanvas(bytes(m.data), m.size, n, [0.35, 1, 0.65])
    ctx.imageSmoothingEnabled = false
    for (let k = 0; k < n; k++) {
      ctx.drawImage(strip, 0, k * m.size, m.size, m.size, colX[li + 1], layerY[k], thumb, thumb)
      ctx.strokeStyle = '#2a2633'
      ctx.strokeRect(colX[li + 1] + 0.5, layerY[k] + 0.5, thumb - 1, thumb - 1)
    }
  })

  // nodes and moves
  const nodeR = Math.max(3, Math.min(7, usable / 16 / 2 - 1.5))
  const nodeY = ys(v.nodes.ids.length, nodeR * 2).map((y) => y + nodeR)
  const moveR = Math.max(3.5, Math.min(8, usable / 12 / 2 - 1.5))
  const moveY = ys(v.moves.length, moveR * 2).map((y) => y + moveR)
  const nodeX = colX[4] + nodeR
  const moveX = colX[5] + moveR

  // links: the strongest few per layer, cyan for + and red for -
  const links = (m: number[][], from: (s: number) => [number, number], to: (d: number) => [number, number], keep: number, bright?: (d: number) => boolean) => {
    const all: [number, number, number][] = []
    m.forEach((row, d) => row.forEach((w, s) => all.push([d, s, w])))
    const peak = Math.max(1e-9, ...all.map((x) => Math.abs(x[2])))
    all
      .sort((a, b) => Math.abs(b[2]) - Math.abs(a[2]))
      .slice(0, keep)
      .reverse()
      .forEach(([d, s, w]) => {
        const k = Math.abs(w) / peak
        const [x1, y1] = from(s)
        const [x2, y2] = to(d)
        ctx.strokeStyle = `rgba(${w >= 0 ? CYAN : RED}, ${(bright?.(d) ? 0.35 : 0.12) + 0.6 * k})`
        ctx.lineWidth = 0.5 + 1.8 * k
        ctx.beginPath()
        ctx.moveTo(x1, y1)
        ctx.lineTo(x2, y2)
        ctx.stroke()
      })
  }
  const right = (li: number) => (s: number): [number, number] => [colX[li] + thumb, layerY[s] + thumb / 2]
  const left = (li: number) => (d: number): [number, number] => [colX[li], layerY[d] + thumb / 2]
  // the picture into the first layer: faint, one line per map
  ctx.strokeStyle = 'rgba(233, 228, 216, 0.12)'
  ctx.lineWidth = 0.6
  for (let k = 0; k < n; k++) {
    ctx.beginPath()
    ctx.moveTo(colX[0] + seenSize, seenY + seenSize / 2)
    ctx.lineTo(colX[1], layerY[k] + thumb / 2)
    ctx.stroke()
  }
  links(v.links.c1_c2, right(1), left(2), 20)
  links(v.links.c2_c3, right(2), left(3), 20)
  links(v.links.c3_nodes, right(3), (d) => [nodeX - nodeR, nodeY[d]], 28)
  links(v.links.nodes_moves, (s) => [nodeX + nodeR, nodeY[s]], (d) => [moveX - moveR, moveY[d]], 40, (d) => d === v.action)

  // node circles: brighter = more active
  const peakAct = Math.max(1e-9, ...v.nodes.act)
  v.nodes.act.forEach((a, i) => {
    const k = a / peakAct
    ctx.beginPath()
    ctx.arc(nodeX, nodeY[i], nodeR, 0, Math.PI * 2)
    ctx.fillStyle = `rgba(${CYAN}, ${0.15 + 0.85 * k})`
    ctx.fill()
    ctx.strokeStyle = '#0b0a0f'
    ctx.stroke()
  })

  // moves: lit by likelihood, the chosen one green, with its symbol and %
  ctx.font = `${Math.max(10, Math.min(16, moveR * 2 + 2, W / 26))}px VT323, monospace`
  ctx.textBaseline = 'middle'
  v.moves.forEach((label, i) => {
    const p = v.probs[i]
    const chosen = i === v.action
    ctx.beginPath()
    ctx.arc(moveX, moveY[i], moveR, 0, Math.PI * 2)
    ctx.fillStyle = chosen ? GREEN : `rgba(233, 228, 216, ${0.08 + 0.9 * Math.min(1, p * 2.5)})`
    ctx.fill()
    ctx.strokeStyle = chosen ? GREEN : '#3a3544'
    ctx.stroke()
    ctx.fillStyle = chosen ? GREEN : p > 0.05 ? '#e9e4d8' : '#8c8798'
    ctx.fillText(`${label} ${Math.round(p * 100)}%`, moveX + moveR + 5, moveY[i] + 1)
  })

  drawSeen()
}
