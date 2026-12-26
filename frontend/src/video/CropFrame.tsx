/** A frame over the video that marks the part shown in the ASCII picture. Same arithmetic as crop_box in compose.py. */
import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react'
import type { Crop } from '../api'
import { Button } from '../ui'

const clamp = (n: number) => Math.min(1, Math.max(0, n))

export default function CropFrame({ src, aspect, crop, usual, length, at, onChange }: {
  src: string; aspect: number; crop: Crop | null; usual: [number, number]; length: number
  at: (t: number) => number; onChange: (c: Crop | null) => void
}) {
  const box = useRef<HTMLDivElement>(null)
  const pic = useRef<HTMLVideoElement>(null)
  const grab = useRef<{ px: number; py: number; x: number; y: number } | null>(null)
  const [have, setHave] = useState(0) // width / height of the video, once it is loaded
  const [look, setLook] = useState(0) // seconds into the clip
  const [x, y, zoom] = crop ?? [...usual, 1]
  const fw = (have > aspect ? aspect / have : 1) / zoom, fh = (have > aspect ? 1 : have / aspect) / zoom
  const second = at(look)
  useEffect(() => { const p = pic.current; if (p && have) p.currentTime = Math.min(second, Math.max(0, p.duration - 0.05)) }, [second, have])

  const move = (e: PointerEvent<HTMLDivElement>) => {
    const g = grab.current, r = box.current?.getBoundingClientRect()
    if (!g || !r) return
    onChange([clamp(g.x + (e.clientX - g.px) / Math.max(1, r.width * (1 - fw))), clamp(g.y + (e.clientY - g.py) / Math.max(1, r.height * (1 - fh))), zoom])
  }
  const keys = (e: KeyboardEvent) => {
    const d = ({ ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] } as Record<string, number[]>)[e.key]
    if (!d) return
    e.preventDefault()
    onChange([clamp(x + d[0] * 0.02), clamp(y + d[1] * 0.02), zoom])
  }
  return (
    <div className="space-y-3">
      <div ref={box} className="relative mx-auto w-full touch-none overflow-hidden rounded-md bg-page select-none"
        style={{ aspectRatio: have || 16 / 9, maxWidth: `${22 * (have || 16 / 9)}rem` }}>
        <video ref={pic} src={src} className="size-full" muted playsInline preload="auto"
          onLoadedMetadata={(e) => setHave(e.currentTarget.videoWidth / e.currentTarget.videoHeight)} />
        {have > 0 && <div role="slider" tabIndex={0} aria-label="Part of the picture, move with the arrow keys" aria-valuetext={`${Math.round(x * 100)} % across, ${Math.round(y * 100)} % down`}
          className="absolute cursor-move border-2 border-accent outline-offset-2 focus-visible:outline-2"
          style={{ left: `${x * (1 - fw) * 100}%`, top: `${y * (1 - fh) * 100}%`, width: `${fw * 100}%`, height: `${fh * 100}%`, boxShadow: '0 0 0 100vmax rgb(0 0 0 / .6)' }}
          onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); grab.current = { px: e.clientX, py: e.clientY, x, y } }}
          onPointerMove={move} onPointerUp={() => { grab.current = null }} onKeyDown={keys} />}
      </div>
      <label className="flex items-center gap-3 text-sm">
        <span className="w-12 text-soft">Time</span>
        <input type="range" className="min-w-0 flex-1" min={0} max={Math.max(0.1, length)} step={0.1} value={Math.min(look, length)} onChange={(e) => setLook(Number(e.target.value))} />
        <span className="num w-12 text-right font-mono">{look.toFixed(1)} s</span>
      </label>
      <label className="flex items-center gap-3 text-sm">
        <span className="w-12 text-soft">Zoom</span>
        <input type="range" className="min-w-0 flex-1" min={1} max={4} step={0.05} value={zoom} onChange={(e) => onChange([x, y, Number(e.target.value)])} />
        <span className="num w-12 text-right font-mono">{zoom.toFixed(2)}×</span>
      </label>
      <div className="flex flex-wrap items-center gap-3">
        {crop && <Button small look="quiet" onClick={() => onChange(null)}>Reset</Button>}
        <span className="text-sm text-soft">The small style previews show the usual part. “Preview 5 s” shows yours.</span>
      </div>
    </div>
  )
}
