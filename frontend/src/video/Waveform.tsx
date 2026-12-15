/** The whole song: candidate parts, lyric lines and the selection, which can be dragged and resized. */
import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react'
import WaveSurfer from 'wavesurfer.js'
import Regions, { type Region } from 'wavesurfer.js/plugins/regions'
import type { ClipData } from '../api'
import { clock, clockExact } from '../format'
import { cx } from '../ui'

export const candidateColors = ['#338ced', '#e76624', '#00a888']
export interface Range { start: number; end: number }
export interface Player { play: (from: number, to: number) => void; pause: () => void }

interface Props {
  data: ClipData; audio: string; range: Range; onChange: (r: Range) => void; onPick: (index: number) => void
  onTime: (t: number) => void; onPlaying: (p: boolean) => void
}

export const Waveform = forwardRef<Player, Props>(function Waveform({ data, audio, range, onChange, onPick, onTime, onPlaying }, ref) {
  const box = useRef<HTMLDivElement>(null)
  const ws = useRef<WaveSurfer | null>(null)
  const region = useRef<Region | null>(null)
  const stopAt = useRef(0)
  const now = useRef({ range, onChange, onTime, onPlaying })
  now.current = { range, onChange, onTime, onPlaying }
  const [problem, setProblem] = useState(false)
  const { duration } = data

  useEffect(() => {
    const regions = Regions.create()
    const w = WaveSurfer.create({
      container: box.current!, height: 104, waveColor: '#59626f', progressColor: '#8f99a8', cursorColor: '#e8ebf0', cursorWidth: 1,
      barWidth: 2, barGap: 1, barRadius: 1, normalize: true, hideScrollbar: true, plugins: [regions],
      peaks: [data.peaks.length ? data.peaks : [0]], duration, url: data.has_audio ? audio : undefined,
    })
    ws.current = w
    const add = () => {
      const r = regions.addRegion({
        ...now.current.range, color: 'rgb(255 178 90 / 0.22)', minLength: data.min_length, maxLength: data.max_length,
      })
      region.current = r
    }
    w.on('ready', () => { if (!region.current) add() })
    regions.on('region-update', (r) => now.current.onChange({ start: r.start, end: r.end }))
    regions.on('region-updated', (r) => now.current.onChange({ start: r.start, end: r.end }))
    w.on('timeupdate', (t) => {
      now.current.onTime(t)
      if (stopAt.current && t >= stopAt.current) { stopAt.current = 0; w.pause() }
    })
    w.on('interaction', () => { stopAt.current = 0 })
    w.on('play', () => now.current.onPlaying(true))
    w.on('pause', () => now.current.onPlaying(false))
    w.on('finish', () => now.current.onPlaying(false))
    w.on('error', () => setProblem(true))
    return () => { region.current = null; ws.current = null; w.destroy() }
  }, [audio, data.peaks, data.has_audio, data.min_length, data.max_length, duration])

  // changes that come from the buttons and number fields
  useEffect(() => {
    const r = region.current
    if (r && (Math.abs(r.start - range.start) > 0.001 || Math.abs(r.end - range.end) > 0.001)) r.setOptions({ ...range })
  }, [range])

  useImperativeHandle(ref, () => ({
    play: (from, to) => {
      const w = ws.current
      if (!w) return
      w.setTime(from)
      stopAt.current = to
      void w.play()
    },
    pause: () => ws.current?.pause(),
  }), [])

  const at = (t: number) => `${(t / duration) * 100}%`
  const card = data.endcard && range.end - range.start > data.endcard ? data.endcard : 0
  return (
    <div className="select-none">
      <div className="relative mb-1 h-7">
        {data.candidates.map((c, i) => (
          <button key={i} type="button" onClick={() => onPick(i)} title={`${clock(c.start)} to ${clock(c.end)}: ${c.reason}`}
            aria-label={`Use suggestion ${i + 1}`}
            className="absolute h-3 rounded-sm opacity-80 hover:opacity-100"
            style={{ left: at(c.start), width: at(c.end - c.start), top: `${(i % 3) * 8}px`, background: candidateColors[i] }} />
        ))}
      </div>
      <div className="relative rounded-md border border-line bg-page">
        {data.candidates.map((c, i) => (
          <div key={i} aria-hidden className="pointer-events-none absolute inset-y-0 opacity-8"
            style={{ left: at(c.start), width: at(c.end - c.start), background: candidateColors[i] }} />
        ))}
        <div ref={box} className="wave relative" />
        {card > 0 && <div aria-hidden className="pointer-events-none absolute inset-y-0 z-10 border-l border-accent/70 bg-[repeating-linear-gradient(135deg,rgb(255_178_90/0.35)_0_3px,transparent_3px_7px)]"
          style={{ left: at(range.end - card), width: at(card) }} />}
        <div aria-hidden className="relative h-3 border-t border-line">
          {data.words.lines.map((l, i) => l.words.length > 0 && (
            <span key={i} className={cx('absolute inset-y-0 w-px', l.words[0].start >= range.start && l.words[0].start < range.end - card ? 'bg-accent' : 'bg-faint/60')}
              style={{ left: at(l.words[0].start) }} />
          ))}
        </div>
      </div>
      <div className="num mt-1 flex justify-between font-mono text-xs text-faint"><span>0:00</span><span>{clock(duration)}</span></div>
      <p className="num sr-only" aria-live="polite">Selected {clockExact(range.start)} to {clockExact(range.end)}</p>
      {problem && <p className="mt-2 text-sm text-warn">The audio could not be played in this browser. Choosing a clip still works.</p>}
    </div>
  )
})
