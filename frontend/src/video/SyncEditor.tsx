/** Song, lyrics and video on one timeline: hear and see them together, and move them until they match. */
import { memo, useCallback, useEffect, useMemo, useRef, useState, type PointerEvent, type ReactNode } from 'react'
import { fileUrl, put, type ClipData, type Line, type Video } from '../api'
import { clockExact } from '../format'
import { remember } from '../live'
import { Button, cx, Notice, useAction } from '../ui'
import { backwards, jumps, matchBeats, moveLine, moveWord, nextSpot, shiftAll, stretchAll, tapWord, videoTime, type Spot } from './sync'
import type { Range } from './Waveform'

interface Props {
  video: Video; data: ClipData; range: Range; withLyrics: boolean; locked: boolean; otherPlaying: boolean
  videoStart: number; onVideoStart: (s: number) => void; videoEnd: number; onVideoEnd: (s: number) => void
  onPlay: () => void; onDirty: (d: boolean) => void; onSaved: () => Promise<void>
}

const signed = (n: number) => `${n > 0 ? '+' : '−'}${Math.abs(n)}`

export default function SyncEditor({
  video: v, data, range, withLyrics, locked, otherPlaying, videoStart, onVideoStart, videoEnd, onVideoEnd, onPlay, onDirty, onSaved,
}: Props) {
  const [lines, setLines] = useState<Line[]>(data.words.lines)
  const [past, setPast] = useState<Line[][]>([])
  const [chosen, setChosen] = useState<number | null>(null)
  const [time, setTime] = useState(range.start) // seconds in the song
  const [playing, setPlaying] = useState(false)
  const [rate, setRate] = useState(1)
  const [zoom, setZoom] = useState(70) // pixels per second
  const [tap, setTap] = useState<Spot | null>(null)
  const [broken, setBroken] = useState(false)
  const audio = useRef<HTMLAudioElement>(null)
  const picture = useRef<HTMLVideoElement>(null)
  const save = useAction(), listen = useAction()

  useEffect(() => { setLines(data.words.lines); setPast([]); setTap(null) }, [data.words.lines])
  const dirty = lines !== data.words.lines
  useEffect(() => onDirty(dirty), [dirty, onDirty])
  const edit = useCallback((next: Line[]) => { setPast((p) => [...p.slice(-60), lines]); setLines(next) }, [lines])

  const { start, end } = range
  const length = end - start, textEnd = end - data.endcard
  const hasVideo = data.has_video && v.own_song
  const total = data.video_duration, turn = videoEnd || total // where the picture turns back

  // -- playing: the song leads, the picture follows ------------------------------------------------

  const follow = useCallback((now: number, running: boolean) => {
    const p = picture.current
    if (!p || p.readyState < 1) return
    const t = Math.max(0, now - start)
    const want = Math.min(videoTime(t, videoStart, turn), Math.max(0, p.duration - 0.04))
    const off = p.currentTime - want
    // a video element cannot play backwards, so then it is stepped like when paused
    if (!running || backwards(t, videoStart, turn)) { if (!p.paused) p.pause(); if (Math.abs(off) > 0.015 && (!running || !p.seeking)) p.currentTime = want; return }
    if (Math.abs(off) > 0.2) { if (!p.seeking) p.currentTime = want }
    // small differences are caught up by running a little faster or slower, which does not stutter
    const speed = rate * (Math.abs(off) > 0.2 ? 1 : Math.min(1.25, Math.max(0.75, 1 - off * 2)))
    if (Math.abs(p.playbackRate - speed) > 0.01) p.playbackRate = speed
    if (p.paused) void p.play().catch(() => {})
  }, [start, videoStart, turn, rate])

  const stop = useCallback(() => { audio.current?.pause(); setPlaying(false); setTap(null) }, [])
  const seek = useCallback((t: number) => {
    const to = Math.min(Math.max(t, start), end)
    if (audio.current) audio.current.currentTime = to
    setTime(to)
  }, [start, end])
  const play = (from?: number) => {
    const a = audio.current
    if (!a) return
    onPlay()
    if (from !== undefined || a.currentTime < start - 0.05 || a.currentTime >= end - 0.1) seek(from ?? start)
    a.playbackRate = rate
    void a.play().then(() => setPlaying(true), () => setBroken(true))
  }

  useEffect(() => { if (audio.current) audio.current.playbackRate = rate }, [rate, playing])
  useEffect(() => { if (otherPlaying) stop() }, [otherPlaying, stop])
  useEffect(() => { if (!playing) follow(time, false) }, [playing, time, follow])
  useEffect(() => {
    const now = audio.current?.currentTime ?? 0
    if (now < start || now > end) seek(start)
  }, [start, end, seek])
  useEffect(() => {
    if (!playing) return
    let frame = 0
    const tick = () => {
      const a = audio.current
      if (!a) return
      if (a.currentTime >= end || a.ended) { stop(); seek(end); return }
      setTime(a.currentTime)
      follow(a.currentTime, true)
      frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [playing, end, follow, seek, stop])

  // -- tapping -------------------------------------------------------------------------------------

  const visible = useMemo(() => lines.map((l, li) => ({ l, li }))
    .filter(({ l }) => l.words.length && l.words[0].start < textEnd && l.words.at(-1)!.end > start), [lines, start, textEnd])
  const startTapping = () => {
    const li = chosen !== null && visible.some((x) => x.li === chosen) ? chosen : visible.find((x) => x.l.words[0].start >= start - 0.05)?.li ?? visible[0]?.li
    if (li === undefined) return
    setPast((p) => [...p.slice(-60), lines])
    setTap([li, 0])
    play(Math.max(start, lines[li].words[0].start - 2))
  }
  const hit = useCallback(() => {
    if (!tap || !audio.current) return
    setLines(tapWord(lines, tap[0], tap[1], audio.current.currentTime))
    setChosen(tap[0])
    const next = nextSpot(lines, tap)
    if (next && lines[next[0]].words[next[1]].start < textEnd) setTap(next)
    else stop()
  }, [tap, lines, textEnd, stop])
  useEffect(() => {
    if (!tap) return
    const key = (e: KeyboardEvent) => {
      if (e.code === 'Escape') stop()
      if (e.code !== 'Space') return
      e.preventDefault()
      if (!e.repeat) hit()
    }
    // a focused button must not be pressed by the same key
    const swallow = (e: KeyboardEvent) => { if (e.code === 'Space') e.preventDefault() }
    window.addEventListener('keydown', key, true)
    window.addEventListener('keyup', swallow, true)
    return () => { window.removeEventListener('keydown', key, true); window.removeEventListener('keyup', swallow, true) }
  }, [tap, hit, stop])

  // -- video -----------------------------------------------------------------------------------------

  const clampVideo = useCallback((s: number) => Math.round(Math.min(Math.max(s, 0), Math.max(0, total - 0.1)) * 1000) / 1000, [total])
  const beats = useMemo(() => data.beats.filter((b) => b >= start && b <= end).map((b) => b - start), [data.beats, start, end])
  const cuts = useMemo(() => (hasVideo ? jumps(data.cuts, videoStart, turn, length) : []), [hasVideo, data.cuts, videoStart, turn, length])

  const current = withLyrics ? visible.findLast(({ l }) => l.words[0].start <= time + 0.1) ?? visible[0] : undefined
  const shownLine = tap ? lines[tap[0]] : current?.l
  const line = chosen !== null ? lines[chosen] : undefined
  const frozen = locked || Boolean(tap)

  return (
    <div className="space-y-4">
      <audio ref={audio} src={fileUrl(v.id, 'audio.m4a')} preload="auto" onError={() => setBroken(true)} />
      <div className={cx('grid gap-4', hasVideo && 'sm:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]')}>
        {hasVideo && <video ref={picture} src={fileUrl(v.id, 'sync.mp4')} muted playsInline preload="auto" aria-label="The video at this moment of the song"
          className="aspect-video w-full rounded-md border border-line bg-black object-contain" onLoadedData={() => follow(time, playing)} />}
        <div className="flex min-w-0 flex-col justify-between gap-3">
          {withLyrics && <p className={cx('min-h-14 rounded-md bg-page px-4 py-3 font-mono text-lg wrap-anywhere', tap && 'ring-2 ring-accent')}>
            {shownLine ? shownLine.words.map((w, i) => (
              <span key={i} className={cx(tap ? (i < tap[1] ? 'text-ink' : i === tap[1] ? 'bg-accent text-page' : 'text-faint')
                : time >= w.start ? (time < w.end + 0.05 ? 'text-accent' : 'text-ink') : 'text-faint')}>{w.text}{' '}</span>
            )) : <span className="text-faint">No lyrics in this part.</span>}
          </p>}
          {tap ? (
            <div className="space-y-2">
              <button type="button" onPointerDown={(e) => { e.preventDefault(); hit() }}
                className="w-full rounded-md bg-accent px-4 py-5 font-semibold text-page active:brightness-90">Press space (or here) when you hear “{lines[tap[0]].words[tap[1]].text}”</button>
              <Button small className="w-full" onClick={stop}>Stop tapping</Button>
            </div>
          ) : (
            <div className="flex flex-wrap items-center gap-2">
              <Button look="main" disabled={!data.has_audio} onClick={() => (playing ? stop() : play())}>{playing ? 'Pause' : 'Play together'}</Button>
              <Button small onClick={() => seek(start)}>To the start</Button>
              <label className="flex items-center gap-2 text-sm text-soft">Speed
                <select className="field w-auto! py-1!" value={rate} onChange={(e) => setRate(Number(e.target.value))}>
                  <option value={1}>normal</option><option value={0.75}>¾</option><option value={0.5}>half</option></select></label>
              <span className="num ml-auto font-mono text-sm text-soft">{clockExact(time)}</span>
            </div>
          )}
        </div>
      </div>

      <Timeline zoom={zoom} start={start} length={length} time={time} playing={playing} onSeek={seek}>
        <Beats beats={beats} downbeats={data.downbeats} start={start} zoom={zoom} />
        <Singing vocals={data.vocals} hop={data.hop} start={start} length={length} zoom={zoom} />
        {withLyrics && <Lyrics lines={lines} visible={visible} chosen={chosen} start={start} zoom={zoom} locked={frozen}
          onChoose={(li) => setChosen(li)} onDraft={setLines} onDone={(before) => setPast((p) => [...p.slice(-60), before])} />}
        {hasVideo && <Shots jumps={cuts} length={length} zoom={zoom} videoStart={videoStart} locked={Boolean(tap)} onMove={(s) => onVideoStart(clampVideo(s))} />}
        {withLyrics && data.endcard > 0 && <div aria-hidden className="pointer-events-none absolute inset-y-0 right-0 border-l border-accent/60 bg-accent/10" style={{ width: data.endcard * zoom }} />}
      </Timeline>
      <label className="flex items-center gap-3 text-sm text-soft">Zoom
        <input type="range" className="w-40" min={20} max={240} value={zoom} onChange={(e) => setZoom(Number(e.target.value))} /></label>

      {withLyrics && <Row title="Lyrics" note="Drag a line or a single word, or tap the words in while the song plays. The curve shows where somebody sings.">
        {locked ? <p className="text-sm text-warn">Save or undo your changes in the tabs below first.</p> : <>
          <Button small disabled={Boolean(tap) || !visible.length} onClick={startTapping}>{line && visible.some((x) => x.li === chosen) ? 'Tap from this line on' : 'Tap the words'}</Button>
          <Nudge label={line ? 'Selected line' : 'All lyrics'} steps={[-0.5, -0.05, 0.05, 0.5]} disabled={frozen}
            onStep={(by) => edit(chosen !== null && line ? moveLine(lines, chosen, by) : shiftAll(lines, by))} />
          {line && <Button small look="quiet" onClick={() => setChosen(null)}>Select no line</Button>}
          <Button small look="quiet" disabled={!past.length || Boolean(tap)} onClick={() => { setLines(past.at(-1)!); setPast(past.slice(0, -1)) }}>Undo</Button>
        </>}
      </Row>}
      {withLyrics && !locked && <Row title="Speed" note="For sped-up or slowed songs, when the lyrics start right and then drift away. First move the first line of this part into place, then change the speed until the last one fits too. The first line, or the line you selected, stays where it is.">
        {([['1 % faster', 1 / 1.01], ['0.1 % faster', 1 / 1.001], ['0.1 % slower', 1.001], ['1 % slower', 1.01]] as const).map(([name, by]) => (
          <Button key={name} small disabled={frozen || !visible.length} onClick={() => edit(stretchAll(lines, by, (line ?? visible[0].l).words[0].start))}>{name}</Button>))}
        {v.no_ai && <Button small busy={listen.busy} disabled={dirty} title="A speech model on this computer times every word again. Takes about a minute."
          onClick={() => listen.run(async () => remember(await put<Video>(`/videos/${v.id}/listen`, {})))}>Listen to the singing instead</Button>}
        {listen.error && <Notice tone="bad">{listen.error}</Notice>}
      </Row>}
      {hasVideo && <Row title="Video" note={`It plays from ${clockExact(videoStart)} to ${clockExact(turn)} of ${clockExact(total)}.${videoStart + length > turn ? ' That is shorter than the clip, so it then plays backwards and forwards again.' : ''} Move the end to leave out a black or broken ending.`}>
        <Nudge label="Move the video" steps={[-1, -0.05, 0.05, 1]} onStep={(by) => onVideoStart(clampVideo(videoStart - by))} />
        <Button small disabled={!cuts.length || beats.length < 2} title={cuts.length ? undefined : 'The video has no cuts in this part'}
          onClick={() => onVideoStart(clampVideo(matchBeats(data.cuts, beats, videoStart, turn, length)))}>Match cuts to the beat</Button>
        <label className="flex min-w-48 flex-1 items-center gap-2 text-sm text-soft">Start at
          <input type="range" className="min-w-0 flex-1" min={0} max={Math.max(0, total - 1)} step={0.1} value={videoStart} onChange={(e) => { const s = clampVideo(Number(e.target.value)); onVideoStart(s); if (videoEnd && videoEnd < s + 0.5) onVideoEnd(0) }} /></label>
        <label className="flex min-w-48 flex-1 items-center gap-2 text-sm text-soft">End at
          <input type="range" className="min-w-0 flex-1" min={Math.min(total, videoStart + 0.5)} max={total} step={0.05} value={turn}
            onChange={(e) => { const s = Number(e.target.value); onVideoEnd(s >= total - 0.025 ? 0 : Math.round(s * 1000) / 1000) }} />
          <span className="num font-mono text-ink">{clockExact(turn)}</span></label>
      </Row>}
      {v.own_song && !data.has_video && <p className="text-sm text-soft">This video was prepared before the sync editor existed, so it cannot be shown here. The slider under the length still moves it.</p>}
      {broken && <Notice tone="warn">The song could not be played in this browser.</Notice>}
      {save.error && <Notice tone="bad">{save.error}</Notice>}
      {dirty && <div className="flex items-center gap-2 border-t border-line pt-4">
        <Button look="main" small busy={save.busy} disabled={Boolean(tap)} onClick={() => save.run(async () => {
          stop()
          await put(`/videos/${v.id}/words`, { lines: lines.filter((l) => l.words.length).map((l) => ({ words: l.words })) })
          await onSaved()
        })}>Save lyric timing</Button>
        <Button small disabled={save.busy || Boolean(tap)} onClick={() => { setLines(data.words.lines); setPast([]) }}>Undo all</Button>
        <span className="text-sm text-soft">Needed before you can render.</span>
      </div>}
    </div>
  )
}

const Row = ({ title, note, children }: { title: string; note: string; children: ReactNode }) => (
  <div className="border-t border-line pt-3">
    <p className="mb-2 text-sm"><span className="font-medium">{title}.</span> <span className="text-soft">{note}</span></p>
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2">{children}</div>
  </div>
)

const Nudge = ({ label, steps, onStep, disabled }: { label: string; steps: number[]; onStep: (by: number) => void; disabled?: boolean }) => (
  <span className="flex items-center gap-1 text-sm"><span className="mr-1 text-soft">{label}</span>
    {steps.map((s) => <Button key={s} small disabled={disabled} aria-label={`${label}: ${Math.abs(s)} seconds ${s < 0 ? 'earlier' : 'later'}`} onClick={() => onStep(s)}>{signed(s)}</Button>)}
    <span className="text-faint">s</span></span>
)

// -- timeline -----------------------------------------------------------------------------------------

function Timeline({ zoom, start, length, time, playing, onSeek, children }: {
  zoom: number; start: number; length: number; time: number; playing: boolean; onSeek: (t: number) => void; children: ReactNode
}) {
  const box = useRef<HTMLDivElement>(null)
  const x = (time - start) * zoom
  useEffect(() => { // keep the playhead in sight
    const b = box.current
    if (playing && b && (x < b.scrollLeft || x > b.scrollLeft + b.clientWidth * 0.85)) b.scrollLeft = x - b.clientWidth * 0.2
  }, [x, playing])
  return (
    <div ref={box} className="overflow-x-auto rounded-md border border-line bg-page">
      <div className="relative select-none" style={{ width: length * zoom }}
        onPointerDown={(e) => { if (e.button === 0) onSeek(start + (e.clientX - e.currentTarget.getBoundingClientRect().left) / zoom) }}>
        {children}
        <div aria-hidden className="pointer-events-none absolute inset-y-0 z-20 w-px bg-ink" style={{ left: x }} />
      </div>
    </div>
  )
}

/** Dragging along the timeline. Reports seconds moved since the start; a press without movement is a click. */
function useDrag(zoom: number, on: { start?: () => void; move: (by: number) => void; end?: (moved: boolean) => void }, locked: boolean) {
  const from = useRef<number | null>(null)
  const moved = useRef(false)
  return {
    onPointerDown: (e: PointerEvent) => {
      if (e.button !== 0) return
      e.stopPropagation()
      from.current = e.clientX
      moved.current = false
      e.currentTarget.setPointerCapture(e.pointerId)
      on.start?.()
    },
    onPointerMove: (e: PointerEvent) => {
      if (from.current === null || locked) return
      if (!moved.current && Math.abs(e.clientX - from.current) < 3) return
      moved.current = true
      on.move((e.clientX - from.current) / zoom)
    },
    onPointerUp: () => { if (from.current !== null) on.end?.(moved.current); from.current = null },
    onPointerCancel: () => { if (from.current !== null) on.end?.(moved.current); from.current = null },
  }
}

const Beats = memo(function Beats({ beats, downbeats, start, zoom }: { beats: number[]; downbeats: number[]; start: number; zoom: number }) {
  const strong = new Set(downbeats.map((d) => (d - start).toFixed(2)))
  return (
    <div aria-hidden className="relative h-4 border-b border-line">
      {beats.map((b) => <span key={b} className={cx('absolute bottom-0 w-px', strong.has(b.toFixed(2)) ? 'h-4 bg-soft' : 'h-2 bg-faint/60')} style={{ left: b * zoom }} />)}
    </div>
  )
})

const Singing = memo(function Singing({ vocals, hop, start, length, zoom }: { vocals: number[]; hop: number; start: number; length: number; zoom: number }) {
  const part = vocals.slice(Math.floor(start / hop), Math.ceil((start + length) / hop))
  const shape = part.map((y, i) => `L${(i * hop * zoom).toFixed(1)} ${(40 - y * 38).toFixed(1)}`).join('')
  return <svg aria-hidden className="block h-10 w-full" width={length * zoom} height={40}><path d={`M0 40${shape}L${length * zoom} 40Z`} className="fill-faint/60" /></svg>
})

const Lyrics = memo(function Lyrics({ lines, visible, chosen, start, zoom, locked, onChoose, onDraft, onDone }: {
  lines: Line[]; visible: { l: Line; li: number }[]; chosen: number | null; start: number; zoom: number; locked: boolean
  onChoose: (li: number) => void; onDraft: (l: Line[]) => void; onDone: (before: Line[]) => void
}) {
  const before = useRef(lines)
  const common = {
    zoom, start, locked,
    onStart: (li: number) => { before.current = lines; onChoose(li) },
    onEnd: (moved: boolean) => { if (moved) onDone(before.current) },
  }
  return (
    <div className="relative h-[68px] border-t border-line">
      {visible.map(({ l, li }) => (
        <div key={li}>
          <Block {...common} li={li} from={l.words[0].start} to={l.words.at(-1)!.end} text={l.words.map((w) => w.text).join(' ')}
            className={cx('top-1 h-7 border', li === chosen ? 'border-accent bg-accent/25' : 'border-line bg-raised hover:border-faint')}
            onMove={(by) => onDraft(moveLine(before.current, li, by))} />
          {l.words.map((w, wi) => (
            <Block key={wi} {...common} li={li} from={w.start} to={w.end} text={w.text}
              className={cx('top-9 h-6 border-l-2 text-xs', w.low ? 'border-warn bg-warn/15' : 'border-good bg-good/15')}
              onMove={(by) => onDraft(moveWord(before.current, li, wi, before.current[li].words[wi].start + by))} />
          ))}
        </div>
      ))}
    </div>
  )
})

function Block({ li, from, to, text, className, zoom, start, locked, onStart, onMove, onEnd }: {
  li: number; from: number; to: number; text: string; className: string; zoom: number; start: number; locked: boolean
  onStart: (li: number) => void; onMove: (by: number) => void; onEnd: (moved: boolean) => void
}) {
  const drag = useDrag(zoom, { start: () => onStart(li), move: onMove, end: onEnd }, locked)
  return (
    <div {...drag} title={`${text} · ${clockExact(from)}`} style={{ left: (from - start) * zoom, width: Math.max(4, (to - from) * zoom - 1) }}
      className={cx('absolute flex touch-none items-center overflow-hidden rounded-sm px-1 text-sm whitespace-nowrap', locked ? 'cursor-default' : 'cursor-ew-resize', className)}>{text}</div>
  )
}

/** The shots of the video. Dragging moves the whole video under the song. */
function Shots({ jumps: cuts, length, zoom, videoStart, locked, onMove }: {
  jumps: number[]; length: number; zoom: number; videoStart: number; locked: boolean; onMove: (s: number) => void
}) {
  const origin = useRef(videoStart)
  const drag = useDrag(zoom, { start: () => { origin.current = videoStart }, move: (by) => onMove(origin.current - by) }, locked)
  const edges = [0, ...cuts, length]
  return (
    <div {...drag} title="Drag to move the video" className="relative h-9 cursor-grab touch-none border-t border-line active:cursor-grabbing">
      {edges.slice(1).map((to, i) => (
        <span key={i} className={cx('absolute inset-y-1 border-l-2 border-instagram', i % 2 ? 'bg-instagram/15' : 'bg-instagram/30')} style={{ left: edges[i] * zoom, width: (to - edges[i]) * zoom }} />
      ))}
      <span className="pointer-events-none sticky left-2 z-10 inline-block pt-2 text-xs text-ink">Video</span>
    </div>
  )
}
