/** Choose the part of the song, the look and the code, then render. */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  del, fileUrl, get, post, put, type Choice, type Crop, type ClipData, type LyricsMode, type Places, type StyleInfo, type Theme, type Video, type Words,
} from '../api'
import { clock, clockExact } from '../format'
import { remember, useLive } from '../live'
import { Button, cx, Loading, Notice, Panel, Spinner, useAction, useDebounced, useLoad } from '../ui'
import CodeEditor from './CodeEditor'
import CropFrame from './CropFrame'
import ObjectFields from './ObjectFields'
import SyncEditor from './SyncEditor'
import { videoTime } from './sync'
import { candidateColors, Waveform, type Player, type Range } from './Waveform'
import WordsEditor from './WordsEditor'

const still = matchMedia('(prefers-reduced-motion: reduce)').matches

export default function ClipStep({ video: v }: { video: Video }) {
  const { data, error, reload } = useLoad(() => get<ClipData>(`/videos/${v.id}/clip`), v.id)
  if (error) return <Notice tone="bad">{error}</Notice>
  if (!data) return <Loading what="Loading the song" />
  return <Editor v={v} data={data} reload={reload} />
}

type Tab = 'lyrics' | 'words' | 'code' | 'replace'

function Editor({ v, data, reload }: { v: Video; data: ClipData; reload: () => Promise<void> }) {
  const [range, setRange] = useState<Range>({ start: v.clip_start ?? 0, end: v.clip_end ?? data.min_length })
  const [pick, setPick] = useState({ style: v.suggestions[0]?.style ?? '', seed: v.suggestions[0]?.seed ?? 0 })
  const [mode, setMode] = useState<LyricsMode>(v.lyrics_mode)
  const [videoStart, setVideoStart] = useState(v.video_start)
  const [videoEnd, setVideoEnd] = useState(v.video_end)
  const [crop, setCrop] = useState<Crop | null>(v.crop)
  const [places, setPlaces] = useState<Places>(() => { const { note: _, ...rest } = v.places ?? {}; return rest })
  const [note, setNote] = useState(v.note) // drawn by the page like the username, so not part of `choice`
  const [noteAt, setNoteAt] = useState<[number, number] | null>(v.places?.note ?? null)
  const place = (name: keyof Places) => (to: [number, number] | null) =>
    setPlaces(({ [name]: _, ...rest }) => (to ? { ...rest, [name]: to } : rest))
  const [moved, setMoved] = useState<[number, number] | null>(v.tag_x !== null && v.tag_y !== null ? [v.tag_x, v.tag_y] : null)
  const [tab, setTab] = useState<Tab>('lyrics')
  const [time, setTime] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [jobId, setJobId] = useState<number | null>(null)
  const [shown, setShown] = useState<{ file: string; key: string } | null>(null)
  const [tabDirty, setUnsaved] = useState(false)
  const [syncDirty, setSyncDirty] = useState(false)
  const unsaved = tabDirty || syncDirty
  const player = useRef<Player>(null)
  const { jobs } = useLive()
  const { data: presets } = useLoad(() => get<StyleInfo[]>(`/styles?editor=${v.editor}`), 0)
  const render = useAction(), preview = useAction(), roll = useAction()

  const choice: Choice = useMemo(() => ({ ...range, ...pick, lyrics_mode: mode, video_start: videoStart, video_end: videoEnd, crop, places }), [range, pick, mode, videoStart, videoEnd, crop, places])
  const key = JSON.stringify([choice, v.object_text, v.object_image, v.object_caption, v.real_code, v.fly_in]) // without the username: the page draws that on top, so moving it keeps the preview
  const tag = moved ?? data.tag.default[mode]
  const accent = presets?.find((p) => p.name === pick.style)?.palettes[0].accent
  const slow = useDebounced(range, 250)
  const { data: about } = useLoad(
    () => get<{ reason: string; clip_type: string }>(`/videos/${v.id}/describe?start=${slow.start}&end=${slow.end}`), slow)

  // a new roll may have replaced the style that was selected
  useEffect(() => {
    if (v.suggestions.length && !v.suggestions.some((s) => s.style === pick.style && s.seed === pick.seed)) {
      setPick({ style: v.suggestions[0].style, seed: v.suggestions[0].seed })
    }
  }, [v.suggestions, pick])

  const job = jobId ? jobs[jobId] : undefined
  const jobKey = useRef('')
  useEffect(() => {
    if (job?.status === 'done' && job.result.file) { setShown({ file: job.result.file, key: jobKey.current }); setJobId(null) }
  }, [job])
  const drawing = Boolean(jobId) && (!job || job.status === 'queued' || job.status === 'running')

  const { min_length: min, max_length: max, duration } = data
  const length = range.end - range.start
  const setStart = (s: number) => {
    const start = Math.min(Math.max(0, s), duration - length)
    setRange({ start, end: start + length })
  }
  const setLength = (n: number) => {
    const len = Math.min(Math.max(min, n), max)
    const start = Math.min(range.start, duration - len)
    setRange({ start, end: start + len })
  }
  const textEnd = range.end - data.endcard
  const lines = data.words.lines.filter((l) => l.words.length && l.words[0].start < textEnd && l.words.at(-1)!.end > range.start)
  const snap = () => { // a moment before the first line that starts inside, like the automatic picker
    const first = data.words.lines.find((l) => l.words.length && l.words[0].start >= range.start - 0.05)
    if (first) setStart(first.words[0].start - 0.3)
  }
  const showPreview = () => preview.run(async () => {
    jobKey.current = key
    const r = await post<{ file: string | null; job: number | null }>(`/videos/${v.id}/preview`, choice)
    if (r.file) setShown({ file: r.file, key })
    else setJobId(r.job)
  })
  const reroll = (style?: string) => roll.run(async () => {
    const next = await post<Video>(`/videos/${v.id}/suggestions`, { style: style ?? null })
    remember(next)
    setPick({ style: next.suggestions[0].style, seed: next.suggestions[0].seed })
  })
  const selected = v.suggestions.find((s) => s.style === pick.style && s.seed === pick.seed)
  const outdated = shown && shown.key !== key
  const flagged = data.words.lines.reduce((n, l) => n + l.words.filter((w) => w.low && w.start < textEnd && w.end > range.start).length, 0)

  return (
    <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,1fr)_300px]">
      <div className="min-w-0 space-y-5">
        <Panel title="1. The part of the song" note={about ? `This part: ${about.reason}.` : ' '}
          actions={<Button small disabled={!data.has_audio} onClick={() => (playing ? player.current?.pause() : player.current?.play(range.start, range.end))}>
            {playing ? 'Pause' : 'Play selection'}</Button>}>
          <Waveform ref={player} data={data} audio={fileUrl(v.id, 'audio.m4a')} range={range} onChange={setRange}
            onPick={(i) => setRange({ start: data.candidates[i].start, end: data.candidates[i].end })} onTime={setTime} onPlaying={setPlaying} />
          <div className="mt-3 grid gap-2 sm:grid-cols-3">
            {data.candidates.map((c, i) => {
              const on = Math.abs(c.start - range.start) < 0.05 && Math.abs(c.end - range.end) < 0.05
              return (
                <button key={i} type="button" aria-pressed={on} onClick={() => setRange({ start: c.start, end: c.end })}
                  className={cx('rounded-md border px-3 py-2 text-left', on ? 'border-accent bg-accent/10' : 'border-line hover:border-faint')}>
                  <span className="num flex items-center gap-2 font-mono text-sm">
                    <span aria-hidden className="size-2.5 rounded-sm" style={{ background: candidateColors[i] }} />
                    {clock(c.start)} to {clock(c.end)}<span className="ml-auto text-soft">{Math.round(c.end - c.start)} s</span>
                  </span>
                  <span className="mt-0.5 block text-sm text-soft">{c.reason}</span>
                </button>
              )
            })}
          </div>
          <div className="mt-4 flex flex-wrap items-end gap-x-6 gap-y-3">
            <div>
              <span className="mb-1 block text-sm text-soft">Start</span>
              <div className="flex items-center gap-1">
                <Button small aria-label="Start 0.1 s earlier" onClick={() => setStart(range.start - 0.1)}>−</Button>
                <span className="num w-18 text-center font-mono">{clockExact(range.start)}</span>
                <Button small aria-label="Start 0.1 s later" onClick={() => setStart(range.start + 0.1)}>+</Button>
                <Button small look="quiet" onClick={snap}>Snap to next line</Button>
              </div>
            </div>
            <label className="min-w-52 flex-1">
              <span className="mb-1 flex justify-between text-sm text-soft"><span>Length</span><span className="num font-mono text-ink">{length.toFixed(1)} s</span></span>
              <input type="range" className="w-full" min={min} max={max} step={0.5} value={length} disabled={min >= max} onChange={(e) => setLength(Number(e.target.value))} />
            </label>
          </div>
          {v.own_song && !data.has_video && <label className="mt-4 block border-t border-line pt-4">
            <span className="mb-1 flex justify-between text-sm text-soft"><span>The picture starts at this point of the video</span><span className="num font-mono text-ink">{clockExact(videoStart)}</span></span>
            <input type="range" className="w-full" min={0} max={Math.max(0, Math.floor(data.video_duration - 1))} step={0.5} value={videoStart} onChange={(e) => setVideoStart(Number(e.target.value))} />
            <span className="block text-sm text-soft">{data.video_duration < videoStart + length ? 'The video ends before the clip does, so it then plays backwards and forwards again.' : 'Use “Preview 5 s” to check it.'}</span>
          </label>}
          {!v.own_song && !v.only_song && <div className="mt-4 space-y-2 border-t border-line pt-4">
            {/* an end point means a chosen part of the picture; none means the picture follows its own sound */}
            <label className="flex items-center gap-2 text-sm">
              <input type="checkbox" checked={videoEnd > 0} onChange={(e) => {
                const s = Math.min(range.start, Math.max(0, data.video_duration - 1))
                setVideoStart(e.target.checked ? s : 0)
                setVideoEnd(e.target.checked ? Math.round(Math.min(data.video_duration, s + length) * 10) / 10 : 0)
              }} />
              Show another part of the video than the one that goes with this sound</label>
            {videoEnd > 0 && <>
              {([['Picture from', videoStart, 0, Math.max(0, videoEnd - 0.5), setVideoStart], ['Picture to', videoEnd, Math.min(data.video_duration, videoStart + 0.5), data.video_duration, setVideoEnd]] as const).map(([name, value, lo, hi, set]) => (
                <label key={name} className="flex items-center gap-3 text-sm text-soft"><span className="w-24">{name}</span>
                  <input type="range" className="min-w-0 flex-1" min={lo} max={hi} step={0.1} value={value} onChange={(e) => set(Number(e.target.value))} />
                  <span className="num w-16 text-right font-mono text-ink">{clockExact(value)}</span></label>
              ))}
              <span className="block text-sm text-soft">The sound stays the part chosen above, so lips will not match.{videoEnd - videoStart < length ? ' This part is shorter than the clip, so it plays backwards and forwards again.' : ''} Use “Preview 5 s” to check it.</span>
            </>}
          </div>}
        </Panel>

        {data.has_video && !v.only_song && (
          <Panel title="The part of the picture" note="Drag the frame over the part of the video you want, for example to leave out lyrics that are written in it. Use the slider below the video to look through the clip.">
            <CropFrame src={fileUrl(v.id, 'sync.mp4')} aspect={data.panel[mode]} crop={crop} usual={data.crop} length={length}
              at={(t) => (v.own_song || videoEnd > 0 ? videoTime(t, videoStart, videoEnd || data.video_duration) : range.start + t)} onChange={setCrop} />
          </Panel>
        )}

        {(v.own_song || ((mode === 'in_code' || v.editor) && data.words.lines.length > 0)) && (
          <Panel title={v.own_song ? '2. Match song, lyrics and video' : '2. Match song and lyrics'} note="Play it, and move what is early or late until it fits.">
            <SyncEditor video={v} data={data} range={range} withLyrics={mode === 'in_code' || v.editor} locked={tabDirty} otherPlaying={playing}
              videoStart={videoStart} onVideoStart={setVideoStart} videoEnd={videoEnd} onVideoEnd={setVideoEnd} onPlay={() => player.current?.pause()} onDirty={setSyncDirty} onSaved={reload} />
          </Panel>
        )}

        <Panel title="3. The look" actions={!v.word_art && <>
          <select className="field w-auto! py-1! text-sm" aria-label="Choose a preset" value="" disabled={roll.busy} onChange={(e) => e.target.value && void reroll(e.target.value)}>
            <option value="">Choose a preset…</option>{presets?.map((p) => <option key={p.name} value={p.name}>{p.label}</option>)}
          </select>
          <Button small busy={roll.busy} onClick={() => reroll()}>Roll three new ones</Button></>}>
          {roll.error && <div className="mb-3"><Notice tone="bad">{roll.error}</Notice></div>}
          <div className="flex flex-wrap gap-5 xl:flex-nowrap">
          <div className="grid w-full max-w-[540px] shrink-0 grid-cols-3 gap-3" role="group" aria-label="Suggested styles">
            {v.suggestions.map((s) => {
              const on = s === selected
              return (
                <button key={s.style + s.seed} type="button" aria-pressed={on} onClick={() => setPick({ style: s.style, seed: s.seed })}
                  className={cx('overflow-hidden rounded-md border-2 bg-page text-left', on ? 'border-accent' : 'border-line hover:border-faint')}>
                  <span className="grid aspect-[9/16] w-full place-items-center">
                    {s.file ? <video src={fileUrl(v.id, s.file)} className="size-full object-cover" muted loop playsInline autoPlay={!still} />
                      : <span className="flex items-center gap-2 text-sm text-soft"><Spinner /><span className="max-sm:sr-only">Drawing</span></span>}
                  </span>
                  <span className="block truncate border-t border-line px-3 py-2 font-medium">{s.label}</span>
                </button>
              )
            })}
          </div>
          <div className="min-w-0 space-y-3">
            {selected && <div><p className="font-medium">{selected.label}</p><p className="text-sm text-soft">{presets?.find((p) => p.name === pick.style)?.description}</p></div>}
            {v.word_art ? <p className="text-sm text-soft">Word art always fills the screen, with the line being sung below the object.</p>
              : v.editor ? <p className="text-sm text-soft">The code is written from the lyrics by fixed rules. Each roll arranges it differently and marks the sung word with a filled or an outlined box.</p> : <label className="block">
              <span className="mb-1 block text-sm text-soft">Layout</span>
              <select className="field" value={mode} disabled={unsaved} onChange={(e) => { setMode(e.target.value as LyricsMode); if (tab === 'code') setTab('lyrics') }}>
                <option value="in_code">Lyrics as code</option>
                <option value="full_ascii">Full-screen ASCII</option>
                <option value="code_only">Code without lyrics</option>
              </select>
            </label>}
            {!v.editor && <Switch v={v} locked={unsaved} on={v.fly_in} path="fly-in" body={(on) => ({ on })} title="Letters fly in at the start"
              note="Every character starts large and flies into its place, so watchers see the video is made of characters." />}
            {!v.word_art && mode !== 'full_ascii' && <Switch v={v} locked={unsaved} on={v.real_code} path="code" body={(real) => ({ real })}
              title="Show the app's real code" note="The source of the functions that drew this video, with the lyrics as comments. Off: a script written for the song." />}
            {mode !== v.lyrics_mode && <p className="text-sm text-soft">The small style previews still show the earlier layout. “Preview 5 s” shows the new one.</p>}
            <p className="text-sm text-soft">Every roll varies colours and effects a little, so the same preset never looks identical.</p>
          </div>
          </div>
        </Panel>

        <section className="rounded-lg border border-line bg-panel">
          <div role="tablist" aria-label="Lyrics and code" className="flex overflow-x-auto border-b border-line">
            {([['lyrics', 'Lyrics in this part'], ['words', `Word timings${flagged ? ` (${flagged} to check)` : ''}`], ['code', 'Code panel'], ['replace', 'Replace lyrics']] as [Tab, string][]).filter(([k]) => k !== 'code' || mode !== 'full_ascii').map(([k, label]) => (
              <button key={k} role="tab" type="button" aria-selected={tab === k}
                onClick={() => { if (!tabDirty || tab === k || confirm('Leave without saving your changes?')) { setUnsaved(false); setTab(k) } }}
                className={cx('border-b-2 px-4 py-3 whitespace-nowrap', tab === k ? 'border-accent' : 'border-transparent text-soft hover:text-ink')}>{label}</button>
            ))}
          </div>
          <div role="tabpanel" className="p-5">
            {tab === 'lyrics' && (lines.length ? (
              <ol className="space-y-1.5">
                {lines.map((l, i) => {
                  const cut = l.words[0].start < range.start || l.words.at(-1)!.end > textEnd
                  return (
                    <li key={i} className="flex gap-4">
                      <button type="button" className="num shrink-0 font-mono text-sm text-faint hover:text-accent" aria-label={`Play from ${l.text}`}
                        onClick={() => player.current?.play(l.words[0].start, range.end)}>{clock(l.words[0].start)}</button>
                      <span>{l.words.map((w, j) => (
                        <span key={j} className={cx(w.start < range.start || w.start >= textEnd ? 'text-faint line-through' : playing && time >= w.start ? 'text-accent' : '')}>{w.text} </span>
                      ))}{cut && <span className="text-sm text-warn">cut off</span>}</span>
                    </li>
                  )
                })}
              </ol>
            ) : <p className="text-soft">{data.words.lines.length ? 'Nobody sings in this part.' : 'No lyrics were found for this song. Paste them under “Replace lyrics”, or render it ' + (v.editor ? 'with an empty editor.' : 'with code only.')}</p>)}
            {syncDirty && (tab === 'words' || tab === 'replace') && <Notice tone="warn">Save or undo the lyric timing in “Match song” above first.</Notice>}
            {tab === 'words' && !syncDirty && <WordsEditor video={v} words={data.words} from={range.start} to={textEnd} onDirty={setUnsaved}
              play={(a, b) => player.current?.play(a, b)} onSaved={async () => { setUnsaved(false); await reload() }} />}
            {tab === 'code' && <Code v={v} choice={choice} onDirty={setUnsaved} />}
            {tab === 'replace' && !syncDirty && <Replace v={v} words={data.words} />}
          </div>
        </section>
      </div>

      <aside className="space-y-3 lg:sticky lg:top-18">
        <div className="@container relative mx-auto aspect-[9/16] max-w-[300px] overflow-hidden rounded-xl border border-line bg-page">
          {shown ? <video key={shown.file} src={fileUrl(v.id, shown.file)} className="size-full" controls autoPlay playsInline loop />
            : selected?.file ? <video key={selected.file} src={fileUrl(v.id, selected.file)} className="size-full" muted loop autoPlay={!still} playsInline />
              : <p className="grid size-full place-items-center p-6 text-center text-sm text-soft">A style preview appears here in a moment.</p>}
          {tag && (shown || selected?.file) && <Tag text={data.tag.text} size={data.tag.size} pad={data.tag.pad} line={data.tag.line} at={tag} color={accent} />}
          {note.trim() && (shown || selected?.file) && <Tag text={note} size={data.note.size} pad={data.tag.pad} line={data.tag.line} at={noteAt ?? data.note.default} color={accent} bold />}
          {(drawing || outdated) && <p className="absolute inset-x-0 top-0 flex items-center justify-center gap-2 bg-page/85 py-2 text-sm">
            {drawing ? <><Spinner /> Drawing 5 seconds{job?.status === 'running' ? `, ${Math.round(job.progress * 100)} %` : ''}</> : 'Shows your earlier choice'}</p>}
        </div>
        <label className="mx-auto block max-w-[300px] rounded-lg border border-line bg-panel px-4 py-3">
          <span className="font-medium">Your text on the video</span>
          <textarea className="field mt-1 min-h-16" maxLength={300} value={note} onChange={(e) => setNote(e.target.value)}
            placeholder="For example: made with code. Leave empty for none." />
          <span className="block text-sm text-soft">Shown the whole time. A new line in the box is a new line on the video.</span>
        </label>
        {note.trim() && <Place title="Your text" at={noteAt ?? data.note.default} moved={Boolean(noteAt)} onMove={setNoteAt} />}
        <Place title="Username" at={tag ?? [0, 0]} moved={Boolean(moved)} onMove={setMoved} />
        {!v.editor && data.places.hud[mode] && <Place title="Song name, beat and letters" at={places.hud ?? data.places.hud[mode]!} moved={Boolean(places.hud)}
          onMove={place('hud')} note="Use “Preview 5 s” to see it." />}
        {mode === 'full_ascii' && !v.editor && <Place title="Lyrics" at={places.subtitles ?? data.places.subtitles} moved={Boolean(places.subtitles)}
          onMove={place('subtitles')} note="Use “Preview 5 s” to see it. Left, middle or right lines up each line that way." />}
        {v.has_object && <ObjectPanel v={v} />}
        {preview.error && <Notice tone="bad">{preview.error}</Notice>}
        {job?.status === 'failed' && <Notice tone="bad">{job.error}</Notice>}
        {render.error && <Notice tone="bad">{render.error}</Notice>}
        <Button className="w-full" busy={preview.busy || drawing} disabled={!pick.style} onClick={showPreview}>Preview 5 s</Button>
        <Button look="main" className="w-full" busy={render.busy} disabled={!pick.style || unsaved}
          onClick={() => render.run(async () => remember(await post<Video>(`/videos/${v.id}/approve`, { ...choice, tag_x: moved?.[0] ?? null, tag_y: moved?.[1] ?? null, note, places: noteAt ? { ...places, note: noteAt } : places })))}>Render video</Button>
        <p className="text-center text-sm text-soft">{unsaved ? 'Save or undo your lyric or code changes first.' : `${length.toFixed(0)} s, ${selected?.label ?? ''}`}</p>
      </aside>
    </div>
  )
}

/** X and Y sliders for something on the picture, as shares of the free room (0..1). */
function Place({ title, at, moved, onMove, note }: {
  title: string; at: [number, number]; moved: boolean; onMove: (to: [number, number] | null) => void; note?: string
}) {
  return (
    <fieldset className="mx-auto max-w-[300px] space-y-2 rounded-lg border border-line bg-panel px-4 py-3">
      <legend className="sr-only">Position of {title.toLowerCase()}</legend>
      <div className="flex min-h-7 items-center justify-between gap-2"><span className="font-medium">{title} position</span>
        {moved && <Button small look="quiet" onClick={() => onMove(null)}>Reset</Button>}</div>
      {(['X', 'Y'] as const).map((axis, i) => (
        <label key={axis} className="flex items-center gap-3 text-sm">
          <span className="w-3 font-mono text-soft">{axis}</span>
          <input type="range" className="min-w-0 flex-1" min={0} max={100} step={0.5} value={at[i] * 100}
            aria-label={`${title}, ${i ? 'top to bottom' : 'left to right'}`}
            onChange={(e) => { const to = Number(e.target.value) / 100; onMove(i ? [at[0], to] : [to, at[1]]) }} />
          <span className="num w-10 text-right font-mono">{Math.round(at[i] * 100)}%</span>
        </label>
      ))}
      {moved && note && <p className="text-sm text-soft">{note}</p>}
    </fieldset>
  )
}

/** The username or the user's own text where the render will put it. `at` and the shrinking of long lines use the
 * same arithmetic as HandleTag in hud.py; sizes are shares of the video's width. */
function Tag({ text, size, pad, line, at: [x, y], color, bold }: {
  text: string; size: number; pad: number; line: number; at: [number, number]; color?: string; bold?: boolean
}) {
  const cqw = (share: number) => `${share * 100}cqw`
  const lines = text.trim().split('\n').map((l) => l.trim())
  const longest = Math.max(...lines.map((l) => l.length))
  const fit = Math.min(size, (1 - 2 * pad) / (0.6 * Math.max(1, longest))) // JetBrains Mono letters are 0.6 em wide
  return (
    <div aria-hidden className="pointer-events-none absolute" style={{ inset: cqw(pad) }}>
      <span className={cx('absolute text-center font-mono whitespace-pre', bold && 'font-bold')} style={{
        left: `${x * 100}%`, top: `${y * 100}%`, transform: `translate(${-x * 100}%, ${-y * 100}%)`, color: color ?? 'white',
        fontSize: cqw(fit), lineHeight: line, background: 'rgb(0 0 0 / .6)', boxShadow: `0 0 ${cqw(fit)} ${cqw(fit / 2)} rgb(0 0 0 / .6)`,
      }}>{lines.join('\n')}</span>
    </div>
  )
}

function Code({ v, choice, onDirty }: { v: Video; choice: Choice; onDirty: (d: boolean) => void }) {
  const wanted = useDebounced(choice, 400)
  const [text, setText] = useState('')
  const [note, setNote] = useState('')
  const { data, error, reload } = useLoad(
    () => post<{ script: string; edited: boolean; theme: Theme }>(`/videos/${v.id}/script`, wanted), `${JSON.stringify(wanted)} ${v.real_code}`)
  const { run, busy, error: failed } = useAction()
  const changed = Boolean(data) && text !== data!.script
  useEffect(() => { if (data) { setText(data.script); setNote('') } }, [data])
  useEffect(() => { onDirty(changed) }, [changed, onDirty])
  if (error) return <Notice tone="bad">{error}</Notice>
  if (!data) return <Loading what="Writing the code" />
  return (
    <div className="space-y-3">
      <p className="text-sm text-soft">This is what the bottom half shows. It is never run, so anything goes. Keep each lyric line as a comment, or it cannot light up. Choose the part and the look first: changing those writes new code.</p>
      <CodeEditor value={text} onChange={setText} theme={data.theme} />
      {failed && <Notice tone="bad">{failed}</Notice>}
      {note && <Notice>{note}</Notice>}
      <div className="flex flex-wrap gap-2">
        <Button look="main" small busy={busy} disabled={!changed} onClick={() => run(async () => {
          const r = await put<{ note: string }>(`/videos/${v.id}/script`, { script: text })
          await reload()
          setNote(r.note || 'Saved.')
        })}>Save code</Button>
        <Button small disabled={!changed} onClick={() => setText(data.script)}>Undo changes</Button>
        {data.edited && <Button small look="quiet" disabled={busy} onClick={() => run(async () => { await del(`/videos/${v.id}/script`); await reload() })}>Write it new</Button>}
      </div>
    </div>
  )
}

function Replace({ v, words }: { v: Video; words: Words }) {
  const [text, setText] = useState(() => words.lines.map((l) => l.text).join('\n'))
  const { run, busy, error } = useAction()
  const send = useCallback((lyrics: string) => run(async () => remember(await put<Video>(`/videos/${v.id}/lyrics`, { lyrics }))), [run, v.id])
  return (
    <div className="space-y-3">
      <p className="text-sm text-soft">Correct or replace the text of the whole song, one line per row. Timed .lrc text works too. The words are then timed again, which takes a minute or so and replaces timings you edited by hand.</p>
      <textarea className="field min-h-72 font-mono text-sm" aria-label="Lyrics of the whole song" value={text} onChange={(e) => setText(e.target.value)} />
      {error && <Notice tone="bad">{error}</Notice>}
      <div className="flex flex-wrap gap-2">
        <Button small look="main" busy={busy} disabled={!text.trim()} onClick={() => send(text)}>Time these lyrics</Button>
        <Button small look="quiet" disabled={busy} onClick={() => send('')}>Search for lyrics again</Button>
      </div>
    </div>
  )
}

/** A setting of the video that is saved at once and makes the style previews again. */
function Switch({ v, locked, on, path, body, title, note }: {
  v: Video; locked: boolean; on: boolean; path: string; body: (on: boolean) => object; title: string; note: string
}) {
  const { run, busy, error } = useAction()
  return (
    <div>
      <label className="flex items-start gap-2">
        <input type="checkbox" className="mt-1" checked={on} disabled={busy || locked}
          onChange={(e) => run(async () => remember(await put<Video>(`/videos/${v.id}/${path}`, body(e.target.checked))))} />
        <span><span className="block">{title}</span>
          <span className="block text-sm text-soft">{note}</span></span>
      </label>
      {error && <div className="mt-2"><Notice tone="bad">{error}</Notice></div>}
    </div>
  )
}

/** Draw something else, without analysing the song again. */
function ObjectPanel({ v }: { v: Video }) {
  const [text, setText] = useState(v.object_text)
  const [caption, setCaption] = useState(v.object_caption)
  const { run, busy, error } = useAction()
  const changed = text.trim() !== v.object_text || caption.trim() !== v.object_caption
  return (
    <Panel title="The object" note="Previews build it faster than the video does, so that you see all of it.">
      {v.object_image && <p className="mb-3 text-sm text-soft">Your {v.object_image.endsWith('.glb') ? '3D model' : 'image'} is used. Type a word to draw that instead.</p>}
      <ObjectFields text={text} caption={caption} onText={setText} onCaption={v.word_art ? undefined : setCaption} />
      <Button small className="mt-4" busy={busy} disabled={!changed || (!text.trim() && !v.object_image)}
        onClick={() => run(async () => remember(await put<Video>(`/videos/${v.id}/object`, { text, caption })))}>Draw this</Button>
      {error && <div className="mt-3"><Notice tone="bad">{error}</Notice></div>}
    </Panel>
  )
}
