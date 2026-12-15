/** Choose the part of the song, the look and the code, then render. */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  del, fileUrl, get, post, put, type Choice, type ClipData, type LyricsMode, type StyleInfo, type Theme, type Video, type Words,
} from '../api'
import { clock, clockExact } from '../format'
import { remember, useLive } from '../live'
import { Button, cx, Loading, Notice, Panel, Spinner, useAction, useDebounced, useLoad } from '../ui'
import CodeEditor from './CodeEditor'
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
  const [tab, setTab] = useState<Tab>('lyrics')
  const [time, setTime] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [jobId, setJobId] = useState<number | null>(null)
  const [shown, setShown] = useState<{ file: string; key: string } | null>(null)
  const [unsaved, setUnsaved] = useState(false)
  const player = useRef<Player>(null)
  const { jobs } = useLive()
  const { data: presets } = useLoad(() => get<StyleInfo[]>('/styles'), 0)
  const render = useAction(), preview = useAction(), roll = useAction()

  const choice: Choice = useMemo(() => ({ ...range, ...pick, lyrics_mode: mode }), [range, pick, mode])
  const key = JSON.stringify(choice)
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
        </Panel>

        <Panel title="2. The look" actions={<>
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
            <label className="flex items-baseline gap-2">
              <input type="checkbox" checked={mode === 'in_code'} onChange={(e) => setMode(e.target.checked ? 'in_code' : 'code_only')} />
              Show the lyrics in the code
            </label>
            <p className="text-sm text-soft">Every roll varies colours and effects a little, so the same preset never looks identical.</p>
          </div>
          </div>
        </Panel>

        <section className="rounded-lg border border-line bg-panel">
          <div role="tablist" aria-label="Lyrics and code" className="flex overflow-x-auto border-b border-line">
            {([['lyrics', 'Lyrics in this part'], ['words', `Word timings${flagged ? ` (${flagged} to check)` : ''}`], ['code', 'Code panel'], ['replace', 'Replace lyrics']] as [Tab, string][]).map(([k, label]) => (
              <button key={k} role="tab" type="button" aria-selected={tab === k}
                onClick={() => { if (!unsaved || tab === k || confirm('Leave without saving your changes?')) { setUnsaved(false); setTab(k) } }}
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
            ) : <p className="text-soft">{data.words.lines.length ? 'Nobody sings in this part.' : 'No lyrics were found for this song. Paste them under “Replace lyrics”, or render it with code only.'}</p>)}
            {tab === 'words' && <WordsEditor video={v} words={data.words} from={range.start} to={textEnd} onDirty={setUnsaved}
              play={(a, b) => player.current?.play(a, b)} onSaved={async () => { setUnsaved(false); await reload() }} />}
            {tab === 'code' && <Code v={v} choice={choice} onDirty={setUnsaved} />}
            {tab === 'replace' && <Replace v={v} words={data.words} />}
          </div>
        </section>
      </div>

      <aside className="space-y-3 lg:sticky lg:top-18">
        <div className="relative mx-auto aspect-[9/16] max-w-[300px] overflow-hidden rounded-xl border border-line bg-page">
          {shown ? <video key={shown.file} src={fileUrl(v.id, shown.file)} className="size-full" controls autoPlay playsInline loop />
            : selected?.file ? <video key={selected.file} src={fileUrl(v.id, selected.file)} className="size-full" muted loop autoPlay={!still} playsInline />
              : <p className="grid size-full place-items-center p-6 text-center text-sm text-soft">A style preview appears here in a moment.</p>}
          {(drawing || outdated) && <p className="absolute inset-x-0 top-0 flex items-center justify-center gap-2 bg-page/85 py-2 text-sm">
            {drawing ? <><Spinner /> Drawing 5 seconds{job?.status === 'running' ? `, ${Math.round(job.progress * 100)} %` : ''}</> : 'Shows your earlier choice'}</p>}
        </div>
        {preview.error && <Notice tone="bad">{preview.error}</Notice>}
        {job?.status === 'failed' && <Notice tone="bad">{job.error}</Notice>}
        {render.error && <Notice tone="bad">{render.error}</Notice>}
        <Button className="w-full" busy={preview.busy || drawing} disabled={!pick.style} onClick={showPreview}>Preview 5 s</Button>
        <Button look="main" className="w-full" busy={render.busy} disabled={!pick.style || unsaved}
          onClick={() => render.run(async () => remember(await post<Video>(`/videos/${v.id}/approve`, choice)))}>Render video</Button>
        <p className="text-center text-sm text-soft">{unsaved ? 'Save or undo your changes below first.' : `${length.toFixed(0)} s, ${selected?.label ?? ''}`}</p>
      </aside>
    </div>
  )
}

function Code({ v, choice, onDirty }: { v: Video; choice: Choice; onDirty: (d: boolean) => void }) {
  const wanted = useDebounced(choice, 400)
  const [text, setText] = useState('')
  const [note, setNote] = useState('')
  const { data, error, reload } = useLoad(
    () => post<{ script: string; edited: boolean; theme: Theme }>(`/videos/${v.id}/script`, wanted), wanted)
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
