import { useEffect, useState, type DragEvent } from 'react'
import { Link, useNavigate } from 'react-router'
import { get, upload, type StyleInfo, type Video } from '../api'
import { bytes } from '../format'
import { remember } from '../live'
import { Button, cx, Field, Meter, Notice, Panel, useAction, useLoad } from '../ui'

export default function NewVideo() {
  const go = useNavigate()
  const { data: styles } = useLoad(() => get<StyleInfo[]>('/styles'), 0)
  const [file, setFile] = useState<File | null>(null)
  const [url, setUrl] = useState('')
  const [title, setTitle] = useState('')
  const [artist, setArtist] = useState('')
  const [lyrics, setLyrics] = useState('')
  const [style, setStyle] = useState('')
  const [over, setOver] = useState(false)
  const [sent, setSent] = useState(0)
  const { run, busy, error } = useAction()

  // a file dropped next to the box would make the browser leave the page
  useEffect(() => {
    const stop = (e: Event) => e.preventDefault()
    window.addEventListener('dragover', stop)
    window.addEventListener('drop', stop)
    return () => { window.removeEventListener('dragover', stop); window.removeEventListener('drop', stop) }
  }, [])

  const choose = (f?: File | null) => { if (f) { setFile(f); setUrl('') } }
  const drop = (e: DragEvent) => { e.preventDefault(); setOver(false); choose(e.dataTransfer.files[0]) }

  const submit = () => run(async () => {
    const form = new FormData()
    if (file) form.append('file', file)
    else form.append('url', url)
    for (const [k, v] of Object.entries({ title, artist, lyrics, style })) form.append(k, v)
    setSent(0)
    const v = await upload<Video>('/videos', form, setSent)
    remember(v)
    await go(`/videos/${v.id}`)
  })

  return (
    <form className="mx-auto max-w-3xl space-y-5" onSubmit={(e) => { e.preventDefault(); void submit() }}>
      <h1>New video</h1>
      <Panel title="Song video">
        <label onDragOver={(e) => { e.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)} onDrop={drop}
          className={cx('block rounded-md border border-dashed px-5 py-8 text-center transition-colors focus-within:border-accent',
            over ? 'border-accent bg-accent/10' : 'border-line hover:border-faint')}>
          <input type="file" accept="video/*,.mkv" className="sr-only" onChange={(e) => choose(e.target.files?.[0])} />
          {file
            ? <><span className="font-mono wrap-anywhere">{file.name}</span><span className="block text-sm text-soft">{bytes(file.size)} · click to choose another</span></>
            : <>Drop a video here, or <span className="text-accent underline">choose a file</span><span className="block text-sm text-soft">mp4, mov, mkv or webm</span></>}
        </label>
        <div className="mt-4">
          <Field label="Or paste a link" help="Downloaded with yt-dlp in up to 1080p. Only use songs you have the right to use.">
            <input className="field" type="url" value={url} placeholder="https://"
              onChange={(e) => { setUrl(e.target.value); if (e.target.value) setFile(null) }} />
          </Field>
        </div>
        <div className="mt-4 grid gap-4 sm:grid-cols-2">
          <Field label="Song title (optional)"><input className="field" value={title} onChange={(e) => setTitle(e.target.value)} /></Field>
          <Field label="Artist (optional)"><input className="field" value={artist} onChange={(e) => setArtist(e.target.value)} /></Field>
        </div>
        <p className="mt-2 text-sm text-soft">Title and artist are used to find the lyrics. Left empty, they come from the video.</p>
      </Panel>

      <Panel title="Lyrics (optional)" note="Paste plain text or a timed .lrc. Left empty, they are looked up on LRCLIB, then transcribed from the vocals.">
        <textarea className="field min-h-36 font-mono text-sm" value={lyrics} aria-label="Lyrics" onChange={(e) => setLyrics(e.target.value)} />
        <label className="mt-2 inline-block text-sm text-accent underline focus-within:outline-2">
          Load a .lrc or .txt file
          <input type="file" accept=".lrc,.txt,text/plain" className="sr-only"
            onChange={async (e) => { const f = e.target.files?.[0]; if (f) setLyrics(await f.text()); e.target.value = '' }} />
        </label>
      </Panel>

      <Panel title="Style">
        <select className="field sm:max-w-sm" aria-label="Style" value={style} onChange={(e) => setStyle(e.target.value)}>
          <option value="">Default from settings</option>
          <option value="auto">Auto: something not used recently</option>
          {styles?.map((s) => <option key={s.name} value={s.name}>{s.label}</option>)}
        </select>
        <p className="mt-2 text-sm text-soft">
          {styles?.find((s) => s.name === style)?.description ?? 'You can still compare three styles and change your mind in the next step.'}
        </p>
      </Panel>

      {error && <Notice tone="bad">{error}</Notice>}
      {busy && file && <div className="space-y-1"><Meter value={sent} label="Upload" /><p className="num text-sm text-soft">Copying the file, {Math.round(sent * 100)} %</p></div>}
      <div className="flex items-center gap-3">
        <Button type="submit" look="main" busy={busy} disabled={!file && !url.trim()}>Analyse the song</Button>
        <Link to="/" className="text-soft hover:text-ink">Cancel</Link>
      </div>
    </form>
  )
}
