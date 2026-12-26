import { useEffect, useState, type DragEvent, type ReactNode } from 'react'
import { Link, useNavigate } from 'react-router'
import { get, upload, type LyricsMode, type StyleInfo, type Video } from '../api'
import { bytes } from '../format'
import { remember } from '../live'
import ObjectFields from '../video/ObjectFields'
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
  const [drawn, setDrawn] = useState(false)
  const [object, setObject] = useState('')
  const [image, setImage] = useState<File | null>(null)
  const [caption, setCaption] = useState('')
  const [other, setSeparate] = useState(false)
  const separate = other && !drawn // a generated object leaves only one sound
  const [songFile, setSongFile] = useState<File | null>(null)
  const [songUrl, setSongUrl] = useState('')
  const [mode, setMode] = useState<LyricsMode | null>(null)
  const [sent, setSent] = useState(0)
  const { run, busy, error } = useAction()

  // a file dropped next to the box would make the browser leave the page
  useEffect(() => {
    const stop = (e: Event) => e.preventDefault()
    window.addEventListener('dragover', stop)
    window.addEventListener('drop', stop)
    return () => { window.removeEventListener('dragover', stop); window.removeEventListener('drop', stop) }
  }, [])

  const submit = () => run(async () => {
    const form = new FormData()
    if (file) form.append('file', file)
    else form.append('url', url)
    if (separate && songFile) form.append('song_file', songFile)
    else if (separate) form.append('song_url', songUrl)
    if (drawn) {
      form.append('object_text', object)
      form.append('object_caption', caption)
      if (image) form.append('object_image', image)
    }
    for (const [k, v] of Object.entries({ title, artist, lyrics, style, lyrics_mode: mode! })) form.append(k, v)
    setSent(0)
    const v = await upload<Video>('/videos', form, setSent)
    remember(v)
    await go(`/videos/${v.id}`)
  })

  const missing = drawn && !object.trim() && !image ? 'Say what to draw first.'
    : !file && !url.trim() ? (drawn ? 'Add the song.' : 'Add a video first.')
    : separate && !songFile && !songUrl.trim() ? 'Add the song, or use the sound of the video.'
      : !mode ? 'Choose how the video should look.' : ''

  return (
    <form className="mx-auto max-w-3xl space-y-5" onSubmit={(e) => { e.preventDefault(); void submit() }}>
      <h1>New video</h1>
      <Panel title="1. The picture">
        <div role="radiogroup" aria-label="What the ASCII part shows" className="mb-4 grid gap-3 sm:grid-cols-2">
          <Option name="picture" on={!drawn} onPick={() => setDrawn(false)} title="A video">Your video, redrawn in letters.</Option>
          <Option name="picture" on={drawn} onPick={() => setDrawn(true)} title="A generated object">Something like a Christmas tree, built step by step while the song plays.</Option>
        </div>
        {drawn ? <ObjectFields text={object} caption={caption} image={image} onText={setObject} onCaption={setCaption} onImage={setImage} /> : <Source file={file} url={url} onFile={setFile} onUrl={setUrl} accept="video/*,.mkv" what="a video" types="mp4, mov, mkv or webm"
          label="Or paste a video link" help="Downloaded with yt-dlp in up to 1080p. Only use videos you have the right to use." />}
      </Panel>

      <Panel title="2. The song">
        {drawn ? <Source file={file} url={url} onFile={setFile} onUrl={setUrl} accept="audio/*,video/*,.mkv,.flac,.opus" what="a song or video" types="mp3, m4a, wav, flac, or a video with the song in it"
          label="Or paste the link of the song's video" help="Only the sound and the lyrics are used. Only use songs you have the right to use." />
        : <div role="radiogroup" aria-label="Where the song comes from" className="grid gap-3 sm:grid-cols-2">
          <Option name="song" on={!separate} onPick={() => setSeparate(false)} title="The sound of the video">Keep the song that is already in it.</Option>
          <Option name="song" on={separate} onPick={() => setSeparate(true)} title="A different song">Take the picture from the video and the song and lyrics from somewhere else.</Option>
        </div>}
        {separate && <div className="mt-4">
          <Source file={songFile} url={songUrl} onFile={setSongFile} onUrl={setSongUrl} accept="audio/*,video/*,.mkv,.flac,.opus" what="a song" types="mp3, m4a, wav, flac, or a video with the song in it"
            label="Or paste a song link" help="Only the sound is used. If the video is shorter than the clip, it starts over." />
        </div>}
        <div className="mt-4 grid gap-4 sm:grid-cols-2">
          <Field label="Song title (optional)"><input className="field" value={title} onChange={(e) => setTitle(e.target.value)} /></Field>
          <Field label="Artist (optional)"><input className="field" value={artist} onChange={(e) => setArtist(e.target.value)} /></Field>
        </div>
        <p className="mt-2 text-sm text-soft">Title and artist are used to find the lyrics. Left empty, they come from {separate || drawn ? 'the song' : 'the video'}.</p>
      </Panel>

      <Panel title="3. How should it look?">
        <div role="radiogroup" aria-label="Layout" className="grid gap-3 sm:grid-cols-2">
          <Option name="layout" on={mode === 'in_code'} onPick={() => setMode('in_code')} title="Lyrics as code" picture={<Sketch code />}>
            The picture on top. Below it a code editor, where the lyrics light up word by word.</Option>
          <Option name="layout" on={mode === 'full_ascii'} onPick={() => setMode('full_ascii')} title="Full-screen ASCII" picture={<Sketch />}>
            The picture fills the whole screen. No code and no lyrics.</Option>
        </div>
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
          <option value="">{drawn ? 'Starlight, made for objects' : 'Default from settings'}</option>
          <option value="auto">Auto: something not used recently</option>
          {styles?.map((s) => <option key={s.name} value={s.name}>{s.label}</option>)}
        </select>
        <p className="mt-2 text-sm text-soft">
          {styles?.find((s) => s.name === style)?.description ?? 'You can still compare three styles and change your mind in the next step.'}
        </p>
      </Panel>

      {error && <Notice tone="bad">{error}</Notice>}
      {busy && (file || (separate && songFile)) && <div className="space-y-1"><Meter value={sent} label="Upload" /><p className="num text-sm text-soft">Copying, {Math.round(sent * 100)} %</p></div>}
      <div className="flex items-center gap-3">
        <Button type="submit" look="main" busy={busy} disabled={Boolean(missing)}>Analyse the song</Button>
        <Link to="/" className="text-soft hover:text-ink">Cancel</Link>
        {missing && <span className="text-sm text-soft">{missing}</span>}
      </div>
    </form>
  )
}

/** A file or a link, whichever was given last. */
export function Source({ file, url, onFile, onUrl, accept, what, types, label, help }: {
  file: File | null; url: string; onFile: (f: File | null) => void; onUrl: (u: string) => void
  accept: string; what: string; types: string; label: string; help: string
}) {
  const [over, setOver] = useState(false)
  const choose = (f?: File | null) => { if (f) { onFile(f); onUrl('') } }
  const drop = (e: DragEvent) => { e.preventDefault(); setOver(false); choose(e.dataTransfer.files[0]) }
  return (
    <>
      <label onDragOver={(e) => { e.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)} onDrop={drop}
        className={cx('block rounded-md border border-dashed px-5 py-6 text-center transition-colors focus-within:border-accent',
          over ? 'border-accent bg-accent/10' : 'border-line hover:border-faint')}>
        <input type="file" accept={accept} className="sr-only" onChange={(e) => choose(e.target.files?.[0])} />
        {file
          ? <><span className="font-mono wrap-anywhere">{file.name}</span><span className="block text-sm text-soft">{bytes(file.size)} · click to choose another</span></>
          : <>Drop {what} here, or <span className="text-accent underline">choose a file</span><span className="block text-sm text-soft">{types}</span></>}
      </label>
      <div className="mt-4">
        <Field label={label} help={help}>
          <input className="field" type="url" value={url} placeholder="https://"
            onChange={(e) => { onUrl(e.target.value); if (e.target.value) onFile(null) }} />
        </Field>
      </div>
    </>
  )
}

export function Option({ name, on, onPick, title, picture, children }:
  { name: string; on: boolean; onPick: () => void; title: string; picture?: ReactNode; children: ReactNode }) {
  return (
    <label className={cx('flex cursor-pointer items-start gap-3 rounded-md border px-4 py-3 focus-within:outline-2',
      on ? 'border-accent bg-accent/10' : 'border-line hover:border-faint')}>
      <input type="radio" name={name} className="mt-1.5" checked={on} onChange={onPick} />
      <span className="min-w-0 flex-1"><span className="block font-medium">{title}</span><span className="block text-sm text-soft">{children}</span></span>
      {picture}
    </label>
  )
}

/** A tiny phone screen: all picture, or picture above code. */
const Sketch = ({ code }: { code?: boolean }) => (
  <span aria-hidden className="flex h-20 w-[45px] shrink-0 flex-col overflow-hidden rounded border border-line bg-page font-mono text-[7px] leading-[7px] text-accent">
    <span className={cx('overflow-hidden break-all', code ? 'h-1/2' : 'h-full')}>{'\\\\\\|//=\\\\||/-='.repeat(code ? 4 : 8)}</span>
    {code && <span className="flex flex-1 flex-col justify-center gap-1 border-t border-line px-1">
      <span className="h-0.5 w-5 bg-faint" /><span className="h-0.5 w-7 bg-accent" /><span className="h-0.5 w-4 bg-faint" /><span className="h-0.5 w-6 bg-faint" /></span>}
  </span>
)
