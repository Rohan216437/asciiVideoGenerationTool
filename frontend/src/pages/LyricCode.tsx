import { useState } from 'react'
import { Link, useNavigate } from 'react-router'
import { get, upload, type StyleInfo, type Video } from '../api'
import { remember } from '../live'
import { Button, cx, Field, Loading, Meter, Notice, Panel, useAction, useLoad } from '../ui'
import { Option, Source } from './NewVideo'

/** The lyrics typed as code on a tilted 3D editor. Needs only a song, and no AI unless it is asked for. */
export default function LyricCode() {
  const go = useNavigate()
  const { data: looks, error: missingLooks } = useLoad(() => get<StyleInfo[]>('/styles?editor=true'), 0)
  const [look, setLook] = useState('editor-midnight')
  const [file, setFile] = useState<File | null>(null)
  const [url, setUrl] = useState('')
  const [title, setTitle] = useState('')
  const [artist, setArtist] = useState('')
  const [lyrics, setLyrics] = useState('')
  const [listen, setListen] = useState(false)
  const [sent, setSent] = useState(0)
  const { run, busy, error } = useAction()

  const submit = () => run(async () => {
    const form = new FormData()
    if (file) form.append('file', file)
    else form.append('url', url)
    for (const [k, v] of Object.entries({ editor: 'true', no_ai: String(!listen), style: look, title, artist, lyrics })) form.append(k, v)
    setSent(0)
    const v = await upload<Video>('/videos', form, setSent)
    remember(v)
    await go(`/videos/${v.id}`)
  })
  const missing = !file && !url.trim() ? 'Add the song.' : ''

  if (missingLooks) return <Notice tone="bad">{missingLooks}</Notice>
  if (!looks) return <Loading />
  return (
    <form className="mx-auto max-w-4xl space-y-5" onSubmit={(e) => { e.preventDefault(); void submit() }}>
      <div>
        <h1>Lyric code</h1>
        <p className="text-soft">The song is typed as code on a screen in space. Each word appears when it is sung, and the camera follows the cursor.</p>
      </div>

      <Panel title="1. The song">
        <Source file={file} url={url} onFile={setFile} onUrl={setUrl} accept="audio/*,video/*,.mkv,.flac,.opus" what="a song or video" types="mp3, m4a, wav, flac, or a video with the song in it"
          label="Or paste the link of the song's video" help="Only the sound is used. Only use songs you have the right to use." />
        <div className="mt-4 grid gap-4 sm:grid-cols-2">
          <Field label="Song title"><input className="field" value={title} onChange={(e) => setTitle(e.target.value)} /></Field>
          <Field label="Artist"><input className="field" value={artist} onChange={(e) => setArtist(e.target.value)} /></Field>
        </div>
        <p className="mt-2 text-sm text-soft">Both are used to find the lyrics, so check the spelling. Left empty, they come from the file name or the link.</p>
      </Panel>

      <Panel title="2. Colours" note="You can compare others in the next step.">
        <div role="radiogroup" aria-label="Colours" className="grid grid-cols-3 gap-3 sm:grid-cols-6">
          {looks.map((s) => (
            <label key={s.name} title={s.description} className={cx('cursor-pointer overflow-hidden rounded-md border-2 bg-page focus-within:outline-2', look === s.name ? 'border-accent' : 'border-line hover:border-faint')}>
              <img src={`/api/videos/editor/${s.name}.jpg`} alt="" className="aspect-[9/16] w-full object-cover" />
              <span className="flex items-center gap-2 px-2 py-2 text-sm"><input type="radio" name="look" checked={look === s.name} onChange={() => setLook(s.name)} />{s.label}</span>
            </label>
          ))}
        </div>
      </Panel>

      <Panel title="3. When each word appears">
        <div role="radiogroup" aria-label="Word timing" className="grid gap-3 sm:grid-cols-2">
          <Option name="timing" on={!listen} onPick={() => setListen(false)} title="Without AI">Fast. Each line starts at its time in the synced lyrics; the words in it are spread by their length, usually within half a second. You can move them by hand.</Option>
          <Option name="timing" on={listen} onPick={() => setListen(true)} title="Listen to the singing">Slower, more exact. A speech model on this computer finds each word. Also works when nobody has written down the lyrics.</Option>
        </div>
      </Panel>

      <Panel title="Lyrics (optional)" note={`Left empty, they are looked up on LRCLIB, a free lyrics database. ${listen ? 'If it has none, they are written down from the vocals.' : 'Without AI, a timed .lrc fits best; plain text only fits roughly.'}`}>
        <textarea className="field min-h-28 font-mono text-sm" value={lyrics} aria-label="Lyrics" onChange={(e) => setLyrics(e.target.value)} />
        <label className="mt-2 inline-block text-sm text-accent underline focus-within:outline-2">
          Load a .lrc or .txt file
          <input type="file" accept=".lrc,.txt,text/plain" className="sr-only"
            onChange={async (e) => { const f = e.target.files?.[0]; if (f) setLyrics(await f.text()); e.target.value = '' }} />
        </label>
      </Panel>

      {error && <Notice tone="bad">{error}</Notice>}
      {busy && file && <Meter value={sent} label="Upload" />}
      <div className="flex items-center gap-3">
        <Button type="submit" look="main" busy={busy} disabled={Boolean(missing)}>Prepare the song</Button>
        <Link to="/" className="text-soft hover:text-ink">Cancel</Link>
        {missing && <span className="text-sm text-soft">{missing}</span>}
      </div>
    </form>
  )
}
