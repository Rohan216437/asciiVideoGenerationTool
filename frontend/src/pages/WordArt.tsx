import { useState } from 'react'
import { Link, useNavigate } from 'react-router'
import { upload, type Video, type WordArt as Kind } from '../api'
import { remember } from '../live'
import ObjectFields from '../video/ObjectFields'
import { Button, Field, Meter, Notice, Panel, useAction } from '../ui'
import { Option, Source } from './NewVideo'

/** A generated object written with words, for example a flower of “I love you” in 84 languages. */
export default function WordArt() {
  const go = useNavigate()
  const [object, setObject] = useState('flower')
  const [image, setImage] = useState<File | null>(null)
  const [kind, setKind] = useState<Kind>('love')
  const [own, setOwn] = useState('')
  const [file, setFile] = useState<File | null>(null)
  const [url, setUrl] = useState('')
  const [title, setTitle] = useState('')
  const [artist, setArtist] = useState('')
  const [lyrics, setLyrics] = useState('')
  const [sent, setSent] = useState(0)
  const { run, busy, error } = useAction()

  const submit = () => run(async () => {
    const form = new FormData()
    if (file) form.append('file', file)
    else form.append('url', url)
    if (image) form.append('object_image', image)
    for (const [k, v] of Object.entries({ object_text: object, word_art: kind, word_art_text: own, title, artist, lyrics })) form.append(k, v)
    setSent(0)
    const v = await upload<Video>('/videos', form, setSent)
    remember(v)
    await go(`/videos/${v.id}`)
  })

  const missing = !object.trim() && !image ? 'Say what to draw first.'
    : kind === 'own' && !own.trim() ? 'Write your words first.'
      : !file && !url.trim() ? 'Add the song.' : ''

  return (
    <form className="mx-auto max-w-3xl space-y-5" onSubmit={(e) => { e.preventDefault(); void submit() }}>
      <div>
        <h1>Word art</h1>
        <p className="text-soft">An object built while the song plays, written with words instead of letters. It fills the screen, and the line being sung is written below it.</p>
      </div>

      <Panel title="1. The object">
        <ObjectFields text={object} image={image} caption="" onText={setObject} onImage={setImage} />
      </Panel>

      <Panel title="2. Written with">
        <div role="radiogroup" aria-label="The words" className="grid gap-3 sm:grid-cols-3">
          <Option name="words" on={kind === 'love'} onPick={() => setKind('love')} title="I love you">In 84 languages.</Option>
          <Option name="words" on={kind === 'lyrics'} onPick={() => setKind('lyrics')} title="The lyrics">Short pieces of the lines in the chosen part of the song.</Option>
          <Option name="words" on={kind === 'own'} onPick={() => setKind('own')} title="Your words">Anything you write below.</Option>
        </div>
        {kind === 'own' && <div className="mt-4">
          <Field label="Your words" help="One phrase per line. Short phrases read best.">
            <textarea className="field min-h-28" value={own} maxLength={20000} onChange={(e) => setOwn(e.target.value)} placeholder={'forever\nyou and me'} />
          </Field>
        </div>}
      </Panel>

      <Panel title="3. The song">
        <Source file={file} url={url} onFile={setFile} onUrl={setUrl} accept="audio/*,video/*,.mkv,.flac,.opus" what="a song or video" types="mp3, m4a, wav, flac, or a video with the song in it"
          label="Or paste the link of the song's video" help="Only the sound and the lyrics are used. Only use songs you have the right to use." />
        <div className="mt-4 grid gap-4 sm:grid-cols-2">
          <Field label="Song title (optional)"><input className="field" value={title} onChange={(e) => setTitle(e.target.value)} /></Field>
          <Field label="Artist (optional)"><input className="field" value={artist} onChange={(e) => setArtist(e.target.value)} /></Field>
        </div>
      </Panel>

      <Panel title="Lyrics (optional)" note="Paste plain text or a timed .lrc. Left empty, they are looked up on LRCLIB, then transcribed from the vocals.">
        <textarea className="field min-h-28 font-mono text-sm" value={lyrics} aria-label="Lyrics" onChange={(e) => setLyrics(e.target.value)} />
      </Panel>

      {error && <Notice tone="bad">{error}</Notice>}
      {busy && file && <div className="space-y-1"><Meter value={sent} label="Upload" /><p className="num text-sm text-soft">Copying, {Math.round(sent * 100)} %</p></div>}
      <div className="flex items-center gap-3">
        <Button type="submit" look="main" busy={busy} disabled={Boolean(missing)}>Analyse the song</Button>
        <Link to="/" className="text-soft hover:text-ink">Cancel</Link>
        {missing && <span className="text-sm text-soft">{missing}</span>}
      </div>
    </form>
  )
}
