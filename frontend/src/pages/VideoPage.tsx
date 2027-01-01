import { lazy, Suspense, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router'
import { del, get, patch, post, upload, type Video } from '../api'
import { lyricsSource } from '../format'
import { forget, remember, useLive } from '../live'
import { Button, Confirm, isBusy, Loading, Meter, Notice, Panel, StatusLabel, useAction, useLoad } from '../ui'
import ClipStep from '../video/ClipStep'
import Ready from '../video/Ready'

const Published = lazy(() => import('../video/Published')) // brings the chart library

export default function VideoPage() {
  const id = Number(useParams().id)
  const { videos, loaded } = useLive()
  const v = videos[id]
  if (!v) {
    return loaded ? <p>This video does not exist any more. <Link to="/" className="text-accent underline">Back to the videos</Link></p>
      : <Loading />
  }
  return (
    <div className="space-y-5">
      <Title key={id} v={v} />
      {v.status !== 'failed' && v.warnings.length > 0 && v.status !== 'published' && (
        <Notice tone="warn"><ul className="space-y-1">{v.warnings.map((w) => <li key={w}>{w}</li>)}</ul></Notice>
      )}
      {v.status === 'failed' && <Failed v={v} />}
      {isBusy(v.status) && <Working v={v} />}
      {v.status === 'awaiting_clip' && <ClipStep key={id} video={v} />}
      {v.status === 'ready' && <Ready v={v} />}
      {v.status === 'published' && <Suspense fallback={<Loading />}><Published v={v} /></Suspense>}
    </div>
  )
}

function Title({ v }: { v: Video }) {
  const go = useNavigate()
  const [edit, setEdit] = useState(false)
  const [title, setTitle] = useState('')
  const [artist, setArtist] = useState('')
  const [removing, setRemoving] = useState(false)
  const { run, busy, error } = useAction()
  return (
    <div>
      <div className="flex flex-wrap items-start justify-between gap-x-6 gap-y-3">
        {edit ? (
          <form className="flex flex-1 flex-wrap items-center gap-2" onSubmit={(e) => {
            e.preventDefault()
            void run(async () => { remember(await patch<Video>(`/videos/${v.id}`, { title, artist })); setEdit(false) })
          }}>
            <input autoFocus className="field sm:w-72!" aria-label="Song title" placeholder="Song title" value={title} onChange={(e) => setTitle(e.target.value)} />
            <input className="field sm:w-56!" aria-label="Artist" placeholder="Artist" value={artist} onChange={(e) => setArtist(e.target.value)} />
            <Button type="submit" look="main" busy={busy} disabled={!title.trim()}>Save</Button>
            <Button look="quiet" onClick={() => setEdit(false)}>Cancel</Button>
          </form>
        ) : (
          <div className="min-w-0">
            <h1 className="wrap-anywhere">{v.title || 'Untitled'}</h1>
            <p className="mt-1 flex flex-wrap items-center gap-x-4 gap-y-1 text-soft">
              {v.artist && <span>{v.artist}</span>}<StatusLabel status={v.status} />
              {v.lyrics_source && <span className="text-sm">Lyrics from {lyricsSource[v.lyrics_source] ?? v.lyrics_source}</span>}
            </p>
          </div>
        )}
        {!edit && <div className="flex gap-1">
          <Button small look="quiet" onClick={() => { setTitle(v.title); setArtist(v.artist); setEdit(true) }}>Edit title</Button>
          <Button small look="quiet" onClick={() => setRemoving(true)}>Delete</Button>
        </div>}
      </div>
      {error && <div className="mt-3"><Notice tone="bad">{error}</Notice></div>}
      <Confirm open={removing} onClose={() => setRemoving(false)} title={`Delete “${v.title || 'this video'}”?`} action="Delete" danger
        onConfirm={async () => { await del(`/videos/${v.id}`); await go('/'); forget(v.id) }}>
        <p>This removes the video, its work files and the numbers collected so far from this computer. Anything you uploaded to YouTube or Instagram stays there.</p>
      </Confirm>
    </div>
  )
}

const steps: Record<string, [string, string][]> = {
  prepare: [
    ['ingest', 'Get the video'], ['song', 'Get the song'], ['proxy', 'Prepare the video for syncing'], ['audio', 'Extract the audio'], ['separate', 'Separate vocals and drums'], ['lyrics', 'Find the lyrics'],
    ['align', 'Time every word'], ['analyze', 'Find beats and sections'], ['clip_pick', 'Pick the best parts'],
  ],
  render: [['codegen', 'Write the code panel'], ['render', 'Draw the frames'], ['finalize', 'Finish the file']],
}

function Working({ v }: { v: Video }) {
  const { run, busy, error } = useAction()
  const all = v.status === 'rendering' || steps.render.some(([k]) => k === v.stage) ? steps.render : steps.prepare
  const list = all.filter(([k]) => (v.only_song ? k !== 'ingest' && k !== 'proxy' : (k !== 'song' && k !== 'proxy') || v.own_song) && (k !== 'codegen' || v.lyrics_mode !== 'full_ascii'))
  const at = list.findIndex(([k]) => k === v.stage)
  return (
    <Panel className="max-w-2xl" title={v.status === 'rendering' ? 'Rendering' : 'Preparing the song'}
      note={v.status === 'queued' ? 'Waiting for its turn.' : 'You can leave this page; the work continues.'}
      actions={<Button small busy={busy} onClick={() => run(async () => remember(await post<Video>(`/videos/${v.id}/cancel`)))}>Stop</Button>}>
      <ol className="-mx-5 font-mono text-sm">
        {list.map(([key, name], i) => (
          <li key={key} aria-current={i === at ? 'step' : undefined} className={i === at ? 'bar px-5 py-3' : 'px-5 py-2'}>
            <div className={i === at ? 'flex justify-between gap-4' : i < at ? 'text-soft' : 'text-faint'}>
              <span><span aria-hidden className="inline-block w-6 text-good">{i < at ? '✓' : ''}</span>{v.no_ai && key === 'separate' ? 'Filter voice and drums' : name}</span>
              {i === at && <span className="num">{Math.round(v.progress * 100)} %</span>}
              {i < at && <span className="sr-only">, done</span>}
            </div>
            {i === at && <div className="mt-2 ml-6 space-y-1"><Meter value={v.progress} label={name} />{v.message && <p className="text-soft">{v.message}</p>}</div>}
          </li>
        ))}
      </ol>
      {error && <div className="mt-4"><Notice tone="bad">{error}</Notice></div>}
    </Panel>
  )
}

function Failed({ v }: { v: Video }) {
  const { run, busy, error } = useAction()
  // the clip step can be opened again once the analysis has been done
  const { data: clip } = useLoad(() => get(`/videos/${v.id}/clip`).then(() => true, () => false), v.status)
  return (
    <div className="max-w-2xl space-y-4">
      <Notice tone="bad">{v.error || 'This stopped before it was finished.'}</Notice>
      <div className="flex flex-wrap gap-2">
        <Button look="main" busy={busy} onClick={() => run(async () => remember(await post<Video>(`/videos/${v.id}/retry`)))}>Retry</Button>
        {clip && <Button disabled={busy} onClick={() => run(async () => remember(await post<Video>(`/videos/${v.id}/reopen`)))}>Change clip or style</Button>}
        {v.stage === 'song' && v.own_song ? <UploadInstead v={v} label="Upload the song as a file" song />
          : v.is_url && <UploadInstead v={v} label="Upload the file instead" />}
      </div>
      <p className="text-sm text-soft">Finished steps are kept, so a retry continues where it stopped.</p>
      {error && <Notice tone="bad">{error}</Notice>}
    </div>
  )
}

/** Hands over the source video (or the song) again: after a blocked download, or to re-render a finished upload. */
export function UploadInstead({ v, label, song }: { v: Video; label: string; song?: boolean }) {
  const { run, busy, error } = useAction()
  const [sent, setSent] = useState(0)
  return (
    <div>
      <label className="inline-flex cursor-pointer items-center gap-2 rounded-md border border-line bg-raised px-4 py-2 focus-within:outline-2 hover:border-faint">
        {busy ? `Copying, ${Math.round(sent * 100)} %` : label}
        <input type="file" accept={song || v.only_song ? 'audio/*,video/*,.mkv,.flac,.opus' : 'video/*,.mkv'} className="sr-only" disabled={busy} onChange={(e) => {
          const f = e.target.files?.[0]
          e.target.value = ''
          if (!f) return
          const form = new FormData()
          form.append('file', f)
          void run(async () => remember(await upload<Video>(`/videos/${v.id}/${song ? 'song' : 'source'}`, form, setSent)))
        }} />
      </label>
      {error && <div className="mt-2"><Notice tone="bad">{error}</Notice></div>}
    </div>
  )
}
