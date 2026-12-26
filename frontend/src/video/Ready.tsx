import { useState } from 'react'
import { fileUrl, get, post, type Settings, type Video } from '../api'
import { bytes, clock } from '../format'
import { remember } from '../live'
import { UploadInstead } from '../pages/VideoPage'
import { Button, buttonClass, Confirm, copyText, Field, Notice, Panel, useAction, useLoad } from '../ui'

export default function Ready({ v }: { v: Video }) {
  const { data: settings } = useLoad(() => get<Settings>('/settings'), 0)
  const { data: caption } = useLoad(() => get<{ caption: string }>(`/videos/${v.id}/caption`), `${v.title}${v.artist}`)
  const [youtube, setYoutube] = useState(v.youtube_url)
  const [instagram, setInstagram] = useState(v.instagram_url)
  const [asking, setAsking] = useState(false)
  const [copied, setCopied] = useState(false)
  const copy = useAction(), again = useAction()
  const both = settings?.lifecycle.require_both_links !== false
  const enough = both ? youtube.trim() && instagram.trim() : youtube.trim() || instagram.trim()

  return (
    <div className="grid items-start gap-6 md:grid-cols-[300px_minmax(0,1fr)]">
      <video key={v.rendered_at} src={`${fileUrl(v.id, 'video.mp4')}?${v.rendered_at}`} poster={`${fileUrl(v.id, 'cover.jpg')}?${v.rendered_at}`}
        controls playsInline className="mx-auto aspect-[9/16] w-full max-w-[300px] rounded-xl border border-line bg-page" />
      <div className="min-w-0 space-y-5">
        <Panel title="1. Upload it yourself" note={`${v.output}, ${bytes(v.size)}`}>
          <div className="flex flex-wrap gap-2">
            <a className={buttonClass('main')} href={`${fileUrl(v.id, 'video.mp4')}?download=true`} download>Download video</a>
            <Button onClick={() => copy.run(async () => { await copyText(caption!.caption); setCopied(true); setTimeout(() => setCopied(false), 2000) })} disabled={!caption}>
              {copied ? 'Copied' : 'Copy caption'}</Button>
            <a className={buttonClass('quiet')} href={fileUrl(v.id, 'cover.jpg')} download="cover.jpg">Cover image</a>
          </div>
          {caption && <p className="mt-3 rounded-md bg-page px-3 py-2 text-sm whitespace-pre-line text-soft">{caption.caption}</p>}
          {copy.error && <div className="mt-3"><Notice tone="bad">{copy.error}</Notice></div>}
        </Panel>

        <Panel title="2. Paste the links" note={both ? 'Once both links are in, the file on this computer can go.' : 'One link is enough.'}>
          <form className="space-y-4" onSubmit={(e) => { e.preventDefault(); setAsking(true) }}>
            <Field label="YouTube link"><input className="field" type="url" placeholder="https://youtube.com/shorts/…" value={youtube} onChange={(e) => setYoutube(e.target.value)} /></Field>
            <Field label="Instagram link"><input className="field" type="url" placeholder="https://www.instagram.com/reel/…" value={instagram} onChange={(e) => setInstagram(e.target.value)} /></Field>
            <Button type="submit" look="main" disabled={!enough}>Mark as published</Button>
          </form>
        </Panel>

        <Panel title="Not happy with it?">
          <p className="mb-3 text-sm text-soft">
            Used {clock(v.clip_start ?? 0)} to {clock(v.clip_end ?? 0)} with {v.style}. Word timings are kept.{' '}
            {v.has_object ? 'The song is kept until you publish.' : v.is_url ? 'The source video is downloaded again for another render.' : 'The source video was deleted after the render, so another render needs the original file once more.'}
          </p>
          {v.is_url || v.has_object ? <Button busy={again.busy} onClick={() => again.run(async () => remember(await post<Video>(`/videos/${v.id}/reopen`)))}>Change clip, style or username position</Button>
            : <UploadInstead v={v} label="Choose the original file to change clip, style or username position" />}
          {again.error && <div className="mt-3"><Notice tone="bad">{again.error}</Notice></div>}
        </Panel>
      </div>
      <Confirm open={asking} onClose={() => setAsking(false)} title="Mark as published and delete the local file?" action="Publish and delete file"
        onConfirm={async () => remember(await post<Video>(`/videos/${v.id}/publish`, { youtube_url: youtube, instagram_url: instagram }))}>
        <p><span className="font-mono text-sm text-ink wrap-anywhere">{v.output}</span> ({bytes(v.size)}) is removed from this computer. Make sure both uploads play correctly first. This cannot be undone.</p>
      </Confirm>
    </div>
  )
}
