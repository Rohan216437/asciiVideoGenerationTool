import { useEffect, useRef, useState } from 'react'
import { get, post, put, type Insights, type Platform, type Video } from '../api'
import { clock, count, date, dateTime, percent, seconds } from '../format'
import { remember } from '../live'
import { Button, buttonClass, cx, Field, Loading, Notice, Panel, useAction, useLoad } from '../ui'
import { DailyChart, RetentionChart, ViewsChart } from './charts'

const minutes = (n: number) => seconds(n * 60), ms = (n: number) => seconds(n / 1000)
/** Labels in display order. Anything the platforms add later still shows up under its own name. */
const cards: Record<Platform, [string, string, (n: number) => string][]> = {
  youtube: [
    ['views', 'Views', count], ['likes', 'Likes', count], ['comments', 'Comments', count], ['shares', 'Shares', count],
    ['subscribersGained', 'New subscribers', count], ['averageViewPercentage', 'Average watched', percent],
    ['averageViewDuration', 'Average watch time', seconds], ['estimatedMinutesWatched', 'Total watch time', minutes],
  ],
  instagram: [
    ['views', 'Views', count], ['reach', 'Accounts reached', count], ['likes', 'Likes', count], ['comments', 'Comments', count],
    ['shares', 'Shares', count], ['saved', 'Saves', count], ['total_interactions', 'Interactions', count],
    ['avg_watch_percentage', 'Average watched', percent], ['ig_reels_avg_watch_time', 'Average watch time', ms],
    ['ig_reels_video_view_total_time', 'Total watch time', ms], ['reels_skip_rate', 'Skipped early', percent],
  ],
}
const hidden = new Set(['analytics_views', 'analytics_likes'])
const names = { youtube: 'YouTube', instagram: 'Instagram' }

export default function Published({ v }: { v: Video }) {
  const { data, error, reload } = useLoad(() => get<Insights>(`/videos/${v.id}/insights`), v.insights_at)
  const { data: full } = useLoad(() => get<Video>(`/videos/${v.id}`), v.id)
  const refresh = useAction()
  const [problems, setProblems] = useState<string[]>([])
  const length = (v.clip_end ?? 0) - (v.clip_start ?? 0)
  const effects = Object.keys((full?.style_params?.effects as object | undefined) ?? {})
  const platforms = (['youtube', 'instagram'] as const).filter((p) => (p === 'youtube' ? v.youtube_id : v.instagram_code))

  return (
    <div className="grid items-start gap-6 lg:grid-cols-[340px_minmax(0,1fr)]">
      <div className="space-y-5">
        {v.youtube_id && <iframe title={`${v.title} on YouTube`} src={`https://www.youtube.com/embed/${v.youtube_id}`} loading="lazy"
          referrerPolicy="strict-origin-when-cross-origin" allow="encrypted-media; picture-in-picture; fullscreen"
          className="aspect-[9/16] w-full rounded-xl border border-line bg-page" />}
        {v.instagram_url && <InstagramPost url={v.instagram_url} />}
        <Panel title="How it was made">
          <dl className="grid grid-cols-[auto_1fr] gap-x-5 gap-y-1.5">
            {[['Style', `${v.style} (seed ${v.style_seed})`], ['Part', `${clock(v.clip_start ?? 0)} to ${clock(v.clip_end ?? 0)}, ${Math.round(length)} s`],
              ['Why', v.clip_reason], ['Effects', effects.join(', ') || 'none'], ['Lyrics', v.editor ? 'typed in the 3D editor' : { in_code: 'in the code', code_only: 'code only', full_ascii: 'none, full-screen picture' }[v.lyrics_mode]],
              ['Rendered', date(v.rendered_at)], ['Published', date(v.published_at)]].map(([k, x]) => (
              <div key={k} className="contents"><dt className="text-soft">{k}</dt><dd className="wrap-anywhere">{x}</dd></div>))}
          </dl>
        </Panel>
        <Links v={v} />
      </div>

      <div className="min-w-0 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <p className="text-soft">{v.insights_at ? `Numbers from ${dateTime(v.insights_at)}` : 'No numbers yet. They are collected every three hours once the platform is connected.'}</p>
          <Button small busy={refresh.busy} onClick={() => refresh.run(async () => {
            setProblems((await post<{ problems: string[] }>(`/videos/${v.id}/refresh`)).problems)
            await reload()
          })}>Refresh now</Button>
        </div>
        {[...new Set([refresh.error, error, ...(problems.length ? problems : [v.insights_error])])].filter(Boolean).map((p) => <Notice key={p} tone="warn">{p}</Notice>)}
        {!data && !error && <Loading what="Loading the numbers" />}
        {data && platforms.map((p) => {
          const m = data.metrics[p]
          if (!m) return null
          const known = new Set(cards[p].map((c) => c[0]))
          const extra = Object.keys(m).filter((k) => !known.has(k) && !hidden.has(k)).map((k): [string, string, (n: number) => string] => [k, k.replaceAll('_', ' '), count])
          return (
            <section key={p}>
              <h2 className="mb-2 flex items-center gap-2"><span aria-hidden className={cx('size-2 rounded-full', p === 'youtube' ? 'bg-youtube' : 'bg-instagram')} />{names[p]}</h2>
              <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-lg border border-line bg-panel sm:grid-cols-3 xl:grid-cols-4">
                {[...cards[p], ...extra].filter(([k]) => m[k] !== undefined).map(([k, label, f]) => (
                  <div key={k} className="px-4 py-3 shadow-[0_0_0_1px_var(--color-line)]"><dt className="text-sm text-soft">{label}</dt><dd className="text-xl font-semibold">{f(m[k])}</dd></div>
                ))}
              </dl>
            </section>
          )
        })}
        {data && <Panel title="Views over time"><ViewsChart history={data.history} /></Panel>}
        {data?.series.youtube_retention && <Panel title="Who is still watching" note="YouTube retention over the length of the video"><RetentionChart points={data.series.youtube_retention} length={length} /></Panel>}
        {data?.series.youtube_daily && data.series.youtube_daily.length > 1 && <Panel title="YouTube views per day"><DailyChart days={data.series.youtube_daily} /></Panel>}
      </div>
    </div>
  )
}

function Links({ v }: { v: Video }) {
  const [open, setOpen] = useState(false)
  const [links, setLinks] = useState({ youtube_url: v.youtube_url, instagram_url: v.instagram_url })
  const { run, busy, error } = useAction()
  if (!open) return <Button small look="quiet" onClick={() => { setLinks({ youtube_url: v.youtube_url, instagram_url: v.instagram_url }); setOpen(true) }}>Change links</Button>
  return (
    <Panel title="Links">
      <form className="space-y-3" onSubmit={(e) => { e.preventDefault(); void run(async () => { remember(await put<Video>(`/videos/${v.id}/links`, links)); setOpen(false) }) }}>
        <Field label="YouTube"><input className="field" value={links.youtube_url} onChange={(e) => setLinks({ ...links, youtube_url: e.target.value })} /></Field>
        <Field label="Instagram"><input className="field" value={links.instagram_url} onChange={(e) => setLinks({ ...links, instagram_url: e.target.value })} /></Field>
        {error && <Notice tone="bad">{error}</Notice>}
        <div className="flex gap-2"><Button type="submit" small look="main" busy={busy}>Save links</Button><Button small onClick={() => setOpen(false)}>Cancel</Button></div>
      </form>
    </Panel>
  )
}

declare global { interface Window { instgrm?: { Embeds: { process: () => void } } } }

/** Instagram's own embed. It can be refused (private account, blocked script), so a plain button is always there. */
function InstagramPost({ url }: { url: string }) {
  const box = useRef<HTMLDivElement>(null)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    const el = box.current!
    setFailed(false)
    const quote = document.createElement('blockquote')
    quote.className = 'instagram-media'
    quote.dataset.instgrmPermalink = url
    quote.dataset.instgrmVersion = '14'
    quote.style.cssText = 'width:100%;margin:0;min-width:0'
    el.replaceChildren(quote)
    if (window.instgrm) window.instgrm.Embeds.process()
    else {
      const s = document.createElement('script')
      s.src = 'https://www.instagram.com/embed.js'
      s.async = true
      s.onerror = () => setFailed(true)
      document.body.append(s)
    }
    const t = setTimeout(() => { if (!el.querySelector('iframe')) setFailed(true) }, 8000)
    return () => { clearTimeout(t); el.replaceChildren() }
  }, [url])
  return (
    <div>
      {/* filled by embed.js, so React must not manage what is inside */}
      <div ref={box} className={cx('overflow-hidden rounded-xl', failed && 'hidden')} />
      {failed && <p className="mb-2 text-sm text-soft">Instagram did not load its player here.</p>}
      <a className={cx(buttonClass(failed ? 'main' : 'quiet', !failed), failed && 'w-full')} href={url} target="_blank" rel="noreferrer">Open on Instagram</a>
    </div>
  )
}
