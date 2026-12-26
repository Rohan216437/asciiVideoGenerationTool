import { useMemo, useState, type ReactNode } from 'react'
import { Link } from 'react-router'
import {
  fileUrl, get, post, put, type Leaderboard, type Metrics, type Rank, type Status, type Summary, type UploadMatch, type Video,
} from '../api'
import { count, date, dateTime, exact, percent, statusText } from '../format'
import { remember, useLive } from '../live'
import { Button, buttonClass, cx, isBusy, Loading, Meter, Notice, Panel, StatusLabel, useAction, useLoad } from '../ui'

export const platformName = { youtube: 'YouTube', instagram: 'Instagram' }
const ytViews = (m?: Metrics) => m?.youtube?.views
const igViews = (m?: Metrics) => m?.instagram?.views
const watched = (m?: Metrics) => m?.youtube?.averageViewPercentage ?? m?.instagram?.avg_watch_percentage

export default function Dashboard() {
  const { videos: live, loaded } = useLive()
  const list = useMemo(() => Object.values(live).sort((a, b) => b.id - a.id), [live])
  const published = list.filter((v) => v.status === 'published')
  // numbers only change when a video is published or refreshed
  const key = published.map((v) => `${v.id}${v.insights_at}`).join()
  const { data: withMetrics, reload } = useLoad(() => get<Video[]>('/videos'), key)
  const { data: summary, reload: reloadSummary } = useLoad(() => get<Summary>('/summary'), key)
  const { data: board } = useLoad(() => get<Leaderboard>('/leaderboard'), key)
  const metrics = useMemo(() => Object.fromEntries((withMetrics ?? []).map((v) => [v.id, v.metrics ?? {}])), [withMetrics])
  const refresh = useAction()
  const [note, setNote] = useState('')

  if (!loaded) return <Loading what="Loading your videos" />
  if (!list.length) {
    return (
      <div className="mx-auto max-w-xl py-16 text-center">
        <p aria-hidden className="mb-6 font-mono text-sm leading-tight whitespace-pre text-faint">{'  .:-=+*#%@@%#*+=-:.  \n:-=+*#%@  play  @%#*+=-:\n  .:-=+*#%@@%#*+=-:.  '}</p>
        <h1>Turn a song video into a short made of letters</h1>
        <p className="mt-2 mb-6 text-soft">Add a music video and the app finds the best 30 to 60 seconds, times the lyrics word by word and renders a vertical short.</p>
        <Link to="/new" className={buttonClass('main')}>Add your first video</Link>
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h1>Videos</h1>
        <div className="flex flex-wrap gap-2">
          {published.length > 0 && <>
            <Button busy={refresh.busy} onClick={() => refresh.run(async () => {
              const r = await post<{ videos: number; problems: string[] }>('/refresh')
              setNote(r.problems.join(' ') || `Numbers updated for ${r.videos} ${r.videos === 1 ? 'video' : 'videos'}.`)
              await Promise.all([reload(), reloadSummary()])
            })}>Refresh numbers</Button>
            <a className={buttonClass()} href="/api/export.csv" download>Export CSV</a>
          </>}
          <Link to="/new" className={buttonClass('main')}>New video</Link>
        </div>
      </div>
      {refresh.error && <Notice tone="bad">{refresh.error}</Notice>}
      {note && !refresh.error && <Notice>{note}</Notice>}

      {published.length > 0 && summary && (
        <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-lg border border-line bg-line lg:grid-cols-4">
          <Tile label="YouTube views" color="bg-youtube" value={count(summary.youtube_views)} />
          <Tile label="Instagram views" color="bg-instagram" value={count(summary.instagram_views)} />
          <Tile label="Videos published" value={exact(summary.published)} />
          <Tile label="Average watched" value={summary.watch_percent === null ? '–' : percent(summary.watch_percent)} />
        </dl>
      )}

      <Table videos={list} metrics={metrics} />
      {list.some((v) => v.status === 'ready' || v.status === 'published') && <FindUploads onLinked={reload} />}
      {published.length > 0 && board && <Ranks board={board} />}
    </div>
  )
}

const Tile = ({ label, value, color }: { label: string; value: string; color?: string }) => (
  <div className="bg-panel px-5 py-4">
    <dt className="flex items-center gap-2 text-sm text-soft">{color && <span aria-hidden className={cx('size-2 rounded-full', color)} />}{label}</dt>
    <dd className="mt-1 text-2xl font-semibold">{value}</dd>
  </div>
)

const Arrow = ({ down }: { down: boolean }) => <span aria-hidden className="mx-1 text-accent">{down ? '↓' : '↑'}</span>

type Key = 'title' | 'style' | 'published_at' | 'youtube' | 'instagram' | 'watched' | 'id'

function Table({ videos, metrics }: { videos: Video[]; metrics: Record<number, Metrics> }) {
  const [sort, setSort] = useState<{ key: Key; down: boolean }>({ key: 'id', down: true })
  const [text, setText] = useState('')
  const [status, setStatus] = useState<Status | ''>('')
  const [style, setStyle] = useState('')
  const styles = [...new Set(videos.map((v) => v.style).filter(Boolean))].sort()
  const statuses = [...new Set(videos.map((v) => v.status))]

  const value = (v: Video): string | number | undefined => ({
    id: v.id, title: v.title.toLowerCase(), style: v.style || undefined, published_at: v.published_at ?? undefined,
    youtube: ytViews(metrics[v.id]), instagram: igViews(metrics[v.id]), watched: watched(metrics[v.id]),
  })[sort.key]
  const rows = videos
    .filter((v) => (!status || v.status === status) && (!style || v.style === style)
      && `${v.title} ${v.artist}`.toLowerCase().includes(text.trim().toLowerCase()))
    .sort((a, b) => {
      const x = value(a), y = value(b)
      if (x === undefined || y === undefined) return x === y ? b.id - a.id : x === undefined ? 1 : -1 // unknown goes last
      return (x < y ? -1 : x > y ? 1 : 0) * (sort.down ? -1 : 1)
    })

  const head = (key: Key, label: string, right = false) => (
    <th aria-sort={sort.key === key ? (sort.down ? 'descending' : 'ascending') : 'none'} className={cx('px-3 py-2 font-normal whitespace-nowrap', right && 'text-right')}>
      <button type="button" className={cx('hover:text-ink', sort.key === key && 'text-ink')}
        onClick={() => setSort((s) => ({ key, down: s.key === key ? !s.down : key !== 'title' && key !== 'style' }))}>
        {sort.key === key && right && <Arrow down={sort.down} />}{label}{sort.key === key && !right && <Arrow down={sort.down} />}
      </button>
    </th>
  )
  const small = 'field w-auto! py-1.5! text-sm'
  return (
    <section>
      <div className="mb-3 flex flex-wrap gap-2">
        <input type="search" className={cx(small, 'w-full! sm:w-72!')} placeholder="Search song or artist" aria-label="Search song or artist" value={text} onChange={(e) => setText(e.target.value)} />
        <select className={small} aria-label="Status" value={status} onChange={(e) => setStatus(e.target.value as Status | '')}>
          <option value="">Every status</option>{statuses.map((s) => <option key={s} value={s}>{statusText[s]}</option>)}
        </select>
        <select className={small} aria-label="Style" value={style} onChange={(e) => setStyle(e.target.value)}>
          <option value="">Every style</option>{styles.map((s) => <option key={s}>{s}</option>)}
        </select>
      </div>
      <div className="overflow-x-auto rounded-lg border border-line bg-panel">
        <table className="w-full text-left">
          <thead className="border-b border-line text-sm text-soft">
            <tr>
              {head('title', 'Song')}<th className="px-3 py-2 font-normal">Status</th>{head('style', 'Style')}{head('published_at', 'Published')}
              {head('youtube', 'YouTube views', true)}{head('instagram', 'Instagram views', true)}{head('watched', 'Watched', true)}
              <th className="px-3 py-2 font-normal">Links</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((v) => {
              const m = metrics[v.id]
              const num = (n: number | undefined, f = exact): ReactNode => n === undefined ? <span className="text-faint">–</span> : f(n)
              return (
                <tr key={v.id} className="border-b border-line last:border-0 hover:bg-raised/60">
                  <td className="p-3">
                    <Link to={`/videos/${v.id}`} className="flex min-w-52 items-center gap-3 hover:text-accent">
                      <Thumb video={v} />
                      <span><span className="line-clamp-2 font-medium">{v.title || 'Untitled'}</span><span className="text-sm text-soft">{v.artist}</span></span>
                    </Link>
                  </td>
                  <td className="p-3"><StatusLabel status={v.status} />{isBusy(v.status) && v.status !== 'queued' && <div className="mt-2 w-28"><Meter value={v.progress} label="Progress" /></div>}</td>
                  <td className="p-3 whitespace-nowrap">{v.style || <span className="text-faint">–</span>}</td>
                  <td className="p-3 whitespace-nowrap">{date(v.published_at) || <span className="text-faint">–</span>}</td>
                  <td className="num p-3 text-right">{num(ytViews(m))}</td>
                  <td className="num p-3 text-right">{num(igViews(m))}</td>
                  <td className="num p-3 text-right whitespace-nowrap">{num(watched(m), percent)}</td>
                  <td className="p-3 text-sm whitespace-nowrap">
                    {v.youtube_url && <a className="mr-3 text-soft underline hover:text-ink" href={v.youtube_url} target="_blank" rel="noreferrer">YouTube</a>}
                    {v.instagram_url && <a className="text-soft underline hover:text-ink" href={v.instagram_url} target="_blank" rel="noreferrer">Instagram</a>}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
        {!rows.length && <p className="p-6 text-soft">No video matches these filters.</p>}
      </div>
    </section>
  )
}

function Thumb({ video }: { video: Video }) {
  const box = 'h-16 w-9 shrink-0 rounded-sm border border-line'
  const [missing, setMissing] = useState(false)
  return video.rendered_at && !missing
    ? <img src={`${fileUrl(video.id, 'cover.jpg')}?${video.rendered_at}`} alt="" loading="lazy" onError={() => setMissing(true)} className={cx(box, 'object-cover')} />
    : <span aria-hidden className={cx(box, 'grid place-items-center bg-page font-mono text-[10px] text-faint')}>@#</span>
}

function FindUploads({ onLinked }: { onLinked: () => void }) {
  const { run, busy, error } = useAction()
  const [found, setFound] = useState<{ suggestions: UploadMatch[]; errors: string[]; uploads: Record<string, number> }>()
  const link = (m: UploadMatch) => run(async () => {
    const v = await get<Video>(`/videos/${m.video_id}`)
    const links = { youtube_url: v.youtube_url, instagram_url: v.instagram_url, [`${m.platform}_url`]: m.url }
    remember(await put<Video>(`/videos/${m.video_id}/links`, links))
    setFound((f) => f && { ...f, suggestions: f.suggestions.filter((x) => x !== m) })
    onLinked()
  })
  return (
    <Panel title="Find my recent uploads" note="Looks at your last 20 uploads on each connected platform and suggests which video they belong to."
      actions={<Button busy={busy} onClick={() => run(async () => setFound(await post('/uploads/find')))}>Look for uploads</Button>}>
      {error && <Notice tone="bad">{error}</Notice>}
      {found?.errors.map((e) => <Notice key={e} tone="warn">{e}</Notice>)}
      {found && !found.suggestions.length && (
        <p className="text-soft">No new match in {Object.entries(found.uploads).map(([p, n]) => `${n} ${platformName[p as 'youtube']} uploads`).join(' and ') || 'the uploads'}. You can paste the links on the video's page.</p>
      )}
      {found && found.suggestions.length > 0 && <ul className="divide-y divide-line">
        {found.suggestions.map((m) => (
          <li key={m.platform + m.url} className="flex flex-wrap items-center gap-4 py-3">
            {m.thumbnail && <img src={m.thumbnail} alt="" referrerPolicy="no-referrer" className="h-14 w-10 rounded-sm object-cover" />}
            <div className="min-w-0 flex-1">
              <p className="truncate">{m.text || m.url}</p>
              <p className="text-sm text-soft">{platformName[m.platform]}, {dateTime(m.published)} → <span className="text-ink">{m.title}</span></p>
            </div>
            <a className="text-sm text-soft underline hover:text-ink" href={m.url} target="_blank" rel="noreferrer">Open</a>
            <Button small disabled={busy} onClick={() => link(m)}>Link to this video</Button>
          </li>
        ))}
      </ul>}
    </Panel>
  )
}

const boards = [['style', 'Style'], ['clip_type', 'Part of the song'], ['effect', 'Beat effect'], ['lyrics_mode', 'Lyrics']] as const
const nice: Record<string, string> = { in_code: 'in the code', code_only: 'code only', full_ascii: 'full-screen picture', other: 'not the chorus' }

function Ranks({ board }: { board: Leaderboard }) {
  const [tab, setTab] = useState<keyof Leaderboard>('style')
  const rows = board[tab]
  const top = Math.max(1, ...rows.flatMap((r) => [r.views_7d ?? 0, r.views_24h ?? 0]))
  const cell = (n: number | null) => (
    <td className="px-3 py-2">
      {n === null ? <span className="text-faint">not yet</span> : (
        <span className="flex items-center gap-3">
          <span className="num w-14 shrink-0 text-right">{count(n)}</span>
          <span aria-hidden className="block flex-1"><span className="block h-3 rounded-r-[4px] bg-youtube" style={{ width: `${(n / top) * 100}%`, minWidth: n ? 3 : 0 }} /></span>
        </span>
      )}
    </td>
  )
  return (
    <Panel title="What works" note="Average views on both platforms together, one day and seven days after publishing."
      actions={<div className="flex flex-wrap gap-1">{boards.map(([k, label]) => (
        <Button key={k} small look={tab === k ? 'plain' : 'quiet'} aria-pressed={tab === k} onClick={() => setTab(k)}>{label}</Button>))}</div>}>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[36rem] table-fixed text-left">
          <thead className="text-sm text-soft"><tr>
            <th className="w-1/4 px-3 py-2 font-normal">{boards.find((b) => b[0] === tab)?.[1]}</th><th className="w-20 px-3 py-2 font-normal">Videos</th>
            <th className="px-3 py-2 font-normal">Views after 24 hours</th><th className="px-3 py-2 font-normal">Views after 7 days</th>
          </tr></thead>
          <tbody>{rows.map((r: Rank) => (
            <tr key={r.name} className="border-t border-line"><td className="px-3 py-2">{nice[r.name] ?? r.name}</td><td className="num px-3 py-2">{r.videos}</td>{cell(r.views_24h)}{cell(r.views_7d)}</tr>
          ))}</tbody>
        </table>
      </div>
      {rows.some((r) => r.videos < 3) && <p className="mt-3 text-sm text-soft">Averages of one or two videos say little. Give it a few more.</p>}
    </Panel>
  )
}
