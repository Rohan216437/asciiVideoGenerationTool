import { useState, type ReactNode } from 'react'
import { Link } from 'react-router'
import { get, post, type Advice, type Channel, type Short, type SongIdea } from '../api'
import { count, date, exact, percent } from '../format'
import { Button, cx, Loading, Notice, Panel, useAction, useLoad } from '../ui'

type Key = 'views' | 'likes' | 'comments' | 'subscribers' | 'watched' | 'ig_views' | 'ig_likes' | 'ig_saved' | 'published'
const columns: [Key, string][] = [['views', 'Views'], ['likes', 'Likes'], ['comments', 'Comments'], ['subscribers', 'New subscribers'], ['watched', 'Watched'],
  ['ig_views', 'Views'], ['ig_likes', 'Likes'], ['ig_saved', 'Saves']]
const platforms = { youtube: 'YouTube', instagram: 'Instagram' } as const
const heads = { more: 'Make more of', less: 'Make less of', best: 'Stand-outs', note: '' }

/** Every short on the YouTube channel, what is in it, and what to make more of. */
export default function ChannelPage() {
  const [turn, setTurn] = useState(0)
  const { data, error } = useLoad(() => get<Channel>('/channel'), turn)
  const [sort, setSort] = useState<Key>('views')
  const [where, setWhere] = useState<keyof typeof platforms>('youtube')
  if (error) return <Notice tone="bad">{error}</Notice>
  if (!data) return <Loading what="Fetching your shorts from YouTube" />
  const value = (s: Short) => sort === 'published' ? Date.parse(s.published ?? '') || 0
    : sort.startsWith('ig_') ? s.ig?.[sort.slice(3) as 'views' | 'likes' | 'saved'] ?? -1 : s[sort as 'views'] ?? -1
  const advice: Advice[] = data.advice[where]
  const rows = [...data.shorts].sort((a, b) => value(b) - value(a))
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h1>Channel</h1>
        <Button onClick={() => setTurn((t) => t + 1)}>Fetch again</Button>
      </div>
      {data.error && <Notice tone="warn">{data.error} These are the numbers stored for the shorts made here.</Notice>}
      <Panel title="What to make next" note="From your own numbers: groups of shorts against your average views on each platform."
        actions={<div role="group" aria-label="Platform" className="flex gap-1">{(Object.keys(platforms) as (keyof typeof platforms)[]).map((p) =>
          <Button key={p} small aria-pressed={where === p} onClick={() => setWhere(p)} className={cx(where === p && 'border-accent! text-ink!')}>{platforms[p]}</Button>)}</div>}>
        <div className="grid gap-5 p-4 md:grid-cols-3">
          {(['more', 'less', 'best'] as const).map((kind) => {
            const items = advice.filter((a) => a.kind === kind)
            return (
              <section key={kind}>
                <h2 className={cx('mb-2 text-base', kind === 'more' ? 'text-good' : kind === 'less' ? 'text-warn' : 'text-ink')}>{heads[kind]}</h2>
                {items.length ? <ul className="space-y-2 text-sm">{items.map((a) => <li key={a.text}>{a.text}</li>)}</ul>
                  : <p className="text-sm text-soft">Nothing stands out yet.</p>}
              </section>
            )
          })}
        </div>
        {advice.filter((a) => a.kind === 'note').map((a) => <p key={a.text} className="border-t border-line px-4 py-3 text-sm text-soft">{a.text}</p>)}
      </Panel>
      <Ideas />
      <div className="flex items-center gap-2 text-sm">
        <label htmlFor="sort" className="text-soft">Sort by</label>
        <select id="sort" className="field w-auto! py-1.5!" value={sort} onChange={(e) => setSort(e.target.value as Key)}>
          {columns.map(([k, l]) => <option key={k} value={k}>{k.startsWith('ig_') ? `Instagram ${l.toLowerCase()}` : `YouTube ${l.toLowerCase()}`}</option>)}<option value="published">Newest</option>
        </select>
        <span className="text-soft">{exact(rows.length)} shorts</span>
      </div>
      <div className="overflow-x-auto rounded-lg border border-line bg-panel">
        <table className="w-full text-left">
          <thead className="border-b border-line text-sm text-soft">
            <tr><th rowSpan={2} className="px-3 py-2 font-normal">Short</th><th rowSpan={2} className="px-3 py-2 font-normal">What is in it</th>
              <th colSpan={5} className="border-l border-line px-3 pt-2 text-center font-normal text-youtube">YouTube</th>
              <th colSpan={3} className="border-l border-line px-3 pt-2 text-center font-normal text-instagram">Instagram</th></tr>
            <tr>{columns.map(([k, l]) => <th key={k} className={cx('px-3 pb-2 text-right font-normal whitespace-nowrap', (k === 'views' || k === 'ig_views') && 'border-l border-line')}>{l}</th>)}</tr>
          </thead>
          <tbody>
            {rows.map((s) => {
              const num = (n: number | null, f: (n: number) => ReactNode = count) => n === null ? <span className="text-faint">–</span> : f(n)
              return (
                <tr key={s.id} className="border-b border-line align-top last:border-0 hover:bg-raised/60">
                  <td className="p-3">
                    <a href={s.url} target="_blank" rel="noreferrer" className="flex min-w-60 gap-3 hover:text-accent">
                      {s.thumbnail ? <img src={s.thumbnail} alt="" loading="lazy" className="h-16 w-28 shrink-0 rounded-sm border border-line object-cover" />
                        : <span aria-hidden className="h-16 w-28 shrink-0 rounded-sm border border-line bg-page" />}
                      <span><span className="line-clamp-2 font-medium">{s.title}</span>
                        <span className="text-sm text-soft">{date(s.published)}{s.age_days !== null && s.age_days < 3 && ' · still growing'}</span></span>
                    </a>
                  </td>
                  <td className="max-w-md p-3 text-sm">
                    {s.made ? <>
                      <p><span className="font-medium">{s.made.song}</span>{s.made.artist && ` by ${s.made.artist}`}</p>
                      <p className="text-soft">{[s.made.layout, s.made.picture + (s.made.object ? `: ${s.made.object}` : ''), s.made.style, s.made.part].join(' · ')}</p>
                      <Link to={`/videos/${s.made.video_id}`} className="text-accent underline">Open in the app</Link>
                    </> : <>
                      <p className="line-clamp-3 text-soft">{s.description || 'No description.'}</p>
                      {s.tags.length > 0 && <p className="mt-1 text-faint">{s.tags.map((t) => `#${t}`).join(' ')}</p>}
                    </>}
                  </td>
                  <td className="num border-l border-line p-3 text-right">{num(s.views)}</td>
                  <td className="num p-3 text-right">{num(s.likes)}</td>
                  <td className="num p-3 text-right">{num(s.comments)}</td>
                  <td className="num p-3 text-right">{num(s.subscribers)}</td>
                  <td className="num p-3 text-right whitespace-nowrap">{num(s.watched, percent)}</td>
                  <td className="num border-l border-line p-3 text-right">{s.ig?.url ? <a href={s.ig.url} target="_blank" rel="noreferrer" className="hover:text-accent">{num(s.ig.views)}</a> : num(s.ig?.views ?? null)}</td>
                  <td className="num p-3 text-right">{num(s.ig?.likes ?? null)}</td>
                  <td className="num p-3 text-right">{num(s.ig?.saved ?? null)}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
        {!rows.length && <p className="p-6 text-soft">No shorts found. Connect YouTube on the Connections page.</p>}
      </div>
    </div>
  )
}

/** New songs to make, suggested by Gemini from how the shorts did. Asked only when pressed. */
function Ideas() {
  const [ideas, setIdeas] = useState<SongIdea[]>()
  const { run, busy, error } = useAction()
  return (
    <Panel title="New songs to make" note="Gemini reads how each of your shorts did on both platforms and suggests songs you have not made yet."
      actions={<Button busy={busy} onClick={() => run(async () => setIdeas((await post<{ ideas: SongIdea[] }>('/channel/ideas')).ideas))}>
        {ideas ? 'Suggest again' : 'Suggest new songs'}</Button>}>
      {error && <div className="p-4"><Notice tone="bad">{error}</Notice></div>}
      {ideas && (ideas.length ? (
        <ol className="divide-y divide-line">
          {ideas.map((i) => (
            <li key={`${i.song}${i.artist}`} className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 px-4 py-3">
              <div className="min-w-0 flex-1">
                <p><span className="font-medium">{i.song}</span> <span className="text-soft">by {i.artist}</span></p>
                <p className="text-sm text-soft">{i.why}</p>
              </div>
              <p className="text-sm whitespace-nowrap text-soft">{i.platform === 'both' ? 'YouTube and Instagram' : platforms[i.platform]} · {i.layout} ·{' '}
                <a className="text-accent underline" target="_blank" rel="noreferrer"
                  href={`https://www.youtube.com/results?search_query=${encodeURIComponent(`${i.artist} ${i.song}`)}`}>find the video</a></p>
            </li>
          ))}
        </ol>
      ) : <p className="p-4 text-soft">Gemini only suggested songs you have already made. Try again.</p>)}
    </Panel>
  )
}
