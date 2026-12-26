import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router'
import { get, put, type Settings as Values, type StyleInfo, type SystemInfo } from '../api'
import { bytes, date, statusText } from '../format'
import { Button, Loading, Notice, Panel, useAction, useLoad } from '../ui'

type Value = string | number | boolean
interface Option { key: string; label: string; help?: string; choices?: [string, string][]; step?: number; long?: boolean }

const models: [string, string][] = [['tiny', 'tiny, fastest'], ['base', 'base'], ['small', 'small'], ['medium', 'medium'], ['large-v3', 'large-v3, best, slow without a GPU']]
const groups: [string, Option[]][] = [
  ['Branding', [
    { key: 'brand.handle', label: 'Instagram handle', help: 'Shown between picture and code, in the HUD and on the end card.' },
    { key: 'brand.caption_template', label: 'Caption', help: '{title}, {artist} and {handle} are filled in.', long: true },
    { key: 'layout.watermark', label: 'Moving watermark in the picture' },
    { key: 'endcard.enabled', label: 'End card asking to follow' },
    { key: 'endcard.duration', label: 'End card length (s)', step: 0.5 },
  ]],
  ['Clip', [
    { key: 'clip.target_length', label: 'Preferred length (s)', help: 'End card included.' },
    { key: 'clip.min_length', label: 'Shortest (s)' }, { key: 'clip.max_length', label: 'Longest (s)' },
    { key: 'clip.auto_approve_clip', label: 'Render the best part without asking' },
  ]],
  ['Picture and code', [
    { key: 'styles.default', label: 'Style for new videos', choices: [] },
    { key: 'styles.avoid_last', label: 'Auto: skip styles of the last … videos' },
    { key: 'styles.learn_from_views', label: 'Auto: favour styles that get more views' },
    { key: 'ascii.columns', label: 'Characters per row', help: 'More is finer and slower.' },
    { key: 'ascii.fit', label: 'Fit the video', choices: [['cover', 'Fill the panel (crop)'], ['contain', 'Show everything (bars)']] },
    { key: 'ascii.crop_x', label: 'Crop left to right (0 to 1)', step: 0.05 }, { key: 'ascii.crop_y', label: 'Crop top to bottom (0 to 1)', step: 0.05 },
    { key: 'layout.hud', label: 'Show time, title and live numbers in the picture' },
    { key: 'code_panel.lyrics_mode', label: 'Layout', help: 'Used by the command line. A new video asks for it.', choices: [['in_code', 'Lyrics as code'], ['full_ascii', 'Full-screen ASCII'], ['code_only', 'Code without lyrics']] },
    { key: 'code_panel.line_numbers', label: 'Line numbers' },
    { key: 'code_panel.llm_pseudocode', label: 'Let Claude write the pseudo-code', help: 'Sends the lyrics of the clip to the Claude API. Needs a key in .env.' },
  ]],
  ['Lyrics and timing', [
    { key: 'lyrics.use_lrclib', label: 'Look lyrics up on LRCLIB', help: 'Sends title, artist and length of the song.' },
    { key: 'lyrics.language', label: 'Song language', help: 'A code such as en or hi. Empty detects it.' },
    { key: 'separate.enabled', label: 'Separate the vocals first', help: 'Slower, but the words are timed much better.' },
    { key: 'align.model', label: 'Model for word timing', choices: models }, { key: 'lyrics.whisper_model', label: 'Model for songs without lyrics', choices: models },
  ]],
  ['Publishing', [
    { key: 'lifecycle.require_both_links', label: 'Require both links before deleting the file' },
    { key: 'lifecycle.stale_ready_days', label: 'Remind about finished videos after (days)' },
  ]],
]

export default function Settings() {
  const { data, error, setData } = useLoad(() => get<Values>('/settings'), 0)
  const { data: styles } = useLoad(() => get<StyleInfo[]>('/styles'), 0)
  const [draft, setDraft] = useState<Values>()
  const [saved, setSaved] = useState(false)
  const { run, busy, error: failed } = useAction()
  const { data: system } = useLoad(() => get<SystemInfo>('/system'), saved)
  useEffect(() => { if (data) setDraft(structuredClone(data)) }, [data])
  const changes = useMemo(() => {
    const out: Values = {}
    for (const [s, values] of Object.entries(draft ?? {})) for (const [k, x] of Object.entries(values)) if (data && data[s][k] !== x) (out[s] ??= {})[k] = x
    return out
  }, [draft, data])
  const dirty = Object.keys(changes).length > 0

  if (error) return <Notice tone="bad">{error}</Notice>
  if (!draft) return <Loading />
  const set = (key: string, x: Value) => { const [s, k] = key.split('.'); setSaved(false); setDraft({ ...draft, [s]: { ...draft[s], [k]: x } }) }
  const styleChoices: [string, string][] = [['auto', 'Auto'], ...(styles ?? []).map((s): [string, string] => [s.name, s.label])]

  return (
    <form className="mx-auto max-w-3xl space-y-5" onSubmit={(e) => { e.preventDefault(); void run(async () => { setData(await put<Values>('/settings', changes)); setSaved(true) }) }}>
      <div><h1>Settings</h1><p className="mt-1 text-soft">These apply to new renders. More options, with explanations, are in <code className="font-mono text-sm">config.yaml</code>.</p></div>
      {groups.map(([title, options]) => (
        <Panel key={title} title={title}>
          <div className="space-y-4">{options.map((o) => {
            const [s, k] = o.key.split('.')
            return <Row key={o.key} o={o.key === 'styles.default' ? { ...o, choices: styleChoices } : o} value={draft[s][k]} onChange={(x) => set(o.key, x)} />
          })}</div>
        </Panel>
      ))}
      {system && <Disk s={system} />}
      <div className="sticky bottom-0 -mx-5 space-y-3 border-t border-line bg-page px-5 py-4">
        {failed && <Notice tone="bad">{failed}</Notice>}
        <div className="flex items-center gap-3">
          <Button type="submit" look="main" busy={busy} disabled={!dirty}>Save settings</Button>
          {dirty && <Button onClick={() => setDraft(structuredClone(data!))}>Undo changes</Button>}
          {saved && !dirty && <span role="status" className="text-good">Saved</span>}
        </div>
      </div>
    </form>
  )
}

function Row({ o, value, onChange }: { o: Option; value: Value; onChange: (v: Value) => void }) {
  if (typeof value === 'boolean') {
    return (
      <label className="flex items-start gap-3">
        <input type="checkbox" className="mt-1.5" checked={value} onChange={(e) => onChange(e.target.checked)} />
        <span>{o.label}{o.help && <span className="block text-sm text-soft">{o.help}</span>}</span>
      </label>
    )
  }
  return (
    <label className={o.long ? 'block' : 'grid items-center gap-x-6 gap-y-1 sm:grid-cols-[1fr_16rem]'}>
      <span>{o.label}{o.help && <span className="block text-sm text-soft">{o.help}</span>}</span>
      {o.choices ? <select className="field" value={value} onChange={(e) => onChange(e.target.value)}>
        {!o.choices.some(([x]) => x === value) && <option value={value}>{value}</option>}
        {o.choices.map(([x, label]) => <option key={x} value={x}>{label}</option>)}</select>
        : o.long ? <textarea className="field mt-1 min-h-24" value={value} onChange={(e) => onChange(e.target.value)} />
          : typeof value === 'number' ? <input className="field num" type="number" step={o.step ?? 1} value={Number.isNaN(value) ? '' : value} required onChange={(e) => onChange(e.target.valueAsNumber)} />
            : <input className="field" value={value} onChange={(e) => onChange(e.target.value)} />}
    </label>
  )
}

function Disk({ s }: { s: SystemInfo }) {
  const missing = Object.entries(s.tools).filter(([, ok]) => !ok).map(([k]) => k)
  return (
    <Panel title="This computer">
      <dl className="grid grid-cols-3 gap-4">
        {[['Finished videos', s.disk.videos], ['Work files', s.disk.work], ['Free space', s.disk.free]].map(([k, n]) => (
          <div key={k}><dt className="text-sm text-soft">{k}</dt><dd className="text-xl font-semibold">{bytes(n as number)}</dd></div>))}
      </dl>
      {s.disk.largest.length > 0 && <ul className="mt-4 divide-y divide-line border-t border-line">
        {s.disk.largest.map((x) => <li key={x.id} className="flex gap-4 py-2"><Link className="min-w-0 flex-1 truncate underline hover:text-accent" to={`/videos/${x.id}`}>{x.title || 'Untitled'}</Link><span className="text-soft">{statusText[x.status]}</span><span className="num w-20 text-right">{bytes(x.size)}</span></li>)}
      </ul>}
      <div className="mt-4 space-y-3">
        {s.stale.map((x) => <Notice key={x.id} tone="warn" action={<Link className="text-accent underline" to={`/videos/${x.id}`}>Open</Link>}>
          “{x.title}” ({bytes(x.size)}) has been waiting to be uploaded since {date(x.rendered_at)}.</Notice>)}
        {missing.length > 0 && <Notice tone="warn">Not installed: {missing.join(', ')}. The README shows how to add them. Without them, results are less exact.</Notice>}
      </div>
    </Panel>
  )
}
