import type { ReactNode } from 'react'
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { Insights, Platform } from '../api'
import { count, dateTime, exact, percent } from '../format'

const color: Record<Platform, string> = { youtube: '#338ced', instagram: '#e76624' }
const label: Record<Platform, string> = { youtube: 'YouTube', instagram: 'Instagram' }
const axis = { stroke: '#2a3038', tick: { fill: '#a3acb9', fontSize: 12 }, tickLine: false }
const tip = {
  contentStyle: { background: '#1a1e25', border: '1px solid #2a3038', borderRadius: 6, color: '#e8ebf0' },
  labelStyle: { color: '#a3acb9' }, itemStyle: { color: '#e8ebf0' }, cursor: { stroke: '#7d8796' },
}
const grid = <CartesianGrid vertical={false} stroke="#2a3038" />
const legendText = (v: string) => <span style={{ color: '#a3acb9' }}>{v}</span>
const size = { width: '100%', height: 260 } as const

/** Every chart can also be read as a table. */
const Numbers = ({ head, rows }: { head: string[]; rows: ReactNode[][] }) => (
  <details className="mt-3 text-sm">
    <summary className="text-soft hover:text-ink">Show the numbers</summary>
    <div className="mt-2 max-h-64 overflow-auto">
      <table className="w-full text-left"><thead className="text-soft"><tr>{head.map((h) => <th key={h} className="py-1 pr-4 font-normal">{h}</th>)}</tr></thead>
        <tbody>{rows.map((r, i) => <tr key={i} className="border-t border-line">{r.map((c, j) => <td key={j} className="num py-1 pr-4">{c}</td>)}</tr>)}</tbody></table>
    </div>
  </details>
)

export function ViewsChart({ history }: { history: Insights['history'] }) {
  const shown = (['youtube', 'instagram'] as const).filter((p) => history[p]?.length)
  const rows = new Map<number, { at: number } & Partial<Record<Platform, number>>>()
  for (const p of shown) for (const x of history[p]!) {
    const at = Date.parse(x.at)
    rows.set(at, { ...(rows.get(at) ?? { at }), [p]: x.views })
  }
  const data = [...rows.values()].sort((a, b) => a.at - b.at)
  if (data.length < 2) return <p className="text-soft">The chart starts once there are two measurements. New ones arrive every three hours in the first week, then daily.</p>
  return (
    <>
      <ResponsiveContainer {...size}>
        <LineChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
          {grid}
          <XAxis {...axis} dataKey="at" type="number" scale="time" domain={['dataMin', 'dataMax']} minTickGap={50}
            tickFormatter={(t: number) => new Date(t).toLocaleDateString(undefined, { day: 'numeric', month: 'short' })} />
          <YAxis {...axis} axisLine={false} width={48} allowDecimals={false} tickFormatter={(n: number) => count(n)} />
          <Tooltip {...tip} labelFormatter={(t) => dateTime(Number(t))} formatter={(v) => exact(Number(v))} />
          {shown.length > 1 && <Legend iconType="plainline" itemSorter={null} formatter={legendText} />}
          {shown.map((p) => (
            <Line key={p} dataKey={p} name={label[p]} stroke={color[p]} strokeWidth={2} connectNulls isAnimationActive={false}
              dot={data.length < 12 ? { r: 3, fill: color[p], strokeWidth: 0 } : false} activeDot={{ r: 5, stroke: '#12151a', strokeWidth: 2 }} />
          ))}
        </LineChart>
      </ResponsiveContainer>
      <Numbers head={['Time', ...shown.map((p) => label[p])]}
        rows={[...data].reverse().map((r) => [dateTime(r.at), ...shown.map((p) => (r[p] === undefined ? '' : exact(r[p])))])} />
    </>
  )
}

export function RetentionChart({ points, length }: { points: { at: number; watching: number }[]; length: number }) {
  const data = points.map((p) => ({ at: p.at * length, watching: p.watching * 100 }))
  return (
    <>
      <ResponsiveContainer {...size}>
        <LineChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
          {grid}
          <XAxis {...axis} dataKey="at" type="number" domain={[0, length]} tickCount={7} tickFormatter={(s: number) => `${Math.round(s)} s`} />
          <YAxis {...axis} axisLine={false} width={48} domain={[0, 'auto']} tickFormatter={(n: number) => `${Math.round(n)} %`} />
          <ReferenceLine y={100} stroke="#7d8796" />
          <Tooltip {...tip} labelFormatter={(s) => `At ${Number(s).toFixed(1)} s`} formatter={(v) => [percent(Number(v)), 'Watching']} />
          <Line dataKey="watching" stroke={color.youtube} strokeWidth={2} dot={false} isAnimationActive={false} activeDot={{ r: 5, stroke: '#12151a', strokeWidth: 2 }} />
        </LineChart>
      </ResponsiveContainer>
      <p className="mt-2 text-sm text-soft">Above 100 % means people replayed that moment.</p>
      <Numbers head={['Moment', 'Watching']} rows={data.map((d) => [`${d.at.toFixed(1)} s`, percent(d.watching)])} />
    </>
  )
}

export function DailyChart({ days }: { days: { day: string; views: number }[] }) {
  return (
    <>
      <ResponsiveContainer {...size}>
        <BarChart data={days} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
          {grid}
          <XAxis {...axis} dataKey="day" minTickGap={40} tickFormatter={(d: string) => new Date(d + 'T12:00').toLocaleDateString(undefined, { day: 'numeric', month: 'short' })} />
          <YAxis {...axis} axisLine={false} width={48} allowDecimals={false} tickFormatter={(n: number) => count(n)} />
          <Tooltip {...tip} cursor={{ fill: '#ffffff', fillOpacity: 0.05 }} formatter={(v) => [exact(Number(v)), 'Views']} />
          <Bar dataKey="views" fill={color.youtube} maxBarSize={24} radius={[4, 4, 0, 0]} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
      <Numbers head={['Day', 'Views']} rows={[...days].reverse().map((d) => [d.day, exact(d.views)])} />
    </>
  )
}
