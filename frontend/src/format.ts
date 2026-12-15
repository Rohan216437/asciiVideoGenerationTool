import type { Status } from './api'

const compact = new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 1 })
const plain = new Intl.NumberFormat('en', { maximumFractionDigits: 1 })

export const count = (n: number) => (Math.abs(n) >= 10_000 ? compact.format(n) : plain.format(n))
export const exact = (n: number) => plain.format(n)
export const percent = (n: number) => `${plain.format(n)} %`
export const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`
export const clockExact = (s: number) => {
  const tenths = Math.round(s * 10)
  return `${clock(tenths / 10)}.${tenths % 10}`
}
export const bytes = (n: number) =>
  n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : n >= 1e6 ? `${Math.round(n / 1e6)} MB` : `${Math.ceil(n / 1e3)} KB`
export const date = (iso: string | null | undefined) =>
  iso ? new Date(iso).toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' }) : ''
export const dateTime = (iso: string | number) =>
  new Date(iso).toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
export const seconds = (s: number) => (s >= 3600 ? `${plain.format(s / 3600)} h` : s >= 60 ? `${plain.format(s / 60)} min` : `${plain.format(s)} s`)

export const statusText: Record<Status, string> = {
  queued: 'Waiting', downloading: 'Getting the video', analyzing: 'Analysing', awaiting_clip: 'Pick a clip',
  rendering: 'Rendering', ready: 'Ready to upload', published: 'Published', failed: 'Stopped',
}

export const lyricsSource: Record<string, string> = {
  user: 'your text', lrc: 'your .lrc file', lrclib: 'LRCLIB', whisper: 'listening to the song (automatic transcript)',
  none: 'none',
}
