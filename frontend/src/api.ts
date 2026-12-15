export type Status =
  | 'queued' | 'downloading' | 'analyzing' | 'awaiting_clip' | 'rendering' | 'ready' | 'published' | 'failed'
export type Platform = 'youtube' | 'instagram'
export type LyricsMode = 'in_code' | 'code_only'
export type Metrics = Partial<Record<Platform, Record<string, number>>>

export interface Suggestion { style: string; seed: number; label: string; file: string }

export interface Video {
  id: number; title: string; artist: string; status: Status; stage: string; progress: number; message: string
  error: string; warnings: string[]; is_url: boolean; source_url: string; lyrics_source: string; duration: number
  style_request: string; style: string; style_seed: number; suggestions: Suggestion[]
  clip_start: number | null; clip_end: number | null; clip_type: string; clip_reason: string; lyrics_mode: LyricsMode
  output: string; size: number; created_at: string; rendered_at: string | null; published_at: string | null
  youtube_url: string; youtube_id: string; instagram_url: string; instagram_code: string
  insights_error: string; insights_at: string | null
  metrics?: Metrics; style_params?: Record<string, unknown>; notes?: string[]
}

export interface Job {
  id: number; video_id: number; kind: string; status: 'queued' | 'running' | 'done' | 'failed' | 'cancelled'
  progress: number; message: string; error: string; result: { file?: string }
}

export interface Word { text: string; start: number; end: number; conf: number; low: boolean }
export interface Line { text: string; words: Word[] }
export interface Words { lines: Line[]; source: string; method: string; language: string }
export interface Candidate { start: number; end: number; score: number; reason: string; clip_type: string }
export interface ClipData {
  duration: number; tempo: number; peaks: number[]; downbeats: number[]; candidates: Candidate[]; words: Words
  has_audio: boolean; endcard: number; min_length: number; max_length: number
}
export interface Choice { start: number; end: number; style: string; seed: number; lyrics_mode: LyricsMode }
export type Theme = Record<string, string>
export interface StyleInfo {
  name: string; label: string; description: string; color_mode: string; effects: string[]; theme: Theme
}
export interface Insights {
  metrics: Metrics
  series: {
    youtube_daily?: { day: string; views: number }[]
    youtube_retention?: { at: number; watching: number }[]
  }
  history: Partial<Record<Platform, { at: string; views: number }[]>>
}
export interface Connection {
  platform: Platform; configured: boolean; connected: boolean; redirect_uri: string; account?: string
  status?: 'ok' | 'expired'; error?: string; expires_at?: string | null; expiring?: boolean; retry_at?: string | null
}
export interface Summary { published: number; youtube_views: number; instagram_views: number; watch_percent: number | null }
export interface Rank { name: string; videos: number; views_24h: number | null; views_7d: number | null }
export type Leaderboard = Record<'style' | 'clip_type' | 'effect' | 'lyrics_mode', Rank[]>
export interface UploadMatch {
  video_id: number; title: string; platform: Platform; url: string; text: string; thumbnail: string
  published: string; score: number
}
export interface SystemInfo {
  disk: { videos: number; work: number; free: number; largest: { id: number; title: string; size: number; status: Status }[] }
  stale: { id: number; title: string; size: number; rendered_at: string }[]; stale_days: number
  worker: boolean; handle_set: boolean; tools: Record<string, boolean>
}
export type Settings = Record<string, Record<string, string | number | boolean>>

export class ApiError extends Error {}

/** FastAPI sends either a sentence or a list of field problems. */
function explain(body: unknown, status: number): string {
  const detail = (body as { detail?: unknown } | null)?.detail
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail) && detail[0]?.msg) return String(detail[0].msg).replace(/^Value error, /, '')
  return status >= 500 ? 'The app hit a problem. The terminal window has the details.' : `Request failed (${status}).`
}

async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  let r: Response
  try {
    r = await fetch('/api' + path, {
      method,
      headers: body === undefined || body instanceof FormData ? {} : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : body instanceof FormData ? body : JSON.stringify(body),
    })
  } catch {
    throw new ApiError('The app is not answering. Is it still running in the terminal?')
  }
  const data = await r.json().catch(() => null)
  if (!r.ok) throw new ApiError(explain(data, r.status))
  return data as T
}

export const get = <T>(path: string) => call<T>('GET', path)
export const post = <T>(path: string, body?: unknown) => call<T>('POST', path, body)
export const put = <T>(path: string, body: unknown) => call<T>('PUT', path, body)
export const patch = <T>(path: string, body: unknown) => call<T>('PATCH', path, body)
export const del = <T>(path: string) => call<T>('DELETE', path)

/** Like post, but reports how much of the file has been sent. */
export function upload<T>(path: string, form: FormData, onProgress: (share: number) => void): Promise<T> {
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest()
    x.open('POST', '/api' + path)
    x.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total)
    x.onerror = () => reject(new ApiError('The upload was interrupted. Is the app still running?'))
    x.onload = () => {
      let data: unknown = null
      try { data = JSON.parse(x.responseText) } catch { /* not JSON: explain() copes */ }
      if (x.status < 300) resolve(data as T)
      else reject(new ApiError(explain(data, x.status)))
    }
    x.send(form)
  })
}

export const fileUrl = (id: number, name: string) => `/api/videos/${id}/${name}`
