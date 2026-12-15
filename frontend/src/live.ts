/** Videos and jobs as the server reports them, over one shared event stream. */
import { useSyncExternalStore } from 'react'
import type { Job, Video } from './api'

interface State { videos: Record<number, Video>; jobs: Record<number, Job>; loaded: boolean; online: boolean }

let state: State = { videos: {}, jobs: {}, loaded: false, online: true }
let next: State | null = null
const listeners = new Set<() => void>()
let source: EventSource | null = null
let timer = 0

function publish() {
  timer = 0
  if (next) state = next
  next = null
  listeners.forEach((f) => f())
}

/** Changes are collected for a moment, so a burst of events causes one render. */
function change(f: (s: State) => State) {
  next = f(next ?? state)
  if (!timer) timer = window.setTimeout(publish, 30)
}

function open() {
  source = new EventSource('/api/events')
  let seen: Set<number> | null = null
  source.onopen = () => { seen = new Set(); change((s) => ({ ...s, online: true })) }
  source.onerror = () => change((s) => ({ ...s, online: false }))
  source.addEventListener('video', (e) => {
    const v = JSON.parse(e.data) as Video
    seen?.add(v.id)
    change((s) => ({ ...s, videos: { ...s.videos, [v.id]: v } }))
  })
  source.addEventListener('job', (e) => {
    const j = JSON.parse(e.data) as Job
    change((s) => ({ ...s, jobs: { ...s.jobs, [j.id]: j } }))
  })
  source.addEventListener('deleted', (e) => change((s) => {
    const { [Number(e.data)]: _, ...videos } = s.videos
    return { ...s, videos }
  }))
  source.addEventListener('ready', () => {
    const alive = seen // whatever was deleted while we were away is not in the first batch
    seen = null
    change((s) => ({
      ...s, loaded: true,
      videos: alive ? Object.fromEntries(Object.entries(s.videos).filter(([id]) => alive.has(Number(id)))) : s.videos,
    }))
  })
}

function subscribe(f: () => void) {
  listeners.add(f)
  if (!source) open()
  return () => { listeners.delete(f) }
}

export const useLive = () => useSyncExternalStore(subscribe, () => state)

/** Show the answer of a request straight away instead of waiting for the next event. */
export const remember = (v: Video) => change((s) => ({ ...s, videos: { ...s.videos, [v.id]: v } }))
export const forget = (id: number) => change((s) => {
  const { [id]: _, ...videos } = s.videos
  return { ...s, videos }
})
