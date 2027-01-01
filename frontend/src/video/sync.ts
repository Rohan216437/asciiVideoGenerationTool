/** The arithmetic of the sync editor: moving words, tapping them in, and where the video is at any moment. */
import type { Line, Word } from '../api'

/** Smallest distance between the starts of two words, in seconds. */
export const GAP = 0.05
const ms = (n: number) => Math.round(n * 1000) / 1000
const at = (w: Word, start: number, checked = false): Word => {
  const s = Math.max(0, start)
  return { ...w, start: ms(s), end: ms(s + Math.max(GAP, w.end - w.start)), ...(checked && { conf: 1, low: false }) }
}

/** Words in order and without overlaps. Only ever moves words later, and cuts ends short. */
export function tidy(lines: Line[]): Line[] {
  const flat = lines.flatMap((l) => l.words)
  for (let i = 1; i < flat.length; i++) if (flat[i].start < flat[i - 1].start + GAP - 1e-6) flat[i] = at(flat[i], flat[i - 1].start + GAP)
  for (let i = 1; i < flat.length; i++) if (flat[i - 1].end > flat[i].start) flat[i - 1] = { ...flat[i - 1], end: flat[i].start }
  let n = 0
  return lines.map((l) => ({ ...l, words: l.words.map(() => flat[n++]) }))
}

const change = (lines: Line[], li: number, f: (w: Word, wi: number) => Word) =>
  tidy(lines.map((l, i) => (i === li ? { ...l, words: l.words.map(f) } : l)))
const clamp = (x: number, lo: number, hi: number) => Math.min(Math.max(x, lo), Math.max(lo, hi))

/** Move a line as a whole. It stops at the lines before and after it. */
export function moveLine(lines: Line[], li: number, by: number): Line[] {
  const ws = lines[li].words
  const before = lines.slice(0, li).flatMap((l) => l.words).at(-1), after = lines.slice(li + 1).find((l) => l.words.length)?.words[0]
  const d = clamp(by, (before ? before.start + GAP : 0) - ws[0].start, after ? after.start - GAP - ws.at(-1)!.start : Infinity)
  return change(lines, li, (w) => at(w, w.start + d, true))
}

/** Move one word between its neighbours. */
export function moveWord(lines: Line[], li: number, wi: number, start: number): Line[] {
  const flat = lines.flatMap((l) => l.words), i = flat.indexOf(lines[li].words[wi])
  const s = clamp(start, i ? flat[i - 1].start + GAP : 0, i + 1 < flat.length ? flat[i + 1].start - GAP : Infinity)
  return change(lines, li, (w, k) => (k === wi ? at(w, s, true) : w))
}

/** Move all lyrics of the song, for a constant delay. */
export function shiftAll(lines: Line[], by: number): Line[] {
  const first = lines.find((l) => l.words.length)?.words[0].start ?? 0
  const d = Math.max(by, -first)
  return lines.map((l) => ({ ...l, words: l.words.map((w) => ({ ...w, start: ms(w.start + d), end: ms(w.end + d) })) }))
}

/** Another speed: every time is stretched around `pivot`, which stays. 1.01 = 1 % slower lyrics. */
export function stretchAll(lines: Line[], by: number, pivot: number): Line[] {
  const move = (t: number) => ms(Math.max(0, pivot + (t - pivot) * by))
  return tidy(lines.map((l) => ({ ...l, words: l.words.map((w) => ({ ...w, start: move(w.start), end: move(w.end) })) })))
}

/** A word is sung now. The rest of its line keeps its rhythm and comes along. */
export function tapWord(lines: Line[], li: number, wi: number, now: number): Line[] {
  const ws = lines[li].words
  const before = wi ? ws[wi - 1] : lines.slice(0, li).flatMap((l) => l.words).at(-1)
  const d = Math.max(now, before ? before.start + GAP : 0) - ws[wi].start
  const s = ws[wi].start + d
  return change(lines, li, (w, k) => {
    if (k >= wi) return at(w, w.start + d, k === wi || !w.low)
    return k === wi - 1 ? { ...w, end: ms(Math.max(w.start + GAP, Math.min(s, w.start + 2))) } : w // sung until now
  })
}

export type Spot = [line: number, word: number]
export const nextSpot = (lines: Line[], [li, wi]: Spot): Spot | null => {
  if (wi + 1 < lines[li].words.length) return [li, wi + 1]
  const n = lines.findIndex((l, i) => i > li && l.words.length > 0)
  return n < 0 ? null : [n, 0]
}

/** Whether the video plays backwards `t` seconds into the clip. Like the render: at `end` it turns back to
 * `start`, then plays forwards again. */
export const backwards = (t: number, start: number, end: number) => end > start && t % (2 * (end - start)) > end - start

/** Second of the video shown `t` seconds into the clip. */
export function videoTime(t: number, start: number, end: number): number {
  const span = end - start
  if (span <= 0) return start
  const k = t % (2 * span)
  return start + (k <= span ? k : 2 * span - k)
}

/** Where the picture jumps during the clip, in seconds from its start: cuts, and the video turning around. */
export function jumps(cuts: number[], start: number, end: number, length: number): number[] {
  const span = end - start, inside = cuts.filter((c) => c > start && c < end), out: number[] = []
  for (let pass = 0; span > 0 && pass < length; pass += 2 * span) {
    out.push(...inside.map((c) => pass + c - start), pass + span, ...inside.map((c) => pass + 2 * span - (c - start)).reverse(), pass + 2 * span)
  }
  return out.filter((t) => t > 0.01 && t < length)
}

/** A new start for the video, at most half a beat away, that puts as many jumps as possible on a beat. */
export function matchBeats(cuts: number[], beats: number[], start: number, end: number, length: number): number {
  const steps = beats.slice(1).map((b, i) => b - beats[i]).sort((a, b) => a - b)
  if (!steps.length) return start
  const half = Math.min(steps[steps.length >> 1], 1) / 2
  let best = start, top = -1
  for (let d = -half; d <= half + 1e-9; d += 0.01) {
    const s = start + d
    if (s < 0 || s >= end - 0.5) continue
    const score = jumps(cuts, s, end, length).reduce((sum, t) => {
      const off = Math.min(...beats.map((b) => Math.abs(b - t)))
      return sum + Math.exp(-((off / 0.05) ** 2))
    }, 0) - Math.abs(d) * 0.01 // of two equal places the nearer one wins
    if (score > top) { top = score; best = s }
  }
  return ms(best)
}
