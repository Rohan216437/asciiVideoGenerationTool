import assert from 'node:assert/strict'
import { test } from 'node:test'
import type { Line } from '../src/api.ts'
import { GAP, backwards, jumps, matchBeats, moveLine, moveWord, nextSpot, shiftAll, tapWord, tidy, videoTime } from '../src/video/sync.ts'

const line = (...starts: number[]): Line => ({
  text: 'x', words: starts.map((s, i) => ({ text: `w${i}`, start: s, end: s + 0.3, conf: 0.2, low: true })),
})
const starts = (ls: Line[]) => ls.map((l) => l.words.map((w) => w.start))
const inOrder = (ls: Line[]) => {
  const f = ls.flatMap((l) => l.words)
  f.forEach((w, i) => {
    assert.ok(w.end > w.start - 1e-9)
    if (i) { assert.ok(w.start >= f[i - 1].start + GAP - 2e-3, `${f[i - 1].start} ${w.start}`); assert.ok(f[i - 1].end <= w.start + 1e-9) }
  })
}
const song = () => [line(1, 1.5, 2), line(4, 4.5), line(8, 8.5)]

test('a moved line keeps its rhythm, stops at its neighbours and counts as checked', () => {
  assert.deepEqual(starts(moveLine(song(), 1, 0.7)), [[1, 1.5, 2], [4.7, 5.2], [8, 8.5]])
  assert.ok(moveLine(song(), 1, 0.7)[1].words.every((w) => !w.low && w.conf === 1))
  for (const by of [-50, 50]) inOrder(moveLine(song(), 1, by))
  assert.equal(moveLine(song(), 1, 50)[1].words[1].start, 8 - GAP)
  assert.equal(moveLine(song(), 0, -50)[0].words[0].start, 0)
})

test('a moved word stays between its neighbours', () => {
  assert.equal(moveWord(song(), 0, 1, 1.2)[0].words[1].start, 1.2)
  assert.equal(moveWord(song(), 0, 1, 99)[0].words[1].start, 2 - GAP)
  assert.equal(moveWord(song(), 1, 0, 0)[1].words[0].start, 2 + GAP)
  inOrder(moveWord(song(), 0, 1, 99))
})

test('tapping places a word, brings the rest of the line along and never breaks the order', () => {
  let ls = tapWord(song(), 0, 0, 1.4)
  assert.deepEqual(starts(ls)[0], [1.4, 1.9, 2.4])
  assert.equal(ls[0].words[0].low, false)
  assert.equal(ls[0].words[1].low, true) // not tapped yet
  ls = tapWord(ls, 0, 1, 5) // far too late: the next line is pushed, not jumped over
  inOrder(ls)
  inOrder(tapWord(song(), 2, 0, 0))
})

test('all lyrics can be shifted, but not before the song', () => {
  assert.deepEqual(starts(shiftAll(song(), 0.25))[1], [4.25, 4.75])
  assert.equal(shiftAll(song(), -5)[0].words[0].start, 0)
})

test('tidy repairs words on top of each other', () => inOrder(tidy([line(1, 1, 1), line(0.5)])))

test('tapping goes from line to line and ends', () => {
  const ls = [line(1), { text: '', words: [] }, line(2)]
  assert.deepEqual(nextSpot(ls, [0, 0]), [2, 0])
  assert.equal(nextSpot(ls, [2, 0]), null)
})

test('the video plays backwards when it runs out, then forwards again', () => {
  assert.equal(videoTime(3, 8, 10), 9) // 8 to 10, then back: 9
  assert.equal(videoTime(5, 8, 10), 9) // back at 8 after 4 s, forwards again
  assert.ok(backwards(3, 8, 10) && !backwards(1, 8, 10) && !backwards(5, 8, 10))
  // the cut at 4 s comes 2 s in and 2 s before the turn back to the start; the turn itself at 8 s
  assert.deepEqual(jumps([4], 2, 10, 15).map((t) => +t.toFixed(3)), [2, 8, 14])
})

test('cuts are moved onto beats', () => {
  const beats = Array.from({ length: 40 }, (_, i) => i * 0.5)
  const s = matchBeats([3.1, 5.1, 9.1], beats, 2, 60, 20)
  for (const t of jumps([3.1, 5.1, 9.1], s, 60, 20)) assert.ok(Math.abs(t / 0.5 - Math.round(t / 0.5)) < 0.03)
  assert.ok(Math.abs(s - 2) <= 0.25)
  assert.equal(matchBeats([], [], 2, 60, 20), 2)
})
