/** Fix the text and timing of single words. Saving does not align the song again. */
import { useEffect, useState } from 'react'
import { put, type Line, type Video, type Word, type Words } from '../api'
import { clockExact } from '../format'
import { Button, cx, Notice, useAction } from '../ui'

interface Props {
  video: Video; words: Words; from: number; to: number; play: (a: number, b: number) => void
  onDirty: (d: boolean) => void; onSaved: () => Promise<void>
}

const round = (n: number) => Math.max(0, Math.round(n * 1000) / 1000)

export default function WordsEditor({ video, words, from, to, play, onDirty, onSaved }: Props) {
  const [lines, setLines] = useState<Line[]>(words.lines)
  const [all, setAll] = useState(false)
  const { run, busy, error } = useAction()
  useEffect(() => setLines(words.lines), [words])
  const dirty = lines !== words.lines
  useEffect(() => onDirty(dirty), [dirty, onDirty])

  const setWords = (li: number, f: (w: Word[]) => Word[]) =>
    setLines((ls) => ls.map((l, i) => (i === li ? { ...l, words: f(l.words) } : l)).filter((l) => l.words.length))
  // an edited word has been looked at, so its flag goes away
  const edit = (li: number, wi: number, change: Partial<Word>) =>
    setWords(li, (ws) => ws.map((w, i) => (i === wi ? { ...w, ...change, low: false } : w)))
  const shift = (li: number, by: number) =>
    setWords(li, (ws) => ws.map((w) => ({ ...w, start: round(w.start + by), end: round(w.end + by) })))
  const add = (li: number, wi: number) => setWords(li, (ws) => {
    const w = ws[wi], mid = round((w.start + w.end) / 2)
    return [...ws.slice(0, wi), { ...w, end: mid }, { text: 'new', start: mid, end: w.end, conf: 1, low: false }, ...ws.slice(wi + 1)]
  })

  const flat = lines.flatMap((l) => l.words)
  const disorder = flat.find((w, i) => i > 0 && w.start < flat[i - 1].start)
  const visible = lines.map((l, li) => ({ l, li })).filter(({ l }) => all || (l.words[0].start < to && l.words.at(-1)!.end > from))
  const cell = 'num w-24 rounded border border-transparent bg-transparent px-2 py-1 font-mono text-sm hover:border-line focus:border-accent'

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-sm text-soft">Times are seconds in the song. Words marked <span className="text-warn">check</span> were hard to hear; play them to be sure.</p>
        <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={all} onChange={(e) => setAll(e.target.checked)} />Show the whole song</label>
      </div>
      {!visible.length && <p className="text-soft">There are no words in this part.</p>}
      <div className="max-h-[34rem] overflow-auto rounded-md border border-line">
        <table className="w-full text-left">
          <thead className="sticky top-0 z-10 bg-raised text-sm text-soft"><tr>
            <th className="px-3 py-2 font-normal">Word</th><th className="px-2 py-2 font-normal">Start</th><th className="px-2 py-2 font-normal">End</th><th className="px-2 py-2"><span className="sr-only">Actions</span></th>
          </tr></thead>
          {visible.map(({ l, li }) => (
            <tbody key={li}>
              <tr className="border-t border-line bg-page">
                <th colSpan={4} className="px-3 py-1.5 font-normal">
                  <span className="flex flex-wrap items-center gap-2 text-sm">
                    <Button small look="quiet" onClick={() => play(l.words[0].start - 0.2, l.words.at(-1)!.end + 0.2)} aria-label={`Play line: ${l.text}`}>▶ {clockExact(l.words[0].start)}</Button>
                    <span className="flex-1 text-soft">{l.words.map((w) => w.text).join(' ')}</span>
                    <span className="text-faint">Move line</span>
                    <Button small look="quiet" aria-label="Move line 50 ms earlier" onClick={() => shift(li, -0.05)}>−50 ms</Button>
                    <Button small look="quiet" aria-label="Move line 50 ms later" onClick={() => shift(li, 0.05)}>+50 ms</Button>
                  </span>
                </th>
              </tr>
              {l.words.map((w, wi) => (
                <tr key={wi} className={cx('border-t border-line/60', w.low && 'bg-warn/7')}>
                  <td className="px-1 py-0.5"><input className={cx(cell, 'w-40! font-sans!')} aria-label="Word" value={w.text} onChange={(e) => edit(li, wi, { text: e.target.value })} />{w.low && <span className="text-sm text-warn">check</span>}</td>
                  <td><input className={cx(cell, w === disorder && 'border-bad!')} type="number" step={0.01} min={0} aria-label={`Start of ${w.text}`} value={w.start} onChange={(e) => edit(li, wi, { start: round(Number(e.target.value)) })} /></td>
                  <td><input className={cell} type="number" step={0.01} min={0} aria-label={`End of ${w.text}`} value={w.end} onChange={(e) => edit(li, wi, { end: round(Number(e.target.value)) })} /></td>
                  <td className="pr-2 text-right whitespace-nowrap">
                    <Button small look="quiet" aria-label={`Play ${w.text}`} onClick={() => play(w.start, Math.max(w.end, w.start + 0.15))}>▶</Button>
                    <Button small look="quiet" aria-label={`Add a word after ${w.text}`} title="Add a word after this one" onClick={() => add(li, wi)}>+</Button>
                    <Button small look="quiet" aria-label={`Remove ${w.text}`} title="Remove this word" onClick={() => setWords(li, (ws) => ws.filter((_, i) => i !== wi))}>×</Button>
                  </td>
                </tr>
              ))}
            </tbody>
          ))}
        </table>
      </div>
      {disorder && <Notice tone="warn">“{disorder.text}” starts before the word in front of it. Times must go up.</Notice>}
      {error && <Notice tone="bad">{error}</Notice>}
      <div className="flex gap-2">
        <Button small look="main" busy={busy} disabled={!dirty || Boolean(disorder) || flat.some((w) => !w.text.trim())}
          onClick={() => run(async () => { await put(`/videos/${video.id}/words`, { lines: lines.map((l) => ({ words: l.words })) }); await onSaved() })}>Save timings</Button>
        <Button small disabled={!dirty || busy} onClick={() => setLines(words.lines)}>Undo changes</Button>
      </div>
    </div>
  )
}
