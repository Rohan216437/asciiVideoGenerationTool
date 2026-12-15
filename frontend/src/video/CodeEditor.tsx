/** A textarea on top of its own highlighted text, in the colours of the chosen style. */
import { useMemo, type ReactNode } from 'react'
import type { Theme } from '../api'

const token = /(#.*)|("""[\s\S]*?"""|"[^"\n]*"|'[^'\n]*')|\b(def|return|while|for|in|if|else|elif|import|from|as|with|not|and|or|None|True|False|lambda|pass)\b|\b(\d[\d_.]*)\b|\b([A-Za-z_]\w*)(?=\()/g

function highlight(code: string, theme: Theme): ReactNode[] {
  const kinds = ['comment', 'string', 'keyword', 'number', 'function']
  const out: ReactNode[] = []
  let last = 0
  for (const m of code.matchAll(token)) {
    out.push(code.slice(last, m.index))
    const kind = kinds[m.slice(1).findIndex((g) => g !== undefined)]
    out.push(<span key={m.index} style={{ color: theme[kind], fontStyle: kind === 'comment' ? 'italic' : undefined }}>{m[0]}</span>)
    last = m.index + m[0].length
  }
  out.push(code.slice(last), '\n')
  return out
}

export default function CodeEditor({ value, onChange, theme }: { value: string; onChange: (v: string) => void; theme: Theme }) {
  const colored = useMemo(() => highlight(value, theme), [value, theme])
  const text = 'm-0 p-4 font-mono text-[13px] leading-5 whitespace-pre [tab-size:4]'
  return (
    <div className="max-h-[34rem] overflow-auto rounded-md border border-line" style={{ background: theme.background, color: theme.name }}>
      <div className="relative w-max min-w-full">
        <pre aria-hidden className={text}>{colored}</pre>
        <textarea aria-label="Code panel text" spellCheck={false} autoCapitalize="off" autoCorrect="off" value={value} wrap="off"
          className={`${text} absolute inset-0 size-full resize-none overflow-hidden bg-transparent text-transparent`} style={{ caretColor: '#fff' }}
          onChange={(e) => onChange(e.target.value)} />
      </div>
    </div>
  )
}
