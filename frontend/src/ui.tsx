/** Small shared building blocks. */
import { useCallback, useEffect, useRef, useState, type ButtonHTMLAttributes, type ReactNode } from 'react'
import type { Status } from './api'
import { statusText } from './format'

export const cx = (...parts: (string | false | null | undefined)[]) => parts.filter(Boolean).join(' ')

const looks = {
  main: 'bg-accent text-page font-semibold enabled:hover:brightness-110',
  plain: 'bg-raised border border-line enabled:hover:border-faint',
  quiet: 'text-soft enabled:hover:text-ink enabled:hover:bg-raised',
  danger: 'border border-bad/50 text-bad enabled:hover:bg-bad/10',
}
export const buttonClass = (look: keyof typeof looks = 'plain', small = false) =>
  cx('inline-flex items-center justify-center gap-2 rounded-md whitespace-nowrap transition-colors disabled:opacity-45',
    small ? 'px-2.5 py-1 text-sm' : 'px-4 py-2', looks[look])

export function Button({ look = 'plain', small, busy, className, children, ...rest }:
  ButtonHTMLAttributes<HTMLButtonElement> & { look?: keyof typeof looks; small?: boolean; busy?: boolean }) {
  return (
    <button type="button" {...rest} disabled={rest.disabled || busy} className={cx(buttonClass(look, small), className)}>
      {busy && <Spinner />}{children}
    </button>
  )
}

export const Spinner = () => (
  <span aria-hidden className="inline-block size-3.5 animate-spin rounded-full border-2 border-current border-t-transparent" />
)

export function Panel({ title, note, actions, children, className }:
  { title?: ReactNode; note?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={cx('min-w-0 rounded-lg border border-line bg-panel', className)}>
      {(title || actions) && (
        <header className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 px-5 pt-4">
          <div>{title && <h2>{title}</h2>}{note && <p className="text-sm text-soft">{note}</p>}</div>
          {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
        </header>
      )}
      <div className="p-5 empty:p-2">{children}</div>
    </section>
  )
}

const tones = {
  bad: ['border-bad/45 bg-bad/10', 'text-bad', '✕'],
  warn: ['border-warn/40 bg-warn/10', 'text-warn', '!'],
  good: ['border-good/40 bg-good/10', 'text-good', '✓'],
  info: ['border-line bg-raised', 'text-soft', 'i'],
} as const

export function Notice({ tone = 'info', children, action }:
  { tone?: keyof typeof tones; children: ReactNode; action?: ReactNode }) {
  const [box, ink, mark] = tones[tone]
  return (
    <div role={tone === 'bad' ? 'alert' : 'status'} className={cx('flex items-start gap-3 rounded-md border px-4 py-3', box)}>
      <span aria-hidden className={cx('font-mono font-bold', ink)}>{mark}</span>
      <div className="min-w-0 flex-1 wrap-anywhere">{children}</div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  )
}

export function Field({ label, help, children }: { label: string; help?: ReactNode; children: ReactNode }) {
  return (
    <label className="block">
      <span className="mb-1 block font-medium">{label}</span>
      {children}
      {help && <span className="mt-1 block text-sm text-soft">{help}</span>}
    </label>
  )
}

const statusTone: Record<Status, string> = {
  queued: 'text-soft', downloading: 'text-accent', analyzing: 'text-accent', awaiting_clip: 'text-warn',
  rendering: 'text-accent', ready: 'text-good', published: 'text-ink', failed: 'text-bad',
}
export const isBusy = (s: Status) => s === 'queued' || s === 'downloading' || s === 'analyzing' || s === 'rendering'

export const StatusLabel = ({ status }: { status: Status }) => (
  <span className={cx('inline-flex items-center gap-2 whitespace-nowrap font-mono text-[13px]', statusTone[status])}>
    <span aria-hidden className={cx('size-2 rounded-full bg-current', isBusy(status) && 'animate-pulse')} />
    {statusText[status]}
  </span>
)

export const Meter = ({ value, label }: { value: number; label: string }) => (
  <div role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(value * 100)}
    className="h-1.5 overflow-hidden rounded-full bg-raised">
    <div className="h-full rounded-full bg-accent transition-[width] duration-300" style={{ width: `${value * 100}%` }} />
  </div>
)

export function Dialog({ open, onClose, title, children }:
  { open: boolean; onClose: () => void; title: string; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const d = ref.current
    if (open && !d?.open) d?.showModal()
    if (!open && d?.open) d.close()
  }, [open])
  return (
    <dialog ref={ref} onClose={onClose} aria-label={title}
      className="m-auto w-[min(34rem,calc(100vw-2rem))] rounded-lg border border-line bg-panel p-6 text-ink">
      {open && <><h2 className="mb-3 text-base">{title}</h2>{children}</>}
    </dialog>
  )
}

export function Confirm({ open, onClose, title, children, action, onConfirm, danger }: {
  open: boolean; onClose: () => void; title: string; children: ReactNode; action: string
  onConfirm: () => Promise<unknown>; danger?: boolean
}) {
  const { run, busy, error } = useAction()
  return (
    <Dialog open={open} onClose={onClose} title={title}>
      <div className="space-y-3 text-soft">{children}</div>
      {error && <div className="mt-4"><Notice tone="bad">{error}</Notice></div>}
      <div className="mt-6 flex justify-end gap-2">
        <Button onClick={onClose}>Cancel</Button>
        <Button look={danger ? 'danger' : 'main'} busy={busy}
          onClick={() => run(async () => { await onConfirm(); onClose() })}>{action}</Button>
      </div>
    </Dialog>
  )
}

/** Runs a request, remembers whether it is busy and what went wrong. */
export function useAction() {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const run = useCallback(async (f: () => Promise<unknown>) => {
    setBusy(true)
    setError('')
    try {
      await f()
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }, [])
  return { run, busy, error, setError }
}

/** Loads something, again whenever `key` changes. The old value stays while the new one loads. */
export function useLoad<T>(load: () => Promise<T>, key: unknown) {
  const [data, setData] = useState<T>()
  const [error, setError] = useState('')
  const latest = useRef(load)
  latest.current = load
  const turn = useRef(0)
  const reload = useCallback(async () => {
    const mine = ++turn.current
    try {
      const value = await latest.current()
      if (mine === turn.current) { setData(value); setError('') }
    } catch (e) {
      if (mine === turn.current) setError(e instanceof Error ? e.message : String(e))
    }
  }, [])
  useEffect(() => { void reload(); return () => { turn.current++ } }, [key, reload])
  return { data, error, reload, setData }
}

export function useDebounced<T>(value: T, ms: number): T {
  const [v, set] = useState(value)
  useEffect(() => {
    const t = setTimeout(() => set(value), ms)
    return () => clearTimeout(t)
  }, [value, ms])
  return v
}

export async function copyText(text: string) {
  if (navigator.clipboard) return navigator.clipboard.writeText(text)
  throw new Error('This browser does not allow copying here. Select the text and copy it by hand.')
}

export const Loading = ({ what = 'Loading' }: { what?: string }) => (
  <p className="flex items-center gap-3 py-10 text-soft"><Spinner />{what}…</p>
)
