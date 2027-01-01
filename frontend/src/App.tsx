import { Link, NavLink, Outlet, useLocation } from 'react-router'
import { get, type Connection, type SystemInfo } from './api'
import { useLive } from './live'
import { cx, Notice, useLoad } from './ui'

const tabs = [['/', 'Videos'], ['/new', 'New video'], ['/words', 'Word art'], ['/lyric-code', 'Lyric code'], ['/channel', 'Channel'], ['/connections', 'Connections'], ['/settings', 'Settings']] as const
const names = { youtube: 'YouTube', instagram: 'Instagram' }

export default function App() {
  const { online, jobs } = useLive()
  const { pathname } = useLocation()
  const waiting = Object.values(jobs).some((j) => j.status === 'queued')
  // checked again on every page change, and when work is piling up
  const { data: system } = useLoad(() => get<SystemInfo>('/system'), `${pathname} ${waiting} ${online}`)
  const { data: connections } = useLoad(() => get<Connection[]>('/connections'), `${pathname} ${online}`)
  const running = Object.values(jobs).filter((j) => j.status === 'running').length
  const state = !online ? ['text-bad', 'not connected'] : system && !system.worker ? ['text-bad', 'worker stopped']
    : running ? ['text-good', `running · ${running} ${running === 1 ? 'job' : 'jobs'}`] : ['text-good', 'idle']

  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-20 border-b border-line bg-panel">
        <div className="mx-auto flex max-w-[1240px] flex-wrap items-stretch gap-x-4 px-5">
          <Link to="/" className="flex items-center py-3 font-mono font-bold tracking-tight">
            ascii lyric studio
          </Link>
          <nav aria-label="Pages" className="order-3 -mx-1 flex w-full overflow-x-auto sm:order-none sm:w-auto">
            {tabs.map(([to, label]) => (
              <NavLink key={to} to={to} end={to === '/'} className={({ isActive }) => cx(
                'flex items-center border-b-2 px-2.5 py-3 whitespace-nowrap',
                isActive ? 'border-accent text-ink' : 'border-transparent text-soft hover:text-ink')}>{label}</NavLink>
            ))}
          </nav>
          <p className={cx('ml-auto flex items-center font-mono text-[13px]', state[0])}>{state[1]}</p>
        </div>
      </header>

      <main className="mx-auto max-w-[1240px] px-5 pt-6 pb-20">
        <div className="space-y-3 not-empty:mb-6">
          {!online && <Notice tone="bad">The app is not answering. Start it again in the terminal with <code className="font-mono">asciivid up</code>; this page reconnects by itself.</Notice>}
          {online && system && !system.worker && (
            <Notice tone="bad">The worker is not running, so nothing will be processed. Start the app with <code className="font-mono">asciivid up</code>, or start <code className="font-mono">asciivid worker</code> next to the server.</Notice>
          )}
          {system && !system.handle_set && pathname !== '/settings' && (
            <Notice tone="warn" action={<Link className="text-accent underline" to="/settings">Set handle</Link>}>
              Your Instagram handle is not set yet. Videos would show “@yourhandle”.
            </Notice>
          )}
          {connections?.filter((c) => c.connected && (c.status === 'expired' || c.expiring)).map((c) => (
            <Notice key={c.platform} tone={c.status === 'expired' ? 'bad' : 'warn'}
              action={pathname !== '/connections' && <Link className="text-accent underline" to="/connections">Fix it</Link>}>
              {c.status === 'expired'
                ? `The ${names[c.platform]} connection has expired. New numbers stop until you connect again.`
                : `The ${names[c.platform]} connection expires within a week and could not be renewed yet.`}
            </Notice>
          ))}
        </div>
        <Outlet />
      </main>
    </div>
  )
}
