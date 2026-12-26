import { useState } from 'react'
import { del, get, post, type Connection, type Platform } from '../api'
import { date, dateTime } from '../format'
import { Button, Confirm, Field, Loading, Notice, Panel, useAction, useLoad } from '../ui'

const names: Record<Platform, string> = { youtube: 'YouTube', instagram: 'Instagram' }
const what: Record<Platform, string> = {
  youtube: 'Reads views, watch time and retention of your own videos. It cannot upload or change anything.',
  instagram: 'Reads views, reach and watch time of your own reels. Needs a professional (Creator or Business) account.',
}

export default function Connections() {
  const { data, error, reload } = useLoad(() => get<Connection[]>('/connections'), 0)
  return (
    <div className="mx-auto max-w-3xl space-y-5">
      <div><h1>Connections</h1><p className="mt-1 text-soft">Optional. Everything except the numbers works without them. Logins are stored encrypted on this computer.</p></div>
      {error && <Notice tone="bad">{error}</Notice>}
      {!data && !error && <Loading />}
      {data?.map((c) => <Card key={c.platform} c={c} reload={reload} />)}
    </div>
  )
}

function Card({ c, reload }: { c: Connection; reload: () => Promise<void> }) {
  const name = names[c.platform]
  const { run, busy, error } = useAction()
  const [leaving, setLeaving] = useState(false)
  const [address, setAddress] = useState('')
  const [token, setToken] = useState('')
  const [account, setAccount] = useState('')
  const insta = c.platform === 'instagram'
  const pasted = insta && c.redirect_uri.startsWith('https://localhost') // nothing answers there, see below
  const login = () => run(async () => {
    const tab = pasted ? window.open('', '_blank') : null // opened now: after the request the browser would block it
    try {
      const { url } = await post<{ url: string }>(`/connections/${c.platform}/login`)
      if (tab) tab.location.href = url
      else location.href = url
    } catch (e) { tab?.close(); throw e }
  })
  const ok = c.connected && c.status === 'ok'
  return (
    <Panel title={name} note={what[c.platform]} actions={c.connected
      ? <Button small look="quiet" onClick={() => setLeaving(true)}>Disconnect</Button> : undefined}>
      <div className="space-y-4">
        {ok && <Notice tone="good">Connected as <strong>{c.account}</strong>.{c.expires_at && ` Renews by itself before ${date(c.expires_at)}.`}</Notice>}
        {c.connected && c.status === 'expired' && <Notice tone="bad">This connection has expired. Connect again to keep collecting numbers.</Notice>}
        {c.connected && c.error && <Notice tone="warn">{c.error}</Notice>}
        {c.retry_at && <Notice tone="warn">{name} asked for a pause. The next try is at {dateTime(c.retry_at)}.</Notice>}
        {!c.configured && (
          <Notice>Add the {name} app id and secret to the <code className="font-mono">.env</code> file and restart the app. The README explains each step. {insta && 'Or paste a token below.'}<br />
            Redirect address to enter there: <code className="font-mono text-sm wrap-anywhere">{c.redirect_uri}</code></Notice>
        )}
        {error && <Notice tone="bad">{error}</Notice>}
        {!ok && c.configured && <Button look="main" busy={busy} onClick={login}>Connect {name}</Button>}
        {!ok && c.configured && pasted && (
          <form className="space-y-2" onSubmit={(e) => { e.preventDefault(); void run(async () => { await post('/connections/instagram/code', { code: address }); setAddress(''); await reload() }) }}>
            <Field label="Address after logging in" help="After you allow access, the browser shows a page that cannot be opened. That is expected: copy its whole address and paste it here.">
              <input className="field" value={address} placeholder="https://localhost:8000/…?code=…" onChange={(e) => setAddress(e.target.value)} />
            </Field>
            <Button type="submit" small disabled={!address.trim() || busy}>Finish connecting</Button>
          </form>
        )}
        {!ok && insta && (
          <details>
            <summary className="text-soft hover:text-ink">Use a token from the Meta dashboard instead</summary>
            <form className="mt-3 space-y-2" onSubmit={(e) => { e.preventDefault(); void run(async () => { await post('/connections/instagram/token', { token, account }); setToken(''); setAccount(''); await reload() }) }}>
              <Field label="Access token"><input className="field" type="password" autoComplete="off" value={token} onChange={(e) => setToken(e.target.value)} /></Field>
              {token.trim().startsWith('EAA') && <Field label="Instagram account ID (the number next to the account on the Meta page)"><input className="field" inputMode="numeric" value={account} onChange={(e) => setAccount(e.target.value)} /></Field>}
              <Button type="submit" small disabled={token.trim().length < 20 || (token.trim().startsWith('EAA') && !/^\d+$/.test(account.trim())) || busy}>Save token</Button>
            </form>
          </details>
        )}
      </div>
      <Confirm open={leaving} onClose={() => setLeaving(false)} title={`Disconnect ${name}?`} action="Disconnect" onConfirm={async () => { await del(`/connections/${c.platform}`); await reload() }}>
        <p>The login is deleted from this computer. Numbers collected so far stay.</p>
      </Confirm>
    </Panel>
  )
}
