import { useEffect, useMemo, useState } from 'react'
import { useNavigate, useOutletContext } from 'react-router-dom'
import { authFetch, getUser } from '../lib/api'

const PAGE = 100

const FILTERS = [
  { id: '', label: 'All' },
  { id: 'decision', label: 'Decisions' },
  { id: 'assessment', label: 'Assessments' },
  { id: 'document', label: 'Documents' },
  { id: 'agent', label: 'Agent' },
  { id: 'session', label: 'Conversations' },
  { id: 'auth', label: 'Sign-ins' },
]

const CATEGORY_LABEL = {
  decision: 'Decision', assessment: 'Assessment', document: 'Document',
  agent: 'Agent', session: 'Conversation', auth: 'Sign-in',
}

function fmt(ts) {
  return new Date(ts).toLocaleString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit', second: '2-digit' })
}

function toCsv(rows) {
  const cell = v => `"${String(v ?? '').replace(/"/g, '""')}"`
  const head = ['time_utc', 'user', 'category', 'action', 'summary', 'note', 'claim_or_conversation_id']
  const lines = rows.map(e => [e.created_at, e.username, e.category, e.action, e.summary, e.details?.note || '', e.thread_id || ''].map(cell).join(','))
  return [head.join(','), ...lines].join('\n')
}

export default function AuditTrail() {
  const navigate = useNavigate()
  const { setCurrentThreadId } = useOutletContext()
  const isAdmin = getUser() === 'admin'
  const [category, setCategory] = useState('')
  const [events, setEvents] = useState([])
  const [state, setState] = useState('loading') // loading | ready | error
  const [more, setMore] = useState(false)
  const [loadingMore, setLoadingMore] = useState(false)
  const [query, setQuery] = useState('')

  function fetchPage(beforeId) {
    const qs = new URLSearchParams({ limit: String(PAGE) })
    if (category) qs.set('category', category)
    if (beforeId) qs.set('before_id', String(beforeId))
    return authFetch(`/audit?${qs}`).then(r => { if (!r.ok) throw new Error(); return r.json() })
  }

  function load() {
    setState('loading')
    fetchPage()
      .then(d => { setEvents(d); setMore(d.length === PAGE); setState('ready') })
      .catch(() => setState('error'))
  }
  useEffect(load, [category])

  function loadOlder() {
    if (!events.length) return
    setLoadingMore(true)
    fetchPage(events[events.length - 1].id)
      .then(d => { setEvents(prev => [...prev, ...d]); setMore(d.length === PAGE) })
      .catch(() => {})
      .finally(() => setLoadingMore(false))
  }

  const q = query.trim().toLowerCase()
  const shown = useMemo(() => !q ? events : events.filter(e =>
    `${e.summary} ${e.username} ${e.details?.note || ''} ${e.thread_id || ''}`.toLowerCase().includes(q)
  ), [events, q])

  function openTarget(e) {
    if (!e.thread_id) return
    if (e.thread_id.startsWith('fraud_')) navigate(`/fraud/${e.thread_id}`)
    else { setCurrentThreadId(e.thread_id); navigate('/chat') }
  }

  function exportCsv() {
    const blob = new Blob([toCsv(shown)], { type: 'text/csv;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `insurai-audit-${new Date().toISOString().slice(0, 10)}.csv`
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="flex flex-col min-h-full">
      <section className="px-4 md:px-10 pt-6 md:pt-8 pb-5 md:pb-6" style={{ borderBottom: '1px solid var(--line)' }}>
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="flex flex-col gap-2 min-w-0">
            <div className="eyebrow">Audit trail</div>
            <h1 className="serif" style={{ margin: 0, fontSize: 'clamp(26px, 3.2vw, 36px)', fontWeight: 500, lineHeight: 1.12, letterSpacing: '-0.015em' }}>
              Everything that happened, in order
            </h1>
            <span style={{ color: 'var(--muted)', maxWidth: 680 }}>
              Every sign-in, upload, assessment, agent answer and decision is recorded here. Entries can't be edited or deleted.
              {isAdmin ? ' As admin, you see every user.' : ''}
            </span>
          </div>
          <button className="btn-outline" onClick={exportCsv} disabled={!shown.length}>Export CSV</button>
        </div>
      </section>

      <div className="flex-1 px-4 md:px-10 py-6">
        <div className="max-w-[1100px] flex flex-col gap-5">
          {/* Filters */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div role="radiogroup" aria-label="Filter by type" className="flex flex-wrap gap-1.5">
              {FILTERS.map(f => (
                <button
                  key={f.id || 'all'}
                  role="radio"
                  aria-checked={category === f.id}
                  onClick={() => setCategory(f.id)}
                  style={{
                    height: 34, padding: '0 12px', borderRadius: 999, font: 'inherit', fontSize: 13, cursor: 'pointer',
                    border: `1px solid ${category === f.id ? 'var(--ink)' : 'var(--line-strong)'}`,
                    background: category === f.id ? 'var(--ink)' : 'transparent',
                    color: category === f.id ? 'var(--paper)' : 'var(--ink)',
                  }}
                >
                  {f.label}
                </button>
              ))}
            </div>
            <div style={{ width: 'min(100%, 280px)' }}>
              <label htmlFor="audit-search" className="sr-only">Search the audit trail</label>
              <input
                id="audit-search" type="search" value={query} onChange={e => setQuery(e.target.value)}
                placeholder="Search entries…"
                className="w-full outline-none focus:[border-color:var(--accent)]"
                style={{ height: 38, padding: '0 12px', borderRadius: 4, border: '1px solid var(--line-strong)', background: 'var(--surface)', color: 'var(--ink)', font: 'inherit' }}
              />
            </div>
          </div>

          {state === 'loading' && (
            <p role="status" className="flex items-center gap-2.5" style={{ color: 'var(--muted)' }}>
              <span className="step-pulse" aria-hidden="true" /> Loading…
            </p>
          )}
          {state === 'error' && (
            <div className="flex flex-wrap items-center gap-3" style={{ color: 'var(--danger)' }}>
              Could not load the audit trail. Is the API running?
              <button className="btn-outline" onClick={load}>Try again</button>
            </div>
          )}

          {state === 'ready' && (
            shown.length === 0 ? (
              <p style={{ color: 'var(--ink-2)' }}>{q ? `No entries match “${query}”.` : 'Nothing recorded yet.'}</p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full" style={{ borderCollapse: 'collapse', fontSize: 13.5, minWidth: 720 }}>
                  <thead>
                    <tr style={{ borderBottom: '1px solid var(--ink)' }}>
                      {['Time', 'User', 'Type', 'What happened', ''].map((h, i) => (
                        <th key={i} scope="col" className="eyebrow text-left" style={{ padding: '8px 12px 8px 0', fontWeight: 500 }}>{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {shown.map(e => (
                      <tr key={e.id} style={{ borderBottom: '1px solid var(--line-soft)', verticalAlign: 'top' }}>
                        <td className="mono" style={{ padding: '10px 12px 10px 0', fontSize: 12.5, color: 'var(--muted)', whiteSpace: 'nowrap' }}>{fmt(e.created_at)}</td>
                        <td style={{ padding: '10px 12px 10px 0', whiteSpace: 'nowrap' }}>{e.username}</td>
                        <td style={{ padding: '10px 12px 10px 0', whiteSpace: 'nowrap', color: 'var(--ink-2)' }}>{CATEGORY_LABEL[e.category] || e.category}</td>
                        <td style={{ padding: '10px 12px 10px 0' }}>
                          <span style={{ fontWeight: e.category === 'decision' ? 600 : 400 }}>{e.summary}</span>
                          {e.details?.note && <span className="block" style={{ color: 'var(--ink-2)' }}>“{e.details.note}”</span>}
                          {e.category === 'agent' && e.details?.checks?.length > 0 && (
                            <span className="block" style={{ fontSize: 12.5, color: 'var(--muted)' }}>{e.details.checks.join(' · ')}</span>
                          )}
                        </td>
                        <td style={{ padding: '10px 0', whiteSpace: 'nowrap', textAlign: 'right' }}>
                          {e.thread_id && e.action !== 'deleted' && (
                            <button
                              onClick={() => openTarget(e)}
                              style={{ border: 0, background: 'transparent', padding: 0, font: 'inherit', fontSize: 13, color: 'var(--accent)', cursor: 'pointer' }}
                            >
                              {e.thread_id.startsWith('fraud_') ? 'Open claim' : 'Open chat'}
                            </button>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )
          )}

          {state === 'ready' && more && !q && (
            <button className="btn-outline self-start" onClick={loadOlder} disabled={loadingMore}>
              {loadingMore ? 'Loading…' : 'Load older entries'}
            </button>
          )}
        </div>
      </div>
    </div>
  )
}
