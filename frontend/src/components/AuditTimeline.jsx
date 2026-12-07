import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { authFetch } from '../lib/api'

export function formatAuditTime(ts, withDate = false) {
  const d = new Date(ts)
  return withDate
    ? d.toLocaleString('en-GB', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
    : d.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' })
}

// Categories worth a stronger marker on the timeline
const EMPHASIS = { decision: 'var(--ink)', assessment: 'var(--accent)' }

/** Audit events for one claim, oldest first, as a vertical timeline. */
export default function AuditTimeline({ threadId, refreshKey = 0 }) {
  const [events, setEvents] = useState(null)

  useEffect(() => {
    if (!threadId) { setEvents([]); return }
    authFetch(`/audit?thread_id=${encodeURIComponent(threadId)}&limit=100`)
      .then(r => r.ok ? r.json() : [])
      .then(d => setEvents(Array.isArray(d) ? [...d].reverse() : []))
      .catch(() => setEvents([]))
  }, [threadId, refreshKey])

  const multiDay = events && events.length > 1 &&
    new Date(events[0].created_at).toDateString() !== new Date(events[events.length - 1].created_at).toDateString()

  return (
    <section aria-label="Audit trail for this claim" className="flex flex-col gap-3">
      <div className="flex flex-wrap items-baseline justify-between gap-2 pb-2" style={{ borderBottom: '1px solid var(--ink)' }}>
        <h2 className="eyebrow" style={{ margin: 0 }}>Audit trail</h2>
        <Link to="/audit" style={{ fontSize: 13, color: 'var(--accent)' }}>Full log</Link>
      </div>
      {events === null ? (
        <p style={{ margin: 0, color: 'var(--muted)', fontSize: 13 }}>Loading…</p>
      ) : events.length === 0 ? (
        <p style={{ margin: 0, color: 'var(--muted)', fontSize: 13 }}>Nothing recorded for this claim yet.</p>
      ) : (
        <ol style={{ listStyle: 'none', margin: 0, padding: 0, borderLeft: '1px solid var(--line-strong)' }} className="flex flex-col">
          {events.map(e => (
            <li key={e.id} className="relative flex flex-col gap-0.5" style={{ padding: '0 0 14px 16px', fontSize: 13.5 }}>
              <span
                aria-hidden="true"
                style={{ position: 'absolute', left: -4, top: 6, width: 7, height: 7, borderRadius: '50%', background: EMPHASIS[e.category] || 'var(--line-strong)' }}
              />
              <span className="mono" style={{ fontSize: 12, color: 'var(--muted)' }}>
                {formatAuditTime(e.created_at, multiDay)} · {e.username}
              </span>
              <span style={{ fontWeight: e.category === 'decision' ? 600 : 400 }}>{e.summary}</span>
              {e.details?.note && <span style={{ color: 'var(--ink-2)' }}>“{e.details.note}”</span>}
            </li>
          ))}
        </ol>
      )}
    </section>
  )
}
