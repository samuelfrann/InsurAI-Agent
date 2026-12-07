import { useEffect, useState } from 'react'
import { authFetch } from '../lib/api'

const OPTIONS = [
  { id: 'refer', label: 'Refer to investigation', solid: true },
  { id: 'request_documents', label: 'Request documents' },
  { id: 'proceed', label: 'Proceed with claim' },
]

function when(ts) {
  return new Date(ts).toLocaleString('en-GB', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
}

/**
 * The operator's decision on an assessed claim. Every decision is written to
 * the audit trail; a new decision is added on top, nothing is overwritten.
 * Proceeding on a flagged (medium/high) claim needs a reason.
 */
export default function DecisionBar({ threadId, riskLevel, onRecorded, compact = false }) {
  const [current, setCurrent] = useState(null)
  const [choosing, setChoosing] = useState(null) // decision id awaiting a note
  const [note, setNote] = useState('')
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')

  const flagged = ['HIGH', 'MEDIUM'].includes((riskLevel || '').toUpperCase())

  useEffect(() => {
    setCurrent(null); setChoosing(null); setNote(''); setError('')
    if (!threadId) return
    authFetch(`/fraud/sessions/${threadId}/decision`)
      .then(r => r.ok ? r.json() : { decision: null })
      .then(d => setCurrent(d.decision))
      .catch(() => {})
  }, [threadId])

  async function submit(decision, text) {
    setSaving(true); setError('')
    try {
      const res = await authFetch(`/fraud/sessions/${threadId}/decision`, {
        method: 'POST',
        body: JSON.stringify({ decision, note: text || '' }),
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) { setError(typeof data.detail === 'string' ? data.detail : 'Could not record the decision.'); return }
      setCurrent(data.decision); setChoosing(null); setNote('')
      onRecorded?.()
    } catch {
      setError('Could not reach the server.')
    } finally {
      setSaving(false)
    }
  }

  const needsNote = id => id === 'proceed' && flagged

  return (
    <section aria-label="Your decision" className="flex flex-col gap-3" style={compact ? {} : { borderTop: '1px solid var(--ink)', paddingTop: 16 }}>
      {!compact && (
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="eyebrow" style={{ margin: 0 }}>Your decision</h2>
          <span style={{ fontSize: 12.5, color: 'var(--muted)' }}>Recorded in the audit trail</span>
        </div>
      )}

      {current && (
        <div style={{ padding: '10px 12px', border: '1px solid var(--line)', background: 'var(--surface)', fontSize: 13.5 }}>
          <strong style={{ fontWeight: 600 }}>{current.summary}</strong>
          <span style={{ color: 'var(--muted)' }}> · {current.username} · {when(current.created_at)}</span>
          {current.details?.note && <p style={{ margin: '4px 0 0', color: 'var(--ink-2)' }}>“{current.details.note}”</p>}
        </div>
      )}

      {choosing ? (
        <form onSubmit={e => { e.preventDefault(); submit(choosing, note) }} className="flex flex-col gap-2">
          <label htmlFor="decision-note" style={{ fontSize: 13, fontWeight: 500 }}>
            {needsNote(choosing)
              ? 'Why are you proceeding with a claim the model flagged? (required)'
              : 'Note for the record (optional)'}
          </label>
          <textarea
            id="decision-note" rows={2} autoFocus value={note} maxLength={1000}
            onChange={e => setNote(e.target.value)}
            className="focus:[border-color:var(--accent)] outline-none"
            style={{ font: 'inherit', fontSize: 14, padding: '8px 10px', borderRadius: 4, border: '1px solid var(--line-strong)', background: 'var(--surface)', color: 'var(--ink)', resize: 'vertical' }}
          />
          <div className="flex flex-wrap gap-2">
            <button type="submit" className="btn-solid" disabled={saving || (needsNote(choosing) && !note.trim())}>
              {saving ? 'Saving…' : `Confirm: ${OPTIONS.find(o => o.id === choosing).label.toLowerCase()}`}
            </button>
            <button type="button" className="btn-outline" onClick={() => { setChoosing(null); setNote(''); setError('') }}>Cancel</button>
          </div>
        </form>
      ) : (
        <div className="flex flex-wrap gap-2">
          {OPTIONS.map(o => (
            <button
              key={o.id}
              className={o.solid ? 'btn-solid' : 'btn-outline'}
              disabled={saving || !threadId}
              onClick={() => setChoosing(o.id)}
            >
              {o.label}
            </button>
          ))}
        </div>
      )}

      <div role="alert" aria-live="assertive">
        {error && <p style={{ margin: 0, padding: '8px 12px', borderRadius: 4, background: 'var(--danger-bg)', color: 'var(--danger)', fontSize: 13.5 }}>{error}</p>}
      </div>
      <p style={{ margin: 0, color: 'var(--muted)', fontSize: 12.5 }}>
        InsurAI holds no authority on this claim. The decision is yours, and it's recorded in the audit trail.
      </p>
    </section>
  )
}
