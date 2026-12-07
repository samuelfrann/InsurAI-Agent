import DecisionBar from './DecisionBar'

const TONE = {
  refer: { color: 'var(--raise)', border: 'var(--raise)', bg: 'var(--danger-bg)' },
  review: { color: 'var(--warning)', border: 'var(--warning)', bg: 'var(--warning-bg)' },
  normal: { color: 'var(--ok)', border: 'var(--line-strong)', bg: 'var(--surface)' },
  pending: { color: 'var(--ink-2)', border: 'var(--line)', bg: 'var(--surface)' },
}

/**
 * The answer first: one outcome for the claim (any High check → refer; otherwise
 * the model score), the main reason, up to two supporting reasons, and the
 * operator's decision buttons.
 */
export default function VerdictCard({ verdict, threadId, riskLevel, assessed, onRecorded }) {
  if (!verdict) return null
  const t = TONE[verdict.outcome] || TONE.pending
  return (
    <section aria-label="Verdict" className="flex flex-col gap-4"
      style={{ padding: 'clamp(18px, 2.5vw, 26px)', borderRadius: 6, border: `1px solid ${t.border}`, background: t.bg }}>
      <div className="flex flex-col gap-2">
        <span className="eyebrow">Verdict</span>
        <h2 className="serif" style={{ margin: 0, fontSize: 'clamp(26px, 3vw, 34px)', fontWeight: 500, lineHeight: 1.1, color: t.color }}>
          {verdict.label}
        </h2>
        <p style={{ margin: 0, fontSize: 16, lineHeight: 1.5 }}>{verdict.reason}</p>
        {verdict.supporting?.length > 0 && (
          <p style={{ margin: 0, fontSize: 14, color: 'var(--ink-2)' }}>{verdict.supporting.join(' · ')}</p>
        )}
        {verdict.status_line && (
          <p style={{ margin: 0, fontSize: 14, color: 'var(--ink-2)' }}><span style={{ color: 'var(--muted)' }}>Model: </span>{verdict.status_line}</p>
        )}
      </div>
      {assessed ? (
        <DecisionBar threadId={threadId} riskLevel={verdict.outcome === 'refer' ? 'HIGH' : riskLevel} onRecorded={onRecorded} compact />
      ) : (
        <p style={{ margin: 0, fontSize: 13.5, color: 'var(--muted)' }}>Run the assessment to record a decision.</p>
      )}
    </section>
  )
}
