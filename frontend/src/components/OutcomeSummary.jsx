import { riskOf } from '../lib/labels'

// What happened to each claim, in plain words. Colours are fixed status colours
// (the same in both themes) and always sit next to their label.
export const OUTCOMES = [
  { key: 'refer',   label: 'Refer to investigation', color: '#dc3c3d', help: 'Serious warning signs. Send to investigators.' },
  { key: 'review',  label: 'Review before paying',   color: '#fbb315', help: 'Some risk. Someone should check before paying.' },
  { key: 'clear',   label: 'No red flags found',     color: '#0aac23', help: 'Nothing suspicious. Process normally.' },
  { key: 'pending', label: 'Not scored yet',         color: '#8C887F', help: 'Waiting for the policy schedule.' },
]

export function outcomeOf(title) {
  const r = riskOf(title)
  return r === 'HIGH' ? 'refer' : r === 'MEDIUM' ? 'review' : r ? 'clear' : 'pending'
}

/** A plain sentence and one tile per outcome, for a list of fraud assessments. */
export default function OutcomeSummary({ claims, lead = 'So far' }) {
  const counts = { refer: 0, review: 0, clear: 0, pending: 0 }
  claims.forEach(s => { counts[outcomeOf(s.title)]++ })
  const n = claims.length
  const shown = OUTCOMES.filter(o => o.key !== 'pending' || counts.pending > 0)
  const plural = (k, word) => `${k} ${word}${k === 1 ? '' : 's'}`
  const summary = n === 0
    ? 'No claims checked yet.'
    : `${plural(n, 'claim')} checked. ` + [
        counts.refer && `${counts.refer} referred to investigation`,
        counts.review && `${counts.review} to review before paying`,
        counts.clear && `${counts.clear} with no red flags`,
        counts.pending && `${counts.pending} not scored yet`,
      ].filter(Boolean).join(', ') + '.'

  return (
    <section aria-label="Outcomes" className="flex flex-col gap-4">
      <p className="serif" style={{ margin: 0, fontSize: 21, lineHeight: 1.35 }}>
        <span style={{ color: 'var(--muted)' }}>{lead}: </span>{summary}
      </p>
      <div className={`grid gap-px grid-cols-2 ${shown.length === 4 ? 'lg:grid-cols-5' : 'lg:grid-cols-4'}`} style={{ background: 'var(--line)', border: '1px solid var(--line)' }}>
        {[{ key: 'total', label: 'Claims checked', help: 'Every assessment started.' }, ...shown].map(o => (
          <div key={o.key} className="flex flex-col gap-1" style={{ background: 'var(--surface)', padding: '14px 16px' }}>
            <span className="flex items-center gap-2" style={{ fontSize: 13.5, fontWeight: 500 }}>
              {o.color && <span aria-hidden="true" style={{ width: 10, height: 10, borderRadius: 2, background: o.color, flex: 'none' }} />}
              {o.label}
            </span>
            <span className="serif" style={{ fontSize: 30, lineHeight: 1.1 }}>{o.key === 'total' ? n : counts[o.key]}</span>
            <span style={{ fontSize: 12.5, color: 'var(--muted)' }}>{o.help}</span>
          </div>
        ))}
      </div>
    </section>
  )
}
