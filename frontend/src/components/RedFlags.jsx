import { useState } from 'react'

const LEVELS = {
  high: { label: 'High', color: 'var(--raise)', fill: 'var(--raise)' },
  medium: { label: 'Medium', color: 'var(--warning)', fill: 'var(--risk-soft)' },
  info: { label: 'Note', color: 'var(--ink-2)', fill: 'var(--line-strong)' },
}

function FlagList({ flags }) {
  return (
    <ol style={{ listStyle: 'none', margin: 0, padding: 0 }} className="flex flex-col">
      {flags.map((f, i) => {
        const lv = LEVELS[f.level] || LEVELS.info
        return (
          <li key={i} className="grid gap-3 py-2.5" style={{ gridTemplateColumns: '64px minmax(0,1fr)', borderBottom: '1px solid var(--line-soft)', fontSize: 13.5 }}>
            <span className="flex items-center gap-1.5" style={{ color: lv.color, fontWeight: 500, fontSize: 12.5 }}>
              <span aria-hidden="true" style={{ width: 8, height: 8, background: lv.fill }} />{lv.label}
            </span>
            <span>
              <strong style={{ fontWeight: 600 }}>{f.title}.</strong> {f.detail}
              {f.ref && <span className="mono" style={{ fontSize: 11.5, color: 'var(--muted)' }}> · {f.ref}</span>}
            </span>
          </li>
        )
      })}
    </ol>
  )
}

function Fold({ label, count, children }) {
  const [open, setOpen] = useState(false)
  if (!count) return null
  return (
    <div>
      <button type="button" onClick={() => setOpen(o => !o)} aria-expanded={open}
        className="flex items-center gap-2" style={{ minHeight: 40, border: 0, background: 'transparent', padding: 0, font: 'inherit', fontSize: 13.5, color: 'var(--accent)', cursor: 'pointer' }}>
        <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" aria-hidden="true"
          style={{ transform: open ? 'rotate(90deg)' : 'none', transition: 'transform .15s' }}><path d="M9 6l6 6-6 6" /></svg>
        {label} ({count})
      </button>
      {open && children}
    </div>
  )
}

/**
 * Rule-based checks on the claim documents and photos. Signals for review, never
 * verdicts. High checks are always shown; Medium and Notes are folded away.
 * `embedded` drops the heading when it sits inside a page Section.
 */
export default function RedFlags({ caseFile, embedded = false }) {
  if (!caseFile) return null
  const flags = caseFile.red_flags || []
  const high = flags.filter(f => f.level === 'high')
  const medium = flags.filter(f => f.level === 'medium')
  const notes = flags.filter(f => f.level !== 'high' && f.level !== 'medium')

  return (
    <section aria-label="Checks on the claim" className="flex flex-col gap-3">
      {!embedded && (
        <div className="flex flex-wrap items-baseline justify-between gap-2 pb-2" style={{ borderBottom: '1px solid var(--ink)' }}>
          <h2 className="eyebrow" style={{ margin: 0 }}>Checks on the claim</h2>
          <span style={{ fontSize: 12.5, color: 'var(--muted)' }}>{flags.length ? `${flags.length} found${high.length ? `, ${high.length} high` : ''}` : 'Nothing found'}</span>
        </div>
      )}
      {high.length > 0 ? <FlagList flags={high} /> : (
        <p style={{ margin: 0, fontSize: 13.5, color: 'var(--ink-2)' }}>No high-risk checks failed.</p>
      )}
      <Fold label="Medium" count={medium.length}><FlagList flags={medium} /></Fold>
      <Fold label="Notes" count={notes.length}><FlagList flags={notes} /></Fold>
      <p style={{ margin: 0, fontSize: 12.5, color: 'var(--muted)' }}>
        These checks are rules applied to what the documents and photos show. They are reasons to look closer, not proof of fraud.
      </p>
    </section>
  )
}
