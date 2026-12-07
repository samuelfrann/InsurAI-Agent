import { useNavigate } from 'react-router-dom'

export function isFraudResult(text) {
  return /fraud\s*probability/i.test(text) && /risk\s*level/i.test(text)
}

export function parseFraudResult(text) {
  const d = { probability: null, riskLevel: null, classification: null, recommendation: null, autoFilled: [] }
  const clean = text.replace(/\*+/g, '')

  let m = clean.match(/fraud\s*probability[^\d-]*([\d.]+)\s*%?/i)
  if (m) d.probability = parseFloat(m[1])

  m = clean.match(/risk\s*level\s*:?\s*([A-Z][A-Z\s-]{1,20}?)(?=\s*\n|$|\.)/i)
  if (m) d.riskLevel = m[1].trim()

  m = clean.match(/classification\s*:?\s*([^\n.]+)/i)
  if (m) d.classification = m[1].trim()

  m = clean.match(/recommendation\s*:?\s*([^\n]+)/i)
  if (m) d.recommendation = m[1].trim()

  const autoBlock = clean.match(/auto[- ]?filled[\s\S]*?(?=\n\s*\n|$)/i)
  if (autoBlock) {
    const pairs = autoBlock[0].matchAll(/[-•]?\s*([A-Z][A-Za-z]+)\s*[:=]\s*([^\n,]+)/g)
    for (const p of pairs) d.autoFilled.push({ f: p[1].trim(), v: p[2].trim() })
  }

  return d
}

function riskClass(level) {
  if (!level) return 'low'
  const l = level.toLowerCase()
  if (l.includes('high')) return 'high'
  if (l.includes('medium')) return 'medium'
  return 'low'
}

const TONE = {
  high:   { text: 'var(--risk)',    fill: 'var(--risk-fill)', word: 'High' },
  medium: { text: 'var(--warning)', fill: 'var(--risk-soft)', word: 'Medium' },
  low:    { text: 'var(--ok)',      fill: 'var(--ok)',        word: 'Low' },
}

export default function FraudCard({ data }) {
  const navigate = useNavigate()
  const rc = riskClass(data.riskLevel)
  const tone = TONE[rc]
  const pct = data.probability
  const filled = pct !== null ? Math.max(0, Math.min(10, Math.round(pct / 10))) : 0

  return (
    <section aria-label="Fraud assessment result" className="flex flex-col gap-4" style={{ border: '1px solid var(--line)', background: 'var(--surface)', padding: 20, maxWidth: 520 }}>
      <h3 className="eyebrow" style={{ margin: 0 }}>Fraud risk assessment</h3>

      <div className="flex items-baseline justify-between gap-4">
        <span className="serif" style={{ fontSize: 44, fontWeight: 500, lineHeight: 1, letterSpacing: '-0.02em' }}>
          {pct !== null ? `${pct.toFixed(1)}%` : '—'}
        </span>
        <span className="serif" style={{ fontSize: 20, color: tone.text }}>{data.riskLevel ? `${tone.word} risk` : ''}</span>
      </div>

      {pct !== null && (
        <div role="img" aria-label={`${pct.toFixed(1)} percent fraud probability`} className="grid gap-[3px]" style={{ gridTemplateColumns: 'repeat(10, minmax(0, 1fr))' }}>
          {Array.from({ length: 10 }, (_, i) => <span key={i} style={{ height: 6, background: i < filled ? tone.fill : 'var(--line-soft)' }} />)}
        </div>
      )}

      {data.recommendation && (
        <p className="serif" style={{ margin: 0, fontSize: 18, lineHeight: 1.3, fontWeight: 500 }}>{data.recommendation}</p>
      )}

      {data.autoFilled.length > 0 && (
        <p style={{ margin: 0, fontSize: 13, color: 'var(--ink-2)' }}>
          <strong style={{ fontWeight: 600 }}>Filled with defaults:</strong> {data.autoFilled.map(x => `${x.f} (${x.v})`).join(', ')}
        </p>
      )}

      <p style={{ margin: 0, fontSize: 12.5, color: 'var(--muted)' }}>
        A risk signal to guide review, not proof of fraud. A person makes the final decision.
      </p>

      <div className="flex flex-wrap gap-2 pt-3" style={{ borderTop: '1px solid var(--line-soft)' }}>
        <button className="btn-outline" style={{ height: 36 }} onClick={() => navigate('/fraud')}>Open fraud tool</button>
        <button className="btn-outline" style={{ height: 36 }} onClick={() => navigate('/dashboard')}>Dashboard</button>
      </div>
    </section>
  )
}
