import { useState, useEffect } from 'react'
import { useNavigate } from 'react-router-dom'
import { authFetch } from '../lib/api'
import RiskResult, { RISK_TONE, FEATURE_LABELS } from '../components/RiskResult'
import VerdictCard from '../components/VerdictCard'
import { displayValue, riskOf } from '../lib/labels'
import AuditTimeline from '../components/AuditTimeline'
import OutcomeSummary from '../components/OutcomeSummary'
import RedFlags from '../components/RedFlags'

const RISK_ORDER = ['HIGH', 'MEDIUM', 'LOW-MEDIUM', 'LOW']

function Stat({ label, value, note }) {
  return (
    <div className="flex flex-col gap-1.5 pt-3" style={{ borderTop: '1px solid var(--ink)' }}>
      <span className="eyebrow">{label}</span>
      <span className="serif" style={{ fontSize: 40, fontWeight: 500, lineHeight: 1, letterSpacing: '-0.02em' }}>{value}</span>
      {note && <span style={{ fontSize: 13, color: 'var(--muted)' }}>{note}</span>}
    </div>
  )
}

function Panel({ title, note, children }) {
  return (
    <section className="flex flex-col gap-4" style={{ border: '1px solid var(--line)', background: 'var(--surface)', padding: 20 }}>
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="eyebrow" style={{ margin: 0 }}>{title}</h2>
        {note && <span style={{ fontSize: 12, color: 'var(--muted)' }}>{note}</span>}
      </div>
      {children}
    </section>
  )
}

/** One labelled horizontal bar per row. Value and label are text; the bar only shows size. */
function BarRows({ rows, max, fill = () => 'var(--chart-1)' }) {
  return (
    <ol style={{ listStyle: 'none', margin: 0, padding: 0 }} className="flex flex-col">
      {rows.map(r => (
        <li
          key={r.label}
          title={r.tip}
          className="grid items-center gap-3 py-2"
          style={{ gridTemplateColumns: 'minmax(0, 130px) minmax(0, 1fr) auto', borderBottom: '1px solid var(--line-soft)', fontSize: 13 }}
        >
          <span className="truncate">{r.label}</span>
          <span style={{ height: 8, background: 'var(--line-soft)' }}>
            <span style={{ display: 'block', height: 8, width: `${max ? Math.max(r.value ? 2 : 0, (r.value / max) * 100) : 0}%`, background: fill(r), borderRadius: '0 2px 2px 0' }} />
          </span>
          <span className="mono text-right" style={{ fontSize: 12.5, minWidth: 64 }}>{r.text}</span>
        </li>
      ))}
    </ol>
  )
}

export default function Dashboard() {
  const navigate = useNavigate()
  const [sessions, setSessions] = useState([])
  const [summary, setSummary] = useState(null)
  const [state, setState] = useState('loading')
  const [selectedId, setSelectedId] = useState(null)
  const [details, setDetails] = useState(null)
  const [loadingDetails, setLoadingDetails] = useState(false)
  const [auditKey, setAuditKey] = useState(0)
  const [caseFile, setCaseFile] = useState(null)

  function load() {
    setState('loading')
    Promise.all([
      authFetch('/sessions').then(r => r.json()),
      authFetch('/dashboard/assessments').then(r => { if (!r.ok) throw new Error(); return r.json() }),
    ])
      .then(([s, sum]) => { setSessions(Array.isArray(s) ? s : []); setSummary(sum); setState('ready') })
      .catch(() => setState('error'))
  }
  useEffect(load, [])

  const fraudRuns = sessions.filter(s => s.session_type === 'fraud')

  async function openAssessment(tid) {
    setSelectedId(tid)
    setLoadingDetails(true)
    setCaseFile(null)
    authFetch(`/fraud/sessions/${tid}/case`).then(r => r.ok ? r.json() : { case: null }).then(d => setCaseFile(d.case)).catch(() => {})
    try {
      const res = await authFetch(`/fraud/sessions/${tid}`)
      setDetails(await res.json())
    } catch {
      setDetails(null)
    } finally {
      setLoadingDetails(false)
    }
  }

  const selected = fraudRuns.find(s => s.thread_id === selectedId)

  // ── Overview figures (all from /dashboard/assessments) ──
  const total = summary?.total || 0
  const riskRows = RISK_ORDER.map(k => {
    const n = summary?.by_risk?.[k] || 0
    return { key: k, label: `${RISK_TONE[k].word} risk`, value: n, text: `${n}`, tip: `${RISK_TONE[k].word} risk: ${n} of ${total}` }
  })
  const rateRows = obj => Object.entries(obj || {})
    .map(([label, v]) => ({
      label, value: v.total ? (v.flagged / v.total) * 100 : 0,
      text: `${v.flagged}/${v.total}`,
      tip: `${label}: ${v.flagged} of ${v.total} flagged (${v.total ? Math.round((v.flagged / v.total) * 100) : 0}%)`,
    }))
    .sort((a, b) => b.value - a.value)

  // Show Nigerian cover names; merge buckets that map to the same name
  const byCover = {}
  Object.entries(summary?.by_policy || {}).forEach(([k, v]) => {
    const name = displayValue('BasePolicy', k)
    byCover[name] = byCover[name] || { total: 0, flagged: 0 }
    byCover[name].total += v.total; byCover[name].flagged += v.flagged
  })
  const policyRows = rateRows(byCover)
  const policeRows = rateRows(summary?.by_police_report)
  const enough = total >= 5

  return (
    <div className="flex flex-col h-full">
      {/* ── Header ── */}
      <section className="flex-shrink-0 px-4 md:px-10 pt-6 md:pt-8 pb-5 md:pb-6" style={{ borderBottom: '1px solid var(--line)' }}>
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="flex flex-col gap-2 min-w-0">
            <div className="eyebrow">Dashboard</div>
            <h1 className="serif truncate" style={{ margin: 0, fontSize: 'clamp(26px, 3.2vw, 36px)', fontWeight: 500, lineHeight: 1.12, letterSpacing: '-0.015em' }}>
              {selected ? selected.title || 'Assessment' : 'Fraud assessments'}
            </h1>
            <span style={{ color: 'var(--muted)' }}>
              {selected
                ? 'A saved assessment: the score, why, and the details it was based on.'
                : 'Every motor claim you have assessed, and how the risk breaks down.'}
            </span>
          </div>
          <div className="flex flex-wrap gap-2.5">
            {selected && <button className="btn-outline" onClick={() => { setSelectedId(null); setDetails(null) }}>Back to overview</button>}
            {selected && <button className="btn-outline" onClick={() => navigate(`/fraud/${selectedId}`)}>Open in fraud tool</button>}
            <button className="btn-solid" onClick={() => navigate('/fraud')}>New assessment</button>
          </div>
        </div>
      </section>

      <div className="flex-1 min-h-0 overflow-y-auto lg:overflow-hidden flex flex-col lg:flex-row">
        {/* ── Assessment list ── */}
        <aside aria-label="Assessments" className="order-last lg:order-none flex-shrink-0 lg:w-[260px] lg:overflow-y-auto sessions-scroll" style={{ background: 'var(--surface)', borderRight: '1px solid var(--line)', borderTop: '1px solid var(--line)' }}>
          <h2 className="eyebrow px-5 pt-5 pb-3" style={{ margin: 0 }}>Assessments</h2>
          <ol className="px-3 pb-4" style={{ listStyle: 'none', margin: 0 }}>
            <li style={{ borderBottom: '1px solid var(--line-soft)' }}>
              <button
                onClick={() => { setSelectedId(null); setDetails(null) }}
                aria-current={!selectedId ? 'true' : undefined}
                className="w-full text-left px-2 py-2.5 rounded"
                style={{ border: 0, background: !selectedId ? 'var(--hover)' : 'transparent', font: 'inherit', color: 'var(--ink)', fontWeight: !selectedId ? 600 : 400, cursor: 'pointer', fontSize: 13.5 }}
              >
                Overview
              </button>
            </li>
            {fraudRuns.map(s => {
              const active = selectedId === s.thread_id
              const risk = riskOf(s.title)
              return (
                <li key={s.thread_id} style={{ borderBottom: '1px solid var(--line-soft)' }}>
                  <button
                    onClick={() => openAssessment(s.thread_id)}
                    aria-current={active ? 'true' : undefined}
                    className="w-full text-left px-2 py-2.5 rounded flex items-start gap-2.5"
                    style={{ border: 0, background: active ? 'var(--hover)' : 'transparent', font: 'inherit', color: 'var(--ink)', cursor: 'pointer' }}
                  >
                    <span aria-hidden="true" style={{ width: 8, height: 8, marginTop: 6, flex: 'none', background: risk ? RISK_TONE[risk].fill : 'var(--line)' }} />
                    <span className="min-w-0">
                      <span className="block truncate" style={{ fontWeight: active ? 600 : 400, fontSize: 13.5 }}>{s.title || 'Untitled'}</span>
                      <span className="mono block" style={{ fontSize: 11.5, color: 'var(--muted)' }}>
                        {new Date(s.updated_at).toLocaleDateString('en-GB', { day: 'numeric', month: 'short' })}
                      </span>
                    </span>
                  </button>
                </li>
              )
            })}
          </ol>
        </aside>

        {/* ── Main ── */}
        <div className="flex-1 min-w-0 lg:overflow-y-auto px-4 md:px-8 py-7">
          {state === 'loading' && (
            <p role="status" className="flex items-center gap-2.5" style={{ color: 'var(--muted)' }}>
              <span className="step-pulse" aria-hidden="true" /> Loading…
            </p>
          )}
          {state === 'error' && (
            <div className="flex flex-wrap items-center gap-3" style={{ color: 'var(--danger)' }}>
              Could not load the dashboard. Is the API running?
              <button className="btn-outline" onClick={load}>Try again</button>
            </div>
          )}

          {/* Overview */}
          {state === 'ready' && !selectedId && (
            <div className="max-w-[1000px] flex flex-col gap-8">
              <OutcomeSummary claims={fraudRuns} />
              <div className="grid gap-6 grid-cols-2 lg:grid-cols-4">
                <Stat label="Assessments" value={total} note="Motor claims scored" />
                <Stat label="Flag rate" value={`${summary.flag_rate_pct}%`} note="Scored medium or high" />
                <Stat label="Flagged" value={summary.flagged} note="Need a person to review" />
                <Stat label="Average score" value={summary.avg_probability_pct != null ? `${summary.avg_probability_pct}%` : '—'} note="Fraud probability" />
              </div>

              {total === 0 ? (
                <div className="flex flex-col items-start gap-3 py-6">
                  <p className="serif" style={{ margin: 0, fontSize: 22 }}>No assessments yet.</p>
                  <p style={{ margin: 0, color: 'var(--ink-2)' }}>Run your first motor claim through the fraud tool and the figures will appear here.</p>
                  <button className="btn-solid" onClick={() => navigate('/fraud', { state: { sample: true } })}>Try a sample claim</button>
                </div>
              ) : (
                <>
                  <div className="grid gap-6 lg:grid-cols-2">
                    <Panel title="Risk mix" note={`${total} assessments`}>
                      <BarRows rows={riskRows} max={Math.max(...riskRows.map(r => r.value), 1)} fill={r => RISK_TONE[r.key].fill} />
                    </Panel>
                    <Panel title="Flagged by cover type" note="flagged / assessed">
                      <BarRows rows={policyRows} max={100} />
                    </Panel>
                  </div>
                  <div className="grid gap-6 lg:grid-cols-2">
                    <Panel title="Flagged by police report" note="flagged / assessed">
                      <BarRows rows={policeRows} max={100} />
                    </Panel>
                    <Panel title="What stands out">
                      {enough && policyRows[0] ? (
                        <ul className="flex flex-col gap-3" style={{ margin: 0, paddingLeft: 18, fontSize: 14 }}>
                          <li><strong style={{ fontWeight: 600 }}>{policyRows[0].label}</strong> has the highest flag rate: {policyRows[0].tip.split(': ')[1]}.</li>
                          {policeRows.length > 1 && (
                            <li>Claims with police report <strong style={{ fontWeight: 600 }}>{policeRows[0].label}</strong> are flagged most: {policeRows[0].tip.split(': ')[1]}.</li>
                          )}
                          <li>Every flagged claim still needs a person to review it. The score is a triage signal, not a decision.</li>
                        </ul>
                      ) : (
                        <p style={{ margin: 0, color: 'var(--ink-2)', fontSize: 14 }}>
                          Patterns appear here once you have at least 5 assessments. You have {total}.
                        </p>
                      )}
                    </Panel>
                  </div>

                  <Panel title="Recent assessments">
                    <div className="overflow-x-auto">
                      <table className="w-full" style={{ borderCollapse: 'collapse', fontSize: 13.5, minWidth: 480 }}>
                        <thead>
                          <tr style={{ borderBottom: '1px solid var(--ink)' }}>
                            {['Assessment', 'Risk', 'Date'].map(h => (
                              <th key={h} scope="col" className="eyebrow text-left" style={{ padding: '8px 10px 8px 0', fontWeight: 500 }}>{h}</th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {fraudRuns.slice(0, 10).map(s => {
                            const risk = riskOf(s.title)
                            return (
                              <tr key={s.thread_id} style={{ borderBottom: '1px solid var(--line-soft)' }}>
                                <td style={{ padding: '10px 10px 10px 0' }}>
                                  <button onClick={() => openAssessment(s.thread_id)} style={{ border: 0, background: 'transparent', padding: 0, font: 'inherit', color: 'var(--accent)', cursor: 'pointer', textAlign: 'left' }}>
                                    {s.title || 'Untitled'}
                                  </button>
                                </td>
                                <td style={{ padding: '10px 10px 10px 0' }}>
                                  {risk ? (
                                    <span className="inline-flex items-center gap-2">
                                      <span aria-hidden="true" style={{ width: 8, height: 8, background: RISK_TONE[risk].fill }} />
                                      {RISK_TONE[risk].word}
                                    </span>
                                  ) : '—'}
                                </td>
                                <td className="mono" style={{ padding: '10px 0', fontSize: 12.5, color: 'var(--muted)' }}>
                                  {new Date(s.updated_at).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' })}
                                </td>
                              </tr>
                            )
                          })}
                        </tbody>
                      </table>
                    </div>
                  </Panel>
                </>
              )}
            </div>
          )}

          {/* Single assessment */}
          {selectedId && loadingDetails && (
            <p role="status" className="flex items-center gap-2.5" style={{ color: 'var(--muted)' }}>
              <span className="step-pulse" aria-hidden="true" /> Loading assessment…
            </p>
          )}
          {selectedId && !loadingDetails && !details?.result && (
            <p style={{ color: 'var(--ink-2)' }}>This assessment has no saved result.</p>
          )}
          {selectedId && !loadingDetails && details?.result && (() => {
            const fd = details.form_data || {}
            const data = fd.processed || fd
            const entries = Object.entries(data).filter(([k, v]) => typeof v !== 'object' && k !== 'raw' && k !== 'thread_id')
            return (
              <div className="max-w-[760px] flex flex-col gap-8">
                {details.created_at && (
                  <span className="mono" style={{ fontSize: 12.5, color: 'var(--muted)' }}>
                    Assessed {new Date(details.created_at).toLocaleString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' })}
                  </span>
                )}
                <VerdictCard verdict={caseFile?.verdict || details.result.verdict || { outcome: 'pending', label: `Model: ${details.result.risk_level.toLowerCase()} risk`, reason: details.result.recommendation, supporting: [] }}
                  threadId={selectedId} riskLevel={details.result.risk_level} assessed onRecorded={() => setAuditKey(k => k + 1)} />
                {caseFile && <RedFlags caseFile={caseFile} />}
                <RiskResult result={details.result} statusLine={(caseFile?.verdict || details.result.verdict)?.status_line} />
                <AuditTimeline threadId={selectedId} refreshKey={auditKey} />
                <section className="flex flex-col gap-3">
                  <h2 className="eyebrow pb-2" style={{ margin: 0, borderBottom: '1px solid var(--ink)' }}>Claim details used</h2>
                  <dl className="grid gap-x-8 sm:grid-cols-2" style={{ margin: 0 }}>
                    {entries.map(([k, v]) => (
                      <div key={k} className="flex justify-between gap-3 py-2" style={{ borderBottom: '1px solid var(--line-soft)', fontSize: 13.5 }}>
                        <dt style={{ color: 'var(--muted)' }}>{k === 'vehicle_ngn' ? 'Vehicle value' : FEATURE_LABELS[k] || k.replace(/([A-Z])/g, ' $1').replace(/_/g, ' ').trim()}</dt>
                        <dd style={{ margin: 0, textAlign: 'right' }}>
                          {v === '' || v === null ? <span style={{ color: 'var(--muted)' }}>Not given</span>
                            : k === 'vehicle_ngn' ? `₦${Number(v).toLocaleString('en-NG')}` : String(displayValue(k, v))}
                        </dd>
                      </div>
                    ))}
                  </dl>
                </section>
              </div>
            )
          })()}
        </div>
      </div>
    </div>
  )
}
