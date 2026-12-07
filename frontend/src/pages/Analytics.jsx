import { useState, useEffect } from 'react'
import { useNavigate, useOutletContext, useSearchParams } from 'react-router-dom'
import { authFetch } from '../lib/api'
import { OUTCOMES, outcomeOf } from '../components/OutcomeSummary'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts'

// Recharts draws SVG with literal colours, so read the theme tokens from CSS.
function readTokens() {
  const cs = getComputedStyle(document.documentElement)
  const v = name => cs.getPropertyValue(name).trim()
  return {
    ink: v('--ink'), muted: v('--muted'), line: v('--line'), lineSoft: v('--line-soft'),
    surface: v('--surface'), accent: v('--chart-1'), risk: v('--chart-2'), hover: v('--hover'),
    ...Object.fromEntries(OUTCOMES.map(o => [o.key, o.color])),
  }
}

function useTokens(darkMode) {
  const [t, setT] = useState(readTokens)
  useEffect(() => {
    // Layout applies the .dark class in its own effect, which runs after ours.
    const id = requestAnimationFrame(() => setT(readTokens()))
    return () => cancelAnimationFrame(id)
  }, [darkMode])
  return t
}

function Panel({ title, note, children }) {
  return (
    <section className="flex flex-col gap-4" style={{ border: '1px solid var(--line)', background: 'var(--surface)', padding: 20 }}>
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="eyebrow" style={{ margin: 0 }}>{title}</h2>
        {note}
      </div>
      {children}
    </section>
  )
}

function ChartTooltip({ active, payload, label, t }) {
  if (!active || !payload?.length) return null
  return (
    <div style={{ background: t.surface, border: `1px solid ${t.line}`, padding: '8px 12px', borderRadius: 4, fontSize: 13, color: t.ink }}>
      <div style={{ color: t.muted, marginBottom: 4 }}>{payload[0]?.payload?.tip || label}</div>
      {payload.map(p => (
        <div key={p.dataKey} className="flex items-center gap-2">
          <span aria-hidden="true" style={{ width: 10, height: 10, background: p.color }} />
          {p.name}: <strong style={{ fontWeight: 600 }}>{p.value}</strong>
        </div>
      ))}
    </div>
  )
}

// ── The period shown ─────────────────────────────────────────────────────────
const PERIODS = [
  { key: '7d', label: 'Last 7 days' },
  { key: '14d', label: 'Last 14 days' },
  { key: '30d', label: 'Last 30 days' },
  { key: '90d', label: 'Last 90 days' },
  { key: 'month', label: 'This month' },
  { key: 'lastmonth', label: 'Last month' },
  { key: 'year', label: 'This year' },
  { key: 'all', label: 'All time' },
  { key: 'custom', label: 'Custom dates' },
]
const DEFAULT_PERIOD = '14d'


// Dates are the operator's local calendar days, written YYYY-MM-DD
const pad = n => String(n).padStart(2, '0')
const ymd = d => `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`
const parseYmd = s => { const [y, m, d] = s.split('-').map(Number); return new Date(y, m - 1, d) }
const isDate = s => /^\d{4}-\d{2}-\d{2}$/.test(s || '') && Number(s.slice(0, 4)) >= 2000 && ymd(parseYmd(s)) === s
const addDays = (d, n) => new Date(d.getFullYear(), d.getMonth(), d.getDate() + n)
const today = () => { const n = new Date(); return new Date(n.getFullYear(), n.getMonth(), n.getDate()) }
const fmtDay = d => d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short' })
const fmtFull = d => d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' })
const rangeText = (a, b) => ymd(a) === ymd(b) ? fmtFull(a)
  : `${a.getFullYear() === b.getFullYear() ? fmtDay(a) : fmtFull(a)} – ${fmtFull(b)}`

function periodRange(key, firstDay) {
  const t = today()
  switch (key) {
    case '7d': return [addDays(t, -6), t]
    case '30d': return [addDays(t, -29), t]
    case '90d': return [addDays(t, -89), t]
    case 'month': return [new Date(t.getFullYear(), t.getMonth(), 1), t]
    case 'lastmonth': return [new Date(t.getFullYear(), t.getMonth() - 1, 1), new Date(t.getFullYear(), t.getMonth(), 0)]
    case 'year': return [new Date(t.getFullYear(), 0, 1), t]
    case 'all': return [firstDay && firstDay < t ? firstDay : t, t]
    default: return [addDays(t, -13), t]
  }
}

// One bar per day up to a month, per week (Monday to Sunday) up to six months, then per month
function periodBars(from, to) {
  const span = Math.round((to - from) / 86400000) + 1
  const unit = span <= 31 ? 'day' : span <= 183 ? 'week' : 'month'
  let cur = unit === 'week' ? addDays(from, -((from.getDay() + 6) % 7))
    : unit === 'month' ? new Date(from.getFullYear(), from.getMonth(), 1) : from
  const bars = []
  while (cur <= to) {
    const next = unit === 'day' ? addDays(cur, 1) : unit === 'week' ? addDays(cur, 7) : new Date(cur.getFullYear(), cur.getMonth() + 1, 1)
    const start = cur < from ? from : cur
    const end = addDays(next, -1) > to ? to : addDays(next, -1)
    bars.push({
      start: ymd(start), end: ymd(end), count: 0,
      label: unit === 'month' ? start.toLocaleDateString('en-GB', { month: 'short', year: 'numeric' }) : fmtDay(start),
      tip: rangeText(start, end),
    })
    cur = next
  }
  return { unit, bars }
}

// The day an assessment was started (older servers only send the last update)
function dayOf(s) {
  const d = new Date(s.created_at || s.updated_at || '')
  return isNaN(d) ? null : ymd(d)
}

const control = { height: 40, padding: '0 10px', borderRadius: 4, border: '1px solid var(--line-strong)', background: 'var(--surface)', color: 'var(--ink)', font: 'inherit' }
const controlLabel = { fontSize: 13, fontWeight: 500, color: 'var(--ink-2)' }

// A date box that lets the operator finish typing before the charts change
function DateField({ id, label, value, max, onCommit, scheme }) {
  const [v, setV] = useState(value)
  useEffect(() => setV(value), [value])
  return (
    <div className="flex flex-col gap-1.5">
      <label htmlFor={id} style={controlLabel}>{label}</label>
      <input id={id} type="date" value={v} max={max}
        onChange={e => { setV(e.target.value); if (isDate(e.target.value)) onCommit(e.target.value) }}
        onBlur={() => setV(value)}
        className="outline-none focus:[border-color:var(--accent)]" style={{ ...control, colorScheme: scheme }} />
    </div>
  )
}

export default function Analytics() {
  const navigate = useNavigate()
  const { darkMode } = useOutletContext()
  const t = useTokens(darkMode)
  const [sessions, setSessions] = useState([])
  const [state, setState] = useState('loading')
  const [params, setParams] = useSearchParams()

  function load() {
    setState('loading')
    authFetch('/sessions')
      .then(r => { if (!r.ok) throw new Error(); return r.json() })
      .then(data => { setSessions(Array.isArray(data) ? data : []); setState('ready') })
      .catch(() => setState('error'))
  }
  useEffect(load, [])

  const fraudRuns = sessions
    .filter(s => s.session_type === 'fraud')
    .map(s => ({ ...s, day: dayOf(s) }))
    .filter(s => s.day)

  // The period: a preset, or the operator's own From and To dates. It is kept in
  // the page address, so a refresh or a shared link shows the same period.
  const firstDay = fraudRuns.reduce((min, s) => (!min || s.day < min ? s.day : min), null)
  const period = PERIODS.some(p => p.key === params.get('period')) ? params.get('period') : DEFAULT_PERIOD
  let [from, to] = periodRange(period, firstDay ? parseYmd(firstDay) : null)
  if (period === 'custom' && isDate(params.get('from')) && isDate(params.get('to'))) {
    from = parseYmd(params.get('from')); to = parseYmd(params.get('to'))
    if (from > to) [from, to] = [to, from]
  }
  const fromStr = ymd(from), toStr = ymd(to), todayStr = ymd(today())

  function choosePeriod(key) {
    if (key === 'custom') setParams({ period: 'custom', from: fromStr, to: toStr }, { replace: true })
    else setParams(key === DEFAULT_PERIOD ? {} : { period: key }, { replace: true })
  }
  // Typing a date switches to custom dates. A start after the end moves the end along, and the reverse.
  function chooseDate(which, value) {
    const v = value > todayStr ? todayStr : value
    let f = which === 'from' ? v : fromStr
    let e = which === 'to' ? v : toStr
    if (f > e) { if (which === 'from') e = f; else f = e }
    setParams({ period: 'custom', from: f, to: e }, { replace: true })
  }

  const inPeriod = fraudRuns.filter(s => s.day >= fromStr && s.day <= toStr)

  const { unit, bars } = periodBars(from, to)
  inPeriod.forEach(s => { const b = bars.find(b => s.day >= b.start && s.day <= b.end); if (b) b.count++ })

  // How the claims in the period turned out, overall and by vehicle make (title is "<Make> — <outcome>")
  const counts = { refer: 0, review: 0, clear: 0, pending: 0 }
  const makes = {}
  inPeriod.forEach(s => {
    const o = outcomeOf(s.title)
    const parts = (s.title || '').split(' — ')
    const make = parts.length > 1 && parts[0].trim() ? parts[0].trim() : 'Make not entered'
    counts[o]++
    makes[make] = makes[make] || { name: make, total: 0, refer: 0, review: 0, clear: 0, pending: 0 }
    makes[make].total++
    makes[make][o]++
  })
  const makeData = Object.values(makes).sort((a, b) => b.total - a.total).slice(0, 7)
  const shownOutcomes = OUTCOMES.filter(o => o.key !== 'pending' || counts.pending > 0)


  const axis = { tick: { fill: t.muted, fontSize: 12 }, axisLine: false, tickLine: false }
  // Native date pickers and the select arrow follow the app's theme, not the computer's
  const scheme = darkMode ? 'dark' : 'light'

  return (
    <div className="flex flex-col min-h-full">
      <section className="px-4 md:px-10 pt-6 md:pt-8 pb-5 md:pb-6" style={{ borderBottom: '1px solid var(--line)' }}>
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="flex flex-col gap-2 min-w-0">
            <div className="eyebrow">Analytics</div>
            <h1 className="serif" style={{ margin: 0, fontSize: 'clamp(26px, 3.2vw, 36px)', fontWeight: 500, lineHeight: 1.12, letterSpacing: '-0.015em' }}>
              Trends over time
            </h1>
            <span style={{ color: 'var(--muted)' }}>How many claims you assess, and where the flags fall.</span>
          </div>
          <button className="btn-outline" onClick={() => navigate('/dashboard')}>Open dashboard</button>
        </div>
      </section>

      <div className="flex-1 px-4 md:px-10 py-7">
        <div className="max-w-[1100px] flex flex-col gap-6">
          {state === 'loading' && (
            <p role="status" className="flex items-center gap-2.5" style={{ color: 'var(--muted)' }}>
              <span className="step-pulse" aria-hidden="true" /> Loading…
            </p>
          )}
          {state === 'error' && (
            <div className="flex flex-wrap items-center gap-3" style={{ color: 'var(--danger)' }}>
              Could not load analytics. Is the API running?
              <button className="btn-outline" onClick={load}>Try again</button>
            </div>
          )}

          {state === 'ready' && (
            <>
              <div role="group" aria-label="Period shown" className="flex flex-wrap items-end gap-3">
                <div className="flex flex-col gap-1.5">
                  <label htmlFor="analytics-period" style={controlLabel}>Period</label>
                  <select id="analytics-period" value={period} onChange={e => choosePeriod(e.target.value)}
                    className="outline-none focus:[border-color:var(--accent)]" style={{ ...control, paddingRight: 6, colorScheme: scheme }}>
                    {PERIODS.map(p => <option key={p.key} value={p.key}>{p.label}</option>)}
                  </select>
                </div>
                <DateField id="analytics-from" label="From" value={fromStr} max={todayStr} scheme={scheme} onCommit={v => chooseDate('from', v)} />
                <DateField id="analytics-to" label="To" value={toStr} max={todayStr} scheme={scheme} onCommit={v => chooseDate('to', v)} />
              </div>

              <Panel title={`Claims checked per ${unit}`}
 note={<span style={{ fontSize: 12, color: 'var(--muted)' }}>{rangeText(from, to)} · {inPeriod.length} total</span>}>
                <div style={{ height: 260 }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={bars} margin={{ top: 8, right: 8, left: -24, bottom: 0 }} barCategoryGap="30%">
                      <CartesianGrid stroke={t.lineSoft} vertical={false} />
                      <XAxis dataKey="label" {...axis} interval="preserveStartEnd" minTickGap={16} />
                      <YAxis allowDecimals={false} {...axis} label={{ value: 'Claims', angle: -90, position: 'insideLeft', offset: 30, fill: t.muted, fontSize: 12 }} />
                      <Tooltip content={<ChartTooltip t={t} />} cursor={{ fill: t.hover }} />
                      <Bar dataKey="count" name="Claims checked" fill={t.accent} radius={[4, 4, 0, 0]} maxBarSize={48} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </Panel>

              <Panel
                title="Outcomes by vehicle make"
                note={
                  <span className="flex flex-wrap items-center gap-x-4 gap-y-1" style={{ fontSize: 12, color: 'var(--muted)' }}>
                    {shownOutcomes.map(o => (
                      <span key={o.key} className="flex items-center gap-1.5"><span aria-hidden="true" style={{ width: 10, height: 10, borderRadius: 2, background: t[o.key] }} />{o.label}</span>
                    ))}
                  </span>
                }
              >
                {makeData.length === 0 ? (
                  <p style={{ margin: 0, color: 'var(--ink-2)' }}>
                    {fraudRuns.length === 0 ? 'No assessments yet. Run one in the fraud tool to see it here.' : 'No claims were checked in this period.'}
                  </p>
                ) : (
                  <>
                    <div style={{ height: 300 }}>
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={makeData} margin={{ top: 8, right: 8, left: -24, bottom: 0 }} barCategoryGap="28%">
                          <CartesianGrid stroke={t.lineSoft} vertical={false} />
                          <XAxis dataKey="name" {...axis} />
                          <YAxis allowDecimals={false} {...axis} label={{ value: 'Claims', angle: -90, position: 'insideLeft', offset: 30, fill: t.muted, fontSize: 12 }} />
                          <Tooltip content={<ChartTooltip t={t} />} cursor={{ fill: t.hover }} />
                          {shownOutcomes.map((o, i) => (
                            <Bar key={o.key} dataKey={o.key} name={o.label} stackId="outcome" fill={t[o.key]} stroke={t.surface} strokeWidth={2}
                              maxBarSize={48} radius={i === shownOutcomes.length - 1 ? [4, 4, 0, 0] : 0} />
                          ))}
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                    <details style={{ fontSize: 13 }}>
                      <summary className="cursor-pointer" style={{ color: 'var(--ink-2)', minHeight: 32, display: 'flex', alignItems: 'center' }}>Show as table</summary>
                      <table className="w-full mt-2" style={{ borderCollapse: 'collapse' }}>
                        <thead>
                          <tr style={{ borderBottom: '1px solid var(--ink)' }}>
                            {['Make', 'Checked', ...shownOutcomes.map(o => o.label)].map(h => <th key={h} scope="col" className="eyebrow text-left" style={{ padding: '6px 10px 6px 0', fontWeight: 500 }}>{h}</th>)}
                          </tr>
                        </thead>
                        <tbody>
                          {makeData.map(m => (
                            <tr key={m.name} style={{ borderBottom: '1px solid var(--line-soft)' }}>
                              <td style={{ padding: '8px 10px 8px 0' }}>{m.name}</td>
                              <td className="mono" style={{ padding: '8px 10px 8px 0' }}>{m.total}</td>
                              {shownOutcomes.map(o => <td key={o.key} className="mono" style={{ padding: '8px 10px 8px 0' }}>{m[o.key]}</td>)}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </details>
                  </>
                )}
              </Panel>
            </>
          )}
        </div>
      </div>
    </div>
  )
}
