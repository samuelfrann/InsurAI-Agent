import { useState, useEffect } from 'react'
import { useParams, useNavigate, useLocation } from 'react-router-dom'
import { getFxRate, assessClaim, createFraudSession, saveFraudResult, authFetch } from '../lib/api'
import { nairaToUsd, usdToVehiclePriceBin } from '../lib/fraud'
import FraudChatPanel from '../components/FraudChatPanel'
import RiskResult from '../components/RiskResult'
import { COVER_TO_MODEL, normaliseCover } from '../lib/labels'
import DecisionBar from '../components/DecisionBar'
import AuditTimeline from '../components/AuditTimeline'
import ClaimIntake from '../components/ClaimIntake'
import RedFlags from '../components/RedFlags'
import Section from '../components/Section'
import VerdictCard from '../components/VerdictCard'
import CaseFacts from '../components/CaseFacts'
import ResizeHandle from '../components/ResizeHandle'

const inputStyle = {
  width: '100%', height: 40, padding: '0 10px', borderRadius: 4, font: 'inherit', fontSize: 14,
  background: 'var(--surface)', border: '1px solid var(--line-strong)',
  color: 'var(--ink)', outline: 'none', boxSizing: 'border-box',
}

const optStyle = { background: 'var(--surface)', color: 'var(--ink)' }

// Vehicle category: what staff see → what the fraud model was trained on
// (the model only knows Sedan, Sport and Utility).
const CATEGORY_TO_MODEL = {
  Saloon: 'Sedan', 'Sports Utility': 'Utility', Jeep: 'Utility', Truck: 'Utility', Pickup: 'Utility',
}
// Older saved assessments and the assistant may use the model's names
const CATEGORY_ALIASES = { sedan: 'Saloon', saloon: 'Saloon', sport: 'Sports Utility', utility: 'Sports Utility', suv: 'Sports Utility', 'sports utility': 'Sports Utility', jeep: 'Jeep', truck: 'Truck', pickup: 'Pickup' }
const normaliseCategory = v => (v && CATEGORY_ALIASES[String(v).trim().toLowerCase()]) || v
const normaliseForm = f => {
  if (!f) return f
  const out = { ...f }
  if (out.VehicleCategory) out.VehicleCategory = normaliseCategory(out.VehicleCategory)
  if (out.BasePolicy) out.BasePolicy = normaliseCover(out.BasePolicy)
  return out
}

// Form sections (every key in FIELDS appears exactly once)
const SECTIONS = [
  { title: 'Vehicle & cover', keys: ['Make', 'VehicleCategory', 'AgeOfVehicle', 'BasePolicy'] },
  { title: 'Policy', keys: ['Days_Policy_Accident', 'Days_Policy_Claim', 'AgentType', 'NumberOfCars'] },
  { title: 'Incident', keys: ['Fault', 'PoliceReportFiled', 'WitnessPresent', 'AccidentArea', 'Month', 'DayOfWeek', 'WeekOfMonth', 'Year'] },
  { title: 'The claim', keys: ['MonthClaimed', 'DayOfWeekClaimed', 'WeekOfMonthClaimed'] },
  { title: 'Claimant', keys: ['Sex', 'Age', 'AgeOfPolicyHolder', 'MaritalStatus', 'PastNumberOfClaims', 'AddressChange_Claim'] },
]
// Worked out in code from the dates on the documents. The assistant never sets
// these: language models get days of the week wrong.
const DERIVED_KEYS = new Set(['Month', 'DayOfWeek', 'Year', 'WeekOfMonth', 'MonthClaimed', 'DayOfWeekClaimed',
  'WeekOfMonthClaimed', 'AgeOfVehicle', 'AgeOfPolicyHolder', 'Days_Policy_Accident', 'Days_Policy_Claim'])

const FIELDS = {
  Fault:               { type: 'select',      label: 'Fault',                       opts: ['Policy Holder', 'Third Party'] },
  BasePolicy:          { type: 'select',      label: 'Cover Type',                  opts: ['Third Party', 'Comprehensive'] },
  VehicleCategory:     { type: 'select',      label: 'Vehicle Category',            opts: ['Saloon', 'Sports Utility', 'Jeep', 'Truck', 'Pickup'] },
  Month:               { type: 'select',      label: 'Accident Month',              opts: ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'] },
  DayOfWeek:           { type: 'select',      label: 'Accident Day',                opts: ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'] },
  DayOfWeekClaimed:    { type: 'select',      label: 'Claim Day',                   opts: ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'] },
  MonthClaimed:        { type: 'select',      label: 'Claim Month',                 opts: ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'] },
  Make:                { type: 'select+text', label: 'Vehicle Make',                opts: ['Honda','Toyota','Ford','Mazda','Chevrolet','Pontiac','Dodge','BMW','Mercedes','VW','Hyundai','Kia','Nissan','Peugeot','Lexus'] },
  Sex:                 { type: 'select',      label: 'Gender',                      opts: ['Male','Female'] },
  PoliceReportFiled:   { type: 'select',      label: 'Police Report Filed',         opts: ['Yes','No'] },
  WitnessPresent:      { type: 'select',      label: 'Independent Witness',         opts: ['Yes','No'] },
  AgeOfVehicle:        { type: 'text',        label: 'Age of Vehicle (years)' },
  AgeOfPolicyHolder:   { type: 'text',        label: 'Age of Policyholder (years)' },
  Age:                 { type: 'text',        label: 'Claimant Age' },
  Year:                { type: 'text',        label: 'Claim Year' },
  PastNumberOfClaims:  { type: 'text',        label: 'Past Number of Claims' },
}

const OPTIONAL_FIELDS = {
  MaritalStatus:        { type: 'select', label: 'Marital status',                 opts: ['Single','Married','Widow','Divorced'] },
  AccidentArea:         { type: 'select', label: 'Accident area',                  opts: ['Urban','Rural'] },
  AgentType:            { type: 'select', label: 'How the policy was sold',        opts: ['Internal','External'], optLabels: { Internal: 'Direct', External: 'Through a broker or agent' } },
  Days_Policy_Accident: { type: 'select', label: 'Days between policy start and loss', opts: ['none','1 to 7','8 to 15','15 to 30','more than 30'], optLabels: { none: 'Same day', '1 to 7': '1 to 7 days', '8 to 15': '8 to 15 days', '15 to 30': '15 to 30 days', 'more than 30': 'More than 30 days' } },
  Days_Policy_Claim:    { type: 'select', label: 'Days between policy start and claim', opts: ['none','1 to 7','8 to 15','15 to 30','more than 30'], optLabels: { none: 'Same day', '1 to 7': '1 to 7 days', '8 to 15': '8 to 15 days', '15 to 30': '15 to 30 days', 'more than 30': 'More than 30 days' } },
  AddressChange_Claim:  { type: 'select', label: 'Address change before the claim', opts: ['no change','under 6 months','1 year','2 to 3 years','4 to 8 years'], optLabels: { 'no change': 'No change', 'under 6 months': 'Under 6 months before', '1 year': 'About 1 year before', '2 to 3 years': '2 to 3 years before', '4 to 8 years': '4 to 8 years before' } },
  NumberOfCars:         { type: 'select', label: 'Vehicles on the policy',         opts: ['1 vehicle','2 vehicles','3 to 4','5 to 8','more than 8'] },
  WeekOfMonth:          { type: 'text',   label: 'Week of the month (loss)' },
  WeekOfMonthClaimed:   { type: 'text',   label: 'Week of the month (claim)' },
}

// Synthetic motor claim with several common red flags (recent policy, no police
// report, no witness, recent address change, prior claims). Used by
// "Try a sample claim" on the landing page. Not a real person or policy.
const SAMPLE_CLAIM = {
  vehicleNgn: '6800000',
  form: {
    Fault: 'Policy Holder', BasePolicy: 'Comprehensive', VehicleCategory: 'Saloon',
    Month: 'Nov', DayOfWeek: 'Saturday', DayOfWeekClaimed: 'Monday', MonthClaimed: 'Nov',
    Make: 'Toyota', Sex: 'Male', PoliceReportFiled: 'No',
    AgeOfVehicle: '9', AgeOfPolicyHolder: '27', Age: '27', Year: '2026',
    PastNumberOfClaims: '3', WitnessPresent: 'No',
  },
  advanced: {
    MaritalStatus: 'Single', AccidentArea: 'Urban', AgentType: 'External',
    Days_Policy_Accident: '15 to 30', Days_Policy_Claim: '15 to 30',
    AddressChange_Claim: 'under 6 months', NumberOfCars: '1 vehicle',
  },
}

function mapAgeOfVehicle(n) {
  if (n <= 0) return 'new'
  if (n <= 2) return '2 years'
  if (n <= 3) return '3 years'
  if (n <= 4) return '4 years'
  if (n <= 5) return '5 years'
  if (n <= 6) return '6 years'
  if (n <= 7) return '7 years'
  return 'more than 7'
}

function mapAgeOfHolder(n) {
  if (n <= 17) return '16 to 17'
  if (n <= 20) return '18 to 20'
  if (n <= 25) return '21 to 25'
  if (n <= 30) return '26 to 30'
  if (n <= 35) return '31 to 35'
  if (n <= 40) return '36 to 40'
  if (n <= 50) return '41 to 50'
  if (n <= 65) return '51 to 65'
  return 'over 65'
}

function mapPastClaims(n) {
  if (!n || n === 0) return 'none'
  if (n === 1) return '1'
  if (n <= 4) return '2 to 4'      // model categories: none, 1, 2 to 4, more than 4
  return 'more than 4'
}

function mapSupplements(n) {
  if (!n || n === 0) return 'none'
  if (n <= 2) return '1 to 2'
  if (n <= 5) return '3 to 5'
  return 'more than 5'
}

// Where an auto-filled value came from; shown until the operator changes the value
const SOURCE_TAG = {
  form: { text: 'From claim form', color: 'var(--ok)' },
  policy: { text: 'From policy', color: 'var(--ok)' },
  calculated: { text: 'Calculated', color: 'var(--accent)' },
  suggested: { text: 'Please check', color: 'var(--warning)' },
  operator: { text: 'From your note', color: 'var(--accent)' },
  edited: { text: 'Edited by you', color: 'var(--accent)' },
  entered: { text: 'Entered by you', color: 'var(--accent)' },
  needs: { text: 'Needs input', color: 'var(--warning)' },
}

// Where this field's current value came from
function srcFor(key, value, sources, required = false) {
  const s = sources?.[key]
  const v = String(value ?? '')
  if (s && String(s.value) === v) return s
  if (!v || v === '__other__') {
    return { source: 'needs', note: required ? 'Required to run the assessment.'
      : "Not on the documents. A standard value is used until you add it." }
  }
  if (s) return { source: 'edited', note: `Changed from ${s.value} (${(SOURCE_TAG[s.source]?.text || '').toLowerCase()})` }
  return { source: 'entered', note: 'Entered on this form.' }
}

function Field({ id, label, src, children }) {
  const tag = src && SOURCE_TAG[src.source]
  return (
    <div className="flex flex-col gap-1.5 min-w-0">
      <div className="flex items-baseline justify-between gap-2">
        <label htmlFor={id} style={{ fontSize: 13, fontWeight: 500, color: 'var(--ink-2)' }}>{label}</label>
        {tag && (
          <span title={src.note} style={{ fontSize: 12.5, fontWeight: 500, color: tag.color, whiteSpace: 'nowrap', cursor: 'help' }}>{tag.text}</span>
        )}
      </div>
      {children}
    </div>
  )
}

function renderField(key, def, value, onChange, sources, required = false) {
  const id = `f-${key}`
  const src = srcFor(key, value, sources, required)
  // Fields that still need input are highlighted so the operator can spot them
  const style = src.source === 'needs' ? { ...inputStyle, borderColor: 'var(--warning)', background: 'var(--warning-bg)' } : inputStyle
  if (def.type === 'text') {
    return (
      <Field key={key} id={id} label={def.label} src={src}>
        <input id={id} type="number" inputMode="numeric" value={value || ''} onChange={e => onChange(e.target.value)} style={style} className="focus:[border-color:var(--accent)]" />
      </Field>
    )
  }

  if (def.type === 'select+text') {
    const isOther = value === '__other__' || (value && !def.opts.includes(value))
    const textValue = isOther && value !== '__other__' ? value : ''
    return (
      <Field key={key} id={id} label={def.label} src={src}>
        <select id={id} value={isOther ? '__other__' : (value || '')} onChange={e => onChange(e.target.value)} style={style} className="focus:[border-color:var(--accent)]">
          <option value="">Select…</option>
          {def.opts.map(o => <option key={o} value={o} style={optStyle}>{o}</option>)}
          <option value="__other__" style={optStyle}>Other…</option>
        </select>
        {isOther && (
          <input aria-label={`${def.label}, other`} type="text" placeholder="Type the make" value={textValue} onChange={e => onChange(e.target.value)} style={inputStyle} className="focus:[border-color:var(--accent)]" />
        )}
      </Field>
    )
  }

  return (
    <Field key={key} id={id} label={def.label} src={src}>
      <select id={id} value={value || ''} onChange={e => onChange(e.target.value)} style={style} className="focus:[border-color:var(--accent)]">
        <option value="">Select…</option>
        {def.opts.map(o => <option key={o} value={o} style={optStyle}>{def.optLabels?.[o] || o}</option>)}
        {/* a saved value that is no longer offered (e.g. Collision on an old claim) stays visible */}
        {value && !def.opts.includes(value) && <option value={value} style={optStyle}>{value} (no longer offered)</option>}
      </select>
    </Field>
  )
}

function PhotoCheck({ exif }) {
  const ok = exif.has_metadata
  const d = exif.details || {}
  return (
    <section aria-label="Photo check" className="flex flex-col gap-2" style={{ border: '1px solid var(--line)', background: 'var(--surface)', padding: 14, fontSize: 13 }}>
      <div className="flex items-baseline justify-between gap-2">
        <h3 className="eyebrow" style={{ margin: 0 }}>Photo check</h3>
        <span style={{ fontWeight: 500, color: ok ? 'var(--ok)' : 'var(--warning)' }}>{ok ? 'Metadata found' : 'No metadata'}</span>
      </div>
      {ok ? (
        <dl className="grid gap-x-3 gap-y-1" style={{ margin: 0, gridTemplateColumns: 'auto minmax(0,1fr)' }}>
          {d.timestamp && (<><dt style={{ color: 'var(--muted)' }}>Taken</dt><dd style={{ margin: 0 }}>{d.timestamp_readable}</dd></>)}
          {d.device && (<><dt style={{ color: 'var(--muted)' }}>Device</dt><dd style={{ margin: 0 }}>{d.manufacturer} {d.device}</dd></>)}
          <dt style={{ color: 'var(--muted)' }}>Location</dt><dd style={{ margin: 0 }}>{d.gps_present ? 'Present' : 'Not found'}</dd>
          <dt style={{ color: 'var(--muted)' }}>Editing</dt><dd style={{ margin: 0, color: d.edit_detected ? 'var(--risk)' : undefined }}>{d.edit_detected ? d.software : 'None detected'}</dd>
        </dl>
      ) : (
        <p style={{ margin: 0, color: 'var(--ink-2)' }}>{exif.message}</p>
      )}
    </section>
  )
}

export default function FraudTool() {
  const { threadId: urlThreadId } = useParams()
  const navigate = useNavigate()
  const [fxRate, setFxRate]             = useState(1600)
  const [vehicleNgn, setVehicleNgn]     = useState('')
  const [loading, setLoading]           = useState(false)
  const [result, setResult]             = useState(null)
  const [error, setError]               = useState('')
  const [threadId, setThreadId]         = useState(urlThreadId || null)
  const [renamingId, setRenamingId]     = useState(null)
  const [renameValue, setRenameValue]   = useState('')
  const [confirmDeleteId, setConfirmDeleteId] = useState(null)
  
  // NEW: State to hold the dedicated Assessment History
  const [history, setHistory]           = useState([])
  const PENDING_ID = '__pending__'

  const [exifResult, setExifResult]   = useState(null)
  const [auditKey, setAuditKey]       = useState(0)
  const bumpAudit = () => setAuditKey(k => k + 1)

  const handleExifResult = (result) => {
    setExifResult(result)
    bumpAudit()
    const tid = threadId || urlThreadId
    if (tid && tid !== PENDING_ID) {
      localStorage.setItem(`exif_${tid}`, JSON.stringify(result))
    }
  }

  const [caseFile, setCaseFile] = useState(null)
  const [editTick, setEditTick] = useState(0) // bumps when the operator changes an input

  // Assistant panel width: the operator drags its left edge; remembered on this browser
  const ASSIST_DEFAULT = 380, ASSIST_MIN = 300
  // keep at least ~440px for the claim column and 260px for the past-assessments list
  const assistMax = () => Math.max(ASSIST_MIN, Math.min(960, window.innerWidth - 260 - 440))
  const [assistW, setAssistW] = useState(() => {
    try {
      const v = parseInt(localStorage.getItem('insurai.assistantWidth'), 10)
      return Number.isFinite(v) && v >= ASSIST_MIN ? v : ASSIST_DEFAULT
    } catch { return ASSIST_DEFAULT }
  })
  const saveAssistW = w => { try { localStorage.setItem('insurai.assistantWidth', String(w)) } catch { /* private mode */ } }
  useEffect(() => {
    // a smaller window shouldn't leave the panel wider than fits
    const fit = () => setAssistW(w => Math.min(w, assistMax()))
    fit()
    window.addEventListener('resize', fit)
    return () => window.removeEventListener('resize', fit)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])
  const [faultConfirmed, setFaultConfirmed] = useState(false)
  const [form, setForm] = useState(Object.fromEntries(Object.keys(FIELDS).map(k => [k, ''])))
  const [advanced, setAdvanced] = useState(Object.fromEntries(Object.keys(OPTIONAL_FIELDS).map(k => [k, ''])))

  const fetchHistory = () => {
    authFetch('/sessions')
      .then(r => r.json())
      .then(data => setHistory(data.filter(s => s.session_type === 'fraud')))
      .catch(() => setHistory([]))
  }

  useEffect(() => {
    getFxRate().then(setFxRate).catch(() => setFxRate(1600))
    fetchHistory()
  }, [])

  useEffect(() => {
    // Clear form whenever URL session changes (including going to /fraud with no ID)
    setResult(null)
    setError('')
    setVehicleNgn('')
    setForm(Object.fromEntries(Object.keys(FIELDS).map(k => [k, ''])))
    setAdvanced(Object.fromEntries(Object.keys(OPTIONAL_FIELDS).map(k => [k, ''])))
    setThreadId(urlThreadId || null)
    setCaseFile(null)

    if (!urlThreadId) { setExifResult(null); return }

    authFetch(`/fraud/sessions/${urlThreadId}/case`)
      .then(r => r.ok ? r.json() : { case: null })
      .then(d => { if (d.case) { setCaseFile(d.case); applyCase(d.case, null) } })
      .catch(() => {})

    try {
      const saved = localStorage.getItem(`exif_${urlThreadId}`)
      setExifResult(saved ? JSON.parse(saved) : null)
    } catch { setExifResult(null) }
    authFetch(`/fraud/sessions/${urlThreadId}`)
      .then(r => r.json())
      .then(data => {
        if (!data.form_data) return
        // New structure: form_data.raw — written by saveFraudResult
        const raw = data.form_data.raw
        if (raw) {
          if (raw.vehicleNgn) setVehicleNgn(String(raw.vehicleNgn))
          if (raw.form)       setForm(f => ({ ...f, ...normaliseForm(raw.form), ...(raw.advanced?.WitnessPresent && !raw.form.WitnessPresent ? { WitnessPresent: raw.advanced.WitnessPresent } : {}) }))
          if (raw.advanced)   setAdvanced(a => ({ ...a, ...raw.advanced }))
        } else {
          // Fallback: old flat structure written directly by /fraud/assess
          const fd = data.form_data
          if (data.vehicle_ngn) setVehicleNgn(String(data.vehicle_ngn))
          const nf = {}; Object.keys(FIELDS).forEach(k => nf[k] = fd[k] !== undefined ? String(fd[k]) : '')
          Object.assign(nf, normaliseForm(nf))
          setForm(nf)
          const na = {}; Object.keys(OPTIONAL_FIELDS).forEach(k => na[k] = fd[k] !== undefined ? String(fd[k]) : '')
          setAdvanced(na)
        }
        if (data.result) setResult(data.result)
      })
      .catch(err => console.error('Load assessment failed:', err))
  }, [urlThreadId])

  // "Try a sample claim" hand-off: prefill after the reset effect above has run
  const location = useLocation()
  const [sampleLoaded, setSampleLoaded] = useState(false)
  useEffect(() => {
    if (!location.state?.sample || urlThreadId) return
    navigate(location.pathname, { replace: true, state: null })
    setVehicleNgn(SAMPLE_CLAIM.vehicleNgn)
    setForm(f => ({ ...f, ...SAMPLE_CLAIM.form }))
    setAdvanced(a => ({ ...a, ...SAMPLE_CLAIM.advanced }))
    setSampleLoaded(true)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [location.key])
  useEffect(() => { if (urlThreadId) setSampleLoaded(false) }, [urlThreadId])

  const vehicleUsd = vehicleNgn ? nairaToUsd(parseFloat(vehicleNgn), fxRate) : null
  const vehicleBin = vehicleUsd ? usdToVehiclePriceBin(vehicleUsd) : null

  const set    = (key, val) => setForm(f => ({ ...f, [key]: val }))
  const setAdv = (key, val) => setAdvanced(a => ({ ...a, [key]: val }))
  // Changes made by the operator (not by loading or the documents) re-run the score
  const userSet    = key => val => { set(key, val); setEditTick(t => t + 1) }
  const userSetAdv = key => val => { setAdv(key, val); setEditTick(t => t + 1) }

  async function ensureThreadId() {
    if (threadId && threadId !== PENDING_ID) return threadId
    const data = await createFraudSession()
    const tid = data.thread_id
    setThreadId(tid)
    fetchHistory()
    return tid
  }

  const loadAssessment = (tid) => {
    if (tid === PENDING_ID) return
    setHistory(h => h.filter(s => s.thread_id !== PENDING_ID))
    navigate(`/fraud/${tid}`)
  }

  const handleNewAssessment = () => {
    setHistory(h => [
      { thread_id: PENDING_ID, title: 'New Assessment', session_type: 'fraud', updated_at: new Date().toISOString(), _pending: true },
      ...h.filter(s => s.thread_id !== PENDING_ID),
    ])
    navigate('/fraud')
  }

  function startRename(e, session) {
    e.stopPropagation()
    setRenamingId(session.thread_id)
    setRenameValue(session.title || 'Untitled')
    setConfirmDeleteId(null)
  }

  async function commitRename(threadIdToRename) {
    const title = renameValue.trim() || 'Untitled'
    setRenamingId(null)
    try {
      await authFetch(`/sessions/${threadIdToRename}`, {
        method: 'PATCH',
        body: JSON.stringify({ title }),
      })
      fetchHistory()
    } catch {}
  }

  function startDelete(e, threadIdToDelete) {
    e.stopPropagation()
    setConfirmDeleteId(threadIdToDelete)
    setRenamingId(null)
  }

  async function confirmDelete(threadIdToDelete) {
    try {
      await authFetch(`/sessions/${threadIdToDelete}`, { method: 'DELETE' })
      localStorage.removeItem(`exif_${threadIdToDelete}`)
      if (threadId === threadIdToDelete) handleNewAssessment()
      fetchHistory()
    } catch {}
    setConfirmDeleteId(null)
  }

  // Fill the form from a case file. A field is only filled if it is empty or still
  // holds the previous auto-filled value, so the operator's own edits are kept.
  const applyCase = (newCase, prevCase) => {
    const prev = prevCase?.fields || {}
    const keep = (cur, key) => !cur || cur === '__other__' || (prev[key] && String(prev[key].value) === String(cur))
    Object.entries(newCase?.fields || {}).forEach(([key, { value }]) => {
      const v = String(value)
      if (key === 'VehicleValueNGN') setVehicleNgn(cur => (keep(cur, key) ? v : cur))
      else if (FIELDS[key]) setForm(f => (keep(f[key], key) ? { ...f, [key]: v } : f))
      else if (OPTIONAL_FIELDS[key]) {
        setAdvanced(a => (keep(a[key], key) ? { ...a, [key]: v } : a))
      }
    })
  }
  const handleCase = (newCase) => {
    applyCase(newCase, caseFile)
    setCaseFile(newCase)
    bumpAudit()
    fetchHistory() // the title follows the verdict
    if (result) setEditTick(t => t + 1)
  }

  const reloadCase = (tid) => authFetch(`/fraud/sessions/${tid}/case`)
    .then(r => (r.ok ? r.json() : { case: null }))
    .then(d => { if (d.case) setCaseFile(d.case) })
    .catch(() => {})

  const handleFieldsExtracted = (fields) => {
    Object.entries(fields).forEach(([key, value]) => {
      if (DERIVED_KEYS.has(key)) return
      if (key === 'VehicleValueNGN') {
        setVehicleNgn(String(value))
      } else if (FIELDS[key]) {
        set(key, key === 'VehicleCategory' ? normaliseCategory(String(value)) : key === 'BasePolicy' ? normaliseCover(String(value)) : String(value))
      } else if (OPTIONAL_FIELDS[key]) {
        setAdv(key, String(value))
      }
    })
  }

  const handleSubmit = async (opts = {}) => {
    const silent = opts?.silent === true
    if (!vehicleBin) { if (!silent) setError('Enter vehicle value'); return }
    const missing = Object.keys(FIELDS).filter(k => !form[k] || form[k] === '__other__')
    if (missing.length) {
      if (!silent) setError(`Fill in: ${missing.map(k => FIELDS[k].label).join(', ')}`)
      return
    }
    setError(''); setLoading(true)
    if (!silent) setResult(null) // a re-run after an edit keeps the old score on screen until the new one arrives
    try {
      const payload = {
        ...form,
        VehicleCategory:    CATEGORY_TO_MODEL[form.VehicleCategory] || form.VehicleCategory,
        BasePolicy:         COVER_TO_MODEL[form.BasePolicy] || form.BasePolicy,
        Age:                parseInt(form.Age),
        Year:               parseInt(form.Year),
        VehiclePrice:       vehicleBin,
        AgeOfVehicle:       mapAgeOfVehicle(parseInt(form.AgeOfVehicle)),
        AgeOfPolicyHolder:  mapAgeOfHolder(parseInt(form.AgeOfPolicyHolder)),
        PastNumberOfClaims: mapPastClaims(parseInt(form.PastNumberOfClaims)),
        // Not asked: at first notification no repair supplements exist yet
        NumberOfSuppliments:'none',
        ...Object.fromEntries(Object.entries(advanced).filter(([, v]) => v !== '')),
        vehicle_ngn: parseFloat(vehicleNgn) || 0,
        ...(threadId && threadId !== PENDING_ID ? { thread_id: threadId } : {}),
        fault_confirmed: faultConfirmed,
      }
      const data = await assessClaim(payload)
      setResult(data)
      if (data?.thread_id) reloadCase(data.thread_id) // verdict now includes the score
      bumpAudit()

      // An unscored run (no policy schedule) has no result to save
      if (data?.thread_id && data.scored !== false) {
        setThreadId(data.thread_id)
        setHistory(h => h.filter(s => s.thread_id !== PENDING_ID))
        saveFraudResult(data.thread_id, {
          form_data: {
            processed: payload,
            raw: { vehicleNgn, form, advanced },
          },
          result:       data,
          vehicle_ngn:  parseFloat(vehicleNgn),
          vehicle_make: form.Make,
          base_policy:  form.BasePolicy,
        }).catch(err => console.error('Save failed:', err))
      }
      fetchHistory()
    } catch {
      setError('Assessment failed. Check backend.')
    } finally {
      setLoading(false)
    }
  }

  // Once a claim has been scored, editing any input re-scores it (after a short pause)
  useEffect(() => {
    if (!editTick || !result) return
    const t = setTimeout(() => handleSubmit({ silent: true }), 1200)
    return () => clearTimeout(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [editTick])

  const currentTitle = history.find(h => h.thread_id === threadId && !h._pending)?.title
  const assessmentsList = history.filter(h => !h._pending)

  return (
    <div className="flex flex-col h-full">
      {/* ── Page header ── */}
      <section className="flex-shrink-0 px-4 md:px-10 pt-6 md:pt-8 pb-5 md:pb-6" style={{ borderBottom: '1px solid var(--line)' }}>
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="flex flex-col gap-2 min-w-0">
            <div className="eyebrow">Fraud assessment · Motor</div>
            <h1 className="serif truncate" style={{ margin: 0, fontSize: 'clamp(26px, 3.2vw, 36px)', fontWeight: 500, lineHeight: 1.12, letterSpacing: '-0.015em' }}>
              {currentTitle || 'New assessment'}
            </h1>
            <span style={{ color: 'var(--muted)' }}>Fill in the claim, or attach a claim document and let the assistant fill it for you.</span>
          </div>
          <button className="btn-outline" onClick={handleNewAssessment}>New assessment</button>
        </div>
      </section>

      <div className="flex-1 min-h-0 overflow-y-auto lg:overflow-hidden flex flex-col lg:flex-row">
        {/* ── Past assessments ── */}
        <aside aria-label="Past assessments" className="order-last lg:order-none flex-shrink-0 lg:w-[260px] lg:overflow-y-auto sessions-scroll" style={{ background: 'var(--surface)', borderRight: '1px solid var(--line)', borderTop: '1px solid var(--line)' }}>
          <h2 className="eyebrow px-5 pt-5 pb-3" style={{ margin: 0 }}>Past assessments</h2>
          <ol className="px-3 pb-4" style={{ listStyle: 'none', margin: 0 }}>
            {assessmentsList.length === 0 && (
              <li className="px-2 py-2" style={{ color: 'var(--muted)', fontSize: 13 }}>None yet. Run one and it will appear here.</li>
            )}
            {assessmentsList.map(session => {
              const active = threadId === session.thread_id
              return (
                <li key={session.thread_id} style={{ borderBottom: '1px solid var(--line-soft)' }}>
                  {renamingId === session.thread_id ? (
                    <div className="px-2 py-2.5">
                      <label className="sr-only" htmlFor={`rn-${session.thread_id}`}>Rename assessment</label>
                      <input
                        id={`rn-${session.thread_id}`} autoFocus value={renameValue}
                        onChange={e => setRenameValue(e.target.value)}
                        onBlur={() => commitRename(session.thread_id)}
                        onKeyDown={e => { if (e.key === 'Enter') commitRename(session.thread_id); if (e.key === 'Escape') setRenamingId(null) }}
                        style={{ ...inputStyle, height: 36, borderColor: 'var(--accent)' }}
                      />
                    </div>
                  ) : confirmDeleteId === session.thread_id ? (
                    <div className="flex items-center gap-2 px-2 py-2.5" style={{ fontSize: 13 }}>
                      <span className="flex-1" style={{ color: 'var(--danger)' }}>Delete this assessment?</span>
                      <button onClick={() => confirmDelete(session.thread_id)} className="btn-outline" style={{ height: 30, padding: '0 10px', fontSize: 12, color: 'var(--danger)', borderColor: 'var(--danger)' }}>Delete</button>
                      <button onClick={() => setConfirmDeleteId(null)} className="btn-outline" style={{ height: 30, padding: '0 10px', fontSize: 12 }}>Cancel</button>
                    </div>
                  ) : (
                    <div className="group flex items-center gap-1 rounded" style={{ background: active ? 'var(--hover)' : 'transparent' }}>
                      <button
                        onClick={() => loadAssessment(session.thread_id)}
                        aria-current={active ? 'true' : undefined}
                        className="flex-1 min-w-0 text-left px-2 py-2.5"
                        style={{ border: 0, background: 'transparent', cursor: 'pointer', font: 'inherit', color: 'var(--ink)' }}
                      >
                        <span className="block truncate" style={{ fontWeight: active ? 600 : 400, fontSize: 13.5 }}>{session.title || 'Untitled'}</span>
                        <span className="mono block" style={{ fontSize: 11.5, color: 'var(--muted)' }}>
                          {new Date(session.updated_at).toLocaleDateString('en-GB', { day: 'numeric', month: 'short' })}
                        </span>
                      </button>
                      <div className="flex opacity-0 group-hover:opacity-100 group-focus-within:opacity-100 pr-1">
                        <button onClick={e => startRename(e, session)} className="btn-icon" style={{ width: 28, height: 28 }} aria-label={`Rename ${session.title || 'assessment'}`}>
                          <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M12 20h9" /><path d="M16.5 3.5a2.1 2.1 0 013 3L7 19l-4 1 1-4 12.5-12.5z" /></svg>
                        </button>
                        <button onClick={e => startDelete(e, session.thread_id)} className="btn-icon" style={{ width: 28, height: 28 }} aria-label={`Delete ${session.title || 'assessment'}`}>
                          <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6" /></svg>
                        </button>
                      </div>
                    </div>
                  )}
                </li>
              )
            })}
          </ol>
        </aside>

        {/* ── Verdict first, details on request ── */}
        <div className="flex-1 min-w-0 lg:overflow-y-auto px-4 md:px-8 py-6">
          <div className="max-w-[760px] flex flex-col gap-6">
            {(result || (caseFile && caseFile.verdict && caseFile.verdict.outcome !== 'pending')) && (
              <VerdictCard verdict={caseFile?.verdict || result?.verdict} threadId={threadId} riskLevel={result?.risk_level}
                assessed={!!result && !!threadId && threadId !== PENDING_ID} onRecorded={bumpAudit} />
            )}

            {sampleLoaded && (
              <div role="status" className="flex flex-wrap items-center justify-between gap-3" style={{ padding: '12px 14px', border: '1px solid var(--accent)', borderRadius: 4, background: 'var(--surface)', fontSize: 13.5 }}>
                <span><strong style={{ fontWeight: 600 }}>Sample claim loaded.</strong> Synthetic data: a 9-year-old Toyota sedan, all-perils cover, no police report.</span>
                <button onClick={handleSubmit} disabled={loading} className="btn-solid" style={{ height: 36 }}>{loading ? 'Assessing…' : 'Assess sample'}</button>
              </div>
            )}

            <div className="flex flex-col">
              {result && (
                <Section key={`model-${result.probability_pct}-${result.scored}`} title="Model score" defaultOpen
                  meta={loading ? 'Updating…' : result.scored === false ? 'Not scored yet' : `${result.probability_pct}% · ${result.risk_level.toLowerCase()} risk`}>
                  <RiskResult result={result} statusLine={(caseFile?.verdict || result?.verdict)?.status_line} />
                </Section>
              )}

              <Section key={`form-${!!result}`} title="Claim details" defaultOpen={!result}
                meta={result ? 'Every input, and where it came from' : 'Check the filled fields, then run the assessment'}>
            <form onSubmit={e => { e.preventDefault(); handleSubmit() }} className="flex flex-col gap-7" noValidate>
              <CaseFacts caseFile={caseFile} />
              <fieldset className="flex flex-col gap-4" style={{ border: 0, margin: 0, padding: 0 }}>
                <legend className="eyebrow w-full pb-2 mb-4" style={{ borderBottom: '1px solid var(--ink)' }}>Vehicle value</legend>
                <Field id="f-vehicle-ngn" label="Vehicle value (₦)" src={srcFor('VehicleValueNGN', vehicleNgn, caseFile?.fields, true)}>
                  <input
                    id="f-vehicle-ngn" type="text" inputMode="numeric" placeholder="e.g. 15,000,000"
                    value={vehicleNgn ? Number(vehicleNgn).toLocaleString('en-US') : ''}
                    onChange={e => { const raw = e.target.value.replace(/,/g, ''); if (raw === '' || /^\d+$/.test(raw)) { setVehicleNgn(raw); setEditTick(t => t + 1) } }}
                    style={{ ...inputStyle, maxWidth: 320 }} className="focus:[border-color:var(--accent)]"
                  />
                </Field>
              </fieldset>

              {SECTIONS.map(sec => (
                <fieldset key={sec.title} className="flex flex-col" style={{ border: 0, margin: 0, padding: 0 }}>
                  <legend className="eyebrow w-full pb-2 mb-4" style={{ borderBottom: '1px solid var(--ink)' }}>{sec.title}</legend>
                  <div className="grid gap-4 grid-cols-1 sm:grid-cols-2">
                    {sec.keys.map(key => FIELDS[key]
                      ? renderField(key, FIELDS[key], form[key], userSet(key), caseFile?.fields, true)
                      : renderField(key, OPTIONAL_FIELDS[key], advanced[key], userSetAdv(key), caseFile?.fields))}
                  </div>
                  {sec.keys.includes('Fault') && (
                    <label className="flex items-start gap-2.5 mt-3" style={{ fontSize: 13.5, color: 'var(--ink-2)', cursor: 'pointer' }}>
                      <input type="checkbox" checked={faultConfirmed} onChange={e => { setFaultConfirmed(e.target.checked); setEditTick(t => t + 1) }} style={{ width: 18, height: 18, marginTop: 2, accentColor: 'var(--accent)' }} />
                      <span><strong style={{ fontWeight: 600, color: 'var(--ink)' }}>Fault confirmed by a police report or loss adjuster.</strong> Leave unticked if fault only comes from the claimant's statement: it will be scored as unknown.</span>
                    </label>
                  )}
                </fieldset>
              ))}

              <div className="flex flex-col gap-3 pt-2" style={{ borderTop: '1px solid var(--line)' }}>
                <div role="alert" aria-live="assertive">
                  {error && <p style={{ margin: 0, padding: '10px 12px', borderRadius: 4, background: 'var(--danger-bg)', color: 'var(--danger)', fontSize: 13.5 }}>{error}</p>}
                </div>
                <button type="submit" disabled={loading} className="btn-solid self-start" style={{ height: 44, padding: '0 22px' }}>
                  {loading ? 'Assessing…' : 'Run assessment'}
                </button>
              </div>
            </form>
              </Section>

              <Section key={`docs-${!!caseFile}`} title="Documents" defaultOpen={!caseFile}
                meta={caseFile ? `${caseFile.documents?.length || 0} read${caseFile.needs_policy ? ' · missing: policy schedule' : ''}${(caseFile.photo_evidence || []).length ? ` · ${caseFile.photo_evidence.length} photos` : ''}` : 'Upload the claim form, policy and photos'}>
                <ClaimIntake ensureThreadId={ensureThreadId} caseFile={caseFile} onCase={handleCase} />
              </Section>

              {caseFile && (
                <Section key={`checks-${(caseFile.red_flags || []).length}`} title={`All checks (${(caseFile.red_flags || []).length})`}
                  defaultOpen={false}
                  meta={(() => { const f = caseFile.red_flags || []; const h = f.filter(x => x.level === 'high').length, m = f.filter(x => x.level === 'medium').length
                    return [h && `${h} high`, m && `${m} medium`, (f.length - h - m) && `${f.length - h - m} notes`].filter(Boolean).join(' · ') || 'None' })()}>
                  <RedFlags caseFile={caseFile} embedded />
                </Section>
              )}

              {threadId && threadId !== PENDING_ID && (
                <Section title="Audit trail" meta="Every step, who and when">
                  <AuditTimeline threadId={threadId} refreshKey={auditKey} />
                </Section>
              )}
            </div>
          </div>
        </div>

        {/* ── Assistant ── */}
        <aside aria-label="Assistant" className="relative flex-shrink-0 lg:w-[var(--assist-w)] h-[560px] lg:h-auto flex flex-col min-h-0"
          style={{ '--assist-w': `${assistW}px`, borderLeft: '1px solid var(--line)', borderTop: '1px solid var(--line)', background: 'var(--paper)' }}>
          <ResizeHandle value={assistW} min={ASSIST_MIN} max={assistMax} defaultValue={ASSIST_DEFAULT}
            onChange={setAssistW} onCommit={saveAssistW} label="Resize the assistant panel" />
          <div className="flex-1 min-h-0">
            <FraudChatPanel
              ensureThreadId={ensureThreadId}
              onFieldsExtracted={handleFieldsExtracted}
              existingThreadId={urlThreadId || null}
              onExifResult={handleExifResult}
              onActivity={bumpAudit}
              onCase={handleCase}
            />
          </div>
        </aside>
      </div>
    </div>
  )
}
