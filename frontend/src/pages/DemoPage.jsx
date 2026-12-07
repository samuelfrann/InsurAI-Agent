import { useEffect, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { getToken } from '../lib/api'
import InsurAILogo from '../components/InsurAILogo'

// ---- Wire these to your app ------------------------------------------------
const API_URL = import.meta.env.VITE_API_URL
const LOGIN_PATH = '/login'
const TOKEN_KEY = 'insurai_token'
const DEMO_USER = import.meta.env.VITE_DEMO_USER
const DEMO_PASS = import.meta.env.VITE_DEMO_PASS
// The walkthrough video: when it's ready, put the file in frontend/public
// (e.g. public/walkthrough.mp4) and set this to '/walkthrough.mp4'.
const WALKTHROUGH_VIDEO = null
// ----------------------------------------------------------------------------

const CLAIM_PROMPT =
  'Check this motor claim. Read the attached document, check it against the policy wording and NAICOM guidance, and tell me whether it needs investigation.'

const QUESTIONS = [
  'What makes a motor claim suspicious?',
  'What does NAICOM require for claims settlement?',
]

const STEPS = [
  ['Read', 'Extracts the details from the claim form and police report you upload.'],
  ['Check', 'Compares the claim with policy wording, CIIN texts and NAICOM guidance, and reads photo metadata.'],
  ['Score', 'Runs the motor fraud model and returns a probability with the factors behind it.'],
  ['Recommend', 'Writes a reasoned recommendation. Your team approves, declines or refers.'],
]

const PRINCIPLES = [
  ['Shows its evidence', 'Every recommendation lists the findings behind it, and the sources it read.'],
  ['Never decides for you', 'It recommends. A claims handler approves, declines or refers.'],
  ['Knows the Nigerian market', 'Answers in naira, from NAICOM rules and current motor tariffs.'],
  ['Hands off to a human', 'High-risk claims are flagged for an investigator, not auto-declined.'],
]

const TRUST = ['NAICOM & CIIN knowledge base', 'Human in the loop', 'Every tool step shown', 'Motor fraud model']

function tokenValid(token) {
  try {
    const p = JSON.parse(atob(token.split('.')[1].replace(/-/g, '+').replace(/_/g, '/')))
    return !p.exp || p.exp * 1000 > Date.now()
  } catch { return false }
}

function postLogin(asForm, signal) {
  const payload = { username: DEMO_USER, password: DEMO_PASS }
  return fetch(`${API_URL}${LOGIN_PATH}`, {
    method: 'POST',
    headers: { 'Content-Type': asForm ? 'application/x-www-form-urlencoded' : 'application/json' },
    body: asForm ? new URLSearchParams(payload) : JSON.stringify(payload),
    signal,
  })
}

function Spark({ size = 18 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M12 2c.4 4.6 2.9 7.6 8 8.4v1.2c-5.1.8-7.6 3.8-8 8.4h-.1c-.4-4.6-2.9-7.6-8-8.4v-1.2c5.1-.8 7.6-3.8 8-8.4z" />
    </svg>
  )
}

export default function DemoPage() {
  const navigate = useNavigate()
  const [mode, setMode] = useState('claim') // 'claim' | 'ask'
  const [text, setText] = useState('')
  const [file, setFile] = useState(null)
  const [dragging, setDragging] = useState(false)
  const [status, setStatus] = useState('idle') // idle | loading | error
  const [slow, setSlow] = useState(false)
  const [error, setError] = useState('')
  const taRef = useRef(null)
  const fileRef = useRef(null)

  // Respect the theme chosen inside the app
  useEffect(() => {
    document.documentElement.classList.toggle('dark', localStorage.getItem('theme') === 'dark')
  }, [])
  // Wake a sleeping backend early
  useEffect(() => { if (API_URL) fetch(API_URL).catch(() => {}) }, [])
  useEffect(() => {
    if (status !== 'loading') { setSlow(false); return }
    const t = setTimeout(() => setSlow(true), 4000)
    return () => clearTimeout(t)
  }, [status])
  useEffect(() => {
    const ta = taRef.current
    if (!ta) return
    ta.style.height = 'auto'
    ta.style.height = Math.min(ta.scrollHeight, 200) + 'px'
  }, [text])

  const loading = status === 'loading'

  /** Make sure we have a session (existing token or demo login), then go. */
  async function enter(path, state) {
    if (loading) return
    const existing = getToken()
    if (existing && tokenValid(existing)) { navigate(path, { state }); return }

    if (!API_URL || !DEMO_USER || !DEMO_PASS) {
      navigate('/login', { state: { next: { path, state } } })
      return
    }
    setStatus('loading'); setError('')
    sessionStorage.removeItem(TOKEN_KEY)
    sessionStorage.removeItem('insurai_user')
    const controller = new AbortController()
    const timeout = setTimeout(() => controller.abort(), 90000)
    try {
      let res = await postLogin(false, controller.signal)
      if (res.status === 422) res = await postLogin(true, controller.signal)
      if (!res.ok) {
        const body = await res.json().catch(() => ({}))
        const detail = Array.isArray(body.detail)
          ? body.detail.map(d => `${(d.loc || []).slice(-1)[0] || 'field'}: ${d.msg}`).join(', ')
          : body.detail
        throw new Error(detail || `The server returned an error (${res.status}). Try again in a moment.`)
      }
      const data = await res.json()
      if (!data.access_token) throw new Error('Login succeeded but no token was returned.')
      sessionStorage.setItem(TOKEN_KEY, data.access_token)
      sessionStorage.setItem('insurai_user', data.username || DEMO_USER)
      navigate(path, { replace: true, state })
    } catch (e) {
      setStatus('error')
      setError(e.name === 'AbortError' ? 'The server took too long to wake up. Try again.' : e.message || 'Could not reach the server. Try again.')
    } finally { clearTimeout(timeout) }
  }

  function readFile(f) {
    if (!f) return
    const reader = new FileReader()
    reader.onload = () => setFile({ data: reader.result.split(',')[1], type: f.type, name: f.name })
    reader.readAsDataURL(f)
    setMode('claim')
  }

  function submit(e) {
    e?.preventDefault()
    const q = text.trim()
    if (mode === 'claim') {
      if (!q && !file) { fileRef.current?.click(); return }
      enter('/chat', { autoSend: true, draft: q || CLAIM_PROMPT, file })
    } else {
      if (!q) { taRef.current?.focus(); return }
      enter('/chat', { autoSend: true, draft: q })
    }
  }

  const placeholder = mode === 'claim'
    ? 'Drop a claim form, police report or photo, or describe the claim…'
    : 'Ask anything about motor claims, policy wording or NAICOM rules…'

  return (
    <div className="min-h-screen" style={{ background: 'var(--paper)', color: 'var(--ink)' }}>
      {/* ── Header ── */}
      <header style={{ borderBottom: '1px solid var(--line)', background: 'var(--surface)' }}>
        <div className="mx-auto max-w-[1200px] px-4 md:px-8 flex flex-wrap items-center justify-between gap-4" style={{ minHeight: 64 }}>
          <div className="flex items-center gap-2.5">
            <InsurAILogo size={32} />
            <span className="serif" style={{ fontSize: 24, fontWeight: 600, letterSpacing: '-0.01em' }}>InsurAI</span>
            <span className="hidden sm:inline" style={{ fontSize: 12, color: 'var(--muted)' }}>Claims intelligence</span>
          </div>
          <nav aria-label="Page" className="hidden md:flex gap-7">
            {[['How it works', '#how'], ['Principles', '#principles'], ['For insurers', '#api']].map(([l, h]) => (
              <a key={h} href={h} style={{ color: 'var(--muted)', textDecoration: 'none' }} className="hover:[color:var(--ink)]">{l}</a>
            ))}
          </nav>
          <div className="flex items-center gap-3">
            <Link to="/login" style={{ color: 'var(--ink)' }}>Sign in</Link>
            <button className="btn-solid" onClick={() => enter('/chat')} disabled={loading}>Enter the demo</button>
          </div>
        </div>
      </header>

      <main>
        {/* ── Hero + composer ── */}
        <section className="px-4 md:px-8 pt-14 md:pt-24 pb-14 md:pb-20">
          <div className="mx-auto max-w-[860px] flex flex-col items-center text-center gap-6">
            <span className="eyebrow">Motor claims · Nigeria</span>
            <h1 className="serif" style={{ margin: 0, fontSize: 'clamp(38px, 6vw, 64px)', fontWeight: 500, lineHeight: 1.05, letterSpacing: '-0.02em' }}>
              Motor claims, checked in minutes.
              <span className="block" style={{ fontStyle: 'italic', color: 'var(--ink-2)' }}>Catch the fraud before you pay.</span>
            </h1>
            <p style={{ margin: 0, maxWidth: 620, fontSize: 17, lineHeight: 1.6, color: 'var(--ink-2)' }}>
              InsurAI reads the claim, checks the policy wording and photos, scores the risk,
              and recommends a decision. Your team approves.
            </p>

            {/* Mode toggle */}
            <div role="radiogroup" aria-label="What do you want to do?" className="inline-flex mt-2" style={{ border: '1px solid var(--line-strong)', borderRadius: 4, padding: 3, background: 'var(--surface)' }}>
              {[['claim', 'Check a claim'], ['ask', 'Ask anything']].map(([id, label]) => (
                <button
                  key={id}
                  role="radio"
                  aria-checked={mode === id}
                  onClick={() => { setMode(id); taRef.current?.focus() }}
                  style={{
                    height: 36, padding: '0 16px', border: 0, borderRadius: 2, font: 'inherit', cursor: 'pointer',
                    fontWeight: mode === id ? 500 : 400,
                    background: mode === id ? 'var(--ink)' : 'transparent',
                    color: mode === id ? 'var(--paper)' : 'var(--ink-2)',
                  }}
                >
                  {label}
                </button>
              ))}
            </div>

            {/* Composer */}
            <form onSubmit={submit} className="w-full text-left">
              <div
                onDragOver={e => { e.preventDefault(); setDragging(true) }}
                onDragLeave={() => setDragging(false)}
                onDrop={e => { e.preventDefault(); setDragging(false); readFile(e.dataTransfer.files?.[0]) }}
                className="flex flex-col gap-3 focus-within:[border-color:var(--accent)]"
                style={{
                  border: `1px ${dragging ? 'dashed' : 'solid'} ${dragging ? 'var(--accent)' : 'var(--line-strong)'}`,
                  borderRadius: 4, background: 'var(--surface)', padding: '16px 16px 12px 18px',
                  boxShadow: '0 1px 0 var(--line-soft), 0 12px 32px -18px rgba(27,30,36,0.25)',
                }}
              >
                <label htmlFor="hero-msg" className="sr-only">{placeholder}</label>
                <textarea
                  id="hero-msg"
                  ref={taRef}
                  rows={2}
                  value={text}
                  onChange={e => setText(e.target.value)}
                  onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) submit(e) }}
                  placeholder={placeholder}
                  className="w-full bg-transparent outline-none resize-none"
                  style={{ border: 0, font: 'inherit', fontSize: 16, lineHeight: 1.55, color: 'var(--ink)', minHeight: 52 }}
                />
                {file && (
                  <div className="flex items-center gap-2 self-start" style={{ fontSize: 13, color: 'var(--ink-2)', border: '1px solid var(--line)', borderRadius: 2, padding: '4px 4px 4px 10px' }}>
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true"><path d="M14 3H6v18h12V7l-4-4z" /><path d="M14 3v4h4" /></svg>
                    <span className="truncate" style={{ maxWidth: 280 }}>{file.name}</span>
                    <button type="button" className="btn-icon" style={{ width: 28, height: 28 }} onClick={() => setFile(null)} aria-label={`Remove ${file.name}`}>
                      <svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18" /></svg>
                    </button>
                  </div>
                )}
                <div className="flex items-center justify-between gap-3">
                  <div className="flex items-center gap-2">
                    <input ref={fileRef} type="file" className="hidden" accept=".pdf,.png,.jpg,.jpeg,.webp" onChange={e => { readFile(e.target.files?.[0]); e.target.value = '' }} />
                    <button type="button" className="btn-icon" onClick={() => fileRef.current?.click()} aria-label="Attach a claim document or photo" title="Attach a PDF or photo">
                      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M21 11.5l-8.6 8.6a5 5 0 0 1-7.1-7.1l8.6-8.6a3.5 3.5 0 0 1 5 5l-8.6 8.6a2 2 0 0 1-2.8-2.8l7.9-7.9" /></svg>
                    </button>
                    <span className="inline-flex items-center gap-1.5" style={{ height: 28, padding: '0 10px', border: '1px solid var(--line)', borderRadius: 2, fontSize: 12.5, color: 'var(--ink-2)' }}>
                      <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M5 17h14l-1.5-5.5A2 2 0 0015.6 10H8.4a2 2 0 00-1.9 1.5L5 17z" /><circle cx="8" cy="17.5" r="1.5" /><circle cx="16" cy="17.5" r="1.5" /></svg>
                      Motor
                    </span>
                  </div>
                  <button type="submit" className="btn-solid" disabled={loading}>
                    {loading ? 'Opening…' : mode === 'claim' ? 'Check claim' : 'Ask'}
                  </button>
                </div>
              </div>
            </form>

            {/* Chips */}
            <div className="flex flex-wrap justify-center gap-2">
              <button
                onClick={() => enter('/fraud', { sample: true })}
                disabled={loading}
                className="inline-flex items-center gap-2"
                style={{ height: 36, padding: '0 14px', borderRadius: 999, border: '1px solid var(--accent)', background: 'var(--accent)', color: 'var(--on-accent)', font: 'inherit', fontSize: 13.5, fontWeight: 500, cursor: 'pointer' }}
              >
                <Spark size={14} /> Try a sample claim
              </button>
              {QUESTIONS.map(q => (
                <button
                  key={q}
                  onClick={() => enter('/chat', { autoSend: true, draft: q })}
                  disabled={loading}
                  className="hover:[background:var(--hover)]"
                  style={{ height: 36, padding: '0 14px', borderRadius: 999, border: '1px solid var(--line-strong)', background: 'transparent', color: 'var(--ink)', font: 'inherit', fontSize: 13.5, cursor: 'pointer' }}
                >
                  {q}
                </button>
              ))}
            </div>

            <div role="status" aria-live="polite" className="min-h-[1.5rem]" style={{ fontSize: 13.5 }}>
              {loading && slow && <span style={{ color: 'var(--muted)' }}>The server is waking up. This can take up to a minute on the first visit.</span>}
              {status === 'error' && <span style={{ color: 'var(--danger)' }}>{error}</span>}
            </div>
          </div>
        </section>

        {/* ── Trust strip ── */}
        <section aria-label="Built for regulated claims work" style={{ borderTop: '1px solid var(--line)', borderBottom: '1px solid var(--line)', background: 'var(--surface)' }}>
          <ul className="mx-auto max-w-[1200px] px-4 md:px-8 py-5 grid grid-cols-2 md:grid-cols-4 gap-4" style={{ listStyle: 'none', margin: '0 auto' }}>
            {TRUST.map(t => (
              <li key={t} className="eyebrow flex items-center gap-2.5" style={{ color: 'var(--ink-2)' }}>
                <span aria-hidden="true" style={{ width: 6, height: 6, background: 'var(--accent)', flex: 'none' }} />
                {t}
              </li>
            ))}
          </ul>
        </section>

        {/* ── Walkthrough video ── */}
        <section id="video" aria-labelledby="video-title" className="px-4 md:px-8 pt-16 md:pt-24">
          <div className="mx-auto max-w-[1200px] flex flex-col gap-5">
            <h2 id="video-title" className="serif" style={{ margin: 0, fontSize: 'clamp(24px, 3vw, 32px)', fontWeight: 500, lineHeight: 1.15, letterSpacing: '-0.01em' }}>
              Watch one claim go through
            </h2>
            {WALKTHROUGH_VIDEO ? (
              <video src={WALKTHROUGH_VIDEO} controls preload="metadata" className="w-full" style={{ aspectRatio: '16 / 9', background: '#1B1E24', borderRadius: 4 }} />
            ) : (
              <div className="relative w-full flex flex-col items-center justify-center gap-4"
                style={{ aspectRatio: '16 / 9', background: '#1B1E24', color: '#E8E4DA', borderRadius: 4 }}>
                <span aria-hidden="true" className="flex items-center justify-center"
                  style={{ width: 64, height: 64, borderRadius: '50%', border: '1px solid rgba(232,228,218,0.35)', background: 'rgba(232,228,218,0.08)' }}>
                  <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor"><path d="M8 5.5v13l11-6.5z" /></svg>
                </span>
                <p style={{ margin: 0, fontSize: 15 }}>Video coming soon</p>
              </div>
            )}
          </div>
        </section>

        {/* ── How it works ── */}
        <section id="how" className="px-4 md:px-8 py-16 md:py-24">
          <div className="mx-auto max-w-[1200px] flex flex-col gap-10">
            <div className="flex flex-col gap-3 max-w-[640px]">
              <span className="eyebrow">How it works</span>
              <h2 className="serif" style={{ margin: 0, fontSize: 'clamp(28px, 3.6vw, 40px)', fontWeight: 500, lineHeight: 1.12, letterSpacing: '-0.015em' }}>
                From upload to recommendation in four checks.
              </h2>
            </div>
            <ol className="grid gap-8 sm:grid-cols-2 lg:grid-cols-4" style={{ listStyle: 'none', margin: 0, padding: 0 }}>
              {STEPS.map(([t, d], i) => (
                <li key={t} className="flex flex-col gap-3 pt-4" style={{ borderTop: '1px solid var(--ink)' }}>
                  <span className="serif" style={{ fontSize: 28, color: 'var(--muted)', lineHeight: 1 }}>{i + 1}</span>
                  <h3 style={{ margin: 0, fontSize: 17, fontWeight: 600 }}>{t}</h3>
                  <p style={{ margin: 0, color: 'var(--ink-2)' }}>{d}</p>
                </li>
              ))}
            </ol>
          </div>
        </section>

        {/* ── Principles + example ── */}
        <section id="principles" className="px-4 md:px-8 py-16 md:py-24" style={{ background: 'var(--surface)', borderTop: '1px solid var(--line)', borderBottom: '1px solid var(--line)' }}>
          <div className="mx-auto max-w-[1200px] grid gap-12 lg:grid-cols-2 lg:gap-16">
            <div className="flex flex-col gap-8">
              <div className="flex flex-col gap-3">
                <span className="eyebrow">Principles</span>
                <h2 className="serif" style={{ margin: 0, fontSize: 'clamp(30px, 4vw, 46px)', fontWeight: 500, lineHeight: 1.08, letterSpacing: '-0.02em' }}>
                  Not a score.<br />A reasoned recommendation.
                </h2>
                <p style={{ margin: 0, color: 'var(--ink-2)', maxWidth: 520, fontSize: 15.5 }}>
                  A number alone doesn't help a claims handler. InsurAI explains what it found,
                  where it found it, and what it would do, then leaves the decision with your team.
                </p>
              </div>
              <dl className="grid gap-6 sm:grid-cols-2" style={{ margin: 0 }}>
                {PRINCIPLES.map(([t, d]) => (
                  <div key={t} className="flex flex-col gap-1.5">
                    <dt style={{ fontWeight: 600 }}>{t}</dt>
                    <dd style={{ margin: 0, color: 'var(--ink-2)', fontSize: 13.5 }}>{d}</dd>
                  </div>
                ))}
              </dl>
            </div>

            {/* Illustrative output */}
            <figure className="flex flex-col gap-3" style={{ margin: 0 }}>
              <div style={{ border: '1px solid var(--line)', background: 'var(--paper)', padding: 'clamp(20px, 3vw, 32px)' }} className="flex flex-col gap-4">
                <div className="eyebrow flex flex-wrap items-center gap-3">
                  <span className="mono" style={{ letterSpacing: '0.02em' }}>MTR-0187</span>
                  <span aria-hidden="true">·</span>
                  <span>Motor · Comprehensive</span>
                  <span style={{ display: 'inline-flex', alignItems: 'center', height: 24, padding: '0 10px', border: '1px solid var(--risk-fill)', color: 'var(--risk)', borderRadius: 2, letterSpacing: '0.06em' }}>
                    Referral advised
                  </span>
                </div>
                <h3 className="serif" style={{ margin: 0, fontSize: 24, fontWeight: 500, lineHeight: 1.25 }}>
                  Refer to investigation before settlement.
                </h3>
                <ol style={{ listStyle: 'none', margin: 0, padding: 0, borderTop: '1px solid var(--ink)' }}>
                  {[
                    ['Loss soon after inception.', 'Date of loss is 19 days after the policy started.'],
                    ['Photo dates don’t match.', 'Two photos carry capture dates before the reported accident.'],
                    ['Estimate is high for the damage shown.', '₦2.45m repair estimate on a ₦6.8m vehicle.'],
                  ].map(([b, r], i) => (
                    <li key={b} className="grid" style={{ gridTemplateColumns: '28px minmax(0,1fr)', gap: 12, padding: '12px 0', borderBottom: '1px solid var(--line-soft)' }}>
                      <span className="serif" style={{ fontSize: 18, color: 'var(--muted)' }}>{i + 1}</span>
                      <span><strong style={{ fontWeight: 600 }}>{b}</strong> {r}</span>
                    </li>
                  ))}
                </ol>
                <div className="flex items-baseline justify-between gap-4 flex-wrap">
                  <span className="serif" style={{ fontStyle: 'italic', color: 'var(--ink-2)' }}>The decision is yours.</span>
                  <span className="mono" style={{ fontSize: 12, color: 'var(--muted)' }}>fraud model → 0.78 · high</span>
                </div>
              </div>
              <figcaption style={{ fontSize: 12.5, color: 'var(--muted)' }}>Illustrative output on a synthetic claim.</figcaption>
            </figure>
          </div>
        </section>

        {/* ── API ── */}
        <section id="api" className="px-4 md:px-8 py-16 md:py-24">
          <div className="mx-auto max-w-[1200px] grid gap-10 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)] lg:items-center">
            <div className="flex flex-col gap-4">
              <span className="eyebrow">For insurers</span>
              <h2 className="serif" style={{ margin: 0, fontSize: 'clamp(28px, 3.6vw, 40px)', fontWeight: 500, lineHeight: 1.12, letterSpacing: '-0.015em' }}>
                Plug InsurAI into your claims system.
              </h2>
              <p style={{ margin: 0, color: 'var(--ink-2)', fontSize: 15.5 }}>
                Send a claim from your core system and get the outcome back, with the reasons in plain
                words. It is the same assistant your claims team uses on screen.
              </p>
              <ul className="flex flex-col gap-2" style={{ listStyle: 'none', margin: 0, padding: 0 }}>
                {['Check a motor claim for fraud', 'Read the claim form, policy schedule and photos', 'Check when and where damage photos were taken'].map(d => (
                  <li key={d} style={{ paddingBottom: 8, borderBottom: '1px solid var(--line-soft)', color: 'var(--ink-2)', fontSize: 14.5 }}>{d}</li>
                ))}
              </ul>
            </div>
            <div className="grid gap-6 sm:grid-cols-2" style={{ border: '1px solid var(--line)', background: 'var(--surface)', padding: 24, borderRadius: 4 }}>
              <div className="flex flex-col gap-3">
                <span className="eyebrow">Your claims system sends</span>
                <ul className="flex flex-col gap-2" style={{ listStyle: 'none', margin: 0, padding: 0 }}>
                  {['The claim form', 'The policy schedule', 'Photos of the damage'].map(d => (
                    <li key={d} style={{ paddingBottom: 8, borderBottom: '1px solid var(--line-soft)' }}>{d}</li>
                  ))}
                </ul>
              </div>
              <div className="flex flex-col gap-3">
                <span className="eyebrow">InsurAI sends back one of</span>
                <ul className="flex flex-col gap-2" style={{ listStyle: 'none', margin: 0, padding: 0 }}>
                  {[['Refer to investigation', 'var(--raise)'], ['Review before paying', 'var(--warning)'], ['No red flags found', 'var(--ok)']].map(([d, c]) => (
                    <li key={d} className="flex items-center gap-2.5" style={{ paddingBottom: 8, borderBottom: '1px solid var(--line-soft)', fontWeight: 500 }}>
                      <span aria-hidden="true" style={{ width: 10, height: 10, borderRadius: 2, background: c, flex: 'none' }} />{d}
                    </li>
                  ))}
                </ul>
              </div>
              <p className="sm:col-span-2" style={{ margin: 0, fontSize: 13.5, color: 'var(--ink-2)' }}>
                Each outcome comes with the reasons behind it and is saved to the audit trail. Your team makes the final decision.
              </p>
            </div>
          </div>
        </section>

        {/* ── Closing CTA ── */}
        <section className="px-4 md:px-8 py-16" style={{ borderTop: '1px solid var(--line)', background: 'var(--surface)' }}>
          <div className="mx-auto max-w-[1200px] flex flex-wrap items-center justify-between gap-6">
            <h2 className="serif" style={{ margin: 0, fontSize: 'clamp(24px, 3vw, 32px)', fontWeight: 500 }}>See it on a claim.</h2>
            <div className="flex flex-wrap gap-3">
              <button className="btn-solid" onClick={() => enter('/fraud', { sample: true })} disabled={loading}>Try a sample claim</button>
              <button className="btn-outline" onClick={() => enter('/chat')} disabled={loading}>Open the agent</button>
            </div>
          </div>
        </section>
      </main>

      <footer className="px-4 md:px-8 py-8" style={{ borderTop: '1px solid var(--line)' }}>
        <div className="mx-auto max-w-[1200px] flex flex-wrap justify-between gap-4" style={{ fontSize: 13, color: 'var(--muted)' }}>
          <span><span className="serif" style={{ fontSize: 16, color: 'var(--ink)', fontWeight: 600 }}>InsurAI</span> · Working prototype</span>
          <span>All claims and policy data in the demo are synthetic. A person makes every decision.</span>
        </div>
      </footer>

      {/* Floating assistant button */}
      <button
        onClick={() => { window.scrollTo({ top: 0, behavior: 'smooth' }); setTimeout(() => taRef.current?.focus(), 350) }}
        aria-label="Ask InsurAI"
        title="Ask InsurAI"
        className="fixed z-30 flex items-center justify-center hover:[background:var(--accent-hover)]"
        style={{ right: 20, bottom: 20, width: 52, height: 52, borderRadius: '50%', border: 0, background: 'var(--accent)', color: 'var(--on-accent)', cursor: 'pointer', boxShadow: '0 8px 24px -8px rgba(27,30,36,0.45)' }}
      >
        <Spark size={22} />
      </button>
    </div>
  )
}
