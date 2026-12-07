import { useEffect, useState } from 'react'
import { Link, Navigate, useLocation, useNavigate } from 'react-router-dom'
import { getToken } from '../lib/api'
import InsurAILogo from '../components/InsurAILogo'

const BASE = import.meta.env.VITE_API_URL || ''
const DEMO_USER = import.meta.env.VITE_DEMO_USER
const DEMO_PASS = import.meta.env.VITE_DEMO_PASS

function tokenValid(token) {
  try {
    const p = JSON.parse(atob(token.split('.')[1].replace(/-/g, '+').replace(/_/g, '/')))
    return !p.exp || p.exp * 1000 > Date.now()
  } catch { return false }
}

export default function Login() {
  const navigate = useNavigate()
  const location = useLocation()
  // Where to go after signing in (set by the landing page); default: the agent
  const next = location.state?.next || { path: '/chat' }

  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [showPass, setShowPass] = useState(false)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(null) // null | 'form' | 'demo'

  useEffect(() => {
    document.documentElement.classList.toggle('dark', localStorage.getItem('theme') === 'dark')
  }, [])

  const existing = getToken()
  if (existing && tokenValid(existing)) return <Navigate to={next.path} state={next.state} replace />

  async function signIn(user, pass, kind) {
    setError('')
    setLoading(kind)
    try {
      const res = await fetch(BASE + '/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username: user.trim(), password: pass }),
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok || !data.access_token) {
        setError(typeof data.detail === 'string' ? data.detail : 'Incorrect username or password.')
        return
      }
      sessionStorage.setItem('insurai_token', data.access_token)
      sessionStorage.setItem('insurai_user', data.username || user.trim())
      navigate(next.path, { replace: true, state: next.state })
    } catch {
      setError('Server unreachable. Make sure the API is running.')
    } finally {
      setLoading(null)
    }
  }

  const field = {
    width: '100%', height: 44, padding: '0 12px', borderRadius: 4, font: 'inherit', fontSize: 15,
    background: 'var(--surface)', border: '1px solid var(--line-strong)', color: 'var(--ink)', outline: 'none',
  }

  return (
    <div className="min-h-screen flex flex-col" style={{ background: 'var(--paper)', color: 'var(--ink)' }}>
      <header style={{ borderBottom: '1px solid var(--line)', background: 'var(--surface)' }}>
        <div className="mx-auto max-w-[1200px] px-4 md:px-8 flex items-center justify-between gap-4" style={{ minHeight: 64 }}>
          <Link to="/demo" className="flex items-center gap-2.5" style={{ color: 'var(--ink)', textDecoration: 'none' }}>
            <InsurAILogo size={32} />
            <span className="serif" style={{ fontSize: 24, fontWeight: 600, letterSpacing: '-0.01em' }}>InsurAI</span>
            <span className="hidden sm:inline" style={{ fontSize: 12, color: 'var(--muted)' }}>Claims intelligence</span>
          </Link>
          <Link to="/demo" style={{ color: 'var(--ink-2)' }}>Back to home</Link>
        </div>
      </header>

      <main className="flex-1 flex items-center justify-center px-4 py-12">
        <div className="w-full max-w-[400px] flex flex-col gap-8">
          <div className="flex flex-col gap-2">
            <span className="eyebrow">Staff access</span>
            <h1 className="serif" style={{ margin: 0, fontSize: 36, fontWeight: 500, lineHeight: 1.1, letterSpacing: '-0.015em' }}>Sign in</h1>
            <p style={{ margin: 0, color: 'var(--ink-2)' }}>Use the account your administrator created for you.</p>
          </div>

          <form onSubmit={e => { e.preventDefault(); signIn(username, password, 'form') }} className="flex flex-col gap-5" noValidate>
            <div className="flex flex-col gap-1.5">
              <label htmlFor="username" style={{ fontWeight: 500 }}>Username</label>
              <input
                id="username" type="text" autoComplete="username" autoFocus required
                value={username} onChange={e => setUsername(e.target.value)}
                className="focus:[border-color:var(--accent)]" style={field}
              />
            </div>
            <div className="flex flex-col gap-1.5">
              <label htmlFor="password" style={{ fontWeight: 500 }}>Password</label>
              <div className="relative">
                <input
                  id="password" type={showPass ? 'text' : 'password'} autoComplete="current-password" required
                  value={password} onChange={e => setPassword(e.target.value)}
                  className="focus:[border-color:var(--accent)]" style={{ ...field, paddingRight: 64 }}
                />
                <button
                  type="button"
                  onClick={() => setShowPass(v => !v)}
                  aria-pressed={showPass}
                  className="absolute right-1 top-1/2 -translate-y-1/2"
                  style={{ height: 36, padding: '0 10px', border: 0, background: 'transparent', color: 'var(--ink-2)', font: 'inherit', fontSize: 13, cursor: 'pointer' }}
                >
                  {showPass ? 'Hide' : 'Show'}
                </button>
              </div>
            </div>

            <div role="alert" aria-live="assertive" style={{ minHeight: error ? undefined : 0 }}>
              {error && (
                <p style={{ margin: 0, padding: '10px 12px', borderRadius: 4, background: 'var(--danger-bg)', color: 'var(--danger)', fontSize: 13.5 }}>{error}</p>
              )}
            </div>

            <button type="submit" className="btn-solid" style={{ height: 44 }} disabled={!!loading || !username.trim() || !password}>
              {loading === 'form' ? 'Signing in…' : 'Sign in'}
            </button>
          </form>

          {DEMO_USER && DEMO_PASS && (
            <div className="flex flex-col gap-3 pt-6" style={{ borderTop: '1px solid var(--line)' }}>
              <p style={{ margin: 0, color: 'var(--ink-2)', fontSize: 13.5 }}>
                No account? Explore with synthetic claims and policy data.
              </p>
              <button className="btn-outline" style={{ height: 44 }} disabled={!!loading} onClick={() => signIn(DEMO_USER, DEMO_PASS, 'demo')}>
                {loading === 'demo' ? 'Opening the demo…' : 'Continue with the demo account'}
              </button>
            </div>
          )}
        </div>
      </main>

      <footer className="px-4 py-6 text-center" style={{ fontSize: 12.5, color: 'var(--muted)', borderTop: '1px solid var(--line)' }}>
        Staff access only. Contact your administrator to create an account.
      </footer>
    </div>
  )
}
