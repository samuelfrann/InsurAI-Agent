import { useState, useEffect } from 'react'
import { Outlet, NavLink, useNavigate, useLocation } from 'react-router-dom'
import Sidebar from './Sidebar'
import { authFetch, logout } from '../lib/api'
import InsurAILogo from './InsurAILogo'

const NAV = [
  { label: 'Agent', path: '/chat' },
  { label: 'Fraud assessment', path: '/fraud' },
  { label: 'Dashboard', path: '/dashboard' },
  { label: 'Analytics', path: '/analytics' },
  { label: 'Audit trail', path: '/audit' },
  { label: 'Knowledge base', path: '/knowledge' },
]

// Safety net: if this page is opened on your own machine but talks to a remote
// backend (e.g. a production build served locally), say so in the top bar.
const LOCAL_HOSTS = ['localhost', '127.0.0.1']
const REMOTE_API_HOST = (() => {
  try {
    const api = import.meta.env.VITE_API_URL
    if (!api || !LOCAL_HOSTS.includes(window.location.hostname)) return null
    const host = new URL(api).hostname
    return LOCAL_HOSTS.includes(host) ? null : host
  } catch { return null }
})()

const isDesktop = () => typeof window !== 'undefined' && window.matchMedia('(min-width: 1024px)').matches

export default function Layout() {
  const [sessions, setSessions] = useState([])
  const [currentThreadId, setCurrentThreadId] = useState(null)
  const [darkMode, setDarkMode] = useState(() => localStorage.getItem('theme') === 'dark')
  const [historyOpen, setHistoryOpen] = useState(isDesktop)
  const navigate = useNavigate()
  const location = useLocation()
  // Conversation history belongs to the Agent page; other pages have their own lists
  const onChat = location.pathname.startsWith('/chat')
  const showHistory = historyOpen && onChat

  useEffect(() => {
    document.documentElement.classList.toggle('dark', darkMode)
    localStorage.setItem('theme', darkMode ? 'dark' : 'light')
  }, [darkMode])

  const username = sessionStorage.getItem('insurai_user') || 'Staff'
  const initial = (username || 'S').slice(0, 1).toUpperCase()

  const fetchSessions = () => {
    authFetch('/sessions')
      .then(r => {
        if (!r.ok) {
          if (r.status === 401) navigate('/login')
          return []
        }
        return r.json()
      })
      .then(data => setSessions(Array.isArray(data) ? data : []))
      .catch(() => setSessions([]))
  }

  useEffect(() => { fetchSessions() }, [])

  function newChat() {
    setCurrentThreadId(null)
    navigate('/chat')
    if (!isDesktop()) setHistoryOpen(false)
  }

  return (
    <div className="flex flex-col h-screen w-full overflow-hidden" style={{ background: 'var(--paper)', color: 'var(--ink)' }}>
      {/* ── Top bar ── */}
      <header
        className="flex-shrink-0 flex items-center justify-between gap-4 px-4 md:px-8"
        style={{ minHeight: 64, background: 'var(--surface)', borderBottom: '1px solid var(--line)' }}
      >
        <div className="flex items-center gap-3 md:gap-8 min-w-0 self-stretch">
          {onChat && <button
            className="btn-icon"
            onClick={() => setHistoryOpen(v => !v)}
            aria-label={historyOpen ? 'Hide history' : 'Show history'}
            aria-expanded={historyOpen}
            title="History"
          >
            <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <rect x="3" y="4" width="18" height="16" rx="1" /><path d="M9 4v16" />
            </svg>
          </button>}

          <div className="flex items-center gap-2.5 flex-shrink-0">
            <InsurAILogo size={32} />
            <span className="serif" style={{ fontSize: 24, fontWeight: 600, letterSpacing: '-0.01em' }}>InsurAI</span>
            <span className="hidden xl:inline" style={{ fontSize: 12, color: 'var(--muted)' }}>Claims intelligence</span>
          </div>

          <nav aria-label="Main" className="hidden md:flex items-stretch gap-6 lg:gap-7 self-stretch overflow-x-auto no-scrollbar">
            {NAV.map(item => (
              <NavLink
                key={item.path}
                to={item.path}
                className="flex items-center whitespace-nowrap"
                style={({ isActive }) => ({
                  minHeight: 44,
                  textDecoration: 'none',
                  color: isActive ? 'var(--ink)' : 'var(--muted)',
                  fontWeight: isActive ? 500 : 400,
                  borderBottom: `2px solid ${isActive ? 'var(--accent)' : 'transparent'}`,
                })}
              >
                {item.label}
              </NavLink>
            ))}
          </nav>
        </div>

        <div className="flex items-center gap-2 md:gap-3 flex-shrink-0">
          {REMOTE_API_HOST && (
            <span
              role="status"
              title="This local page is sending requests to a remote backend, not the one on this machine."
              className="mono hidden sm:inline-flex items-center"
              style={{ height: 28, padding: '0 10px', borderRadius: 2, fontSize: 11.5, border: '1px solid var(--risk-fill)', color: 'var(--risk)', background: 'var(--danger-bg)' }}
            >
              API: {REMOTE_API_HOST}
            </span>
          )}
          <button className="btn-solid hidden sm:inline-flex" onClick={newChat}>New chat</button>
          <button className="btn-icon sm:hidden" onClick={newChat} aria-label="New chat">
            <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true"><path d="M12 5v14M5 12h14" /></svg>
          </button>
          <button
            className="btn-icon"
            onClick={() => setDarkMode(v => !v)}
            aria-label={darkMode ? 'Switch to light theme' : 'Switch to dark theme'}
            title="Toggle theme"
          >
            {darkMode ? (
              <svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" aria-hidden="true">
                <circle cx="12" cy="12" r="4.5" />
                <path d="M12 2v2M12 20v2M4.2 4.2l1.4 1.4M18.4 18.4l1.4 1.4M2 12h2M20 12h2M4.2 19.8l1.4-1.4M18.4 5.6l1.4-1.4" />
              </svg>
            ) : (
              <svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M21 12.79A9 9 0 1111.21 3 7 7 0 0021 12.79z" />
              </svg>
            )}
          </button>
          <div className="hidden md:flex items-center gap-2.5 pl-1">
            <div
              className="serif flex items-center justify-center rounded-full"
              style={{ width: 34, height: 34, background: 'var(--ink)', color: 'var(--paper)', fontSize: 16 }}
              aria-hidden="true"
            >
              {initial}
            </div>
            <span className="hidden lg:inline" style={{ fontWeight: 500 }}>{username}</span>
          </div>
          <button className="btn-icon" onClick={logout} aria-label="Sign out" title="Sign out">
            <svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M9 21H5a2 2 0 01-2-2V5a2 2 0 012-2h4" /><path d="M16 17l5-5-5-5M21 12H9" />
            </svg>
          </button>
        </div>
      </header>

      {/* Mobile nav row */}
      <nav
        aria-label="Main"
        className="md:hidden flex-shrink-0 flex gap-6 px-4 overflow-x-auto no-scrollbar"
        style={{ background: 'var(--surface)', borderBottom: '1px solid var(--line)' }}
      >
        {NAV.map(item => (
          <NavLink
            key={item.path}
            to={item.path}
            className="flex items-center whitespace-nowrap"
            style={({ isActive }) => ({
              minHeight: 44,
              textDecoration: 'none',
              color: isActive ? 'var(--ink)' : 'var(--muted)',
              fontWeight: isActive ? 500 : 400,
              borderBottom: `2px solid ${isActive ? 'var(--accent)' : 'transparent'}`,
            })}
          >
            {item.label}
          </NavLink>
        ))}
      </nav>

      <div className="flex flex-1 min-h-0 relative">
        {/* History: inline column on desktop, overlay drawer below 1024px */}
        {showHistory && (
          <div
            className="lg:hidden fixed inset-0 z-40"
            style={{ background: 'rgba(20,20,18,0.35)' }}
            onClick={() => setHistoryOpen(false)}
            aria-hidden="true"
          />
        )}
        {showHistory && (
          <div className="fixed lg:static left-0 top-0 bottom-0 z-50 lg:z-auto h-full lg:h-auto flex-shrink-0">
            <Sidebar
              sessions={sessions}
              currentThreadId={currentThreadId}
              onClose={() => setHistoryOpen(false)}
              onNewChat={newChat}
              onLoadSession={(threadId, title, sessionType) => {
                setCurrentThreadId(threadId)
                navigate(sessionType === 'fraud' ? `/fraud/${threadId}` : '/chat')
                if (!isDesktop()) setHistoryOpen(false)
              }}
              onSessionsChange={fetchSessions}
            />
          </div>
        )}

        <main className="flex-1 min-w-0 h-full overflow-y-auto" style={{ background: 'var(--paper)' }}>
          <Outlet context={{ currentThreadId, setCurrentThreadId, fetchSessions, sessions, darkMode, setDarkMode }} />
        </main>
      </div>
    </div>
  )
}
