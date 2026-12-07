import { useState } from 'react'
import { authFetch } from '../lib/api'

function formatWhen(ts) {
  if (!ts) return ''
  const d = new Date(ts)
  if (isNaN(d)) return ''
  const now = new Date()
  const sameDay = d.toDateString() === now.toDateString()
  if (sameDay) return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
  const yesterday = new Date(now); yesterday.setDate(now.getDate() - 1)
  if (d.toDateString() === yesterday.toDateString()) return 'Yesterday'
  return d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short' })
}

/**
 * History panel: the list of past conversations, with rename and delete.
 * Navigation now lives in the top bar (Layout.jsx).
 */
export default function Sidebar({
  sessions = [],
  currentThreadId = null,
  onNewChat = () => {},
  onLoadSession = () => {},
  onSessionsChange = () => {},
  onClose = () => {},
}) {
  const [renamingId, setRenamingId] = useState(null)
  const [renameValue, setRenameValue] = useState('')
  const [confirmDeleteId, setConfirmDeleteId] = useState(null)

  const safeSessions = Array.isArray(sessions) ? sessions : []
  const chatSessions = safeSessions.filter(s => s.session_type === 'chat' || !s.session_type)

  function startRename(e, session) {
    e.stopPropagation()
    setRenamingId(session.thread_id)
    setRenameValue(session.title || 'Untitled')
    setConfirmDeleteId(null)
  }

  async function commitRename(threadId) {
    const title = renameValue.trim() || 'Untitled'
    setRenamingId(null)
    try {
      await authFetch(`/sessions/${threadId}`, { method: 'PATCH', body: JSON.stringify({ title }) })
      onSessionsChange()
    } catch {}
  }

  async function confirmDelete(threadId) {
    try {
      await authFetch(`/sessions/${threadId}`, { method: 'DELETE' })
      if (currentThreadId === threadId) onNewChat()
      else onSessionsChange()
    } catch {}
    setConfirmDeleteId(null)
  }

  const iconBtn = {
    width: 28, height: 28, display: 'inline-flex', alignItems: 'center', justifyContent: 'center',
    border: 0, borderRadius: 4, background: 'transparent', color: 'var(--muted)', cursor: 'pointer', flex: 'none',
  }

  return (
    <aside
      aria-label="History"
      className="flex flex-col h-full overflow-hidden"
      style={{ width: 280, background: 'var(--surface)', borderRight: '1px solid var(--line)' }}
    >
      <div className="flex items-center justify-between px-5 pt-5 pb-3 flex-shrink-0">
        <h2 className="eyebrow" style={{ margin: 0 }}>Conversations</h2>
        <button className="btn-icon lg:hidden" onClick={onClose} aria-label="Close history">
          <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18" /></svg>
        </button>
      </div>

      <ol className="flex-1 overflow-y-auto sessions-scroll px-3 pb-4 min-h-0" style={{ listStyle: 'none', margin: 0 }}>
        {chatSessions.length === 0 && (
          <li className="px-2 py-2" style={{ color: 'var(--muted)', fontSize: 13 }}>
            No conversations yet. Start one with <strong style={{ fontWeight: 500, color: 'var(--ink-2)' }}>New chat</strong>.
          </li>
        )}

        {chatSessions.map(session => {
          const active = session.thread_id === currentThreadId
          const when = formatWhen(session.updated_at || session.created_at)
          return (
            <li key={session.thread_id} style={{ borderBottom: '1px solid var(--line-soft)' }}>
              {renamingId === session.thread_id ? (
                <div className="px-2 py-2.5">
                  <label className="sr-only" htmlFor={`rename-${session.thread_id}`}>Rename conversation</label>
                  <input
                    id={`rename-${session.thread_id}`}
                    autoFocus
                    value={renameValue}
                    onChange={e => setRenameValue(e.target.value)}
                    onBlur={() => commitRename(session.thread_id)}
                    onKeyDown={e => {
                      if (e.key === 'Enter') commitRename(session.thread_id)
                      if (e.key === 'Escape') setRenamingId(null)
                    }}
                    className="w-full outline-none"
                    style={{
                      height: 36, padding: '0 10px', borderRadius: 4, font: 'inherit', fontSize: 13,
                      background: 'var(--paper)', border: '1px solid var(--accent)', color: 'var(--ink)',
                    }}
                  />
                </div>
              ) : confirmDeleteId === session.thread_id ? (
                <div className="flex items-center gap-2 px-2 py-2.5" style={{ fontSize: 13 }}>
                  <span className="flex-1" style={{ color: 'var(--danger)' }}>Delete this conversation?</span>
                  <button onClick={() => confirmDelete(session.thread_id)} className="btn-outline" style={{ height: 30, padding: '0 10px', fontSize: 12, color: 'var(--danger)', borderColor: 'var(--danger)' }}>Delete</button>
                  <button onClick={() => setConfirmDeleteId(null)} className="btn-outline" style={{ height: 30, padding: '0 10px', fontSize: 12 }}>Cancel</button>
                </div>
              ) : (
                <div
                  className="group flex items-center gap-1 rounded"
                  style={{ background: active ? 'var(--hover)' : 'transparent' }}
                >
                  <button
                    onClick={() => onLoadSession(session.thread_id, session.title, session.session_type)}
                    aria-current={active ? 'true' : undefined}
                    className="flex-1 min-w-0 text-left px-2 py-2.5"
                    style={{ border: 0, background: 'transparent', cursor: 'pointer', font: 'inherit', color: 'var(--ink)' }}
                  >
                    <span className="block truncate" style={{ fontWeight: active ? 600 : 400, fontSize: 13.5 }}>
                      {session.title || 'Untitled'}
                    </span>
                    {when && <span className="mono block" style={{ fontSize: 11.5, color: 'var(--muted)' }}>{when}</span>}
                  </button>
                  <div className="flex opacity-0 group-hover:opacity-100 group-focus-within:opacity-100 pr-1" style={{ transition: 'opacity .15s' }}>
                    <button onClick={e => startRename(e, session)} style={iconBtn} aria-label={`Rename ${session.title || 'conversation'}`} title="Rename">
                      <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                        <path d="M12 20h9" /><path d="M16.5 3.5a2.1 2.1 0 013 3L7 19l-4 1 1-4 12.5-12.5z" />
                      </svg>
                    </button>
                    <button
                      onClick={e => { e.stopPropagation(); setConfirmDeleteId(session.thread_id); setRenamingId(null) }}
                      style={iconBtn}
                      aria-label={`Delete ${session.title || 'conversation'}`}
                      title="Delete"
                    >
                      <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                        <path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6" />
                      </svg>
                    </button>
                  </div>
                </div>
              )}
            </li>
          )
        })}
      </ol>
    </aside>
  )
}
