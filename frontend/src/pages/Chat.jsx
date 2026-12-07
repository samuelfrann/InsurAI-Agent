import { useState, useEffect, useRef, useCallback } from 'react'
import { useOutletContext, useNavigate, useLocation } from 'react-router-dom'
import { authFetch, getUser, newThreadId, logout, getToken } from '../lib/api'

import MessageBubble from '../components/MessageBubble'
import ChatInput from '../components/ChatInput'
import { UserFacingError, httpError, friendlyMessage } from '../lib/errors'

const BASE = import.meta.env.VITE_API_URL || ''

function mkId() { return Date.now() + Math.random() }

export default function Chat() {
  const username = getUser()
  const navigate = useNavigate()
  const { currentThreadId, setCurrentThreadId, fetchSessions, sessions = [] } = useOutletContext()

  const [messages, setMessages] = useState([])
  const [isSending, setIsSending] = useState(false)
  const [loadState, setLoadState] = useState(null) // null | 'loading' | 'error'
  const location = useLocation()
  const [draft, setDraft] = useState('')

  const messagesEndRef = useRef(null)
  const skipLoadRef = useRef(null)
  const handledKeyRef = useRef(null)

  const current = sessions.find(s => s.thread_id === currentThreadId)
  const title = current?.title || (messages.length ? 'Untitled conversation' : 'New conversation')

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages])

  const loadSession = useCallback(async (tid) => {
    setLoadState('loading')
    setMessages([])
    try {
      const res = await authFetch(`/sessions/${tid}/history`)
      const data = await res.json()
      setMessages((Array.isArray(data) ? data : []).map((m, i) => ({
        id: i,
        role: m.role === 'user' ? 'user' : 'ai',
        content: m.content,
        timestamp: m.timestamp,
      })))
      setLoadState(null)
    } catch {
      setLoadState('error')
    }
  }, [])

  useEffect(() => {
    if (currentThreadId) {
      if (skipLoadRef.current === currentThreadId) {
        skipLoadRef.current = null
        return
      }
      loadSession(currentThreadId)
      return
    }
    setMessages([])
    setLoadState(null)
  }, [currentThreadId, loadSession])

  // Hand-off from the landing page or Knowledge base (declared after the reset
  // effect above so an auto-sent message isn't cleared by it):
  //   { draft }                 → prefill the composer
  //   { autoSend, draft, file } → send straight away
  useEffect(() => {
    const st = location.state
    if (!st || handledKeyRef.current === location.key) return
    handledKeyRef.current = location.key
    navigate(location.pathname, { replace: true, state: null })
    if (st.autoSend) sendMessage(st.draft || '', st.files || st.file || null)
    else if (st.draft) setDraft(st.draft)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [location.key])

  async function sendMessage(text, attached) {
    // One file (landing page hand-off) or several (chat input)
    const files = Array.isArray(attached) ? attached : attached ? [attached] : []
    if (isSending) return
    setIsSending(true)

    const query = text || (files.length ? (files.length > 1 ? 'Please analyse these files.' : 'Please analyse this file.') : '')
    const userMsg = {
      id: mkId(),
      role: 'user',
      content: files.length ? `${text ? `${text}\n\n` : ''}Attached: ${files.map(f => f.name).join(', ')}` : text,
      timestamp: new Date().toISOString(),
    }
    const aiId = mkId()
    const startedAt = Date.now()
    setMessages(prev => [...prev, userMsg, { id: aiId, role: 'ai', content: '', streaming: true, steps: [], timestamp: new Date().toISOString() }])

    const patchAi = (fn) => setMessages(prev => prev.map(m => (m.id === aiId ? fn(m) : m)))

    const activeThreadId = currentThreadId || newThreadId()
    if (!currentThreadId) {
      skipLoadRef.current = activeThreadId
      setCurrentThreadId(activeThreadId)
    }

    const payload = {
      query,
      thread_id: activeThreadId,
      ...(files.length ? { files: files.map(f => ({ file_data: f.data, file_type: f.type, file_name: f.name })) } : {}),
    }

    try {
      const res = await fetch(BASE + '/chat/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${getToken()}` },
        body: JSON.stringify(payload),
      })

      if (res.status === 401) { logout(); return }
      if (!res.ok) throw httpError(res.status)

      const reader = res.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''
      let acc = ''

      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n')
        buffer = lines.pop()

        for (const line of lines) {
          if (!line.startsWith('data: ')) continue
          const raw = line.slice(6).trim()
          if (raw === '[DONE]') break
          let evt
          try { evt = JSON.parse(raw) } catch { continue }

          if (evt.status) patchAi(m => ({ ...m, steps: [...(m.steps || []), evt.status] }))
          if (evt.token) {
            acc += evt.token
            const snapshot = acc
            patchAi(m => ({ ...m, content: snapshot }))
          }
          if (evt.error) throw new UserFacingError(evt.error)
        }
      }

      patchAi(m => ({ ...m, streaming: false, durationMs: Date.now() - startedAt }))
      fetchSessions()
    } catch (err) {
      patchAi(m => ({ ...m, content: friendlyMessage(err), streaming: false, isError: true }))
    } finally {
      setIsSending(false)
    }
  }

  const empty = !messages.length && !loadState
  const lastUpdated = current?.updated_at ? new Date(current.updated_at) : null

  return (
    <div className="flex flex-col h-full">
      {/* ── Page header ── */}
      <section className="flex-shrink-0 px-4 md:px-10 pt-6 md:pt-8 pb-5 md:pb-6" style={{ borderBottom: '1px solid var(--line)' }}>
        <div className="max-w-[1100px] mx-auto flex flex-wrap items-end justify-between gap-4">
          <div className="flex flex-col gap-2 min-w-0">
            <div className="eyebrow flex flex-wrap items-center gap-3">
              <span>Agent</span>
              {isSending && (
                <span
                  className="inline-flex items-center"
                  style={{ height: 24, padding: '0 10px', border: '1px solid var(--accent)', color: 'var(--accent)', borderRadius: 2, letterSpacing: '0.06em' }}
                >
                  Working
                </span>
              )}
            </div>
            <h1 className="serif truncate" style={{ margin: 0, fontSize: 'clamp(26px, 3.2vw, 36px)', fontWeight: 500, lineHeight: 1.12, letterSpacing: '-0.015em' }}>
              {title}
            </h1>
            <span style={{ color: 'var(--muted)' }}>
              {lastUpdated
                ? `Last activity ${lastUpdated.toLocaleString('en-GB', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })}`
                : 'Claims, policy wording, NAICOM guidance and document review'}
            </span>
          </div>
          <div className="flex gap-2.5">
            <button className="btn-outline" onClick={() => navigate('/fraud')}>Open fraud tool</button>
          </div>
        </div>
      </section>

      {/* ── Conversation ── */}
      <div className="flex-1 min-h-0 overflow-y-auto px-4 md:px-10">
        <div className="max-w-[1100px] mx-auto">
          <div className="max-w-[760px] flex flex-col gap-7 py-7">
            {loadState === 'loading' && (
              <p role="status" className="flex items-center gap-2.5" style={{ color: 'var(--muted)' }}>
                <span className="step-pulse" aria-hidden="true" /> Loading conversation…
              </p>
            )}
            {loadState === 'error' && (
              <div className="flex flex-wrap items-center gap-3" style={{ color: 'var(--danger)' }}>
                Could not load this conversation.
                <button className="btn-outline" onClick={() => loadSession(currentThreadId)}>Try again</button>
              </div>
            )}

            {empty && (
              <div className="flex flex-col gap-6 pt-2">
                <div className="flex flex-col gap-2">
                  <h2 className="serif" style={{ margin: 0, fontSize: 24, fontWeight: 500, lineHeight: 1.25 }}>
                    What are we working on?
                  </h2>
                  <p style={{ margin: 0, color: 'var(--ink-2)', maxWidth: 600 }}>
                    Ask a question, or attach a claim form, police report or photos. The agent searches
                    the CIIN and NAICOM knowledge base, reads documents, and can run the fraud model.
                  </p>
                </div>
              </div>
            )}

            {messages.map((msg, i) => (
              <MessageBubble key={msg.id} message={msg} username={username} isLast={i === messages.length - 1} />
            ))}
            <div ref={messagesEndRef} />
          </div>
        </div>
      </div>

      {/* ── Composer ── */}
      <div className="flex-shrink-0 px-4 md:px-10 pb-5 pt-3" style={{ background: 'var(--paper)' }}>
        <div className="max-w-[1100px] mx-auto">
          <div className="max-w-[760px]">
            <ChatInput onSend={sendMessage} disabled={isSending} initialText={draft} />
          </div>
        </div>
      </div>
    </div>
  )
}
