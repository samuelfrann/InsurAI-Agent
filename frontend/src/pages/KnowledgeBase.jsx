import { useEffect, useMemo, useState } from 'react'
import { useNavigate, useOutletContext } from 'react-router-dom'
import { authFetch } from '../lib/api'

export default function KnowledgeBase() {
  const navigate = useNavigate()
  const { setCurrentThreadId } = useOutletContext()
  const [collections, setCollections] = useState([])
  const [state, setState] = useState('loading') // loading | ready | error
  const [query, setQuery] = useState('')

  function load() {
    setState('loading')
    authFetch('/knowledge/sources')
      .then(r => { if (!r.ok) throw new Error(); return r.json() })
      .then(data => { setCollections(Array.isArray(data) ? data : []); setState('ready') })
      .catch(() => setState('error'))
  }
  useEffect(load, [])

  const q = query.trim().toLowerCase()
  const filtered = useMemo(
    () => collections.map(c => ({
      ...c,
      documents: q ? c.documents.filter(d => d.title.toLowerCase().includes(q)) : c.documents,
    })),
    [collections, q]
  )
  const total = collections.reduce((n, c) => n + c.documents.length, 0)
  const shown = filtered.reduce((n, c) => n + c.documents.length, 0)

  function askAbout(doc) {
    setCurrentThreadId(null)
    navigate('/chat', { state: { draft: `Using "${doc.title}", ` } })
  }

  return (
    <div className="flex flex-col min-h-full">
      <section className="px-4 md:px-10 pt-6 md:pt-8 pb-5 md:pb-6" style={{ borderBottom: '1px solid var(--line)' }}>
        <div className="max-w-[1100px] mx-auto flex flex-wrap items-end justify-between gap-4">
          <div className="flex flex-col gap-2 min-w-0">
            <div className="eyebrow">Knowledge base</div>
            <h1 className="serif" style={{ margin: 0, fontSize: 'clamp(26px, 3.2vw, 36px)', fontWeight: 500, lineHeight: 1.12, letterSpacing: '-0.015em' }}>
              What the agent reads from
            </h1>
            <span style={{ color: 'var(--muted)', maxWidth: 640 }}>
              {state === 'ready'
                ? `${total} documents across ${collections.length} collections. When you ask a question, the agent searches these and cites what it finds.`
                : 'The regulatory and textbook sources behind every answer.'}
            </span>
          </div>
          <div style={{ width: 'min(100%, 320px)' }}>
            <label htmlFor="kb-search" className="sr-only">Filter documents</label>
            <input
              id="kb-search"
              type="search"
              value={query}
              onChange={e => setQuery(e.target.value)}
              placeholder="Filter by title…"
              className="w-full outline-none focus:[border-color:var(--accent)]"
              style={{ height: 40, padding: '0 12px', borderRadius: 4, border: '1px solid var(--line-strong)', background: 'var(--surface)', color: 'var(--ink)', font: 'inherit' }}
            />
          </div>
        </div>
      </section>

      <div className="flex-1 px-4 md:px-10 py-7">
        <div className="max-w-[1100px] mx-auto flex flex-col gap-12">
          {state === 'loading' && (
            <p role="status" className="flex items-center gap-2.5" style={{ color: 'var(--muted)' }}>
              <span className="step-pulse" aria-hidden="true" /> Loading sources…
            </p>
          )}
          {state === 'error' && (
            <div className="flex flex-wrap items-center gap-3" style={{ color: 'var(--danger)' }}>
              Could not load the knowledge base. Is the API running?
              <button className="btn-outline" onClick={load}>Try again</button>
            </div>
          )}
          {state === 'ready' && q && shown === 0 && (
            <p style={{ color: 'var(--muted)' }}>No documents match “{query}”.</p>
          )}

          {state === 'ready' && filtered.filter(c => c.documents.length).map(c => (
            <section key={c.id} aria-labelledby={`col-${c.id}`} className="grid gap-6 lg:grid-cols-[280px_minmax(0,1fr)]">
              <div className="flex flex-col gap-2">
                <span className="eyebrow">{c.kind}</span>
                <h2 id={`col-${c.id}`} className="serif" style={{ margin: 0, fontSize: 24, fontWeight: 500, lineHeight: 1.2 }}>{c.name}</h2>
                <p style={{ margin: 0, color: 'var(--ink-2)', fontSize: 13.5 }}>{c.description}</p>
                <span className="mono" style={{ fontSize: 12, color: 'var(--muted)' }}>
                  {c.documents.length} {c.documents.length === 1 ? 'document' : 'documents'}
                </span>
              </div>

              <ol style={{ listStyle: 'none', margin: 0, padding: 0, borderTop: '1px solid var(--ink)' }}>
                {c.documents.map(d => (
                  <li
                    key={d.file}
                    className="group grid items-center gap-3 grid-cols-[minmax(0,1fr)_auto] sm:grid-cols-[minmax(0,1fr)_72px_auto]"
                    style={{ padding: '10px 0', borderBottom: '1px solid var(--line-soft)' }}
                  >
                    <span className="min-w-0" style={{ lineHeight: 1.4 }}>{d.title}</span>
                    <span className="mono hidden sm:inline text-right" style={{ fontSize: 12, color: 'var(--muted)' }}>
                      {d.type.toUpperCase()} · {d.size_kb >= 1024 ? `${(d.size_kb / 1024).toFixed(1)}MB` : `${d.size_kb}KB`}
                    </span>
                    <button
                      className="btn-outline sm:opacity-0 sm:group-hover:opacity-100 sm:focus:opacity-100"
                      style={{ height: 32, padding: '0 12px', fontSize: 13 }}
                      onClick={() => askAbout(d)}
                      aria-label={`Ask the agent about ${d.title}`}
                    >
                      Ask about this
                    </button>
                  </li>
                ))}
              </ol>
            </section>
          ))}
        </div>
      </div>
    </div>
  )
}
