import { useState } from 'react'

/** A collapsible page section: title and a short summary always visible, details on request. */
export default function Section({ title, meta, defaultOpen = false, children, id }) {
  const [open, setOpen] = useState(defaultOpen)
  const panelId = `${id || title.replace(/\W+/g, '-').toLowerCase()}-panel`
  return (
    <section style={{ borderTop: '1px solid var(--ink)' }}>
      <h2 style={{ margin: 0 }}>
        <button
          type="button"
          onClick={() => setOpen(o => !o)}
          aria-expanded={open}
          aria-controls={panelId}
          className="w-full flex items-center gap-3 hover:[background:var(--hover)]"
          style={{ minHeight: 52, padding: '0 4px', border: 0, background: 'transparent', font: 'inherit', color: 'var(--ink)', cursor: 'pointer', textAlign: 'left' }}
        >
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" aria-hidden="true"
            style={{ flex: 'none', transform: open ? 'rotate(90deg)' : 'none', transition: 'transform .15s', color: 'var(--muted)' }}>
            <path d="M9 6l6 6-6 6" />
          </svg>
          <span className="eyebrow" style={{ color: 'var(--ink)' }}>{title}</span>
          {meta && <span className="ml-auto text-right" style={{ fontSize: 13, color: 'var(--muted)' }}>{meta}</span>}
        </button>
      </h2>
      {open && <div id={panelId} style={{ padding: '8px 0 28px' }}>{children}</div>}
    </section>
  )
}
