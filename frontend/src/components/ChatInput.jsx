import { useRef, useState, useEffect } from 'react'
import { prepareUpload } from '../lib/upload'

const MAX = 4000

export default function ChatInput({ onSend, disabled, placeholder, initialText = '' }) {
  const [text, setText] = useState(initialText)
  const [files, setFiles] = useState([])
  const MAX_FILES = 8
  const textareaRef = useRef(null)
  const fileInputRef = useRef(null)

  // A new draft handed in from outside (e.g. "Ask about this" in the Knowledge base)
  useEffect(() => {
    if (!initialText) return
    setText(initialText)
    const ta = textareaRef.current
    if (ta) { ta.focus(); ta.setSelectionRange(initialText.length, initialText.length) }
  }, [initialText])

  useEffect(() => {
    const ta = textareaRef.current
    if (!ta) return
    ta.style.height = 'auto'
    ta.style.height = Math.min(ta.scrollHeight, 180) + 'px'
  }, [text])

  function handleKey(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      submit()
    }
  }

  function submit(e) {
    e?.preventDefault()
    const trimmed = text.trim()
    if ((!trimmed && !files.length) || disabled) return
    onSend(trimmed, files)
    setText('')
    setFiles([])
  }

  function handleFileChange(e) {
    const picked = Array.from(e.target.files || [])
    e.target.value = ''
    picked.forEach(async f => {
      const p = await prepareUpload(f)
      setFiles(prev => (prev.length >= MAX_FILES ? prev : [...prev, { data: p.file_data, type: p.file_type, name: p.file_name }]))
    })
  }

  const canSend = !disabled && (text.trim() || files.length)

  return (
    <form onSubmit={submit} className="w-full">
      <div
        className="flex flex-col gap-2 focus-within:[border-color:var(--accent)]"
        style={{ border: '1px solid var(--line-strong)', borderRadius: 4, padding: '10px 10px 10px 16px', background: 'var(--surface)', transition: 'border-color .15s' }}
      >
        {files.length > 0 && (
          <div className="flex flex-wrap gap-1.5">
            {files.map((f, i) => (
              <div key={`${f.name}-${i}`} className="flex items-center gap-2" style={{ fontSize: 13, color: 'var(--ink-2)', border: '1px solid var(--line)', borderRadius: 2, padding: '4px 4px 4px 10px' }}>
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true"><path d="M14 3H6v18h12V7l-4-4z" /><path d="M14 3v4h4" /></svg>
                <span className="truncate" style={{ maxWidth: 220 }}>{f.name}</span>
                <button type="button" onClick={() => setFiles(fs => fs.filter((_, j) => j !== i))} aria-label={`Remove ${f.name}`} className="btn-icon" style={{ width: 28, height: 28 }}>
                  <svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18" /></svg>
                </button>
              </div>
            ))}
          </div>
        )}

        <div className="flex items-end gap-3">
          <input ref={fileInputRef} type="file" className="hidden" accept=".pdf,.png,.jpg,.jpeg,.gif,.webp,.txt,.csv" multiple onChange={handleFileChange} />
          <button type="button" className="btn-icon" onClick={() => fileInputRef.current?.click()} disabled={disabled || files.length >= MAX_FILES} aria-label="Attach files" title="Attach PDFs, images or CSVs (up to 8)">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M21 11.5l-8.6 8.6a5 5 0 0 1-7.1-7.1l8.6-8.6a3.5 3.5 0 0 1 5 5l-8.6 8.6a2 2 0 0 1-2.8-2.8l7.9-7.9" /></svg>
          </button>

          <label htmlFor="agent-msg" className="sr-only">Message the agent</label>
          <textarea
            id="agent-msg"
            ref={textareaRef}
            value={text}
            onChange={e => setText(e.target.value.slice(0, MAX))}
            onKeyDown={handleKey}
            rows={1}
            disabled={disabled}
            placeholder={placeholder || 'Ask about a claim, a policy, or a NAICOM guideline…'}
            className="flex-1 bg-transparent outline-none resize-none"
            style={{ border: 0, font: 'inherit', fontSize: 14.5, color: 'var(--ink)', padding: '9px 0', minHeight: 40, maxHeight: 180 }}
          />

          <button type="submit" className="btn-solid" disabled={!canSend} style={{ background: 'var(--ink)', color: 'var(--paper)' }}>
            Send
          </button>
        </div>
      </div>
      <div className="flex justify-between mt-2 px-1" style={{ color: 'var(--muted)', fontSize: 12 }}>
        <span>Enter to send · Shift+Enter for a new line</span>
        {text.length > MAX * 0.8 && <span className="mono">{text.length} / {MAX}</span>}
      </div>
    </form>
  )
}
