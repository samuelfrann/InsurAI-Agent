import { useState, useRef, useEffect } from 'react'
import { marked } from 'marked'
import { authFetch } from '../lib/api'
import { getToken } from '../lib/api'
import { prepareUpload } from '../lib/upload'
import { UserFacingError, httpError, friendlyMessage } from '../lib/errors'

marked.setOptions({ breaks: true })

const BASE = import.meta.env.VITE_API_URL || ''

const EXTRACTION_HINT = `

IMPORTANT INSTRUCTION — DO NOT SKIP:
After your response, you MUST include a JSON code block containing the extracted fields. Do NOT return a markdown table. Do NOT ask for confirmation. Do NOT say "would you like to proceed". Just extract what you can find and return it as JSON.

Return the JSON like this:
\`\`\`json
{
  "Fault": "Third Party",
  "BasePolicy": "Comprehensive",
  "VehicleCategory": "Saloon",
  "Make": "Mercedes",
  "Sex": "Male",
  "PoliceReportFiled": "No",
  "Age": 35,
  "PastNumberOfClaims": 3,
  "VehicleValueNGN": 200000000,
  "AccidentArea": "Urban",
  "WitnessPresent": "No",
  "AgentType": "External",
  "AddressChange_Claim": "under 6 months"
}
\`\`\`

In your visible reply to the claims officer, never mention JSON, code blocks, field names or assumptions about them; the JSON block is read by the app, not by people. Only include fields you actually found. Use the EXACT field names shown above. VehicleCategory must be one of: Saloon, Sports Utility, Jeep, Truck, Pickup. BasePolicy must be "Third Party" or "Comprehensive". Numbers for Age, PastNumberOfClaims, VehicleValueNGN — not strings. Never work out days of the week, months, years, week numbers, vehicle or policyholder ages, or days since the policy started: InsurAI calculates those from the dates on the documents.`

const TABLE_FIELD_MAP = {
  'fault': 'Fault',
  'cover type': 'BasePolicy',
  'base policy': 'BasePolicy',
  'cover': 'BasePolicy',
  'vehicle category': 'VehicleCategory',
  'vehicle make': 'Make',
  'make': 'Make',
  'accident month': 'Month',
  'claim month': 'MonthClaimed',
  'accident day': 'DayOfWeek',
  'day of week (accident)': 'DayOfWeek',
  'claim day': 'DayOfWeekClaimed',
  'day of week (claimed)': 'DayOfWeekClaimed',
  'police report filed': 'PoliceReportFiled',
  'gender': 'Sex',
  'sex': 'Sex',
  'claimant age': 'Age',
  'claim year': 'Year',
  'age of vehicle': 'AgeOfVehicle',
  'age of policyholder': 'AgeOfPolicyHolder',
  'age of policy holder': 'AgeOfPolicyHolder',
  'past number of claims': 'PastNumberOfClaims',
  'number of supplements': 'NumberOfSuppliments',
  'no. of repair supplements': 'NumberOfSuppliments',
  'vehicle value (₦)': 'VehicleValueNGN',
  'vehicle value': 'VehicleValueNGN',
  'vehicle price': 'VehicleValueNGN',
  'accident area': 'AccidentArea',
  'witness present': 'WitnessPresent',
  'agent type': 'AgentType',
  'days: policy → accident': 'Days_Policy_Accident',
  'days policy → accident': 'Days_Policy_Accident',
  'days: policy → claim': 'Days_Policy_Claim',
  'days policy → claim': 'Days_Policy_Claim',
  'address change': 'AddressChange_Claim',
  'marital status': 'MaritalStatus',
}

function extractFields(text) {
  // Try JSON block first
  const jsonMatch = text.match(/```json\s*([\s\S]*?)```/i)
  if (jsonMatch) {
    try { return JSON.parse(jsonMatch[1]) } catch {}
  }

  // Fallback: parse markdown table rows
  const extracted = {}
  const rows = text.match(/\|\s*([^|\n]+?)\s*\|\s*([^|\n]+?)\s*\|/g) || []

  for (const row of rows) {
    const match = row.match(/\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|/)
    if (!match) continue
    const [, rawKey, rawValue] = match
    const key = rawKey.trim().toLowerCase()
    if (key === 'field' || key.includes('---') || key.includes('default')) continue

    const formKey = TABLE_FIELD_MAP[key]
    if (!formKey) continue

    let value = rawValue.replace(/\*\*/g, '').trim()

    // Numeric fields — extract first number
    if (['Age','Year','AgeOfVehicle','AgeOfPolicyHolder',
         'PastNumberOfClaims'].includes(formKey)) {
      const n = value.match(/\d+/)
      value = n ? Number(n[0]) : value
    }

    // NGN vehicle value — strip symbols
    if (formKey === 'VehicleValueNGN') {
      const n = value.replace(/[₦,NGN\s]/g, '')
      value = isNaN(n) ? value : Number(n)
    }

    extracted[formKey] = value
  }

  return Object.keys(extracted).length > 0 ? extracted : null
}

function readFileAsBase64(f) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload  = () => resolve(reader.result.split(',')[1])
    reader.onerror = reject
    reader.readAsDataURL(f)
  })
}


// Replies are for claims handlers: no developer wording, even if the model slips.
function forStaff(text) {
  return text
    .replace(/```json[\s\S]*?```/gi, '')
    .replace(/assumptions?\s+(?:made\s+)?in\s+the\s+json/gi, 'What I assumed when filling in the form')
    .replace(/\b(?:in|from|to)\s+the\s+json\b/gi, 'in the form')
    .replace(/\bjson\s+(?:block|code block|object)\b/gi, 'form')
    .replace(/\bJSON\b/g, 'form')
    .trim()
}

export default function FraudChatPanel({ ensureThreadId, onFieldsExtracted, existingThreadId, onExifResult, onActivity, onCase }) {
  const [messages, setMessages]   = useState([])
  const [input, setInput]         = useState('')
  const [files, setFiles]         = useState([])
  const MAX_FILES = 8
  const [streaming, setStreaming] = useState(false)
  const fileRef                   = useRef(null)
  const listRef                   = useRef(null)

  // Scrolling: follow new text only while the reader is at the bottom, so they can
  // scroll up to re-read a reply even while the next one is being written.
  const atBottomRef = useRef(true)
  const onListScroll = () => {
    const el = listRef.current
    if (el) atBottomRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 60
  }
  useEffect(() => {
    const el = listRef.current
    if (el && atBottomRef.current) el.scrollTop = el.scrollHeight
  }, [messages])

  useEffect(() => {
    atBottomRef.current = true
    setMessages([])
    setFiles([])
    if (!existingThreadId) return
    authFetch(`/sessions/${existingThreadId}/history`)
      .then(r => r.json())
      .then(history => {
        if (!Array.isArray(history) || history.length === 0) return
        setMessages(history.map(m => {
          const isUser = m.role === 'user'
          let content = m.content
          if (isUser) {
            const marker = 'Claim information provided:\n'
            const idx = content.indexOf(marker)
            if (idx !== -1) {
              content = content.slice(idx + marker.length)
              const hintIdx = content.indexOf('\n\nIMPORTANT INSTRUCTION')
              if (hintIdx !== -1) content = content.slice(0, hintIdx)
            }
          } else {
            content = forStaff(content)
          }
          return { role: isUser ? 'user' : 'ai', content }
        }))
      })
      .catch(() => {})
  }, [existingThreadId])

  function handleFileChange(e) {
    const picked = Array.from(e.target.files || [])
    setFiles(prev => [...prev, ...picked].slice(0, MAX_FILES))
    // Each photo gets its own metadata check
    for (const f of picked) {
      const isImage = f.type.startsWith('image/') || /\.(jpg|jpeg|png|gif|webp)$/i.test(f.name)
      if (isImage && onExifResult) {
        readFileAsBase64(f).then(base64 => {
          authFetch('/fraud/check-photo-metadata', {
            method: 'POST',
            body: JSON.stringify({ image_data: base64, file_name: f.name, thread_id: existingThreadId || undefined }),
          })
            .then(r => r.json())
            .then(result => onExifResult(result))
            .catch(() => {})
        })
      }
    }
    e.target.value = ''
  }

  const handleSend = async () => {
    if (streaming) return
    if (!input.trim() && !files.length) return

    const names = files.map(f => f.name).join(', ')
    const userText = input + (files.length ? `${input ? '\n\n' : ''}Attached: ${names}` : '')
    atBottomRef.current = true
    setMessages(m => [...m, { role: 'user', content: userText }, { role: 'ai', content: '' }])
    setStreaming(true)

    const query   = `You are an insurance fraud analyst assistant. A claims officer has provided claim information below. Your job is to read it, give a brief helpful response, then ALWAYS end with a JSON code block of the extracted fields so the form can be populated automatically.

Claim information provided:
${input || `(see attached document${files.length > 1 ? 's' : ''}: ${names})`}
${EXTRACTION_HINT}`
    const rawFiles = files
    setInput(''); setFiles([])

    const prepared = await Promise.all(rawFiles.map(prepareUpload))
    const filePayload = prepared.length ? { files: prepared } : {}

    const threadId = await ensureThreadId()
    const token    = getToken()

    // 1. Photos join the case file first: compared with the claimed vehicle and damage,
    //    so this reply (and the checks) already know whether they match.
    const photos = prepared.filter(p => p.file_type.startsWith('image/'))
    if (photos.length) {
      try {
        const r = await authFetch(`/fraud/sessions/${threadId}/intake`, {
          method: 'POST', body: JSON.stringify({ files: photos.map(p => ({ ...p, group: 'photos' })) }),
        })
        const c = await r.json().catch(() => null)
        if (r.ok && c && onCase) onCase(c)
      } catch { /* the chat still goes ahead */ }
    }

    try {
      const res = await fetch(BASE + '/fraud/chat/stream', {
        method:  'POST',
        headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` },
        body:    JSON.stringify({ query, thread_id: threadId, ...filePayload }),
      })

      if (!res.ok) throw httpError(res.status)

      const reader  = res.body.getReader()
      const decoder = new TextDecoder()
      let buffer     = ''
      let aiContent  = ''
      let firstToken = false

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
          if (evt.error) throw new UserFacingError(evt.error)
          if (evt.token) {
            if (!firstToken) { firstToken = true; aiContent = '' }
            aiContent += evt.token
            setMessages(m => {
              const u = [...m]
              u[u.length - 1] = { role: 'ai', content: aiContent }
              return u
            })
          }
        }
      }

      const fields = extractFields(aiContent)
      if (fields && onFieldsExtracted) onFieldsExtracted(fields)

      const displayContent = forStaff(aiContent)
      setMessages(m => {
        const u = [...m]
        u[u.length - 1] = { role: 'ai', content: displayContent }
        return u
      })

    } catch (e) {
      setMessages(m => {
        const u = [...m]
        u[u.length - 1] = { role: 'ai', content: friendlyMessage(e) }
        return u
      })
    } finally {
      setStreaming(false)
      onActivity?.()
    }

    // 2. Facts typed in the message (police station, other vehicle's plate…) go into
    //    the case file, so the form and the checks reflect them.
    if (input.trim().length > 12 && onCase) {
      try {
        const r = await authFetch(`/fraud/sessions/${threadId}/notes`, { method: 'POST', body: JSON.stringify({ text: input.trim() }) })
        const d = await r.json().catch(() => null)
        if (r.ok && d?.case) {
          onCase(d.case)
          const added = Object.keys(d.added || {}).map(k => k.replace(/_/g, ' '))
          setMessages(m => [...m, { role: 'note', content: `Added to the claim file: ${added.join(', ')}` }])
        }
      } catch { /* optional */ }
    }
  }

  return (
    <div className="flex flex-col h-full min-h-0">
      <div className="flex-shrink-0 px-5 pt-5 pb-3 flex flex-col gap-1">
        <h2 className="eyebrow" style={{ margin: 0 }}>Assistant</h2>
        <p style={{ margin: 0, fontSize: 13, color: 'var(--ink-2)' }}>
          Attach a claim form, police report or photo, or describe the claim. I'll fill in the form for you.
        </p>
      </div>

      <div ref={listRef} onScroll={onListScroll} className="assist-scroll flex-1 min-h-0 overflow-y-scroll px-5 py-3 flex flex-col gap-4" aria-live="polite">
        {messages.map((m, i) => (
          m.role === 'note' ? (
            <p key={i} style={{ margin: 0, fontSize: 12.5, color: 'var(--ok)' }}>✓ {m.content}</p>
          ) : m.role === 'user' ? (
            <div key={i} className="flex flex-col gap-1" style={{ paddingBottom: 12, borderBottom: '1px solid var(--line-soft)' }}>
              <span style={{ fontSize: 12, fontWeight: 600 }}>You</span>
              <p style={{ margin: 0, fontSize: 13.5, whiteSpace: 'pre-wrap', wordBreak: 'break-word' }}>{m.content}</p>
            </div>
          ) : (
            <div key={i} className="flex flex-col gap-1" style={{ paddingBottom: 12, borderBottom: '1px solid var(--line-soft)' }}>
              <span style={{ fontSize: 12, fontWeight: 600 }}>InsurAI</span>
              {m.content ? (
                <div className="ai-content" style={{ fontSize: 13.5, lineHeight: 1.6, wordBreak: 'break-word' }} dangerouslySetInnerHTML={{ __html: marked.parse(m.content) }} />
              ) : (
                <span className="flex items-center gap-2" style={{ fontSize: 13.5, color: 'var(--ink-2)' }}>
                  <span className="step-pulse" aria-hidden="true" /> Reading the claim…
                </span>
              )}
            </div>
          )
        ))}
      </div>

      <form
        onSubmit={e => { e.preventDefault(); handleSend() }}
        className="flex-shrink-0 p-3"
      >
        <div className="flex flex-col gap-2 focus-within:[border-color:var(--accent)]" style={{ border: '1px solid var(--line-strong)', borderRadius: 4, background: 'var(--surface)', padding: 8 }}>
          {files.length > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {files.map((f, i) => (
                <div key={`${f.name}-${i}`} className="flex items-center gap-1" style={{ fontSize: 12.5, color: 'var(--ink-2)', border: '1px solid var(--line)', borderRadius: 2, padding: '2px 2px 2px 8px', maxWidth: '100%' }}>
                  <span className="truncate" style={{ maxWidth: 180 }}>{f.name}</span>
                  <button type="button" onClick={() => setFiles(fs => fs.filter((_, j) => j !== i))} className="btn-icon" style={{ width: 26, height: 26 }} aria-label={`Remove ${f.name}`}>
                    <svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18" /></svg>
                  </button>
                </div>
              ))}
              {files.length >= MAX_FILES && <span style={{ fontSize: 12, color: 'var(--muted)', alignSelf: 'center' }}>Up to {MAX_FILES} files per message</span>}
            </div>
          )}
          <div className="flex items-center gap-2">
            <input ref={fileRef} type="file" accept=".pdf,image/*" multiple className="hidden" onChange={handleFileChange} />
            <button type="button" onClick={() => fileRef.current?.click()} className="btn-icon" aria-label="Attach claim documents or photos" disabled={streaming || files.length >= MAX_FILES}>
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M21 11.5l-8.6 8.6a5 5 0 0 1-7.1-7.1l8.6-8.6a3.5 3.5 0 0 1 5 5l-8.6 8.6a2 2 0 0 1-2.8-2.8l7.9-7.9" /></svg>
            </button>
            <label htmlFor="fraud-assistant-msg" className="sr-only">Describe the claim</label>
            <input
              id="fraud-assistant-msg"
              type="text"
              placeholder="Describe the claim…"
              value={input}
              onChange={e => setInput(e.target.value)}
              disabled={streaming}
              className="flex-1 min-w-0 bg-transparent outline-none"
              style={{ border: 0, font: 'inherit', fontSize: 14, color: 'var(--ink)', height: 40 }}
            />
            <button type="submit" className="btn-solid" disabled={streaming || (!input.trim() && !files.length)} style={{ height: 36, background: 'var(--ink)', color: 'var(--paper)' }}>
              {streaming ? 'Reading…' : 'Send'}
            </button>
          </div>
        </div>
      </form>
    </div>
  )
}
