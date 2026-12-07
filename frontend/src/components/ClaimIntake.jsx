import { useRef, useState } from 'react'
import { authFetch } from '../lib/api'
import { prepareUpload } from '../lib/upload'

const ACCEPT = '.pdf,image/png,image/jpeg,image/webp'
const MAX_MB = 20

function readBase64(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader()
    r.onload = () => resolve(r.result.split(',')[1])
    r.onerror = reject
    r.readAsDataURL(file)
  })
}

const MAX_PAGES = 6

function Slot({ id, label, hint, files, done, onPick, onRemove, highlight, accept = ACCEPT }) {
  const inputRef = useRef(null)
  const [drag, setDrag] = useState(false)
  const full = files.length >= MAX_PAGES
  return (
    <div
      onDragOver={e => { e.preventDefault(); setDrag(true) }}
      onDragLeave={() => setDrag(false)}
      onDrop={e => { e.preventDefault(); setDrag(false); onPick(Array.from(e.dataTransfer.files || [])) }}
      className="flex flex-col gap-2"
      style={{
        padding: 14, borderRadius: 4, background: 'var(--surface)',
        border: `1px ${drag ? 'dashed' : 'solid'} ${drag || highlight ? 'var(--accent)' : 'var(--line)'}`,
      }}
    >
      <div className="flex items-baseline justify-between gap-2">
        <span style={{ fontWeight: 600 }}>{label}</span>
        {done && <span style={{ fontSize: 12, color: 'var(--ok)' }}>Read ✓</span>}
      </div>
      <span style={{ fontSize: 12.5, color: 'var(--ink-2)' }}>{hint}</span>
      <input ref={inputRef} id={id} type="file" accept={accept} multiple className="hidden"
        onChange={e => { onPick(Array.from(e.target.files || [])); e.target.value = '' }} />
      {files.length > 0 && (
        <ol className="flex flex-col" style={{ listStyle: 'none', margin: 0, padding: 0, fontSize: 13 }}>
          {files.map((f, i) => (
            <li key={`${f.name}-${i}`} className="flex items-center gap-2">
              <span className="mono" style={{ fontSize: 11.5, color: 'var(--muted)', width: 44, flex: 'none' }}>
                {files.length > 1 ? `Page ${i + 1}` : 'File'}
              </span>
              <span className="truncate flex-1">{f.name}</span>
              <button type="button" className="btn-icon" style={{ width: 28, height: 28 }} onClick={() => onRemove(i)} aria-label={`Remove ${f.name}`}>
                <svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18" /></svg>
              </button>
            </li>
          ))}
        </ol>
      )}
      {!full && (
        <button type="button" className="btn-outline self-start" style={{ height: 34, fontSize: 13 }} onClick={() => inputRef.current?.click()}>
          {files.length ? 'Add another page' : done ? 'Replace' : 'Choose file or pages'}
        </button>
      )}
    </div>
  )
}

/**
 * Upload the claim form (and the policy schedule) → Claude reads them, the
 * backend fills the assessment fields and checks red flags.
 */
export default function ClaimIntake({ ensureThreadId, caseFile, onCase }) {
  const [claimFiles, setClaimFiles] = useState([])
  const [policyFiles, setPolicyFiles] = useState([])
  const [photoFiles, setPhotoFiles] = useState([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [fileErrors, setFileErrors] = useState([])

  const haveForm = !!caseFile?.claim_form
  const havePolicy = !!caseFile?.policy

  function pick(setter) {
    return picked => {
      const big = picked.find(f => f.size > MAX_MB * 1024 * 1024)
      if (big) { setError(`${big.name} is larger than ${MAX_MB} MB.`); return }
      setError(''); setter(prev => [...prev, ...picked].slice(0, MAX_PAGES))
    }
  }
  const remove = setter => i => setter(prev => prev.filter((_, j) => j !== i))

  async function read() {
    // Pages in the same box are one document and are read together
    const files = [...claimFiles.map(f => [f, 'claim_form']), ...policyFiles.map(f => [f, 'policy']),
                   ...photoFiles.map(f => [f, 'photos'])]
    if (!files.length) return
    setBusy(true); setError(''); setFileErrors([])
    try {
      const threadId = await ensureThreadId()
      // Photo metadata is checked on the ORIGINAL files (resizing strips it), before the
      // case file is updated, so the two writes don't overlap.
      await Promise.all(photoFiles.map(async f => {
        try {
          await authFetch('/fraud/check-photo-metadata', {
            method: 'POST', body: JSON.stringify({ image_data: await readBase64(f), file_name: f.name, thread_id: threadId }),
          })
        } catch { /* metadata check is optional */ }
      }))
      const payload = await Promise.all(files.map(async ([f, group]) => ({ ...(await prepareUpload(f)), group })))
      const res = await authFetch(`/fraud/sessions/${threadId}/intake`, { method: 'POST', body: JSON.stringify({ files: payload }) })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) { setError(typeof data.detail === 'string' ? data.detail : 'Could not read the documents.'); return }
      setFileErrors(data.errors || [])
      if (data.claim_form || data.policy || (data.photo_evidence || []).length || Object.keys(data.form_updates || {}).length) onCase(data)
      setClaimFiles([]); setPolicyFiles([]); setPhotoFiles([])
    } catch {
      setError('Could not reach the server.')
    } finally {
      setBusy(false)
    }
  }

  async function setReported(value) {
    if (!caseFile || !value) return
    const threadId = await ensureThreadId()
    const res = await authFetch(`/fraud/sessions/${threadId}/case`, { method: 'PATCH', body: JSON.stringify({ reported_date: value }) })
    const data = await res.json().catch(() => ({}))
    if (res.ok && data.case) onCase(data.case)
    else setError(typeof data.detail === 'string' ? data.detail : 'Could not change the date.')
  }


  return (
    <section aria-label="Claim documents" className="flex flex-col gap-4">
      <span style={{ fontSize: 12.5, color: 'var(--muted)' }}>Typed or handwritten · PDF or photos · several pages allowed</span>

      <div className="grid gap-3 sm:grid-cols-2">
        <Slot id="intake-claim" label="Claim form" hint="Fills the vehicle, driver and accident details."
          files={claimFiles} done={haveForm} onPick={pick(setClaimFiles)} onRemove={remove(setClaimFiles)} />
        <Slot id="intake-policy" label="Policy schedule" hint="Fills cover type, vehicle value and policy dates."
          files={policyFiles} done={havePolicy} onPick={pick(setPolicyFiles)} onRemove={remove(setPolicyFiles)}
          highlight={haveForm && !havePolicy} />
        <div className="sm:col-span-2">
          <Slot id="intake-photos" label="Damage photos" hint="Compared with the claimed vehicle and the damage described. Original photos keep their date and location data."
            files={photoFiles} done={(caseFile?.photo_evidence || []).length > 0} onPick={pick(setPhotoFiles)} onRemove={remove(setPhotoFiles)} accept="image/*" />
        </div>
      </div>

      {(claimFiles.length > 0 || policyFiles.length > 0 || photoFiles.length > 0) && (
        <button type="button" className="btn-solid self-start" onClick={read} disabled={busy}>
          {busy ? 'Reading documents…' : 'Read and fill the form'}
        </button>
      )}
      {busy && (
        <p role="status" className="flex items-center gap-2.5" style={{ margin: 0, fontSize: 13.5, color: 'var(--ink-2)' }}>
          <span className="step-pulse" aria-hidden="true" /> Reading… handwritten pages can take up to a minute.
        </p>
      )}

      <div role="alert" aria-live="assertive">
        {error && <p style={{ margin: 0, padding: '8px 12px', borderRadius: 4, background: 'var(--danger-bg)', color: 'var(--danger)', fontSize: 13.5 }}>{error}</p>}
        {fileErrors.map(e => (
          <p key={e.file_name} style={{ margin: '6px 0 0', padding: '8px 12px', borderRadius: 4, background: 'var(--danger-bg)', color: 'var(--danger)', fontSize: 13.5 }}>
            {e.file_name}: {e.error}
          </p>
        ))}
      </div>

      {/* The agent's advice when the policy schedule is missing */}
      {haveForm && !havePolicy && (
        <div style={{ padding: '12px 14px', border: '1px solid var(--accent)', borderRadius: 4, background: 'var(--surface)', fontSize: 13.5 }}>
          <strong style={{ fontWeight: 600 }}>Please also upload the policy schedule.</strong>{' '}
          The claim form doesn't show {(caseFile.policy_would_fill || []).join(', ').toLowerCase()}.
          The policy schedule fills these, and lets InsurAI check the vehicle details and policy dates against the claim.
        </div>
      )}

      {caseFile && (
        <div className="flex flex-col gap-3" style={{ fontSize: 13.5 }}>
          {caseFile.documents?.length > 0 && (
            <p style={{ margin: 0, color: 'var(--ink-2)' }}>
              Read: {caseFile.documents.map(d => `${d.file_name} (${d.kind}${d.handwritten ? ', handwritten' : ''})`).join(' · ')}
            </p>
          )}
          {(caseFile.unreadable?.length > 0 || caseFile.uncertain?.length > 0) && (
            <p style={{ margin: 0, padding: '8px 12px', borderRadius: 4, background: 'var(--warning-bg)', color: 'var(--ink)' }}>
              <strong style={{ fontWeight: 600 }}>Check these against the document:</strong>{' '}
              {[...(caseFile.unreadable || []).map(f => `${f.replace(/_/g, ' ')} (couldn't read)`),
                ...(caseFile.uncertain || []).map(f => `${f.replace(/_/g, ' ')} (unsure)`)].join(', ')}
            </p>
          )}
          <div className="flex flex-wrap items-center gap-2">
            <label htmlFor="reported-date" style={{ color: 'var(--ink-2)' }}>Date the claim was reported</label>
            <input
              id="reported-date" type="date" defaultValue={caseFile.reported_date} key={caseFile.reported_date}
              max={new Date().toISOString().slice(0, 10)}
              onBlur={e => e.target.value !== caseFile.reported_date && setReported(e.target.value)}
              className="outline-none focus:[border-color:var(--accent)]"
              style={{ height: 34, padding: '0 8px', borderRadius: 4, border: '1px solid var(--line-strong)', background: 'var(--surface)', color: 'var(--ink)', font: 'inherit' }}
            />
          </div>
          {(caseFile.photo_evidence || []).length > 0 && (
            <p style={{ margin: 0, color: 'var(--ink-2)' }}>
              {caseFile.photo_evidence.length} photo{caseFile.photo_evidence.length > 1 ? 's' : ''} compared with the claim. Any mismatch is listed under the checks.
            </p>
          )}
          {(caseFile.missing_documents || []).length > 0 && (
            <p style={{ margin: 0 }}>
              <span style={{ fontWeight: 600 }}>Still needed: </span>
              <span style={{ color: 'var(--ink-2)' }}>{caseFile.missing_documents.join(' · ')}</span>
            </p>
          )}
          {(caseFile.notes || []).length > 0 && (
            <p style={{ margin: 0, color: 'var(--ink-2)' }}>
              <span style={{ color: 'var(--muted)' }}>From your notes: </span>
              {caseFile.notes.map(n => n.summary || n.text).filter(Boolean).join(' · ')}
            </p>
          )}
        </div>
      )}
    </section>
  )
}
