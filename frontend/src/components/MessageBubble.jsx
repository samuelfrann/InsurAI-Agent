import { marked } from 'marked'
import FraudCard, { isFraudResult, parseFraudResult } from './FraudCard'

marked.setOptions({ breaks: true })

function getTime(ts) {
  const d = ts ? new Date(ts) : new Date()
  return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
}

// While the agent works: one plain line, e.g. "Looking up NAICOM and CIIN guidance…".
function Working({ steps = [] }) {
  const current = steps[steps.length - 1] || 'Thinking'
  return (
    <div className="flex items-center gap-2.5" role="status" aria-live="polite" style={{ color: 'var(--ink-2)' }}>
      <span className="step-pulse" aria-hidden="true" />
      <span>{current}…</span>
    </div>
  )
}

function AiBody({ content, streaming, steps }) {
  if (isFraudResult(content)) return <FraudCard data={parseFraudResult(content)} />
  if (streaming && !content) return <Working steps={steps} />
  return (
    <div
      className="ai-content"
      style={{ color: 'var(--ink)', wordBreak: 'break-word', fontSize: 14.5, lineHeight: 1.65 }}
      dangerouslySetInnerHTML={{
        __html: streaming
          ? marked.parse(content) + '<span class="inline-block w-0.5 h-3.5 bg-current ml-0.5 animate-pulse" />'
          : marked.parse(content),
      }}
    />
  )
}

export default function MessageBubble({ message, username, isLast }) {
  const { role, content, timestamp, streaming, steps } = message
  const isUser = role === 'user'

  return (
    <article
      className="grid grid-cols-1 sm:grid-cols-[96px_minmax(0,1fr)] gap-1 sm:gap-5 anim-msg"
      style={{ paddingBottom: isLast ? 0 : 24, borderBottom: isLast ? 'none' : '1px solid var(--line-soft)' }}
    >
      <div className="flex sm:flex-col items-baseline sm:items-start gap-2 sm:gap-0.5">
        <span style={{ fontWeight: 600 }}>{isUser ? (username || 'You') : 'InsurAI'}</span>
        <span className="mono" style={{ fontSize: 12, color: 'var(--muted)' }}>{getTime(timestamp)}</span>
      </div>

      <div className="flex flex-col gap-3 min-w-0">
        {isUser ? (
          <p style={{ margin: 0, whiteSpace: 'pre-wrap', wordBreak: 'break-word', fontSize: 14.5, lineHeight: 1.65 }}>{content}</p>
        ) : (
          <AiBody content={content} streaming={streaming} steps={steps} />
        )}
      </div>
    </article>
  )
}
