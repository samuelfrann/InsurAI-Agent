import { useRef } from 'react'

/**
 * A drag handle on the left edge of a right-hand panel. Drag (mouse, pen or
 * touch) to resize, use ←/→ when focused, Home/End for the limits, and
 * double-click or Enter to reset to the default width.
 */
export default function ResizeHandle({ value, min, max, defaultValue, onChange, onCommit, label }) {
  const drag = useRef(null)
  const maxNow = () => (typeof max === 'function' ? max() : max)
  const clamp = w => Math.round(Math.min(maxNow(), Math.max(min, w)))
  const set = w => { const c = clamp(w); onChange(c); return c }

  function onPointerDown(e) {
    e.preventDefault()
    drag.current = { x: e.clientX, w: value }
    e.currentTarget.setPointerCapture(e.pointerId)
    document.body.style.userSelect = 'none'
    document.body.style.cursor = 'col-resize'
  }
  function onPointerMove(e) {
    if (!drag.current) return
    // The panel is on the right, so dragging left makes it wider
    set(drag.current.w + (drag.current.x - e.clientX))
  }
  function end() {
    if (!drag.current) return
    drag.current = null
    document.body.style.userSelect = ''
    document.body.style.cursor = ''
    onCommit?.(value)
  }
  function onKeyDown(e) {
    const step = e.shiftKey ? 64 : 16
    let next = null
    if (e.key === 'ArrowLeft') next = value + step
    else if (e.key === 'ArrowRight') next = value - step
    else if (e.key === 'Home') next = min
    else if (e.key === 'End') next = maxNow()
    else if (e.key === 'Enter') next = defaultValue
    if (next === null) return
    e.preventDefault()
    onCommit?.(set(next))
  }

  return (
    <div
      role="separator"
      aria-orientation="vertical"
      aria-label={label}
      aria-valuenow={value}
      aria-valuemin={min}
      aria-valuemax={maxNow()}
      tabIndex={0}
      title="Drag to resize · double-click to reset"
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={end}
      onPointerCancel={end}
      onDoubleClick={() => onCommit?.(set(defaultValue))}
      onKeyDown={onKeyDown}
      className="group hidden lg:block absolute top-0 bottom-0 z-10 outline-none"
      style={{ left: 0, width: 10, cursor: 'col-resize', touchAction: 'none' }}
    >
      {/* the edge lights up on hover, drag or keyboard focus */}
      <span aria-hidden="true" className="absolute top-0 bottom-0 group-hover:[background:var(--accent)] group-focus-visible:[background:var(--accent)] group-active:[background:var(--accent)]"
        style={{ width: 2, left: 0, background: 'transparent', transition: 'background .15s' }} />
    </div>
  )
}
