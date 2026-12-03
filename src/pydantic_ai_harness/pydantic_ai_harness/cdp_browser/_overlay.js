// Shows where the agent is acting on the page: a cursor (a dot) that moves from place to place, and a labelled
// box around the element. `overlay.py` injects this into every new document and calls `__agentOverlay(op, ...)`.
// The page tells the host what it is showing through the `__agentOverlayShown` binding.
//
// Input the host sends (`Input.*`, `DOM.focus`) is shown before it lands, with the host waiting `CONFIG.delay` ms.
// What the agent does from JavaScript (`el.click()`) takes effect at once, so it is shown as it happens.
//
// All of this only applies while the host has "armed" the overlay, which it does for the length of each command
// that can interact with the page. So the page's own scripts, and a person using the window, are left alone.
(function (CONFIG) {
  'use strict'
  if (window.top !== window || window.__agentOverlay) return

  const COLOR = '#ff2d6f'
  const CSS = `
    .dot, .box { position: absolute; left: 0; top: 0; box-sizing: border-box; }
    .dot { display: none; z-index: 1; width: 16px; height: 16px; margin: -8px 0 0 -8px; border-radius: 50%;
           background: ${COLOR}; box-shadow: 0 0 0 2px #fff, 0 1px 6px rgba(0, 0, 0, .5); }
    .box { border: 3px solid ${COLOR}; border-radius: 6px; background: rgba(255, 45, 111, .12);
           box-shadow: 0 0 0 1.5px rgba(255, 255, 255, .9), 0 0 18px rgba(255, 45, 111, .7); }
    .label { position: absolute; left: -3px; bottom: 100%; margin-bottom: 3px; padding: 1px 7px;
             border-radius: 4px; background: ${COLOR}; color: #fff; white-space: nowrap;
             font: 600 12px/1.5 system-ui, sans-serif; box-shadow: 0 0 0 1.5px rgba(255, 255, 255, .9); }
    .label.below { bottom: auto; top: 100%; margin: 3px 0 0; }
  `
  // interactions shown per armed command; a script touching thousands of elements would otherwise force a layout each
  const MAX_NOTES = 30
  const MAX_BOXES = 12
  // an element isn't boxed again within this many ms, e.g. for mousedown, focus and click from one click
  const BOX_REPEAT = 1000
  // how long a box stays, in ms
  const BOX_SHOWN = 900

  let armed = false
  // the command is a mouse event from the host, which says where it is: what the page does in answer, e.g. moving
  // focus or filling in another field, isn't the agent acting, and mustn't take the cursor away
  let pointing = false
  // the host is saying where it is about to act
  let fromHost = false
  let notes = 0

  let root = null
  let layer = null
  let dot = null
  let boxes = 0
  const boxedAt = new WeakMap()

  // the cursor: `pos` is where it is drawn, on its way to `target`
  let placed = false
  // it has only been put in the middle for want of anywhere better
  let unplaced = true
  let frame = 0
  let frameTime = 0
  const target = { x: 0, y: 0 }
  const pos = { x: 0, y: 0, vx: 0, vy: 0 }

  /** Create the overlay element, or put it back if the page removed it. False before the document has a root. */
  function ensure() {
    if (root && root.isConnected) return true
    if (!document.documentElement) return false
    if (!root) {
      root = document.createElement('agent-overlay')
      root.setAttribute('aria-hidden', 'true')
      // set through the CSSOM, and the sheet constructed, so a strict Content-Security-Policy doesn't block them
      root.style.cssText =
        'all: initial !important; position: fixed !important; inset: 0 !important; display: block !important;' +
        'z-index: 2147483647 !important; pointer-events: none !important; overflow: hidden !important;'
      layer = root.attachShadow({ mode: 'closed' })
      const sheet = new CSSStyleSheet()
      sheet.replaceSync(CSS)
      layer.adoptedStyleSheets = [sheet]
      dot = layer.appendChild(document.createElement('div'))
      dot.className = 'dot'
    }
    document.documentElement.appendChild(root)
    return true
  }

  function draw() {
    // `translate`, not `transform`: the pulse animates `scale`, which applies outside `transform` and would scale the
    // dot's offset too, moving it across the page.
    dot.style.translate = `${pos.x}px ${pos.y}px`
  }

  /** Put the cursor somewhere without animating. */
  function place(x, y) {
    x = Math.max(3, Math.min(window.innerWidth - 3, x))
    y = Math.max(3, Math.min(window.innerHeight - 3, y))
    target.x = pos.x = x
    target.y = pos.y = y
    pos.vx = pos.vy = 0
    placed = true
    dot.style.display = 'block'
    draw()
  }

  window.addEventListener(
    'resize',
    () => {
      if (placed) place(target.x, target.y)
    },
    { passive: true },
  )

  /** Start the cursor where it was on the previous page, if it hasn't been anywhere on this one yet. */
  function restore(x, y) {
    if (unplaced && x != null && ensure()) {
      place(x, y)
      unplaced = false
    }
  }

  // Shown from page load so there's something to follow before the first interaction; usually `restore` has already
  // placed it where it was on the previous page.
  function appear() {
    if (!placed && ensure()) place(window.innerWidth / 2, window.innerHeight / 2)
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', appear, { once: true })
  else appear()

  // The cursor moves like a hand: a slight arc (a cubic Bézier) at "minimum jerk" speed, the usual model of a human
  // reach, with no overshoot, skewed a little towards a quick start and a longer approach.
  let path = null
  // ms until the interaction being shown takes effect, when the host has said; otherwise it's `CONFIG.delay`
  let within = null

  function ease(u) {
    u = u ** 0.85
    return u * u * u * (10 - 15 * u + 6 * u * u)
  }

  function along([a, b, c, d], s) {
    const t = 1 - s
    const point = (k) => t * t * t * a[k] + 3 * t * t * s * b[k] + 3 * t * s * s * c[k] + s * s * s * d[k]
    return { x: point('x'), y: point('y') }
  }

  function step(now) {
    path.start ??= now
    const u = Math.min((now - path.start) / path.duration, 1)
    if (u >= 1) {
      place(target.x, target.y)
      frame = 0
      path = null
      return
    }
    const at = along(path.points, ease(u))
    // px per ms, so that a change of target mid-move can carry on in the same direction
    if (frameTime && now > frameTime) {
      pos.vx = (at.x - pos.x) / (now - frameTime)
      pos.vy = (at.y - pos.y) / (now - frameTime)
    }
    frameTime = now
    pos.x = at.x
    pos.y = at.y
    draw()
    frame = requestAnimationFrame(step)
  }

  /** Send the cursor to a point in the viewport. True if that's somewhere new. */
  function moveTo(x, y) {
    x = Math.max(3, Math.min(window.innerWidth - 3, x))
    y = Math.max(3, Math.min(window.innerHeight - 3, y))
    if (!placed) place(window.innerWidth / 2, window.innerHeight / 2)
    unplaced = false
    if (Math.hypot(x - target.x, y - target.y) < 3) return false
    target.x = x
    target.y = y
    const from = { x: pos.x, y: pos.y }
    const dx = x - from.x
    const dy = y - from.y
    // Fitts's law: further takes longer, but not in proportion. Capped so the cursor has arrived, with a moment to
    // spare, before the host's input lands.
    const natural = 80 + 60 * Math.log2(1 + Math.hypot(dx, dy) / 15)
    const delay = within ?? CONFIG.delay
    const duration = Math.min(natural, delay > 0 ? Math.max(120, delay * 0.7) : 350)
    // bowed to one side by a twentieth to an eighth of the distance, as a wrist's arc is
    const bow = (Math.random() < 0.5 ? -1 : 1) * (0.05 + Math.random() * 0.08)
    const moving = frame && Math.hypot(pos.vx, pos.vy) > 0.05
    const leave = moving
      ? // already on the way somewhere: turn towards the new target rather than jerking round
        { x: from.x + (pos.vx * duration) / 3, y: from.y + (pos.vy * duration) / 3 }
      : { x: from.x + dx * 0.3 - dy * bow, y: from.y + dy * 0.3 + dx * bow }
    const arrive = { x: from.x + dx * 0.7 - dy * bow, y: from.y + dy * 0.7 + dx * bow }
    path = { points: [from, leave, arrive, { x, y }], start: null, duration }
    frameTime = 0
    if (!frame) frame = requestAnimationFrame(step)
    return true
  }

  function pulse() {
    if (!placed) return
    const keyframes = [{ scale: 1 }, { scale: 0.6, offset: 0.3 }, { scale: 1.6, offset: 0.7 }, { scale: 1 }]
    dot.animate(keyframes, { duration: 380, easing: 'ease-out' })
  }

  /** Put a labelled box round a rectangle, closing in on it, for `BOX_SHOWN` ms. False if it was boxed a moment ago. */
  function showBox(el, rect, label) {
    const now = performance.now()
    if (rect.width >= window.innerWidth * 0.95 && rect.height >= window.innerHeight * 0.95) return false
    if (boxes >= MAX_BOXES || now - (boxedAt.get(el) ?? -Infinity) < BOX_REPEAT) return false
    boxedAt.set(el, now)
    const pad = 4
    const width = rect.width + 2 * pad
    const height = rect.height + 2 * pad
    const box = layer.appendChild(document.createElement('div'))
    box.className = 'box'
    box.style.left = `${rect.left - pad}px`
    box.style.top = `${rect.top - pad}px`
    box.style.width = `${width}px`
    box.style.height = `${height}px`
    if (label) {
      const tag = box.appendChild(document.createElement('div'))
      tag.className = rect.top < 30 ? 'label below' : 'label'
      tag.textContent = label
    }
    boxes++
    const out = `scale(${1 + 36 / width}, ${1 + 36 / height})`
    box.animate(
      [
        { opacity: 0.3, transform: out },
        { opacity: 1, transform: 'none' },
      ],
      { duration: 180, easing: 'ease-out' },
    )
    setTimeout(() => {
      box.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 350, easing: 'ease-in', fill: 'forwards' })
      setTimeout(() => {
        box.remove()
        boxes--
      }, 350)
    }, BOX_SHOWN)
    return true
  }

  /** The nearest element with a size, and its rectangle: an `<option>` has none, so its `<select>` is used. */
  function sized(el) {
    for (let i = 0; el instanceof Element && i < 4; i++, el = el.parentElement) {
      if (el === document.body || el === document.documentElement) return null
      if (el instanceof HTMLInputElement && el.type === 'hidden') return null
      const rect = el.getBoundingClientRect()
      if (rect.width > 0 && rect.height > 0) return [el, rect]
    }
    return null
  }

  /**
   * Point at `el`: box it, and send the cursor to the viewport point (x, y) if there is one, otherwise to the
   * element's centre. Returns whether anything new is on show.
   */
  function reveal(el, x, y, box, label) {
    if (!ensure()) return false
    const found = sized(el)
    let fresh = Boolean(box && found && showBox(found[0], found[1], label))
    if (x == null && found) {
      x = found[1].left + found[1].width / 2
      y = found[1].top + found[1].height / 2
    }
    if (x != null && moveTo(x, y)) fresh = true
    return fresh
  }

  /**
   * Tell the host where the cursor is heading, so it can pace the agent's command and start the cursor from the same
   * place on the next page. The host can't ask instead: Chrome answers nothing while a navigation is pending.
   */
  function tell() {
    try {
      window.__agentOverlayShown(JSON.stringify({ cursor: placed ? [target.x, target.y] : null }))
    } catch {}
  }

  /**
   * Show an interaction that is happening now. True if it showed something new. Never throws: this runs inside the
   * page's own event dispatch and setters.
   */
  function note(el, label, x, y, box = true) {
    if (!armed || (pointing && !fromHost) || notes++ >= MAX_NOTES) return false
    try {
      const fresh = reveal(el, x, y, box, label)
      if (fresh) tell()
      return fresh
    } catch {
      return false
    }
  }

  const listen = (type, handler) => window.addEventListener(type, handler, { capture: true, passive: true })
  // real input from `Input.dispatchMouseEvent` has a position; a click from a script doesn't
  const hasPoint = (e) => e.isTrusted && (e.clientX || e.clientY)
  const entry = (el) =>
    el instanceof HTMLSelectElement ? 'select' : el.type === 'checkbox' || el.type === 'radio' ? 'check' : 'type'
  const submitButton = (form) => form.querySelector('[type=submit], button:not([type])') || form
  // No listener for `mousemove`: the host says where it moves the mouse, and Chrome also sends the page moves of its
  // own, at the real pointer's place, whenever the page changes under it. With the pointer outside the window, those
  // sent the cursor to the nearest corner between clicks.
  for (const type of ['mousedown', 'click']) {
    listen(type, (e) => {
      if (hasPoint(e)) note(e.target, 'click', e.clientX, e.clientY)
      else note(e.target, 'click')
      if (type === 'click' && armed) pulse()
    })
  }
  listen('focusin', (e) => note(e.target, 'focus'))
  listen('keydown', (e) => note(e.target, 'type'))
  listen('input', (e) => note(e.target, entry(e.target)))
  listen('change', (e) => note(e.target, entry(e.target)))
  listen('submit', (e) => note(e.submitter || submitButton(e.target), 'submit'))

  // Setting a value, and `focus()` in an unfocused window, fire no event, so these wrappers show them.
  const focus = HTMLElement.prototype.focus
  HTMLElement.prototype.focus = function (...args) {
    const result = focus.apply(this, args)
    // after, as focusing can scroll the element into view
    if (armed) note(this, 'focus')
    return result
  }
  function watchSetter(proto, name) {
    const descriptor = Object.getOwnPropertyDescriptor(proto, name)
    const original = descriptor.set
    descriptor.set = function (value) {
      original.call(this, value)
      if (armed) note(this, entry(this))
    }
    Object.defineProperty(proto, name, descriptor)
  }
  watchSetter(HTMLInputElement.prototype, 'value')
  watchSetter(HTMLInputElement.prototype, 'checked')
  watchSetter(HTMLTextAreaElement.prototype, 'value')
  watchSetter(HTMLSelectElement.prototype, 'value')
  watchSetter(HTMLSelectElement.prototype, 'selectedIndex')

  function overlay(op, ...args) {
    try {
      switch (op) {
        case 'arm': {
          // x, y: where the cursor was on the previous page, if anywhere
          const [mouse, x, y] = args
          armed = true
          pointing = !!mouse
          notes = 0
          restore(x, y)
          return true
        }
        case 'at': {
          // the viewport point the host is about to act on (CDP visual-viewport coords), and in how many ms
          const [rawX, rawY, box, label, ms] = args
          const vv = window.visualViewport
          const x = rawX + (vv ? vv.offsetLeft : 0)
          const y = rawY + (vv ? vv.offsetTop : 0)
          within = ms ?? null
          fromHost = true
          try {
            return note(document.elementFromPoint(x, y), label, x, y, box)
          } finally {
            within = null
            fromHost = false
          }
        }
        case 'disarm':
          armed = false
          pointing = false
          restore(...args)
          return placed ? [target.x, target.y] : null
        case 'place':
          restore(...args)
          return true
        case 'hide':
        case 'show':
          if (root) root.style.setProperty('display', op === 'hide' ? 'none' : 'block', 'important')
          return true
      }
    } catch {}
    return null
  }
  Object.defineProperty(window, '__agentOverlay', { value: overlay })
})
