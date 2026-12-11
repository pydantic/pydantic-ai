// The driver's view of the page, and its hands on it. `driver.py` evaluates this function with an operation:
//
//   snapshot            the controls on the page, numbered by `id`, nearest the viewport first if there are too
//                       many, and the text in the viewport
//   locate, id          where to click a control, scrolling it into view; an error if it has gone, or is covered
//                       at every point tried
//   consent             where to click to dismiss a cookie consent banner: the button that shares least
//   prepare, id         focus a field and select what's in it, so that typing replaces it
//   select, id, value   choose an option of a `<select>`
//   text                the whole page's text, for reading something off it
//   scroll, direction   one screen down (1) or up (-1)
//
// A control keeps its `id` for as long as its node lives, so an `id` from a snapshot can't act on a different
// control if the page has changed since. The approach follows browser-use's jev-ultrafast.
(function (op, id, value) {
  const cache = (window.__agentDriver ||= { ids: new WeakMap(), nodes: new Map(), next: 1 })
  // checkbox or radio input -> the label clicked in its place, when the input is hidden (see `seen`)
  cache.stand_ins ||= new WeakMap()
  // hidden-looking inputs that take the click themselves (see `seen`)
  cache.transparent ||= new WeakSet()
  const MAX_ELEMENTS = 150
  // the nearest `MAX_ELEMENTS` are chosen from at most this many
  const MAX_CANDIDATES = 600
  // caps the cursor and click-handler checks on non-standard elements, which force style recalculation
  const MAX_LOOKED = 5000
  // the most controls one snapshot considers, in document order; each costs a name lookup and a duplicate check
  const MAX_CONTROLS = 3000
  // how far back an unlabelled field looks for its label, per level, so a page can't make that quadratic
  const MAX_SIBLINGS = 20
  const MAX_OPTIONS = 30
  const MAX_TEXT = 4000
  const MAX_TITLE = 300
  // page-set strings that aren't shown to a person, capped so a page can't send megabytes back in every snapshot
  const MAX_KEY = 200
  const MAX_URL = 2000
  const key = (s) => String(s).slice(0, MAX_KEY)

  const identity = (e) => {
    if (!cache.ids.has(e)) cache.ids.set(e, cache.next++)
    const number = cache.ids.get(e)
    cache.nodes.set(number, e)
    return number
  }
  const visible = (e) =>
    !e.closest('[aria-hidden="true"], [inert]') && e.checkVisibility({ opacityProperty: true, visibilityProperty: true })
  const tidy = (text, max = 80) => {
    text = (text || '').replace(/\s+/g, ' ').trim()
    return text.length > max ? text.slice(0, max - 1) + '…' : text
  }

  /** What a person would call a control: its label, failing that its text, failing that a hint. */
  function name(e, seen = new Set()) {
    if (!e || seen.has(e)) return ''
    seen.add(e)
    const labelledBy = (e.getAttribute('aria-labelledby') || '')
      .split(/\s+/)
      .map((ref) => name(document.getElementById(ref), seen))
      .filter(Boolean)
      .join(' ')
    const labels = [...(e.labels || [])].map((label) => name(label, seen)).filter(Boolean)
    const isInput = ['INPUT', 'TEXTAREA', 'SELECT'].includes(e.tagName)
    return tidy(
      labelledBy ||
        e.getAttribute('aria-label') ||
        labels.join(' ') ||
        (['button', 'submit', 'reset'].includes(e.type) && e.tagName === 'INPUT' ? e.value : '') ||
        e.getAttribute('alt') ||
        (isInput ? '' : e.innerText || e.textContent) ||
        e.getAttribute('title') ||
        e.getAttribute('placeholder') ||
        e.getAttribute('name'),
    )
  }

  /**
   * A name for a control the page doesn't name: an icon's title, a test id, its table column, or the text before it.
   * In one night's traces 10% of the driver's actions were on controls called only "combobox" or "button", and in
   * Retool's create-table dialog Jev cycled through the wrong unlabelled dropdowns.
   */
  // Per table, built once per call: a page can hold thousands of unnamed cells, and rescanning the table for each one
  // is quadratic in its size.
  const tableIndex = new WeakMap()
  function indexOf(table) {
    let index = tableIndex.get(table)
    if (!index) {
      // rows numbered from the first row with data, as a person counts, so header rows don't shift the number
      const rows = [...table.querySelectorAll('tr, [role="row"]')].filter((r) =>
        r.querySelector('td, [role="gridcell"], [role="cell"]'),
      )
      index = {
        headers: table.querySelectorAll('th, [role="columnheader"]'),
        rowNumbers: new Map(rows.map((r, i) => [r, i + 1])),
      }
      tableIndex.set(table, index)
    }
    return index
  }

  function unnamed(e) {
    const icon = e.querySelector('[aria-label], [title], svg title')
    const iconName = icon && (icon.getAttribute('aria-label') || icon.getAttribute('title') || icon.textContent)
    if (iconName && tidy(iconName)) return tidy(iconName, 40)
    const testId = e.getAttribute('data-testid') || e.getAttribute('data-test') || e.getAttribute('data-cy')
    if (testId) return tidy(testId.replace(/[-_]+/g, ' '), 40)
    const cell = e.closest('td, [role="gridcell"], [role="cell"]')
    const table = cell?.closest('table, [role="grid"], [role="table"]')
    if (table) {
      const row = cell.parentElement
      const { headers, rowNumbers } = indexOf(table)
      const header = headers[[...row.children].indexOf(cell)]
      if (header && tidy(header.innerText)) return `${tidy(header.innerText, 30)} (row ${rowNumbers.get(row) ?? 0})`
    }
    // a label not tied to the field: the nearest text before it, among its or its parents' siblings
    let node = e
    for (let depth = 0; node && node !== document.body && depth < 3; depth++, node = node.parentElement) {
      let before = node.previousElementSibling
      for (let seen = 0; before && seen < MAX_SIBLINGS; seen++, before = before.previousElementSibling) {
        if (before.matches(SELECTOR) || before.querySelector(SELECTOR)) break
        const text = tidy(before.innerText, 40)
        if (text) return text
      }
    }
    const icons = [...e.classList].map((c) => c.match(/^(?:icon|fa|bi|ti|lucide)-(.+)$/)?.[1]).filter(Boolean)
    return icons.length ? icons[0].replace(/[-_]+/g, ' ') : ''
  }

  const ROLES = [
    'button', 'link', 'checkbox', 'radio', 'switch', 'tab', 'menuitem', 'menuitemcheckbox', 'menuitemradio', 'option',
    'gridcell', 'combobox', 'textbox', 'searchbox', 'spinbutton', 'treeitem',
  ] // prettier-ignore
  const SELECTOR =
    'a[href], button, input, textarea, select, summary, [contenteditable="true"], [contenteditable=""], ' +
    ROLES.map((role) => `[role="${role}"]`).join(', ')
  const DIALOG = '[role="dialog"], [role="alertdialog"], dialog[open], [aria-modal="true"]'
  const TEXT_INPUTS = ['text', 'email', 'url', 'tel', 'password', 'date', 'time', 'datetime-local', 'month', 'week']

  function role(e) {
    const explicit = e.getAttribute('role')
    if (ROLES.includes(explicit)) return explicit
    if (e.tagName === 'BUTTON' || e.tagName === 'SUMMARY') return 'button'
    if (e.tagName === 'A') return 'link'
    if (e.tagName === 'SELECT') return 'combobox'
    if (e.tagName === 'TEXTAREA' || e.isContentEditable) return 'textbox'
    if (e.tagName === 'INPUT') {
      if (['checkbox', 'radio'].includes(e.type)) return e.type
      if (['button', 'submit', 'reset', 'image'].includes(e.type)) return 'button'
      if (e.type === 'search') return 'searchbox'
      if (e.type === 'number') return 'spinbutton'
      if (TEXT_INPUTS.includes(e.type)) return 'textbox'
    }
    return null
  }

  const inViewport = (rect) => {
    const x = rect.x + rect.width / 2
    const y = rect.y + rect.height / 2
    const vv = window.visualViewport
    const ox = vv ? vv.offsetLeft : 0
    const oy = vv ? vv.offsetTop : 0
    const vw = vv ? vv.width : innerWidth
    const vh = vv ? vv.height : innerHeight
    return rect.width > 0 && rect.height > 0 && x >= ox && y >= oy && x < ox + vw && y < oy + vh
  }

  /** Convert layout-viewport coordinates (from `getBoundingClientRect`) to CDP `Input.dispatchMouseEvent` coordinates. */
  const toCdpPoint = (x, y) => {
    const vv = window.visualViewport
    return { x: x - (vv ? vv.offsetLeft : 0), y: y - (vv ? vv.offsetTop : 0) }
  }

  /**
   * The element that is seen and clicked for a control. Styled checkboxes and radio buttons often hide the real
   * input (transparent, or a pixel across) and draw a label in its place, which is then clicked instead.
   */
  function seen(e) {
    cache.stand_ins.delete(e)
    cache.transparent.delete(e)
    const rect = e.getBoundingClientRect()
    const hidden = !visible(e) || rect.width < 8 || rect.height < 8
    if (!hidden || !['checkbox', 'radio'].includes(e.type)) return e
    // Transparent but full size and on top, like TodoMVC's ticks: clicked itself, as a click on the label or parent
    // landed on the todo's text and did nothing.
    const x = rect.x + rect.width / 2
    const y = rect.y + rect.height / 2
    if (rect.width >= 8 && rect.height >= 8 && e.checkVisibility({ visibilityProperty: true }) && document.elementFromPoint(x, y) === e) {
      cache.transparent.add(e)
      return e
    }
    const label = [...(e.labels || [])].find(visible) || e.closest('label') || e.parentElement
    if (!label || !visible(label)) return null
    cache.stand_ins.set(e, label)
    return label
  }

  /**
   * The page's controls in document order: standard ones, and plain elements made to be clicked. Sites build menus,
   * date pickers and options from `<div>`s, given away by the hand cursor, an `onclick` or `tabindex="0"`.
   */
  function controls() {
    const found = []
    let looked = 0
    const all = document.body.querySelectorAll('*')
    // Which elements are inside a control, and which hold one, worked out once in linear time: asking `closest` and
    // `querySelector` of each element instead walks its ancestors and subtree, quadratic in how deep a page nests.
    const isControl = new WeakSet()
    const inside = new WeakSet()
    const holds = new WeakSet()
    for (const e of all) {
      const parent = e.parentElement
      // document order visits a parent before its children
      if (parent && (isControl.has(parent) || inside.has(parent))) inside.add(e)
      if (e.matches(SELECTOR)) {
        isControl.add(e)
        // mark ancestors until one is already marked: each element is marked once overall
        for (let up = parent; up && !holds.has(up); up = up.parentElement) holds.add(up)
      }
    }
    for (const e of all) {
      if (found.length >= MAX_CONTROLS) break
      if (isControl.has(e)) {
        if (role(e)) found.push(e)
        continue
      }
      // a `<label>` is clicked through the input it labels
      if (++looked > MAX_LOOKED || e.tagName === 'LABEL' || inside.has(e) || holds.has(e)) continue
      const made =
        e.hasAttribute('onclick') ||
        e.getAttribute('tabindex') === '0' ||
        // the outermost element with the hand cursor: its children inherit it
        (getComputedStyle(e).cursor === 'pointer' && getComputedStyle(e.parentElement).cursor !== 'pointer')
      if (!made || found.at(-1)?.contains(e)) continue
      const rect = e.getBoundingClientRect()
      const large = rect.width * rect.height > innerWidth * innerHeight * 0.5
      if (rect.width >= 10 && rect.height >= 10 && !large && name(e)) found.push(e)
    }
    return found
  }

  /**
   * What tells `e` apart from `others` with the same label (an "Add to cart" on every product): a heading or name in
   * the largest ancestor holding none of the others, i.e. its card or row, else that ancestor's first other line.
   * Stopping there keeps the name from coming from a page-level heading shared by all of them.
   */
  function context(e, label, others) {
    let node = e
    while (node.parentElement && node.parentElement !== document.body && !others.some((o) => o !== e && node.parentElement.contains(o))) {
      node = node.parentElement
    }
    if (node === e) return null
    for (const named of node.querySelectorAll('h1, h2, h3, h4, h5, h6, [role="heading"], [class*="name" i], [class*="title" i]')) {
      if (named.contains(e) || e.contains(named)) continue
      const text = tidy(named.innerText, 60)
      if (text && text !== label) return text
    }
    const lines = (node.innerText || '').split('\n').map((line) => tidy(line, 60)).filter(Boolean)
    return lines.find((line) => line !== label && !label.includes(line)) || null
  }

  /** Whether the page says it's still working: a spinner or a bar with no value to show, or `aria-busy`. */
  function busy() {
    for (const e of document.querySelectorAll('[aria-busy="true"], [role="progressbar"]:not([aria-valuenow])')) {
      if (e !== document.body && e !== document.documentElement && visible(e) && inViewport(e.getBoundingClientRect())) {
        return true
      }
    }
    return false
  }

  const cleanUrl = () => {
    try {
      const parsed = new URL(location.href)
      parsed.search = ''
      parsed.hash = ''
      return parsed.href.slice(0, MAX_URL)
    } catch {
      return location.href.split('#')[0].split('?')[0].slice(0, MAX_URL)
    }
  }

  function snapshot() {
    if (!document.body || document.readyState === 'loading') return { loading: true }
    if (!cache.watching) {
      // a page open a while is taken to be quiet; one just opened, to have only now changed
      cache.changed = performance.now() < 1500 ? performance.now() : 0
      cache.watching = new MutationObserver(() => (cache.changed = performance.now()))
      cache.watching.observe(document.body, { childList: true, subtree: true, characterData: true })
    }
    for (const [number, e] of cache.nodes) if (!e.isConnected) cache.nodes.delete(number)
    const elements = []
    const listed = []
    const away = new Map()
    let omitted = 0
    const populateState = (el, kind, label, element) => {
      for (const state of ['checked', 'selected', 'expanded', 'value', 'options', 'editable', 'secret', 'called', 'placeholder']) {
        delete element[state]
      }
      for (const state of ['checked', 'selected', 'expanded']) {
        const stated = el.getAttribute('aria-' + state)
        if (stated !== null) element[state] = key(stated)
      }
      if (['checkbox', 'radio'].includes(el.type)) element.checked = String(el.checked)
      if (el.tagName === 'SELECT') {
        element.value = tidy([...el.selectedOptions].map((o) => o.label).join(', '))
        element.options = [...el.options]
          .filter((o) => !o.selected && !o.matches(':disabled'))
          .slice(0, MAX_OPTIONS)
          .map((o) => ({ value: String(identity(o)), label: tidy(o.label) }))
      } else {
        const readOnly = el.readOnly || el.getAttribute('aria-readonly') === 'true'
        const takesText =
          ['textbox', 'searchbox', 'spinbutton'].includes(kind) ||
          (kind === 'combobox' && ['INPUT', 'TEXTAREA'].includes(el.tagName))
        if (takesText) {
          element.editable = !readOnly
          const held = 'value' in el ? String(el.value) : el.innerText
          const autocomplete = (el.getAttribute('autocomplete') || '').trim().toLowerCase().split(/\s+/)
          const isSecret = el.type === 'password' || autocomplete.includes('one-time-code')
          // a password or one-time-code's value stays in the page; only whether it is filled goes back
          element.value = isSecret ? (held ? '(filled, hidden)' : '') : tidy(held, 200)
          if (isSecret) element.secret = true
          // The field's id or name (`destinationInput`) tells apart fields with the same label, or with a label that
          // is only their current value.
          const called = tidy(el.id || el.getAttribute('name') || '', 40)
          if (called) element.called = called
          const placeholder = tidy(el.getAttribute('placeholder') || '', 60)
          if (placeholder && placeholder !== label) element.placeholder = placeholder
        }
      }
    }
    for (const e of controls()) {
      const kind = role(e) || 'clickable'
      if (e.type === 'hidden' || e.type === 'file') continue
      const shown = seen(e)
      if (!shown || !(visible(shown) || cache.transparent.has(shown))) continue
      const rect = shown.getBoundingClientRect()
      if (rect.width <= 0 || rect.height <= 0) continue
      if (e.matches(':disabled') || e.closest('[aria-disabled="true"]')) continue
      // the button inside a calendar cell is the control, not the cell
      if (kind === 'gridcell' && e.querySelector('button, [role="button"]')) continue
      const label = name(e) || unnamed(e) || kind
      // One control can appear twice (a menu item wrapping its link, two links to one place), splitting the model's
      // vote. Only one is listed, the inner one of a wrapper and what it wraps.
      const twin = listed.find(
        (other) =>
          other.label === label &&
          (other.e.contains(e) || e.contains(other.e) || (e.href && other.e.href === e.href)),
      )
      if (twin) {
        if (twin.e.contains(e)) {
          twin.e = e
          twin.element.id = identity(e)
          twin.element.role = kind
          populateState(e, kind, label, twin.element)
        }
        continue
      }
      if (elements.length >= MAX_CANDIDATES) {
        const dist =
          Math.max(0, rect.y + rect.height / 2 - innerHeight, -(rect.y + rect.height / 2)) +
          (rect.x + rect.width / 2 < 0 || rect.x + rect.width / 2 >= innerWidth ? innerWidth : 0)
        let worstIdx = -1
        let worstDist = dist
        for (let i = 0; i < elements.length; i++) {
          const d = away.get(elements[i])
          if (d > worstDist) {
            worstDist = d
            worstIdx = i
          }
        }
        omitted++
        if (worstIdx === -1) continue
        elements.splice(worstIdx, 1)
        listed.splice(worstIdx, 1)
      }
      const element = { id: identity(e), role: kind, label }
      // Off-screen controls are listed too, as clicking one scrolls to it, so the model needn't scroll to find them.
      // `away` is the distance off screen, for choosing which to keep on a long page.
      const x = rect.x + rect.width / 2
      const y = rect.y + rect.height / 2
      if (y >= innerHeight) element.offscreen = 'below'
      else if (y < 0) element.offscreen = 'above'
      else if (x < 0 || x >= innerWidth) element.offscreen = 'to the side'
      away.set(element, Math.max(0, y - innerHeight, -y) + (x < 0 || x >= innerWidth ? innerWidth : 0))
      listed.push({ e, label, element })
      populateState(e, kind, label, element)
      elements.push(element)
    }
    // controls sharing a label get a `near` from `context`
    const byLabel = new Map()
    for (const { e, label } of listed) byLabel.set(label, [...(byLabel.get(label) || []), e])
    for (const { e, label, element } of listed) {
      const same = byLabel.get(label)
      if (same.length > 1) {
        const near = context(e, label, same)
        if (near) element.near = near
      }
    }

    // An open dialog's text goes first, though it's usually at the end of the document, so it survives truncation.
    const inDialog = []
    const elsewhere = []
    let length = 0
    let dialogLength = 0
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT)
    const range = document.createRange()
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      const text = node.textContent.trim()
      const parent = node.parentElement
      if (!text || !parent || parent.closest('script, style, noscript, template') || !visible(parent)) continue
      range.selectNodeContents(node)
      const rect = range.getBoundingClientRect()
      if (rect.width > 0 && rect.height > 0 && rect.bottom > 0 && rect.top < innerHeight) {
        if (parent.closest(DIALOG)) {
          if (dialogLength < MAX_TEXT) {
            inDialog.push(text)
            dialogLength += text.length + 1
          }
        } else if (length < MAX_TEXT) {
          elsewhere.push(text)
          length += text.length + 1
        }
      }
    }
    if (elements.length > MAX_ELEMENTS) {
      // keep the nearest, in the order they come on the page
      const kept = new Set([...elements].sort((a, b) => away.get(a) - away.get(b)).slice(0, MAX_ELEMENTS))
      omitted += elements.length - kept.size
      elements.splice(0, elements.length, ...elements.filter((element) => kept.has(element)))
    }
    const height = document.documentElement.scrollHeight
    return {
      url: cleanUrl(),
      title: document.title.slice(0, MAX_TITLE),
      text: [...inDialog, ...elsewhere].join('\n').slice(0, MAX_TEXT),
      elements,
      omitted,
      // 'interactive' while styles and images are still arriving, when controls can yet move
      readyState: document.readyState,
      // apps fill a page in after it has loaded: ms since the content last changed, and whether it shows it's busy
      quietFor: performance.now() - cache.changed,
      busy: busy(),
      canScrollDown: scrollY + innerHeight < height - 2,
      canScrollUp: scrollY > 0,
      // whether the keyboard is in a field, so that Enter would submit it
      typing: cache.ids.has(document.activeElement) && elements.some((el) => el.id === cache.ids.get(document.activeElement) && el.editable),
    }
  }

  function locate() {
    const e = cache.nodes.get(id)
    if (!e || !e.isConnected) return { error: 'gone', detail: 'it is no longer on the page' }
    const shown = cache.stand_ins.get(e) || e
    if (!visible(shown) && !cache.transparent.has(shown)) return { error: 'gone', detail: 'it is no longer visible' }
    // where the keyboard is before the click, for `prepare`
    cache.focused = document.activeElement
    if (!inViewport(shown.getBoundingClientRect())) {
      shown.scrollIntoView({ block: 'center', inline: 'center', behavior: 'instant' })
    }
    const labels = [...(e.labels || [])]
    const ours = (hit) =>
      shown.contains(hit) || hit.contains(shown) || e.contains(hit) || labels.some((label) => label.contains(hit))
    let cover = null
    // If covered where it is, say by a sticky header, the control is scrolled to the middle and tried again.
    for (const recentre of [false, true]) {
      if (recentre) shown.scrollIntoView({ block: 'center', inline: 'center', behavior: 'instant' })
      const rect = shown.getBoundingClientRect()
      cover = null
      // middle first, then towards the edges: a badge over part of a control doesn't stop a person clicking the rest
      for (const [across, down] of [[0.5, 0.5], [0.25, 0.5], [0.75, 0.5], [0.5, 0.25], [0.5, 0.75], [0.1, 0.5], [0.9, 0.5]]) { // prettier-ignore
        const x = rect.x + rect.width * across
        const y = rect.y + rect.height * down
        if (x < 0 || y < 0 || x >= innerWidth || y >= innerHeight) continue
        const hit = document.elementFromPoint(x, y)
        if (!hit || ours(hit)) return toCdpPoint(x, y)
        cover ||= hit
      }
      if (!cover) return { x: rect.x + rect.width / 2, y: rect.y + rect.height / 2 }
    }
    const banner = consentBanner()
    // `consent` lets driver.py dismiss the banner itself rather than give up on the control
    return {
      error: 'covered',
      detail: `it is covered by ${name(cover) || cover.tagName.toLowerCase()}`,
      consent: Boolean(banner && (banner === cover || banner.contains(cover))),
    }
  }

  // Consent banners: known platforms' containers first, then a dialog or cookie-named element whose text is about
  // cookies.
  const CONSENT = [
    '#coiOverlay', '#coi-banner', '.coi-banner', '#onetrust-banner-sdk', '#onetrust-consent-sdk',
    '#CybotCookiebotDialog', '#usercentrics-root', '#usercentrics-cmp-ui', '#didomi-host', '#didomi-popup',
    '.qc-cmp2-container', '#qc-cmp2-container', '#truste-consent-track', '.truste_box_overlay', '.cc-window',
    '.cky-consent-container', '#cookie-law-info-bar', '#cmplz-cookiebanner-container', '.osano-cm-window',
    '#iubenda-cs-banner', '.fc-consent-root', '#gdpr-cookie-message', '#cookiescript_injected',
  ].join(', ') // prettier-ignore
  const MAYBE_CONSENT =
    '[role="dialog"], [aria-modal="true"], dialog[open], [id*="cookie" i], [class*="cookie" i], ' +
    '[id*="consent" i], [class*="consent" i], [id*="gdpr" i], [class*="gdpr" i]'
  const ABOUT_COOKIES = /cookie|consent|gdpr|personal data|tracking technolog/i
  const BUTTONS = 'button, [role="button"], a, input[type="button"], input[type="submit"]'

  function consentBanner() {
    const shown = (e) => {
      const rect = e.getBoundingClientRect()
      return rect.width > 0 && rect.height > 0 && visible(e)
    }
    for (const e of document.querySelectorAll(CONSENT)) {
      if (shown(e) || (e.shadowRoot && e.shadowRoot.querySelector(BUTTONS))) return e
    }
    for (const e of document.querySelectorAll(MAYBE_CONSENT)) {
      if (shown(e) && ABOUT_COOKIES.test(e.innerText || '') && e.querySelector(BUTTONS)) return e
    }
    return null
  }

  /**
   * The banner's button that shares least: reject or necessary-only, then close/dismiss.
   * Accept buttons are never auto-clicked; when only an accept button is found, `acceptOnly` is returned so
   * `driver.py` stops for user input instead of accepting cookies silently.
   * Settings and preferences buttons are never chosen: they open more dialogs instead of dismissing one.
   */
  function consentButton(banner) {
    const roots = [banner, banner.shadowRoot].filter(Boolean)
    let best = null
    let bestScore = 0
    let acceptOnly = null
    for (const root of roots) {
      for (const b of root.querySelectorAll(BUTTONS)) {
        const rect = b.getBoundingClientRect()
        if (rect.width <= 0 || rect.height <= 0) continue
        const text = tidy(b.innerText || b.value || b.getAttribute('aria-label') || b.getAttribute('title') || '', 60)
        let score = 0
        if (/settings|preferences|manage|customi[sz]e|options|more info|learn more|details|policy/i.test(text)) score = 0
        else if (/reject|decline|deny|refuse|disagree|necessary|essential|required only|only required/i.test(text)) score = 3
        else if (/^(close|dismiss|no,? thanks|not now|×|✕|x)$/i.test(text)) score = 2
        else if (/accept|agree|allow|^ok$|got it|understand|continue/i.test(text)) {
          acceptOnly ||= { e: b, text }
          continue
        }
        if (score > bestScore) [best, bestScore] = [{ e: b, text }, score]
      }
    }
    return best ? { ...best, acceptOnly: false } : acceptOnly ? { ...acceptOnly, acceptOnly: true } : null
  }

  /** Where to click to dismiss the consent banner, and the button's text; `{}` if there's none. */
  function consent() {
    const banner = consentBanner()
    const button = banner && consentButton(banner)
    if (!button) return {}
    if (button.acceptOnly) return { acceptOnly: true, label: button.text }
    if (!inViewport(button.e.getBoundingClientRect())) button.e.scrollIntoView({ block: 'center', behavior: 'instant' })
    const rect = button.e.getBoundingClientRect()
    return { ...toCdpPoint(rect.x + rect.width / 2, rect.y + rect.height / 2), label: button.text }
  }

  const NOT_TEXT = /^(checkbox|radio|button|submit|reset|image|hidden|file|range|color)$/

  function prepare() {
    const e = cache.nodes.get(id)
    if (!e || !e.isConnected) return { error: 'gone', detail: 'it is no longer on the page' }
    // Clicking some fields focuses another (a search box that expands into a dialog, Google Flights). Typing goes
    // where the click sent the keyboard; `e` is focused only if the click moved it nowhere new.
    const active = document.activeElement
    const takesText =
      active instanceof HTMLTextAreaElement ||
      (active instanceof HTMLInputElement && !active.readOnly && !NOT_TEXT.test(active.type)) ||
      (active instanceof HTMLElement && active.isContentEditable)
    const field = takesText && active !== e && active !== cache.focused ? active : e
    if (field === e) e.focus()
    if (typeof field.select === 'function') field.select()
    else getSelection().selectAllChildren(field)
    return {}
  }

  function select() {
    const e = cache.nodes.get(id)
    if (!e || !e.isConnected) return { error: 'gone', detail: 'it is no longer on the page' }
    const option = cache.nodes.get(Number(value))
    if (!(option instanceof HTMLOptionElement) || option.closest('select') !== e || option.matches(':disabled')) {
      return { error: 'gone', detail: 'that option is no longer offered' }
    }
    option.selected = true
    e.dispatchEvent(new Event('input', { bubbles: true }))
    e.dispatchEvent(new Event('change', { bubbles: true }))
    return {}
  }

  switch (op) {
    case 'snapshot':
      return snapshot()
    case 'locate':
      return locate()
    case 'prepare':
      return prepare()
    case 'select':
      return select()
    case 'text':
      // `id` is how many characters the report keeps, so a page's whole text never crosses the connection
      return {
        url: cleanUrl(),
        title: document.title.slice(0, MAX_TITLE),
        text: (document.body ? document.body.innerText : '').slice(0, id),
      }
    case 'consent':
      return consent()
    case 'scroll':
      window.scrollBy({ top: id * innerHeight * 0.8, behavior: 'instant' })
      return {}
  }
})
