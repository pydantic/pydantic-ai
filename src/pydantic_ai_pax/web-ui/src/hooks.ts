import { useCallback, useContext, useEffect, useRef, useState } from 'react'
import { SessionContext, type MenuTarget, type SessionApi } from './api'
import { errorMessage } from './format'
import type { MenuEdited, MenuInfo } from './protocol'

/** `value` as of the last render, for a listener registered once, so a re-render during a key press cannot drop it. */
function useLatest<T>(value: T) {
  const latest = useRef(value)
  latest.current = value
  return latest
}

/** Whether the page matches `query`, kept up to date as the viewport changes. */
export function useMediaQuery(query: string): boolean {
  const [matches, setMatches] = useState(() => window.matchMedia(query).matches)
  useEffect(() => {
    const media = window.matchMedia(query)
    setMatches(media.matches)
    const change = (event: MediaQueryListEvent) => setMatches(event.matches)
    media.addEventListener('change', change)
    return () => media.removeEventListener('change', change)
  }, [query])
  return matches
}

/** Esc calls `onEscape`, in the capture phase, before the page's own Esc handler can interrupt a turn.
 *
 * `alone` keeps Esc from every later handler; `underDialogs` leaves it to an open dialog; `underFields` leaves it to a
 * field, which undoes its edit first. */
export function useEscape(
  onEscape: () => void,
  { alone = false, underDialogs = false, underFields = false }: { alone?: boolean; underDialogs?: boolean; underFields?: boolean } = {},
) {
  const latest = useLatest(onEscape)
  useEffect(() => {
    const escape = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return
      if (underDialogs && document.querySelector('.dialog-overlay')) return
      if (underFields && (event.target as HTMLElement).closest('input, textarea, select')) return
      event.preventDefault()
      if (alone) event.stopImmediatePropagation()
      latest.current()
    }
    window.addEventListener('keydown', escape, true)
    return () => window.removeEventListener('keydown', escape, true)
  }, [latest, alone, underDialogs, underFields])
}

/** While `open` is set, Esc or a press outside the elements matching `inside` calls `onDismiss`, as a popup menu closes. */
export function useDismiss(open: unknown, inside: string, onDismiss: () => void) {
  const latest = useLatest(onDismiss)
  useEffect(() => {
    if (!open) return
    const dismiss = (event: Event) => {
      if (event instanceof KeyboardEvent && event.key !== 'Escape') return
      if (event instanceof MouseEvent && (event.target as HTMLElement).closest(inside)) return
      event.preventDefault()
      latest.current()
    }
    // Capture phase, so Esc closes the menu before the page's own Esc handler can interrupt a turn.
    window.addEventListener('keydown', dismiss, true)
    window.addEventListener('mousedown', dismiss)
    return () => {
      window.removeEventListener('keydown', dismiss, true)
      window.removeEventListener('mousedown', dismiss)
    }
  }, [latest, open, inside])
}

/** The key of the row that saved last, for 1.6 s after `flash(key)`. */
export function useSavedFlash(): [string | null, (key: string) => void] {
  const [saved, setSaved] = useState<string | null>(null)
  const flash = useCallback((key: string) => {
    setSaved(key)
    window.setTimeout(() => setSaved((current) => (current === key ? null : current)), 1600)
  }, [])
  return [saved, flash]
}

/** A filterable list's keys: ArrowDown and ArrowUp move the cursor, wrapping, and Enter picks the item under it.
 *
 * `list` holds the options; the selected one scrolls into view as the cursor moves, and with `followItems`, as the
 * items change too. */
export function useListNavigation<T>(
  items: readonly T[],
  onPick: (item: T) => void,
  { initial = 0, followItems = false }: { initial?: number; followItems?: boolean } = {},
) {
  const [cursor, setCursor] = useState(initial)
  const list = useRef<HTMLDivElement>(null)

  useEffect(() => {
    list.current?.querySelector<HTMLElement>('[aria-selected="true"]')?.scrollIntoView({ block: 'nearest' })
  }, [cursor, followItems && items])

  const keys = (event: React.KeyboardEvent) => {
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault()
      const step = event.key === 'ArrowDown' ? 1 : -1
      setCursor((current) => (items.length ? (current + step + items.length) % items.length : 0))
    } else if (event.key === 'Enter') {
      event.preventDefault()
      const item = items[cursor]
      if (item !== undefined) onPick(item)
    }
  }
  return { cursor, setCursor, list, keys }
}

/** A declared menu of the shown session, read by `load`, which drops answers a later read or edit overtook.
 *
 * `apply` shows an edit's menu, unless the session it was made in is no longer shown. */
export function useMenu(target: MenuTarget, onError: (message: string) => void, onLoad?: (menu: MenuInfo) => void) {
  const [menu, setMenu] = useState<MenuInfo | null>(null)
  // Why the menu could not load: a menu that never loads must not say it is loading.
  const [failed, setFailed] = useState<string | null>(null)
  const request = useRef(0)
  const loaded = useLatest(onLoad)
  // A command's menu acts on the shown session, so `/model` picks its model, not another session's.
  const session = useContext(SessionContext)
  const shown = useLatest(session)
  const path = target.path?.join('\u0000')

  const load = useCallback(async () => {
    const id = ++request.current
    try {
      const found = await session.menu(target)
      if (id !== request.current) return
      setMenu(found)
      setFailed(null)
      loaded.current?.(found)
    } catch (error) {
      if (id !== request.current) return
      setFailed(errorMessage(error))
      onError(errorMessage(error))
    }
    // A fresh target each render names the same menu.
  }, [session, target.kind, target.name, path, onError])

  const apply = useCallback(
    (result: MenuEdited, owner: SessionApi) => {
      if (owner !== shown.current) return
      ++request.current
      setMenu(result.menu)
    },
    [shown],
  )
  return { session, menu, failed, load, apply }
}
