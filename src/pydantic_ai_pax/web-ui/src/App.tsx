import { Activity, memo, useCallback, useEffect, useMemo, useReducer, useRef, useState, type CSSProperties } from 'react'
import { SessionContext, api, connect, interrupt, orchestrator, sessionApi, type Connection, type Socket } from './api'
import type { Attachment } from './attachments'
import { Composer, type ComposerHandle } from './components/Composer'
import { QuestionCard } from './components/QuestionCard'
import { Sidebar, type SidebarHandle } from './components/Sidebar'
import { PermissionsChip } from './components/PermissionsChip'
import { Switches } from './components/Switches'
import { Transcript, type Rewind } from './components/Transcript'
import { TurnMeter } from './components/TurnMeter'
import { basename, compact, errorMessage, tilde } from './format'
import { CommandMenu } from './components/CommandMenu'
import { CommandPalette } from './components/CommandPalette'
import { SettingsWindow, commandSection, linkedSection, type SettingsSection } from './components/SettingsWindow'
import { DialogLayer } from './components/DialogLayer'
import { CHANGES_KEY, ChangesPanel, useChanges } from './components/ChangesPanel'
import { GitChip } from './components/GitChip'
import { MontyPanel } from './components/MontyPanel'
import { OrchestratorPane } from './components/OrchestratorPane'
import { NewSessionDialog } from './components/NewSessionDialog'
import { PanelGlyph, SidePanel, followWindows, following, panelKey } from './components/SidePanel'
import { WorkerView } from './components/WorkerView'
import { DiffIcon, SidebarIcon, TerminalIcon } from './components/icons'
import type { PanelInfo, ServerMessage, Transcript as Saved } from './protocol'
import { MAC, MOD, STEER_KEY } from './platform'
import { isLight, paletteVariables } from './palette'
import {
  finishedCalls,
  initial,
  initialOrchestrator,
  reduce,
  reduceOrchestrator,
  shownChat,
  type Action,
  type Chat,
} from './state'
import { WorkersContext } from './workers'
import { loadDrafts, saveSessionDraft, setSessionDraft, storedDraft, type Drafts } from './drafts'
import { useMediaQuery } from './hooks'

type Theme = 'dark' | 'light'
/** What the main pane shows: the session, or the orchestrator chat. */
type Pane = 'session' | 'orchestrator'

/** The session picked in the sidebar, until it shows; its header paints from the row at once. */
interface Opening {
  id: string
  title: string
  workspace?: string
  /** What the sidebar's row said; unknown for a session picked from elsewhere, so its transcript is asked first. */
  openable?: boolean
}

const NO_ATTACHMENTS: readonly Attachment[] = []

/** A watched session's transcript, talking to its own session; it stays mounted, hidden while another shows. */
const SessionTranscript = memo(function SessionTranscript({
  id,
  chat,
  busy,
  onWorker,
  onError,
}: {
  id: string
  chat: Chat
  busy: boolean
  onWorker: (id: string) => void
  onError: (message: string) => void
}) {
  const session = useMemo(() => sessionApi(id), [id])
  const rewind = useCallback<Rewind>(
    (runId, text) =>
      session.rewind(runId, text).then(
        () => true,
        (error: unknown) => {
          onError(errorMessage(error))
          return false
        },
      ),
    [session, onError],
  )
  const links = useMemo(() => ({ tasks: chat.tasks, parent: null, open: onWorker }), [chat.tasks, onWorker])
  return (
    <SessionContext.Provider value={session}>
      <WorkersContext.Provider value={links}>
        <Transcript entries={chat.entries} running={chat.running} empty={null} rewind={rewind} busy={busy} />
      </WorkersContext.Provider>
    </SessionContext.Provider>
  )
})

/** `count` as it rises, at most once per `ms`, the latest each time; a drop, as when a turn ends, shows at once. */
function useRising(count: number, ms: number): number {
  const [shown, setShown] = useState(count)
  const latest = useRef(count)
  latest.current = count
  if (count < shown) setShown(count)
  const behind = count > shown
  useEffect(() => {
    if (!behind) return
    const timer = window.setTimeout(() => setShown(latest.current), ms)
    return () => window.clearTimeout(timer)
  }, [behind, ms])
  return Math.min(count, shown)
}

function initialTheme(): Theme {
  const saved = localStorage.getItem('pax-theme')
  if (saved === 'dark' || saved === 'light') return saved
  return window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark'
}

export function App() {
  const [state, dispatch] = useReducer(reduce, initial)
  // The live session the main pane shows; only the watched ones' messages come, and the others' dots come from `live`.
  const chat = shownChat(state)
  const shown = state.shown
  const live = state.live
  const chats = state.chats
  const session = useMemo(() => sessionApi(shown), [shown])
  const [orchestration, dispatchOrchestrator] = useReducer(reduceOrchestrator, initialOrchestrator)
  const [pane, setPane] = useState<Pane>(() =>
    localStorage.getItem('pax-pane') === 'orchestrator' ? 'orchestrator' : 'session',
  )
  const [connection, setConnection] = useState<Connection>('connecting')
  const [theme, setTheme] = useState<Theme>(initialTheme)
  // The sidebar is a drawer under the same breakpoint as the layout: closed by default, with a scrim while open.
  const narrow = useMediaQuery('(max-width: 760px)')
  const [sidebar, setSidebar] = useState(!narrow)
  const closeSidebarIfNarrow = useCallback(() => {
    if (narrow) setSidebar(false)
  }, [narrow])
  const wasNarrow = useRef(narrow)
  useEffect(() => {
    if (narrow && !wasNarrow.current) setSidebar(false)
    wasNarrow.current = narrow
  }, [narrow])
  // Monty, the Changes panel, and a plugin's side panel share the right-hand column: opening one closes the others.
  const [changes, setChanges] = useState(() => localStorage.getItem('pax-changes') === 'open')
  const [monty, setMonty] = useState(
    () => localStorage.getItem('pax-monty') === 'open' && !changes && !localStorage.getItem('pax-side-panel'),
  )
  const [preview, setPreview] = useState<Saved | null>(null)
  // The session the user picked, until it shows: Pax makes it live, then its snapshot comes.
  const [opening, setOpening] = useState<Opening | null>(null)
  // The delegated task whose transcript the main pane shows instead of the session's.
  const [worker, setWorker] = useState<string | null>(null)
  const picked = useRef(0)
  const [toast, setToast] = useState<{ text: string; level: 'info' | 'error' } | null>(null)
  // The Settings window's open section, which the address keeps as `#settings/ID`; `null` while it is closed.
  const [settings, setSettings] = useState<SettingsSection | null>(() => linkedSection(location.hash))
  // The plugin the Plugins section opens on, when a side panel asks to set its plugin up.
  const [pluginFocus, setPluginFocus] = useState<string | null>(null)
  const openPlugins = useCallback(() => {
    closeSidebarIfNarrow()
    setPluginFocus(null)
    setSettings('plugins')
  }, [closeSidebarIfNarrow])
  const openSettings = useCallback(() => {
    closeSidebarIfNarrow()
    setSettings((open) => open ?? 'general')
  }, [closeSidebarIfNarrow])
  const closeSettings = useCallback(() => setSettings(null), [])
  // The bare command whose menu shows in the page, such as `/theme`.
  const [commandMenu, setCommandMenu] = useState<string | null>(null)
  const closeCommandMenu = useCallback(() => setCommandMenu(null), [])
  const openMenu = useCallback((command: string) => {
    const section = commandSection(command)
    if (section) setSettings(section)
    else setCommandMenu(command)
  }, [])
  useEffect(() => {
    const linked = settings === null ? '' : `#settings/${settings}`
    if (location.hash !== linked) history.replaceState(null, '', `${location.pathname}${location.search}${linked}`)
  }, [settings])
  useEffect(() => {
    const follow = () => setSettings(linkedSection(location.hash))
    window.addEventListener('hashchange', follow)
    return () => window.removeEventListener('hashchange', follow)
  }, [])
  // Asking where a new session runs, when each session runs in its own directory.
  const [choosing, setChoosing] = useState(false)
  const [panels, setPanels] = useState<PanelInfo[]>([])
  // Which plugin side panel is open, and how wide, as this browser last left them.
  const [sidePanel, setSidePanel] = useState(() => localStorage.getItem('pax-side-panel'))
  const [panelWidth, setPanelWidth] = useState(() => Number(localStorage.getItem('pax-side-panel-width')) || 440)
  // The command palette, with every command the registry offers.
  const [commandPalette, setCommandPalette] = useState(false)
  const closeCommandPalette = useCallback(() => setCommandPalette(false), [])
  // Each session's unsent text draft, by conversation ID, kept across session switches and reloads.
  const [drafts, setDrafts] = useState<Drafts>(loadDrafts)
  const [orchestratorDraft, setOrchestratorDraft] = useState('')
  // A draft's revision while a send of it is pending, so an edit meanwhile keeps the send from restoring or clearing it.
  const draftRevisions = useRef(new Map<string, { revision: number; sends: number }>())
  const draftKey = shown ?? ''
  const draft = drafts.get(draftKey) ?? ''
  const setDraft = useCallback(
    (text: string) => {
      const pending = draftRevisions.current.get(draftKey)
      if (pending) pending.revision += 1
      setDrafts((all) => setSessionDraft(all, draftKey, text))
      if (shown !== null) saveSessionDraft(shown, text)
    },
    [draftKey, shown],
  )
  const sendDraft = useCallback(
    async (submitted: string, enter: () => Promise<void>) => {
      const id = shown
      const key = draftKey
      const pending = draftRevisions.current.get(key) ?? { revision: 0, sends: 0 }
      draftRevisions.current.set(key, pending)
      const revision = ++pending.revision
      pending.sends += 1
      const stored = id === null ? null : storedDraft(id)
      // Clear the composer immediately, but keep `localStorage` until the server accepts the send.
      setDrafts((all) => setSessionDraft(all, key, ''))
      try {
        await enter()
        if (pending.revision === revision && id !== null) saveSessionDraft(id, '')
      } catch (error) {
        if (pending.revision === revision) {
          setDrafts((all) => setSessionDraft(all, key, submitted))
          // Another tab may have changed or cleared the stored draft meanwhile; keep its choice.
          if (id !== null && storedDraft(id) === stored) saveSessionDraft(id, submitted)
        }
        throw error
      } finally {
        if (--pending.sends === 0) draftRevisions.current.delete(key)
      }
    },
    [draftKey, shown],
  )
  // Each session's pasted images, kept as its draft is.
  const [attached, setAttached] = useState<Record<string, readonly Attachment[]>>({})
  const attachments = attached[shown ?? ''] ?? NO_ATTACHMENTS
  const setAttachments = useCallback(
    (update: (current: readonly Attachment[]) => Attachment[]) =>
      setAttached((all) => ({ ...all, [shown ?? '']: update(all[shown ?? ''] ?? NO_ATTACHMENTS) })),
    [shown],
  )
  /** Drop a deleted session's draft and images, saved or not. */
  const forgetSession = useCallback((id: string) => {
    saveSessionDraft(id, '')
    draftRevisions.current.delete(id)
    setDrafts((all) => setSessionDraft(all, id, ''))
    setAttached(({ [id]: _, ...rest }) => rest)
  }, [])
  const composer = useRef<ComposerHandle>(null)
  // A file dropped beside the composer must not open in the tab, losing every session's draft.
  useEffect(() => {
    const guard = (event: DragEvent) => {
      if (event.dataTransfer?.types.includes('Files')) event.preventDefault()
    }
    window.addEventListener('dragover', guard)
    window.addEventListener('drop', guard)
    return () => {
      window.removeEventListener('dragover', guard)
      window.removeEventListener('drop', guard)
    }
  }, [])
  const sidebarRef = useRef<SidebarHandle>(null)
  const socket = useRef<Socket | null>(null)
  // What a new connection watches again, read when it opens.
  const watched = state.watched
  const watching = useRef({ shown, sessions: watched })
  watching.current = { shown, sessions: watched }

  // Batch a burst of streamed messages into one render per frame; hidden tabs get no frames, so a timer.
  useEffect(() => {
    let pending: (ServerMessage | Action)[] = []
    let scheduled = false
    let frame = 0
    let timer = 0
    const flush = () => {
      scheduled = false
      const batch = pending
      pending = []
      for (const message of batch) {
        if (message.type === 'orchestrator') dispatchOrchestrator(message.message)
        else dispatch(message)
      }
    }
    const queue = (message: ServerMessage | Action) => {
      pending.push(message)
      if (scheduled) return
      scheduled = true
      if (document.hidden) timer = window.setTimeout(flush, 50)
      else frame = requestAnimationFrame(flush)
    }
    // A tab hidden while a frame is awaited gets none until it shows again: flush on a timer instead.
    const hidden = () => {
      if (!scheduled || !document.hidden) return
      cancelAnimationFrame(frame)
      window.clearTimeout(timer)
      timer = window.setTimeout(flush, 50)
    }
    document.addEventListener('visibilitychange', hidden)
    // A reconnect watches the shown session again, in order with the messages, so the default session's snapshot
    // that every connection starts with waits aside.
    const rewatch = (id: string) => queue({ type: 'show', id, reconnect: true })
    const opened = connect(queue, setConnection, () => watching.current, rewatch)
    socket.current = opened
    return () => {
      socket.current = null
      opened.close()
      document.removeEventListener('visibilitychange', hidden)
      cancelAnimationFrame(frame)
      window.clearTimeout(timer)
    }
  }, [])

  // Watch the sessions shown last: a newly watched one's snapshot comes, then all their messages, while the others run
  // on unwatched.
  useEffect(() => {
    if (connection === 'open') socket.current?.watch(watched)
  }, [watched, connection])
  // A session that closed before it could show leaves nothing shown: show the default session again.
  const lostSession = shown === null && state.version !== null
  const liveCount = Object.keys(state.live).length
  useEffect(() => {
    if (!lostSession || connection !== 'open' || liveCount === 0) return
    void api.state().then((snapshot) => dispatch({ type: 'fallback', snapshot }), () => undefined)
  }, [lostSession, connection, liveCount])
  // A session that never answers, as one that closed before any `live` listed it, is not waited for forever.
  const awaiting = state.awaiting
  useEffect(() => {
    if (awaiting === null) return
    const timer = window.setTimeout(() => dispatch({ type: 'give_up', id: awaiting }), 15000)
    return () => window.clearTimeout(timer)
  }, [awaiting])

  useEffect(() => localStorage.setItem('pax-monty', monty ? 'open' : 'closed'), [monty])
  useEffect(() => localStorage.setItem('pax-changes', changes ? 'open' : 'closed'), [changes])
  useEffect(() => localStorage.setItem('pax-pane', pane), [pane])

  // A command or the plugins panel may have turned `workspaces` on or off, which the orchestrator needs, or
  // saved another default model, which it runs on.
  const pluginsVersion = state.pluginsVersion
  const settingsVersion = state.settingsVersion
  useEffect(() => {
    if (pluginsVersion === 0 && settingsVersion === 0) return
    void orchestrator
      .state()
      .then((found) => dispatchOrchestrator({ type: 'refreshed', enabled: found.enabled, model: found.model }))
      .catch(() => undefined)
  }, [pluginsVersion, settingsVersion])
  useEffect(() => {
    if (sidePanel) localStorage.setItem('pax-side-panel', sidePanel)
    else localStorage.removeItem('pax-side-panel')
  }, [sidePanel])

  // Panels follow the conversation: ask again on connecting, switching sessions, each turn's start and end, once the
  // session saves a turn (catching a turn that starts and ends in one frame), and every command, which may have
  // changed a plugin; while a turn runs and one is shown, every few seconds too.
  const panelRequest = useRef(0)
  const panelsLoading = useRef(false)
  const loadPanels = useCallback(async (poll = false) => {
    if (poll && panelsLoading.current) return
    // Only the latest answer is shown, however the requests resolve.
    const request = ++panelRequest.current
    panelsLoading.current = true
    try {
      const found = await session.panels()
      if (request === panelRequest.current)
        setPanels((current) => (JSON.stringify(current) === JSON.stringify(found) ? current : found))
    } catch {
      // Keep what is shown; the next turn or command asks again.
    } finally {
      if (request === panelRequest.current) panelsLoading.current = false
    }
  }, [session])
  const shownPanel = panels.find((panel) => panelKey(panel) === sidePanel) ?? null
  const firstPanel = panels[0]
  useEffect(() => {
    if (connection === 'open') void loadPanels()
  }, [connection, chat.session?.id, chat.running, state.pluginsVersion, state.sessionsVersion, loadPanels])
  const panelShown = shownPanel !== null
  useEffect(() => {
    if (!chat.running || panels.length === 0) return
    const timer = window.setInterval(() => {
      if (panelShown || following()) void loadPanels(true)
    }, 3000)
    return () => window.clearInterval(timer)
  }, [chat.running, panels.length, panelShown, loadPanels])
  useEffect(() => followWindows(panels), [panels])
  // With no key, the shortcut: close the open panel, or open the first.
  const shownKey = shownPanel ? panelKey(shownPanel) : null
  const togglePanel = useCallback(
    (key?: string) => {
      const next =
        key !== undefined ? (shownKey === key ? null : key) : shownKey || !firstPanel ? null : panelKey(firstPanel)
      setSidePanel(next)
      if (next) {
        setChanges(false)
        setMonty(false)
      }
    },
    [shownKey, firstPanel],
  )
  const toggleChanges = useCallback(() => {
    setChanges((open) => !open)
    setSidePanel(null)
    setMonty(false)
  }, [])
  const toggleMonty = useCallback(() => {
    setMonty((open) => !open)
    setChanges(false)
    setSidePanel(null)
  }, [])
  // The files may have changed when a turn ends, so the count, the panel, and the git chip ask again then. While one
  // runs, each asks again as its tool calls finish, at most once a second.
  const changesActive = connection === 'open' && !chat.running
  const finished = useMemo(
    () => (chat.running ? finishedCalls(chat.entries.slice(chat.turnFrom)) : 0),
    [chat.running, chat.entries, chat.turnFrom],
  )
  const edits = useRising(finished, 1000)
  // The page hears a turn end before the session keeps its messages, so the count asks again once it saves them.
  const sessionChanges = useChanges(
    session,
    'session',
    shown ?? '',
    changesActive,
    false,
    state.savedVersion,
    edits,
  ).changes
  const changed = (sessionChanges?.files.length ?? 0) + (sessionChanges?.omitted ?? 0)

  // A `/theme` palette paints the page as it paints the terminal; `default` keeps Pydantic's colours in the chosen mode.
  const palette = state.theme?.palette ?? null
  const painted = useRef<string[]>([])
  useEffect(() => {
    const root = document.documentElement
    localStorage.setItem('pax-theme', theme)
    for (const name of painted.current) root.style.removeProperty(name)
    const variables = palette ? paletteVariables(palette) : {}
    for (const [name, value] of Object.entries(variables)) root.style.setProperty(name, value)
    painted.current = Object.keys(variables)
    root.dataset.theme = palette ? (isLight(palette) ? 'light' : 'dark') : theme
    // The browser's own bar follows the page.
    const bar = palette ? palette.bg : theme === 'dark' ? '#1d0214' : '#fdfcf6'
    document.querySelector('meta[name="theme-color"]')?.setAttribute('content', bar)
  }, [theme, palette])

  const shownTitle = opening?.title ?? chat.session?.title
  useEffect(() => {
    if (pane === 'orchestrator') document.title = 'Orchestrator · Pax'
    else document.title = shownTitle ? `${shownTitle} · Pax` : 'Pax'
  }, [shownTitle, pane])

  // The picked session showing ends the wait for it; `show` already closed any preview and worker.
  const sessionId = chat.session?.id
  useEffect(() => {
    setOpening((current) => (current?.id === sessionId ? null : current))
  }, [sessionId])

  // So does focus: the picked session showing puts the cursor in its composer, unless the reader has moved it off what
  // the pick left focused (the row clicked, or the page itself) while the session loaded.
  const focusing = useRef<{ id: string; from: Element | null } | null>(null)
  useEffect(() => {
    const pick = focusing.current
    if (!pick || pick.id !== sessionId) return
    focusing.current = null
    const active = document.activeElement
    if (!active || active === document.body || active === pick.from || !active.isConnected) composer.current?.focus()
  }, [sessionId])

  // The session may not show at all (it closed meanwhile), so stop waiting eventually.
  useEffect(() => {
    if (!opening) return
    const timer = window.setTimeout(() => setOpening(null), 15000)
    return () => window.clearTimeout(timer)
  }, [opening])

  // A Pax that does not come back from `/update`'s restart, such as one whose port was taken, leaves the page waiting.
  const restarting = state.update !== null && (state.update.restarting || connection !== 'open')
  const [lost, setLost] = useState(false)
  useEffect(() => {
    setLost(false)
    if (!restarting) return
    const timer = window.setTimeout(() => setLost(true), 60000)
    return () => window.clearTimeout(timer)
  }, [restarting])
  // Over the session, or over Settings when it is open, as it is after About's Update… starts the install.
  const updating = state.update && (
    <div className="opening-overlay" role="status">
      {!lost && <span className="spinner" />}
      {lost ? (
        <span>Pax did not come back at this address. Check the terminal it runs in.</span>
      ) : restarting ? (
        <span>Restarting Pax…</span>
      ) : (
        <span>
          Updating Pax to <span className="opening-title">{state.update.target}</span>…
          {state.update.line && <span className="update-line mono">{state.update.line}</span>}
        </span>
      )}
    </div>
  )

  const showToast = useCallback((text: string, level: 'info' | 'error') => {
    const shown = { text, level }
    setToast(shown)
    window.setTimeout(() => setToast((current) => (current === shown ? null : current)), level === 'error' ? 5000 : 3000)
  }, [])
  const showError = useCallback((message: string) => showToast(message, 'error'), [showToast])
  const showNotice = useCallback((message: string) => showToast(message, 'info'), [showToast])

  // Show a live session, by conversation ID; the effect above watches it, and its snapshot replaces what shows.
  const show = useCallback(
    (id: string) => {
      closeSidebarIfNarrow()
      // A session picked earlier and still opening loses to this one.
      picked.current++
      if (focusing.current?.id !== id) focusing.current = null
      // Its own spinner stays until it shows; one for a session picked before goes.
      setOpening((current) => (current?.id === id ? current : null))
      setPane('session')
      setWorker(null)
      setPreview(null)
      dispatch({ type: 'show', id, reconnect: false })
    },
    [closeSidebarIfNarrow],
  )

  // The session shown when a new one was asked for. With `/web` from a terminal, `new` answers that session's ID while
  // it switches to the new conversation, whose snapshot follows by itself.
  const newFrom = useRef<string | null>(null)
  const showNew = useCallback(
    (id: string) => {
      if (id !== newFrom.current) show(id)
      else {
        // The shown session itself switches, so `show` does not run to close what covers it, nor end an earlier pick.
        picked.current++
        setOpening(null)
        setWorker(null)
        setPreview(null)
      }
    },
    [show],
  )

  // Bare commands whose terminal pickers have a place in this page already: the sidebar, or the palette.
  const focusSessions = useCallback(() => {
    setSidebar(true)
    window.setTimeout(() => sidebarRef.current?.focusSearch())
  }, [])
  const toggleAttention = useCallback(() => {
    setSidebar(true)
    window.setTimeout(() => sidebarRef.current?.toggleAttention())
  }, [])
  const focusWorkers = useCallback(() => {
    setSidebar(true)
    window.setTimeout(() => sidebarRef.current?.focusWorkers() || showNotice('This session has no delegated tasks yet.'))
  }, [showNotice])
  const local = useMemo(
    () => ({ '/plugins': openPlugins, '/help': () => setCommandPalette(true), '/tasks': focusWorkers, '/resume': focusSessions }),
    [openPlugins, focusWorkers, focusSessions],
  )
  /** A bare command picked in the palette, run as the composer runs it. */
  const runCommand = useCallback(
    async (name: string) => {
      const text = `/${name}`
      const handle = Object.hasOwn(local, text) ? local[text as keyof typeof local] : undefined
      if (handle) return handle()
      try {
        const entered = await session.send(text)
        if (entered.menu !== null) openMenu(entered.menu)
      } catch (error) {
        showError(errorMessage(error))
      }
    },
    [local, session, openMenu, showError],
  )
  const followsWorkspace = state.followsWorkspace
  const newSession = useCallback(() => {
    closeSidebarIfNarrow()
    setPane('session')
    newFrom.current = shown
    if (followsWorkspace) {
      setChoosing(true)
      return
    }
    // A session picked before still opening loses to the new one, which loses to one picked after.
    const request = ++picked.current
    setOpening(null)
    void api
      .newSession()
      .then(({ id }) => {
        if (request === picked.current) showNew(id)
      })
      .catch((error: unknown) => showError(errorMessage(error)))
  }, [followsWorkspace, shown, showNew, showError, closeSidebarIfNarrow])

  // Closing the preview also drops a transcript still on its way, so it cannot reopen it.
  const closePreview = useCallback(() => {
    picked.current++
    setPreview(null)
    setOpening(null)
  }, [])

  // A session another Pax runs only shows here; continuing it, in a fork of it, is the reader's choice.
  const continueInFork = useCallback(
    (saved: Saved) => {
      const request = ++picked.current
      api
        .open(saved.id)
        .then(({ id }) => {
          if (request !== picked.current) return
          if (id !== shown) show(id)
          else setPreview(null)
        })
        .catch((error: unknown) => {
          if (request === picked.current) showError(errorMessage(error))
        })
    },
    [shown, show, showError],
  )

  const view = useCallback(
    async (session: Opening) => {
      closeSidebarIfNarrow()
      // Only the last session clicked is shown, however the requests for earlier ones resolve.
      const request = ++picked.current
      setPane('session')
      setWorker(null)
      if (session.id === shown) {
        setPreview(null)
        setOpening(null)
        return
      }
      focusing.current = { id: session.id, from: document.activeElement }
      // A watched session's chat is current: it shows at once, and opening it only makes it the default again.
      if (session.id in chats && session.id in live) {
        show(session.id)
        const shownRequest = picked.current
        api.open(session.id).catch((error: unknown) => {
          if (shownRequest === picked.current) showError(errorMessage(error))
        })
        return
      }
      setOpening(session)
      /** Show the saved session read-only when Pax can only show it, as when its directory is gone; whether it did. */
      const readOnly = async () => {
        const saved = await api.transcript(session.id)
        if (request !== picked.current || saved.openable) return false
        focusing.current = null
        setPreview(saved)
        setOpening(null)
        return true
      }
      // A saved session opens live, whatever the others run; a live one, or one its sidebar row says opens, at once.
      const saved = !(session.id in live)
      const trusted = saved && session.openable === true
      try {
        if (saved && !trusted && (await readOnly())) return
        if (request !== picked.current) return
        const { id } = await api.open(session.id)
        if (request !== picked.current) return
        if (id !== shown) show(id)
        else {
          // The answer is the shown session: a busy session's fork shown already, which nothing follows, or, with
          // `/web` from a terminal, the shown session switching to it, whose snapshot follows and takes the focus.
          // Either way the wait ends here, as `showNew`'s does.
          setPreview(null)
          setOpening(null)
        }
      } catch (error) {
        if (request !== picked.current) return
        // The row may be out of date, as when the session's directory went since the sidebar listed it.
        if (trusted && (await readOnly().catch(() => false))) return
        if (request !== picked.current) return
        focusing.current = null
        setOpening(null)
        showError(errorMessage(error))
      }
    },
    [shown, chats, live, show, showError, closeSidebarIfNarrow],
  )

  const openWorker = useCallback(
    (id: string) => {
      closeSidebarIfNarrow()
      setPreview(null)
      setWorker(id)
    },
    [closeSidebarIfNarrow],
  )
  const workerTask = worker === null ? null : (chat.tasks.find((task) => task.id === worker) ?? null)
  const links = useMemo(() => ({ tasks: chat.tasks, parent: null, open: openWorker }), [chat.tasks, openWorker])

  // Esc stops the turn of what the main pane shows: the orchestrator's, or the shown session's alone.
  const orchestrating = pane === 'orchestrator'
  const running = orchestrating ? orchestration.chat.running : chat.running
  const stop = orchestrating ? orchestrator.interrupt : session.interrupt
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const mod = MAC ? event.metaKey : event.ctrlKey
      if (mod && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        focusSessions()
      } else if (mod && event.shiftKey && event.key.toLowerCase() === 'p') {
        event.preventDefault()
        setCommandPalette((open) => !open)
      } else if (mod && event.shiftKey && event.key.toLowerCase() === 'o') {
        event.preventDefault()
        newSession()
      } else if (mod && event.key === 'j') {
        event.preventDefault()
        toggleMonty()
      } else if (mod && event.shiftKey && event.key.toLowerCase() === 'l') {
        event.preventDefault()
        togglePanel()
      } else if (mod && event.shiftKey && event.key.toUpperCase() === CHANGES_KEY) {
        event.preventDefault()
        toggleChanges()
      } else if (mod && event.key === ',') {
        event.preventDefault()
        openSettings()
      } else if (mod && event.altKey && event.code === 'KeyU') {
        event.preventDefault()
        toggleAttention()
      } else if (mod && event.key === 'b') {
        event.preventDefault()
        setSidebar((open) => !open)
      } else if (
        event.key === 'Escape' &&
        narrow &&
        sidebar &&
        !event.defaultPrevented &&
        !event.isComposing
      ) {
        // On a narrow viewport the open sidebar is a drawer: Esc closes it before the page can interrupt a turn.
        event.preventDefault()
        setSidebar(false)
      } else if (
        event.key === 'Escape' &&
        running &&
        (orchestrating || (!workerTask && !preview)) &&
        !event.defaultPrevented &&
        !event.isComposing
      ) {
        // Esc in the composer or on the page interrupts, as in the terminal; other fields keep it for themselves.
        const target = event.target as HTMLElement
        const field = target.closest('input, textarea, select')
        if (!field || field.closest('.composer')) void interrupt(showError, stop)
      } else if (event.key === '/' && document.activeElement === document.body) {
        event.preventDefault()
        composer.current?.focus()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [running, stop, orchestrating, workerTask, preview, showError, togglePanel, toggleChanges, toggleMonty, openSettings, newSession, focusSessions, toggleAttention, narrow, sidebar])

  const status = chat.status
  // A session still opening is named from its sidebar row, never as a new session while its snapshot comes.
  const title = workerTask
    ? `${workerTask.agent}: ${workerTask.prompt.split('\n')[0]}`
    : opening
      ? opening.title
      : preview
        ? preview.title
        : (chat.session?.title ?? 'New session')
  const workspace = opening ? (opening.workspace ?? '') : preview ? preview.workspace : (chat.session?.workspace ?? '')
  const entries = preview ? preview.items : chat.entries
  const prompts = useMemo(() => entries.flatMap((entry) => (entry.kind === 'user' ? [entry.text] : [])), [entries])
  const project = basename(chat.session?.workspace ?? '')
  const fresh = !preview && !workerTask && entries.length === 0 && chat.session !== null
  // The watched session whose kept transcript shows; `null` while the main pane shows anything else.
  const kept = !orchestrating && !workerTask && !fresh && !preview && shown !== null && shown in chats ? shown : null
  const composerElement = (
    <Composer
      ref={composer}
      running={chat.running}
      meter={<TurnMeter status={status} startedAt={chat.turnStartedAt} />}
      controls={
        <>
          <PermissionsChip status={status} onError={showError} />
          <Switches status={status} running={chat.running} onError={showError} />
        </>
      }
      model={status?.model ?? '…'}
      disabled={connection !== 'open'}
      placeholder={chat.running ? `Queue a follow-up, or steer with ${STEER_KEY}…` : fresh ? 'Describe a task or ask a question' : 'Ask for follow-up changes'}
      local={local}
      onMenu={openMenu}
      draft={draft}
      onDraft={setDraft}
      onSend={sendDraft}
      queue={chat.queue}
      history={prompts}
      attachments={attachments}
      onAttachments={setAttachments}
      onError={showError}
    />
  )

  const page = (
    <div
      className={`app ${sidebar ? '' : 'no-sidebar'} ${monty && !orchestrating ? 'with-monty' : ''} ${(shownPanel || changes) && !orchestrating ? 'with-side-panel' : ''}`}
      style={{ '--side-panel-width': `min(${panelWidth}px, 70vw)` } as CSSProperties}
    >
      {sidebar && narrow && (
        <div className="sidebar-scrim" aria-hidden="true" onClick={() => setSidebar(false)} />
      )}
      {sidebar && (
        <Sidebar
          ref={sidebarRef}
          version={state.sessionsVersion}
          shown={shown}
          live={live}
          viewing={preview?.id ?? null}
          opening={opening?.id ?? null}
          theme={theme}
          connected={connection === 'open'}
          onTheme={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
          themeInfo={state.theme}
          onPickTheme={(name) =>
            void session
              .send(`/theme ${name}`)
              .catch((error: unknown) => showError(errorMessage(error)))
          }
          onView={(entry) => void view(entry)}
          onNew={newSession}
          orchestrating={orchestrating}
          orchestratorRunning={orchestration.chat.running}
          onOrchestrator={() => {
            closeSidebarIfNarrow()
            setPane('orchestrator')
            setPreview(null)
          }}
          onCollapse={() => setSidebar(false)}
          onPlugins={openPlugins}
          onSettings={openSettings}
          onError={showError}
          onDeleted={forgetSession}
          tasks={chat.tasks}
          worker={workerTask?.id ?? null}
          onWorker={openWorker}
        />
      )}
      <main className="main">
        {orchestrating ? (
          <OrchestratorPane
            view={orchestration}
            model={orchestration.model ?? 'no model'}
            connected={connection === 'open'}
            onShowSidebar={sidebar ? null : () => setSidebar(true)}
            onOpenSession={show}
            onError={showError}
            draft={orchestratorDraft}
            onDraft={setOrchestratorDraft}
          />
        ) : (
          <>
            <header className="topbar">
              {!sidebar && (
                <button className="icon-button" onClick={() => setSidebar(true)} title={`Show sidebar (${MOD}B)`}>
                  <SidebarIcon size={16} />
                </button>
              )}
              <div className="topbar-title">
                <span className="title">{title}</span>
                <span className="workspace" title={workspace}>
                  {tilde(workspace)}
                </span>
              </div>
              {status && !preview && !workerTask && (
                <div className="topbar-status">
                  <span className={`activity ${chat.running ? 'busy' : ''}`}>{chat.running ? status.activity : 'ready'}</span>
                  <span className="context" title="Context used / window">
                    {compact(status.context_tokens)} / {compact(status.context_window)}
                  </span>
                  {status.cost && (
                    <span className="cost">
                      {status.cost_is_lower_bound && '>='}${Number(status.cost).toFixed(2)}
                    </span>
                  )}
                </div>
              )}
              {chat.session && !preview && !workerTask && (
                <GitChip
                  // One per session, so an action still running for the last one cannot show over this one.
                  key={chat.session.id}
                  session={chat.session.id}
                  // While a turn runs, each finished tool call may have edited files; each item after may be a `/commit`'s.
                  refresh={chat.running ? -1 - edits : entries.length}
                  onNotice={showNotice}
                />
              )}
              {panels.map((panel) => {
                const key = panelKey(panel)
                const active = shownKey === key
                return (
                  <button
                    key={key}
                    className={`icon-button monty-toggle ${active ? 'active' : ''}`}
                    onClick={() => togglePanel(key)}
                    title={`${active ? 'Hide' : 'Show'} ${panel.title}${panel === firstPanel ? ` (${MOD}⇧L)` : ''}`}
                    aria-pressed={active}
                  >
                    <PanelGlyph panel={panel} size={16} />
                  </button>
                )
              })}
              <button
                className={`icon-button monty-toggle changes-toggle ${changes ? 'active' : ''}`}
                onClick={toggleChanges}
                title={`${changes ? 'Hide' : 'Show'} the changes: ${changed} ${changed === 1 ? 'file' : 'files'} changed this session (${MOD}⇧${CHANGES_KEY})`}
                aria-label={`Changes: ${changed} ${changed === 1 ? 'file' : 'files'} changed`}
                aria-pressed={changes}
              >
                <DiffIcon size={16} />
                {changed > 0 && <span className="changes-count">{changed}</span>}
              </button>
              <button
                className={`icon-button monty-toggle ${monty ? 'active' : ''}`}
                onClick={toggleMonty}
                title={`${monty ? 'Hide' : 'Show'} Monty, the run_code sandbox (${MOD}J)`}
                aria-pressed={monty}
              >
                <TerminalIcon size={16} />
              </button>
            </header>
            {preview && (
              <div className="preview-banner">
                <span>
                  {preview.owner_pid !== null
                    ? `Running in another Pax (pid ${preview.owner_pid}). You can read it here.`
                    : preview.missing
                      ? `Saved in ${preview.workspace}, which no longer exists. You can read it here.`
                      : `Saved in ${preview.workspace}. Start Pax there to continue it.`}
                </span>
                {preview.owner_pid !== null && (
                  <button className="ghost small" onClick={() => continueInFork(preview)}>
                    Fork to continue here
                  </button>
                )}
                <button className="ghost small" onClick={closePreview}>
                  Back to current
                </button>
              </div>
            )}
            {workerTask ? (
              <WorkerView
                task={workerTask}
                tasks={chat.tasks}
                live={chat.taskItems[workerTask.id]}
                onOpen={openWorker}
                onBack={() => setWorker(null)}
                onError={showError}
              />
            ) : fresh ? (
              <div className="hero">
                <h1>
                  What should we build{project ? ' in ' : ''}
                  {project && <span className="hero-project">{project}</span>}?
                </h1>
                {chat.questions.map((request) => (
                  <QuestionCard key={request.id} request={request} onError={showError} />
                ))}
                {composerElement}
                <p className="hero-hint">
                  Type <kbd>/</kbd> for commands, or <kbd>{MOD}⇧P</kbd> to browse them. Your other sessions keep
                  running while you work here.
                </p>
              </div>
            ) : (
              (preview || kept === null) && (
                <WorkersContext.Provider value={links}>
                  <Transcript
                    key={preview?.id ?? chat.session?.id}
                    entries={entries}
                    running={!preview && chat.running}
                    empty={preview ? <div className="empty">This session has no messages yet.</div> : null}
                  />
                </WorkersContext.Provider>
              )
            )}
          </>
        )}
        {Object.keys(chats)
          .sort()
          .map((id) => (
            <Activity key={id} mode={id === kept ? 'visible' : 'hidden'}>
              <SessionTranscript
                id={id}
                chat={chats[id] as Chat}
                busy={live[id]?.busy ?? false}
                onWorker={openWorker}
                onError={showError}
              />
            </Activity>
          ))}
        {!orchestrating && !workerTask && !fresh && (
          <footer className="bottom">
            {!preview &&
              chat.questions.map((request) => <QuestionCard key={request.id} request={request} onError={showError} />)}
            {!preview && composerElement}
          </footer>
        )}
        {opening && (
          <div className="opening-overlay" role="status">
            <span className="spinner" />
            <span>
              Opening <span className="opening-title">{opening.title}</span>…
            </span>
          </div>
        )}
        {!settings && updating}
        {connection === 'expired' && (
          <div className="toast expired" role="alert">
            This page belongs to an earlier Pax. Open the new address it printed.
          </div>
        )}
        {toast && (
          <button
            className={`toast ${toast.level}`}
            role={toast.level === 'error' ? 'alert' : 'status'}
            onClick={() => setToast(null)}
            title="Dismiss"
          >
            {toast.text}
          </button>
        )}
      </main>
      {settings && (
        <SettingsWindow
          section={settings}
          onSection={setSettings}
          onClose={closeSettings}
          running={chat.running}
          pluginsVersion={state.pluginsVersion}
          settingsVersion={state.settingsVersion}
          pluginFocus={pluginFocus}
          updated={state.updated}
          onError={showError}
          onNotice={showNotice}
          overlay={updating}
        />
      )}
      {commandMenu && (
        <CommandMenu
          command={commandMenu}
          version={state.settingsVersion}
          onClose={closeCommandMenu}
          onError={showError}
          onNotice={showNotice}
        />
      )}
      {monty && !orchestrating && (
        <MontyPanel
          entries={entries}
          status={status}
          running={chat.running}
          onClose={() => setMonty(false)}
          onError={showError}
        />
      )}
      {changes && !orchestrating && (
        <ChangesPanel
          session={session}
          owner={shown ?? ''}
          active={changesActive}
          connected={connection === 'open'}
          saved={state.savedVersion}
          edits={edits}
          onClose={() => setChanges(false)}
        />
      )}
      {shownPanel && !changes && !orchestrating && (
        <SidePanel
          panel={shownPanel}
          width={panelWidth}
          onResize={(width, done) => {
            setPanelWidth(width)
            if (done) localStorage.setItem('pax-side-panel-width', String(width))
          }}
          onClose={() => setSidePanel(null)}
          onSettings={(plugin) => {
            setPluginFocus(plugin)
            setSettings('plugins')
          }}
          onError={showError}
        />
      )}
      {choosing && chat.session && (
        <NewSessionDialog current={chat.session.workspace} onOpened={showNew} onClose={() => setChoosing(false)} />
      )}
      {commandPalette && (
        <CommandPalette
          onRun={(name) => void runCommand(name)}
          onInsert={(text) => {
            setPane('session')
            setWorker(null)
            closePreview()
            composer.current?.clearRecall()
            setDraft(text)
            window.setTimeout(() => composer.current?.focus())
          }}
          onClose={closeCommandPalette}
          onError={showError}
        />
      )}
      <DialogLayer dialogs={state.dialogs} onError={showError} />
    </div>
  )
  // The composer, its questions, and Monty talk to the shown session.
  return <SessionContext.Provider value={session}>{page}</SessionContext.Provider>
}
