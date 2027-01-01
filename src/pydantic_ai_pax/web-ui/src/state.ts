import { reloadedFor, reloadedFrom } from './api'
import type {
  Dialog,
  ForkEntry,
  Item,
  ItemMessage,
  LiveEntry,
  OrchestratorEvent,
  QueuedItem,
  Questions,
  ServerMessage,
  SessionInfo,
  SessionMessage,
  StatusInfo,
  TaskEntry,
  ThemeInfo,
  TurnSummary,
  UpdateInfo,
  UsageReport,
} from './protocol'

export interface NoticeEntry {
  id: string
  kind: 'notice'
  text: string
  level: 'info' | 'error'
  command: string | null
  /** For `/usage` and `/cost`: the figures their text reports, shown as a card. */
  usage: UsageReport | null
  /** For `/forks`: the rows of its table, shown as a card. */
  forks: ForkEntry[] | null
  /** A background `/fork` that ended; `text` is its answer, why it failed, or empty when it was cancelled. */
  fork: ForkEntry | null
}

export type Entry = Item | NoticeEntry | TurnSummary

/** One conversation as the page shows it: a live session's, or the orchestrator's. */
export interface Chat {
  session: SessionInfo | null
  entries: Entry[]
  running: boolean
  status: StatusInfo | null
  questions: Questions[]
  /** When the running turn started, by this page's clock. */
  turnStartedAt: number | null
  /** Where the running turn's entries start; from a snapshot, which may come during a turn, the first. */
  turnFrom: number
  /** The conversation's delegated tasks, each parent before its children. */
  tasks: TaskEntry[]
  /** What each running task has done so far, by task ID; a finished task's saved history is fetched instead. */
  taskItems: Record<string, Entry[]>
  /** The input waiting for the running turn or command, oldest first, as the session's prompt holds it. */
  queue: QueuedItem[]
}

const initialChat: Chat = {
  session: null,
  entries: [],
  running: false,
  status: null,
  questions: [],
  turnStartedAt: null,
  turnFrom: 0,
  tasks: [],
  taskItems: {},
  queue: [],
}

export type Snapshot = Extract<ServerMessage, { type: 'snapshot' }>

/** How many sessions the page keeps watching, the shown one included, so switching back to one shows it at once. */
const KEPT = 5

/** Watch `id` first, before the sessions watched already; the least recently shown beyond `KEPT` are dropped. */
function watchFirst(watched: string[], id: string): string[] {
  return [id, ...watched.filter((other) => other !== id)].slice(0, KEPT)
}

/** Only the chats of the watched sessions, as no other would stay current. */
function keptChats(chats: Record<string, Chat>, watched: string[]): Record<string, Chat> {
  return Object.fromEntries(watched.flatMap((id) => (id in chats ? [[id, chats[id] as Chat]] : [])))
}

export interface State {
  /** The live session the main pane shows, by conversation ID; `null` until the first snapshot. */
  shown: string | null
  /** The session the page last asked to watch, until its snapshot comes. */
  awaiting: string | null
  /**
   * Whether a `live` listed `awaiting`, or a reconnect asked for it, so a `live` without it means it closed; one sent
   * before it opened may still arrive after the page asked.
   */
  confirmed: boolean
  /** What showed before `awaiting`, shown again if the awaited session turns out not to be live. */
  previous: string | null
  /**
   * Another session's snapshot that came while waiting: on reconnecting, the default session's, shown if the awaited
   * one is gone.
   */
  stray: Snapshot | null
  /**
   * The sessions the page watches, most recently shown first, at most `KEPT`: the server keeps sending each one's
   * messages, so its chat stays current and showing it again needs no new snapshot. One that closed stays until it
   * is dropped, as the session switching conversation may list its new one in `live` before sending its snapshot.
   */
  watched: string[]
  /** The watched sessions' chats, by conversation ID; one that was just shown has none until its snapshot comes. */
  chats: Record<string, Chat>
  /** The sessions live in this Pax, by conversation ID, with what each is doing. */
  live: Record<string, LiveEntry>
  /** What open settings menus ask, oldest first; they belong to the page, not to one session. */
  dialogs: Dialog[]
  sessionsVersion: number
  /** Bumped once a session in the shown session's workspace, the shown one included, has saved a turn, which may have
   * changed its files, so its changes are asked for again. */
  savedVersion: number
  /** Bumped after every command, which may have changed a plugin; an open plugins panel lists them again. */
  pluginsVersion: number
  /** Bumped after every command, or edit of a command's menu, which may have changed Pax's settings. */
  settingsVersion: number
  theme: ThemeInfo | null
  /** Whether each session runs in its own directory, so a new one asks where. */
  followsWorkspace: boolean
  /** The Pax this page talks to, by version; `null` until it connects. */
  version: string | null
  /** `/update` installing a newer Pax, until the install ends or the new build is back. */
  update: UpdateInfo | null
  /** The versions the last `/update` this page followed went from and to, once the new build is back. */
  updated: { from: string; to: string } | null
}

export const initial: State = {
  shown: null,
  awaiting: null,
  confirmed: false,
  previous: null,
  stray: null,
  watched: [],
  chats: {},
  live: {},
  dialogs: [],
  sessionsVersion: 0,
  savedVersion: 0,
  pluginsVersion: 0,
  settingsVersion: 0,
  theme: null,
  followsWorkspace: false,
  version: null,
  update: null,
  updated: null,
}

/**
 * What the page does itself: show a session, after asking the server to watch it, again when `reconnect`ing; stop waiting
 * for one that never answered; or show the default session's snapshot when nothing shows.
 */
export type Action =
  | ServerMessage
  | { type: 'show'; id: string; reconnect: boolean }
  | { type: 'give_up'; id: string }
  | { type: 'fallback'; snapshot: Snapshot }

/** The chat of the session the main pane shows, empty while it is on its way. */
export function shownChat(state: State): Chat {
  return (state.shown === null ? undefined : state.chats[state.shown]) ?? initialChat
}

let counter = 0
const nextId = (prefix: string) => `${prefix}${++counter}`

function update(entries: Entry[], id: string, change: (item: Item) => Item): Entry[] {
  for (let index = entries.length - 1; index >= 0; index--) {
    const entry = entries[index]
    if (entry && entry.id === id && entry.kind !== 'notice' && entry.kind !== 'turn') {
      const next = entries.slice()
      next[index] = change(entry)
      return next
    }
  }
  return entries
}

/** Apply one message to a transcript's entries, the session's or a delegated task's. */
function applyItem(entries: Entry[], message: ItemMessage): Entry[] {
  if (message.type === 'item') return [...entries, message.item]
  const change = (edit: (item: Item) => Item) => update(entries, message.id, edit)
  switch (message.type) {
    case 'text_delta':
      return change((item) => ({ ...item, text: item.text + message.text }))
    case 'tool_output':
      return change((item) => ({ ...item, output: item.output + message.text }))
    case 'tool_done':
      return change((item) => ({ ...item, text: message.text, state: message.state }))
    case 'args_delta':
      return change((item) => ({
        ...item,
        args: item.args + message.text,
        shown_args:
          message.shown_text === undefined && item.shown_args === undefined
            ? undefined
            : (item.shown_args ?? item.args) + (message.shown_text ?? message.text),
      }))
    case 'tool_args':
      return change((item) => ({ ...item, args: message.args, shown_args: message.shown_args }))
    case 'sub_call':
      return change((item) => ({ ...item, calls: [...item.calls, message.call] }))
    case 'sub_call_output':
      return change((item) => ({
        ...item,
        calls: item.calls.map((call) => (call.id === message.call_id ? { ...call, output: call.output + message.text } : call)),
      }))
    case 'sub_call_done':
      return change((item) => ({
        ...item,
        calls: item.calls.map((call) =>
          call.id === message.call_id ? { ...call, text: message.text, state: message.state } : call,
        ),
      }))
    case 'shell_done':
      return change((item) => ({ ...item, exit_code: message.exit_code }))
    case 'diff':
      return change((item) => ({ ...item, diffs: [...item.diffs, message.diff] }))
    case 'compaction_done':
      return change((item) => ({ ...item, name: message.name, text: message.text, state: 'done' }))
    case 'compaction_skipped':
      return entries.filter((entry) => entry.id !== message.id)
  }
}

/** How many tool calls in `entries` have finished, a `run_code` cell's own calls too: each may have changed files. */
export function finishedCalls(entries: Entry[]): number {
  let finished = 0
  for (const entry of entries) {
    if (entry.kind !== 'tool') continue
    if (entry.state !== 'running') finished++
    for (const call of entry.calls) if (call.state !== 'running') finished++
  }
  return finished
}

/** A task's new row replaces its old one, or joins the list; a finished task's live items go, as its saved history serves. */
function taskChanged(chat: Chat, task: TaskEntry): Chat {
  const found = chat.tasks.some((entry) => entry.id === task.id)
  const tasks = found ? chat.tasks.map((entry) => (entry.id === task.id ? task : entry)) : [...chat.tasks, task]
  if (task.status === 'running' || !(task.id in chat.taskItems)) return { ...chat, tasks }
  const taskItems = { ...chat.taskItems }
  delete taskItems[task.id]
  return { ...chat, tasks, taskItems }
}

/**
 * Apply one message about a conversation; every change makes new objects, so memoized rows re-render only when theirs
 * changed.
 */
function reduceChat(chat: Chat, message: SessionMessage): Chat {
  switch (message.type) {
    case 'item':
    case 'text_delta':
    case 'tool_output':
    case 'tool_done':
    case 'args_delta':
    case 'tool_args':
    case 'sub_call':
    case 'sub_call_output':
    case 'sub_call_done':
    case 'shell_done':
    case 'diff':
    case 'compaction_done':
    case 'compaction_skipped':
      return { ...chat, entries: applyItem(chat.entries, message) }
    case 'task':
      return taskChanged(chat, message.task)
    case 'task_items': {
      const items = message.messages.reduce(applyItem, chat.taskItems[message.id] ?? [])
      return { ...chat, taskItems: { ...chat.taskItems, [message.id]: items } }
    }
    case 'turn_started':
      // A turn a finished task woke has no prompt of its own.
      return {
        ...chat,
        running: true,
        turnStartedAt: Date.now(),
        turnFrom: chat.entries.length,
        entries: message.item ? [...chat.entries, message.item] : chat.entries,
      }
    case 'turn_ended': {
      const entries = chat.entries
        .filter((entry) => !(entry.kind === 'compaction' && entry.state === 'running'))
        .map((entry) =>
          entry.kind === 'tool' && (entry.state === 'running' || entry.calls.some((call) => call.state === 'running'))
            ? {
                ...entry,
                state: entry.state === 'running' ? ('interrupted' as const) : entry.state,
                calls: entry.calls.map((call) => (call.state === 'running' ? { ...call, state: 'interrupted' as const } : call)),
              }
            : entry,
        )
      const summary: TurnSummary = {
        id: nextId('turn'),
        kind: 'turn',
        outcome: message.outcome,
        error: message.error,
        usage: message.usage,
        seconds: chat.turnStartedAt === null ? null : (Date.now() - chat.turnStartedAt) / 1000,
      }
      return { ...chat, running: false, turnStartedAt: null, entries: [...entries, summary] }
    }
    case 'status':
      return { ...chat, status: message.status }
    case 'question':
      return { ...chat, questions: [...chat.questions.filter((q) => q.id !== message.questions.id), message.questions] }
    case 'question_closed':
      return { ...chat, questions: chat.questions.filter((q) => q.id !== message.id) }
    case 'notice': {
      const notice: NoticeEntry = {
        id: nextId('notice'),
        kind: 'notice',
        text: message.text,
        level: message.level,
        command: message.command,
        usage: message.usage,
        forks: message.forks,
        fork: message.fork,
      }
      return { ...chat, entries: [...chat.entries, notice] }
    }
    case 'title':
      return chat.session ? { ...chat, session: { ...chat.session, title: message.title } } : chat
    case 'queue':
      return { ...chat, queue: message.queue }
  }
}

/** A session's chat as its snapshot has it, keeping when its running turn started, by this page's clock. */
function snapshotChat(message: Snapshot, previous: Chat | undefined, notice: NoticeEntry | null): Chat {
  return {
    session: message.session,
    entries: notice ? [...message.items, notice] : message.items,
    running: message.running,
    status: message.status,
    questions: message.questions,
    turnStartedAt: message.running ? (previous?.turnStartedAt ?? null) : null,
    turnFrom: 0,
    tasks: message.tasks,
    taskItems: message.task_items,
    queue: message.queue,
  }
}

/** Show a snapshot: its session's chat starts over from it, and it carries the page-wide state too. */
function applySnapshot(state: State, message: Snapshot): State {
  const id = message.session.id
  // A Pax that `/update` restarted comes back as a new version, whose bundle the page loaded again for: say so once.
  const updated = state.version === null && message.version === reloadedFor
  const notice: NoticeEntry = {
    id: nextId('notice'),
    kind: 'notice',
    text: `Updated Pax to ${message.version}.`,
    level: 'info',
    command: null,
    usage: null,
    forks: null,
    fork: null,
  }
  // A conversation the shown session switched from is watched no more: this one took its place.
  const watched = watchFirst(state.watched.filter((other) => other !== message.replaces), id)
  const chat = snapshotChat(message, state.chats[id], updated ? notice : null)
  const chats = keptChats({ ...state.chats, [id]: chat }, watched)
  return {
    ...state,
    shown: id,
    awaiting: null,
    confirmed: false,
    previous: null,
    stray: null,
    watched,
    chats,
    dialogs: message.dialogs,
    theme: message.theme,
    followsWorkspace: message.follows_workspace,
    version: message.version,
    update: message.update,
    updated: updated && reloadedFrom !== null ? { from: reloadedFrom, to: message.version } : state.updated,
  }
}

/** A watched session in the background sent its snapshot: its chat starts over from it, and nothing else changes. */
function backgroundSnapshot(state: State, message: Snapshot): State {
  const id = message.session.id
  const replaced = message.replaces ?? null
  // The session's new conversation takes the old one's place, and is listed only there.
  const watched =
    replaced === null || !state.watched.includes(replaced)
      ? state.watched
      : state.watched.filter((other) => other !== id).map((other) => (other === replaced ? id : other))
  const chats = keptChats({ ...state.chats, [id]: snapshotChat(message, state.chats[id], null) }, watched)
  return { ...state, watched, chats }
}

/** The awaited session will not answer: show what came instead, or what showed before if it is live, or nothing. */
function giveUp(state: State): State {
  if (state.stray) return applySnapshot(state, state.stray)
  const back = state.previous !== null && state.previous in state.live ? state.previous : null
  const watched = state.watched.filter((id) => id !== state.awaiting)
  const chats = keptChats(state.chats, watched)
  return { ...state, shown: back, awaiting: null, confirmed: false, previous: null, watched, chats }
}

/** The shown session's workspace, which a turn saved there must match to ask for its changes again. */
const shownWorkspace = (state: State) => (state.shown === null ? undefined : state.chats[state.shown]?.session?.workspace)

/** Apply one server message or page action to the page's state. */
export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'show': {
      // Shown and watched already: no new snapshot answers, so there is nothing to wait for.
      if (!action.reconnect && action.id === state.shown && state.awaiting === null) return state
      const watched = watchFirst(state.watched, action.id)
      const chats = keptChats(state.chats, watched)
      // Watched and live, so its chat is current: it shows at once, and no snapshot comes to wait for.
      if (!action.reconnect && action.id in chats && action.id in state.live)
        return { ...state, shown: action.id, awaiting: null, confirmed: false, previous: null, stray: null, watched, chats }
      // A reconnect's first `live` is current, so a session missing from it has closed.
      const confirmed = action.reconnect || action.id in state.live
      const previous = state.previous ?? state.shown
      return { ...state, shown: action.id, awaiting: action.id, confirmed, previous, stray: null, watched, chats }
    }
    case 'snapshot': {
      const id = action.session.id
      const replaced = action.replaces ?? null
      // A session watched in the background: its fresh snapshot, or its new conversation's when it switched (`/new`).
      const background = (other: string | null) =>
        other !== null && other !== state.awaiting && other !== state.shown && state.watched.includes(other)
      if (background(id) || background(replaced)) return backgroundSnapshot(state, action)
      // While a watch is unanswered, another session's snapshot is the one a reconnect sends first, kept in case.
      if (id !== state.awaiting && state.awaiting !== null) return { ...state, stray: action }
      // Otherwise it is the shown session's, the first one, or the shown session's new conversation (`/new`).
      return applySnapshot(state, action)
    }
    case 'live': {
      const live = Object.fromEntries(action.sessions.map((entry) => [entry.id, entry]))
      const next = { ...state, live }
      // The shown session closed, as with `/exit` typed in it: nothing shows until the default session does.
      if (state.awaiting === null) return state.shown === null || state.shown in live ? next : { ...next, shown: null }
      if (state.awaiting in live) return { ...next, confirmed: true }
      // Sent before the awaited session opened: its answer is still to come.
      if (!state.confirmed) return next
      // The awaited session closed, so no answer comes.
      return giveUp(next)
    }
    case 'give_up':
      return state.awaiting === action.id ? giveUp(state) : state
    case 'fallback':
      // Only while nothing shows or is on its way: a session picked meanwhile wins.
      return state.shown === null && state.awaiting === null ? applySnapshot(state, action.snapshot) : state
    case 'dialog':
      return { ...state, dialogs: [...state.dialogs.filter((d) => d.id !== action.dialog.id), action.dialog] }
    case 'dialog_shown':
      return { ...state, dialogs: state.dialogs.map((d) => (d.id === action.id ? { ...d, shown: action.text } : d)) }
    case 'dialog_closed':
      return { ...state, dialogs: state.dialogs.filter((d) => d.id !== action.id) }
    case 'update':
      return { ...state, update: action.update }
    case 'theme':
      return { ...state, theme: action.theme }
    case 'sessions':
      return {
        ...state,
        sessionsVersion: state.sessionsVersion + 1,
        savedVersion:
          state.savedVersion + (action.saved_in !== null && action.saved_in === shownWorkspace(state) ? 1 : 0),
      }
    case 'plugins':
      return { ...state, pluginsVersion: state.pluginsVersion + 1 }
    case 'settings':
      return { ...state, settingsVersion: state.settingsVersion + 1 }
    case 'orchestrator':
      // The orchestrator chat keeps its own state, with `reduceOrchestrator`.
      return state
    default: {
      // An older Pax names no session: its messages are the shown one's.
      const id = action.session ?? state.shown
      const chat = id === null ? undefined : state.chats[id]
      // Messages still on their way about a session the page never showed have no chat to change.
      if (id === null || chat === undefined) return state
      return { ...state, chats: { ...state.chats, [id]: reduceChat(chat, action) } }
    }
  }
}

/** The orchestrator chat: a transcript of its own, kept by the same reducer as a session's. */
export interface OrchestratorView {
  /** Whether the `worktrees` plugin is on, which the orchestrator needs; `null` until the server says. */
  enabled: boolean | null
  /** The saved default model, which the orchestrator runs on; `null` when there is none. */
  model: string | null
  chat: Chat
}

export const initialOrchestrator: OrchestratorView = { enabled: null, model: null, chat: initialChat }

/** What the orchestrator chat gets on the WebSocket, or `enabled` and `model` from asking the server again. */
export type OrchestratorAction = OrchestratorEvent | { type: 'refreshed'; enabled: boolean; model: string | null }

export function reduceOrchestrator(view: OrchestratorView, action: OrchestratorAction): OrchestratorView {
  if (action.type === 'refreshed') return { ...view, enabled: action.enabled, model: action.model }
  if (action.type !== 'orchestrator_state') return { ...view, chat: reduceChat(view.chat, action) }
  const chat = view.chat
  return {
    enabled: action.enabled,
    model: action.model,
    chat: {
      ...chat,
      entries: action.items,
      running: action.running,
      questions: action.questions,
      turnStartedAt: action.running ? chat.turnStartedAt : null,
    },
  }
}
