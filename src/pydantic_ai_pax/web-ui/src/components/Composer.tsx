import { forwardRef, useCallback, useContext, useEffect, useImperativeHandle, useLayoutEffect, useRef, useState } from 'react'
import { SessionContext, api, interrupt } from '../api'
import { type Attachment, base64, imageFiles, readImages } from '../attachments'
import type { CompletionInfo, QueuedItem } from '../protocol'
import { ArrowUpIcon, BoltIcon, ChevronIcon, CheckIcon, CloseIcon, StopIcon } from './icons'
import { STEER_KEY } from '../platform'
import { QueuePanel } from './QueuePanel'

export interface ComposerHandle {
  focus: () => void
  clearRecall: () => void
}

/** The `@` mention the caret ends, such as `@src/pa` in `see @src/pa`: at the start or after a space. */
const MENTION = /(?:^|\s)(@\S*)$/

/** A draft and the caret in it, as a list of suggestions was found for them. */
interface Spot {
  text: string
  caret: number
}

/** Where the shown suggestions apply: each replaces its `start` characters before `caret`; `mention` for `@` files. */
interface Anchor extends Spot {
  mention: boolean
}

interface Props {
  running: boolean
  /** Controls after the model picker, such as the run switches. */
  controls?: React.ReactNode
  /** Shown in the bar while a turn runs. */
  meter?: React.ReactNode
  model: string
  disabled: boolean
  placeholder: string
  /** Commands the page handles itself instead of the terminal, such as `/plugins`, which opens its panel. */
  local?: Readonly<Record<string, () => void>>
  /** A bare command the server answered by naming its menu, such as `/set`, which the page shows instead. */
  onMenu?: (command: string) => void
  /** The draft, held by the page so it survives the composer moving between the new-session hero and the bottom bar. */
  draft: string
  onDraft: (draft: string) => void
  /**
   * Wrap sending a prompt so the page can clear the editor immediately while keeping the persisted draft until
   * the server accepts it, and restore the submitted text on failure only if the user has not edited since.
   */
  onSend?: (text: string, enter: () => Promise<void>) => Promise<void>
  /** Images pasted or dropped for the next prompt, held by the page as the draft is; without them, only text pastes. */
  attachments?: readonly Attachment[]
  onAttachments?: (update: (current: readonly Attachment[]) => Attachment[]) => void
  /** Where a message goes, and what stops the running turn: the shown session's by default. */
  chat?: { send: (text: string) => Promise<void>; interrupt: () => Promise<unknown> }
  /** Whether `/` completes commands and the model picker changes the model; the orchestrator chat has neither. */
  commands?: boolean
  /** Whether Enter queues a message while a turn runs; the orchestrator chat takes one only between turns. */
  queues?: boolean
  /**
   * The shown session's queued input, listed above the box. With it, Alt+Enter steers the running turn, as in the
   * terminal; the orchestrator chat has no queue to show or turn to steer.
   */
  queue?: QueuedItem[]
  /** The shown session's sent prompts, oldest first, which Up and Down recall as in the terminal. */
  history?: readonly string[]
  label?: string
  onError: (message: string) => void
}

/**
 * The prompt box: Enter sends, or queues while a turn runs; Alt+Enter steers the running turn; Shift+Enter adds a line;
 * `/` completes commands from Pax's own registry; `@` anywhere completes the session folder's files and folders;
 * Up on the first line and Down on the last recall sent prompts;
 * pasted or dropped images go with the prompt.
 */
export const Composer = forwardRef<ComposerHandle, Props>(function Composer(
  {
    running,
    meter,
    controls,
    model,
    disabled,
    placeholder,
    local,
    onMenu,
    draft,
    onDraft,
    onSend,
    attachments = [],
    onAttachments,
    chat,
    commands = true,
    queues = true,
    queue,
    history = [],
    label = 'Message Pax',
    onError,
  },
  ref,
) {
  const [suggestions, setSuggestions] = useState<CompletionInfo[]>([])
  const [selected, setSelected] = useState(0)
  const anchor = useRef<Anchor>({ text: '', caret: 0, mention: false })
  // The `@` mention files are being found for, until they arrive.
  const asked = useRef<Spot | null>(null)
  // Where the caret goes once an accepted mention is in the box, which otherwise puts it at the end.
  const caretAfter = useRef<number | null>(null)
  const [models, setModels] = useState<string[] | null>(null)
  const area = useRef<HTMLTextAreaElement>(null)
  const request = useRef(0)
  // A recall walk: the prompts it steps through and where it is; `recalled` shows it without overwriting `draft`.
  const recall = useRef<{ entries: string[]; index: number } | null>(null)
  const [recalled, setRecalled] = useState<string | null>(null)
  const text = recalled ?? draft
  const edit = (next: string) => {
    recall.current = null
    setRecalled(null)
    onDraft(next)
  }
  const session = useContext(SessionContext)

  // Another session shown: the last one's completions, model list, and recall walk are not this one's.
  useEffect(() => {
    request.current++
    asked.current = null
    recall.current = null
    setRecalled(null)
    setSuggestions([])
    setModels(null)
  }, [session])

  // Any external draft replacement (such as inserting from the command palette) exits history recall.
  useEffect(() => {
    recall.current = null
    setRecalled(null)
  }, [draft])

  useImperativeHandle(
    ref,
    () => ({
      focus: () => area.current?.focus(),
      clearRecall: () => {
        recall.current = null
        setRecalled(null)
      },
    }),
    [],
  )

  // The composer moves from the new-session hero to the bottom bar when the first message lands; keep typing there.
  useEffect(() => area.current?.focus(), [])

  useEffect(() => {
    const element = area.current
    if (!element) return
    element.style.height = 'auto'
    element.style.height = `${Math.min(element.scrollHeight, 240)}px`
  }, [text])

  useLayoutEffect(() => {
    if (caretAfter.current === null) return
    area.current?.setSelectionRange(caretAfter.current, caretAfter.current)
    caretAfter.current = null
  }, [text])

  const complete = useCallback(async (value: string, caret: number = value.length) => {
    const id = ++request.current
    const command = commands && value.startsWith('/') && !value.includes('\n')
    // Only a session's own chat has a folder to pick files from; a `/command` completes its own arguments.
    const mention = !command && !chat ? MENTION.exec(value.slice(0, caret))?.[1] : undefined
    asked.current = mention === undefined ? null : { text: value, caret }
    if (!command && mention === undefined) {
      // The caret left the mention: note where, so moving it back looks again.
      if (anchor.current.mention && anchor.current.text === value) anchor.current = { ...anchor.current, caret }
      setSuggestions([])
      return
    }
    try {
      const found = mention === undefined ? await session.complete(value) : await session.files(mention.slice(1))
      if (id === request.current) {
        asked.current = null
        anchor.current = { text: value, caret, mention: mention !== undefined }
        setSuggestions(found.slice(0, 50))
        setSelected(0)
      }
    } catch {
      if (id === request.current) {
        asked.current = null
        setSuggestions([])
      }
    }
  }, [chat, commands, session])

  /** Drop the suggestions, and any on their way, which are for a draft being replaced. */
  const dismiss = () => {
    request.current++
    asked.current = null
    setSuggestions([])
  }

  useEffect(() => {
    if (!models) return
    const close = (event: Event) => {
      if (event instanceof KeyboardEvent && event.key !== 'Escape') return
      if (event instanceof MouseEvent && (event.target as HTMLElement).closest('.model-picker')) return
      event.preventDefault()
      setModels(null)
    }
    // Capture phase, so Esc closes the menu before the page's own Esc handler can interrupt a turn.
    window.addEventListener('keydown', close, true)
    window.addEventListener('mousedown', close)
    return () => {
      window.removeEventListener('keydown', close, true)
      window.removeEventListener('mousedown', close)
    }
  }, [models])

  /** Whether the files listed are for a draft or caret since changed. */
  const stale = () => anchor.current.text !== text || anchor.current.caret !== area.current?.selectionStart

  const accept = (suggestion: CompletionInfo) => {
    const { caret, mention } = anchor.current
    if (mention && stale()) {
      // Picked before the list caught up: keep the draft as it is, waiting for the files on their way.
      if (!asked.current) setSuggestions([])
      return
    }
    if (!mention) {
      const next = text.slice(0, text.length - suggestion.start) + suggestion.text + ' '
      edit(next)
      void complete(next)
      area.current?.focus()
      return
    }
    // A mention replaces the rest of its word too, as in `@src/pa|ckage`.
    const tail = text.slice(caret).replace(/^\S+/, '')
    const folder = suggestion.text.endsWith('/')
    const head = text.slice(0, caret - suggestion.start) + suggestion.text + (folder || /^\s/.test(tail) ? '' : ' ')
    caretAfter.current = head.length
    edit(head + tail)
    // A folder stays open, so its own files are offered next; a file is done.
    if (folder) void complete(head + tail, head.length)
    else dismiss()
    area.current?.focus()
  }

  const report = (error: unknown) => onError(error instanceof Error ? error.message : String(error))
  const steers = queue !== undefined && !chat
  const empty = !text.trim() && attachments.length === 0
  const held = running && !queues

  const send = async (steer = false) => {
    const raw = text
    const value = raw.trim()
    if (disabled || held) return
    if (empty) {
      // As in the terminal: Alt+Enter with nothing typed steers the oldest queued follow-up, which stays if it cannot.
      const head = steer ? queue?.[0] : undefined
      if (head?.kind === 'prompt') await session.steerQueued(head.id).catch(report)
      return
    }
    const images = attachments
    recall.current = null
    setRecalled(null)
    if (!onSend) onDraft('')
    onAttachments?.(() => [])
    dismiss()
    // Own keys only: `constructor` or `toString` typed alone is a prompt, not a local command.
    const handle = images.length === 0 && local && Object.hasOwn(local, value) ? local[value] : undefined
    const enter = async () => {
      if (handle) {
        handle()
        return
      }
      if (chat) await chat.send(value)
      else {
        // A prompt Alt+Enter cannot steer, such as any while no turn runs, is entered as Enter enters it.
        // Steering takes text alone, so a prompt with images is entered as Enter enters it too.
        const entered = await (steer && images.length === 0
          ? session.steer(value)
          : session.send(value, images.map(base64)))
        if (entered.menu !== null) onMenu?.(entered.menu)
      }
    }
    try {
      if (onSend) await onSend(raw, enter)
      else await enter()
    } catch (error) {
      if (!onSend) onDraft(value)
      onAttachments?.((current) => [...images, ...current])
      report(error)
    }
  }

  const attach = async (files: File[]) => {
    if (!onAttachments) return
    try {
      const read = await readImages(files, attachments)
      onAttachments((current) => [...current, ...read])
    } catch (error) {
      onError(error instanceof Error ? error.message : String(error))
    }
    area.current?.focus()
  }

  const onPaste = (event: React.ClipboardEvent<HTMLTextAreaElement>) => {
    if (!onAttachments) return
    const files = imageFiles(event.clipboardData.files)
    if (files.length === 0) return
    // Text copied with a picture of itself, as from a spreadsheet, pastes as text; a copied file's name does not.
    const pasted = event.clipboardData.getData('text/plain').trim()
    if (pasted && !files.some((file) => file.name && pasted.endsWith(file.name))) return
    event.preventDefault()
    void attach(files)
  }

  const onDragOver = (event: React.DragEvent<HTMLDivElement>) => {
    if (onAttachments && event.dataTransfer.types.includes('Files')) event.preventDefault()
  }

  const onDrop = (event: React.DragEvent<HTMLDivElement>) => {
    if (!onAttachments || event.dataTransfer.files.length === 0) return
    // Never let the browser leave the page to open a dropped file.
    event.preventDefault()
    const files = imageFiles(event.dataTransfer.files)
    if (files.length === 0) onError('Only images can be attached.')
    else void attach(files)
  }

  const onKeyDown = (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (suggestions.length > 0) {
      if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
        event.preventDefault()
        const step = event.key === 'ArrowDown' ? 1 : -1
        setSelected((current) => (current + step + suggestions.length) % suggestions.length)
        return
      }
      const mention = anchor.current.mention
      const single = text.trim().split(/\s+/).length === 1
      if (mention && stale() && (event.key === 'Tab' || (event.key === 'Enter' && !event.shiftKey))) {
        // The files listed are for a draft or caret since changed: wait for the ones on their way, else drop them.
        if (asked.current) {
          event.preventDefault()
          return
        }
        setSuggestions([])
      } else if (event.key === 'Tab' || (event.key === 'Enter' && !event.shiftKey && (mention || single))) {
        const suggestion = suggestions[selected]
        // As for a command: Enter on a file typed in full sends it, instead of swapping it for another file.
        const { caret } = anchor.current
        // The whole word under the caret, which accepting would replace, as in `@README.md|x`.
        const typed =
          mention && event.key === 'Enter'
            ? `${MENTION.exec(text.slice(0, caret))?.[1] ?? ''}${text.slice(caret).match(/^\S*/)?.[0] ?? ''}`
            : undefined
        if (suggestion && (mention ? typed !== suggestion.text : `/${suggestion.text}` !== text.trim())) {
          event.preventDefault()
          accept(suggestion)
          return
        }
      }
      if (event.key === 'Escape') {
        event.preventDefault()
        // Closed for good: neither files on their way nor moving the caret within the mention bring them back.
        if (asked.current) {
          request.current++
          asked.current = null
        }
        anchor.current = { ...anchor.current, mention: false }
        setSuggestions([])
        return
      }
    }
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault()
      void send(steers && event.altKey)
      return
    }
    // Only bare arrows recall, as in the terminal; with a modifier they keep selecting or jumping as the browser does.
    const bare = !(event.shiftKey || event.altKey || event.ctrlKey || event.metaKey || event.nativeEvent.isComposing)
    if (bare && (event.key === 'ArrowUp' || event.key === 'ArrowDown') && recallPrompt(event.key === 'ArrowUp')) {
      event.preventDefault()
    }
  }

  /**
   * As in the terminal: Up on the first line steps back through sent prompts, newest first, and Down on the last line
   * steps forward to the draft; elsewhere the caret moves between lines. Queued prompts are edited in their own panel.
   * Returns whether it recalled.
   */
  const recallPrompt = (backwards: boolean): boolean => {
    const element = area.current
    if (!element || element.selectionStart !== element.selectionEnd) return false
    const caret = element.selectionStart
    if ((backwards ? text.slice(0, caret) : text.slice(caret)).includes('\n')) return false
    if (!recall.current) {
      if (!backwards) return false
      const entries = history.filter(Boolean)
      if (entries.length === 0) return false
      recall.current = { entries, index: entries.length }
    }
    const walk = recall.current
    walk.index = Math.min(walk.entries.length, Math.max(0, walk.index + (backwards ? -1 : 1)))
    // Completions still on their way are for the text this replaces; Tab or Enter must not apply them to a recalled one.
    dismiss()
    if (walk.index === walk.entries.length) {
      recall.current = null
      setRecalled(null)
    } else {
      setRecalled(walk.entries[walk.index] ?? null)
    }
    return true
  }

  const openModels = async () => {
    if (models) {
      setModels(null)
      return
    }
    try {
      setModels(await api.models())
    } catch (error) {
      onError(error instanceof Error ? error.message : String(error))
    }
  }

  const pickModel = async (name: string) => {
    setModels(null)
    try {
      await session.selectModel(name)
    } catch (error) {
      onError(error instanceof Error ? error.message : String(error))
    }
  }

  return (
    <div className="composer-wrap">
      {steers && <QueuePanel queue={queue} running={running} onError={onError} />}
      {suggestions.length > 0 && (
        <div className="suggestions" role="listbox" id="suggestions">
          {suggestions.map((suggestion, index) => (
            <button
              key={`${suggestion.text}-${index}`}
              id={`suggestion-${index}`}
              role="option"
              aria-selected={index === selected}
              className={index === selected ? 'active' : ''}
              onMouseEnter={() => setSelected(index)}
              onMouseDown={(event) => {
                event.preventDefault()
                accept(suggestion)
              }}
            >
              <span className="suggestion-name">{suggestion.display}</span>
              {suggestion.meta && <span className="suggestion-meta">{suggestion.meta}</span>}
            </button>
          ))}
        </div>
      )}
      <div className={`composer ${disabled ? 'disabled' : ''}`} onDragOver={onDragOver} onDrop={onDrop}>
        {attachments.length > 0 && (
          <div className="attachments">
            {attachments.map((attachment) => (
              <div className="attachment" key={attachment.id}>
                <img src={attachment.url} alt={attachment.name} title={attachment.name} />
                <button
                  className="attachment-remove"
                  onClick={() => onAttachments?.((current) => current.filter((other) => other.id !== attachment.id))}
                  title="Remove"
                  aria-label={`Remove ${attachment.name}`}
                >
                  <CloseIcon size={10} />
                </button>
              </div>
            ))}
          </div>
        )}
        <textarea
          ref={area}
          rows={1}
          value={text}
          placeholder={placeholder}
          disabled={disabled}
          onChange={(event) => {
            // Typing ends a recall walk; the edited prompt is the draft from now on.
            edit(event.target.value)
            void complete(event.target.value, event.target.selectionStart)
          }}
          onKeyDown={onKeyDown}
          onSelect={(event) => {
            // The caret moved from the mention files were last found for: look again where it is now.
            const caret = event.currentTarget.selectionStart
            const spot = asked.current ?? (anchor.current.mention ? anchor.current : null)
            if (spot && spot.text === text && spot.caret !== caret) void complete(text, caret)
          }}
          onPaste={onPaste}
          onBlur={() => window.setTimeout(() => setSuggestions([]), 120)}
          aria-label={label}
          role="combobox"
          aria-expanded={suggestions.length > 0}
          aria-controls="suggestions"
          aria-autocomplete="list"
          aria-activedescendant={suggestions.length > 0 ? `suggestion-${selected}` : undefined}
        />
        <div className="composer-bar wraps">
          {commands ? (
            <div className="model-picker">
              <button
                className="pill"
                onClick={() => void openModels()}
                title="Choose a saved model"
                aria-haspopup="menu"
                aria-expanded={models !== null}
              >
                <span className="model-name">{model}</span>
                <ChevronIcon size={12} className="chevron down" />
              </button>
              {models && (
                <div className="menu model-menu" role="menu">
                  {models.length === 0 && <div className="menu-empty">No saved models. Add one with /model add in the terminal.</div>}
                  {models.map((name) => (
                    <button key={name} onClick={() => void pickModel(name)}>
                      <span>{name}</span>
                      {name === model && <CheckIcon size={14} />}
                    </button>
                  ))}
                </div>
              )}
            </div>
          ) : (
            <span className="pill static" title="The orchestrator runs on the saved default model, as a new session starts with">
              <span className="model-name">{model}</span>
            </span>
          )}
          {controls}
          {/* One group, so a narrow composer moves the meter and its buttons to the next line together. */}
          <span className="composer-actions">
            {running ? meter : <span className="hint">{commands ? '/ for commands' : 'Enter to send'}</span>}
            {steers && running && text.trim() && attachments.length === 0 && (
              <button
                className="send steer"
                onClick={() => void send(true)}
                disabled={disabled}
                title={`Steer now: send it to the running turn (${STEER_KEY})`}
                aria-label="Steer now"
              >
                <BoltIcon size={15} />
              </button>
            )}
            {running && (empty || held) ? (
              <button
                className="send stop"
                onClick={() => void interrupt(onError, chat?.interrupt ?? session.interrupt)}
                title="Interrupt (Esc)"
                aria-label="Interrupt"
              >
                <StopIcon size={14} />
              </button>
            ) : (
              <button
                className="send"
                onClick={() => void send()}
                disabled={empty || disabled}
                title={running ? 'Queue for after this turn (Enter)' : 'Send (Enter)'}
              >
                <ArrowUpIcon size={16} />
              </button>
            )}
          </span>
        </div>
      </div>
    </div>
  )
})
