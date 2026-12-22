"""Pinned editor and scrollback ownership, without a PromptSession renderer."""

import asyncio
import math
import time
from collections import deque
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from functools import partial
from itertools import islice

import anyio
from PIL import Image
from prompt_toolkit.application.current import get_app_session
from prompt_toolkit.history import History
from rich.console import Console, ConsoleDimensions
from termflow.ansi.utils import visible_length
from termflow.tui.completion import CompleteEvent, Completion, Document
from termflow.tui.layout import truncate

from pydantic_ai.messages import BinaryContent
from pydantic_ai_pax.commands import Commands, expand_bare_command, is_command_input
from pydantic_ai_pax.config.input_bindings import (
    BusyDelivery,
    InputAction,
    InputBindings,
    KeyboardLabels,
    canonical_key,
)
from pydantic_ai_pax.ui import telemetry
from pydantic_ai_pax.ui.control_hints import ControlHints, fit_hints, keyboard_hints
from pydantic_ai_pax.ui.menus.menu_worker import holding_output
from pydantic_ai_pax.ui.prompt.image_input import ATTACHED, ImageInput, clipboard_images, pasted_paths, read_images
from pydantic_ai_pax.ui.prompt.input_setup import InputContext, PromptCalibration, SendRoute, describe_send_route
from pydantic_ai_pax.ui.prompt.interrupts import STILL_INTERRUPTING, Interrupts
from pydantic_ai_pax.ui.prompt.prompt_buffer import PromptBuffer
from pydantic_ai_pax.ui.prompt.prompt_completion import CompletionWorker
from pydantic_ai_pax.ui.prompt.prompt_keys import PromptKeys, ctrl_enter_steers
from pydantic_ai_pax.ui.prompt.prompt_questions import PromptQuestions
from pydantic_ai_pax.ui.prompt.prompt_queue import (
    PromptWakeup,
    QueuedPrompt,
    can_steer,
    input_kind,
    is_plain_followup,
    plain_followup_prefix,
    queue_index,
    requeue_index,
)
from pydantic_ai_pax.ui.prompt.prompt_queue_actions import PromptQueuePanel
from pydantic_ai_pax.ui.prompt.prompt_resize import resize_notifications
from pydantic_ai_pax.ui.prompt.prompt_selection import LINK_END, LINK_START, hyperlink
from pydantic_ai_pax.ui.prompt.prompt_surface import TRANSCRIPT_KEYS, PromptSurface
from pydantic_ai_pax.ui.prompt.prompt_transcript import TranscriptBuffer
from pydantic_ai_pax.ui.prompt.source_span import SelectedSpan
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.duration import format_duration
from pydantic_ai_pax.ui.rendering.spinners import BUILTIN_SPINNERS, DEFAULT_SPINNER, Spinner
from pydantic_ai_pax.ui.rendering.status import LinkText
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

IDLE_REPAINT = 1.0
"""Seconds between timed repaints of an idle editor, and how long it keeps repainting fast after animating.

Timed repaints pick up status that no key, output, or resize announces, such as a plugin's status
segment. They run every `ANIMATED_REPAINT` seconds while a turn runs or the panel shows forks or tasks;
an idle editor sleeps between them.
"""

ANIMATED_REPAINT = 0.1
"""Seconds between timed repaints while the editor animates, unless the spinner is faster."""

AFTER_RUN = 'Run was ending; queued to run after it.'
"""The notice for a next-checkpoint draft that came after the run's last checkpoint, until the turn is over."""

NOT_ACCEPTING = 'Run not accepting steering; queued after this turn.'
"""The notice for a next-checkpoint draft the active run refused, queued as a follow-up instead."""

QUEUED_ESCAPE_GRACE = 1.5
"""Seconds after a post-interrupt queued turn starts during which a stray Esc warns instead of cancelling."""


class PromptRewind(Exception):
    """Open the rewind picker without submitting or clearing the draft."""


_Submission = QueuedPrompt | KeyboardInterrupt | EOFError | PromptRewind


class LivePrompt:
    """One terminal surface, one keyboard reader, sequential queued submissions."""

    def __init__(
        self,
        *,
        console: Console,
        commands: Commands,
        history: History,
        images: ImageInput,
        interrupts: Interrupts,
        toolbar: Callable[[], list[tuple[str, str]]],
        steer: Callable[[str], bool] | None = None,
        steering_status: Callable[[], str] = lambda: '',
        run_ending: Callable[[], bool] = lambda: False,
        run_now: Callable[[str], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
        transcript: TranscriptBuffer | None = None,
        chords: Mapping[str, Callable[[], str]] | None = None,
        toggle_plan_mode: Callable[[], str] | None = None,
        pinned: Callable[[], str] = lambda: '',
        spinner: Callable[[], Spinner] = lambda: BUILTIN_SPINNERS[DEFAULT_SPINNER],
        panel: Callable[[str], Sequence[str]] = lambda _: (),
        queue_changed: Callable[[], None] = lambda: None,
        bindings: Callable[[], InputBindings] = InputBindings,
        keyboard_labels: Callable[[], KeyboardLabels] = lambda: 'neutral',
        busy_delivery: Callable[[], BusyDelivery] = lambda: 'after-turn',
        remember_busy_delivery: Callable[[BusyDelivery], object] = lambda _: None,
        input_changed: Callable[[], bool] = lambda: False,
        queue_in_toolbar: Callable[[], bool] | None = None,
        full_screen: bool = False,
        selected: Callable[[Callable[[], Sequence[SelectedSpan]]], None] = lambda _: None,
        shell_workspace: Callable[[], tuple[str, bool]] = lambda: ('this folder', True),
    ) -> None:
        """Bind editing state, terminal ownership and per-session services.

        `chords` maps a key or sequence such as `'ctrl-b'` or `'ctrl-x ctrl-s'` to an action returning a
        footer notice. `pinned` returns an optional styled row painted above the footer.
        `run_now` may take an accepted draft instead of queueing it, returning whether it did.
        `run_ending` tells whether the active turn's run has ended, so a draft for its next checkpoint runs next instead.
        `spinner` returns the working animation; it is read on every frame, so a new choice shows at once.
        `panel` receives the current spinner frame and returns styled rows painted above the queue,
        such as running forks; it is read on every repaint, including between turns.
        `queue_changed` is told whenever a prompt joins, leaves, or is rewritten in the queue.
        `queue_in_toolbar=None` appends the queue count here; a callback leaves it to the toolbar,
        except over a notice when the callback returns `True`.
        `full_screen` takes the whole terminal from the start; otherwise the panel starts compact and grows.
        `shell_workspace` returns `(name, is_local)` for where a `!` line runs, read on every paint of a `!` draft;
        `is_local` decides whether `!!`, which needs this terminal, reads as available.
        """
        self.console = console
        self.commands = commands
        self.history = history
        self.images = images
        self.interrupts = interrupts
        self.toolbar = toolbar
        self.steer = steer
        self.steering_status = steering_status
        self.run_ending = run_ending
        self.run_now = run_now
        self.clock = clock
        self.selected = selected
        self.shell_workspace = shell_workspace
        self.chords = {'ctrl-o': self.toggle_details, **(chords or {})}
        self.toggle_plan_mode = toggle_plan_mode
        self.pinned = pinned
        self.spinner = spinner
        self.panel = panel
        self.queue_changed = queue_changed
        self.bindings = bindings
        self.keyboard_labels = keyboard_labels
        self.busy_delivery = busy_delivery
        self.remember_busy_delivery = remember_busy_delivery
        self.input_changed = input_changed
        # A shell's `SessionRuntime.bind` replaces this with the shown session's questions and preference.
        self.questions = PromptQuestions(
            paint=self.paint, preference=lambda: 'ask', remember=lambda _: None, show=self.console.print
        )
        # Late-bound lambdas read callbacks that callers or tests may reassign after construction.
        self.calibration = PromptCalibration(
            paint=self.paint,
            keyboard_labels=lambda: self.keyboard_labels(),
            effective_key=self.effective_key,
            key_label=self.key_label,
            context=self._input_context,
        )
        self.queue_panel = PromptQueuePanel(
            runnable=self.runnable_prompts,
            busy_delivery=lambda: self.busy_delivery(),
            remember_busy_delivery=lambda mode: self.remember_busy_delivery(mode),
            edit=self.edit_queue_entry,
            discard=self.discard,
            steer=self._steered_and_followed,
            paste=self.paste,
            set_notice=self._set_notice,
            on_toggle=self._clear_question_focus,
        )
        self.queue_in_toolbar = queue_in_toolbar
        self.ctrl_enter_steers = ctrl_enter_steers()
        """Whether Ctrl+Enter (and Ctrl+J, which older terminals send for it) steers, as Alt+Enter does.

        Otherwise Ctrl+Enter is Enter and Ctrl+J inserts a newline.
        """
        self.notice = ''
        self._chord_prefix = ''
        self._last_escape: float | None = None
        self.on_empty_enter: Callable[[], bool] | None = None
        """Optional hook called on Enter with an empty draft; returning `True` wakes the prompt reader."""
        self._escape_guard: tuple[float, str] | None = None
        """Deadline and warning notice protecting a post-interrupt queued turn from a stray second Esc."""
        self.buffer = PromptBuffer(history=list(reversed(list(history.load_history_strings()))))
        self.output = PromptSurface(
            output=console.file,
            size=lambda: console.size,
            transcript=transcript,
            keyboard_labels=lambda: self.keyboard_labels(),
        )
        self.output.full_screen = full_screen
        self.keys = PromptKeys(
            source=get_app_session().input,
            feed=self.feed,
            eof=lambda: self.submit(EOFError()),
            unknown=self.calibration.unrecognized,
        )
        self._submissions: deque[_Submission] = deque()
        # The queued prompt taken out of the queue while the draft edits it, its text then, the submission it
        # returns after (`None` for the front), and the draft from before the recall that took it, which Esc restores.
        self._editing: QueuedPrompt | None = None
        self._editing_text = ''
        self._editing_after: _Submission | None = None
        self._shelved_draft = ''
        self._action_draft: PromptBuffer | None = None
        self._recall_queue: list[QueuedPrompt] = []
        self._recall_target: QueuedPrompt | None = None
        self._search_target: QueuedPrompt | None = None
        self._submitted = asyncio.Event()
        self._animate = asyncio.Event()
        """Set to cut short the timed repaint's idle sleep, as work starts."""
        self._wake_pending = False
        self._suspended = 0
        self._completions: list[Completion] = []
        self._selection = -1
        self._completion_pending = False
        self._completion_revision = 0
        self._complete = anyio.Event()
        self._completion_owner = anyio.Lock()
        self._completion_scope: anyio.CancelScope | None = None
        self._completion_worker = CompletionWorker()
        self._paste: asyncio.Task[None] | None = None
        self._pasted_keys: list[tuple[str, str]] | None = None
        """Keys typed while a paste reads its images, fed in order once they are attached."""
        self._completion_error = ''
        self._opened = False
        self._panel_shown = False
        self._animated_at = -math.inf
        self._painted_at = -math.inf
        self._painted_size: ConsoleDimensions | None = None

    @property
    def queued_messages(self) -> tuple[str, ...]:
        """Pending text, excluding control signals, including the queued prompt being edited."""
        return tuple(item.text for item in self.queued_prompts())

    @property
    def drafts(self) -> tuple[str, ...]:
        """Every text the editor may still send, whose image attachments must stay.

        That is the draft, the one Esc restores while a queued prompt is edited, the one Down restores during a
        recall walk of the draft or of the composer a queue edit set aside, the one a search hides, and the
        queued prompts.
        """
        shelved = (self._shelved_draft,) if self._editing is not None else ()
        composers = (self.buffer,) if self._action_draft is None else (self.buffer, self._action_draft)
        walked = tuple(composer.saved_draft for composer in composers if composer.history_index is not None)
        searched = (self.buffer.search_original,) if self.buffer.search is not None else ()
        action_draft = (self._action_draft.text,) if self._action_draft is not None else ()
        return (self.buffer.text, *shelved, *walked, *searched, *action_draft, *self.queued_messages)

    def queued_prompts(self) -> list[QueuedPrompt]:
        """The queued prompts, oldest first, without control signals.

        The one being edited is out of the queue so it cannot run, but is listed at the place it returns to.
        """
        return [item for item in self._held_queue() if isinstance(item, QueuedPrompt)]

    def runnable_prompts(self) -> list[QueuedPrompt]:
        """The queued prompts that can run, without the one being edited, which the pending count leaves out."""
        return [item for item in self._submissions if isinstance(item, QueuedPrompt)]

    def _held_queue(self) -> list[_Submission]:
        """The queue with the entry held for editing at the place it returns to, so changes order around it too."""
        items = list(self._submissions)
        if self._editing is not None:
            items.insert(self._return_index(), self._editing)
        return items

    def _set_queue(self, items: list[_Submission]) -> None:
        """Make `items`, from `_held_queue`, the queue, taking the held entry back out after the one now before it."""
        if (held := self._editing) is not None:
            index = items.index(held)
            self._editing_after = items[index - 1] if index else None
            del items[index]
        self._submissions.clear()
        self._submissions.extend(items)
        self._submitted.set()

    def _move(self, items: list[_Submission], entry: QueuedPrompt) -> None:
        """Move `entry`, rewritten so it now runs ahead or no longer does, as `requeue_index` says."""
        index = items.index(entry)
        del items[index]
        items.insert(requeue_index(items, index, entry, runs_ahead=self.commands.runs_ahead), entry)

    def _return_index(self) -> int:
        after = self._editing_after
        # Once the submission before it has run, so has everything ahead of it: it goes first.
        return self._submissions.index(after) + 1 if after is not None and after in self._submissions else 0

    def _edit(self, entry: QueuedPrompt | None) -> None:
        """Take `entry` out of the queue while the draft edits it, returning the one edited before unchanged.

        A prompt being edited cannot run, so a turn that ends meanwhile starts the next one instead.
        An entry the run took before the walk reached it is only text in the draft, as history is.
        """
        if entry is self._editing:
            return
        if self._editing is not None:
            self._put_back(self._editing)
        if entry is None or entry not in self._submissions:
            return
        index = self._submissions.index(entry)
        self._editing_after = self._submissions[index - 1] if index else None
        self._submissions.remove(entry)
        if not self._submissions and not self._wake_pending:
            self._submitted.clear()
        self._editing, self._editing_text = entry, entry.text

    def _put_back(self, entry: QueuedPrompt) -> None:
        """Return the prompt taken out to edit, maybe rewritten since, to its place in the queue."""
        items = list(self._submissions)
        items.insert(self._return_index(), entry)
        if self.commands.runs_ahead(self._editing_text) != self.commands.runs_ahead(entry.text):
            self._move(items, entry)
        self._editing = None
        self._set_queue(items)

    def _drop_editing(self) -> None:
        """Forget the prompt being edited, which leaves the queue for good, telling `queue_changed`."""
        if self._editing is not None:
            self._editing = None
            self.queue_changed()

    def _keep_edit_as_draft(self) -> None:
        """Leave the prompt being edited in the draft only, followed by the draft Up set aside.

        While the recall walk lasts, Down still restores that draft, so it is not added twice. Joined, a
        `/command` or `!` line on either side would turn the other into part of the command, or itself into
        prompt text, so the set-aside draft goes to history instead, where Up finds it. A composer a queue
        action set aside joins the same way, as no Esc remains to bring it back.
        """
        if self._editing is not None:
            self._fold_shelved_draft()
            self._drop_editing()

    def _fold_shelved_draft(self) -> None:
        if (self._action_draft is not None or self.buffer.history_index is None) and (shelved := self._shelved_draft):
            edit = self.buffer.text.strip()
            joined = '\n'.join(filter(None, [edit, shelved]))
            # A bare `!` edit is a prompt alone, but joined it would send the draft to the shell.
            if joined == shelved or all(
                input_kind(expand_bare_command(text)) == 'prompt' for text in (edit, shelved, joined)
            ):
                self.buffer.replace(joined)
                self.refresh_completions()
            else:
                self.history.append_string(shelved)
                self.buffer.history.append(shelved)
        # A composer set aside mid-walk keeps its unsent draft in history, where Up finds it.
        if (action := self._action_draft) is not None and action.history_index is not None and action.saved_draft:
            self.history.append_string(action.saved_draft)
            self.buffer.history.append(action.saved_draft)
        self._action_draft = None

    def _end_edit(self) -> None:
        """Return the prompt being edited unchanged, bringing back the composer a queue action set aside."""
        self._edit(None)
        self.restore_action_draft()

    def hand_off(self) -> tuple[list[QueuedPrompt], bool]:
        """Clear the session state left here, as another session reads this editor next.

        Returns the queued prompts, with their IDs, and whether a wakeup was pending. Drafts, overlays, completions
        and unread Ctrl+C, Ctrl+D or rewinds are dropped: they were typed for a screen no longer shown.
        """
        self._edit(None)
        queued, woken = self.queued_prompts(), self._wake_pending
        self._submissions.clear()
        self._submitted.clear()
        self._wake_pending, self._editing_after = False, None
        self.buffer = PromptBuffer(history=self.buffer.history)
        self._action_draft, self._shelved_draft = None, ''
        self._recall_queue, self._recall_target, self._search_target = [], None, None
        self.notice, self._chord_prefix, self._last_escape = '', '', None
        self.queue_panel.close()
        self.dismiss_completions()
        self.calibration.end()
        if queued:
            self.queue_changed()
        return queued, woken

    def submit(self, value: str | QueuedPrompt | KeyboardInterrupt | EOFError | PromptRewind) -> None:
        """Publish a submission without ending or replacing the editor."""
        self._enqueue(QueuedPrompt(value) if isinstance(value, str) else value)

    def rewrite(self, entry: QueuedPrompt, text: str) -> None:
        """Replace a queued prompt's text, as Enter on a recalled one does, keeping its place unless it now runs ahead or no longer does."""
        was, entry.text = entry.text, text
        if entry is not self._editing and self.commands.runs_ahead(was) != self.commands.runs_ahead(text):
            items = self._held_queue()
            self._move(items, entry)
            self._set_queue(items)
        self.queue_changed()
        self.paint()

    def discard(self, entry: QueuedPrompt) -> None:
        """Drop a queued prompt, as clearing a recalled one before Enter does.

        Dropping the one being edited ends the edit: the draft stays, and Enter queues it as a new prompt.
        """
        if entry is self._editing:
            self._keep_edit_as_draft()
        else:
            self._discard(entry)
        self.paint()

    def _enqueue(self, value: _Submission) -> None:
        if not isinstance(value, QueuedPrompt):
            self._submissions.append(value)
        else:
            items = self._held_queue()
            items.insert(queue_index(items, text=value.text, runs_ahead=self.commands.runs_ahead), value)
            self._set_queue(items)
            self.queue_changed()
        self._submitted.set()
        self.paint()

    def wake(self) -> None:
        """Wake an idle reader once, without changing its draft, history, or queue."""
        self._wake_pending = True
        self._submitted.set()

    def _discard(self, entry: QueuedPrompt) -> None:
        # Removing the anchor does not consume the earlier work ahead of a held edit.
        if entry is self._editing_after:
            index = self._submissions.index(entry)
            self._editing_after = self._submissions[index - 1] if index else None
        self._submissions.remove(entry)
        if not self._submissions and not self._wake_pending:
            self._submitted.clear()
        self.queue_changed()

    async def read(self) -> str:
        """Consume queued submissions in order, first showing the status the shell set up for this read.

        With nothing else queued the shell is idle, so a queued prompt being edited is just the draft now.
        """
        # The turn that queued a draft for after it is over, so the footer shows status again.
        if self.notice in (AFTER_RUN, NOT_ACCEPTING):
            self.notice = ''
        if not self._submissions:
            self._keep_edit_as_draft()
        self.paint()
        while not self._submissions and not self._wake_pending:
            self._submitted.clear()
            await self._submitted.wait()
        # What a read returns starts work, whose spinner animates from its first frame, not the next idle one.
        self._animated_at = self.clock()
        self._animate.set()
        if not self._submissions:
            self._keep_edit_as_draft()
            self._wake_pending = False
            self._submitted.clear()
            raise PromptWakeup
        value = self._submissions.popleft()
        if not self._submissions and not self._wake_pending:
            self._submitted.clear()
        self.paint()
        if isinstance(value, BaseException):
            raise value
        return value.text

    def plain_followups(self) -> tuple[QueuedPrompt, ...]:
        """Leading consecutive plain prompts ahead of any held edit, without removing them."""
        limit = self._return_index() if self._editing is not None else len(self._submissions)
        return plain_followup_prefix(tuple(islice(self._submissions, limit)))

    def peek_plain_followup(self) -> QueuedPrompt | None:
        """The next runnable entry if it is a plain prompt ahead of any held edit, without removing it."""
        if not self._submissions or (self._editing is not None and self._return_index() == 0):
            return None
        head = self._submissions[0]
        return head if is_plain_followup(head) else None

    def pop_followup(self, entry: QueuedPrompt, *, expected_text: str | None = None) -> bool:
        """Consume `entry` if it is still the next runnable plain follow-up and matches `expected_text`."""
        if self.peek_plain_followup() is not entry or (expected_text is not None and entry.text != expected_text):
            return False
        self._submissions.popleft()
        if not self._submissions and not self._wake_pending:
            self._submitted.clear()
        self.queue_changed()
        self.paint()
        return True

    def paste(self, text: str | None) -> None:
        """Attach clipboard/path images, or insert a literal bracketed paste.

        An empty paste reads the clipboard image, as Windows Terminal pastes no text for an image.
        """
        text = text or None
        self.images.retain(self.drafts)
        self.images.notice = ''
        paths = pasted_paths(text) if text is not None else []
        if text is not None and not paths:
            self.buffer.insert(text, paste=True)
            return
        self._pasted_keys = []
        self._paste = asyncio.create_task(
            self._attach(partial(read_images, paths) if text is not None else clipboard_images)
        )

    async def _attach(self, read: Callable[[], list[BinaryContent]]) -> None:
        """Attach the images `read` returns in a worker thread, as a clipboard command or a large image takes a while."""
        try:
            self.buffer.insert(self.images.attach(await asyncio.to_thread(read)))
            self.images.notice = ATTACHED.replace('Enter', self.key_label('send'))
        except (OSError, ValueError, NotImplementedError, Image.DecompressionBombError) as exc:
            self.images.paste_failed(exc, clock=self.clock)
        finally:
            # Also after an unexpected error, so no key typed meanwhile is lost; closing the editor drops them.
            keys, self._pasted_keys = self._pasted_keys or [], None
            self.refresh_completions()
            for key, data in keys:
                self.feed(key, data)
        self.paint()

    def _closes_on_escape(self) -> bool:
        """Whether history search or shown suggestions take the next Esc before the turn does."""
        return self.buffer.search is not None or bool(self._completions)

    def _interrupts_turn(self, key: str) -> bool:
        """Whether `key` (Ctrl+C or Esc) now cancels the running turn, with no edit or open overlay to take it first.

        History search and shown suggestions take only Esc; Ctrl+C cancels the turn behind them.
        """
        return (
            self.interrupts.active
            and not (key == 'escape' and self._closes_on_escape())
            and self._editing is None
            and self.calibration.test is None
            and not self.queue_panel.open
            and not (self.questions.focused or self.questions.routing)
            and all(_edits_draft(held) for held, _ in self._pasted_keys or ())
        )

    def _held_by_paste(self, key: str, data: str) -> bool:
        """Hold a key typed while a paste reads its images; transcript keys and an interrupt of running work pass."""
        if (
            self._pasted_keys is None
            or key in TRANSCRIPT_KEYS
            or (key in ('ctrl-c', 'escape') and self._interrupts_turn(key))
        ):
            return False
        self._pasted_keys.append((key, data))
        return True

    def feed(self, key: str, data: str = '') -> None:
        """Route editing, completion and interrupts without rendering a widget tree."""
        if self._held_by_paste(key, data):
            return
        if self.calibration.feed(key, data, draft=self.buffer):
            self.paint()
            return
        key = self.effective_key(key)
        if key in TRANSCRIPT_KEYS:
            # Leave the draft alone, and the notice unless a drag copied text.
            if self.output.transcript_key(key, data):
                self.notice = 'Copied the selection to the clipboard.'
                self.selected(self.output.selected_spans)
                self.paint()
            return
        bindings = self.bindings()
        if self.queue_panel.feed(key, data, draft=self.buffer, bindings=bindings):
            self.paint()
            return
        width, height = self.console.size
        if (
            self.questions.menu is not None
            and (bindings.action(key) == 'question' or self.questions.focused or self.questions.routing)
            and min(width, height) < 6
        ):
            # Below six rows a question cannot show its choices or routing keys, so no key may act on one unseen.
            self.questions.focused = self.questions.routing = False
            self.notice = 'Enlarge the terminal to review the question; nothing was chosen.'
            self.paint()
            return
        text = self.buffer.text
        if self.questions.feed(
            key, data, draft=self.buffer, bindings=bindings, queue=lambda: self.accept(follow_up=True)
        ):
            if self.buffer.text != text:
                self.refresh_completions()
            self.paint()
            return
        self.notice = ''
        if key != 'escape':
            self._last_escape = None
        if not self._chord(key):
            self._route(key, data)
        self.paint()

    def effective_key(self, key: str) -> str:
        """Map Alt+M to the steer binding and Ctrl+Enter to steer or Enter.

        Windows Terminal sends Ctrl+Enter as Ctrl+J unless it reports modified keys, so Ctrl+J steers there too.
        """
        if key == 'alt-m' or (self.ctrl_enter_steers and key in ('ctrl-enter', 'ctrl-j')):
            return canonical_key(self.bindings().steer)
        return 'enter' if key == 'ctrl-enter' else key

    def key_label(self, action: InputAction) -> str:
        """Name an action's key as hints show it.

        Newline names Ctrl+J, which every terminal can send, and steer names Ctrl+Enter where Ctrl+Enter steers,
        since Ctrl+J steers there too.
        """
        return self.control_hints().hint(action).label

    def control_hints(self) -> ControlHints:
        """The shown session's effective composer controls."""
        return ControlHints(
            context='composer',
            keyboard=self.keyboard_labels(),
            bindings=self.bindings(),
            ctrl_enter_steers=self.ctrl_enter_steers,
        )

    def _set_notice(self, notice: str) -> None:
        self.notice = notice

    def _clear_question_focus(self) -> None:
        self.questions.focused = self.questions.routing = False

    def edit_queue_entry(self, entry: QueuedPrompt) -> None:
        """Use the prerequisite's held-entry lifecycle, retaining the entire earlier composer."""
        if self._editing is not None:
            self.stop_editing()
        self._clear_question_focus()
        # A history search can end an edit and leave the composer set aside; a second edit keeps that composer.
        if self._action_draft is None:
            self._action_draft = self.buffer
        self._shelved_draft = self._action_draft.text
        self._edit(entry)
        self.buffer = PromptBuffer(history=self.buffer.history)
        self.buffer.replace(entry.text)
        self.refresh_completions()

    def restore_action_draft(self) -> None:
        """Finish an explicit queue action without losing the earlier cursor or undo history."""
        if self._action_draft is not None:
            self.buffer, self._action_draft = self._action_draft, None
            self.refresh_completions()

    def _backtab_toggles_plan_mode(self) -> bool:
        return self.toggle_plan_mode is not None and not self._completions

    def _handle_tab(self, *, backwards: bool) -> None:
        if backwards and self._backtab_toggles_plan_mode():
            assert self.toggle_plan_mode is not None
            self.notice = self.toggle_plan_mode()
        else:
            self.complete(backwards=backwards)

    def _input_context(self) -> InputContext:
        question_hint = (
            ' - '.join(
                self.questions.hints(
                    send_label=self.key_label('send'),
                    newline_label=self.key_label('newline'),
                    question_label=self.key_label('question'),
                )
            )
            if self.questions.menu is not None
            else None
        )
        return InputContext(
            bindings=self.bindings(),
            send_route=self.send_route(),
            question_hint=question_hint,
            turn_active=self.interrupts.active,
            editing=self._editing is not None,
            draft_text=self.buffer.text,
            has_queued=bool(self._submissions),
            backtab_toggles_plan_mode=self._backtab_toggles_plan_mode(),
        )

    def send_route(self) -> SendRoute:
        """Whether Send saves, answers, or delivers this draft, and when.

        A held edit keeps its queue slot; older queued entries never change when a new draft is delivered.
        """
        if self._editing is not None:
            return 'save'
        if self.questions.menu is not None:
            return 'question'
        if not self.interrupts.active:
            return 'send'
        if not can_steer(expand_bare_command(self.buffer.text)):
            return 'after-turn'
        return self.busy_delivery()

    def _steers_on_send(self, text: str) -> bool:
        """Whether Send hands this new draft to the active run's next checkpoint rather than queueing it.

        Never while a question or approval waits: Send then answers it or queues a follow-up, as its hint says.
        """
        return (
            self.busy_delivery() == 'next-checkpoint'
            and self.interrupts.active
            and self._editing is None
            and self.questions.menu is None
            and can_steer(expand_bare_command(text))
        )

    def _route(self, key: str, data: str) -> None:
        cycles = key in ('up', 'down') and self._arrows_cycle_completions()
        action = self.bindings().action(key)
        match key:
            case 'ctrl-c':
                self.interrupt()
            case 'escape':
                self.escape()
            case 'ctrl-d':
                self._delete_or_eof()
            case 'ctrl-l':
                # As in Claude Code: a clean screen; the conversation, draft, and queue stay.
                self.output.clear(keep_current=self.interrupts.active)
            case 'paste' | 'ctrl-v' | 'alt-v':
                self.paste(data if key == 'paste' else None)
            case _ if key == 'ctrl-r' or self.buffer.search is not None:
                self.search(key)
            case 'tab' | 'backtab':
                self._handle_tab(backwards=key == 'backtab')
            case _ if action == 'send':
                self.accept()
            case 'ctrl-n':
                self.steer_queued()
            case _ if action == 'steer':
                self.steer_draft() if self.buffer.text.strip() else self.steer_queued()
            case _ if action == 'newline':
                self.buffer.insert('\n')
            case 'up' | 'down' if cycles:
                self.complete(backwards=key == 'up', accept_single=False)
            case 'up' | 'down':
                self.recall(backwards=key == 'up')
            case _:
                self._edit_draft(key)
        if key not in ('tab', 'backtab', 'escape') and not cycles:
            self.refresh_completions()

    def _delete_or_eof(self) -> None:
        """Delete forward in the draft; on an empty draft, end the input stream."""
        if self.buffer.text:
            self.buffer.edit('delete')
        else:
            self.submit(EOFError())

    def toggle_details(self) -> str:
        """Expand or collapse the output of every finished command in the transcript, for Ctrl+O."""
        return 'Showing command output.' if self.output.toggle_details() else 'Hiding command output.'

    def guard_queued_escape(self, *, count: int, seconds: float = QUEUED_ESCAPE_GRACE) -> None:
        """Warn on a single Esc during the first `seconds` of a turn started from the queue after an interrupt."""
        noun = 'message' if count == 1 else 'messages'
        self._escape_guard = (self.clock() + seconds, f'Sending queued {noun}. Press Esc again to cancel.')

    def clear_escape_guard(self) -> None:
        """Remove any active post-interrupt queued-turn Esc guard."""
        self._escape_guard = None

    def _interrupt_from_escape(self) -> None:
        """Cancel the active operation; a repeat press on a visible one says cleanup is still running.

        Within the grace window of a turn started from the queue after an interrupt, one press only warns.
        """
        if self._escape_guard is not None:
            deadline, notice = self._escape_guard
            self._escape_guard = None
            if self.clock() < deadline:
                self.notice = notice
                return
        already = self.interrupts.interrupting and self.interrupts.visible
        cancelled = self.interrupts.cancel(exit_on_repeat=False)
        telemetry.record('prompt interrupt', key='escape', cancelled_turn=cancelled)
        if already:
            stage = self.interrupts.stage
            self.notice = f'{STILL_INTERRUPTING} ({stage})...' if stage else f'{STILL_INTERRUPTING}...'

    def escape(self) -> None:
        """Stop editing a queued prompt or close search or suggestions, then cancel; consecutive idle presses rewind."""
        previous, self._last_escape = self._last_escape, None
        if self._editing is not None:
            self.stop_editing()
        elif self.buffer.search is not None:
            self.search('escape')
        elif self._completions:
            self.dismiss_completions()
        elif self.interrupts.active:
            # A lookup that has shown nothing yet does not take Esc from the turn.
            self._interrupt_from_escape()
        elif self._completion_pending:
            self.dismiss_completions()
        elif not self._submissions:
            now = self.clock()
            if previous is not None and now - previous <= 0.5:
                self.submit(PromptRewind())
            else:
                self._last_escape = now
                self.notice = 'Press Esc again to rewind the conversation.'

    def stop_editing(self) -> None:
        """Return the queued prompt being edited unchanged, or remove it if its draft was cleared.

        Either way the draft from before the recall comes back, as in Claude Code, where Esc on a
        queued prompt being edited ends the edit rather than the turn.
        """
        assert self._editing is not None
        if self.buffer.text.strip():
            self._put_back(self._editing)
        else:
            self._remove_editing()
        self.buffer.search = None
        self.buffer.history_index = None
        if self._action_draft is None:
            self.buffer.replace(self._shelved_draft)
        else:
            self.restore_action_draft()
        self.refresh_completions()

    def _remove_editing(self) -> None:
        """Remove the queued prompt whose draft was cleared, as the hint `Clear it to remove` says."""
        self._drop_editing()
        self.notice = 'Removed the queued message.'
        telemetry.record('prompt submitted', route='discarded queued')

    def restore_draft(self, text: str) -> None:
        """Replace the draft after a rewind, without editing a queued submission."""
        self._end_edit()
        self.buffer.search = None
        self.buffer.history_index = None
        self.buffer.replace(text)
        self.refresh_completions()

    def append_to_draft(self, text: str) -> bool:
        """Append `text` to the prompt draft after any existing text; `False` when the draft is a `!` or `/` line."""
        existing = (self._action_draft or self.buffer).text
        if existing.lstrip().startswith(('!', '/')):
            return False
        if not text:
            return True
        combined = f'{existing.rstrip()}\n\n{text}' if existing.strip() else text
        self.restore_draft(combined)
        return True

    def _arrows_cycle_completions(self) -> bool:
        """Whether Up/Down move through the popup rather than the draft and history.

        A history walk owns the arrows, so recalling a `/command` shows its suggestions
        without trapping the walk on them. Tab picks a suggestion and hands the arrows to
        the popup. Editing recalled text keeps the walk only when it protects a nonempty
        original draft; editing the restored draft ends the walk.
        """
        return bool(self._completions) and (self.buffer.history_index is None or self._selection >= 0)

    def search(self, key: str) -> None:
        """Search history; a picked match is a new prompt, not an edit of a recalled queued one."""
        if self.buffer.search is None:
            self._search_target = self._editing
        self.buffer.edit(key)
        # Cancelling (or finding nothing) leaves the original text, and with it the edit target.
        self._edit(self._search_target if self.buffer.text == self.buffer.search_original else None)
        if self.buffer.search is None and self._editing is None and self._action_draft is not None:
            self._fold_shelved_draft()

    def interrupt(self) -> None:
        """Cancel running work, or else drop the draft and signal the reader.

        Cancelling while a queued prompt is edited ends the edit as Esc does, before the queue runs on.
        """
        cancelled = self.interrupts.cancel()
        telemetry.record('prompt interrupt', key='ctrl-c', cancelled_turn=cancelled)
        if not cancelled:
            self.buffer.replace('')
            self.buffer.search = None
            self._end_edit()
            self.submit(KeyboardInterrupt())
        elif (editing := self._editing) is not None:
            # Only Enter saves an edit: the prompt runs unchanged, or is removed if cleared, as Esc leaves it, and Up
            # finds the edit in history.
            if (edit := self.buffer.text.strip()) and expand_bare_command(edit) != editing.text:
                self.history.append_string(edit)
                self.buffer.history.append(edit)
            self.stop_editing()

    def _chord(self, key: str) -> bool:
        """Consume a chord prefix or its completion; any other second key acts on its own."""
        if key in self.chords:
            self.notice = self.chords[key]()
            return True
        if self._chord_prefix:
            chord, self._chord_prefix = f'{self._chord_prefix} {key}', ''
            if chord in self.chords:
                self.notice = self.chords[chord]()
                return True
            return False
        if any(chord.startswith(f'{key} ') for chord in self.chords):
            self._chord_prefix = key
            return True
        return False

    def accept(self, *, follow_up: bool = False, keep_position: bool = False) -> None:
        """Accept a completion, route a pending question, or steer or queue the nonempty draft."""
        if self._selection >= 0:
            item = self._completions[self._selection]
            if self.buffer.text[self._completion_start(item) : self.buffer.cursor] != item.text:
                self.accept_completion()
                return
            # The highlighted command is already typed in full, so Enter runs it.
            self.dismiss_completions()
        if (
            not follow_up
            and self._editing is None
            and input_kind(self.buffer.text) == 'prompt'
            and self.questions.route(self.buffer)
        ):
            return
        text = self.buffer.text.strip()
        if not follow_up and not keep_position and text and self._steers_on_send(text):
            self._steer_or_queue(text)
            return
        # The prompt being edited is out of the queue: each outcome below returns it or leaves it out.
        target, self._editing = self._editing, None
        if not text and target is None:
            self._accept_empty()
            return
        recalled = self.buffer.history_index is not None
        self.buffer.reset()
        if target is not None and self._action_draft is None:
            # Every way out of an edit brings back the draft set aside to make it, as Esc does.
            self.buffer.replace(self._shelved_draft)
            self.refresh_completions()
        if target is not None and not text:
            self.queue_changed()
            telemetry.record('prompt submitted', route='discarded queued')
            self.restore_action_draft()
            return
        command = expand_bare_command(text)
        if target is not None and command == target.text:
            self._put_back(target)
            self.restore_action_draft()
            return
        self.output.view.follow()
        self.history.append_string(text)
        self.buffer.history.append(text)
        route = self._deliver(command, recorded=text, target=target)
        self.restore_action_draft()
        telemetry.record('prompt submitted', route=route, recalled=recalled, **_submission(command, self.commands))

    def _accept_empty(self) -> None:
        if self.on_empty_enter is not None and self.on_empty_enter():
            self.wake()

    def _deliver(self, command: str, *, recorded: str, target: QueuedPrompt | None) -> str:
        """Run, rewrite, or queue an accepted draft, returning the route telemetry records."""
        if self.run_now is not None and self.run_now(command):
            if target is not None:
                self.queue_changed()
            return 'run now'
        if target is not None:
            target.text, target.recorded = command, recorded
            self._put_back(target)
            self.queue_changed()
            return 'edited queued'
        route = 'queued' if self.interrupts.active else 'submitted'
        self._enqueue(QueuedPrompt(command, recorded=recorded))
        return route

    def _edit_draft(self, key: str) -> None:
        """Edit the draft, keeping the cursor after a shell draft's hidden prefix and deletions after its bangs."""
        _, bangs, skip = _shell_prefix(self.buffer.text)
        if key == 'backspace' and self.buffer.cursor == skip > bangs:
            # The hidden whitespace goes with the bang before it: one press leaves the mode, or steps `!!` down to `!`.
            self.buffer.replace_range(bangs - 1, skip, '', group='backspace')
        else:
            self.buffer.edit(key, floor=bangs if key in _KILL_KEYS else skip)

    def recall(self, *, backwards: bool) -> None:
        """Walk queued prompts, newest first, before command history.

        The queue holds the most recent input, so Up reaches it before older history, as in
        shell history. A recalled queued prompt leaves the queue while it is edited, and keeps its
        place: Enter puts it back rewritten, Esc unchanged, and clearing the draft removes it.
        """
        if self.buffer.history_index is None:
            self._recall_queue = self.queued_prompts()
            self._recall_target = self._editing
            if self._editing is None:
                self._shelved_draft = self.buffer.text
        self.buffer.vertical(
            backwards=backwards,
            queued=tuple(entry.text for entry in self._recall_queue),
            recorded=tuple(entry.recorded for entry in self._recall_queue),
            floor=_shell_prefix(self.buffer.text)[2],
        )
        offset = self.buffer.recall_offset
        if offset == 0:
            self._edit(self._recall_target)
        elif offset is not None:
            self._edit(self._recall_queue[offset] if -offset <= len(self._recall_queue) else None)

    def _steered(self, text: str) -> bool:
        """Hand prompt text to the active run; commands and shell lines never steer."""
        command = expand_bare_command(text)
        return self.steer is not None and can_steer(command) and self.steer(command)

    def _steered_and_followed(self, text: str) -> bool:
        """Steer as `_steered` does, then show the response, as steering the draft does."""
        if steered := self._steered(text):
            self.output.view.follow()
        return steered

    def steer_draft(self) -> None:
        """Deliver the draft with the other timing than Send: after the turn where Send steers, else to the active run.

        A draft that cannot steer is taken as Send would take it; one the active run refuses is queued after the turn.
        """
        text = self.buffer.text.strip()
        if self._steers_on_send(text):
            # Send steers this draft, so this key is the explicit follow-up after the turn.
            self.accept(follow_up=True, keep_position=True)
        elif self._steered(text):
            self.finish_steering(text)
        elif self.interrupts.active and can_steer(expand_bare_command(text)):
            self._queue_refused()
        else:
            self.accept()

    def _steer_or_queue(self, text: str) -> None:
        """Hand the draft to the active run's next checkpoint, or queue it after the turn when the run refuses it."""
        if self._steered(text):
            self.finish_steering(text)
        else:
            self._queue_refused()

    def _queue_refused(self) -> None:
        """Queue a draft the active run did not take as a follow-up after the turn, saying why until the turn ends.

        That is the earliest delivery left; the draft is never held for a choice or dropped. A held edit keeps its slot.
        """
        notice = AFTER_RUN if self.run_ending() else NOT_ACCEPTING
        self.accept(follow_up=True, keep_position=True)
        self.notice = notice

    def finish_steering(self, text: str) -> None:
        """Consume a draft only after native steering accepted it, restoring any earlier composer."""
        # The steered text may be an edit of a queued prompt, which then no longer waits for its own turn.
        edited = self._editing is not None
        self._drop_editing()
        # Steered text joins the running turn, so show its response, as submitting does.
        self.output.view.follow()
        self.history.append_string(text)
        self.buffer.history.append(text)
        self.buffer.reset()
        if edited and self._action_draft is None:
            # As every other way out of an edit, steering it brings back the draft set aside by Up.
            self.buffer.replace(self._shelved_draft)
            self.refresh_completions()
        self.restore_action_draft()
        telemetry.record('prompt steer', steered=True, source='draft')

    def steer_queued(self) -> None:
        """Promote the oldest follow-up without bypassing commands, shell lines, or control signals."""
        if not self._submissions or self.steer is None:
            return
        head = self._submissions[0]
        if not isinstance(head, QueuedPrompt) or not self._steered(head.text):
            telemetry.record('prompt steer', steered=False, source='queue')
            return
        self.output.view.follow()
        self._discard(head)
        telemetry.record('prompt steer', steered=True, source='queue')

    def complete(self, *, backwards: bool, accept_single: bool = True) -> None:
        """Cycle suggestions, accepting a sole candidate immediately, or look them up if none are shown."""
        if self._completion_pending:
            return
        if not self._completions:
            # Escape dismissed the popup (or nothing was looked up yet): Tab asks again.
            self.refresh_completions()
        elif len(self._completions) == 1 and accept_single:
            self._selection = 0
            self.accept_completion()
        else:
            self._selection = (
                len(self._completions) - 1
                if backwards and self._selection < 0
                else (self._selection + (-1 if backwards else 1)) % len(self._completions)
            )

    def accept_completion(self) -> None:
        """Apply the selected Termflow completion to its original prefix."""
        item = self._completions[self._selection]
        telemetry.record(
            'completion accepted',
            source='command' if is_command_input(self.buffer.text) else 'path',
            candidates=len(self._completions),
        )
        self.buffer.replace_range(self._completion_start(item), self.buffer.cursor, item.text)
        self.dismiss_completions()

    def _completion_start(self, item: Completion) -> int:
        """Where the fragment `item` replaces begins in the draft."""
        return max(0, self.buffer.cursor + item.start_position)

    def dismiss_completions(self) -> None:
        """Close the popup and invalidate any in-flight lookup."""
        self._completions = []
        self._selection = -1
        self._completion_pending = False
        self._completion_revision += 1
        self._completion_error = ''

    def refresh_completions(self) -> None:
        """Compute file/command suggestions off the input loop, ignoring stale results."""
        self._selection = -1
        self._completion_revision += 1
        self._completion_error = ''
        self._completion_pending = bool(self.buffer.text) and self.buffer.search is None
        # Retain the displayed rows until their replacements arrive. Removing
        # them here makes the terminal band shrink and grow on every key.
        if not self._completion_pending:
            self._completions = []
        self._complete.set()

    async def completion_loop(self) -> None:
        """Keep optional completion providers from blocking or terminating the shell."""
        while True:
            await self._complete.wait()
            self._complete = anyio.Event()
            text, cursor = self.buffer.text, self.buffer.cursor
            revision = self._completion_revision
            if not self._completion_pending:
                continue
            error = ''
            items: list[Completion] = []
            async with self._completion_owner:
                with anyio.CancelScope() as scope:
                    self._completion_scope = scope
                    try:
                        items = await self._completion_worker.run(
                            lambda: list(
                                islice(
                                    self.commands.get_completions(
                                        Document(text, cursor), CompleteEvent(text_inserted=True)
                                    ),
                                    100,
                                )
                            ),
                        )
                    except Exception as exc:  # noqa: BLE001 -- optional suggestions must not end a session.
                        error = f'Completion unavailable: {exc}'
                    finally:
                        self._completion_scope = None
                if scope.cancel_called:
                    continue
            if revision == self._completion_revision and (text, cursor) == (self.buffer.text, self.buffer.cursor):
                self._completion_pending = False
                self._completion_error = error
                self._completions = items
                self._selection = 0 if items and self._highlights_best_match(text[:cursor]) else -1
                self.paint()

    def _highlights_best_match(self, typed: str) -> bool:
        """Whether the first suggestion starts highlighted, as if Tab had picked it.

        Only while a command name is typed, where the registry ranks the best match first.
        Argument candidates keep their provider's order, so Enter still submits a typed
        argument, and a history walk keeps the arrows (see `_arrows_cycle_completions`).
        """
        return (
            self.buffer.history_index is None and is_command_input(typed) and not any(char.isspace() for char in typed)
        )

    def input_control_frame(self, *, width: int, height: int) -> tuple[str, ...] | None:
        """Render explicit key testing or queue actions without a second input owner."""
        if (rows := self.calibration.frame(width=width, height=height)) is not None:
            return rows
        if self.questions.focused or self.questions.routing:
            rows = self.questions.rows(
                width=width,
                height=height,
                send_label=self.key_label('send'),
                newline_label=self.key_label('newline'),
                question_label=self.key_label('question'),
            )
            # Choices or routing keys the composer frame would cut take the frame, so no key acts on a hidden row.
            if len(rows) > height - 6 - (self._editing is not None):
                return rows[: max(1, height - 2)]
        return self.queue_panel.frame(draft=self.buffer, width=width, height=height)

    def frame(self) -> tuple[str, ...]:
        """Build the reserved rows; transcript contents are deliberately absent."""
        width, height = self.console.size
        width, height = max(1, width), max(2, height)
        muted, reset = theme.sgr(theme.MUTED), '\x1b[0m'
        controls = self.input_control_frame(width=width, height=height)
        if controls is not None:
            return controls
        if width < 6 or height < 6 + (self._editing is not None):
            self._panel_shown = False
            return tuple(self.buffer.rows(width=width, limit=1))
        # `paint` keeps `height - 2` rows; the title, one draft row, the rule, and the footer need four.
        room = height - 6
        limit = max(1, height // 6)
        question_rows = list(
            self.questions.rows(
                width=width,
                height=height,
                send_label=self.key_label('send'),
                newline_label=self.key_label('newline'),
                question_label=self.key_label('question'),
            )
        )
        panel = [truncate(row, width) + reset for row in self.panel(self.spinner().frame(self.clock()))]
        if question_rows:
            panel = [*question_rows, *panel]
        self._panel_shown = bool(panel)
        rows = _capped(
            panel,
            limit=max(limit, len(question_rows)),
            room=room - (self._editing is not None),
            more=muted + '+{} more' + reset,
        )
        # Only checkpoint delivery has two timings for a preview to tell apart.
        timing = ' (after turn)' if self.busy_delivery() == 'next-checkpoint' else ''
        queued = [
            muted
            + truncate(
                f'{"Command" if is_command_input(entry.text) else "Follow-up"}{timing}: '
                f'{" ".join(terminal_text(entry.text).split())}',
                width,
            )
            + reset
            for entry in self.runnable_prompts()
        ]
        if self._editing is not None:
            # Keep the non-runnable state visible even when the queue preview is capped.
            rows.insert(0, muted + truncate("Editing - won't send while you edit it", width) + reset)
        rows += _capped(queued, limit=limit, room=room - len(rows), more=muted + '+{} more queued' + reset)
        # The pinned row only takes a spare row: `paint` keeps `height - 2` rows, and the title,
        # one draft row, the rule, and the footer come first.
        pinned = self.pinned() if height - len(rows) - 6 >= 1 else ''
        inner = max(1, height - len(rows) - 5 - bool(pinned))
        rows.extend(self._composer_rows(width=width, height=height, inner=inner, muted=muted))
        if pinned:
            rows.append(truncate(pinned, width) + reset)
        rows.append(muted + truncate(self._footer(width, muted=muted), width) + reset)
        # Hints use spare space, without displacing the draft, pinned status, or pending work. Until an input
        # setting changes, they show only while a question waits in the composer.
        if len(rows) < height - 2 and (self.input_changed() or self.questions.menu is not None):
            rows.insert(-1 - bool(pinned), muted + self.input_hint(width=width) + reset)
        return tuple(rows)

    def _composer_rows(self, *, width: int, height: int, inner: int, muted: str) -> list[str]:
        """Top rule, draft with prompt/shell marker, completion popup, and bottom rule."""
        reset = '\x1b[0m'
        prefix, _, skip = _shell_prefix(self.buffer.text)
        shell_mode = bool(prefix)
        rule_color = theme.sgr(theme.SHELL) if shell_mode else muted
        title = self._working_title(width, muted=rule_color) if self.interrupts.visible else ''
        rows = [rule_color + title + '─' * max(0, width - visible_length(title)) + reset]
        # The box has no side borders: the draft and the suggestions are rows between the top and
        # bottom rules, so no row can drift out of alignment with the corners. The draft wraps
        # narrower by the marker plus one space (`❯ `, `! `, or `!! `) on its first row shown
        # (a tall draft scrolls to the cursor, and the marker stays visible) and an indent on the rest.
        popup_want = min(6, len(self._completions))
        marker = prefix or '❯'
        marker_width = len(marker) + 1
        draft = self.buffer.rows(
            width=max(1, width - marker_width),
            limit=max(1, min(height // 3, inner - popup_want)),
            skip=skip,
        )
        accent = theme.sgr(theme.ACCENT)
        marker_color = theme.sgr(theme.SHELL) if shell_mode else accent
        rows.append(f'{marker_color}{marker}{reset} {draft[0]}')
        rows.extend(map((' ' * marker_width + '{}').format, draft[1:]))
        popup_limit = max(0, min(6, len(self._completions), inner - len(draft)))
        start = max(0, self._selection - popup_limit + 1)
        for index, item in enumerate(self._completions[start : start + popup_limit], start=start):
            line = truncate(
                ' '.join(terminal_text(f'{item.display or item.text}  {item.display_meta or ""}').split()), width
            )
            rows.append((accent if index == self._selection else muted) + line + reset)
        rows.append(
            self._bottom_rule(
                width, shell_mode=shell_mode, interactive=prefix == '!!', rule_color=rule_color, muted=muted
            )
        )
        return rows

    def _bottom_rule(self, width: int, *, shell_mode: bool, interactive: bool, rule_color: str, muted: str) -> str:
        """The rule below the draft: shell-mode hint when in shell mode, else the session's steering status."""
        reset = '\x1b[0m'
        if not shell_mode:
            # Use the session's current delivery state, not a notice that survives until the next key.
            status = truncate(self.steering_status(), width)
            return muted + status + '─' * max(0, width - visible_length(status)) + reset
        workspace_raw, is_local = self.shell_workspace()
        workspace = ' '.join(terminal_text(workspace_raw, keep='').split())
        if interactive and not is_local:
            head = '─ shell mode (terminal)'
            candidates = [
                f'not available in {workspace} · Backspace to exit',
                f'not available in {workspace}',
                'not available here',
                '',
            ]
        elif interactive:
            head = '─ shell mode (terminal)'
            candidates = [
                'runs on this machine · output not saved · Backspace to exit',
                'runs on this machine · output not saved',
                'output not saved · Backspace to exit',
                'Backspace to exit',
                '',
            ]
        else:
            head = '─ shell mode'
            candidates = [
                f'runs in {workspace} · output saved for the next prompt · Backspace to exit',
                f'runs in {workspace} · Backspace to exit',
                f'runs in {workspace}',
                '',
            ]
        label = truncate(f'{head} ', width)
        for detail in candidates:
            candidate = f'{head} · {detail} ' if detail else f'{head} '
            if visible_length(candidate) <= width:
                label = candidate
                break
        if label.startswith(head):
            styled = f'{rule_color}{head}{reset}{muted}{label[len(head) :]}{reset}'
        else:
            styled = f'{rule_color}{label}{reset}'
        return styled + rule_color + '─' * max(0, width - visible_length(label)) + reset

    def _working_title(self, width: int, *, muted: str) -> str:
        """The rule above the draft while work runs: the animation, its time, and the keys that act on it.

        The first of the candidate rows that fits wins; a draft's own keys outrank the Esc hint and the time.
        """
        interrupting = self.interrupts.interrupting
        head = '─ Interrupting ' if interrupting else '─ Working '
        glyph, reset = self.spinner().frame(self.clock()), '\x1b[0m'
        candidates = self._interrupting_title_candidates() if interrupting else self._working_title_candidates()
        title = truncate(head + glyph, width)
        for parts in candidates:
            candidate = f'{head}{glyph} {" · ".join(parts)} '
            if visible_length(candidate) <= width:
                title = candidate
                break
        if title.startswith(head + glyph):
            title = f'{head}{theme.sgr(theme.ACCENT)}{glyph}{reset}{muted}{title[len(head + glyph) :]}'
        return title

    def _interrupting_title_candidates(self) -> list[list[str]]:
        """Candidate fragments for the Interrupting rule; names the cleanup stage once it passes a second."""
        elapsed = format_duration(self.interrupts.elapsed)
        stage = self.interrupts.stage if self.interrupts.interrupted_elapsed >= 1.0 else ''
        detail = [elapsed, stage] if stage else [elapsed]
        if self._editing is not None:
            keys = self.working_keys()
            stop_editing = self.control_hints().hint('stop-editing').render(separator=' to ')
            return [[*detail, *keys], keys, [stop_editing]]
        if keys := self.working_keys():
            return [[*detail, *keys], [elapsed, *keys], keys, *([[stage]] if stage else ()), [elapsed]]
        return [detail, [stage], [elapsed]] if stage else [detail]

    def _working_title_candidates(self) -> list[list[str]]:
        """Candidate fragments for the Working rule while work runs normally."""
        controls = self.control_hints()
        interrupt = controls.hint('interrupt').render(separator=' to ')
        stop_editing = controls.hint('stop-editing').render(separator=' to ')
        elapsed = format_duration(self.interrupts.elapsed)
        if self._editing is not None:
            # Esc stops the edit rather than interrupting, so the edit's keys replace the Esc hint.
            keys = self.working_keys()
            return [[elapsed, *keys], keys, [stop_editing]]
        # Esc closes the search or suggestions first, so the Esc hint waits until they close. Esc, unlike
        # Ctrl+C, never counts toward the double press that quits.
        esc = [] if self._closes_on_escape() else [interrupt]
        # Queue and steer hints only matter once there is something to send.
        keys = self.working_keys()
        if not keys:
            return [[elapsed, *esc], esc] if esc else [[elapsed]]
        candidates = [[elapsed, *esc, *keys], [elapsed, *keys], keys, *([esc] if esc else [])]
        # History search takes Ctrl+N as a search key, so the steer hint shows only outside it.
        if self.queued_messages and self.questions.menu is None and self.buffer.search is None:
            # Ctrl+N is the first hint to give way when the row is full.
            candidates.insert(0, [elapsed, *esc, *keys, controls.hint('steer-next').render(separator=' to ')])
        return candidates

    def working_keys(self) -> list[str]:
        """The working title's keys: queue edits and question routing come before generic sending.

        After-turn delivery keeps "Enter to queue"; otherwise Send and the steer key name their timing.
        """
        send = self.key_label('send')
        if self._editing is not None:
            return [
                f'{send} to save',
                self.control_hints().hint('stop-editing').render(separator=' to '),
                'Clear it to remove',
            ]
        if self.questions.menu is not None:
            return self.questions.hints(
                send_label=send, newline_label=self.key_label('newline'), question_label=self.key_label('question')
            )
        if not (self.queued_messages or self.buffer.text.strip()):
            return []
        steer = self.key_label('steer')
        if self.send_route() == 'next-checkpoint':
            return [f'{send} to send at next checkpoint', f'{steer} to queue after turn']
        action = 'queue' if self.busy_delivery() == 'after-turn' else 'queue after turn'
        return [f'{send} to {action}', f'{steer} to steer']

    def input_hint(self, *, width: int | None = None) -> str:
        """Keep effective controls discoverable without truncating notices or model status."""
        send, newline = self.key_label('send'), self.key_label('newline')
        hints: list[str]
        if self._editing is not None:
            steer = self.key_label('steer')
            stop = self.control_hints().hint('stop-editing', 'Stop editing').render(separator=': ')
            hints = [f'{send}: Save/requeue', stop, f'{steer}: Steer/send', 'Clear to remove']
        elif self.questions.menu is not None:
            hints = self.questions.hints(
                send_label=send, newline_label=newline, question_label=self.key_label('question')
            )
        elif self.queued_messages:
            hints = [
                f'{self.key_label("queue")} Queue: Edit / Remove / Steer / Delivery',
                f'{newline} newline',
                '/input setup',
            ]
        else:
            hints = [
                f'{send}: {describe_send_route(self.send_route())}',
                f'{self.key_label("queue")} Delivery',
                f'{newline} newline',
                '/input',
            ]
        return ' - '.join(hints) if width is None else fit_hints(hints, width=width)

    def _footer(self, width: int, *, muted: str) -> str:
        """The bottom row: the history search, or else a notice or the toolbar, with the queue's length."""
        if self.buffer.search is not None:
            return f'reverse-i-search: {self.buffer.search}'
        notice = self.notice or self.images.notice or self._completion_error
        queued = ''
        # The count is of what can run, so a prompt being edited is not in it.
        if (runnable := self.runnable_prompts()) and (
            self.queue_in_toolbar is None or (notice and self.queue_in_toolbar())
        ):
            queued = f'{muted} | queued: {len(runnable)}'
        footer = (
            ' '.join(terminal_text(notice).split())
            if notice
            else ''.join((theme.sgr(style) if style else muted) + _toolbar_text(text) for style, text in self.toolbar())
        )
        # Cut the notice or toolbar, not the queue count after it.
        footer = truncate(footer, max(0, width - visible_length(queued)))
        # A cut can drop a link's end, which would link the rest of the row.
        return footer + (LINK_END if LINK_START in footer else '') + queued

    def paint(self) -> None:
        """Draw only when the editor owns the terminal."""
        if self._opened and not self._suspended:
            self.output.paint(self.frame())
            self._painted_at = self.clock()
            self._painted_size = self.console.size

    def tick(self) -> float:
        """Repaint for status changes when due, returning the seconds until the next tick.

        Every `ANIMATED_REPAINT` seconds while a turn runs, the panel shows forks or tasks, or for
        `IDLE_REPAINT` after either; `IDLE_REPAINT` seconds after the last frame otherwise. A spinner
        faster than that gets a repaint per frame, but only while it shows.
        The paste-error deadline also caps the wait; expiry repaints an unsuspended editor through this
        existing loop, without adding periodic polling.
        """
        now = self.clock()
        if self.interrupts.visible or self._panel_shown:
            self._animated_at = now
        expired = self.images.expire_notice()
        if not self._suspended and (
            expired
            or now - self._animated_at < IDLE_REPAINT
            or now - self._painted_at >= IDLE_REPAINT
            # Hosts without SIGWINCH find a resize only here.
            or self.console.size != self._painted_size
        ):
            self.paint()
        else:
            # Output written too soon after the last frame waits for this, idle or not.
            self.output.refresh()
        if self.interrupts.visible:
            return min(ANIMATED_REPAINT, self.spinner().interval, self.images.notice_remaining())
        # The frame just painted may have found the panel's first fork or task.
        if self._panel_shown or now - self._animated_at < IDLE_REPAINT:
            return min(ANIMATED_REPAINT, self.images.notice_remaining())
        due = self._painted_at + IDLE_REPAINT - now
        # A menu owning the screen leaves the last frame behind; nothing is due until it closes.
        return min(due if due > 0 else IDLE_REPAINT, self.images.notice_remaining())

    def _resume(self) -> None:
        self._suspended -= 1
        if self._suspended == 0:
            self.refresh_completions()
            self.paint()
            self.keys.start()

    @property
    def stepped_aside(self) -> int:
        """How many menus, dialogs or commands hold the editor suspended now."""
        return self._suspended

    @asynccontextmanager
    async def suspended(self) -> AsyncGenerator[None]:
        """Hand input and terminal margins to a menu without losing the draft."""
        self._suspended += 1
        if self._suspended > 1:
            try:
                yield
            finally:
                self._resume()
            return
        self._last_escape = None
        self.keys.stop()
        self.dismiss_completions()
        if self._completion_scope is not None:
            self._completion_scope.cancel()
        try:
            async with self._completion_owner:
                await self.output.drain()
                self.output.release(turn_running=self.interrupts.active)
                yield
        finally:
            self._resume()

    @asynccontextmanager
    async def opened(self) -> AsyncGenerator[None]:
        """Scope keyboard, resize/status polling and output ownership to the shell."""

        async def refresh() -> None:
            while True:
                with anyio.move_on_after(self.tick()):
                    await self._animate.wait()
                self._animate.clear()

        loop = asyncio.get_running_loop()

        def resized() -> None:
            self.output.resize_notice()
            self.paint()

        original = self.console.file
        self._opened = True
        self.console.file = self.output
        try:
            with (
                # The handler can interrupt a paint holding the surface's lock in this same thread.
                resize_notifications(lambda: loop.call_soon_threadsafe(resized)),
                holding_output(self.output.held),
                keyboard_hints(lambda: self.keyboard_labels()),
            ):
                self.paint()
                self.keys.start()
                async with anyio.create_task_group() as tasks:
                    tasks.start_soon(refresh)
                    tasks.start_soon(self.completion_loop)
                    try:
                        yield
                        await self.output.drain()
                    finally:
                        tasks.cancel_scope.cancel()
        finally:
            self._opened = False
            if self._paste is not None:
                self._paste.cancel()
            self._pasted_keys = None
            self.keys.stop()
            self._completion_worker.close()
            self.console.file = original
            self.output.restore()


def _shell_prefix(text: str) -> tuple[str, int, int]:
    """`(marker, bangs, skip)` matching `shell_command(text)`, or `('', 0, 0)`.

    `bangs` ends the last `!`; `skip` also hides the whitespace before the command once one follows, so a bare `! `
    still shows its space.
    """
    stripped = text.lstrip()
    if not stripped.startswith('!'):
        return '', 0, 0
    first_end = len(text) - len(stripped) + 1
    after_first = text[first_end:].lstrip()
    marker, bangs = ('!!', len(text) - len(after_first) + 1) if after_first.startswith('!') else ('!', first_end)
    command = text[bangs:].lstrip()
    return marker, bangs, len(text) - len(command) if command else bangs


def _capped(rows: list[str], *, limit: int, room: int, more: str) -> list[str]:
    """Up to `limit` rows plus a `more` count for the rest, never taller than `room`."""
    if len(rows) <= min(limit, room):
        return rows
    if room <= 0:
        return []
    shown = rows[: min(limit, room - 1)]
    return [*shown, more.format(len(rows) - len(shown))]


def _submission(text: str, commands: Commands) -> dict[str, telemetry.Attribute]:
    """What kind of input was submitted, its length, and, for a prompt the sink records content of, its text.

    Only a prompt's text is recorded, as `prompt`, since agent spans already carry it. A `!` line never reaches
    the agent and can hold a secret such as `!export KEY=...`, so it records only its kind and length. A command
    records only its registered name, never its arguments: any plugin can add a command, and arguments such as
    `/plugins add` settings JSON or an MCP server's headers can hold a secret Pax cannot recognize.
    """
    kind = input_kind(text)
    if kind == 'command':
        name = text.split(maxsplit=1)[0].removeprefix('/')
        return {'kind': kind, 'command': name if name in commands else 'unknown', 'chars': len(text)}
    if kind == 'shell':
        return {'kind': kind, 'chars': len(text)}
    return {'kind': kind, 'chars': len(text), **telemetry.prompt_text(text)}


def _toolbar_text(text: str) -> str:
    """One toolbar fragment on one row; a link becomes an OSC 8 hyperlink, which a click opens on either screen."""
    shown = ' '.join(terminal_text(text).splitlines())
    return hyperlink(shown, url=text.url) if isinstance(text, LinkText) else shown


_DRAFT_EDIT_KEYS = frozenset({'backspace', 'delete', 'left', 'right', 'home', 'end'})
_KILL_KEYS = frozenset({'ctrl-u', 'ctrl-w', 'alt-backspace'})


def _edits_draft(key: str) -> bool:
    """Whether a key only edits the draft, so replaying it later cannot change which widget takes Esc.

    No such key can be bound to an input action or start a chord.
    """
    return (len(key) == 1 and key.isprintable()) or key in _DRAFT_EDIT_KEYS
