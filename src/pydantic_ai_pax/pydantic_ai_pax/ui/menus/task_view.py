"""`/tasks`: a live view of this conversation's sub-agents, built on `termflow.live`.

A sidebar lists the tasks, the transcript follows the selected one as it streams, and the input steers it.
"""

import asyncio
import time
from bisect import bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from io import StringIO
from itertools import accumulate
from textwrap import wrap
from typing import Literal

import anyio
from rich.cells import get_character_cell_size
from termflow.live import (
    KeyEvent,
    KeyState,
    LiveApp,
    LiveConsole,
    MarkdownView,
    Rect,
    Region,
    TextLog,
    Widget,
    Window,
    hsplit,
    vsplit,
)
from termflow.live.console import default_console_io
from termflow.tui.keys import Key
from termflow.tui.terminal import terminal_size

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequestPart,
    ModelResponsePart,
    NativeToolCallPart,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai_harness.sub_agents import DelegationTask, ParentMessagePart, SavedTaskProblem
from pydantic_ai_harness.sub_agents._errors import error_summary_line
from pydantic_ai_pax.config.input_bindings import key_label
from pydantic_ai_pax.plugins import TaskInfo
from pydantic_ai_pax.runtime.tasks import BackgroundToolRecord, Tasks, is_undelivered_report, task_tree
from pydantic_ai_pax.ui.control_hints import ControlHints, fit_hints
from pydantic_ai_pax.ui.menus.menu_worker import run_worker, worker_stopping
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.duration import format_duration
from pydantic_ai_pax.ui.rendering.history import prompt_text
from pydantic_ai_pax.ui.rendering.native_tool_calls import native_call
from pydantic_ai_pax.ui.rendering.rendering import markdown_style
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

Action = Literal['steer', 'prompt', 'stop', 'background', 'resume']

_NEEDS: dict[Action, str] = {
    'steer': 'running',
    'stop': 'running',
    'background': 'running',
    'prompt': 'finished',
    'resume': 'finished',
}
_TASK_CONTROLS = ControlHints(context='tasks')
_KEYS: dict[str, Action] = {
    _TASK_CONTROLS.hint('task-stop').keys[0]: 'stop',
    _TASK_CONTROLS.hint('task-background').keys[0]: 'background',
    _TASK_CONTROLS.hint('task-resume').keys[0]: 'resume',
}
_MOVES = {Key.UP: -1, Key.DOWN: 1}
_SPINNER = '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'
_SETTLED = {'ok': ('✓', theme.SUCCESS), 'cancelled': ('■', theme.WARNING)}
_RESET = '\x1b[0m'
_FPS = 20.0
_REFRESH = 0.25
"""Seconds between snapshots of the tasks."""
_TAIL = 8_000
"""Characters of transcript kept on screen, in whole blocks; Markdown is rendered again whenever it changes."""
_SIDEBAR = 34
_MIN_WIDTH = 72
"""Columns below which the sidebar gives its space to the transcript."""
_MIN_HEIGHT = 20
"""Rows below which the activity log gives its space to the sidebar."""
_STATUS_EDGES = 14
"""Status bar columns that are neither its title nor its hints: the gaps around them and the frame rate."""


@dataclass(frozen=True, kw_only=True)
class Row:
    """One task in the sidebar: its depth under the task that started it, its record, and how plugins see it."""

    depth: int
    task: DelegationTask
    info: TaskInfo
    undelivered: bool = False


@dataclass(frozen=True, kw_only=True)
class ToolRow:
    """One backgrounded tool call in the sidebar."""

    tool: BackgroundToolRecord
    depth: int = 0


InspectorRow = Row | ToolRow


def _row_id(row: InspectorRow) -> str:
    return row.tool.id if isinstance(row, ToolRow) else row.task.id


def _row_status(row: InspectorRow) -> Literal['running', 'finished']:
    return row.tool.status if isinstance(row, ToolRow) else row.info.status


def _row_state(row: InspectorRow) -> str:
    return (row.tool.outcome or row.tool.status) if isinstance(row, ToolRow) else (row.info.outcome or row.info.status)


def _row_started_at(row: InspectorRow) -> datetime:
    return datetime.fromtimestamp(row.tool.started_at, UTC) if isinstance(row, ToolRow) else row.info.started_at


def task_rows(tasks: Tasks) -> list[Row]:
    """This conversation's tasks as a tree, each with the text it is streaming."""
    snapshots = tasks.snapshots()
    by_id = {task.id: task for task in snapshots}
    return [
        Row(depth=depth, task=task, info=tasks.info(task), undelivered=is_undelivered_report(task, by_id))
        for depth, task in task_tree(snapshots)
    ]


def inspector_rows(tasks: Tasks) -> list[InspectorRow]:
    """This conversation's delegated tasks followed by its backgrounded tool calls."""
    return [*task_rows(tasks), *(ToolRow(tool=record) for record in tasks.tool_records())]


def tool_blocks(tool: BackgroundToolRecord) -> list[str]:
    """Markdown status summary for a backgrounded tool call in `/tasks`."""
    name = terminal_text(tool.tool_name, keep='')
    short_id = terminal_text(tool.call_id[:8], keep='')
    end = time.time() if tool.finished_at is None else tool.finished_at
    elapsed = format_duration(end - tool.started_at, started_at=tool.started_at)
    if tool.status == 'running':
        status = f'running in background ({elapsed})'
        note = 'Its result will arrive automatically when it finishes. Press Ctrl+X to stop it.'
    else:
        status = f'{tool.outcome or tool.status} ({elapsed})'
        note = 'Backgrounded tool calls cannot be steered, prompted, or resumed.'
    return [f'**Tool:** `{name}` `[{short_id}]`', f'**Status:** {status}', note]


async def perform(tasks: Tasks, action: Action, task_id: str, text: str = '') -> str:
    """Do `action` on a task or backgrounded tool call and say what happened.

    `text` is the message a steer or prompt carries.

    Raises:
        LookupError: this conversation has no such task or tool call.
        ValueError: the task finished before it could read a steer, or cannot do `action`.
    """
    label = terminal_text(task_id[:8], keep='')
    if action == 'stop':
        await tasks.stop(task_id)
        return f'Stopped {label}.'
    if tasks.is_tool(task_id):
        raise ValueError(f'Tool call {label} does not support {action}.')
    if action == 'background':
        tasks.background(task_id)
        return f'Backgrounded {label}.'
    if action == 'resume':
        await tasks.resume(task_id)
        return f'Resuming {label}.'
    if action == 'prompt':
        await tasks.prompt(task_id, text)
        return f'Prompted {label}.'
    if not tasks.steer(task_id, text):
        raise ValueError(f'{label} finished before it could read that.')
    return f'Steered {label}.'


def _undelivered_notice(task: DelegationTask, *, undelivered: bool) -> str | None:
    if not undelivered:
        return None
    if task.parent_id is not None:
        return '*Report not yet delivered: resume its parent task to deliver it.*'
    return '*Report not yet delivered to the parent conversation.*'


def _settled_output_block(
    task: DelegationTask, parts: Sequence[ModelRequestPart | ModelResponsePart], *, undelivered: bool
) -> str | None:
    if task.status != 'finished' or not task.output:
        return None
    if task.outcome != 'ok':
        return f'**{task.outcome}:** {task.output}'
    if undelivered and not any(isinstance(part, TextPart) for part in parts):
        return task.output
    return None


def transcript_blocks(
    task: DelegationTask, messages: Sequence[ModelMessage] | None = None, *, undelivered: bool = False
) -> list[str]:
    """`task`'s conversation as Markdown blocks: what it was told, quoted, what it said, and its tool calls as code.

    `messages` is its history when `task` doesn't hold it, as a settled task's owner keeps that on disk.
    """
    parts = [part for message in (task.messages if messages is None else messages) for part in message.parts]
    blocks = [f'*Directory: {task.working_directory}*'] if task.working_directory is not None else []
    if (notice := _undelivered_notice(task, undelivered=undelivered)) is not None:
        blocks.append(notice)
    if not any(isinstance(part, UserPromptPart | ParentMessagePart) for part in parts):
        blocks.append(_quote(task.prompt))
    blocks.extend(_part_block(part) for part in parts)
    if (output := _settled_output_block(task, parts, undelivered=undelivered)) is not None:
        blocks.append(output)
    return [terminal_text(block) for block in blocks if block.strip()]


def _part_block(part: ModelRequestPart | ModelResponsePart) -> str:
    if isinstance(part, UserPromptPart):
        return _quote(prompt_text(part))
    if isinstance(part, ParentMessagePart):
        # What the delegating agent told it, which it read as that agent's rather than the user's.
        return _quote(part.content)
    if isinstance(part, TextPart):
        return part.content
    if isinstance(part, ToolCallPart | NativeToolCallPart):
        tool = part if isinstance(part, ToolCallPart) else native_call(part)
        call = _clip(f'{tool.tool_name} {tool.args_as_json_str()}', 96).replace('&', '&amp;').replace('`', "'")
        return f'- `{call}`'
    return ''


def _quote(text: str) -> str:
    return '\n'.join(f'> {line}' for line in text.splitlines())


def _clip(text: str, width: int) -> str:
    text = ' '.join(text.split())
    return text if len(text) <= width else text[: width - 1] + '…'


def _layout(area: Rect) -> list[Rect]:
    """Transcript over the input, beside the sidebar over the activity log; a small terminal drops the last two."""
    if area.width < _MIN_WIDTH:
        return vsplit(area, max(1, area.height - 3), 3)
    side, main = hsplit(area, _SIDEBAR, area.width - _SIDEBAR)
    panes = vsplit(main, max(1, main.height - 3), 3)
    if area.height < _MIN_HEIGHT:
        return [*panes, side]
    return [*panes, *vsplit(side, side.height - 7, 7)]


class TaskView:
    """The live `/tasks` view: the tasks, the selected one's transcript, and the message being typed to it."""

    def __init__(
        self,
        *,
        snapshot: Callable[[], Sequence[InspectorRow]],
        act: Callable[[Action, str, str], str],
        size: Callable[[], tuple[int, int]] | None = None,
        history: Callable[[str], Sequence[ModelMessage]] | None = None,
        problems: Sequence[SavedTaskProblem] = (),
    ) -> None:
        """`snapshot` reads the tasks, `act` does an action on one, and `history` reads a settled one's history.

        All three are called from the view's thread. Without `history`, a settled task shows the history it holds.
        `problems` are the saved tasks the owner skipped as damaged, which the activity log lists as the view opens.
        """
        self.snapshot = snapshot
        self.act = act
        self.history = history
        self._history: tuple[tuple[str, int], Sequence[ModelMessage]] | None = None
        """The selected settled task's history, by ID and generation, read once while it stays selected."""
        self.size = size or terminal_size
        self.controls = ControlHints(context='tasks')
        self.rows: Sequence[InspectorRow] = ()
        self.selected: str | None = None
        self.draft = ''
        self.notice = ''
        self.elapsed = 0.0
        self.log = TextLog()
        self.transcript = Window('Transcript', MarkdownView())
        self.input = Window('Steer', _Input(self))
        self.sidebar = Window('Tasks', _Sidebar(self))
        self._tail = _Tail(self.transcript)
        self._states: dict[str, str] = {}
        self._refreshed = 0.0
        self.app = LiveApp(
            [self.transcript, self.input, self.sidebar, Window('Activity', self.log)],
            _layout,
            title='/tasks',
            fps=_FPS,
            size=self.size,
        )
        self.app.focus(self.input)
        self.refresh()
        for problem in problems:
            self.say(f'Skipped damaged saved task {problem.path.name} ({problem.reason}); its file is kept.')
        if problems:
            self._show()  # So the first frame shows the last one over the input too.

    @property
    def current(self) -> InspectorRow | None:
        """The selected task or tool call's row."""
        return next((row for row in self.rows if _row_id(row) == self.selected), None)

    @property
    def mode(self) -> Literal['steer', 'prompt'] | None:
        """What Enter does with the message: steer a running task, prompt a finished one that can resume."""
        row = self.current
        if row is None or isinstance(row, ToolRow):
            return None
        if row.info.status == 'running':
            return 'steer'
        return 'prompt' if row.info.resumable else None

    @property
    def placeholder(self) -> str:
        """What the empty input shows: what typing would do to the selected task."""
        row = self.current
        if row is None:
            return 'No tasks yet: ask the agent to delegate work.'
        if isinstance(row, ToolRow):
            return f'Tool `{terminal_text(row.tool.tool_name, keep="")}` takes no messages.'
        if self.mode is None:
            return f'{row.info.agent} cannot be resumed, so it takes no messages.'
        return f'Type to {self.mode} {row.info.agent}{"" if self.mode == "steer" else " again"}, then {key_label("enter", keyboard=self.controls.keyboard)}.'

    def say(self, text: str) -> None:
        """Show `text` over the input until the selection moves, and keep it in the activity log."""
        self.notice = terminal_text(text, keep='')
        stamp = f'{theme.sgr(theme.MUTED)}{time.strftime("%H:%M:%S")}{_RESET} '
        self.log.write(stamp + ('\n' + ' ' * 9).join(wrap(self.notice, _SIDEBAR - 11)) + '\n')

    def tick(self, seconds: float) -> None:
        """Advance the view's clock, refreshing when a snapshot is due and closing when the owner asks."""
        self.elapsed += seconds
        if worker_stopping():
            self.app.quit()
        elif self.elapsed - self._refreshed >= _REFRESH:
            self.refresh()

    def refresh(self) -> None:
        """Read the tasks again, keep the selection on its task, and report each one that changed state.

        With no task selected, the newest running one is, or else the newest.
        """
        self._refreshed = self.elapsed
        self.rows = self.snapshot()
        if self.current is None:
            newest = max(
                self.rows,
                key=lambda row: (
                    _row_status(row) == 'running',
                    isinstance(row, Row) and row.undelivered,
                    _row_started_at(row),
                ),
                default=None,
            )
            self.selected = _row_id(newest) if newest else None
        for row in self.rows:
            row_id = _row_id(row)
            state = _row_state(row)
            if self._states.setdefault(row_id, state) != state:
                self._states[row_id] = state
                self.say(f'{row_id[:8]} is now {state}.')
        running = sum(_row_status(row) == 'running' for row in self.rows)
        self.sidebar.title = f'Tasks · {running} running' if running else 'Tasks'
        self._show()

    def _show(self) -> None:
        row = self.current
        mode = self.mode or ('tool' if isinstance(row, ToolRow) else 'finished' if row else 'steer')
        self.input.title = ' · '.join(filter(None, [mode.capitalize(), self.notice]))
        controls = self.controls
        hints = [
            *_hints(row, controls),
            controls.hint('close', 'clear message' if self.draft else 'close').render(),
            controls.hint('task-move').render(),
            controls.hint('scroll').render(),
        ]
        self.app.hints = fit_hints(hints, width=self.size()[0] - len(self.app.title) - _STATUS_EDGES)
        if row is None:
            self.transcript.title = 'Transcript'
            self._tail.show(None, [])
            return
        if isinstance(row, ToolRow):
            tool = row.tool
            state = 'running' if tool.status == 'running' else tool.outcome or tool.status
            title = ' · '.join(filter(None, [tool.tool_name, tool.id[:8], 'tool', state]))
            self.transcript.title = terminal_text(title, keep='')
            self._tail.show(tool.id, tool_blocks(tool))
            return
        info = row.info
        state = info.activity if info.status == 'running' else info.outcome
        if (
            info.status != 'running'
            and info.outcome != 'ok'
            and (summary := error_summary_line(terminal_text(row.task.error_summary or '')))
        ):
            state = f'{state}: {summary}'
        title = ' · '.join(filter(None, [info.agent, info.id[:8], info.model, state]))
        self.transcript.title = terminal_text(title, keep='')
        self._tail.show(
            info.id, transcript_blocks(row.task, self._settled_history(row.task), undelivered=row.undelivered)
        )

    def _settled_history(self, task: DelegationTask) -> Sequence[ModelMessage] | None:
        """`task`'s history when it is settled and its snapshot doesn't hold it, else `None`."""
        if task.messages or task.status == 'running' or self.history is None:
            return None
        key = (task.id, task.generation)
        if self._history is None or self._history[0] != key:
            try:
                messages = self.history(task.id)
            except OSError as exc:
                messages = []
                self.say(f"Could not read {task.id[:8]}'s history: {exc}")
            self._history = (key, messages)
        return self._history[1]

    def move(self, delta: int) -> None:
        """Select the task `delta` rows away, stopping at either end."""
        ids = [_row_id(row) for row in self.rows]
        if self.selected in ids:
            self.selected = ids[max(0, min(len(ids) - 1, ids.index(self.selected) + delta))]
            self.notice = ''
            self._show()

    def run(self, action: Action, text: str = '') -> bool:
        """Do `action` on the selected task or tool call and say how it went."""
        row = self.current
        if row is None:
            return False
        done = False
        if isinstance(row, ToolRow) and action != 'stop':
            self.say(f'Tool `{terminal_text(row.tool.tool_name, keep="")}` does not support {action}.')
        elif _row_status(row) != _NEEDS[action]:
            noun = 'tool call' if isinstance(row, ToolRow) else 'task'
            self.say(f'{action.capitalize()} needs a {_NEEDS[action]} {noun}.')
        else:
            try:
                self.say(self.act(action, _row_id(row), text))
                done = True
            except (LookupError, ValueError, RuntimeError) as exc:
                self.say(str(exc))
        if done and action == 'resume':
            self.app.quit()
        self.refresh()
        return done

    def submit(self) -> None:
        """Send the typed message to the selected task, keeping it when it could not be sent."""
        text, mode = self.draft.strip(), self.mode
        if text and mode is None:
            self.say(self.placeholder)
            self._show()
        elif text and mode is not None and self.run(mode, text):
            self.draft = ''

    def escape(self) -> None:
        """Clear the typed message, or close the view when there is none."""
        if self.draft:
            self.draft = ''
        else:
            self.app.quit()


@dataclass
class _Tail:
    """The transcript window's Markdown: the selected task's newest blocks, appended to while they only grow.

    A snapshot that only lost its end keeps what is on screen: streamed text leaves it between its part ending
    and its response joining the history.
    """

    window: Window
    task_id: str | None = None
    first: int = 0
    text: str | None = None
    view: MarkdownView | None = None

    def show(self, task_id: str | None, blocks: Sequence[str]) -> None:
        if task_id != self.task_id or self.first > len(blocks):
            self.task_id, self.first, self.text = task_id, 0, None
        if sum(map(len, blocks[self.first :])) > 2 * _TAIL:
            sizes = list(accumulate(len(block) for block in reversed(blocks)))
            self.first = len(blocks) - max(1, bisect_right(sizes, _TAIL))
        hidden = ['*… earlier messages are hidden …*'] if self.first else []
        text = '\n\n'.join([*hidden, *blocks[self.first :]])
        shown = self.text
        if shown is not None and shown.startswith(text):
            return
        if self.view is not None and shown is not None and text.startswith(shown):
            self.view.append(text[len(shown) :])
        else:
            self.window.widget = self.view = MarkdownView(text, style=markdown_style())
        self.text = text


class _Sidebar(Widget):
    """The task tree: two lines a task, with the selected one marked and kept on screen."""

    focusable = False

    def __init__(self, view: TaskView) -> None:
        self.view = view

    def draw(self, region: Region, focused: bool) -> None:
        view = self.view
        visible = max(1, region.height // 2)
        selected = next((index for index, row in enumerate(view.rows) if _row_id(row) == view.selected), 0)
        first = max(0, selected - visible + 1)
        frame = _SPINNER[int(view.elapsed * 10) % len(_SPINNER)]
        for line, row in enumerate(view.rows[first : first + visible]):
            head, detail = _row_lines(row, selected=_row_id(row) == view.selected, frame=frame, width=region.width)
            region.ansi(0, line * 2, head)
            region.ansi(0, line * 2 + 1, detail)


def _hints(row: InspectorRow | None, controls: ControlHints) -> list[str]:
    """The control keys the selected task or tool call answers to."""
    if row is None:
        return []
    if isinstance(row, ToolRow):
        return [controls.hint('task-stop').render()] if row.tool.status == 'running' else []
    if row.info.status == 'running':
        return [
            *([controls.hint('task-background').render()] if row.info.backgroundable else []),
            controls.hint('task-stop').render(),
        ]
    return [controls.hint('task-resume').render()] if row.info.resumable else []


def _row_lines(row: InspectorRow, *, selected: bool, frame: str, width: int) -> tuple[str, str]:
    """Two sidebar lines: marker, state glyph, name, ID and age, then activity or outcome."""
    if isinstance(row, ToolRow):
        return _tool_row_lines(row.tool, selected=selected, frame=frame, width=width)
    info = row.info
    running = info.status == 'running'
    glyph, role = (frame, theme.ACCENT) if running else _SETTLED.get(info.outcome or '', ('✗', theme.ERROR))
    indent = '  ' * row.depth
    marker = f'{theme.sgr(theme.ACCENT)}❯{_RESET}' if selected else ' '
    age = format_duration(
        ((info.finished_at or datetime.now(UTC)) - info.started_at).total_seconds(),
        started_at=info.started_at.timestamp(),
    )
    name = terminal_text(f'{info.agent} {info.id[:8]}', keep='')
    gap = ' ' * max(1, width - len(indent) - len(name) - len(age) - 4)
    head = (
        f'{marker}{indent} {theme.sgr(role)}{glyph} {theme.sgr(theme.INFO, bold=selected)}{name}'
        f'{theme.sgr(theme.MUTED)}{gap}{age}{_RESET}'
    )
    state = info.activity if running else info.outcome or info.status
    if (
        not running
        and info.outcome != 'ok'
        and (summary := error_summary_line(terminal_text(row.task.error_summary or ''), max_len=60))
    ):
        state = f'{state}: {summary}'
    mode = ' · bg' if running and info.background else ' · undelivered' if row.undelivered else ''
    tone = theme.sgr(theme.MUTED if running else theme.WARNING if row.undelivered else role)
    return head, f'{indent}    {tone}{terminal_text(state, keep="")}{mode}{_RESET}'


def _tool_row_lines(tool: BackgroundToolRecord, *, selected: bool, frame: str, width: int) -> tuple[str, str]:
    running = tool.status == 'running'
    glyph, role = (frame, theme.ACCENT) if running else _SETTLED.get(tool.outcome or '', ('✗', theme.ERROR))
    marker = f'{theme.sgr(theme.ACCENT)}❯{_RESET}' if selected else ' '
    age = format_duration((tool.finished_at or time.time()) - tool.started_at, started_at=tool.started_at)
    name = terminal_text(f'{tool.tool_name} {tool.id[:8]}', keep='')
    gap = ' ' * max(1, width - len(name) - len(age) - 4)
    head = (
        f'{marker} {theme.sgr(role)}{glyph} {theme.sgr(theme.INFO, bold=selected)}{name}'
        f'{theme.sgr(theme.MUTED)}{gap}{age}{_RESET}'
    )
    state = 'tool · bg' if running else f'tool · {tool.outcome or tool.status}'
    tone = theme.sgr(theme.MUTED if running else role)
    return head, f'    {tone}{terminal_text(state, keep="")}{_RESET}'


class _Input(Widget):
    """The view's one focused widget: it holds the typed message and routes every key.

    Enter right after text in the same read is a pasted line break, so it types a space instead of sending.
    """

    def __init__(self, view: TaskView) -> None:
        self.view = view
        self.typed = False

    def update(self, dt: float, keys: KeyState) -> None:
        self.typed = False
        self.view.tick(dt)

    def on_key(self, event: KeyEvent) -> bool:
        view = self.view
        if event.key in _MOVES:
            view.move(_MOVES[event.key])
        elif event.key in (Key.PAGE_UP, Key.PAGE_DOWN):
            view.transcript.widget.on_key(event)
        elif event.key == Key.ENTER and self.typed:
            view.draft = view.draft.rstrip() + ' '
        elif event.key == Key.ENTER:
            view.submit()
        elif event.key == Key.BACKSPACE:
            view.draft = view.draft[:-1]
        elif event.key == Key.ESCAPE:
            view.escape()
        elif event.key in _KEYS:
            view.run(_KEYS[event.key])
        elif event.text and event.text.isprintable():
            view.draft += event.text
            self.typed = True
        return True

    def draw(self, region: Region, focused: bool) -> None:
        view = self.view
        if view.draft:
            region.ansi(0, 0, f'{theme.sgr(theme.ACCENT)}› {_RESET}{_last_cells(view.draft, region.width - 3)}▌')
        else:
            region.ansi(0, 0, f'{theme.sgr(theme.MUTED)}› {terminal_text(view.placeholder, keep="")}{_RESET}')


def _last_cells(text: str, width: int) -> str:
    """The longest tail of `text` that fits in `width` terminal cells."""
    cells = 0
    for start in range(len(text) - 1, -1, -1):
        cells += get_character_cell_size(text[start])
        if cells > width:
            return text[start + 1 :]
    return text


def _run(app: LiveApp) -> None:  # pragma: no cover
    """Run `app` with the keyboard in legacy mode.

    Termflow's Kitty mode names a shifted key by its unshifted one, so `?` would type `/`. Its input backend
    writes nothing but that negotiation, so it gets a stream nobody reads.
    """
    app.console = LiveConsole(io=default_console_io(StringIO()))
    app.run()


async def open_tasks(tasks: Tasks, *, run: Callable[[LiveApp], object] = _run) -> str:
    """Show the live view until the user closes it; the tasks keep running on the loop meanwhile.

    `run` runs the view's app on a worker thread.
    """
    loop = asyncio.get_running_loop()

    async def snapshot() -> list[InspectorRow]:
        return inspector_rows(tasks)

    def act(action: Action, task_id: str, text: str) -> str:
        return asyncio.run_coroutine_threadsafe(perform(tasks, action, task_id, text), loop).result()

    async def read_history(task_id: str) -> list[ModelMessage]:
        # A settled task's history is read from its saved file.
        return await anyio.to_thread.run_sync(tasks.history, task_id)

    def history(task_id: str) -> list[ModelMessage]:
        return asyncio.run_coroutine_threadsafe(read_history(task_id), loop).result()

    def rows() -> list[InspectorRow]:
        return asyncio.run_coroutine_threadsafe(snapshot(), loop).result()

    # Read on the loop: the owner found them as it opened, and they don't change after.
    problems = list(tasks.owner.problems)

    def view() -> None:
        run(TaskView(snapshot=rows, act=act, history=history, problems=problems).app)

    await run_worker(view)
    return ''
