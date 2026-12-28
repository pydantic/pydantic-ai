"""What the browser sees of a Pax session: transcript items, the messages that change them, and how events become them.

Pure translation, with no server or plugin in it. Wire payloads are kw-only dataclasses, serialized by
`dump` with Pydantic; the browser's `web-ui/src/protocol.ts` mirrors these shapes.
"""

import difflib
import hashlib
import json
import re
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Annotated, Literal, assert_never

from pydantic import Field, JsonValue, TypeAdapter
from typing_extensions import TypeIs

from pydantic_ai import (
    AgentStreamEvent,
    CompactionEndEvent,
    CompactionPart,
    CompactionStartEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
)
from pydantic_ai.messages import (
    BinaryContent,
    EnqueuedMessagesEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
    ToolCallPartDelta,
    ToolReturnPart,
    UserContent,
    UserPromptPart,
)
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.ask_user import AskUserRequest
from pydantic_ai_harness.file_system import (
    EditFileCallPart,
    FileChangeRequestedEvent,
    FileEditedEvent,
    FileWrittenEvent,
    ReplacementArgs,
)
from pydantic_ai_harness.permissions import PermissionAction
from pydantic_ai_harness.shell import CommandFinishedEvent, CommandOutputEvent
from pydantic_ai_harness.shell._jobs import metadata_exit_code
from pydantic_ai_harness.sub_agents import DelegationOutcome, ParentMessagePart, TaskOutputPart
from pydantic_ai_pax.config import PermissionMode
from pydantic_ai_pax.plugins import ForkEnd, ForkInfo, ForkStatus, PanelIcon, PluginOrigin, PluginStatus, QueuedInput
from pydantic_ai_pax.runtime.eager_timing import NESTED_CALL
from pydantic_ai_pax.runtime.forks import failure_line
from pydantic_ai_pax.runtime.imported_history import is_typed_prompt
from pydantic_ai_pax.runtime.rewind import rewind_points
from pydantic_ai_pax.runtime.sandbox_calls import SandboxCallFinishedEvent, SandboxCallStartedEvent
from pydantic_ai_pax.runtime.saved_metadata import saved_metadata
from pydantic_ai_pax.runtime.session import FORMER_STEERING, STEERING
from pydantic_ai_pax.runtime.shell_parts import ShellOutputPart
from pydantic_ai_pax.runtime.write_diffs import WriteDiff
from pydantic_ai_pax.ui.prompt.prompt_queue import InputKind, input_kind
from pydantic_ai_pax.ui.rendering.compaction import (
    compaction_end_label,
    compaction_part_label,
    compaction_start_label,
    compaction_summary,
    is_effective_compaction,
)
from pydantic_ai_pax.ui.rendering.native_tool_calls import native_call, native_result, native_stream_event
from pydantic_ai_pax.ui.rendering.task_reports import task_report_body, task_report_label, task_report_outcome
from pydantic_ai_pax.ui.rendering.tool_output import FileChangeTracker, escape_unprintable
from pydantic_ai_pax.ui.rendering.usage_report import SessionUsage, format_cost, starts_turn

MONTY_TOOL = 'run_code'
"""The code mode tool whose cells make up the Monty panel."""

RESULT_CHARS = 20_000
"""The most of a tool result the browser receives; the model's copy is unchanged."""

_STRING_RUN = re.compile(
    r'(?:[^"\\]++|\\["\\/bfnrt]'
    r'|\\u[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}'
    r'|\\u(?![dD][89a-fA-F])[0-9a-fA-F]{4})*+'
)
"""The part of a JSON string's body that is complete: its characters, and its whole escapes and surrogate pairs."""
_UNFINISHED_ESCAPE = re.compile(r'\\(?:u(?:[0-9a-fA-F]{0,3}|[dD][89abAB][0-9a-fA-F]{2}(?:\\(?:u[0-9a-fA-F]{0,3})?)?))?')
"""The start of an escape that the next fragment of streamed JSON may complete."""

ItemKind = Literal['user', 'assistant', 'thinking', 'tool', 'compaction', 'task_report']
ToolState = Literal['running', 'done', 'error', 'interrupted']


@dataclass(kw_only=True)
class Diff:
    """One file change a tool made, as a unified diff."""

    path: str
    diff: str
    truncated: bool = False


@dataclass(kw_only=True)
class SubCall:
    """A tool `run_code` called from inside its sandbox, as Pax's code mode reports it."""

    id: str
    name: str
    args: str
    shown_name: Annotated[str | None, Field(exclude_if=lambda value: value is None)] = None
    """`name` as a card shows it until the call has a result; sent only when it differs."""
    shown_args: Annotated[str | None, Field(exclude_if=lambda value: value is None)] = None
    """`args` as a card shows it until the call has a result; sent only when it differs."""
    state: ToolState = 'running'
    text: str = ''
    """What the tool returned to the script."""
    output: str = ''
    """What a shell command printed while it ran."""


@dataclass(kw_only=True)
class Item:
    """One transcript entry: a prompt, an answer, a thinking block, or a tool call with what it produced."""

    id: str
    kind: ItemKind
    text: str = ''
    """The prompt, answer, or thinking text; a tool's result."""
    name: str = ''
    """The tool's name."""
    args: str = ''
    """The tool's arguments as JSON."""
    shown_name: Annotated[str | None, Field(exclude_if=lambda value: value is None)] = None
    """`name` as a card shows it until the call has a result; sent only when it differs."""
    shown_args: Annotated[str | None, Field(exclude_if=lambda value: value is None)] = None
    """`args` as a card shows it until the call has a result; sent only when it differs."""
    state: ToolState = 'done'
    output: str = ''
    """What a shell command printed while it ran."""
    exit_code: int | None = None
    diffs: list[Diff] = field(default_factory=list[Diff])
    calls: list[SubCall] = field(default_factory=list[SubCall])
    """The tools a `run_code` cell called from its sandbox; live runs only, as history keeps none."""
    by_user: bool = False
    """A `run_code` cell the user ran with `/monty`, rather than one the model wrote."""
    images: list[str] = field(default_factory=list[str])
    """The IDs of a prompt's images, in order, which the session's `images/ID` route serves."""
    run_id: str | None = None
    """The run a prompt started, which Edit and Retry rewind to; `None` for a prompt they cannot rewind to."""


@dataclass(kw_only=True)
class Option:
    """One choice a question offers."""

    label: str
    description: str | None = None


@dataclass(kw_only=True)
class QuestionInfo:
    """One multiple-choice question, as the browser draws it."""

    header: str
    question: str
    options: list[Option]
    multi_select: bool = False


@dataclass(kw_only=True)
class ApprovalInfo:
    """A tool call `/permissions` holds until the user approves it, which the browser shows as an approval card."""

    tool: str
    action: PermissionAction | Literal['tool'] | str
    """Known actions are `'command'`, `'write'`, and `'tool'`; open on the wire so older clients degrade cleanly."""
    subject: str
    """The command, the path the call writes, or the tool call and its arguments."""
    reason: str
    """Why the session's permission mode asks."""
    diff: Diff | None = None
    """The change a file write would make, from its arguments."""


@dataclass(kw_only=True)
class Questions:
    """An open `ask_user_question` request the browser can answer, or a held tool call to approve."""

    id: str
    questions: list[QuestionInfo]
    asker: str | None = None
    """Who asks when it is not the conversation itself, such as a delegated task."""
    approval: ApprovalInfo | None = None
    """Details of a call `/permissions` holds, for its card; its one question's labels approve or deny it."""
    needs_user_approval: bool = False
    """Set on every approval the server asks for (a held tool call or a plan), which only the user answers."""


@dataclass(kw_only=True)
class Choice:
    """One value a settings row or a dialog offers."""

    value: str
    label: str
    description: str = ''


DialogKind = Literal['choose', 'text', 'confirm', 'wait', 'view']


@dataclass(kw_only=True)
class Dialog:
    """What a plugin's settings menu asks, open until `POST /api/dialogs/ID` answers or cancels it.

    Which fields apply depends on `kind`, after the `Dialogs` method that asks it.
    """

    id: str
    kind: DialogKind
    title: str
    description: str = ''
    options: list[Choice] = field(default_factory=list[Choice])
    """`choose`: what to pick from."""
    current: str | None = None
    """`choose`: the value marked as the current one."""
    label: str = ''
    """`text`: the input's label."""
    placeholder: str = ''
    initial: str = ''
    secret: bool = False
    """`text`: mask what is typed; the answer is never sent to any browser."""
    multiline: bool = False
    """`text`: take text with line breaks, in a text area."""
    yes: str = ''
    """`confirm`: the answer that confirms; `no`, the other, is the safe one."""
    no: str = ''
    shown: str = ''
    """`wait`: the latest text the waiting task showed, such as a sign-in link."""
    text: str = ''
    """`view`: the read-only text to show; any answer closes it."""


@dataclass(kw_only=True)
class SessionInfo:
    """The conversation the shell holds."""

    id: str
    title: str | None
    workspace: str


@dataclass(kw_only=True)
class Usage:
    """Tokens and requests one turn used."""

    input_tokens: int = 0
    output_tokens: int = 0
    requests: int = 0


def usage_info(usage: RunUsage) -> Usage:
    """The browser's copy of a run's usage."""
    return Usage(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens, requests=usage.requests)


@dataclass(kw_only=True)
class TurnSummary:
    """A saved turn's usage line, which follows it in a reloaded transcript as a live turn's end adds one."""

    id: str
    kind: Literal['turn'] = 'turn'
    outcome: Literal['completed'] = 'completed'
    error: None = None
    usage: Usage
    seconds: None = None
    """A saved turn records no duration."""


@dataclass(kw_only=True)
class StatusInfo:
    """The status row's figures, sent every `STATUS_INTERVAL` while a turn streams."""

    model: str
    activity: str
    context_tokens: int | None = None
    context_window: int | None = None
    cost: str | None = None
    cost_is_lower_bound: bool = False
    streamed_tokens: int = 0
    """The turn's output so far, estimated from the characters streamed, as the terminal's `~N streamed tokens`."""
    output_tokens: int | None = None
    """The last turn's reported output tokens, once it ends."""
    run: Usage | None = None
    """What the running turn's model requests have reported so far; it grows as each request completes."""
    code_mode: bool | None = None
    """The `run.code_mode` setting; `None` without Pax's settings."""
    speculation: bool | None = None
    """The `run.speculative_code_mode` setting, which turns code mode on for its runs too."""
    permissions: PermissionMode | None = None
    """The `run.permissions` mode; `None` without Pax's settings."""


@dataclass(kw_only=True)
class Palette:
    """A termflow palette as `/theme` applies it to the terminal: background, foreground, and the 16 ANSI slots."""

    bg: str
    fg: str
    ansi: list[str]


@dataclass(kw_only=True)
class ThemeInfo:
    """The `/theme` choice: `default` is Pydantic's own colours, in the browser's light or dark mode."""

    name: str
    names: list[str]
    palette: Palette | None = None


@dataclass(kw_only=True)
class TaskEntry:
    """A delegated task as the sidebar's Workers tree shows it, like a `/tasks` row."""

    id: str
    parent_id: str | None
    agent: str
    model: str | None
    prompt: str
    status: Literal['running', 'finished']
    outcome: DelegationOutcome | None
    started_at: datetime
    finished_at: datetime | None
    background: bool
    backgroundable: bool = False
    """Whether the Background button can let the run that waits for it go on."""
    resumable: bool
    activity: str
    """Its last action, such as `thinking` or `running: shell`."""
    usage: Usage


@dataclass(kw_only=True)
class ForkEntry:
    """A background `/fork`, like a `/forks` row."""

    id: int
    model: str
    prompt: str
    status: ForkStatus
    elapsed: float
    """Seconds it has run so far, or ran in all once it ended."""
    session_id: str | None
    """The saved conversation `/resume` continues it in, once it has saved one."""


def fork_entry(fork: ForkInfo) -> ForkEntry:
    """A fork's row, as browsers receive it."""
    return ForkEntry(
        id=fork.id,
        model=fork.model,
        prompt=fork.prompt,
        status=fork.status,
        elapsed=fork.elapsed,
        session_id=fork.session_id,
    )


@dataclass(frozen=True, kw_only=True)
class UpdateInfo:
    """`/update` installing a newer Pax, as the page shows it until the install ends or Pax is back."""

    target: str
    """The version, or on the `main` channel the short commit, being installed."""
    line: str = ''
    """The last line uv printed."""
    restarting: bool = False
    """Installed: Pax is restarting as the new build, and the page reconnects once it is back."""


@dataclass(frozen=True, kw_only=True)
class QueuedItem:
    """An input waiting for the session's running turn or command to end, editable until it runs."""

    id: str
    text: str
    kind: InputKind
    """A prompt can steer the running turn; a `/command` or a `!` shell line, queued from the terminal, cannot."""


def queued_item(entry: QueuedInput) -> QueuedItem:
    """A waiting input as the page lists it, with whether it can steer."""
    return QueuedItem(id=entry.id, text=entry.text, kind=input_kind(entry.text))


@dataclass(frozen=True, kw_only=True)
class QueueChanged:
    """The session's queued input changed: one joined, ran, was edited, or was removed, here or in the terminal."""

    type: Literal['queue'] = 'queue'
    queue: list[QueuedItem]


def delivered_steering(event: EnqueuedMessagesEvent) -> list[UserPromptPart]:
    """The user's steering an enqueue delivered into the run, for the transcript to show.

    Input a capability enqueues, such as a context file it found, is the model's to read, not the user's to see.
    """
    return [
        part
        for message in event.messages
        if isinstance(message, ModelRequest) and saved_metadata(message.metadata, STEERING, FORMER_STEERING)
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ]


@dataclass(kw_only=True)
class Snapshot:
    """Everything a browser needs to show one live session: sent on connect, on `watch`, and on a conversation switch.

    `session.id` names the session, so a snapshot carries no `session` string of its own.
    """

    type: Literal['snapshot'] = 'snapshot'
    session: SessionInfo
    items: list[Item | TurnSummary]
    running: bool
    status: StatusInfo
    questions: list[Questions]
    dialogs: list[Dialog]
    theme: ThemeInfo
    tasks: list[TaskEntry]
    """The conversation's delegated tasks, each parent before its children."""
    task_items: dict[str, list[Item]]
    """Each running task's transcript so far, by task ID."""
    queue: list[QueuedItem] = field(default_factory=list[QueuedItem])
    """The input waiting for the session's running turn or command, oldest first."""
    follows_workspace: bool = False
    """Whether each session runs in its own directory, as under `pax --web`, so a new one asks where."""
    version: str = ''
    """The running Pax's version, or a `main` build's short commit; a new one after a reconnect means it updated."""
    update: UpdateInfo | None = None
    replaces: str | None = None
    """The conversation the session held before, when it switched to this one; its watchers watch this one now."""


@dataclass(kw_only=True)
class ItemAdded:
    """A new transcript item."""

    type: Literal['item'] = 'item'
    item: Item


@dataclass(kw_only=True)
class TextDelta:
    """More text for an answer or thinking block."""

    type: Literal['text_delta'] = 'text_delta'
    id: str
    text: str


@dataclass(kw_only=True)
class ArgsDelta:
    """More of a `run_code` cell's arguments as the model writes them, as raw JSON text."""

    type: Literal['args_delta'] = 'args_delta'
    id: str
    text: str
    shown_text: Annotated[str | None, Field(exclude_if=lambda value: value is None)] = None
    """What to add to the shown copy of the arguments instead of `text`; sent only when it differs."""


@dataclass(kw_only=True)
class ToolArgs:
    """A streamed `run_code` cell's complete arguments, replacing what its deltas built."""

    type: Literal['tool_args'] = 'tool_args'
    id: str
    args: str
    shown_args: Annotated[str | None, Field(exclude_if=lambda value: value is None)] = None
    """The shown copy of `args`, replacing what the deltas built; `None` when it does not differ."""


@dataclass(kw_only=True)
class SubCallAdded:
    """A `run_code` cell called a tool from its sandbox, possibly while the cell was still being written."""

    type: Literal['sub_call'] = 'sub_call'
    id: str
    call: SubCall


@dataclass(kw_only=True)
class SubCallOutput:
    """More of what a shell command called from a `run_code` cell printed."""

    type: Literal['sub_call_output'] = 'sub_call_output'
    id: str
    call_id: str
    text: str


@dataclass(kw_only=True)
class SubCallDone:
    """A tool called from a `run_code` cell returned or failed."""

    type: Literal['sub_call_done'] = 'sub_call_done'
    id: str
    call_id: str
    text: str
    state: ToolState


@dataclass(kw_only=True)
class ToolOutput:
    """More of what a running shell command printed."""

    type: Literal['tool_output'] = 'tool_output'
    id: str
    text: str


@dataclass(kw_only=True)
class ToolDone:
    """A tool call finished, with its result."""

    type: Literal['tool_done'] = 'tool_done'
    id: str
    text: str
    state: ToolState


@dataclass(kw_only=True)
class ShellDone:
    """A shell command exited."""

    type: Literal['shell_done'] = 'shell_done'
    id: str
    exit_code: int | None


@dataclass(kw_only=True)
class DiffAdded:
    """A file change a tool call made."""

    type: Literal['diff'] = 'diff'
    id: str
    diff: Diff


@dataclass(kw_only=True)
class CompactionDone:
    """An automatic compaction finished and replaced its running placeholder."""

    type: Literal['compaction_done'] = 'compaction_done'
    id: str
    name: str
    text: str


@dataclass(kw_only=True)
class CompactionSkipped:
    """A requested compaction did not run, so its running placeholder is removed."""

    type: Literal['compaction_skipped'] = 'compaction_skipped'
    id: str


@dataclass(kw_only=True)
class TurnStarted:
    """A turn started; `item` is its prompt, or `None` for a turn a finished task woke."""

    type: Literal['turn_started'] = 'turn_started'
    item: Item | None = None


@dataclass(kw_only=True)
class TurnEnded:
    """The turn finished, failed, or was cancelled."""

    type: Literal['turn_ended'] = 'turn_ended'
    outcome: Literal['completed', 'failed', 'cancelled']
    error: str | None = None
    usage: Usage | None = None


@dataclass(kw_only=True)
class StatusChanged:
    """The status row's figures changed."""

    type: Literal['status'] = 'status'
    status: StatusInfo


@dataclass(kw_only=True)
class QuestionAsked:
    """The model asks the user something; answer it with `POST /api/questions/ID`."""

    type: Literal['question'] = 'question'
    questions: Questions


@dataclass(kw_only=True)
class QuestionClosed:
    """A question was answered, here or in the terminal, or withdrawn."""

    type: Literal['question_closed'] = 'question_closed'
    id: str


@dataclass(kw_only=True)
class DialogOpened:
    """A plugin's settings menu asks something; answer it with `POST /api/dialogs/ID`."""

    type: Literal['dialog'] = 'dialog'
    dialog: Dialog


@dataclass(kw_only=True)
class DialogShown:
    """A `wait` dialog's task showed new text, such as a sign-in code."""

    type: Literal['dialog_shown'] = 'dialog_shown'
    id: str
    text: str


@dataclass(kw_only=True)
class DialogClosed:
    """A dialog was answered or cancelled, or its menu closed it."""

    type: Literal['dialog_closed'] = 'dialog_closed'
    id: str


@dataclass(frozen=True, kw_only=True)
class TurnUsage:
    """Tokens, requests, and cost of one turn, or of all of them, as a `/usage` row shows them."""

    requests: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    cost: str | None
    """In dollars, as `/cost` formats it; `None` when nothing could be priced."""


@dataclass(frozen=True, kw_only=True)
class AuxiliaryUsageEntry:
    """One auxiliary source row (such as `compaction` or `naming`), as `/usage` lists it."""

    source: str
    usage: TurnUsage


@dataclass(frozen=True, kw_only=True)
class UsageReport:
    """What `/usage` and `/cost` report about the retained history and auxiliary requests, from `session_usage`."""

    turns: list[TurnUsage]
    total: TurnUsage
    unpriced: list[str]
    """The models without price data, whose responses no cost counts."""
    unmeasured_requests: int = 0
    auxiliary: list[AuxiliaryUsageEntry] = field(default_factory=list[AuxiliaryUsageEntry])


def turn_usage(usage: RunUsage) -> TurnUsage:
    """The browser's copy of one `/usage` row."""
    return TurnUsage(
        requests=usage.requests,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_tokens=usage.cache_read_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        cost=None if usage.cost is None else format_cost(usage.cost),
    )


def usage_report(usage: SessionUsage) -> UsageReport:
    """The browser's copy of what `/usage` prints."""
    return UsageReport(
        turns=[turn_usage(turn) for turn in usage.turns],
        total=turn_usage(usage.total),
        unpriced=list(usage.unpriced),
        unmeasured_requests=usage.total.unmeasured_requests,
        auxiliary=[
            AuxiliaryUsageEntry(source=entry.source, usage=turn_usage(entry.usage)) for entry in usage.auxiliary
        ],
    )


@dataclass(kw_only=True)
class Notice:
    """A `/command`'s result, or another line the browser should show once."""

    type: Literal['notice'] = 'notice'
    text: str
    level: Literal['info', 'error'] = 'info'
    command: str | None = None
    usage: UsageReport | None = None
    """For `/usage` and `/cost`: the figures their text reports, which the page shows as a card."""
    forks: list[ForkEntry] | None = None
    """For `/forks`: the rows of the table its terminal prints, which the page shows as a card."""
    fork: ForkEntry | None = None
    """A background `/fork` that ended; `text` is its answer, why it failed, or empty when it was cancelled."""


def fork_notice(event: ForkEnd) -> Notice:
    """What the page shows of a fork that ended, as the terminal prints its response or its failure."""
    fork = fork_entry(event.fork)
    if event.error is not None:
        return Notice(text=failure_line(event.error), level='error', fork=fork)
    return Notice(text=event.output or '', fork=fork)


@dataclass(kw_only=True)
class TitleChanged:
    """The current session got a new title; a switch to another session sends a `Snapshot` instead."""

    type: Literal['title'] = 'title'
    title: str | None


@dataclass(kw_only=True)
class ThemeChanged:
    """`/theme` or `/set display.theme` chose another palette."""

    type: Literal['theme'] = 'theme'
    theme: ThemeInfo


@dataclass(kw_only=True)
class SessionsChanged:
    """The saved sessions changed; the sidebar should list them again."""

    type: Literal['sessions'] = 'sessions'
    saved_in: str | None = None
    """The workspace of the session whose turn was saved, when that is the change, so only pages showing a session
    there ask for its changes again."""


@dataclass(kw_only=True)
class TaskChanged:
    """A delegated task started, or its row changed: its activity, usage, or status."""

    type: Literal['task'] = 'task'
    task: TaskEntry


@dataclass(kw_only=True)
class UpdateChanged:
    """`/update` started installing, uv printed a line, Pax is restarting, or the install ended (`None`)."""

    type: Literal['update'] = 'update'
    update: UpdateInfo | None


@dataclass(kw_only=True)
class PluginsChanged:
    """A command ran, which may have changed the plugins or their settings; an open plugins panel lists them again."""

    type: Literal['plugins'] = 'plugins'


@dataclass(frozen=True, kw_only=True)
class SettingsChanged:
    """A command ran, or a command's menu was edited, which may have changed Pax's settings; open menus read them again."""

    type: Literal['settings'] = 'settings'


LiveState = Literal['running', 'queued', 'asking', 'idle']
"""`queued`: input waits while the session's turn runs; `asking`: a question of its turn waits for the user."""


@dataclass(frozen=True, kw_only=True)
class LiveEntry:
    """A session open in this Pax, which the browser can watch and drive, named by its conversation ID."""

    id: str
    state: LiveState
    busy: bool = False
    """Whether it handles input or has some queued, a turn's `TurnEnd` hooks included: Edit and Retry are refused."""
    title: str | None
    workspace: str
    kept: bool = False
    """The terminal's, the launch, the default, or one a page shows: archiving or deleting it is refused while idle."""


@dataclass(frozen=True, kw_only=True)
class LiveChanged:
    """The live sessions, sent on connect and whenever one opens, closes, switches conversation, or changes state."""

    type: Literal['live'] = 'live'
    sessions: list[LiveEntry]


@dataclass(frozen=True, kw_only=True)
class Watch:
    """From the browser: the live sessions it shows, replacing the ones it watched; each new one gets a `Snapshot`.

    The first is the one the page shows, which archiving and deleting refuse. A connection that never sends one watches the default session, as before Pax ran several.
    """

    type: Literal['watch'] = 'watch'
    sessions: list[str]


ItemMessage = (
    ItemAdded
    | TextDelta
    | ArgsDelta
    | ToolArgs
    | ToolOutput
    | ToolDone
    | ShellDone
    | DiffAdded
    | CompactionDone
    | CompactionSkipped
    | SubCallAdded
    | SubCallOutput
    | SubCallDone
)


@dataclass(kw_only=True)
class TaskItems:
    """What a running task's own run did, as item messages for its transcript; their IDs are unlike the session's."""

    type: Literal['task_items'] = 'task_items'
    id: str
    """The task's ID."""
    messages: list[ItemMessage]


@dataclass(frozen=True, kw_only=True)
class OrchestratorState:
    """The orchestrator chat, sent on connect, as a turn starts, and on a new chat; `GET /api/orchestrator/state` too."""

    type: Literal['orchestrator_state'] = 'orchestrator_state'
    enabled: bool
    """Whether the `worktrees` plugin is on; the orchestrator runs only then."""
    running: bool
    model: str | None
    """The model its next turn runs on: the saved default a new session starts with, not a session's own choice."""
    items: list[Item]
    questions: list[Questions]


OrchestratorEvent = ItemMessage | TurnStarted | TurnEnded | QuestionAsked | QuestionClosed | OrchestratorState


@dataclass(frozen=True, kw_only=True)
class OrchestratorMessage:
    """A message for the orchestrator chat, on the session's WebSocket."""

    type: Literal['orchestrator'] = 'orchestrator'
    message: OrchestratorEvent


ServerMessage = (
    Snapshot
    | OrchestratorMessage
    | ItemMessage
    | TurnStarted
    | TurnEnded
    | StatusChanged
    | QuestionAsked
    | QuestionClosed
    | DialogOpened
    | DialogShown
    | DialogClosed
    | Notice
    | TitleChanged
    | ThemeChanged
    | SessionsChanged
    | PluginsChanged
    | SettingsChanged
    | TaskChanged
    | TaskItems
    | QueueChanged
    | UpdateChanged
    | LiveChanged
)
SessionMessage = (
    ItemMessage
    | TurnStarted
    | TurnEnded
    | StatusChanged
    | QuestionAsked
    | QuestionClosed
    | Notice
    | TitleChanged
    | TaskChanged
    | TaskItems
    | QueueChanged
)
"""The messages about one live session, which only its watchers get, each with a `session` naming it."""
_WIRE: TypeAdapter[ServerMessage] = TypeAdapter(ServerMessage)


def dump(message: ServerMessage) -> str:
    """The JSON text of one message, as the WebSocket sends it."""
    return _WIRE.dump_json(message).decode()


def dump_session(message: SessionMessage, *, session: str) -> str:
    """The JSON text of a message about one live session, led by `session`, its conversation ID."""
    # Every message is a JSON object with at least its `type`, so the conversation ID goes in first.
    return f'{{"session":{json.dumps(session)},{dump(message)[1:]}'


PROTOCOL = 2
"""The wire version a page names in the WebSocket URL as `protocol`.

A page without it was loaded before the item and turn tags took their class names, and stayed open
across the `/update` that installed this build; `legacy_tags` translates for it.
"""
_LEGACY_TAGS = {
    'text_delta': 'delta',
    'sub_call': 'call',
    'sub_call_output': 'call_output',
    'sub_call_done': 'call_done',
    'turn_started': 'turn_start',
    'turn_ended': 'turn_end',
    'task_items': 'task_event',
}
_JSON_OBJECT: TypeAdapter[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue])


def legacy_tags(text: str) -> str:
    """A message as a page from before `PROTOCOL` reads it: the same JSON, under the tags it knows."""
    message = _JSON_OBJECT.validate_json(text)
    if not _retag(message):
        return text
    return json.dumps(message, separators=(',', ':'), ensure_ascii=False)


def _retag(message: dict[str, JsonValue]) -> bool:
    """Rename `message`'s tag and those of the item messages it carries; whether any changed."""
    tag = message.get('type')
    if tag == 'orchestrator':
        inner = message.get('message')
        return isinstance(inner, dict) and _retag(inner)
    if not isinstance(tag, str) or tag not in _LEGACY_TAGS:
        return False
    message['type'] = _LEGACY_TAGS[tag]
    if isinstance(items := message.get('messages'), list):
        for item in items:
            if isinstance(item, dict):
                _retag(item)
    return True


SessionState = Literal['ready', 'running', 'busy', 'completed', 'failed', 'cancelled']


@dataclass(kw_only=True)
class SessionEntry:
    """A saved session as the sidebar lists it."""

    id: str
    title: str
    workspace: str
    updated_at: datetime
    created_at: datetime
    """When it was first saved, which the sidebar orders by, so activity and renames never move a row."""
    state: SessionState
    """`running`: a turn of a session live in this Pax; `busy`: a turn another Pax process is running."""
    owner_pid: int | None = None
    """The process running a `busy` session's turn."""
    messages: int
    model: str | None
    current: bool
    archived: bool
    """Hidden from the sidebar unless it lists archived sessions too."""
    openable: bool
    """Whether it opens live, as `Transcript.openable` says, so a click opens it without fetching its transcript first."""
    source: str | None = None
    """The agent it was imported from, `Claude Code` or `Codex`; `None` for Pax's own sessions."""


@dataclass(frozen=True, kw_only=True)
class Worktree:
    """A project's checkout, or a folder outside Git, with the sessions saved in it."""

    root: str
    label: str
    """Its branch, or its folder's name outside Git or when the branch is unknown."""
    current: bool
    missing: bool
    """The folder is gone, as with a removed worktree."""
    sessions: list[SessionEntry]


@dataclass(frozen=True, kw_only=True)
class Project:
    """Saved sessions grouped by repository, then by checkout, as the `/resume` browser groups them."""

    key: str
    folder: str | None
    """Its main checkout's folder; `None` for Removed folders."""
    name: str
    """Its folder's name, or the shortest end of its path no other listed project of that name shares."""
    current: bool
    worktrees: list[Worktree]


@dataclass(kw_only=True)
class Transcript:
    """A saved session's history, shown read-only until the shell switches to it."""

    id: str
    title: str
    workspace: str
    items: list[Item]
    openable: bool
    """Whether `/resume` can switch to it: saved here, or, while Pax follows sessions' directories, in one that exists,
    and no other Pax runs it."""
    missing: bool = False
    """Whether Pax would follow it, but its directory is gone, as with a deleted worktree."""
    owner_pid: int | None = None
    """The process ID of another Pax running it now, when it could otherwise be opened; opening it continues in a fork."""


@dataclass(kw_only=True)
class TaskTranscript:
    """A delegated task with its history, as it saved it."""

    task: TaskEntry
    items: list[Item]


@dataclass(kw_only=True)
class PluginForm:
    """A plugin's settings as a form: its settings model's JSON Schema, by alias, and the saved values."""

    json_schema: dict[str, JsonValue]
    values: dict[str, JsonValue]


@dataclass(kw_only=True)
class PluginRow:
    """A plugin as the plugins panel shows it, like a `/plugins` row."""

    name: str
    description: str
    origin: PluginOrigin
    source: str
    status: PluginStatus
    included_in: str | None
    error: str | None
    notice: str | None
    provides: str
    settings_menu: bool
    """Whether it declares a settings menu, which this page shows."""
    form: PluginForm | None
    """Its settings while it is on, unless it declares a menu, takes none, or its model has no JSON Schema."""
    serving: bool
    """Whether it is the plugin serving this page, which the page must not turn off or reload."""


@dataclass(kw_only=True)
class PanelInfo:
    """A plugin's side panel, as the page shows it now."""

    plugin: str
    id: str
    title: str
    icon: PanelIcon
    url: str | None
    """The page to show; `None` shows `note` alone."""
    note: str
    embed: bool
    """Whether `url` lets this page show it in a frame; otherwise it opens in a window of its own."""


@dataclass(kw_only=True)
class MenuField:
    """One row of a declared settings menu, as `FieldRow` describes it, with its current value."""

    key: str
    label: str
    description: str
    value: str
    """The current value as the user would type it, as the terminal list shows it: never a secret itself."""
    default: str
    choices: list[Choice]
    allow_custom: bool
    """Whether a value other than `choices` may be typed."""
    secret: bool
    note: str
    """Where the value comes from when not from the user."""
    action: bool
    """Whether choosing it runs an action, with dialogs, instead of editing a value."""
    menu: bool
    """Whether choosing it opens another menu, which the routes reach with `?menu=KEY`, instead of editing a value."""
    button: str = ''
    """What the action's button says; when empty, `Change…` for a row with a value or a secret, else `Open…`."""


@dataclass(kw_only=True)
class MenuInfo:
    """A plugin's declared settings menu, or a command's, with every row's current value."""

    title: str
    fields: list[MenuField]


@dataclass(kw_only=True)
class MenuEdited:
    """What an edit through a settings menu said, and the menu as it is now."""

    messages: list[str]
    menu: MenuInfo | None
    """`None` when the plugin no longer declares a menu, such as after it failed to load again."""


@dataclass(kw_only=True)
class CompletionInfo:
    """One Tab suggestion: `text` replaces the `start` characters before the cursor."""

    text: str
    start: int
    display: str
    meta: str | None = None


def tool_result_text(part: ToolReturnPart) -> str:
    """What the model got back from a tool, cut to `RESULT_CHARS` for display."""
    return _display_text(part.model_response_str(wrap_if_error=part.outcome != 'retried'))


def _display_text(text: str) -> str:
    if len(text) > RESULT_CHARS:
        return text[:RESULT_CHARS] + f'\n… {len(text) - RESULT_CHARS:,} more characters'
    return text


def tool_result_state(part: ToolReturnPart) -> ToolState:
    """A tool that has to be retried shows as an error; any other result as done."""
    return 'error' if part.outcome == 'retried' else 'done'


_MAX_LINE_PAIRS = 65_536
"""The most old-by-new lines of one replacement that is diffed, as `difflib`'s matching is quadratic."""


def _edit_diffs(call: EditFileCallPart | None, result: ToolReturnPart) -> list[Diff]:
    """A successful edit's replacements as line diffs, so a reloaded card counts about what the live diff did.

    Each is one unnumbered hunk, as the saved call does not say where in the file it was. An edit too
    large to diff, or that only adds or drops a final line feed, gets none: the browser shows its arguments.
    """
    if call is None or result.outcome != 'success' or (edit := call.typed_args) is None:
        return []
    pairs = edit.get('replacements')
    if not pairs:
        old, new = edit.get('old_text'), edit.get('new_text')
        if old is None or new is None:
            return []
        pairs = [ReplacementArgs(old_text=old, new_text=new)]
    diffs: list[Diff] = []
    for pair in pairs:
        old, new = _lines(pair['old_text']), _lines(pair['new_text'])
        if len(old) * len(new) > _MAX_LINE_PAIRS:
            return []
        hunk = list(difflib.unified_diff(old, new, lineterm='', n=max(len(old), len(new))))[3:]
        if not hunk and pair['old_text'] != pair['new_text']:
            return []
        diffs.append(Diff(path=edit['path'], diff='\n'.join(hunk)))
    return diffs


def _write_diff(saved: WriteDiff | None, result: ToolReturnPart) -> list[Diff]:
    """A successful write's saved diff, as the live card received it."""
    if saved is None or result.outcome != 'success':
        return []
    path, diff, truncated = saved
    return [Diff(path=path, diff=diff, truncated=truncated)]


def _lines(text: str) -> list[str]:
    """`text`'s lines as the harness diffs them: split on line feeds only, with none for an empty text."""
    return text.removesuffix('\n').split('\n') if text else []


def image_id(image: BinaryContent) -> str:
    """An image's ID in the transcript: the SHA-256 of its bytes, so it stays the same after a reload."""
    return hashlib.sha256(image.data).hexdigest()


class ImageIds:
    """The transcript IDs of a live session's images, each hashed once and forgotten once nothing holds the image."""

    def __init__(self) -> None:
        """Start knowing no image."""
        self._known: dict[int, tuple[weakref.ref[BinaryContent], str]] = {}
        """By `id()`, which stays unique while the image lives."""

    def __call__(self, image: BinaryContent) -> str:
        """The ID of `image`."""
        key = id(image)
        known = self._known.get(key)
        if known is None:
            known = self._known[key] = (weakref.ref(image, lambda _: self._known.pop(key, None)), image_id(image))
        return known[1]


def user_images(part: UserPromptPart) -> list[BinaryContent]:
    """The images a prompt carries, which the browser shows as thumbnails."""
    if isinstance(part.content, str):
        return []
    return [item for item in part.content if _is_image(item)]


def _is_image(item: UserContent) -> TypeIs[BinaryContent]:
    return isinstance(item, BinaryContent) and item.is_image


def user_text(part: UserPromptPart, *, thumbnails: bool = False) -> str:
    """A prompt's text, naming the attachments the browser does not show: images too, unless as `thumbnails`."""
    if isinstance(part.content, str):
        return part.content
    return '\n'.join(
        item if isinstance(item, str) else '[image]' if _is_image(item) else f'[{type(item).__name__}]'
        for item in part.content
        # A prompt sent as images alone has an empty text.
        if item != '' and not (thumbnails and _is_image(item))
    )


def user_item(part: UserPromptPart, *, id: str, image_ids: ImageIds | None = None, run_id: str | None = None) -> Item:
    """A prompt's transcript item: its text, and its images by `image_ids` for a session that serves them.

    Without `image_ids`, as in a saved session's preview, each image shows as `[image]`.
    """
    images = [] if image_ids is None else [image_ids(image) for image in user_images(part)]
    return Item(
        id=id, kind='user', text=user_text(part, thumbnails=image_ids is not None), images=images, run_id=run_id
    )


def history_images(messages: Sequence[ModelMessage]) -> list[BinaryContent]:
    """Every image the typed prompts of a history carry, as its transcript lists them."""
    return [
        image
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if is_typed_prompt(part)
        for image in user_images(part)
    ]


def history_items(
    messages: Sequence[ModelMessage],
    *,
    image_ids: ImageIds | None = None,
    write_diffs: Mapping[str, WriteDiff] | None = None,
) -> list[Item]:
    """The transcript items of a saved or finished history, without `history_entries`' usage lines."""
    entries = history_entries(messages, image_ids=image_ids, write_diffs=write_diffs)
    return [entry for entry in entries if isinstance(entry, Item)]


def history_entries(
    messages: Sequence[ModelMessage],
    *,
    image_ids: ImageIds | None = None,
    write_diffs: Mapping[str, WriteDiff] | None = None,
) -> list[Item | TurnSummary]:
    """The transcript of a saved or finished history: its items, each turn followed by its usage line.

    Tool results join their calls; turns are grouped as `/usage` groups them. A live session passes its `image_ids`,
    so prompts list their images; see `user_item`. `write_diffs` are the saved `write_file` diffs by call ID.
    """
    history = _HistoryEntriesContext(image_ids=image_ids, write_diffs=write_diffs or {})
    rewindable = {point.message_index for point in rewind_points(messages) if not point.reason}
    for index, message in enumerate(messages):
        if isinstance(message, ModelRequest):
            if starts_turn(message):
                _end_turn(history)
                history.usage = RunUsage()
            _add_request_entries(history, message, run_id=message.run_id if index in rewindable else None)
            continue
        history.usage.incr(message.usage)
        history.usage.requests += 1
        _add_response_entries(history, message)
    _end_turn(history)
    return history.entries


@dataclass(kw_only=True)
class _HistoryEntriesContext:
    """What `history_entries` builds across a history's messages, and what a later message's parts are joined to."""

    image_ids: ImageIds | None
    write_diffs: Mapping[str, WriteDiff]
    """Each saved `write_file` diff, by its call ID."""
    entries: list[Item | TurnSummary] = field(default_factory=list[Item | TurnSummary])
    tools: dict[str, Item] = field(default_factory=dict[str, Item])
    """Each tool call's item, by its call ID."""
    edits: dict[str, EditFileCallPart] = field(default_factory=dict[str, EditFileCallPart])
    """Each `edit_file` call, by its call ID."""
    usage: RunUsage = field(default_factory=RunUsage)
    """The usage of the turn so far."""


def _end_turn(history: _HistoryEntriesContext) -> None:
    """Follow the turn with its usage line, when it made a request."""
    if history.usage.requests:
        history.entries.append(TurnSummary(id=f'h{len(history.entries)}', usage=usage_info(history.usage)))


def _compaction_item(part: CompactionPart, *, id: str) -> Item:
    """A saved or streamed `CompactionPart` as a collapsible transcript item."""
    return Item(
        id=id,
        kind='compaction',
        name=compaction_part_label(part),
        text=_display_text(compaction_summary(part)),
        state='done',
    )


def _task_report_item(part: TaskOutputPart, *, id: str) -> Item:
    """A delivered or saved `TaskOutputPart` as a collapsible transcript item."""
    outcome = task_report_outcome(part)
    state: ToolState = 'done' if outcome == 'done' else 'interrupted' if outcome == 'cancelled' else 'error'
    return Item(
        id=id,
        kind='task_report',
        name=task_report_label(part),
        text=_display_text(task_report_body(part)),
        state=state,
    )


def _add_request_entries(history: _HistoryEntriesContext, request: ModelRequest, *, run_id: str | None) -> None:
    """Add `request`'s typed prompts, the first with `run_id`, and join its tool results to their calls."""
    for part in request.parts:
        match part:
            case UserPromptPart() if is_typed_prompt(part):
                history.entries.append(
                    user_item(part, id=f'h{len(history.entries)}', image_ids=history.image_ids, run_id=run_id)
                )
                run_id = None
            case CompactionPart() if is_effective_compaction(part):
                history.entries.append(_compaction_item(part, id=f'h{len(history.entries)}'))
            case TaskOutputPart():
                history.entries.append(_task_report_item(part, id=f'h{len(history.entries)}'))
            case ParentMessagePart():
                # A task's message from the agent that delegated it, shown where the prompt it stands for was.
                history.entries.append(Item(id=f'h{len(history.entries)}', kind='user', text=part.content))
            case ShellOutputPart():
                history.entries.append(
                    Item(
                        id=f'h{len(history.entries)}',
                        kind='tool',
                        name='shell',
                        args=json.dumps({'command': part.command}),
                        exit_code=part.exit_code,
                        text=_display_text(part.content),
                    )
                )
            case ToolReturnPart():
                _join_tool_result(history, part)
            case _:
                pass


def _join_tool_result(history: _HistoryEntriesContext, part: ToolReturnPart) -> None:
    """Give `part`'s result to its call's item, when the history holds the call."""
    if tool := history.tools.get(part.tool_call_id):
        tool.text = tool_result_text(part)
        tool.state = tool_result_state(part)
        tool.diffs = _edit_diffs(history.edits.get(part.tool_call_id), part) or _write_diff(
            history.write_diffs.get(part.tool_call_id), part
        )
        tool.exit_code = metadata_exit_code(part.metadata)


def _add_response_entries(history: _HistoryEntriesContext, response: ModelResponse) -> None:
    """Add `response`'s text, thinking, and tool calls, native ones with their results."""
    for part in response.parts:
        match part:
            case TextPart() if part.content:
                history.entries.append(Item(id=f'h{len(history.entries)}', kind='assistant', text=part.content))
            case ThinkingPart() if part.content:
                history.entries.append(Item(id=f'h{len(history.entries)}', kind='thinking', text=part.content))
            case ToolCallPart():
                _add_tool_call(history, part)
            case NativeToolCallPart():
                _add_tool_call(history, native_call(part))
            case NativeToolReturnPart():
                _join_tool_result(history, native_result(part))
            case CompactionPart() if is_effective_compaction(part):
                history.entries.append(_compaction_item(part, id=f'h{len(history.entries)}'))
            case _:
                pass


def _add_tool_call(history: _HistoryEntriesContext, part: ToolCallPart) -> None:
    """Add `part`'s tool item, interrupted until its result joins it."""
    args = part.args_as_json_str()
    tool = Item(
        id=part.tool_call_id,
        kind='tool',
        name=part.tool_name,
        args=args,
        shown_name=_shown_name(part.tool_name),
        shown_args=_shown_args(args),
        state='interrupted',
    )
    history.tools[part.tool_call_id] = tool
    history.entries.append(tool)
    if isinstance(part, EditFileCallPart):
        history.edits[part.tool_call_id] = part


def questions_info(
    request: AskUserRequest,
    *,
    asker: str | None,
    approval: ApprovalInfo | None = None,
    needs_user_approval: bool = False,
) -> Questions:
    """The browser's copy of an `ask_user_question` request, or of the question asking for an approval."""
    return Questions(
        id=request.id,
        asker=asker,
        approval=approval,
        needs_user_approval=needs_user_approval,
        questions=[
            QuestionInfo(
                header=question.header,
                question=question.question,
                multi_select=question.multi_select,
                options=[Option(label=option.label, description=option.description) for option in question.options],
            )
            for question in request.questions
        ],
    )


def _shown_name(name: str) -> str | None:
    """A tool's name with unprintable characters escaped, or `None` when it has none."""
    shown = escape_unprintable(name)
    return None if shown == name else shown


def _shown_args(args: str) -> str | None:
    """A call's JSON arguments with unprintable characters in their strings escaped, or `None` when they have none."""
    shown = _ShownJson().add(args)
    return None if shown == args else shown


@dataclass
class _ShownJson:
    """The shown copy of JSON text that arrives in fragments, escaping the unprintable characters in its strings.

    An escape cut off by the end of a fragment is held until the rest of it arrives.
    """

    in_string: bool = False
    held: str = ''

    def add(self, fragment: str) -> str:
        text = self.held + fragment
        self.held = ''
        shown: list[str] = []
        position = 0
        while position < len(text):
            if not self.in_string:
                quote = text.find('"', position)
                end = len(text) if quote < 0 else quote + 1
                shown.append(text[position:end])
                self.in_string = quote >= 0
                position = end
                continue
            run = _STRING_RUN.match(text, position)
            assert run is not None, 'the pattern matches an empty string'
            # `strict=False`: a model's unfinished arguments may hold raw control characters.
            written: str = json.loads(f'"{run[0]}"', strict=False)
            escaped = escape_unprintable(written)
            shown.append(run[0] if escaped == written else json.dumps(escaped, ensure_ascii=False)[1:-1])
            position = run.end()
            if position == len(text):
                break
            if text[position] == '"':
                self.in_string = False
            elif _UNFINISHED_ESCAPE.fullmatch(text, position):
                self.held = text[position:]
                break
            shown.append(text[position])
            position += 1
        return ''.join(shown)


class EventTranslator:
    """Turn one conversation's stream events into item messages, keeping what a later event needs.

    A part's index is only unique within one model response, so each `PartStartEvent` starts a new
    item and takes the index over. A `run_code` cell is shown as soon as the model starts writing it,
    with its source streaming in, because code mode runs its statements and their tool calls
    (`SandboxCallStartedEvent`) while it is still being written. A file write's diff arrives before
    the write and is shown once it lands.
    """

    def __init__(self, *, scope: str = '') -> None:
        """`scope` starts every item ID, so a delegated task's items cannot take the session's IDs."""
        self._scope = scope
        self._parts: dict[int, str] = {}
        self._count = 0
        self._file_changes = FileChangeTracker()
        self._streamed: dict[str, _ShownJson] = {}
        """`run_code` cells already shown from their streamed part, so their call event only completes them."""
        self._compaction_id: str | None = None
        """In-progress compaction item waiting for its `CompactionEndEvent`."""

    def reset(self) -> None:
        """Forget the ended turn's parts, pending writes and streamed cells; item IDs stay unique."""
        self._parts.clear()
        self._file_changes.clear()
        self._streamed.clear()
        self._compaction_id = None

    def translate(self, event: AgentStreamEvent) -> list[ItemMessage]:
        """The item messages `event` makes; none for an event the browser does not show."""
        messages = self._translate(event)
        if not self._scope:
            return messages
        return [
            ItemAdded(item=replace(message.item, id=self._scope + message.item.id))
            if isinstance(message, ItemAdded)
            else replace(message, id=self._scope + message.id)
            for message in messages
        ]

    def _clear_pending_compaction(self) -> list[ItemMessage]:
        """Remove an unfinished compaction placeholder when compaction was skipped or declined."""
        if self._compaction_id is None:
            return []
        item_id, self._compaction_id = self._compaction_id, None
        return [CompactionSkipped(id=item_id)]

    def _finish_compaction(self, *, label: str, summary: str) -> list[ItemMessage]:
        summary = _display_text(summary)
        if self._compaction_id is not None:
            item_id, self._compaction_id = self._compaction_id, None
            return [CompactionDone(id=item_id, name=label, text=summary)]
        self._count += 1
        return [
            ItemAdded(item=Item(id=f'live{self._count}', kind='compaction', name=label, text=summary, state='done'))
        ]

    def _compaction(self, event: AgentStreamEvent) -> list[ItemMessage] | None:
        """Translate compaction lifecycle and provider-streamed `CompactionPart` events, or `None` for other events."""
        if isinstance(event, CompactionStartEvent):
            if event.cancelled:
                return []
            cleared = self._clear_pending_compaction()
            self._count += 1
            item_id = f'live{self._count}'
            self._compaction_id = item_id
            return [
                *cleared,
                ItemAdded(
                    item=Item(id=item_id, kind='compaction', name=compaction_start_label(event), state='running')
                ),
            ]
        if isinstance(event, CompactionEndEvent):
            return self._finish_compaction(
                label=compaction_end_label(event), summary=compaction_summary(event.record.part)
            )
        if isinstance(event, PartEndEvent) and isinstance(event.part, CompactionPart):
            if not is_effective_compaction(event.part):
                return []
            return self._finish_compaction(
                label=compaction_part_label(event.part), summary=compaction_summary(event.part)
            )
        return None

    def _enqueued_reports(self, event: EnqueuedMessagesEvent) -> list[ItemMessage]:
        items: list[ItemMessage] = []
        for message in event.messages:
            if not isinstance(message, ModelRequest):
                continue
            for part in message.parts:
                if isinstance(part, TaskOutputPart):
                    self._count += 1
                    items.append(ItemAdded(item=_task_report_item(part, id=f'live{self._count}')))
        return items

    def _translate(self, event: AgentStreamEvent) -> list[ItemMessage]:
        event = native_stream_event(event) or event
        if (compaction := self._compaction(event)) is not None:
            return compaction
        if isinstance(event, EnqueuedMessagesEvent):
            return self._enqueued_reports(event)
        if isinstance(event, PartStartEvent):
            return [*self._clear_pending_compaction(), *self._start(event)]
        if isinstance(event, PartDeltaEvent):
            return self._delta(event)
        if isinstance(event, (SandboxCallStartedEvent, SandboxCallFinishedEvent)):
            return self._sandbox_call(event)
        if isinstance(event, FunctionToolCallEvent):
            cleared = self._clear_pending_compaction()
            part = event.part
            args = part.args_as_json_str()
            if self._streamed.pop(part.tool_call_id, None) is not None:
                return [*cleared, ToolArgs(id=part.tool_call_id, args=args, shown_args=_shown_args(args))]
            item = Item(
                id=part.tool_call_id,
                kind='tool',
                name=part.tool_name,
                args=args,
                shown_name=_shown_name(part.tool_name),
                shown_args=_shown_args(args),
                state='running',
            )
            return [*cleared, ItemAdded(item=item)]
        if isinstance(event, FunctionToolResultEvent):
            result = event.part
            state = tool_result_state(result)
            messages: list[ItemMessage] = [ToolDone(id=result.tool_call_id, text=tool_result_text(result), state=state)]
            if (exit_code := metadata_exit_code(result.metadata)) is not None:
                messages.append(ShellDone(id=result.tool_call_id, exit_code=exit_code))
            return messages
        return self._harness(event)

    @staticmethod
    def _sandbox_call(event: SandboxCallStartedEvent | SandboxCallFinishedEvent) -> list[ItemMessage]:
        if isinstance(event, SandboxCallStartedEvent):
            call = event.call
            parent = _parent(call.tool_call_id)
            args = call.args_as_json_str()
            sub = SubCall(
                id=call.tool_call_id,
                name=call.tool_name,
                args=args,
                shown_name=_shown_name(call.tool_name),
                shown_args=_shown_args(args),
            )
            return [] if parent is None else [SubCallAdded(id=parent, call=sub)]
        result = event.result
        parent = _parent(result.tool_call_id)
        state = tool_result_state(result)
        done = SubCallDone(id=parent or '', call_id=result.tool_call_id, text=tool_result_text(result), state=state)
        return [] if parent is None else [done]

    def _start(self, event: PartStartEvent) -> list[ItemMessage]:
        part = event.part
        if isinstance(part, ToolCallPart) and part.tool_name == MONTY_TOOL:
            self._parts[event.index] = part.tool_call_id
            stream = self._streamed[part.tool_call_id] = _ShownJson()
            args = part.args if isinstance(part.args, str) else part.args_as_json_str() if part.args else ''
            shown = stream.add(args)
            item = Item(
                id=part.tool_call_id,
                kind='tool',
                name=MONTY_TOOL,
                args=args,
                shown_args=None if shown == args else shown,
                state='running',
            )
            return [ItemAdded(item=item)]
        if not isinstance(part, TextPart | ThinkingPart):
            self._parts.pop(event.index, None)
            return []
        self._count += 1
        item_id = f'live{self._count}'
        self._parts[event.index] = item_id
        kind: ItemKind = 'assistant' if isinstance(part, TextPart) else 'thinking'
        return [ItemAdded(item=Item(id=item_id, kind=kind, text=part.content))]

    def _delta(self, event: PartDeltaEvent) -> list[ItemMessage]:
        delta = event.delta
        item_id = self._parts.get(event.index)
        if item_id is None:
            return []
        if isinstance(delta, TextPartDelta | ThinkingPartDelta) and delta.content_delta:
            return [TextDelta(id=item_id, text=delta.content_delta)]
        if isinstance(delta, ToolCallPartDelta) and isinstance(delta.args_delta, str) and delta.args_delta:
            # A provider that streams arguments as objects sends them whole with the call event instead.
            text = delta.args_delta
            # Only a `run_code` cell's part keeps its index without a text or thinking delta.
            stream = self._streamed.get(item_id)
            shown = text if stream is None else stream.add(text)
            return [ArgsDelta(id=item_id, text=text, shown_text=None if shown == text else shown)]
        return []

    def _harness(self, event: AgentStreamEvent) -> list[ItemMessage]:
        """Shell output and file diffs from harness capability events, tied to their tool call."""
        if isinstance(event, CommandOutputEvent) and event.tool_call_id is not None:
            if (parent := _parent(event.tool_call_id)) is not None:
                return [SubCallOutput(id=parent, call_id=event.tool_call_id, text=event.text)]
            return [ToolOutput(id=event.tool_call_id, text=event.text)]
        if isinstance(event, CommandFinishedEvent) and event.tool_call_id is not None:
            return [ShellDone(id=event.tool_call_id, exit_code=event.exit_code)]
        if isinstance(event, FileChangeRequestedEvent) and event.operation == 'write':
            self._file_changes.record(event)
        elif isinstance(event, FileEditedEvent) and event.tool_call_id is not None:
            diff = Diff(path=event.path, diff=event.diff, truncated=event.truncated)
            return [DiffAdded(id=event.tool_call_id, diff=diff)]
        elif isinstance(event, FileWrittenEvent) and event.tool_call_id is not None:
            if (request := self._file_changes.take_write(event)) is not None:
                diff = Diff(path=event.path, diff=request.diff, truncated=request.truncated)
                return [DiffAdded(id=event.tool_call_id, diff=diff)]
        return []


def _parent(tool_call_id: str) -> str | None:
    """The `run_code` cell a sandbox call belongs to, from its `PARENT__N` id; `None` for a top-level call."""
    nested = NESTED_CALL.fullmatch(tool_call_id)
    return None if nested is None else nested['parent']


class ItemLog:
    """The current turn's items, kept in step with what browsers were sent, for one that connects mid-turn."""

    def __init__(self) -> None:
        self.items: dict[str, Item] = {}

    def clear(self) -> None:
        self.items.clear()

    def apply(self, message: ItemMessage) -> None:
        """Change the logged items as a browser applies `message`."""
        if isinstance(message, ItemAdded):
            self.items[message.item.id] = replace(
                message.item, diffs=list(message.item.diffs), calls=list(message.item.calls)
            )
            return
        item = self.items.get(message.id)
        if item is None:
            return
        match message:
            case TextDelta():
                item.text += message.text
            case ArgsDelta():
                if message.shown_text is not None or item.shown_args is not None:
                    shown = item.args if item.shown_args is None else item.shown_args
                    item.shown_args = shown + (message.text if message.shown_text is None else message.shown_text)
                item.args += message.text
            case ToolArgs():
                item.args, item.shown_args = message.args, message.shown_args
            case ToolOutput():
                item.output += message.text
            case ToolDone():
                item.text, item.state = message.text, message.state
            case ShellDone():
                item.exit_code = message.exit_code
            case DiffAdded():
                item.diffs.append(message.diff)
            case CompactionDone():
                item.name, item.text, item.state = message.name, message.text, 'done'
            case CompactionSkipped():
                self.items.pop(message.id, None)
            case SubCallAdded() | SubCallOutput() | SubCallDone():
                self._apply_sub_call(item, message)
            case _:
                assert_never(message)

    @staticmethod
    def _apply_sub_call(item: Item, message: SubCallAdded | SubCallOutput | SubCallDone) -> None:
        if isinstance(message, SubCallAdded):
            item.calls.append(replace(message.call))
            return
        for call in item.calls:
            if call.id == message.call_id:
                if isinstance(message, SubCallOutput):
                    call.output += message.text
                else:
                    call.text, call.state = message.text, message.state
