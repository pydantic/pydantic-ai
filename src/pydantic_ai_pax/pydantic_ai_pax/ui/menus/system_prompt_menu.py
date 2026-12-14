"""`/system_prompt`: see the instructions the model receives, and edit your own.

Your instructions are the `run.instructions` setting. Pax sends them after its built-in instructions,
the repository's AGENTS.md, and plugin instructions, which this menu shows but cannot change: yours add
to them and replace none. Clearing yours restores Pax's defaults. The menu is a `SettingsMenu`, so the
terminal and the web UI show the same rows, each asking through its own `Dialogs`.
"""

from collections.abc import Callable, Sequence
from itertools import takewhile

from anyio import to_thread

from pydantic_ai._deferred_capabilities import parse_loaded_capabilities
from pydantic_ai.messages import (
    CapabilityInstructionSource,
    CompactionPart,
    InstructionBaselinePart,
    InstructionDeltaPart,
    InstructionId,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
)
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.plugins.menus import Dialogs, FieldRow, SettingsMenu
from pydantic_ai_pax.ui.menus.dialogs import run_settings_menu
from pydantic_ai_pax.ui.menus.field_menu import Runners
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

_KEY = 'run.instructions'
INSTRUCTIONS = 'instructions'
APPEND = 'append'
PROMPT = 'prompt'
NONE = 'none'
"""What the instructions row shows while you have none."""
_SUMMARY_CHARS = 40
_ADDED = (
    "Sent after Pax's built-in instructions, AGENTS.md, and plugin instructions, "
    'which stay as they are. Changes apply from your next prompt.'
)


def sent_instructions(messages: Sequence[ModelMessage]) -> str | None:
    """What the model received with the latest request in `messages` it answered; `None` before any.

    That is the system prompt parts it still saw, then the instructions of the request the latest response
    answers, then the instruction changes appended since, such as an edited AGENTS.md. A request after that
    response, such as a final tool return, was never sent.
    """
    answered = [
        (index, request)
        for index, (request, response) in enumerate(zip(messages, messages[1:]))
        if isinstance(request, ModelRequest) and isinstance(response, ModelResponse)
    ]
    if not answered:
        return None
    index, latest = answered[-1]
    sent = messages[: index + 1]
    changes = [change.render() for change in _appended_changes(sent)]
    instructions = [latest.instructions] if latest.instructions else []
    return '\n\n'.join([*_system_prompts(sent), *instructions, *changes])


def _system_prompts(messages: Sequence[ModelMessage]) -> list[str]:
    """The system prompt parts the last request in `messages` was sent with, in history order.

    The opening requests' leading parts are the standing prompt, which a compaction keeps; another part counts from
    the latest compaction on, and a `'request'`-scoped one only in its own request, adjacent requests counted as one.
    """
    standing = _standing_prompt(messages)
    parts = [(part, message) for message in messages for part in message.parts]
    compacted = max((i for i, (part, _) in enumerate(parts) if _compacts(part)), default=-1)
    latest = list(takewhile(lambda m: isinstance(m, ModelRequest), reversed(messages)))
    later = [
        part
        for part, message in parts[compacted + 1 :]
        if isinstance(part, SystemPromptPart)
        and (part.scope == 'conversation' or any(message is request for request in latest))
        and not any(part is kept for kept in standing)
    ]
    return [part.content for part in [*standing, *later]]


def _compacts(part: object) -> bool:
    """Whether `part` is a compaction that took effect; one without a summary or encrypted content is a no-op."""
    return isinstance(part, CompactionPart) and (bool(part.encrypted_content) or part.has_content())


def _standing_prompt(messages: Sequence[ModelMessage]) -> list[SystemPromptPart]:
    """The conversation-scoped system prompt parts the history opens with, its opening requests counted as one."""
    parts = [part for message in takewhile(lambda m: isinstance(m, ModelRequest), messages) for part in message.parts]
    end = next(
        (i for i, part in enumerate(parts) if not isinstance(part, SystemPromptPart) or part.scope == 'request'),
        len(parts),
    )
    return [part for part in parts[:end] if isinstance(part, SystemPromptPart)]


def _appended_changes(messages: Sequence[ModelMessage]) -> list[InstructionDeltaPart]:
    """The instruction changes the last request in `messages` was sent after its instructions, in history order.

    A change to an instruction block counts until a later baseline, whose instructions already hold it; a loaded
    capability's statements, which no baseline restates, count until a compaction. Changes below `'operator'`
    authority reach the model as data, not instructions.
    """
    loaded = {InstructionId(CapabilityInstructionSource(name)) for name in parse_loaded_capabilities(messages)}
    changes: list[InstructionDeltaPart] = []
    for part in (part for message in messages for part in message.parts):
        if _compacts(part):
            changes = []
        elif isinstance(part, InstructionBaselinePart):
            changes = [change for change in changes if change.id in loaded]
        elif isinstance(part, InstructionDeltaPart) and part.authority == 'operator' and part.id is not None:
            changes.append(part)
    return changes


def summary(text: str) -> str:
    """`text`'s first line, cut to fit a menu row, and how many lines it has; `none` when empty.

    Control characters are made inert: the text can come from a repository's project file.
    """
    if not text:
        return NONE
    lines = text.splitlines()
    first = terminal_text(lines[0])
    if len(first) > _SUMMARY_CHARS:
        first = first[: _SUMMARY_CHARS - 1] + '…'
    return f'{first} ({len(lines)} line{"s" if len(lines) != 1 else ""})'


class SystemPromptSource:
    """The rows `/system_prompt` lists, and the edits its actions make, all through `context`."""

    title = 'System prompt'

    def __init__(self, context: CommandContext, *, history: Callable[[], Sequence[ModelMessage]]) -> None:
        """`history` is the conversation, whose latest request shows the full system prompt."""
        self._context = context
        self._history = history

    @property
    def instructions(self) -> str:
        """Your saved instructions; empty when you have none."""
        return self._context.settings.instructions

    def full_prompt(self) -> str:
        """What the model last received, or what it will receive when nothing was sent yet."""
        sent = sent_instructions(self._history())
        if sent is None:
            return (
                "Nothing was sent in this conversation yet. Your next prompt sends Pax's built-in "
                'instructions, AGENTS.md, and plugin instructions, followed by yours.'
            )
        return sent or 'The latest request had no system prompt.'

    def rows(self) -> list[FieldRow]:
        """Your instructions, appending to them, and the full prompt; each opens a dialog."""
        project = self._context.from_project(_KEY)
        return [
            FieldRow(
                key=INSTRUCTIONS,
                label='Your instructions',
                description=_ADDED,
                default=NONE,
                note='the project file sets them again at next start' if project else '',
                button='Edit…',
            ),
            FieldRow(
                key=APPEND,
                label='Append to yours',
                description='Add a paragraph after your instructions, with a blank line between.',
                default='',
                button='Append…',
            ),
            FieldRow(
                key=PROMPT,
                label='Full system prompt',
                description="What the model received with this conversation's latest request, yours included. "
                'Read-only.',
                default='',
                button='View…',
            ),
        ]

    def current(self, row: FieldRow) -> str:
        """A summary of your instructions; the other rows have no value."""
        return summary(self.instructions) if row.key == INSTRUCTIONS else ''

    def problem(self, row: FieldRow, text: str) -> str | None:
        """Only your instructions take a value, as one line; the others are opened."""
        return None if row.key == INSTRUCTIONS else f'{row.label} takes no value; open it instead.'

    def apply(self, row: FieldRow, raw: str) -> str:
        """Replace your instructions with `raw`."""
        if (problem := self.problem(row, raw)) is not None:
            raise ValueError(problem)
        return self._save(raw.strip())

    def reset(self, row: FieldRow) -> str:
        """Remove your instructions, leaving Pax's defaults."""
        if row.key != INSTRUCTIONS:
            return f'{row.label} has nothing to reset.'
        if not self.instructions:
            return 'You have no instructions to remove.'
        return self._save('')

    async def edit(self, dialogs: Dialogs) -> list[str]:
        """Edit your instructions in a multi-line dialog; emptying them removes them."""
        edited = await dialogs.text(
            title='Edit your instructions',
            label='Your instructions',
            initial=self.instructions,
            description=_ADDED,
            multiline=True,
        )
        if edited is None or edited == self.instructions:
            return []
        # Saving waits for any other save of a setting, so it runs off the loop, as the source's methods do.
        return [await to_thread.run_sync(self._save, edited)]

    async def append(self, dialogs: Dialogs) -> list[str]:
        """Add a paragraph after your instructions."""
        added = await dialogs.text(
            title='Append to your instructions',
            label='New paragraph',
            description='Added after your instructions, with a blank line between.',
            multiline=True,
        )
        if not added:
            return []
        return [await to_thread.run_sync(self._save, '\n\n'.join(part for part in (self.instructions, added) if part))]

    async def view(self, dialogs: Dialogs) -> list[str]:
        """Show the full system prompt, read-only."""
        await dialogs.view(title='System prompt (read-only)', text=self.full_prompt())
        return []

    def _save(self, text: str) -> str:
        if text:
            self._context.set_setting([_KEY, text])
        else:
            self._context.reset_setting(_KEY)
        saved = 'Saved your instructions.' if text else 'Removed your instructions.'
        return f'{saved} They apply from your next prompt.'


def system_prompt_menu(context: CommandContext, *, history: Callable[[], Sequence[ModelMessage]]) -> SettingsMenu:
    """`/system_prompt`'s rows as a declared menu, which the terminal runs and the web UI shows."""
    source = SystemPromptSource(context, history=history)
    return SettingsMenu(
        source=source,
        actions={INSTRUCTIONS: source.edit, APPEND: source.append, PROMPT: source.view},
        searchable=False,
    )


async def system_prompt_command(
    context: CommandContext,
    args: list[str],
    *,
    history: Callable[[], Sequence[ModelMessage]],
    runners: Runners | None = None,
) -> str:
    """Show the menu; edits save as they happen."""
    if args:
        raise ValueError('Usage: /system_prompt. To set your instructions directly: /set run.instructions TEXT')
    messages = await run_settings_menu(system_prompt_menu(context, history=history), runners)
    return '\n'.join(messages) or 'No changes.'
