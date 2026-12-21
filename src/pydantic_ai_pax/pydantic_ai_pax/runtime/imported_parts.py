"""What another agent's harness added to a conversation Pax imported, as registered capability parts.

Claude Code and Codex add structures of their own to the conversation they send the model: reminders, attached
files, memory files, command output. Each becomes a `DataCapabilityPart` whose `source` is an `ImportedSource`, so it
reaches the model as framed data with no authority, whatever it says. Its content is the harness's text as it
rendered it, native tags such as `<system-reminder>` included.

`type` is what the harness called the structure, such as an attachment type or a tag, where it named one. The
classes are found by the tables below, which map that name to the class that frames it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, TypeVar

from pydantic_ai.messages import (
    DataCapabilityPart,
    ImportedSource,
    InstructionCapabilityPart,
    OperatorSource,
    OperatorText,
    UserContent,
)

_Content = TypeVar('_Content', bound='str | Sequence[UserContent]')


@dataclass(kw_only=True)
class ImportedPart(DataCapabilityPart[_Content], _register=False):
    """Content another harness added, framed as data."""

    type: str | None = None
    """What the harness called the structure, such as an attachment type, rendered as an attribute on the frame."""


# Claude Code.


@dataclass(kw_only=True)
class ClaudeCodeReminderPart(
    ImportedPart[str], namespace='claude_code', name='reminder', tag='claude_code_reminder', attributes=('type',)
):
    """Session state Claude Code reminded the model of in `<system-reminder>`s, and any attachment not listed below."""


@dataclass(kw_only=True)
class ClaudeCodeFilePart(
    ImportedPart[str | Sequence[UserContent]],
    namespace='claude_code',
    name='file',
    tag='claude_code_file',
    attributes=('type',),
):
    """A file or directory Claude Code attached."""


@dataclass(kw_only=True)
class ClaudeCodeMemoryPart(
    ImportedPart[str], namespace='claude_code', name='memory', tag='claude_code_memory', attributes=('type',)
):
    """The `CLAUDE.md` files Claude Code loaded."""


@dataclass(kw_only=True)
class ClaudeCodeSetupPart(
    ImportedPart[str], namespace='claude_code', name='setup', tag='claude_code_setup', attributes=('type',)
):
    """What Claude Code listed of its own setup: skills, agents, tools, MCP servers, environment, model."""


@dataclass(kw_only=True)
class ClaudeCodeCommandPart(
    ImportedPart[str], namespace='claude_code', name='command', tag='claude_code_command', attributes=('type',)
):
    """A slash command the user ran in Claude Code, its output, or the caveat Claude Code added about it."""


@dataclass(kw_only=True)
class ClaudeCodeShellPart(
    ImportedPart[str], namespace='claude_code', name='shell', tag='claude_code_shell', attributes=('type',)
):
    """A shell command the user ran in Claude Code with `!`, and its output."""


@dataclass(kw_only=True)
class ClaudeCodeTaskNotificationPart(
    ImportedPart[str],
    namespace='claude_code',
    name='task_notification',
    tag='claude_code_task_notification',
    attributes=('type',),
):
    """A notification from a background task of Claude Code's."""


@dataclass(kw_only=True)
class ClaudeCodeAgentMessagePart(
    ImportedPart[str],
    namespace='claude_code',
    name='agent_message',
    tag='claude_code_agent_message',
    attributes=('type',),
):
    """A message to the session from another Claude Code session."""


@dataclass(kw_only=True)
class ClaudeCodeSkillPart(
    ImportedPart[str | Sequence[UserContent]],
    namespace='claude_code',
    name='skill',
    tag='claude_code_skill',
    attributes=('type',),
):
    """A skill's body, which Claude Code loaded when the skill was invoked."""


@dataclass(kw_only=True)
class ClaudeCodeNoticePart(
    ImportedPart[str | Sequence[UserContent]],
    namespace='claude_code',
    name='notice',
    tag='claude_code_notice',
    attributes=('type',),
):
    """Any other message Claude Code added to the conversation, such as a scheduled prompt or a notice."""


ClaudeCodePart = (
    ClaudeCodeReminderPart
    | ClaudeCodeFilePart
    | ClaudeCodeMemoryPart
    | ClaudeCodeSetupPart
    | ClaudeCodeCommandPart
    | ClaudeCodeShellPart
    | ClaudeCodeTaskNotificationPart
    | ClaudeCodeAgentMessagePart
    | ClaudeCodeSkillPart
    | ClaudeCodeNoticePart
)

_SETUP_LISTINGS = {
    'skill_listing': 'its skills',
    'agent_listing_delta': 'its sub-agent types',
    'deferred_tools_delta': 'its deferred tools',
    'mcp_instructions_delta': "its MCP servers' instructions",
    'environment': 'its environment (working directory, platform)',
    'model': 'the model it ran',
    'session_context': 'its session context',
}
"""Setup attachments that only listed Claude Code's own setup, by what they listed: each becomes a one-line note.

Pax has its own tools, skills, and environment, so the listings would only cost tokens and mislead the model.
`remote_session_change` is setup too, but not a listing, so it stays whole, as do `instructions` (`CLAUDE.md`).
"""

_CLAUDE_CODE_ATTACHMENTS: dict[str, type[ClaudeCodePart]] = {
    **dict.fromkeys(('file', 'edited_text_file', 'compact_file_reference', 'directory'), ClaudeCodeFilePart),
    **dict.fromkeys(('instructions', 'nested_memory'), ClaudeCodeMemoryPart),
    **dict.fromkeys((*_SETUP_LISTINGS, 'remote_session_change'), ClaudeCodeSetupPart),
}
"""The class for each attachment type that is not session state; the rest are `ClaudeCodeReminderPart`s."""

_CLAUDE_CODE_TAGS: dict[str, type[ClaudeCodePart]] = {
    **dict.fromkeys(
        ('<command-name>', '<command-message>', '<local-command-stdout>', '<local-command-caveat>'),
        ClaudeCodeCommandPart,
    ),
    **dict.fromkeys(('<bash-input>', '<bash-stdout>', '<bash-stderr>'), ClaudeCodeShellPart),
    '<task-notification>': ClaudeCodeTaskNotificationPart,
    '<agent-message': ClaudeCodeAgentMessagePart,
    '<system-reminder>': ClaudeCodeReminderPart,
    'Base directory for this skill': ClaudeCodeSkillPart,
}
"""The class for a message that starts with the tag, which Claude Code gives a message of its own with no type."""

CLAUDE_CODE = ImportedSource('Claude Code')
CODEX = ImportedSource('Codex')


def claude_code_attachment(attachment_type: str, content: str, *, at: datetime) -> ClaudeCodePart:
    """What Claude Code rendered for an attachment of `attachment_type`, or a one-line note for a listing of its setup."""
    if listed := _SETUP_LISTINGS.get(attachment_type):
        content = f"Claude Code's harness listed {listed} here, for its own setup; none of it applies in Pax."
    cls = _CLAUDE_CODE_ATTACHMENTS.get(attachment_type, ClaudeCodeReminderPart)
    return cls(content=content, source=CLAUDE_CODE, type=attachment_type, timestamp=at)


def claude_code_queued(content: str, *, type: str, from_peer: bool, at: datetime) -> ClaudeCodePart:
    """A queued message that was not typed: another session's, or a background task's notification."""
    cls = ClaudeCodeAgentMessagePart if from_peer or '<agent-message' in content else ClaudeCodeTaskNotificationPart
    return cls(content=content, source=CLAUDE_CODE, type=type, timestamp=at)


def claude_code_tagged(content: str, *, at: datetime) -> ClaudeCodePart | None:
    """What Claude Code wrote on the user's channel as a message of its own, by its leading tag, or `None` for other text."""
    stripped = content.lstrip()
    cls = next((cls for prefix, cls in _CLAUDE_CODE_TAGS.items() if stripped.startswith(prefix)), None)
    return None if cls is None else cls(content=content, source=CLAUDE_CODE, timestamp=at)


def claude_code_command(content: str, *, at: datetime) -> ClaudeCodeCommandPart | ClaudeCodeShellPart | None:
    """A slash command or `!` line, or what answered it, which Claude Code writes as an ordinary user message.

    Only these tags are taken as Claude Code's on a message the transcript doesn't mark `isMeta`: other text the user
    typed, such as one starting with `<system-reminder>`, stays the user's prompt.
    """
    tagged = claude_code_tagged(content, at=at)
    return tagged if isinstance(tagged, ClaudeCodeCommandPart | ClaudeCodeShellPart) else None


def claude_code_meta(content: str, files: Sequence[UserContent], *, at: datetime) -> ClaudeCodePart:
    """An `isMeta` message of Claude Code's: by its leading tag, else a notice. Only a skill or notice carries files."""
    tagged = claude_code_tagged(content, at=at)
    if files:
        cls = ClaudeCodeSkillPart if isinstance(tagged, ClaudeCodeSkillPart) else ClaudeCodeNoticePart
        return cls(content=[content, *files] if content else list(files), source=CLAUDE_CODE, type='meta', timestamp=at)
    if tagged is None and '<agent-message' in content:
        # Another session's message, quoted after the text that introduces it.
        return ClaudeCodeAgentMessagePart(content=content, source=CLAUDE_CODE, type='meta', timestamp=at)
    return tagged or ClaudeCodeNoticePart(content=content, source=CLAUDE_CODE, type='meta', timestamp=at)


# Codex.


@dataclass(kw_only=True)
class CodexEnvironmentPart(
    ImportedPart[str], namespace='codex', name='environment', tag='codex_environment', attributes=('type',)
):
    """The working directory, shell and sandbox policy Codex described in `<environment_context>`."""


@dataclass(kw_only=True)
class CodexInstructionsPart(
    ImportedPart[str], namespace='codex', name='instructions', tag='codex_instructions', attributes=('type',)
):
    """The `AGENTS.md` files and user instructions Codex loaded."""


@dataclass(kw_only=True)
class CodexDeveloperPart(
    ImportedPart[str], namespace='codex', name='developer', tag='codex_developer', attributes=('type',)
):
    """A developer message Codex's harness added, such as its permissions or collaboration mode."""


@dataclass(kw_only=True)
class CodexSkillPart(ImportedPart[str], namespace='codex', name='skill', tag='codex_skill', attributes=('type',)):
    """A skill Codex loaded."""


@dataclass(kw_only=True)
class CodexShellPart(ImportedPart[str], namespace='codex', name='shell', tag='codex_shell', attributes=('type',)):
    """A shell command the user ran in Codex, and its output."""


@dataclass(kw_only=True)
class CodexTurnAbortedPart(
    ImportedPart[str], namespace='codex', name='turn_aborted', tag='codex_turn_aborted', attributes=('type',)
):
    """Codex's note that the user interrupted a turn."""


@dataclass(kw_only=True)
class CodexAgentNotificationPart(
    ImportedPart[str],
    namespace='codex',
    name='agent_notification',
    tag='codex_agent_notification',
    attributes=('type',),
):
    """A notification or message from another of Codex's agents."""


@dataclass(kw_only=True)
class CodexContextPart(
    ImportedPart[str | Sequence[UserContent]],
    namespace='codex',
    name='context',
    tag='codex_context',
    attributes=('type',),
):
    """Any other context Codex added, and what its compaction kept."""


CodexPart = (
    CodexEnvironmentPart
    | CodexInstructionsPart
    | CodexDeveloperPart
    | CodexSkillPart
    | CodexShellPart
    | CodexTurnAbortedPart
    | CodexAgentNotificationPart
    | CodexContextPart
)

_CODEX_KINDS: dict[str, type[CodexPart]] = {
    'environment_context': CodexEnvironmentPart,
    'user_instructions': CodexInstructionsPart,
    'skill': CodexSkillPart,
    'user_shell_command': CodexShellPart,
    'turn_aborted': CodexTurnAbortedPart,
    **dict.fromkeys(('subagent_notification', 'agent_message_board_notification'), CodexAgentNotificationPart),
}
"""The class for each kind of context Codex added on the user's channel; any other is a `CodexContextPart`."""


def _codex_class(kind: str, role: str) -> type[CodexPart]:
    if role == 'developer':
        return CodexDeveloperPart
    if kind.startswith('agents_md.'):
        return CodexInstructionsPart
    if kind.startswith('agent_message:'):
        return CodexAgentNotificationPart
    return _CODEX_KINDS.get(kind, CodexContextPart)


def codex_part(content: str, files: Sequence[UserContent] = (), *, kind: str, role: str, at: datetime) -> CodexPart:
    """What Codex added, by its `kind`, such as a tag, or by its `role` when it is the developer's."""
    if files:
        # Only what compaction kept has files, which is context.
        return CodexContextPart(
            content=[content, *files] if content else list(files), source=CODEX, type=kind, timestamp=at
        )
    return _codex_class(kind, role)(content=content, source=CODEX, type=kind, timestamp=at)


# Pax's own notes.


@dataclass(kw_only=True)
class ImportNotePart(InstructionCapabilityPart, namespace='pax', name='import_note'):
    """Pax's note on the change of harness at the start or the end of an imported conversation, or on a compaction in it."""

    moment: Literal['start', 'end', 'compaction']


INTERRUPT_NOTE = (
    'The user interrupted your previous turn. Do not continue that work unless they ask you to. Tool calls that were '
    'running may have partly run: check their effects before retrying any of them.'
)
"""What the model is told in the next run's first request once the user stopped a turn."""


@dataclass(kw_only=True)
class InterruptNotePart(InstructionCapabilityPart, namespace='pax', name='interrupt_note'):
    """Pax's note that the user stopped the turn before this request."""


def interrupt_note(at: datetime) -> InterruptNotePart:
    """The interrupt note, in Pax's own words."""
    return InterruptNotePart(content=OperatorText(INTERRUPT_NOTE), source=OperatorSource(), timestamp=at)


def import_note(content: str, *, moment: Literal['start', 'end', 'compaction'], at: datetime) -> ImportNotePart:
    """`content` as Pax's own words, from the application: the session ID in it is not text anyone else wrote."""
    return ImportNotePart(content=OperatorText(content), source=OperatorSource(), moment=moment, timestamp=at)
