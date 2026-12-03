"""Where a conversation can be rewound or forked: run-start prompt boundaries in retained history."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from pydantic_ai.messages import (
    BinaryContent,
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    SystemPromptPart,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai_harness.compaction._summary import summary_time
from pydantic_ai_pax.runtime.imported_history import is_typed_prompt

_PREDATES_CONTEXT = 'predates rewritten context'


@dataclass(kw_only=True)
class RewindPoint:
    """An editable user prompt at a run boundary in retained history."""

    message_index: int
    text: str
    images: tuple[BinaryContent, ...]
    reason: str = ''
    """Why it cannot be rewound to; empty when it can."""


@dataclass(frozen=True, kw_only=True)
class ForkPoint:
    """A point in retained history where the conversation can be forked into a new session."""

    turn: int
    """1-based turn number in the retained history, or `0` for earlier history without a typed user prompt."""
    message_count: int
    """How many leading messages of the retained history the fork keeps (`messages[:message_count]`)."""
    prompt: str
    """The prompt that started this turn; empty when `turn == 0`."""
    response: str
    """Text of the latest assistant response in this turn, for the picker preview."""
    current: bool = False
    """Whether this point copies the full current conversation."""
    reason: str = ''
    """Why the conversation cannot be forked here; empty when it can."""


def rewind_points(messages: Sequence[ModelMessage]) -> list[RewindPoint]:
    """Run-start prompts, oldest first, never a steering message amid unfinished tool calls."""
    context_time = _context_time(messages)
    return [
        _rewind_point(message_index=index, prompts=prompts, context_time=context_time)
        for index, prompts in _run_start_prompts(messages)
    ]


def fork_points(messages: Sequence[ModelMessage]) -> list[ForkPoint]:
    """Turn boundaries where retained history can be forked, oldest first.

    Forking after a turn keeps everything up to the next run-start prompt, or all of `messages` for
    the current point. Cutting before a prompt that predates rewritten context is disabled, while
    forking the full current conversation is always allowed.
    """
    if not messages:
        return []
    context_time = _context_time(messages)
    starts = _run_start_prompts(messages)
    if not starts:
        return [
            ForkPoint(
                turn=0,
                message_count=len(messages),
                prompt='',
                response=_last_response_text(messages),
                current=True,
            )
        ]
    points: list[ForkPoint] = []
    first_index, first_prompts = starts[0]
    if first_index > 0 and _has_prior_history(messages[:first_index]):
        points.append(
            ForkPoint(
                turn=0,
                message_count=first_index,
                prompt='',
                response=_last_response_text(messages[:first_index]),
                reason=_context_reason(first_prompts, context_time),
            )
        )
    for turn, (index, prompts) in enumerate(starts, start=1):
        is_current = turn == len(starts)
        end = len(messages) if is_current else starts[turn][0]
        reason = '' if is_current else _context_reason(starts[turn][1], context_time)
        points.append(
            ForkPoint(
                turn=turn,
                message_count=end,
                prompt=_prompt_text(prompts),
                response=_last_response_text(messages[index:end]),
                current=is_current,
                reason=reason,
            )
        )
    return points


def _context_time(messages: Sequence[ModelMessage]) -> datetime | None:
    """Latest timestamp of unowned rewritten context (system prompt or compaction) in `messages`."""
    # Compaction inserts newer context ahead of older preserved prompts; core may
    # merge them into one request. Those prompts no longer have their original boundary.
    # Harness pins this shape in `tests/harness/compaction/test_summary_provenance.py`.
    return max(
        (
            *(
                part.timestamp
                for message in messages
                if isinstance(message, ModelRequest) and message.run_id is None
                for part in message.parts
                if isinstance(part, SystemPromptPart)
            ),
            # Any compaction part (provider-native, app-written or the harness's) rewrote what came before it.
            *(
                compacted_at
                for message in messages
                if message.run_id is None
                for part in message.parts
                if isinstance(part, CompactionPart) and (compacted_at := _compaction_time(part, message)) is not None
            ),
        ),
        default=None,
    )


def _run_start_prompts(messages: Sequence[ModelMessage]) -> list[tuple[int, list[UserPromptPart]]]:
    """`(message_index, prompts)` for each run-start request with typed user prompts, oldest first."""
    entries: list[tuple[int, list[UserPromptPart]]] = []
    seen_runs: set[str] = set()
    for index, message in enumerate(messages):
        if message.run_id is not None:
            if message.run_id in seen_runs:
                continue
            seen_runs.add(message.run_id)
        if not isinstance(message, ModelRequest) or any(
            isinstance(part, (ToolReturnPart, RetryFeedbackPart)) for part in message.parts
        ):
            continue
        prompts = [part for part in message.parts if is_typed_prompt(part)]
        if prompts:
            entries.append((index, prompts))
    return entries


def _context_reason(prompts: Sequence[UserPromptPart], context_time: datetime | None) -> str:
    if context_time is not None and any(part.timestamp < context_time for part in prompts):
        return _PREDATES_CONTEXT
    return ''


def _prompt_text(prompts: Sequence[UserPromptPart]) -> str:
    content = [item for part in prompts for item in ([part.content] if isinstance(part.content, str) else part.content)]
    return '\n'.join(item for item in content if isinstance(item, str))


def _last_response_text(messages: Sequence[ModelMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, ModelResponse):
            text = '\n'.join(part.content for part in message.parts if isinstance(part, TextPart) and part.content)
            if text:
                return text
    return ''


def _has_prior_history(messages: Sequence[ModelMessage]) -> bool:
    return any(isinstance(message, ModelResponse) for message in messages)


def _rewind_point(*, message_index: int, prompts: list[UserPromptPart], context_time: datetime | None) -> RewindPoint:
    """The point for the typed `prompts` of one request, with why it cannot be rewound to when it cannot."""
    content = [item for part in prompts for item in ([part.content] if isinstance(part.content, str) else part.content)]
    text = '\n'.join(item for item in content if isinstance(item, str))
    images = tuple(item for item in content if isinstance(item, BinaryContent))
    reason = _context_reason(prompts, context_time)
    if not reason and not all(isinstance(item, (str, BinaryContent)) for item in content):
        reason = 'unsupported attachment'
    return RewindPoint(message_index=message_index, text=text, images=images, reason=reason)


def _compaction_time(part: CompactionPart, message: ModelMessage) -> datetime | None:
    """When *part* rewrote the history before it.

    The harness's summary records that on the part: merging its request into the preserved one after it
    leaves the message with that older request's timestamp.
    """
    return summary_time(part) or message.timestamp
