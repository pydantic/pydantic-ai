"""`SlidingWindowCompaction` -- zero-cost trimming of the oldest messages."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass, replace

from pydantic_ai.capabilities import AbstractCapability, CompactionRequest, CompactionResult
from pydantic_ai.messages import CompactionPart, ModelMessage, ModelRequest, SystemPromptPart
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness._warn import positional_args_deprecated
from pydantic_ai_harness.compaction._handler import (
    TRIGGER_FIELDS,
    current_standing,
    handler_result,
    latest_compaction,
    left_out_note,
    reject_trigger_fields,
    split_standing_prompt,
    traced_compaction,
    with_part,
)
from pydantic_ai_harness.compaction._pinning import keeps_latest, reinject_pinned
from pydantic_ai_harness.compaction._receipts import (
    ReceiptInfo,
    discover_transcript_handle,
    format_receipt,
    is_receipt_part,
    record_receipt,
)
from pydantic_ai_harness.compaction._shared import (
    estimate_token_count,
    find_first_user_message,
    find_safe_cutoff,
    find_token_cutoff,
    is_harness_data,
    leaves_out_workspace,
    safe_cutoff_from,
)


@reject_trigger_fields(*TRIGGER_FIELDS)
@positional_args_deprecated(
    'max_messages', 'max_tokens', 'keep_messages', 'keep_tokens', 'tokenizer', 'preserve_first_user_message', 'receipts'
)
@dataclass
class SlidingWindowCompaction(AbstractCapability[AgentDepsT]):
    """Zero-cost sliding-window trimmer.

    When compaction is requested, the oldest messages are left out while preserving tool-call / tool-return pairs,
    and a note in their place says how many were left out. No LLM calls are made. It decides how much to keep, not
    when: add `CompactionThreshold` to compact as the conversation grows.

    Example:
        ```python
        from pydantic_ai import Agent
        from pydantic_ai.capabilities import CompactionThreshold
        from pydantic_ai_harness.compaction import SlidingWindowCompaction

        agent = Agent(
            'openai:gpt-4o',
            capabilities=[CompactionThreshold(fraction=0.8), SlidingWindowCompaction(keep_messages=40)],
        )
        ```
    """

    strategy_id = 'sliding_window'

    _: KW_ONLY
    keep_messages: int = 40
    """Number of tail messages to retain after trimming.

    The newest message is always kept, so `0` keeps one.
    """

    keep_tokens: int | None = None
    """Minimum original message-content tokens to retain in an unchanged recent suffix.

    Whole messages and tool dependencies can exceed this floor. Attached instructions do
    not count. When `None`, falls back to `keep_messages`; zero keeps legacy edge behavior.
    """

    tokenizer: Callable[[str], int] | None = None
    """Optional tokenizer for accurate token counting.

    A callable that returns the token count for a given string.
    When `None`, uses the built-in text estimate, which counts dense text such as non-ASCII
    scripts, base64 and compact JSON higher than prose.
    """

    preserve_first_user_message: bool = True
    """When `True`, what the user wrote in the first `ModelRequest` containing a `UserPromptPart`
    is always kept after trimming, right after the note, in addition to the standing system prompt.
    """

    receipts: bool = False
    """When `True`, the note left in place of the dropped messages is the deterministic compaction receipt: it also
    says to re-verify facts, and names a transcript handle when a `TranscriptHandleProvider` capability is attached.
    """

    def __post_init__(self) -> None:
        if self.keep_messages < 0:
            raise ValueError('keep_messages must be non-negative.')
        if self.keep_tokens is not None and self.keep_tokens < 0:
            raise ValueError('keep_tokens must be non-negative.')

    async def compact_history(self, ctx: RunContext[AgentDepsT], request: CompactionRequest) -> CompactionResult | None:
        """Leave out the oldest messages, down to the configured tail. A `focus` is ignored: nothing is written."""
        return await traced_compaction(
            ctx,
            strategy=self.strategy_id,
            request=request,
            compact=lambda: self._compact(ctx, request),
            tokenizer=self.tokenizer,
        )

    async def _compact(self, ctx: RunContext[AgentDepsT], request: CompactionRequest) -> CompactionResult | None:
        messages = request.messages
        if self.keep_tokens is not None:
            cutoff = find_token_cutoff(messages, self.keep_tokens, self.tokenizer)
        else:
            cutoff = find_safe_cutoff(messages, self.keep_messages)
        if cutoff <= 0:
            return None
        if (latest := latest_compaction(messages)) is not None and latest[0] >= cutoff:
            # Every model is sent the history from the latest compaction on, so the note can't go ahead of one in the
            # tail, such as a provider's: that one is left out with the rest.
            cutoff = safe_cutoff_from(messages, latest[0] + 1)
            if cutoff >= len(messages) or leaves_out_workspace(messages, cutoff):
                # The next run finds its workspace in the latest response, which can't be left out.
                return None
        standing, _ = split_standing_prompt(messages)
        first = find_first_user_message(messages) if self.preserve_first_user_message else None
        if first is not None and not any(first is message for message in messages[:cutoff]):
            first = None
        head = [] if first is None else _user_content(first, standing)
        dropped = [message for message in messages[:cutoff] if message is not first]
        if not any(not _only_bookkeeping(message, standing) for message in dropped):
            return None
        tail = messages[cutoff:]
        part = CompactionPart(content=self._note(ctx, dropped), kind='truncation')
        compacted = [with_part(current_standing(standing, messages, [*head, *tail]), part), *head, *tail]
        compacted = reinject_pinned(messages, compacted, protected_tail=len(tail))
        return handler_result(self.strategy_id, request, compacted, part)

    def _note(self, ctx: RunContext[AgentDepsT], dropped: list[ModelMessage]) -> str:
        """The text standing in for the *dropped* messages: how many, and how many tokens they held."""
        dropped_tokens = estimate_token_count(dropped, self.tokenizer)
        if not self.receipts:
            return left_out_note(len(dropped), dropped_tokens)
        handle = discover_transcript_handle(ctx)
        record_receipt(
            ReceiptInfo(
                strategy=self.strategy_id,
                dropped_messages=len(dropped),
                dropped_tokens=dropped_tokens,
                by='the harness',
                handle=handle,
            )
        )
        return format_receipt(
            dropped_messages=len(dropped),
            dropped_tokens=dropped_tokens,
            by='the harness',
            handle=handle,
            has_summary=False,
        )


def _only_bookkeeping(message: ModelMessage, standing: list[SystemPromptPart]) -> bool:
    """Whether *message* holds only the standing system prompt or an earlier compaction's note: nothing to drop."""
    return isinstance(message, ModelRequest) and all(
        any(part is prompt for prompt in standing) or isinstance(part, CompactionPart) or is_receipt_part(part)
        for part in message.parts
    )


def _user_content(first: ModelRequest, standing: list[SystemPromptPart]) -> list[ModelMessage]:
    """The first user message as it's kept after the note: without the standing prompt, notes and harness data.

    Nor a capability part that survives compaction: `reinject_pinned` adds the latest of its key again ahead of this
    message, so one kept here would be an older one the model reads after it.
    """
    parts = [
        part
        for part in first.parts
        if not any(part is prompt for prompt in standing)
        and not isinstance(part, CompactionPart)
        and not is_receipt_part(part)
        and not is_harness_data(part)
        and not keeps_latest(part)
    ]
    if len(parts) == len(first.parts):
        return [first]
    return [replace(first, parts=parts)] if parts else []
