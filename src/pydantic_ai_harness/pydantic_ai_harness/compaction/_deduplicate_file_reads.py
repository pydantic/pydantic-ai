"""`DeduplicateFileReads` -- zero-cost in-place clearing of superseded file reads."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass

from pydantic_ai.capabilities import AbstractCapability, CompactionRequest, CompactionResult
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness._warn import positional_args_deprecated
from pydantic_ai_harness.compaction._handler import (
    TRIGGER_FIELDS,
    handler_result,
    latest_compaction,
    reject_trigger_fields,
    traced_compaction,
    with_cleared_note,
)
from pydantic_ai_harness.compaction._shared import (
    PartPosition,
    cleared_count,
    iter_tool_pairs,
    rebuild_with_cleared,
)


@reject_trigger_fields(*TRIGGER_FIELDS)
@positional_args_deprecated('file_key', 'placeholder', 'max_messages', 'max_tokens', 'tokenizer')
@dataclass
class DeduplicateFileReads(AbstractCapability[AgentDepsT]):
    """Zero-cost in-place clearing of superseded file reads.

    When the same file is read more than once, only the latest read keeps its content;
    earlier reads are blanked with a placeholder.  Tool-call pairing is preserved.  No LLM
    calls are made. It decides what to clear, not when: add `CompactionThreshold` to compact as the
    conversation grows. A note in a `CompactionPart` says how many reads were cleared.

    File identity is supplied by the `file_key` seam -- given a `ToolCallPart` it returns
    a stable key for the file being read, or `None` if the call is not a file read.  There
    is no default: file-read identification is agent-specific, and a wrong guess would drop
    live data.

    Example:
        ```python
        from pydantic_ai import Agent
        from pydantic_ai.capabilities import CompactionThreshold
        from pydantic_ai.messages import ToolCallPart
        from pydantic_ai_harness.compaction import DeduplicateFileReads

        def file_key(call: ToolCallPart) -> str | None:
            if call.tool_name != 'read_file':
                return None
            path = call.args_as_dict().get('path')
            return path if isinstance(path, str) else None

        agent = Agent(
            'openai:gpt-4o',
            capabilities=[CompactionThreshold(fraction=0.8), DeduplicateFileReads(file_key=file_key)],
        )
        ```
    """

    strategy_id = 'deduplicate_file_reads'

    _: KW_ONLY
    file_key: Callable[[ToolCallPart], str | None]
    """Map a tool call to a stable file key, or `None` if it is not a file read.

    Tool arguments come from the model, so a key that isn't a `str`, such as a list the model sent as the path,
    counts as `None` rather than failing the compaction.
    """

    placeholder: str = '[superseded file read]'
    """Replacement content for a superseded file read."""

    tokenizer: Callable[[str], int] | None = None
    """Optional tokenizer for accurate token counting.

    A callable that returns the token count for a given string.
    When `None`, uses the built-in text estimate, which counts dense text such as non-ASCII
    scripts, base64 and compact JSON higher than prose.
    """

    async def compact_history(self, ctx: RunContext[AgentDepsT], request: CompactionRequest) -> CompactionResult | None:
        """Blank every file read a newer read of the same file supersedes, with a note. A `focus` is ignored.

        Returns `None` when no read is superseded.
        """
        return await traced_compaction(
            ctx,
            strategy=self.strategy_id,
            request=request,
            compact=lambda: self._compact(request),
            tokenizer=self.tokenizer,
        )

    async def _compact(self, request: CompactionRequest) -> CompactionResult | None:
        messages = request.messages
        latest = latest_compaction(messages)
        if latest is not None and isinstance(messages[latest[0]], ModelResponse):
            # Every model is sent the history from a request-side note on, so one after a provider's compaction would
            # hide it.
            return None
        # What's before the latest compaction isn't sent, so there's nothing to reclaim there.
        start = -1 if latest is None else latest[0]
        pairs = iter_tool_pairs(messages)
        keys: list[str | None] = []
        latest_order: dict[str, int] = {}
        for pair in pairs:
            key = self.file_key(pair.call_part)
            # A custom `file_key` can pass model-sent arguments through, such as a list as the path.
            key = key if isinstance(key, str) else None
            keys.append(key)
            if key is not None:
                latest_order[key] = pair.order

        clear_return_positions: set[PartPosition] = set()
        for pair, key in zip(pairs, keys):
            if key is not None and latest_order[key] != pair.order and pair.call_position[0] > start:
                clear_return_positions.add(pair.return_position)

        cleared = rebuild_with_cleared(messages, clear_return_positions, set(), self.placeholder)
        count = cleared_count(messages, cleared)
        if not count:
            return None
        compacted, part = with_cleared_note(cleared, count)
        return handler_result(self.strategy_id, request, compacted, part)
