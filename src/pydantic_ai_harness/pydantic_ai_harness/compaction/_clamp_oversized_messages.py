"""`ClampOversizedMessages` -- zero-cost head/tail truncation of a single oversized part."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass, replace
from typing import TYPE_CHECKING

from pydantic import JsonValue
from pydantic_core import to_json

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    ModelResponsePart,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness._warn import positional_args_deprecated
from pydantic_ai_harness.compaction._shared import compact_with_span, context_for_request, estimate_text_tokens

if TYPE_CHECKING:
    from pydantic_ai.models import ModelRequestContext

_CLAMP_MARKER = '\n[clamped: removed {removed} of {original} characters]\n'
"""Inserted between the head and tail slices of a clamped part. `{removed}` and `{original}`
are filled with character counts."""

_CLAMP_ITEMS_MARKER = '[clamped: removed {removed} of {original} items]'
"""Put in place of the items cut from the middle of a list of strings in a typed call's args."""

_CLAMP_ARGS_KEY = '_clamped'
"""Key of the single-entry object a clamped `ToolCallPart`'s args are replaced with.

Args stay a JSON object (not a bare marker string) so `args_as_json_str()` emits valid function
arguments for the provider."""


@positional_args_deprecated(
    'max_part_tokens', 'max_part_chars', 'keep_head_chars', 'keep_tail_chars', 'clamp_tool_call_args', 'tokenizer'
)
@dataclass
class ClampOversizedMessages(AbstractCapability[AgentDepsT]):
    """Zero-cost head/tail truncation of any single oversized message part.

    A runaway generation -- a model response of repeated whitespace, a giant tool-call
    payload -- can produce one part so large the next request exceeds the provider's context
    cap. The size-based strategies cannot help: `SlidingWindowCompaction` drops the *oldest* messages
    (the offender is the newest), `ClearToolResults` only touches tool *results*, and feeding
    the history to `SummarizingCompaction` hits the same cap. This strategy truncates the
    offending part in place: it keeps a head slice and a tail slice and inserts a marker for
    the removed middle. Degenerate generations are low-entropy repetition, so a head/tail
    slice loses little. No LLM calls are made.

    What it clamps, in each `ModelResponse`:

    - `TextPart` content (the critical case -- a runaway model-response text part).
    - `ToolCallPart` args, when `clamp_tool_call_args` is set (the same failure shape for a
      giant tool-call payload). The args are replaced with a small JSON object so they stay
      valid function arguments; the original call already executed, so this only shrinks the
      history copy. A typed subclass (`RunCodeCallPart`, `ToolSearchCallPart`, ...) keeps its
      args' shape, with each long string in them clamped, then each long list if needed, so it
      survives the `ModelMessagesTypeAdapter` round-trip that persistence relies on.

    Request-side parts (user prompts, tool returns, system prompts) are out of scope: user
    input should not be silently rewritten, and oversized tool *returns* are the job of
    `ToolOutputLimits`, which reduces a return when the tool produces it. `ClearToolResults` keeps
    the newest `keep_pairs` results intact, and with `keep_pairs=0` it blanks a fresh return
    outright rather than shrinking it.

    Clamping rewrites message content, so it invalidates the provider's prompt cache from the
    clamped message onward. That is unavoidable here -- the alternative is a failed request.

    A clamped part also loses its item ID (`TextPart.id`, `ToolCallPart.id`): the OpenAI Responses
    API uses its stored copy of an item sent with its ID and ignores the content sent alongside.

    A part is clamped only when it is oversized *and* the clamp actually shrinks it, so set
    `keep_head_chars` + `keep_tail_chars` well below your per-part threshold.

    Register it on the agent next to the compaction strategies: it clamps before each request on its own
    per-part trigger, not as a `TieredCompaction` tier, and it is the only zero-LLM way to keep a run alive
    after a runaway generation.

    Example:
        ```python
        from pydantic_ai import Agent
        from pydantic_ai_harness.compaction import ClampOversizedMessages

        agent = Agent(
            'openai:gpt-4o',
            capabilities=[ClampOversizedMessages(max_part_tokens=50_000)],
        )
        ```
    """

    strategy_id = 'clamp_oversized_messages'

    _: KW_ONLY
    max_part_tokens: int | None = None
    """Clamp a part whose estimated token count exceeds this value. `None` disables this trigger."""

    max_part_chars: int | None = None
    """Clamp a part whose character count exceeds this value. `None` disables this trigger."""

    keep_head_chars: int = 2_000
    """Characters of the part's head to retain."""

    keep_tail_chars: int = 2_000
    """Characters of the part's tail to retain."""

    clamp_tool_call_args: bool = True
    """When `True`, also clamp oversized `ToolCallPart` args, not just response text."""

    tokenizer: Callable[[str], int] | None = None
    """Optional tokenizer for accurate token counting.

    A callable that returns the token count for a given string.
    When `None`, uses the built-in text estimate, which counts dense text such as non-ASCII
    scripts, base64 and compact JSON higher than prose.
    """

    def __post_init__(self) -> None:
        if self.max_part_tokens is None and self.max_part_chars is None:
            raise ValueError('At least one of max_part_tokens or max_part_chars must be set.')
        if self.max_part_tokens is not None and self.max_part_tokens < 1:
            raise ValueError('max_part_tokens must be positive.')
        if self.max_part_chars is not None and self.max_part_chars < 1:
            raise ValueError('max_part_chars must be positive.')
        if self.keep_head_chars < 0:
            raise ValueError('keep_head_chars must be non-negative.')
        if self.keep_tail_chars < 0:
            raise ValueError('keep_tail_chars must be non-negative.')

    def _is_oversized(self, text: str) -> bool:
        if self.max_part_chars is not None and len(text) > self.max_part_chars:
            return True
        if self.max_part_tokens is not None and estimate_text_tokens(text, self.tokenizer) > self.max_part_tokens:
            return True
        return False

    def _cut(self, text: str) -> str | None:
        """Return the head/tail-clamped form of *text*, or `None` if it would not shrink."""
        head = text[: self.keep_head_chars]
        tail = text[len(text) - self.keep_tail_chars :] if self.keep_tail_chars else ''
        removed = len(text) - len(head) - len(tail)
        clamped = head + _CLAMP_MARKER.format(removed=removed, original=len(text)) + tail
        return clamped if len(clamped) < len(text) else None

    def _clamp(self, text: str) -> str | None:
        """Return the clamped form of oversized *text*, or `None` if it is not oversized or would not shrink."""
        return self._cut(text) if self._is_oversized(text) else None

    def _cut_json(self, value: JsonValue, *, lists: bool, marker: bool) -> JsonValue:
        """*value* with every string in it that a cut shrinks clamped, and with `lists` each long list too."""
        if isinstance(value, str):
            return self._cut(value) or value
        if isinstance(value, dict):
            return {key: self._cut_json(item, lists=lists, marker=marker) for key, item in value.items()}
        if isinstance(value, list):
            items = [self._cut_json(item, lists=lists, marker=marker) for item in value]
            return self._cut_list(items, marker=marker) if lists else items
        return value

    def _cut_list(self, items: list[JsonValue], *, marker: bool) -> list[JsonValue]:
        """*items* cut to the leading and trailing items that fit the head and tail budgets.

        With `marker`, a list of strings gets one in place of the removed items.
        """
        sizes = [len(to_json(item).decode()) for item in items]
        head = _fitting(sizes, self.keep_head_chars)
        tail = _fitting(sizes[head:][::-1], self.keep_tail_chars)
        removed = len(items) - head - tail
        if not removed:
            return items
        note: list[JsonValue] = []
        if marker and all(isinstance(item, str) for item in items):
            note = [_CLAMP_ITEMS_MARKER.format(removed=removed, original=len(items))]
        return [*items[:head], *note, *items[len(items) - tail :]]

    def _clamp_args(self, part: ToolCallPart) -> str | dict[str, JsonValue] | None:
        """The clamped args of an oversized call, or `None` if it is not clamped."""
        if type(part) is ToolCallPart:
            clamped = self._clamp(part.args_as_json_str())
            return None if clamped is None else {_CLAMP_ARGS_KEY: clamped}
        # A typed subclass (`RunCodeCallPart`, `ToolSearchCallPart`, ...) narrows `args` to a shape that
        # `ModelMessagesTypeAdapter` validates when persisted history is restored (e.g. a `StepPersistence`
        # resume), so its args keep their shape: the strings in them are cut, then, if that isn't enough, the
        # lists in them too. Only args that aren't a JSON object (a call cut off mid-stream), or that stay
        # oversized even so, are cut as one raw string.
        raw = part.args_as_json_str()
        if not self._is_oversized(raw):
            return None
        raw = part.args if isinstance(part.args, str) else raw
        try:
            args: dict[str, JsonValue] = part.args_as_dict(raise_if_invalid=True)
        except (ValueError, AssertionError):
            return self._cut(raw)
        # A marker entry can break a list the tool constrains (`list[Literal[...]]`), so without one is the fallback.
        for lists, marker in ((False, False), (True, True), (True, False)):
            clamped = self._cut_json(args, lists=lists, marker=marker)
            if (
                isinstance(clamped, dict)
                and clamped != args
                and not self._is_oversized(to_json(clamped).decode())
                and replace(part, args=clamped).typed_args is not None
            ):
                return clamped
        return self._cut(raw)

    def _clamp_part(self, part: ModelResponsePart) -> ModelResponsePart | None:
        """The clamped copy of *part*, or `None` if it is not clamped."""
        if isinstance(part, TextPart):
            clamped = self._clamp(part.content)
            # The OpenAI Responses API resolves an item ID to its stored copy and ignores the
            # content sent with it, so an edited part can't keep its ID. Same for the args below.
            return None if clamped is None else replace(part, content=clamped, id=None)
        if isinstance(part, ToolCallPart) and self.clamp_tool_call_args:
            args = self._clamp_args(part)
            return None if args is None else replace(part, args=args, id=None)
        return None

    async def compact(
        self,
        messages: list[ModelMessage],
        ctx: RunContext[AgentDepsT],
    ) -> list[ModelMessage]:
        """Clamp every oversized response text part (and tool-call args, if enabled)."""
        out: list[ModelMessage] = []
        for message in messages:
            if not isinstance(message, ModelResponse):
                out.append(message)
                continue

            new_parts: list[ModelResponsePart] = []
            changed = False
            for part in message.parts:
                clamped_part = self._clamp_part(part)
                if clamped_part is None:
                    new_parts.append(part)
                else:
                    new_parts.append(clamped_part)
                    changed = True
            out.append(replace(message, parts=new_parts) if changed else message)
        return out

    async def before_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Clamp any oversized response part of the request and of the run's history before the request is sent.

        The request is clamped as earlier hooks left it, so their request-only edits are kept; the history is
        clamped on its own, so it never takes those edits on and needn't share message objects with the request.
        """
        messages: list[ModelMessage] = list(request_context.messages)
        request_ctx = context_for_request(ctx, request_context)
        compacted = await compact_with_span(
            request_ctx,
            strategy=self.strategy_id,
            messages=messages,
            compact=lambda: self.compact(messages, request_ctx),
            tokenizer=self.tokenizer,
        )
        history = list(ctx.messages)
        clamped_history = await self.compact(history, ctx)
        if any(new is not old for new, old in zip(clamped_history, history)):
            ctx.messages[:] = clamped_history
        if compacted is messages:
            return request_context
        # Not recorded: clamping's own reclaim has never fed the usage-reporter correction.
        return replace(request_context, messages=compacted)


def _fitting(sizes: list[int], budget: int) -> int:
    """How many of the leading `sizes` fit in `budget` together."""
    used = 0
    for count, size in enumerate(sizes):
        used += size
        if used > budget:
            return count
    return len(sizes)
