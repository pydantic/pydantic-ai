"""`ClampOversizedMessages` -- zero-cost head/tail truncation of a single oversized part."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass, replace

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
from pydantic_ai_harness.compaction._shared import compact_with_span, estimate_text_tokens

_CLAMP_MARKER = '\n[clamped: removed {removed} of {original} characters]\n'
"""Inserted between the head and tail slices of a clamped part. `{removed}` and `{original}`
are filled with character counts."""

_CLAMP_ARGS_KEY = '_clamped'
"""Key of the single-entry object a clamped `ToolCallPart`'s args are replaced with.

Args stay a JSON object (not a bare marker string) so `args_as_json_str()` emits valid function
arguments for the provider."""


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
      args' shape, with each long string in them clamped, or else each whole argument, so it
      survives the `ModelMessagesTypeAdapter` round-trip that persistence relies on. If neither
      fits both the limit and the shape, it becomes a plain `ToolCallPart` clamped like any other.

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

    telemetry_namespace = 'compaction'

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

    def _cut_strings(self, value: JsonValue) -> JsonValue:
        """*value* with every string in it that a cut shrinks clamped, keeping its shape."""
        if isinstance(value, str):
            return self._cut(value) or value
        if isinstance(value, dict):
            return {key: self._cut_strings(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._cut_strings(item) for item in value]
        return value

    def _cut_argument(self, value: JsonValue) -> JsonValue:
        """*value* cut as a whole, if that shrinks it: a list to a list of one string, an object to a one-key object."""
        if isinstance(value, str):
            return self._cut(value) or value
        if not isinstance(value, list | dict) or (clamped := self._cut(to_json(value).decode())) is None:
            return value
        return [clamped] if isinstance(value, list) else {_CLAMP_ARGS_KEY: clamped}

    def _clamp_typed_call(self, part: ToolCallPart, args: dict[str, JsonValue]) -> ToolCallPart | None:
        """The typed call with clamped *args* that fit both the limit and its kind's shape, or `None` if none do.

        `ModelMessagesTypeAdapter` validates that shape when persisted history is restored (e.g. a `StepPersistence`
        resume), and code reads the call through `typed_args`.
        """
        for clamped in (self._cut_strings(args), {key: self._cut_argument(value) for key, value in args.items()}):
            call = replace(part, args=clamped, id=None)
            if not self._is_oversized(call.args_as_json_str()) and call.typed_args is not None:
                return call
        return None

    def _clamp_call(self, part: ToolCallPart) -> ToolCallPart | None:
        """The clamped copy of *part*, or `None` if it is not oversized or would not shrink."""
        raw = part.args_as_json_str()
        if not self._is_oversized(raw):
            return None
        if type(part) is not ToolCallPart:
            try:
                args: dict[str, JsonValue] = part.args_as_dict(raise_if_invalid=True)
            except (ValueError, AssertionError):
                # Not a JSON object, like a call cut off mid-stream: still a string, so no shape is validated.
                clamped = self._cut(part.args if isinstance(part.args, str) else raw)
                return None if clamped is None else replace(part, args=clamped, id=None)
            if (call := self._clamp_typed_call(part, args)) is not None:
                return call
        if (clamped := self._cut(raw)) is None:
            return None
        plain = ToolCallPart(
            tool_name=part.tool_name,
            args={_CLAMP_ARGS_KEY: clamped},
            tool_call_id=part.tool_call_id,
            # `ModelResponse` clears a core kind the args no longer fit, and keeps a custom one.
            tool_kind=part.tool_kind,
            ui_visibility=part.ui_visibility,
            provider_name=part.provider_name,
            provider_details=part.provider_details,
        )
        # Escaping can make the kept slices longer than the args were.
        return plain if len(plain.args_as_json_str()) < len(raw) else None

    def _clamp_part(self, part: ModelResponsePart) -> ModelResponsePart | None:
        """The clamped copy of *part*, or `None` if it is not clamped.

        The OpenAI Responses API resolves an item ID to its stored copy and ignores the content sent with it, so an
        edited part can't keep its ID.
        """
        if isinstance(part, TextPart):
            clamped = self._clamp(part.content)
            return None if clamped is None else replace(part, content=clamped, id=None)
        if isinstance(part, ToolCallPart) and self.clamp_tool_call_args:
            return self._clamp_call(part)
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

    async def process_history(self, ctx: RunContext[AgentDepsT], messages: list[ModelMessage]) -> list[ModelMessage]:
        """Clamp any oversized response part; the clamped history is sent and kept."""
        # Not recorded: clamping's own reclaim has never fed the usage-reporter correction.
        return await compact_with_span(
            ctx,
            strategy=self.strategy_id,
            messages=messages,
            compact=lambda: self.compact(messages, ctx),
            tokenizer=self.tokenizer,
        )
