"""`ClampOversizedMessages` -- zero-cost head/tail truncation of a single oversized part."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import TYPE_CHECKING, Any

from pydantic import JsonValue
from pydantic_core import to_json

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    ModelResponsePart,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.tools import AgentDepsT, RunContext, ToolDefinition
from pydantic_ai_harness.compaction._shared import compact_with_span, context_for_request, estimate_text_tokens

if TYPE_CHECKING:
    from pydantic_ai.capabilities import RawToolArgs
    from pydantic_ai.models import ModelRequestContext
    from pydantic_ai_harness.code_mode._eager import EagerCodeModeToolset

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
      args' shape, with each long string in them clamped, so it survives the
      `ModelMessagesTypeAdapter` round-trip that persistence relies on; one that would still be
      oversized is left as it is.

    Clamping only shortens the history copy of a call that already ran. A provider that rejects any string over a
    fixed length (OpenAI's is 1,048,576 characters) would still fail the request, and asking the model to redo the
    work in smaller calls could repeat the call's side effects. List such providers in `refuse_oversized_calls_from`
    to refuse their new oversized calls before they run instead: the model is asked to split the work.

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

    refuse_oversized_calls_from: frozenset[str] = field(default_factory=frozenset[str])
    """Provider names (`ModelResponse.provider_name`) whose new tool calls with arguments over `max_part_chars` are
    refused before they run, with a retry asking the model to split the work.

    Only calls in the latest model response are refused: a call made from inside `run_code` never reaches a
    provider. Nor is a `run_code` call whose first statements eager execution already ran: it runs whole, and only
    its history copy is clamped. Requires `max_part_chars`.
    """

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
        if self.refuse_oversized_calls_from and self.max_part_chars is None:
            raise ValueError('refuse_oversized_calls_from requires max_part_chars.')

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

    def _clamp_args(self, part: ToolCallPart) -> str | dict[str, JsonValue] | None:
        """The clamped args of an oversized call, or `None` if it is not clamped."""
        if type(part) is ToolCallPart:
            clamped = self._clamp(part.args_as_json_str())
            return None if clamped is None else {_CLAMP_ARGS_KEY: clamped}
        # A typed subclass (`RunCodeCallPart`, `ToolSearchCallPart`, ...) narrows `args` to a shape that
        # `ModelMessagesTypeAdapter` validates when persisted history is restored (e.g. a `StepPersistence`
        # resume), so its args keep their shape and only the strings in them are cut. Args that aren't a JSON
        # object (a call cut off mid-stream) are cut as one raw string. Valid args that stay oversized are left
        # as they are: cutting them any further would break their shape or hide what the call did (#18312).
        raw = part.args_as_json_str()
        if not self._is_oversized(raw):
            return None
        raw = part.args if isinstance(part.args, str) else raw
        try:
            args: dict[str, JsonValue] = part.args_as_dict(raise_if_invalid=True)
        except (ValueError, AssertionError):
            return self._cut(raw)
        clamped = self._cut_strings(args)
        if (
            isinstance(clamped, dict)
            and not self._is_oversized(to_json(clamped).decode())
            and replace(part, args=clamped).typed_args is not None
        ):
            return clamped
        return None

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

    async def before_tool_validate(
        self, ctx: RunContext[AgentDepsT], *, call: ToolCallPart, tool_def: ToolDefinition, args: RawToolArgs
    ) -> RawToolArgs:
        """Refuse a new call from a `refuse_oversized_calls_from` provider whose arguments are over `max_part_chars`."""
        limit = self.max_part_chars
        if limit is None or not _from_provider(ctx.messages, call, self.refuse_oversized_calls_from):
            return args
        size = len(call.args_as_json_str())
        if size <= limit or _started_eagerly(ctx, call):
            return args
        raise ModelRetry(
            f'Tool call {call.tool_call_id} was not run: its arguments are {size:,} characters, over the '
            f'{limit:,}-character limit. Split the work into smaller calls, each under the limit.'
        )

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


def _from_provider(messages: Sequence[ModelMessage], call: ToolCallPart, providers: frozenset[str]) -> bool:
    """Whether `call` is in the latest model response, and that response came from one of `providers`."""
    if not providers:
        return False
    response = next((message for message in reversed(messages) if isinstance(message, ModelResponse)), None)
    return response is not None and response.provider_name in providers and any(part is call for part in response.parts)


def _started_eagerly(ctx: RunContext[AgentDepsT], call: ToolCallPart) -> bool:
    """Whether eager `CodeMode` execution already began running `call` while its arguments streamed."""
    # Not imported: `code_mode` needs the optional `pydantic-monty`, and without it loaded no eager toolset exists.
    eager = sys.modules.get('pydantic_ai_harness.code_mode._eager')
    tools = ctx.tool_manager.tools if ctx.tool_manager is not None else None
    tool = tools.get(call.tool_name) if eager is not None and tools else None
    if eager is None or tool is None:
        return False
    eager_toolset: type[EagerCodeModeToolset[Any]] = eager.EagerCodeModeToolset
    # `CodeMode` provides `run_code` from its own toolset, as `CodeModeToolset.from_run_context` relies on.
    toolset = tool.toolset
    return isinstance(toolset, eager_toolset) and toolset.execution.started(call.tool_call_id)
