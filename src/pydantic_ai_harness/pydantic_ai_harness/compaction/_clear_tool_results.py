"""`ClearToolResults` -- zero-cost in-place clearing of old tool results."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import KW_ONLY, dataclass, field

from pydantic_ai._context_size import recorded_context_window
from pydantic_ai.capabilities import AbstractCapability, CompactionRequest, CompactionResult
from pydantic_ai.capabilities.abstract import _serves_compaction_for  # pyright: ignore[reportPrivateUsage]
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolReturnPart
from pydantic_ai.tools import AgentDepsT, RunContext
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
    ToolPair,
    cleared_count,
    estimate_context_tokens,
    estimate_token_count,
    iter_tool_pairs,
    rebuild_with_cleared,
    user_turn_starts,
)

_FRACTION_CEILING = 0.9
"""Share of the serving model's context window past which `min_clear_fraction` no longer applies.

Declining a threshold's request trusts a later capability to compact, but none may be left: a merged request can be
open with nothing after `ClearToolResults`, and a summarizer can decline too. This close to the window the next
request may overflow, and not every provider reports an overflow to compact on, so a clear here clears whatever it
can. It's above `CompactionThreshold`'s default `0.85`, so past that threshold a small clear still hands over first.
"""


@reject_trigger_fields(*TRIGGER_FIELDS)
@dataclass
class ClearToolResults(AbstractCapability[AgentDepsT]):
    """Zero-cost in-place clearing of old tool results.

    Replaces the content of the oldest tool *results* with a short placeholder while
    keeping the most recent `keep_pairs` tool-call / tool-return pairs, or the results of the
    last `keep_turns` user turns, intact.  Tool calls remain paired with their (now-blanked)
    results, so the history stays valid. No LLM calls are made.

    This is the cheap first tier of compaction -- tool results typically dominate
    context, and the agent can re-run a tool if it needs the data again. It decides what to
    clear, not when: add `CompactionThreshold` to compact as the conversation grows. A note
    in a `CompactionPart` says how many results were cleared.

    Cache tradeoff: clearing rewrites message content, which invalidates the provider's
    prompt cache from the clear point onward (the next request pays a cache-write).  Use
    `min_clear_tokens` to skip clearing that reclaims too little to be worth busting the
    cache, and `min_clear_fraction` to clear past a threshold only in large batches.

    Example:
        ```python
        from pydantic_ai import Agent
        from pydantic_ai.capabilities import CompactionThreshold
        from pydantic_ai_harness.compaction import ClearToolResults

        agent = Agent(
            'openai:gpt-4o',
            capabilities=[CompactionThreshold(tokens=100_000), ClearToolResults(keep_pairs=3)],
        )
        ```
    """

    strategy_id = 'clear_tool_results'

    _: KW_ONLY
    keep_pairs: int = 3
    """Number of most-recent tool-call / tool-return pairs left untouched.

    `keep_turns` replaces the pair count when set; setting both to a `keep_pairs` other than the
    default raises a `UserError`."""

    placeholder: str | Callable[[ToolReturnPart], str] = '[tool result cleared]'
    """Replacement content for a cleared tool result, or a function that builds it from the result.

    A function is called when the result is cleared, and its return value is stored as the result's
    content; an already-cleared result is not passed to it again. With `min_clear_tokens` or
    `min_clear_fraction`, it's called before the reclaim is measured, so a clear that reclaims too
    little is dropped and the function is called for the same results again on a later request.
    It must be deterministic: the same result has to produce the same text on every run, or a history cleared again from its
    original (a resumed or replayed run) is sent with different content and the provider's prompt
    cache misses from that point on. A result whose `metadata` is something other than `None` or a
    `dict` is not cleared with a function, because the mark that records the clear can't be stored.

    A function can't be expressed in an agent spec, so a spec only accepts a string here."""

    exclude_tools: frozenset[str] = frozenset()
    """Tool names whose results are never cleared. Mutually exclusive with `tools`."""

    clear_tool_inputs: bool = False
    """When `True`, also blank the arguments of the cleared tool calls."""

    min_clear_tokens: int | None = None
    """Only clear if doing so reclaims at least this many estimated tokens.

    Protects the prompt cache from being invalidated for a trivial gain. `None` always clears.
    """

    min_clear_fraction: float | None = None
    """For `'threshold'` requests another capability may serve: clear only to reclaim this share of the history.

    The share is of the history's estimated tokens. A history held at a threshold, like `CompactionThreshold`'s,
    crosses it again after a few requests, and each time only the results that just fell outside `keep_pairs` are
    left to clear. Clearing those few invalidates the prompt cache from the oldest of them on for little gain, request
    after request. With `0.25`, a clear has to bring the history down to 75% of its size; otherwise the request is
    left to the next capability, like a summarizer.

    It applies only where declining hands the request on: a threshold's request any capability may serve
    ([`capabilities`][pydantic_ai.capabilities.CompactionRequest.capabilities] is `None`), one that falls back to
    the others ([`fallback`][pydantic_ai.capabilities.CompactionRequest.fallback]), or one that's also for another
    capability, as when a summarizer's own threshold is crossed together with one for this capability. With no compaction capability
    after it, such a request goes unserved. A threshold scoped to this capability alone without `fallback`, and
    requests with another reason, like a `/compact` command or a context overflow, clear as without it. `Coder`'s own
    threshold falls back to the others, so it applies there.

    It never applies once the history is past 90% of the serving model's context window, as
    `CompactionThreshold` measures both, since the next request may overflow before a later capability compacts:
    there it clears whatever it can. When the model's window isn't known, it applies at any size. `None` always
    clears.
    """

    tokenizer: Callable[[str], int] | None = None
    """Optional tokenizer for accurate token counting.

    A callable that returns the token count for a given string.
    When `None`, uses the built-in text estimate, which counts dense text such as non-ASCII
    scripts, base64 and compact JSON higher than prose.
    """

    tools: Sequence[str] | None = field(default=None, kw_only=True)
    """Tool names whose results are cleared; the results of other tools are kept. `None` clears every tool's.

    When set, `keep_pairs` counts only the listed tools' pairs, so `tools=['retrieve'], keep_pairs=2`
    keeps the newest two `retrieve` results whatever other tools ran in between. With several listed
    tools, the window is shared across them. Mutually exclusive with `exclude_tools`."""

    keep_turns: int | None = field(default=None, kw_only=True)
    """Keep the tool results of the last `keep_turns` completed user turns, plus the current one.

    A user turn starts at a request carrying the user's prompt, and runs until the next one. The
    current turn, the one the model is answering, is never cleared, so `0` clears the results of
    every earlier turn. Prompts added by harness capabilities, such as pinned messages and
    compaction receipts, don't start a turn, and neither does user content sent with tool results,
    such as a `ToolReturn`'s `content`. Replaces the `keep_pairs` count when set."""

    def __post_init__(self) -> None:
        if isinstance(self.tools, str):
            raise UserError(f'`tools` takes a sequence of tool names, not a string: use `tools=[{self.tools!r}]`.')
        if self.tools is not None and self.exclude_tools:
            raise UserError('Set at most one of `tools` or `exclude_tools`.')
        # The field's own default, read off the class, so the two can't drift apart.
        if self.keep_turns is not None and self.keep_pairs != ClearToolResults.keep_pairs:
            raise UserError('Set at most one of `keep_pairs` or `keep_turns`.')
        if self.keep_pairs < 0:
            raise ValueError('keep_pairs must be non-negative.')
        if self.keep_turns is not None and self.keep_turns < 0:
            raise ValueError('`keep_turns` must be non-negative.')
        if self.min_clear_tokens is not None and self.min_clear_tokens < 0:
            raise ValueError('min_clear_tokens must be non-negative.')
        if self.min_clear_fraction is not None and not 0 < self.min_clear_fraction < 1:
            raise ValueError('`min_clear_fraction` must be greater than 0 and less than 1.')

    async def compact_history(self, ctx: RunContext[AgentDepsT], request: CompactionRequest) -> CompactionResult | None:
        """Blank old tool results in place, with a note saying how many were cleared. A `focus` is ignored.

        Returns `None` when there's nothing to clear, or it would reclaim less than `min_clear_tokens`, or, for a
        threshold's request another capability may serve, less than `min_clear_fraction` of the history while it's
        under 90% of the model's known context window.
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
        older, kept = messages, list[ModelMessage]()
        if self.keep_turns is None:
            clearable = self._outside_kept_pairs(messages)
        else:
            # Only pairs whose call and return both come before the kept turns are cleared, and only
            # those messages are rebuilt, so the kept turns go out unchanged.
            boundary = self._kept_turns_start(messages, self.keep_turns)
            older, kept = messages[:boundary], messages[boundary:]
            clearable = iter_tool_pairs(older)

        clear_return_positions, clear_input_positions = self._positions(clearable, start)
        cleared = [*rebuild_with_cleared(older, clear_return_positions, clear_input_positions, self.placeholder), *kept]
        count = cleared_count(messages, cleared)
        if not count or self._reclaims_too_little(request, cleared):
            return None
        compacted, part = with_cleared_note(cleared, count)
        return handler_result(self.strategy_id, request, compacted, part)

    def _reclaims_too_little(self, request: CompactionRequest, cleared: list[ModelMessage]) -> bool:
        """Whether *cleared* reclaims less than `min_clear_tokens`, or than `min_clear_fraction` where it applies."""
        min_fraction = self.min_clear_fraction if self._hands_over(request) else None
        if min_fraction is not None and self._near_window(request):
            min_fraction = None
        if self.min_clear_tokens is None and min_fraction is None:
            return False
        before = estimate_token_count(request.messages, self.tokenizer)
        reclaimed = before - estimate_token_count(cleared, self.tokenizer)
        if self.min_clear_tokens is not None and reclaimed < self.min_clear_tokens:
            return True
        return min_fraction is not None and reclaimed < before * min_fraction

    def _hands_over(self, request: CompactionRequest) -> bool:
        """Whether declining this threshold's request leaves it to another capability.

        It does when the request is open to any capability, falls back to the others, or is also scoped to another
        capability, like a summarizer's threshold merged with one for this capability. One scoped to this capability alone, or to
        a wrapper or container holding it, would leave nothing compacting, so it clears as without `min_clear_fraction`.
        """
        if request.reason != 'threshold':
            return False
        scope = request.capabilities
        if scope is None or request.fallback:
            return True
        return any(not _serves_compaction_for(self, (capability,)) for capability in scope)

    def _near_window(self, request: CompactionRequest) -> bool:
        """Whether the history is past `_FRACTION_CEILING` of the serving model's window, when that window is known."""
        model = request.conversation_request.model
        # The window and the size as `CompactionThreshold` reads them: a durable request's recorded window first.
        window = recorded_context_window(request.messages, model.model_name)
        if window is None:
            window = model.context_window
        if window is None:
            return False
        size = estimate_context_tokens(
            request.messages, self.tokenizer, model_request_parameters=request.conversation_request.parameters
        )
        return size > window * _FRACTION_CEILING

    def _positions(self, pairs: list[ToolPair], start: int) -> tuple[set[PartPosition], set[PartPosition]]:
        """Where the results, and with `clear_tool_inputs` the calls, of *pairs* to clear are: after *start*."""
        returns: set[PartPosition] = set()
        inputs: set[PartPosition] = set()
        for pair in pairs:
            if pair.call_position[0] <= start:
                continue
            if pair.tool_name in self.exclude_tools or (self.tools is not None and pair.tool_name not in self.tools):
                continue
            returns.add(pair.return_position)
            if self.clear_tool_inputs:
                inputs.add(pair.call_position)
        return returns, inputs

    def _outside_kept_pairs(self, messages: list[ModelMessage]) -> list[ToolPair]:
        """The pairs older than the newest `keep_pairs`, matched in history order, each call before its return.

        With `tools`, the window holds only the listed tools' pairs, so other tools' calls can't push a
        listed result out of it.
        """
        pairs = iter_tool_pairs(messages)
        if self.tools is not None:
            pairs = [pair for pair in pairs if pair.tool_name in self.tools]
        return pairs[: max(0, len(pairs) - self.keep_pairs)]

    @staticmethod
    def _kept_turns_start(messages: list[ModelMessage], keep_turns: int) -> int:
        """Index of the first message in the last `keep_turns` completed user turns and the current one.

        A history without a user turn is all current turn, so nothing in it is cleared. See
        `user_turn_starts` for which requests start a turn.
        """
        starts = user_turn_starts(messages)
        if len(starts) <= keep_turns:
            return 0
        return starts[-(keep_turns + 1)]
