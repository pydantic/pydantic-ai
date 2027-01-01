"""`CompactOnRequest` -- let the model ask for a compaction at a natural break in its task."""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar

from pydantic_ai import ToolKind
from pydantic_ai._compaction_requests import RequestedCompaction
from pydantic_ai._utils import replace_no_init
from pydantic_ai.capabilities import AbstractCapability, CapabilityState
from pydantic_ai.messages import CompactionPart, ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.tools import AgentDepsT, RunContext, Tool, ToolDefinition
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness.compaction._shared import estimate_context_tokens

if TYPE_CHECKING:
    from pydantic_ai.capabilities import ValidatedToolArgs, WrapToolExecuteHandler
    from pydantic_ai.models import ModelRequestContext
    from pydantic_ai.toolsets import AgentToolset

_ClassT = TypeVar('_ClassT', bound=type)

_COMPACT_CONTEXT_KIND = ToolKind('compaction', 'compact_context')
"""The kind of the `compact_context` tool, so the capability recognizes it under any name."""


async def _compact_context(focus: str | None = None) -> str:
    """Compact the conversation history before your next turn, to free context for the work ahead.

    Call this when you have finished a phase of work, such as exploring a codebase, and the detail
    gathered so far is no longer needed verbatim. Older messages are condensed or dropped; the most
    recent ones are kept. Do not call it in the middle of a sub-task whose details you still need.

    Args:
        focus: What must survive the compaction, for example the plan and the paths you will edit next.
    """
    del focus
    return 'Compaction scheduled: older history will be compacted before your next turn.'


@dataclass(frozen=True)
class _PendingRequest:
    """A `compact_context` request the run hasn't made a model request since."""

    step: int
    """The run step whose response made the request."""
    parts: tuple[CompactionPart, ...]
    """The `CompactionPart`s the history held then, compared by identity."""
    requests_before: int | None = None
    """The run's request count when the next model request step began, before core compacted for it."""
    billed: bool | None = None
    """Whether that step made requests besides its model response, such as a summary a handler then discarded."""


@dataclass
class _Requests:
    """The `compact_context` requests a run has made."""

    accepted: int = 0
    """How many of the run's requests a compaction served, kept or billed."""
    pending: _PendingRequest | None = None
    """The request made last, until the run's next model request shows whether it compacted the history."""


@dataclass
class _ResponseCalls:
    """Where each tool call of one response is."""

    response: ModelResponse
    """Held so that no other response gets its `id` while the run goes on."""
    positions: dict[str, int]
    """The position of each call, by call ID."""
    firsts: list[bool]
    """For each position, whether the call there is the first the response makes to its tool."""


def _compaction_parts(messages: list[ModelMessage]) -> tuple[CompactionPart, ...]:
    return tuple(part for message in messages for part in message.parts if isinstance(part, CompactionPart))


def _is_strategy(value: object) -> bool:
    """Whether *value* is a compaction strategy: a capability, or an object with the removed protocol's `compact`."""
    return isinstance(value, AbstractCapability) or callable(getattr(value, 'compact', None))


def _reject_strategy(cls: _ClassT) -> _ClassT:
    """Make the constructor raise a `TypeError` that explains the removed `strategy` argument, when one is passed.

    The strategy was the first positional argument, or `strategy=`. Any other positional argument goes to the
    constructor, which rejects it as for any keyword-only class.
    """
    init = cls.__init__

    def __init__(self: object, *args: Any, **kwargs: Any) -> None:
        if 'strategy' in kwargs or (args and _is_strategy(args[0])):
            raise TypeError(
                "`CompactOnRequest` no longer takes a `strategy`: it only requests compaction, which the agent's "
                'compaction capabilities perform. Register the strategy on the agent next to it, as in '
                '`capabilities=[SummarizingCompaction(), CompactOnRequest()]`.'
            )
        init(self, *args, **kwargs)

    functools.update_wrapper(__init__, init)
    setattr(cls, '__init__', __init__)
    return cls


@_reject_strategy
@dataclass
class CompactOnRequest(AbstractCapability[AgentDepsT]):
    """Give the model a `compact_context` tool to ask for a compaction when its task reaches a break.

    Size-based triggers do not know where the task is: they can fire in the middle of a sub-task,
    or not fire right after a phase whose output is no longer needed. The model often knows that
    moment. This capability lets it say so: an accepted call
    [requests compaction](https://pydantic.dev/docs/ai/capabilities/compaction/#requesting-compaction) with reason
    `'model_requested'` and the `focus` the model passed, so the history is compacted before the run's next model
    request by the agent's compaction handlers, such as `SummarizingCompaction` or `TieredCompaction`.

    The tool compacts nothing itself, so the tool call and its return stay paired in the kept tail and the
    model can see that it asked. A request made while another is pending, like `CompactionThreshold`'s,
    merges into it, keeping the model's reason and focus.

    Under durable execution the tool runs as the engine's tool call unit, and the request is made by this
    capability's hooks in workflow code, so the compaction is the run's own durable compaction step: a handler's
    model calls, like `SummarizingCompaction`'s `summarize`, run as its durable operations. The hook is
    `after_tool_execute`, or `wrap_tool_execute` once the unit returns, where the call's other hooks run inside the
    unit, as for concurrent calls under DBOS with a workspace.

    Example:
        ```python
        from pydantic_ai import Agent
        from pydantic_ai.capabilities import CompactionThreshold
        from pydantic_ai_harness.compaction import CompactOnRequest, SummarizingCompaction

        agent = Agent(
            'openai:gpt-5.6-luna',
            capabilities=[
                CompactionThreshold(fraction=0.8),
                SummarizingCompaction(keep_messages=6),
                CompactOnRequest(min_tokens=30_000, max_per_run=2),
            ],
        )
        ```
    """

    min_tokens: int | None = field(default=None, kw_only=True)
    """Refuse a request while the history is estimated at fewer tokens than this. `None` disables the check."""

    max_per_run: int | None = field(default=None, kw_only=True)
    """Refuse requests once this many have compacted the history in the run. `None` disables the check.

    A request counts while it's waiting for the next model request, and once a compaction after it is kept or
    made model requests, like a summary that was paid for and then discarded for not being smaller. One that
    compacted nothing without a model request, because a `CompactionStartEvent` listener cancelled it, no
    capability could compact, or the strategy declined, doesn't count. Calls merged into one compaction count once.

    Where a response's calls run in durable units of their own, as concurrent calls under DBOS with a workspace,
    the last request left goes to the first `compact_context` call of the response, even if that call never runs,
    for example because its arguments are invalid.
    """

    tokenizer: Callable[[str], int] | None = field(default=None, kw_only=True)
    """Optional token counter for `min_tokens`; defaults to the built-in text estimate."""

    id: str | None = field(default='compact_on_request', kw_only=True)

    _toolset: FunctionToolset[AgentDepsT] | None = field(default=None, init=False, repr=False, compare=False)
    """The one `compact_context` toolset, built once so durable execution sees the leaf it registered."""

    # Only hooks read and change it, in the run's own code, which a durable engine replays: the `compact_context` tool
    # itself decides nothing. So the default `tool_access='refuse'` keeps it out of every durable unit's payload.
    _requests: ClassVar[CapabilityState[_Requests]] = CapabilityState(_Requests)

    # Worked out once per response and looked up per call, by the response's `id`. Like `_requests`, never recorded.
    _calls: ClassVar[CapabilityState[dict[int, _ResponseCalls]]] = CapabilityState(dict[int, _ResponseCalls])

    def __post_init__(self) -> None:
        if self.min_tokens is not None and self.min_tokens < 1:
            raise ValueError('min_tokens must be positive.')
        if self.max_per_run is not None and self.max_per_run < 1:
            raise ValueError('max_per_run must be positive.')

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> CompactOnRequest[AgentDepsT]:
        """Return a copy, so each registration of one instance counts its own requests.

        The requests are per-run capability state, which is kept per instance: without a copy, two registrations of
        one instance would share them, and the second would refuse a request the first accepted. A shallow copy, sharing
        the toolset this instance builds once, as durable execution registers it.
        """
        return replace_no_init(self, _toolset=self._compact_toolset)

    def get_toolset(self) -> AgentToolset[AgentDepsT] | None:
        """Register the `compact_context` tool, in the one toolset this instance builds."""
        return self._compact_toolset

    @property
    def _compact_toolset(self) -> FunctionToolset[AgentDepsT]:
        if self._toolset is None:
            tool = Tool(_compact_context, name='compact_context', tool_kind=_COMPACT_CONTEXT_KIND)
            self._toolset = FunctionToolset([tool], id=self.id or 'compact_on_request')
        return self._toolset

    async def wrap_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        """Make the request of a `compact_context` call that `after_tool_execute` accepted inside a durable unit."""
        if tool_def.tool_kind != _COMPACT_CONTEXT_KIND.id:
            return await handler(args)
        deferred = ctx._compaction_requests  # pyright: ignore[reportPrivateUsage]
        assert deferred is not None, 'a tool call hook runs in a run'
        # An earlier attempt of this call ID can have raised after leaving its request to the run.
        deferred.deferred.pop(call.tool_call_id, None)
        result = await handler(args)
        if call.tool_call_id in deferred.deferred:
            requests = self._requests(ctx)
            _settle(ctx, requests)
            place = self._call_position(ctx)
            order = None if place is None else (ctx.run_step, place[0])
            _request(ctx, requests, deferred.deferred[call.tool_call_id], order=order)
        return result

    async def after_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: Any,
    ) -> Any:
        """Accept a `compact_context` call by requesting compaction, or refuse it, answering with the reason.

        The decision is made here rather than in the tool function: under durable execution the tool
        can run in an activity that sees neither the message history nor this run's state, while
        hooks run with the run itself.

        Inside a durable unit the request is left to `wrap_tool_execute`, which runs in the run's own code. Calls
        run in units of their own are decided by the order the model made them. The calls of one response share a
        compaction, so they count once: when only one request is left, the first of them gets it, and otherwise all
        are accepted. The first keeps that place even if it never completes, such as with invalid arguments, so the
        model's retry of it gets its turn.
        """
        if tool_def.tool_kind != _COMPACT_CONTEXT_KIND.id:
            return result
        unit = ctx._in_unit()  # pyright: ignore[reportPrivateUsage]
        requests = self._requests(ctx)
        place = None
        if unit is not ctx:
            # The run makes the request and counts it, so decide on a copy here.
            requests = replace(requests)
            # A call nested in another tool's call, under its ID, has no place of its own in the response.
            if unit.tool_name == call.tool_name:
                place = self._call_position(ctx)
        _settle(ctx, requests)
        if place is None:
            used = requests.accepted + (requests.pending is not None)
        else:
            used = requests.accepted + (not place[1])
        if self.max_per_run is not None and used >= self.max_per_run:
            return f'Not compacted: the limit of {self.max_per_run} compaction requests for this run has been reached.'
        if self.min_tokens is not None:
            tokens = estimate_context_tokens(ctx.messages, self.tokenizer)
            if tokens < self.min_tokens:
                return (
                    f'Not compacted: the history is about {tokens} tokens, below the minimum of '
                    f'{self.min_tokens}, so compacting would save little.'
                )
        focus = args.get('focus')
        focus = focus if isinstance(focus, str) and focus else None
        if unit is ctx:
            _request(ctx, requests, focus)
            return result
        unit_requests = unit._compaction_requests  # pyright: ignore[reportPrivateUsage]
        assert unit_requests is not None, 'a durable unit of a run has compaction requests of its own'
        # A nested call is never taken up by the outer call's `wrap_tool_execute`.
        if unit.tool_name != call.tool_name:
            unit_requests.reject_nested()
        unit_requests.defer(call.tool_call_id, focus)
        return result

    def _call_position(self, ctx: RunContext[AgentDepsT]) -> tuple[int, bool] | None:
        """The position of the context's call in the response that holds it, and whether it counts as first of its tool.

        The latest response says which positions are first of their tool. `None` for a call no response holds.
        """
        if (tool_call_id := ctx.tool_call_id) is None:
            return None
        responses = (message for message in reversed(ctx.messages) if isinstance(message, ModelResponse))
        holder = next(
            (
                calls
                for calls in (self._response_calls(ctx, response) for response in responses)
                if tool_call_id in calls.positions
            ),
            None,
        )
        if holder is None:
            return None
        position = holder.positions[tool_call_id]
        latest = next(message for message in reversed(ctx.messages) if isinstance(message, ModelResponse))
        firsts = self._response_calls(ctx, latest).firsts
        return position, not firsts or firsts[position]

    def _response_calls(self, ctx: RunContext[AgentDepsT], response: ModelResponse) -> _ResponseCalls:
        """Where each call of `response` is, worked out the first time it's asked for in the run."""
        known = self._calls(ctx)
        if (calls := known.get(id(response))) is None:
            calls = known[id(response)] = _ResponseCalls(response, positions={}, firsts=[])
            tool_names: set[str] = set()
            for position, call in enumerate(response.tool_calls):
                calls.positions.setdefault(call.tool_call_id, position)
                calls.firsts.append(call.tool_name not in tool_names)
                tool_names.add(call.tool_name)
        return calls

    async def before_model_request(
        self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        """Note the run's request count before core compacts for the pending request, to see if compacting billed."""
        requests = self._requests(ctx)
        pending = requests.pending
        if pending is not None and pending.requests_before is None and ctx.run_step != pending.step:
            requests.pending = replace(pending, requests_before=ctx.usage.requests)
        return request_context

    async def after_model_request(
        self, ctx: RunContext[AgentDepsT], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        """Note whether the step's compaction made model requests.

        Core counts the step's own request in the run's usage when it commits the response, after this hook, so the
        requests counted since the step began are the compaction's.
        """
        requests = self._requests(ctx)
        pending = requests.pending
        if pending is not None and pending.requests_before is not None and pending.billed is None:
            requests.pending = replace(pending, billed=ctx.usage.requests > pending.requests_before)
        return response


def _request(
    ctx: RunContext[Any], requests: _Requests, focus: str | None, *, order: tuple[int, int] | None = None
) -> None:
    """Request compaction, merged by the call's place in the response when `order` gives it, and count it."""
    if order is None:
        ctx.request_compaction(reason='model_requested', focus=focus)
    else:
        compaction_requests = ctx._compaction_requests  # pyright: ignore[reportPrivateUsage]
        assert compaction_requests is not None
        compaction_requests.request_in_call_order(RequestedCompaction(reason='model_requested', focus=focus), order)
    if requests.pending is None:
        requests.pending = _PendingRequest(step=ctx.run_step, parts=_compaction_parts(ctx.messages))


def _settle(ctx: RunContext[Any], requests: _Requests) -> None:
    """Count the pending request if a compaction since it was kept or billed, or forget it if neither.

    Core settles a request at the next model request: it compacts the history, or it's cancelled, dropped or
    declined. A kept compaction leaves a `CompactionPart` the history didn't hold when the request was made;
    a discarded one that made model requests leaves them in the run's usage. Both are read in workflow code, so
    a durable replay counts as the run it replays did.
    """
    pending = requests.pending
    if pending is None or ctx.run_step == pending.step:
        return
    requests.pending = None
    if pending.billed or any(
        all(part is not seen for seen in pending.parts) for part in _compaction_parts(ctx.messages)
    ):
        requests.accepted += 1
