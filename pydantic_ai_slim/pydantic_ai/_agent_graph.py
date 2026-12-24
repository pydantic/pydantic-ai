from __future__ import annotations as _annotations

import asyncio
import dataclasses
import inspect
import itertools
import time
import warnings
import weakref
from collections import Counter, deque
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Generator,
    Iterable,
    Mapping,
    Sequence,
)
from contextlib import (
    AbstractContextManager,
    AsyncExitStack,
    aclosing,
    asynccontextmanager,
    contextmanager,
    nullcontext,
    suppress,
)
from contextvars import Context, ContextVar, copy_context
from copy import copy, deepcopy
from dataclasses import field, replace
from datetime import datetime
from functools import lru_cache, partial
from typing import TYPE_CHECKING, Any, Generic, Literal, NamedTuple, NoReturn, TypeAlias, TypeGuard, assert_never, cast
from weakref import WeakValueDictionary

import anyio
from opentelemetry.trace import Tracer
from pydantic import ValidationError
from typing_extensions import TypeVar

from pydantic_ai._fallback import AttemptLog, has_no_actionable_output
from pydantic_ai._history_processor import HistoryProcessor
from pydantic_ai._instrumentation import (
    DEFAULT_INSTRUMENTATION_VERSION,
    capture_current_context,
    capture_model_request_span_context,
    capture_model_response_span_context,
    get_instructions as _get_history_instructions,
    get_instructions_source as _get_history_instructions_source,
    mcp_telemetry_url_ids,
    mcp_telemetry_url_tool_names,
    mcp_telemetry_url_toolset_ids,
    open_request_policy,
    record_exception,
    set_error_status,
    set_provider_request_id,
    withhold_unowned_toolset_ids,
)
from pydantic_ai._model_request_attempts import AttemptStart, carried_attempts, failed_attempt
from pydantic_ai._parts_manager import (
    output_tool_part_kinds,
    stamp_and_type_call_part,
    tool_part_kinds,
    ui_visibility_stamps,
)
from pydantic_ai._tool_execution import (
    last_response_index,
    output_tool_retries_exceeded,
    pending_output,
    process_tool_calls,
)
from pydantic_ai._utils import (
    ScopedTask,
    aclose_if_supported,
    cancel_and_drain,
    dataclass_setstate,
    dataclasses_no_defaults_repr,
    fill_run_metadata,
    is_str_dict,
    now_utc,
    validate_model_response,
)
from pydantic_ai._uuid import uuid7
from pydantic_ai.capabilities._deferred_capability_loader import DeferredCapabilityLoader
from pydantic_ai.capabilities._dynamic import has_per_step_capabilities, refresh_per_step_capabilities
from pydantic_ai.capabilities.abstract import (
    AbstractCapability,
    ModelSelector,
    _LoweredInstructionSource,  # pyright: ignore[reportPrivateUsage]
    _relocates_tools,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.capabilities.capability import Capability
from pydantic_ai.capabilities.combined import (
    CombinedCapability,
    native_tool_capability_id,
)
from pydantic_ai.capabilities.compaction import CompactionModelRequest, CompactionRequest, CompactionResult
from pydantic_ai.capabilities.wrapper import WrapperCapability
from pydantic_ai.models import (
    CompletedStreamedResponse,
    ModelRequestContext,
    _has_instruction_state,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.native_tools import AbstractNativeTool
from pydantic_ai.native_tools._tool_search import ToolSearchTool
from pydantic_ai.tool_manager import ToolManager
from pydantic_ai.toolsets._tool_search import (
    _discovered_tool_names_in_order,  # pyright: ignore[reportPrivateUsage]
    parse_discovered_tools,
    removed_tool_names,
    withdrawn_tool_names,
)
from pydantic_graph import BaseNode, End, Graph, GraphBuilder, GraphRunContext
from pydantic_graph.basenode import NodeRunEndT

from . import (
    _content_filter,
    _display,
    _enqueue,
    _output,
    _run_user,
    _system_prompt,
    _usage_attribution,
    exceptions,
    messages as _messages,
    models,
    result,
    usage as _usage,
)
from ._appended_messages import AppendedMessages
from ._cancel import RunCancellation, claim_run_work
from ._capability_activation import activate_capabilities, deactivate_unloaded
from ._capability_loads import (
    deferred_capability_ids,
    keep_loaded_state,
    keep_lowered_instructions,
    keep_surviving_parts,
    latest_compaction_index,
)
from ._capability_parts import has_capability_parts
from ._capability_state import CapabilityStateValues
from ._compaction_requests import CompactionRequests, RequestedCompaction
from ._compaction_view import CompactionView
from ._context_size import (
    context_input_tokens,
    context_tokens,
    mark_compacted_size,
    mark_compaction_kept_responses,
    mark_context_input_tokens,
    unmark_compacted_size,
)
from ._conversation_marks import stored_boundary
from ._deferred_capabilities import (
    _holds_client_loads,  # pyright: ignore[reportPrivateUsage]
    _parse_loaded_capabilities,  # pyright: ignore[reportPrivateUsage]
    code_unloaded_capability_ids,
    code_unloaded_prepared_tools,
    host_only_capability_ids,
    lowered_catalog_block_id,
    parse_loaded_capabilities,
    prepared_tools_record,
    rebuild_prepared_tools,
    registered_loaded_capability_ids,
    unloaded_reveals,
)
from ._durable_replay import in_replay_scope, replaying
from ._enqueue import held_part
from ._genai_prices import best_effort_price, fill_response_cost
from ._history_mirroring import HistoryMirroringMessages, MirroredHistory
from ._instructions import (
    LoadedInstructionValues,
    LoweredCapabilities,
    instruction_window,
    loaded_instruction_withdrawal,
    loaded_part_capability_id,
    lowered_block_id,
    lowered_capability_ids,
    recorded_prefix,
    restate_loaded_instructions,
    update_instruction_history,
    update_loaded_instruction_history,
    update_lowered_instruction_history,
)
from ._request_settings import merge_request_settings, resolve_request_settings, warn_recorded_credential_headers
from ._run_context import (
    AnchoredEvidence,
    ContextValues,
    EventStreamBuffer,
    dispatch_event_stream,
    recorded_workspace_ref,
    run_step_scope,
    set_current_request_attempt,
    set_current_run_context,
)
from ._state_parts import (
    RequestState,
    StateKey,
    StateStatement,
    capability_statements,
    drop_state_a_hook_ended,
    may_hold_state,
    record_enqueued_state,
    record_state,
    record_state_after_compaction,
    restate_state_hooks_dropped,
    withdraw_state_of,
)
from ._telemetry import current_run_span
from ._token_estimate import estimate_token_count
from ._unsupported_settings import suppress_warnings as suppress_unsupported_setting_warnings
from ._usage_reservations import RequestReservation
from .conversation import Conversation
from .exceptions import RequestLimitApproachingWarning, ToolRetryError
from .messages import (
    _AFTER_MODEL_REQUEST_SKIPPED_KEY,  # pyright: ignore[reportPrivateUsage]
    _DEFERRED_PAUSE_KEY,  # pyright: ignore[reportPrivateUsage]
    _PYDANTIC_AI_METADATA_KEY,  # pyright: ignore[reportPrivateUsage]
    _clean_message_history,  # pyright: ignore[reportPrivateUsage]
    _is_deferred_pause_record,  # pyright: ignore[reportPrivateUsage]
    _is_tool_result_part,  # pyright: ignore[reportPrivateUsage]
    _merge_consecutive_messages,  # pyright: ignore[reportPrivateUsage]
    _names_client_tools,  # pyright: ignore[reportPrivateUsage]
    _repair_dangling_tool_calls,  # pyright: ignore[reportPrivateUsage]
)
from .models._batch_model import check_collectable

# `_ContinuationStreamedResponse` is an intentionally-exported member of the private
# `_continuation` module (see its `__all__`); the leading underscore is a module-privacy
# marker, not a within-package one, so the private-usage check doesn't apply here.
from .models._continuation import (
    MAX_BACKGROUND_POLLS,
    MAX_GENERATION_CONTINUATIONS,
    MergeMode,
    _ContinuationStreamedResponse,
    billed_beyond,
    cancel_abandoned_job,
    cancel_suspended_job,
    merge_mode,
    merge_responses,
    report_continuation_segment,
    resumed_response,
)
from .models._request_timeout import enforce_request_deadline, start_request_deadline, without_carried_deadline
from .models._tool_choice import is_explicit_forcing, is_forcing, resolve_tool_choice
from .models._unwrap import unwrap_model
from .models.wrapper import serving_wrapper_scope
from .output import OutputDataT, OutputSpec, PendingModelResponse, StructuredOutputMode, is_output_tool_part
from .settings import ModelSettings, ThinkingEffort
from .tools import (
    AgentNativeTool,
    DeferredToolRequests,
    DeferredToolResult,
    DeferredToolResults,
    NativeToolFunc,
    RunContext,
    ToolDefinition,
    ToolUIVisibility,
)
from .toolsets._capability_owned import stored_tool_members
from .toolsets._deferred_capability_loader import (
    capability_load_window,
    capability_tool_names,
    owned_instruction_sources,
    resolve_capability_block_instructions,
    resolve_loaded_capability_instructions,
)
from .toolsets._definition_gate import gate_catalogs, gate_group_of
from .toolsets._instruction_collection import collect_toolset_instructions
from .toolsets.abstract import AbstractToolset, ToolsetTool
from .toolsets.combined import CombinedToolset
from .toolsets.wrapper import WrapperToolset

if TYPE_CHECKING:
    from .agent import Agent
    from .in_flight import InFlightRegistry
    from .models.instrumented import InstrumentationSettings
    from .workspaces import Workspace, WorkspaceRef

__all__ = (
    'GraphAgentState',
    'GraphAgentDeps',
    'UserPromptNode',
    'ModelRequestNode',
    'CallToolsNode',
    'build_run_context',
    'capture_run_messages',
    'HistoryProcessor',
    'resolve_conversation',
    'resolve_conversation_id',
    'process_tool_calls',
    'resolve_run_id',
)


T = TypeVar('T')
S = TypeVar('S')
NoneType = type(None)
EndStrategy = Literal['early', 'graceful', 'exhaustive']
"""How to handle function tool calls a model requests alongside a result that ends the run.

The final result usually comes from an output tool call, but with
[`NativeOutput`][pydantic_ai.output.NativeOutput], [`PromptedOutput`][pydantic_ai.output.PromptedOutput],
or image output it comes from the text or image the model returns in the same response.

- `'early'`: Output tools run in the order the model emitted them and the run ends at the first one
  that succeeds; function tools are not executed. If every output tool fails, function tools run so
  the model can correct on the next round. Likewise, if the response contains a valid structured
  output (`NativeOutput`/`PromptedOutput` text, or an image) alongside function tool calls, that output
  ends the run and the function tools are skipped. Plain, unstructured text output (`str` or
  `TextOutput`) does *not* skip tools this way — the model isn't told its text is final, so its
  preamble shouldn't silently cancel a tool call; the function tools run and the run continues.
- `'graceful'` (default): Tools run in the order the model emitted them — function tools that precede
  an output tool complete before it. Output tools run in order and the first success wins; subsequent
  output tools are skipped (their side effects don't run). If a function tool raises
  [`ModelRetry`][pydantic_ai.exceptions.ModelRetry], the output result is suppressed and the retry is
  surfaced to the model instead.
- `'exhaustive'`: Every tool runs (in parallel by default); the first valid output by emission order
  becomes the final result. As with `'graceful'`, a function tool's
  [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] suppresses the output result. Use `sequential=True`
  on a tool (including via [`ToolOutput`][pydantic_ai.output.ToolOutput]) to make it a barrier that
  doesn't overlap with others.

Under `'graceful'` and `'exhaustive'`, a structured output (`NativeOutput`/`PromptedOutput` text, or an
image) returned alongside function tool calls does *not* end the run early: the function tools run and
the run continues, so their results can inform the model's eventual output. Only `'early'` skips them.

Under every strategy, an output tool result doesn't end the run while `'drain'` work in
[`ctx.in_flight`][pydantic_ai.tools.RunContext.in_flight] runs or content is queued for the model: it's refused,
and the model gives its output again once it has that work's result or content. Under `'graceful'` and
`'exhaustive'` that includes work a function tool in the same response started; under `'early'` those tools run
only if the output is refused or fails, as with any failed output. See
[Output while work or messages are pending](../output.md#output-while-work-is-pending).

The default changed from `'early'` to `'graceful'` in v2. Set `end_strategy='early'` to keep the v1
behavior where the run ends the instant an output tool succeeds.
"""


AgentGraphSleepFunc = Callable[[float], Awaitable[None]]
"""Type for async sleep functions used by the agent graph."""

_AGENT_GRAPH_SLEEP: ContextVar[AgentGraphSleepFunc | None] = ContextVar(
    'pydantic_ai.agent_graph_sleep',
    default=None,
)


@contextmanager
def set_agent_graph_sleep(sleep_func: AgentGraphSleepFunc, *, replace: bool = True) -> Generator[None]:
    """Set a custom async sleep function for agent graph delays.

    By default, the agent graph uses `anyio.sleep` when it needs to wait during
    a run. A durability capability registers its engine's durable sleep here for
    its runs, from `BaseDurabilityCapability.durable_sleep`, so that delays survive
    workflow replays and don't waste activity time.

    With `replace=False`, a sleeper already registered for this context, for example with
    `Agent.using_sleep`, is left in place.

    Example:
    ```python
    from pydantic_ai import Agent


    async def durable_sleep(seconds: float) -> None:
        ...  # e.g. `await workflow.sleep(seconds)` under Temporal

    with Agent.using_sleep(durable_sleep):
        ...
    ```
    """
    if not replace and _AGENT_GRAPH_SLEEP.get() is not None:
        yield
        return
    token = _AGENT_GRAPH_SLEEP.set(sleep_func)
    try:
        yield
    finally:
        _AGENT_GRAPH_SLEEP.reset(token)


async def _agent_graph_sleep(delay: float, *, skip_unrecorded_default: bool = False) -> None:
    """Use the registered sleeper, or use AnyIO unless an unrecorded default wait can be skipped."""
    sleep_func = _AGENT_GRAPH_SLEEP.get()
    if sleep_func is not None:
        await sleep_func(delay)
        return
    if skip_unrecorded_default:
        from .durable_exec._patches import default_sleep_records_timer

        if not default_sleep_records_timer():
            return
    await anyio.sleep(max(delay, 0))


DepsT = TypeVar('DepsT')
OutputT = TypeVar('OutputT')


async def _with_event_stream_buffer(
    stream: AsyncIterator[_messages.AgentStreamEvent],
    event_stream_buffer: list[_messages.AgentStreamEvent],
) -> AsyncIterator[_messages.AgentStreamEvent]:
    """Drain buffered run events at the start and end of a node stream.

    Events buffered while the node stream is live are yielded by the stream itself, as soon as they
    are emitted (see `_iter_completed_or_buffered`); draining them here as well could yield them
    ahead of an earlier event the stream is about to deliver, inverting emission order.
    """
    try:
        while event_stream_buffer:
            yield event_stream_buffer.pop(0)
        async for event in stream:
            yield event
        while event_stream_buffer:
            yield event_stream_buffer.pop(0)
    finally:
        await aclose_if_supported(stream)


async def buffered_events(
    event_stream_buffer: list[_messages.AgentStreamEvent],
) -> AsyncIterator[_messages.AgentStreamEvent]:
    """Stream the events in `event_stream_buffer`, removing each as it's yielded."""
    while event_stream_buffer:
        yield event_stream_buffer.pop(0)


def leftover_event_stream(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[Any, Any]],
    events: list[_messages.AgentStreamEvent] | None = None,
) -> AsyncIterator[_messages.AgentStreamEvent]:
    """The events buffered after the run's last node stream closed, wrapped in the capability chain as a node's are.

    Hooks that run once a node has finished, and the pending-message drain at the end of a run, can emit events no
    node stream remains to deliver. `events` streams those events, taken out of the buffer, instead of all of it.
    """
    run_context = build_run_context(ctx)
    source = ctx.state.event_stream_buffer if events is None else events
    inner = dispatch_event_stream(run_context, buffered_events(source))
    return aiter(ctx.deps.root_capability.wrap_run_event_stream(run_context, stream=inner))


def _context_changes(before: Context, after: Context) -> list[tuple[ContextVar[Any], Any]]:
    """Return values newly set or replaced between two task-context snapshots."""
    return [(var, after[var]) for var in after if var not in before or before[var] is not after[var]]


def _apply_context_changes(changes: Sequence[tuple[ContextVar[Any], Any]]) -> None:
    """Apply captured task-context values to the current task."""
    for var, value in changes:
        var.set(value)


def _mark_after_model_request_skipped(response: _messages.ModelResponse) -> None:
    """Record that `response` was kept without `after_model_request` seeing it. See `_AFTER_MODEL_REQUEST_SKIPPED_KEY`."""
    metadata = dict(response.metadata or {})
    namespace = metadata.get(_PYDANTIC_AI_METADATA_KEY)
    metadata[_PYDANTIC_AI_METADATA_KEY] = {
        **(namespace if is_str_dict(namespace) else {}),
        _AFTER_MODEL_REQUEST_SKIPPED_KEY: True,
    }
    response.metadata = metadata


def _after_model_request_skipped(response: _messages.ModelResponse) -> bool:
    """Whether `response` was kept without `after_model_request` seeing it. See `_AFTER_MODEL_REQUEST_SKIPPED_KEY`."""
    namespace = (response.metadata or {}).get(_PYDANTIC_AI_METADATA_KEY)
    return is_str_dict(namespace) and namespace.get(_AFTER_MODEL_REQUEST_SKIPPED_KEY) is True


_CANCEL_DELIVERY_PASSES = 8
"""How many passes of the event loop a stopped stream's cancel gets to reach a handler that runs in another task.

A task hop normally takes one pass, but a wrapper that awaits something before it cancels its handler task, or goes
through `asyncio.wait`, a task group or a queue, can take more, so this is a heuristic rather than a per-hop guarantee.
Once the passes run out, `stream_done` is set and the handler is released as it was before the cancel was delivered
first, which is also what happens when a wrapper shields its handler task.

A deterministic delivery, cancelling the handler's own task and waiting until its stream has closed, was tried and
rejected: a handler that is a child of a task group the wrapper doesn't own then ends with a bare `CancelledError`,
which cancels every other run sharing that group, such as a request pool.
"""


def _wrapper_stopped_handler(stream_error: BaseException | None, stream_done: anyio.Event) -> bool:
    """Whether `wrap_model_request` stopped the handler while the consumer still pulled from the stream.

    A consumer that stopped the stream leaves `stream_done` unset until the request is cancelled, so an unset
    `stream_done` then isn't `wrap_model_request` stopping the handler.
    """
    return stream_error is None and not stream_done.is_set()


async def _cancel_stopped_request(
    wrap_task: asyncio.Task[Any],
    handler_task: asyncio.Task[Any] | None,
    handler_left_wait: anyio.Event,
    stream_done: anyio.Event,
) -> None:
    """Cancel the request of a stream its consumer stopped, signal the handler the stream is done, and wait for the end.

    A `wrap_model_request` that runs the handler in a task of its own passes the graph's cancel on to it. If the handler
    had already resumed from `stream_done`, that cancel would land while it closes the model stream and cut the close
    short. So when the handler isn't in `wrap_task`, the cancel gets up to `_CANCEL_DELIVERY_PASSES` passes of the event
    loop to reach the handler where it waits on `stream_done`, and `stream_done` is set after. The wait is bounded, so a
    handler whose wrapper doesn't pass the cancel on, such as one that shields it, is released as it is when the stream
    is done, rather than never. The drain doesn't cancel again, since a second cancel would cut the cleanup the first
    one started.
    """
    if handler_task is wrap_task or wrap_task.done():
        stream_done.set()
        await cancel_and_drain(wrap_task)
        return
    wrap_task.cancel()
    try:
        with anyio.CancelScope(shield=True):
            for _ in range(_CANCEL_DELIVERY_PASSES):
                if handler_left_wait.is_set() or wrap_task.done():
                    break
                await anyio.lowlevel.checkpoint()
    finally:
        stream_done.set()
    with anyio.CancelScope(shield=True):
        await asyncio.gather(wrap_task, return_exceptions=True)


def _interrupted_stream_response(
    stream_error: BaseException, partial: _messages.ModelResponse
) -> _messages.ModelResponse:
    """The response to record for a streamed turn the consumer stopped.

    The composite treats every `aclose()` (which the handler teardown triggers) as a *detach*, so
    `partial.state` is `'suspended'` whenever the last segment is a still-pending job — regardless of
    *why* the consumer stopped. Only the graph knows why, from `stream_error`'s type:

    - `GeneratorExit` is a walk-away detach (the consumer broke out of `run_stream`/`stream_text`). Mirror
      the non-streaming detach: keep `'suspended'` so the run is resumable, and leave the job alive.
    - any other exception is a genuine downstream failure. Mirror the non-streaming cancel-on-error policy:
      force `'interrupted'` (non-resumable); the graph best-effort cancels the still-live job so it doesn't leak.
    """
    detached = isinstance(stream_error, GeneratorExit) and partial.state == 'suspended'
    response = replace(partial, state='suspended' if detached else 'interrupted')
    if not detached:
        # The run stopped before `after_model_request` saw it, so a run resumed from it must not act on it.
        _mark_after_model_request_skipped(response)
    fill_response_cost(response)
    return response


NEW_CONVERSATION: Literal['new'] = 'new'
"""Sentinel value for `conversation_id` that forces a fresh conversation, ignoring any
`conversation_id` present in `message_history`. See `resolve_conversation_id`."""


def resolve_conversation_id(
    explicit: str | None,
    message_history: Sequence[_messages.ModelMessage] | None,
    *,
    default: str | None = None,
) -> str:
    """Resolve the `conversation_id` to use for an agent run.

    Priority:

    1. `explicit == 'new'` → fresh id (forks a conversation off the supplied history).
    2. Explicit string → used as-is.
    3. Most recent non-`None` `conversation_id` on `message_history` (scanned from the end).
    4. Fresh id.

    A fresh id is `default` when given (a durable engine's replay-stable id), and a UUID7
    otherwise. Either way it is distinct from the run's `run_id`, so callers can
    treat the two identifiers as independent.
    """
    if explicit is not None and explicit != NEW_CONVERSATION:
        return explicit
    if explicit is None and message_history:
        for message in reversed(message_history):
            if (cid := message.conversation_id) is not None:
                return cid
    return default if default is not None else str(uuid7())


def resolve_conversation(
    conversation: Conversation | None,
    *,
    message_history: Sequence[_messages.ModelMessage] | None,
    usage: _usage.RunUsage | None,
    conversation_id: str | None,
) -> tuple[
    Sequence[_messages.ModelMessage] | None,
    _usage.RunUsage | None,
    str | None,
    str | None,
    list[_messages.ModelMessage] | None,
    bool,
]:
    """Resolve a `conversation` argument into the three arguments it stands in for, plus its revision and unsaved messages.

    The last item is whether the messages before the unsaved ones may have changed since they were
    stored, so the store has to check them.

    The usage is copied on the way out. A run accumulates into the `RunUsage` it is handed, so
    passing the conversation's own object would make running from a conversation change it —
    double-counting across two runs started from the same one, and corrupting it as a point to
    branch from. `copy` covers the mutable `details` mapping too, per `UsageBase.__copy__`.
    """
    if conversation is None:
        return message_history, usage, conversation_id, None, None, False

    if conflicts := [
        name
        for name, value in (
            ('message_history', message_history),
            ('usage', usage),
            ('conversation_id', conversation_id),
        )
        if value is not None
    ]:
        listed = ' and '.join(f'`{name}`' for name in conflicts)
        raise exceptions.UserError(
            f'`conversation` already carries {listed}, so passing both is ambiguous. '
            f'Pass the conversation on its own, or pass its pieces yourself.'
        )

    index = conversation.new_message_index
    unsaved = None if index is None else conversation.messages[index:]
    return (
        conversation.messages,
        copy(conversation.usage),
        conversation.conversation_id,
        conversation.revision,
        unsaved,
        index is not None and stored_boundary(conversation) is None,
    )


def resolve_run_id(
    explicit: str | None,
    message_history: Sequence[_messages.ModelMessage] | None,
) -> str:
    """Resolve the `run_id` to use for an agent run.

    Unlike `conversation_id`, `run_id` is never inherited from `message_history`.
    Each agent run — including a deferred-tool resume — gets its own id so
    `new_messages()` can key off stamped `run_id` values.

    Priority:

    1. Explicit string → used as-is (raises `UserError` if empty, or if that id already
       appears on `message_history`). `Agent` passes a durable engine's replay-stable
       default here when the caller gave none.
    2. Fresh UUID7.
    """
    if explicit is not None:
        if explicit == '':
            raise exceptions.UserError(
                '`run_id` must be a non-empty string when provided. '
                'Empty `run_id` breaks `new_messages()` boundary detection.'
            )
        if message_history and _first_run_id_index(message_history, explicit) < len(message_history):
            raise exceptions.UserError(
                f'`run_id={explicit!r}` already appears in `message_history`. '
                'Each agent run needs a distinct `run_id`; reuse breaks `new_messages()`. '
                'Use `conversation_id` to correlate across turns or deferred-tool resume. '
                'When retrying a failed run with the same `run_id`, rebuild `message_history` '
                "without the failed attempt's messages."
            )
        return explicit
    return str(uuid7())


MAX_MODEL_REQUEST_ATTEMPTS = 100
"""Ceiling on how many times one request step may be attempted.

A step attempts the model more than once when a hook raises
[`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest]: a fallback capability walking a
chain, or a retry capability re-running the same model. Neither is bounded by
[`UsageLimits.request_limit`][pydantic_ai.usage.UsageLimits.request_limit], which counts request
steps rather than attempts, so this is the backstop against a capability that retries forever. It is
set far above any real chain: exceeding it means a capability bug, not a long chain.
"""


class StepModelSettings(NamedTuple):
    """A step's model settings, as resolved from the step model's own `settings` and the agent, capability and run layers."""

    merged: ModelSettings | None
    """The layers merged onto the step model's own `settings`: what the step's request starts from."""
    layered: ModelSettings | None
    """The layers alone, what an attempt at another model starts from: see `_AttemptBaseline.settings_for`."""


@dataclasses.dataclass
class _AttemptBaseline:
    """The request as `before_model_request` left it, before any model-specific preparation.

    Every attempt is prepared from this rather than from the previous attempt's output, so a model
    never inherits a history translated for a different provider's profile (see #4882) or a
    compaction decision made for a different context window.
    """

    messages: list[_messages.ModelMessage]
    model_settings: ModelSettings | None
    model_request_parameters: models.ModelRequestParameters
    model: models.Model
    """The model the hooks left the request to: an attempt at it starts from `model_settings` as is."""
    hook_settings: dict[str, Any]
    """The settings the hooks set on top of the step's resolved settings."""
    hook_removed_settings: set[str]
    """The resolved settings the hooks removed."""
    layered_settings: ModelSettings | None
    """The step's settings from the agent, capabilities and run, without the step model's own `settings`."""
    copy_tool_definitions: bool = False
    """Whether each attempt gets its own copies of the tool definitions, schemas included, native tools and output object.

    Only when a `prepare_model_request` hook could edit them for one attempt, to keep the common path cheap.
    """
    native_tool_factories: list[tuple[NativeToolFunc[Any], int | None]] = dataclasses.field(
        default_factory=list[tuple[NativeToolFunc[Any], int | None]]
    )
    """The native tool factories resolved for the step's model, each with the position of what it resolved to.

    `None` when it resolved to no tool. A factory whose tool the hooks removed isn't listed, so it stays removed.
    """

    @classmethod
    def capture(
        cls,
        request_context: ModelRequestContext,
        step_settings: StepModelSettings,
        *,
        copy_tool_definitions: bool,
        native_tool_factories: Sequence[_NativeToolFactoryResult[Any]] = (),
    ) -> _AttemptBaseline:
        """Capture the request as the hooks left it, and what they changed in the step's resolved settings.

        A hook that sets a value equal to the one the step already resolved to counts as leaving it unchanged,
        so an attempt at another model uses that model's own value.
        """
        final: dict[str, Any] = dict(request_context.model_settings or {})
        resolved: dict[str, Any] = dict(step_settings.merged or {})
        native_tools = request_context.model_request_parameters.native_tools
        factories: list[tuple[NativeToolFunc[Any], int | None]] = []
        for factory, tool in native_tool_factories:
            if tool is None:
                factories.append((factory, None))
            elif (index := next((i for i, native in enumerate(native_tools) if native is tool), None)) is not None:
                factories.append((factory, index))
        return cls(
            messages=list(request_context.messages),
            model_settings=request_context.model_settings,
            model_request_parameters=request_context.model_request_parameters,
            model=request_context.model,
            hook_settings={key: value for key, value in final.items() if key not in resolved or resolved[key] != value},
            hook_removed_settings={key for key in resolved if key not in final},
            layered_settings=step_settings.layered,
            copy_tool_definitions=copy_tool_definitions,
            native_tool_factories=factories,
        )

    def settings_for(self, model: models.Model) -> ModelSettings | None:
        """The settings an attempt at `model` starts from.

        The step's settings are built on the step model's own `settings`, which aren't another model's: an
        attempt at another model starts from the agent, capability and run settings, plus whatever the hooks
        changed, and that model merges in its own `settings` when it prepares the request, as each
        `FallbackModel` candidate does.
        """
        if model is self.model:
            return self.model_settings
        return self.with_hook_changes(self.layered_settings)

    def with_hook_changes(self, layered_settings: ModelSettings | None) -> ModelSettings | None:
        """`layered_settings`, the agent, capability and run settings, with what the hooks changed applied on top."""
        settings = {
            key: value
            for key, value in {**(layered_settings or {}), **self.hook_settings}.items()
            if key not in self.hook_removed_settings
        }
        return cast(ModelSettings, settings) if settings else None

    def rewind_suspended(self) -> None:
        """Drop the suspended response a resumed step would continue, so the next attempt starts over.

        A resumed step's first attempt continues the provider-side job of a suspended response. Once
        that attempt has failed (which cancels the job) or its continuation was rejected, there is
        nothing left to continue: the next attempt generates the turn afresh from the history before it.
        """
        if (
            self.messages
            and isinstance(last := self.messages[-1], _messages.ModelResponse)
            and last.state == 'suspended'
        ):
            self.messages.pop()

    async def resolve_native_tools(self, run_context: RunContext[Any], request_context: ModelRequestContext) -> None:
        """Resolve the native tool factories again for an attempt at another model than the step's.

        A factory decides from `ctx.model` which native tool, if any, the model gets, and what it decided for the
        step's model may not be supported by, or mean the same to, another one. Only the factory sees the model
        serving the attempt as `ctx.model`; to everything else, `RunContext.model` stays the step's model.
        """
        if not self.native_tool_factories or unwrap_model(request_context.model) is unwrap_model(self.model):
            return
        attempt_context = _attempt_run_context(run_context, request_context)
        parameters = request_context.model_request_parameters
        native_tools: list[AbstractNativeTool | None] = list(parameters.native_tools)
        for factory, index in self.native_tool_factories:
            tool = await _resolve_native_tool_factory(factory, attempt_context)
            if index is None:
                native_tools.append(tool)
            else:
                native_tools[index] = tool
        request_context.model_request_parameters = replace(
            parameters, native_tools=[tool for tool in native_tools if tool is not None]
        )

    def restore(self, request_context: ModelRequestContext) -> None:
        # Fresh containers, down to the lists, dicts and sets inside the settings and parameters at any depth, so
        # a hook that edits them in place for one attempt doesn't change what the next attempt starts from. The
        # messages and other items they hold are shared, as `before_model_request` shares them; so are the tool
        # definitions, the native tools and the output object, unless a `prepare_model_request` hook could edit them
        # in place.
        request_context.messages = list(self.messages)
        request_context._attempt_messages = self.messages  # pyright: ignore[reportPrivateUsage]
        request_context.model_settings = _copy_settings(self.settings_for(request_context.model))
        parameters = self.model_request_parameters
        copy_tools = _copy_tool_definition if self.copy_tool_definitions else _same_tool_definition
        output_object = parameters.output_object
        native_tools = parameters.native_tools
        if self.copy_tool_definitions:
            if output_object is not None:
                output_object = replace(output_object, json_schema=_copy_container(output_object.json_schema))
            native_tools = [deepcopy(tool) for tool in native_tools]
        request_context.model_request_parameters = replace(
            parameters,
            function_tools=[copy_tools(tool) for tool in parameters.function_tools],
            native_tools=list(native_tools),
            output_object=output_object,
            tool_visibility=_copy_container(parameters.tool_visibility),
            revealed_tool_names=set(parameters.revealed_tool_names),
            introduced_tool_names=set(parameters.introduced_tool_names),
            deferred_capability_ids=set(parameters.deferred_capability_ids),
            output_tools=[copy_tools(tool) for tool in parameters.output_tools],
            instruction_parts=_copy_instruction_parts(parameters.instruction_parts),
        )


@dataclasses.dataclass
class _StepRecording:
    """The instructions and model settings changes the step recorded on its request, to record again for an attempt.

    An attempt at another model than the step's is sent the instructions and settings resolved for that model, so
    history records those instead: the changes recorded for the step's model are replaced by the ones recorded, the
    same way, for the model serving the attempt. An attempt a compaction is applied to records its instructions again
    against the compacted messages (see `record_compacted`), since the compaction opens a new instruction window.
    Whichever attempt is accepted, history holds what it was sent.
    """

    messages: list[_messages.ModelMessage]
    """The request's messages, as the before-chain left them, which the changes are recorded against."""
    targets: list[_messages.ModelRequest]
    """The requests the changes are recorded on: see `_history_recording_targets`."""
    instruction_targets: list[_messages.ModelRequest]
    """The requests the instructions sent are rendered onto."""
    starts: list[int]
    """Where on each target the instruction changes start."""
    instructions: list[str | None]
    """The `instructions` of each target, then each instruction target, before the instructions were recorded."""
    parameters: models.ModelRequestParameters | None
    """The request parameters the before-chain left, whose `instruction_parts` are replaced by another model's.

    `None` when a hook changed the instruction parts it was given: those stay as the hook left them for every
    attempt, as there's no telling how the hook would have changed another model's.
    """
    loaded_parts: list[_messages.InstructionPart]
    """The loaded capabilities' instruction parts the request was built with, which the prefix is split from."""
    resolved_loaded_parts: list[_messages.InstructionPart]
    """The loaded capabilities' instruction parts as of the before-chain, which the prefix is split from."""
    loaded_capability_ids: Collection[str]
    instruction_records: list[Sequence[_messages.ModelRequestPart]]
    """The instruction changes currently recorded on each target."""
    settings_records: list[Sequence[_messages.ModelRequestPart]]
    """The model settings changes currently recorded on each target."""
    resolved: list[_messages.InstructionPart] | None
    """The instruction parts currently recorded, as resolved before the hooks."""
    removed: frozenset[_messages.InstructionId]
    """The ids of the blocks the instructions currently recorded remove (see `update_instruction_history`)."""
    sent: list[_messages.InstructionPart] | None
    """The instruction parts currently sent."""
    effort: ThinkingEffort | None
    """The thinking effort currently recorded, as `_record_model_settings_changes` resolves it."""
    rewrites_outside_prefix: bool
    """Whether the instructions were recorded for a model that reads dynamic rewrite-mode blocks outside the prefix."""
    lowered: LoweredCapabilities
    """The capabilities below operator authority, by id, with their toolsets (see `update_instruction_history`)."""
    compacted: list[_messages.ModelMessage] | None = None
    """The compacted messages the current attempt sends, which the instruction window is found in instead of `messages`.

    A compaction ends the instruction window, so the request it's applied to opens a new one (see `record_compacted`).
    """

    def record(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[Any, Any]],
        model: models.Model,
        model_settings: ModelSettings | None,
        resolved: list[_messages.InstructionPart] | None,
        removed: frozenset[_messages.InstructionId],
    ) -> None:
        """Record the instructions resolved for `model`, and `model_settings`, in place of what's recorded now.

        `resolved` is ignored when a hook changed the instruction parts (see `parameters`). Afterwards, `sent` holds the
        instruction parts to send.
        """
        rewrites_outside_prefix = model._rewrite_instructions_outside_prefix  # pyright: ignore[reportPrivateUsage]
        record_instructions = self.parameters is not None and (resolved, removed, rewrites_outside_prefix) != (
            self.resolved,
            self.removed,
            self.rewrites_outside_prefix,
        )
        effort = model._unified_effort(model_settings)  # pyright: ignore[reportPrivateUsage]
        record_settings = effort != self.effort
        if not record_instructions and not record_settings:
            return
        tails = self._take_records(
            [
                [
                    *(self.instruction_records[index] if record_instructions else ()),
                    *(self.settings_records[index] if record_settings else ()),
                ]
                for index in range(len(self.targets))
            ]
        )
        if record_instructions:
            self.resolved = resolved
            self.removed = removed
            self.rewrites_outside_prefix = rewrites_outside_prefix
            self._record_instructions()
        for target, tail in zip(self.targets, tails):
            target.parts = [*target.parts, *tail]
        if record_settings:
            self._withdraw_settings_events(ctx)
            ends = [len(target.parts) for target in self.targets]
            self.effort = _record_model_settings_changes(ctx, model, model_settings, self.messages, self.targets)
            self.settings_records = [target.parts[end:] for target, end in zip(self.targets, ends)]

    def _withdraw_settings_events(self, ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[Any, Any]]) -> None:
        """Take the events for the settings changes about to be replaced out of the run's event buffer.

        Each `ModelSettingsDeltaEvent` carries a part history records, so one whose part is replaced must not reach a
        consumer that rebuilds history from the events. Attempts are made before the step's events are streamed, so
        they're still buffered.
        """
        replaced = [part for records in self.settings_records for part in records]
        buffer = ctx.state.event_stream_buffer
        buffer[:] = [
            event
            for event in buffer
            if not (
                isinstance(event, _messages.ModelSettingsDeltaEvent) and any(event.part is part for part in replaced)
            )
        ]

    def _take_records(self, replaced: list[list[_messages.ModelRequestPart]]) -> list[list[_messages.ModelRequestPart]]:
        """Cut each target back to where the instruction changes start, returning what followed without `replaced`."""
        tails: list[list[_messages.ModelRequestPart]] = []
        for target, start, old_parts in zip(self.targets, self.starts, replaced):
            tails.append([part for part in target.parts[start:] if not any(part is old for old in old_parts)])
            target.parts = target.parts[:start]
        return tails

    def record_compacted(self, compacted: list[_messages.ModelMessage] | None) -> None:
        """Record the instructions again with their window found in `compacted`, the messages an attempt sends.

        A compaction applied to the attempt ends the instruction window, so the request opens a new one with the
        current values, rather than being sent the old window's prefix and opening the new one only on the next
        request. `None` records them against the step's own messages again, for an attempt whose compaction was
        discarded. Only the prefix's records are replaced: the blocks delivered through history, loaded and below
        `'operator'` authority, are stated on the compacted history by the compaction itself (see
        `_keep_capability_loads`). Instruction parts a hook changed are left as it recorded them (see `parameters`).
        """
        if self.parameters is None or compacted is self.compacted:
            return
        self.compacted = compacted
        tails = self._take_records([list(records) for records in self.instruction_records])
        self._record_instructions()
        for target, tail in zip(self.targets, tails):
            target.parts = [*target.parts, *tail]

    def _record_instructions(self) -> None:
        """Record `resolved` as the step recorded its own, and render what's sent onto the instruction targets.

        Expects the targets cut back to where the instruction changes start (see `_take_records`). Afterwards, `sent`
        holds the instruction parts to send, and `instruction_records` what was recorded.
        """
        assert self.parameters is not None
        for target, instructions in zip([*self.targets, *self.instruction_targets], self.instructions):
            target.instructions = instructions
        messages = self.compacted if self.compacted is not None else self.messages
        parameters = replace(
            self.parameters, instruction_parts=_request_instruction_parts(self.resolved, self.loaded_parts)
        )
        prefix_parts, _ = _split_loaded_instruction_parts(
            parameters, self.resolved_loaded_parts, self.loaded_capability_ids
        )
        sent = update_instruction_history(
            messages,
            prefix_parts,
            self.targets,
            removed=self.removed,
            rewrites_outside_prefix=self.rewrites_outside_prefix,
            lowered=self.lowered,
        )
        for target in self.instruction_targets:
            if sent is None:
                # As the step left the request when it resolved no instructions.
                target.instructions = None
            else:
                _apply_instruction_parts(target, sent, messages)
        self.sent = sent
        self.instruction_records = [target.parts[start:] for target, start in zip(self.targets, self.starts)]


def _attempt_run_context(run_context: RunContext[DepsT], request_context: ModelRequestContext) -> RunContext[DepsT]:
    """The run context the hooks resolved again for an attempt at another model see: that model as `ctx.model`."""
    return replace(run_context, model=request_context.model, _model_id=request_context.model_id)


def _copy_settings(settings: ModelSettings | None) -> ModelSettings | None:
    """A copy of `settings` whose values can be edited in place without sharing, as `_copy_container` copies them."""
    if settings is None:
        return None
    return cast(ModelSettings, {key: _copy_container(value) for key, value in settings.items()})


def _copy_tool_definition(tool: ToolDefinition) -> ToolDefinition:
    """A copy of `tool` whose JSON schema and metadata can be edited in place without sharing."""
    return replace(
        tool,
        parameters_json_schema=_copy_container(tool.parameters_json_schema),
        metadata=_copy_container(tool.metadata),
    )


def _same_tool_definition(tool: ToolDefinition) -> ToolDefinition:
    return tool


def _copy_container(value: T) -> T:
    """A copy of `value` if it's a list, dict or set, and of the lists, dicts and sets nested in it.

    So it can be edited in place, at any depth, without sharing. Other values, like tool definitions, are shared.
    """
    if type(value) is dict:
        return cast(T, {key: _copy_container(item) for key, item in cast(dict[Any, Any], value).items()})
    if type(value) is list:
        return cast(T, [_copy_container(item) for item in cast(list[Any], value)])
    if isinstance(value, list | dict | set):
        # A subclass, or a set, whose items are hashable and so not edited in place: a copy of the same type.
        return cast(T, copy(value))  # pyright: ignore[reportUnknownArgumentType]
    return value


def _copy_instruction_parts(parts: list[_messages.InstructionPart] | None) -> list[_messages.InstructionPart] | None:
    """Copies of `parts`, so a hook editing one in place for an attempt changes neither the recording nor another attempt."""
    return None if parts is None else [copy(part) for part in parts]


@dataclasses.dataclass
class _HandlerState:
    """What the model-request handler has produced so far, read back once the wrapper chain returns."""

    response: _messages.ModelResponse | None = None
    """The current attempt's response, kept for history when a hook converts it into a `ModelRetry`."""
    usage_recorded: bool = False
    """Whether `response`'s usage was already committed at the provider boundary."""
    over_limit_response: _messages.ModelResponse | None = None
    """The billed response the request itself stopped on by crossing a usage limit, kept for history as
    `'interrupted'` (see `ModelRequestNode._keep_over_limit_response`)."""
    accounted_responses: list[_messages.ModelResponse] = dataclasses.field(
        default_factory=list[_messages.ModelResponse]
    )
    """Every provider response whose usage was committed this step, including rejected attempts'."""
    described_attempts: Sequence[_messages.ModelRequestAttempt] = ()
    """This step's failed attempts, whose usage was committed when they failed: a response carrying them
    in its `failed_attempts` only describes that usage, so it isn't counted again."""
    pending: tuple[ModelRequestContext, _messages.ModelResponse] | None = None
    """The pending response the current attempt returned, which the run ends with unless a hook rejects it.

    A rejected attempt's pending response is withdrawn when it's rejected (see `_cancel_rejected_job`), so this only
    ever holds the latest attempt's, which `_settle_pending` leaves for a later run or withdraws once the step ends."""

    def record(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[Any, Any]],
        response: _messages.ModelResponse,
        request_context: ModelRequestContext,
    ) -> None:
        """Commit a provider response's usage at the provider boundary."""
        self.response = response
        self.usage_recorded = True
        ModelRequestNode._record_response_usage(ctx, response, request_context=request_context)  # pyright: ignore[reportPrivateUsage]
        self.accounted_responses.append(response)


@dataclasses.dataclass
class _FailedAttempts:
    """The attempts at a request step that a hook moved on from, recorded the way `FallbackModel` records its own.

    An attempt fails when its error or response leads a hook to raise
    [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest], or a `FallbackExceptionGroup` that ends
    the step. They're kept in the same `AttemptLog` a `FallbackModel` keeps: on the response the step is
    answered with, or on that group, and as ERROR child spans of the request's `chat` span.

    The records only describe usage committed elsewhere: a rejected response's usage was committed at the
    provider boundary when it arrived, before any hook judged it, so they are attached after that and
    never counted again.
    """

    log: AttemptLog = dataclasses.field(default_factory=AttemptLog)

    def record(
        self,
        request_context: ModelRequestContext,
        failure: Exception | _messages.ModelResponse,
        start: AttemptStart,
        retry: exceptions.RetryModelRequest | None = None,
    ) -> None:
        """Record that the attempt started at `start` failed with `failure`, an error or a rejected response.

        `retry` is what a hook raised to move on from it, if it asked for another attempt: one without a model
        retried the same model, and is recorded as a retry rather than a fallback.
        """
        ledger = request_context._usage_response_ledger  # pyright: ignore[reportPrivateUsage]
        if isinstance(failure, _messages.ModelResponse):
            # Described by what the provider billed for it, recorded just before the hook rejected it: a copy
            # for a resumed suspended response (see `billed_beyond`), whose usage leaves out what the run that
            # suspended it already counted.
            failure = ledger.responses[-1]
        policy = open_request_policy()
        self.log.record(
            request_context.model,
            failure,
            start,
            parent=policy.span if policy else None,
            tracer=policy.tracer if policy else None,
            kind='retry' if retry is not None and retry.model is None else 'fallback',
        )
        if isinstance(failure, _messages.ModelResponse):
            # The rejected response now has its own span, which reports its usage, so the `chat` span
            # describes only the response that answers, as it does under `FallbackModel`.
            ledger.rejected.append(failure)
        capture_model_response_span_context(request_context, None)

    def record_exhausted(
        self,
        request_context: ModelRequestContext,
        failure: Exception | _messages.ModelResponse,
        start: AttemptStart,
        group: exceptions.FallbackExceptionGroup,
    ) -> None:
        """Record the last attempt of a chain a hook gave up on by raising `group`, and list every attempt on it."""
        if group is not failure and not group.attempts:
            self.record(request_context, failure, start)
            self.list_on(group)
            return
        # The model's own group, such as a `FallbackModel`'s, lists the attempts it made itself. The attempts this
        # step made before it come first, so a `FallbackModel` that's one of `ModelFallback`'s models doesn't drop them.
        group.attempts = [
            *(attempt for attempt in self.log.attempts if not any(attempt is own for own in group.attempts)),
            *group.attempts,
        ]

    def list_on(self, group: exceptions.FallbackExceptionGroup) -> None:
        """List every attempt on a group a hook ended the request with, as `ModelFallback` leaves that to the agent."""
        group.attempts = list(self.log.attempts)


@dataclasses.dataclass
class _PreparedAttempt:
    """An attempt as the `prepare_model_request` hooks left it, before compaction, model wrappers and token counting.

    The rest of the preparation starts from this, so an attempt retried after a context overflow is prepared again for
    the same model, from the same request, without running the hooks again.
    """

    model: models.Model
    model_id: str | None
    messages: list[_messages.ModelMessage]
    model_settings: ModelSettings | None
    model_request_parameters: models.ModelRequestParameters

    @classmethod
    def capture(cls, request_context: ModelRequestContext) -> _PreparedAttempt:
        return cls(
            model=request_context.model,
            model_id=request_context.model_id,
            messages=list(request_context.messages),
            model_settings=request_context.model_settings,
            model_request_parameters=request_context.model_request_parameters,
        )

    def restore(self, request_context: ModelRequestContext) -> None:
        request_context.model = self.model
        request_context._serving_wrapper = None  # pyright: ignore[reportPrivateUsage]
        request_context.model_id = self.model_id
        request_context.messages = list(self.messages)
        request_context.model_settings = self.model_settings.copy() if self.model_settings is not None else None
        request_context.model_request_parameters = self.model_request_parameters


@dataclasses.dataclass
class _AttemptCompaction:
    """What the `compact_history` hooks did for one attempt at a request, kept until the attempt is accepted or discarded.

    The compacted history is sent with the attempt, and replaces the run's history only once a response to it is
    kept: a compaction for a model that then fails was made for that model's context window and provider, so it's
    dropped with the attempt, and the next attempt compacts again for its own model.
    """

    requested: RequestedCompaction | None = None
    """The pending request, which is settled when the attempt is accepted, or `None` when there was none."""
    result: CompactionResult | None = None
    """What the capability that compacted returned, or `None` when none did."""
    committed: list[_messages.ModelMessage] | None = None
    """The history to commit: the compacted one, with the persistent originals of what it kept."""
    sent: list[_messages.ModelMessage] | None = None
    """The messages to send: the compacted history, with this request's own edits to what it kept."""
    record: _messages.CompactionRecord | None = None
    """What the run result reports about the compaction once it's kept."""
    error: exceptions.ModelAPIError | None = None
    """The error compacting failed with, which fails the attempt."""
    billed: _messages.ModelResponse | None = None
    """The record the compaction's usage was committed with, at the provider boundary."""
    size: tuple[_messages.ModelRequest, int] | None = None
    """The compacted size recorded on the compacted history's last request, removed if the attempt is discarded."""
    recording: _StepRecording | None = None
    """The step's instruction recording, recorded again for the compacted history while it's sent."""

    def commit(self, ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[Any, Any]]) -> None:
        """Replace the run's history with the compacted one, now that a response to it is kept."""
        # A compaction that failed sent nothing compacted, so the request stays pending for the next request.
        if self.requested is not None and self.error is None:
            ctx.state.compaction_requests.settle(self.requested)
        if self.committed is None or self.record is None or self.record.replaced is None:
            return
        history = ctx.state.message_history
        # The history the compaction replaced is the start of the run's: what hooks appended to it since, like an
        # `after_model_request` hook's `ctx.messages.append(...)`, is kept after the compacted history.
        compacted = len(self.record.replaced)
        removed = compacted - len(self.committed)
        # In place: `capture_run_messages` and every `RunContext` of the run hold this list.
        history[:] = [*self.committed, *history[compacted:]]
        # Located again where the part now is in the run's history, so the record can't disagree with it.
        position = _part_position(history, self.record.part)
        self.record.part_message_index, self.record.part_index = position
        ctx.state.compactions.append(self.record)
        if ctx.deps.resumed_request_index is not None:
            # As after the before-chain: the request a run resumes from history is the last one, which compaction keeps.
            shifted = ctx.deps.resumed_request_index - removed
            ctx.deps.resumed_request_index = shifted if shifted >= 0 else None
        ctx.deps.new_message_index = _first_new_message_index(
            history,
            ctx.state.run_id,
            resumed_request=ctx.deps.resumed_request,
            resumed_request_index=ctx.deps.resumed_request_index,
        )
        # Tools are dispatched against what the history now shows as loaded and discovered, as the request saw it.
        _refresh_loaded_capability_ids(ctx)
        _refresh_discovered_tool_names(ctx)

    def discard(self, request_context: ModelRequestContext) -> None:
        """Count the discarded compaction's usage like that of a response a hook rejected to make another attempt."""
        if self.billed is not None:
            request_context._usage_response_ledger.rejected.append(self.billed)  # pyright: ignore[reportPrivateUsage]
        if self.size is not None:
            unmark_compacted_size(self.size[0])
        if self.recording is not None:
            # The next attempt starts from the step's own recording, as it does from the history before compacting.
            self.recording.record_compacted(None)
        self.result = self.committed = self.sent = self.record = self.billed = self.error = self.size = None

    def restore(self, request_context: ModelRequestContext, prepared: _PreparedAttempt) -> None:
        """Reset `request_context` to the request the `prepare_model_request` hooks left, with this compaction."""
        prepared.restore(request_context)
        if self.sent is not None:
            request_context.messages = list(self.sent)
            # A reader of the hooked request, like a trajectory judge, sees the request this compaction sends.
            request_context._hooked_messages = list(self.sent)  # pyright: ignore[reportPrivateUsage]
            self._record_instructions(request_context)

    def _record_instructions(self, request_context: ModelRequestContext) -> None:
        """Open the instruction window the compaction starts on the request it's sent, rather than the next one."""
        recording = self.recording
        parameters = request_context.model_request_parameters
        # Instruction parts a `before_model_request` hook changed stay as it recorded them (see `record_compacted`), and
        # ones a `prepare_model_request` hook changed for this attempt are sent as it left them. Either way the request
        # stays in the window it was recorded in, so history holds what it was sent.
        if (
            recording is not None
            and recording.parameters is not None
            and parameters.instruction_parts == recording.sent
        ):
            recording.record_compacted(self.sent)
            request_context.model_request_parameters = replace(
                parameters, instruction_parts=_copy_instruction_parts(recording.sent)
            )

    def raise_error(self) -> None:
        """Fail the attempt with the error compacting failed with, if it did."""
        if self.error is not None:
            raise self.error

    def settle_failed(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[Any, Any]],
        request_context: ModelRequestContext,
        *,
        error: BaseException,
        response_kept: bool,
    ) -> None:
        """Settle the compaction of an attempt that ended with `error` instead of a response.

        A response a hook retried with a retry prompt is kept in history, so the history it answered is too.
        """
        if isinstance(error, exceptions.ModelRetry) and response_kept:
            self.commit(ctx)
        else:
            self.discard(request_context)

    def take(self, other: _AttemptCompaction) -> None:
        """Make `other` this attempt's compaction, in place, once this one has been discarded."""
        self.requested = other.requested
        self.result = other.result
        self.committed = other.committed
        self.sent = other.sent
        self.record = other.record
        self.error = other.error
        self.billed = other.billed
        self.size = other.size
        if self.size is not None:
            mark_compacted_size(*self.size)


_OverflowRetry: TypeAlias = Callable[[exceptions.ModelContextWindowExceededError], Awaitable[bool]]
"""Compacts an attempt the model rejected for exceeding its context window; returns whether to send it again."""


@dataclasses.dataclass
class _StreamAttempt:
    """An attempt at opening a request step's stream, from its preparation until it's sent or moved on from."""

    model: models.Model
    """The model the `prepare_model_request` hooks picked, without capability wrappers, which a further attempt starts from."""
    compaction: _AttemptCompaction
    """What the `compact_history` hooks did for the attempt."""
    retry_overflow: _OverflowRetry | None
    """How to compact and send it again if the model rejects it for exceeding its context window, once."""
    resend: bool = False
    """Whether it's to be sent again, compacted after a context overflow."""

    async def resend_overflowed(self, error: Exception, *, billed: bool) -> bool:
        """Compact the attempt if `error` is a context overflow before any billed output, to send it once more."""
        retry = self.retry_overflow
        if retry is None or billed or not isinstance(error, exceptions.ModelContextWindowExceededError):
            return False
        self.retry_overflow = None
        self.resend = await retry(error)
        return self.resend


def _same_message(a: _messages.ModelMessage, b: _messages.ModelMessage) -> bool:
    return a is b or a == b


def _check_compaction_result(
    result: CompactionResult, given: Sequence[_messages.ModelMessage], given_standing: int
) -> int:
    """Check that a compacted history keeps what core and the providers rely on, whichever capability compacted.

    `given_standing` is how many parts the standing system prompt of `given` had before the hooks ran. Returns where
    the messages kept as they were start: `result.kept_from`, or the default for it.
    """
    messages = result.messages
    handler = result.handler
    if not messages or not isinstance(messages[-1], _messages.ModelRequest):
        raise exceptions.UserError(
            f'The history compacted by {handler!r} must end with the request being answered, a `ModelRequest`.'
        )
    part = result.part
    # A `ModelRequest` already refuses a `CompactionPart` naming a provider, so a provider's part can only be in the
    # `ModelResponse` it arrived in, and ours in a request: where the post-compaction window starts for each.
    latest = next(
        (
            (index, latest_part)
            for index in reversed(range(len(messages)))
            for latest_part in reversed(messages[index].parts)
            if isinstance(latest_part, _messages.CompactionPart)
        ),
        None,
    )
    # By identity: the record locates the part in the committed history by it.
    if latest is None or latest[1] is not part:
        raise exceptions.UserError(
            f'The history compacted by {handler!r} must contain its `CompactionResult.part` object itself, as its '
            'latest `CompactionPart`: that is where the compacted history starts.'
        )
    if _is_empty_summary(part):
        raise exceptions.UnexpectedModelBehavior(
            f'The compaction by {handler!r} produced an empty summary, which would replace the history with nothing.'
        )
    holder = latest[0]
    if isinstance(messages[holder], _messages.ModelRequest) and _standing_prompt_count(messages) < given_standing:
        raise exceptions.UserError(
            f'The history compacted by {handler!r} must open with the standing system prompt of the history it was '
            'given, ahead of its `CompactionPart`: put the summary after the opening `SystemPromptPart`s, or the '
            "system prompt is sent as user text to models that don't take it inline."
        )
    if (kept_from := result.kept_from) is None:
        return _default_kept_from(messages, holder, given)
    if not _keeps_unchanged_tail(messages, holder, kept_from, given):
        raise exceptions.UserError(
            f'The `kept_from` of the history compacted by {handler!r} must be after its `CompactionPart`, and the '
            'messages from there on must be the last messages of the history it was given, unchanged.'
        )
    return kept_from


def _standing_prompt_count(messages: Sequence[_messages.ModelMessage]) -> int:
    """How many `SystemPromptPart`s the standing system prompt of `messages` has, as the request to a model counts it.

    The requests a history starts with are merged into one before they're sent, so their parts are counted together.
    """
    return len(models._leading_standing_system_prompt(messages))  # pyright: ignore[reportPrivateUsage]


class _PartPosition(NamedTuple):
    message_index: int
    part_index: int


def _part_position(messages: Sequence[_messages.ModelMessage], part: _messages.CompactionPart) -> _PartPosition:
    """Where `part` is in `messages`, by identity: the checks, the loads step and the commit all keep the object."""
    for message_index, message in enumerate(messages):
        for part_index, candidate in enumerate(message.parts):
            if candidate is part:
                return _PartPosition(message_index, part_index)
    raise AssertionError('The compacted history was checked to contain its `CompactionPart`.')  # pragma: no cover


def _mark_kept_responses(committed: Sequence[_messages.ModelMessage], holder: int) -> None:
    """Record on the message holding a compaction's part how many responses with usage it kept after it, if any.

    Those responses measured the history before the compaction, so a size estimate doesn't read them as the size of the
    compacted history, and a size trigger doesn't fire again straight away.
    """
    kept = sum(
        1
        for message in committed[holder + 1 :]
        if isinstance(message, _messages.ModelResponse) and message.usage.input_tokens
    )
    if kept:
        mark_compaction_kept_responses(committed[holder], kept)


async def _compacted_size(
    run_context: RunContext[Any], committed: Sequence[_messages.ModelMessage], holder: int, *, sends: bool
) -> tuple[_messages.ModelRequest, int] | None:
    """The request a compaction ends with and the compacted history's estimated tokens, to record on it.

    `None` when the compaction isn't sent or isn't recorded.
    A conversation store keeps the messages the compaction replaced, so a reloaded history can hold more than the
    compacted request sent: the size estimate counts the difference with this. Only for a part in a request: a
    provider trims the history before a part in a response itself, so a reload sends no more than the compaction left.
    A durable run recorded before the record replays without it, so its estimates don't change.
    """
    if not (
        sends
        and isinstance(committed[holder], _messages.ModelRequest)
        and isinstance(last := committed[-1], _messages.ModelRequest)
    ):
        return None
    from .durable_exec._base import COMPACTED_SIZE_PATCH
    from .durable_exec._patches import replay_patched

    if not await replay_patched(run_context, COMPACTED_SIZE_PATCH):
        return None
    return last, estimate_token_count(committed)


def _drop_added_request(
    record: _messages.CompactionRecord, added: _messages.ModelRequest, removed_at: int | None
) -> None:
    """Describe a `compact_history` run's compaction without the request the run added to compact with.

    That request was in the history the compaction replaced. `removed_at` is where the run removed it from the
    compacted history, or `None` when the compaction summarized it away, so the compacted history never held it.
    """
    # Set when the compaction was made; only a record loaded from a serialized result lacks it.
    assert record.replaced is not None
    replaced = [message for message in record.replaced if message is not added]
    record.messages_before -= len(record.replaced) - len(replaced)
    record.replaced = replaced
    if removed_at is None:
        return
    record.messages_after -= 1
    # It's after the part, in the kept tail, unless a handler wrote it out ahead of the messages it kept.
    record.kept_from -= removed_at < record.kept_from
    record.part_message_index -= removed_at < record.part_message_index


def _compaction_timestamp(holder: _messages.ModelMessage, step_request: _messages.ModelRequest) -> datetime:
    """When a compaction's usage is priced: a timestamp from the history, not the clock.

    A durable replay or recovery reads the clock differently, which could price it differently and flip a cost limit.
    The provider's compaction response has its own; a summary written into a request is priced at the step's own
    request, which the request step always stamps before the attempt. The history's last message isn't used: a
    `before_model_request` hook may have appended an unstamped request after it.
    """
    if isinstance(holder, _messages.ModelResponse):
        return holder.timestamp
    assert step_request.timestamp is not None
    return step_request.timestamp


def _is_empty_summary(part: _messages.CompactionPart) -> bool:
    """Whether `part` stands for nothing: it has neither a summary (or a truncation's note) nor encrypted content."""
    has_summary = bool(part.content and part.content.strip())
    return not has_summary and not part.encrypted_content


def _default_kept_from(
    messages: Sequence[_messages.ModelMessage], holder: int, given: Sequence[_messages.ModelMessage]
) -> int:
    """Where the longest tail after the message holding the summary that the given history ends with starts."""
    kept_from = len(messages)
    while (
        kept_from > holder + 1
        and (kept := len(messages) - kept_from) < len(given)
        and _same_message(messages[kept_from - 1], given[len(given) - kept - 1])
    ):
        kept_from -= 1
    return kept_from


def _keeps_unchanged_tail(
    messages: Sequence[_messages.ModelMessage], holder: int, kept_from: int, given: Sequence[_messages.ModelMessage]
) -> bool:
    """Whether `messages[kept_from:]` comes after the summary and is the end of the given history, unchanged."""
    kept = len(messages) - kept_from
    return (
        holder < kept_from <= len(messages)
        and kept <= len(given)
        and all(map(_same_message, messages[kept_from:], given[len(given) - kept :]))
    )


def _keep_capability_loads(
    run_context: RunContext[Any],
    original: list[_messages.ModelMessage],
    compacted: list[_messages.ModelMessage],
    kept_from: int,
) -> tuple[list[_messages.ModelMessage], int]:
    """Record again, after the compaction, the deferred capability loads and tool discoveries it dropped.

    Whichever capability compacted. Returns the compacted history with the records, and where its kept messages start
    now: the records go ahead of them, or, after a provider's compaction response and the requests following it, into
    them, which ends the kept tail after them. The capability parts that must survive compaction it dropped are added
    again in the same place (see `CompactionSurvival`).

    The instructions of a load recorded again are stated with it, and the blocks below `'operator'` authority the
    compaction dropped are stated after it: the step's own were recorded before the attempt compacted, so the request
    would otherwise go without them (#16742).
    """
    messages = keep_loaded_state(
        original,
        compacted,
        kept_from=kept_from,
        deferred_ids=deferred_capability_ids(run_context),
        host_only=host_only_capability_ids(run_context.capabilities),
    )
    messages = keep_lowered_instructions(original, messages, kept_from=kept_from)
    messages = keep_surviving_parts(original, messages, kept_from=kept_from, run_id=run_context.run_id)
    if messages is not compacted:
        inserted = len(messages) - len(compacted)
        index = next(
            (index for index, (new, old) in enumerate(zip(messages, compacted)) if new is not old),
            len(compacted),
        )
        kept_from = kept_from + inserted if index <= kept_from else index + inserted
    return restate_loaded_instructions(original, messages), kept_from


def _can_serve(root: AbstractCapability[Any], ctx: RunContext[Any], requested: RequestedCompaction) -> bool:
    """Whether a capability of the run can compact for `requested`: one it's scoped to, unless it has a fallback."""
    if not root._handles_compact_history(ctx):  # pyright: ignore[reportPrivateUsage]
        return False
    return (
        requested.capabilities is None
        or requested.fallback
        or root._handles_compaction_for(ctx, requested.capabilities)  # pyright: ignore[reportPrivateUsage]
    )


def _latest_context_tokens(messages: Sequence[_messages.ModelMessage]) -> int | None:
    """The context size the latest response in `messages` reported, or `None` without one."""
    latest = next((message for message in reversed(messages) if isinstance(message, _messages.ModelResponse)), None)
    return (context_tokens(latest) or None) if latest is not None else None


async def _step_bound_events(
    events: AsyncIterator[_messages.AgentStreamEvent],
    user_id: str | None,
    run_context: RunContext[Any],
    context_values: ContextValues,
) -> AsyncGenerator[_messages.AgentStreamEvent]:
    """A node's event stream whose every step runs with the run's `user_id` bound, as a step of the run.

    The consumer drives the stream, so the hooks and tools it runs start nested runs as the run's user, and see the
    run's context and `context_values` (see `run_step_scope`), however the consumer's own context is bound, and nothing
    stays bound across the consumer's own code.
    """
    while True:
        with _run_user.bind_user_id(user_id), run_step_scope(run_context, context_values):
            try:
                event = await anext(events)
            except StopAsyncIteration:
                return
        yield event


@dataclasses.dataclass(kw_only=True)
class GraphAgentState:
    """State kept across the execution of the agent graph."""

    message_history: list[_messages.ModelMessage] = dataclasses.field(default_factory=list[_messages.ModelMessage])
    usage: _usage.RunUsage = dataclasses.field(default_factory=_usage.RunUsage)
    output_retries_used: int = 0
    run_step: int = 0
    run_id: str = dataclasses.field(default_factory=lambda: str(uuid7()))
    """The unique identifier of this agent run.

    Resolved from the `run_id` argument to `Agent.run` (etc.), or a freshly generated
    UUID7. Unlike `conversation_id`, this is never inherited from `message_history`.
    """
    conversation_id: str = dataclasses.field(default_factory=lambda: str(uuid7()))
    """The unique identifier of the conversation this run belongs to.

    Resolved from the `conversation_id` argument to `Agent.run` (etc.), the most recent
    `conversation_id` on `message_history`, or a freshly generated UUID7. See the
    `Agent.iter` docstring for the resolution priority.
    """
    user_id: str | None = None
    """The end user this run is for: the `user_id` argument to `Agent.run` (etc.), or the one inherited from the run that started this one."""
    conversation_revision: str | None = None
    """The [`revision`][pydantic_ai.conversation.Conversation.revision] of the conversation this run was given, if any.

    Carried to the result's `conversation` unchanged, so a store can tell whether the conversation
    was saved by someone else while this run was going.
    """
    conversation_unsaved: list[_messages.ModelMessage] | None = None
    """The messages at the end of the conversation this run was given that its store doesn't have yet.

    `None` when the run wasn't given a conversation that knows its
    [`new_message_index`][pydantic_ai.conversation.Conversation.new_message_index]. The result's
    `conversation` finds them in the history to tell its store where the unsaved messages start.
    """
    conversation_deferred_tool_requests: DeferredToolRequests | None = None
    """The [`deferred_tool_requests`][pydantic_ai.conversation.Conversation.deferred_tool_requests] of the conversation this run was given, if any.

    A run that fails before it adds a message leaves them waiting, so its failed conversation keeps them.
    """
    conversation_unchecked: bool = False
    """Whether the messages before `conversation_unsaved` may have changed since they were stored, say after the conversation was serialized.

    The result's `conversation` then has its store compare them with the stored ones before appending.
    """
    conversation_saved: bool = False
    """Whether a store saved this run's whole history, through its result, so none of it is unsaved."""
    conversation_merged_tail: _messages.ModelRequest | None = None
    """The last stored request of the conversation this run was given, when the run merged the unsaved requests after it into it.

    Cleaning the history merges consecutive requests, like an output tool's result and the user prompt appended after
    it. The result's `conversation` puts this request and the unsaved ones back in place of the merged request, so its
    store doesn't get this one's parts again.
    """
    appended_messages: AppendedMessages = dataclasses.field(default_factory=AppendedMessages)
    """Internal: the history this run was given and every message it appended, which the result's `conversation` holds
    when a capability dropped or replaced some of them in `message_history`."""
    metadata: dict[str, Any] | None = None
    last_max_tokens: int | None = None
    """Last-resolved `max_tokens` from model settings, used only in error messages."""
    last_model_request_parameters: models.ModelRequestParameters | None = None
    """The model request parameters of the latest request attempt, before the model's own `prepare_request`.

    Nothing in Pydantic AI reads them.
    """
    default_output_modes: dict[str, StructuredOutputMode] = dataclasses.field(
        default_factory=dict[str, StructuredOutputMode]
    )
    """Internal: the default output mode each model's first request this run resolved to, keyed by model ID.

    See `_keep_default_output_mode`."""
    unforced_tool_choice_models: set[tuple[type[models.Model], str]] = dataclasses.field(
        default_factory=set[tuple[type[models.Model], str]]
    )
    """Internal: the class and ID of the models that rejected a forced `tool_choice` Pydantic AI resolved itself this run.

    The class tells apart models of the same ID that speak different APIs, like Chat Completions and Responses.

    Their requests leave it unforced from then on; see `_unforce_tool_choice`."""
    compactions: list[_messages.CompactionRecord] = dataclasses.field(default_factory=list[_messages.CompactionRecord])
    """The compactions this run kept, in order; see [`AgentRunResult.compactions`][pydantic_ai.agent.AgentRunResult.compactions]."""
    compaction_requests: CompactionRequests = dataclasses.field(default_factory=CompactionRequests)
    """Internal: the run's pending [`request_compaction`][pydantic_ai.tools.RunContext.request_compaction], shared by
    reference into every `RunContext` this run as the private `_compaction_requests` field."""
    pending_messages: list[_enqueue.PendingMessage] = dataclasses.field(default_factory=list[_enqueue.PendingMessage])
    """Internal: queue used by [`PendingMessageDrainCapability`][pydantic_ai.capabilities._pending_messages.PendingMessageDrainCapability]
    for messages enqueued via [`enqueue`][pydantic_ai.tools.RunContext.enqueue] or [`AgentRun.enqueue`][pydantic_ai.run.AgentRun.enqueue]."""
    event_stream_buffer: list[_messages.AgentStreamEvent] = dataclasses.field(default_factory=EventStreamBuffer)
    """Internal: run event buffer, shared by reference into every `RunContext` this run (see `build_run_context`)
    as the private `_event_stream_buffer` field. Framework code appends events to it (e.g.
    [`EnqueuedMessagesEvent`][pydantic_ai.messages.EnqueuedMessagesEvent]s from
    [`PendingMessageDrainCapability`][pydantic_ai.capabilities._pending_messages.PendingMessageDrainCapability]);
    the graph drains it into the agent event stream around node events."""
    mcp_tool_defs_cache: dict[str, dict[str, ToolDefinition]] = dataclasses.field(
        default_factory=dict[str, dict[str, ToolDefinition]]
    )
    """Per-run cache of durable-execution MCP toolset tool definitions, keyed by toolset `id`.

    Shared by reference into every `RunContext` this run (see `build_run_context`), where it is
    exposed as the private `_mcp_tool_defs_cache` field. Recreated per run and reconstructed
    identically on durable replay/recovery, which is what keeps the Temporal/DBOS MCP wrappers'
    `get_tools` scheduling replay-deterministic."""

    __setstate__ = dataclass_setstate

    def __post_init__(self) -> None:
        # Keep the persisted shape a plain list while ensuring every live graph state uses the
        # thread-safe list subclass. Pydantic deserialization also runs this hook.
        self.pending_messages = _enqueue.PendingMessageQueue(self.pending_messages)

    def is_incomplete_tool_call(self, call: _messages.ToolCallPart | None = None) -> bool:
        """Whether the last model response was truncated mid-tool-call.

        When `call` is given, only whether it is the tool call that was truncated.
        """
        return bool(
            self.message_history
            and isinstance(model_response := self.message_history[-1], _messages.ModelResponse)
            and model_response.finish_reason == 'length'
            and model_response.parts
            and isinstance(tool_call := model_response.parts[-1], _messages.ToolCallPart)
            and (call is None or call.tool_call_id == tool_call.tool_call_id)
            and _output.are_tool_call_args_cut_off(tool_call)
        )

    def check_incomplete_tool_call(self, call: _messages.ToolCallPart | None = None) -> None:
        """Raise `IncompleteToolCall` if the last model response was truncated mid-tool-call.

        When `call` is given, only raise if it is the tool call that was truncated.
        """
        if self.is_incomplete_tool_call(call):
            raise exceptions.IncompleteToolCall(_output.incomplete_tool_call_message(self.last_max_tokens))

    def consume_output_retry(
        self,
        max_output_retries: int,
        error: BaseException | None = None,
        feedback: _messages.ModelRequestPart | None = None,
    ) -> None:
        """Record one unit of output-retry budget consumption.

        Raises `OutputRetriesExceeded` when `output_retries_used` would exceed
        `max_output_retries`. Called for `ModelRetry`s from output validators (text path)
        and for `ToolRetryError`s from output-tool dispatch / empty-or-non-actionable
        responses; per-tool retry limits are still enforced separately by
        `ToolManager._check_max_retries`.

        A `RetryFeedbackPart` passed as `feedback` is stamped with the attempt this consumed, so
        its `retry.attempt` is the `ctx.retry` the next output validation sees.
        """
        self.output_retries_used += 1
        if self.output_retries_used > max_output_retries:
            self.check_incomplete_tool_call()
            message = f'Exceeded maximum output retries ({max_output_retries})'
            assert isinstance(feedback, _messages.RetryFeedbackPart)
            raise exceptions.OutputRetriesExceeded(
                message, tool_name=None, max_retries=max_output_retries, last_cause=feedback.retry.cause
            ) from error
        if isinstance(feedback, _messages.RetryFeedbackPart):  # pragma: no branch
            self.stamp_output_retry(max_output_retries, feedback, attempt=self.output_retries_used)

    def stamp_output_retry(
        self, max_output_retries: int, feedback: _messages.RetryFeedbackPart, *, attempt: int | None = None
    ) -> None:
        """Stamp `feedback` with the output retry `attempt` it is, by default the one the next retry would consume.

        A retry that would exceed the budget isn't stamped, as `consume_output_retry` doesn't stamp it.
        """
        attempt = self.output_retries_used + 1 if attempt is None else attempt
        if attempt <= max_output_retries:
            feedback.retry = dataclasses.replace(feedback.retry, attempt=attempt, max_retries=max_output_retries)


def _warn_near_default_request_limit(deps: GraphAgentDeps[Any, Any], usage: _usage.RunUsage) -> None:
    """Warn, once per run, when a run with the default `usage_limits` is about to make its request at 80% of the limit.

    There's no `stacklevel` that points at user code: this runs inside the agent graph, possibly in a task
    the caller didn't start.

    In a durable run, a request the engine replays already warned when it first ran, so it doesn't warn again, where
    the engine can tell (Temporal can; DBOS, Prefect and AWS Lambda can't, so a resumed run may warn again). And a
    filter that turns the warning into an error is dropped under Temporal and the harness's AWS Lambda engine (the
    ones that install `replay_scope()`): an error raised in Temporal workflow code fails the workflow task, which is
    retried forever, so the run would hang instead of failing. Under DBOS, Prefect and the other engines it's
    raised as usual.
    """
    if not deps.warn_near_request_limit:
        return
    request_limit = deps.usage_limits.request_limit
    assert request_limit is not None, 'The default `UsageLimits` has a `request_limit`'
    threshold = request_limit * 4 // 5
    if usage.requests + 1 < threshold:
        return
    deps.warn_near_request_limit = False
    if replaying():
        return
    try:
        warnings.warn(
            f'This run is about to make model request {usage.requests + 1} of the {request_limit} the default '
            f'`UsageLimits(request_limit={request_limit})` allows, and will raise `UsageLimitExceeded` at the limit. '
            'For long agentic runs, pass a higher limit, e.g. `usage_limits=UsageLimits(request_limit=200)`.',
            RequestLimitApproachingWarning,
            stacklevel=2,
        )
    except RequestLimitApproachingWarning:
        if not in_replay_scope():
            raise


@dataclasses.dataclass(kw_only=True)
class GraphAgentDeps(Generic[DepsT, OutputDataT]):
    """Dependencies/config passed to the agent graph."""

    user_deps: DepsT

    prompt: str | Sequence[_messages.UserContent] | None
    new_message_index: int
    resumed_request: _messages.ModelRequest | None
    resumed_request_index: int | None

    model: models.Model
    model_selector: ModelSelector[DepsT] | None
    model_selected_for_step: int | None
    evaluate_model_selector: Callable[
        [ModelSelector[DepsT], models.ModelSelectionContext[DepsT]], Awaitable[tuple[models.Model, str | None]]
    ]
    enter_model: Callable[[models.Model], Awaitable[None]]
    get_model_settings: Callable[[RunContext[DepsT]], StepModelSettings]
    usage_limits: _usage.UsageLimits
    warn_near_request_limit: bool = False
    """Whether the run has the default `usage_limits` and hasn't yet warned that it's near their `request_limit`."""
    max_output_retries: int
    end_strategy: EndStrategy
    get_instructions: Callable[
        [RunContext[DepsT]],
        Awaitable[tuple[list[_messages.InstructionPart] | None, frozenset[_messages.InstructionId]]],
    ]
    """Resolve the agent's and capabilities' instruction parts, with the ids of the blocks they remove."""

    output_schema: _output.OutputSchema[OutputDataT]
    output_validators: list[_output.OutputValidator[DepsT, OutputDataT]]
    validation_context: Any | Callable[[RunContext[DepsT]], Any]

    root_capability: AbstractCapability[DepsT]

    capabilities: dict[str, AbstractCapability[DepsT]]

    # Invariant: these two sets are shared by reference into every `RunContext` this run (their
    # identity survives `replace(ctx, ...)`, which shallow-copies) and are only ever mutated in
    # place — never reassigned. The per-step refresh relies on that shared identity for both, and
    # `discovered_tool_names` additionally on the in-step reveals written by tool execution.
    # `loaded_capability_ids` is refreshed from history only: a capability the *model* loads during
    # a step lands from the next one, since its load return only reaches history at the step's end.
    # It is still refreshed a second time within the step, after history processing has rewritten
    # that history — the only way its contents move mid-step. Reassigning either (here, or by
    # passing it to a `replace(ctx, ...=...)`) would silently break in-step tool reveals.
    loaded_capability_ids: set[str]
    discovered_tool_names: set[str]

    established_tool_names: set[str] | None = dataclasses.field(default=None, repr=False)
    """Immediately-available function tools the run's `tools` section was established with.

    Set at the run's first model request from that request's tool population, minus any tool history
    already shows arriving through a `ToolAvailabilityDeltaPart` (a newcomer from an earlier run keeps
    travelling the way it arrived). A later tool outside this set is a mid-run newcomer: it gets a delta
    and goes on the tool-addition channel instead of into `tools`. See `_record_tool_population_changes`.

    Not persisted and not needed to be: it is re-derived the same way when a run is revived, and
    durable replay re-executes the same steps against the same history.
    """

    offered_tool_names: set[str] = dataclasses.field(default_factory=set[str], repr=False)
    """Every function tool a model request of this run has carried, deferred ones included.

    A tool this run reveals counts as given to the model only once a request has carried it: a reveal can name a
    tool there's no definition for, which no request then shows the model. A reveal from an earlier run is taken
    on the history's word, since that run's requests aren't recorded. Re-derived like `established_tool_names`.
    """

    may_add_deferred_tools: bool | None = dataclasses.field(default=None, repr=False)
    """Whether the run's deferred capabilities may reveal tools, decided at the run's first model request.

    Kept for the rest of the run, so a tool added to an instructions-only capability mid-run can't change the request
    prefix. Not persisted: a later run decides afresh from its configuration.
    """

    # Resolved once before the graph starts; never changes during the run.
    workspace: Workspace
    carried_workspace_ref: WorkspaceRef | None = None
    """The ref from history this run's responses record when it has no attached workspace; `None` after `'new'`."""
    adopted_response: _messages.ModelResponse | None = None
    """The trailing history response a no-prompt run continues from, which records this run's ref like its own."""

    accepted_pending: tuple[ModelRequestContext, _messages.ModelResponse] | None = dataclasses.field(
        default=None, repr=False
    )
    """The pending response a model request returned and its hooks accepted, settled once the run ends.

    Runtime-only: `settle_accepted_pending` leaves it for a later run only if the run ends with it as its output.
    """

    @property
    def workspace_ref(self) -> WorkspaceRef | None:
        """The `workspace_ref` this run records on its responses."""
        return recorded_workspace_ref(self.workspace, self.carried_workspace_ref)

    native_tools: list[AgentNativeTool[DepsT]] = dataclasses.field(repr=False)
    tool_manager: ToolManager[DepsT]

    tracer: Tracer
    instrumentation_settings: InstrumentationSettings | None

    display_banner: _display.BannerDisplay | None
    """Shows the first-run banner, once this run has resolved the model and tools it will use.

    `None` when an installed package started the run, which never gets a banner.
    """

    agent: Agent[DepsT, Any] | None = None

    cancellation: RunCancellation = dataclasses.field(default_factory=RunCancellation, repr=False)
    """The run's first-party cancellation controller. Runtime-only: holds a live task reference."""

    in_flight: InFlightRegistry = dataclasses.field(repr=False)
    """The run's in-flight work registry, exposed as `RunContext.in_flight`. Runtime-only: holds live tasks."""

    deadline: datetime | None = None
    """The run's deadline, from `timeout=` or inherited from an enclosing run; exposed as `RunContext.deadline`."""

    step_context_values: ContextValues = ()
    """The context variable values the run's `wrap_run` and `before_run` set, applied again around each of its steps.

    Captured once its `wrap_run` handler is called. Runtime-only."""

    enclosing_runs: tuple[RunContext[Any], ...] = ()
    """The contexts of the agent runs this run was started in, outermost first; see `RunContext._enclosing_runs`."""

    in_durable_context: bool = False
    """Whether the run was started inside a durable workflow or flow, whose engine records and replays it.

    Unlike `RunContext.in_durable_context`, which answers for the code reading it, this holds for the whole run, so it
    also answers for code outside the engine's context, such as another thread while a step runs.
    """

    pending_immediate_dispatches: dict[int, list[anyio.Event]] = dataclasses.field(
        default_factory=dict[int, list[anyio.Event]], repr=False
    )
    """Settlement signals for buffered events dispatched immediately, keyed by `id(event)`.

    Runtime-only, deliberately not on `GraphAgentState`: raw object ids are meaningless in a revived
    process (a stale persisted id could even collide with a new event's address), so a revived run
    starts empty and buffered events degrade to dispatching at stream position."""

    event_stream_replacements: dict[int, _messages.AgentStreamEvent] = dataclasses.field(
        default_factory=dict[int, _messages.AgentStreamEvent], repr=False
    )
    """Legacy `hooks.on.event` replacements to apply at the consumer-facing stream position.

    Runtime-only and id-keyed like `pending_immediate_dispatches`, and excluded from persistence for
    the same reason."""

    durable_operations: dict[tuple[str, str], Callable[..., Awaitable[Any]]] = dataclasses.field(
        default_factory=dict[tuple[str, str], Callable[..., Awaitable[Any]]], repr=False
    )
    """Per-run durable capability operation dispatchers, keyed by `(capability id, operation name)`.

    Shared by reference into every `RunContext` this run and only ever mutated in place, like
    `loaded_capability_ids` above: the durability capability fills it once at run setup, and every
    later `build_run_context` has to see the same populated mapping or a durable operation called
    from a per-request hook would silently run inline.
    """

    run_capabilities_by_id: dict[str, AbstractCapability[DepsT]] = dataclasses.field(
        default_factory=dict[str, AbstractCapability[Any]], repr=False
    )
    """The run's capability instances by `id`, used for worker-side durable recovery.

    Shared by reference and mutated in place, for the same reason as `durable_operations`.
    """

    activated_capabilities: dict[int, AbstractCapability[DepsT]] = dataclasses.field(
        default_factory=dict[int, AbstractCapability[Any]], repr=False
    )
    """The capabilities `on_activate` ran for in this run, shared by reference with every `RunContext`.

    See `RunContext._activated_capabilities`.
    """

    run_state: CapabilityStateValues = dataclasses.field(default_factory=CapabilityStateValues, repr=False)
    """The run's `CapabilityState` values, shared by reference with every `RunContext`.

    See `RunContext._run_state`.
    """

    capability_resolutions: Mapping[int, tuple[AbstractCapability[Any], AbstractCapability[Any]]] = dataclasses.field(
        default_factory=lambda: {}, repr=False
    )
    """What binding and `for_run` replaced each configured capability with, for the agent run span."""

    output_submissions: dict[str, _output.OutputSubmission] = dataclasses.field(
        default_factory=dict[str, _output.OutputSubmission], repr=False
    )
    """`RunContext.submit_output` calls this step, keyed by the submitting tool call's ID.

    Runtime-only: filled while a step's tool calls run and read by the step's tool call processor,
    which makes an accepted submission that call's output (see `_tool_execution.py`)."""
    run_submission: _output.OutputSubmission | None = dataclasses.field(default=None, repr=False)
    """The `RunContext.submit_output` call made outside a tool call, such as from a capability hook.

    Runtime-only: the run ends with it once accepted, before the next model request is sent or as the
    first output of the response being handled (see `ModelRequestNode` and `CallToolsNode`)."""
    final_result_reached: bool = dataclasses.field(default=False, repr=False)
    """Whether the run has its final result, after which `RunContext.submit_output` is refused."""
    compaction_only: bool = dataclasses.field(default=False, repr=False)
    """Whether the run is one of [`compact_history`][pydantic_ai.agent.AbstractAgent.compact_history]'s, which ends
    after its first request step's compaction instead of sending that request."""
    added_compaction_request: _messages.ModelRequest | None = dataclasses.field(default=None, repr=False)
    """The request a `compact_history` run added after the history's last response to compact it with, which the run
    removes when it ends, with whatever it holds, like the statement of an appending dynamic system prompt that
    changed: the next run on the history states it again."""
    prepared_output_tool_defs: list[ToolDefinition] | None = dataclasses.field(default=None, repr=False)
    """The output tools as this step's `prepare_output_tools` hooks left them, recorded once they're prepared.

    Runtime-only: read by `RunContext.output_tools`, so a wrapper toolset building its tools after them
    (like Code Mode's catalog) and the step's tools see what this step accepts. `None` before any step."""

    model_id: str | None = None
    """The model-id string `model` was resolved from, if the run's model came from a string.

    Stamped onto `ModelRequestContext.model_id` so durable-execution capabilities can
    round-trip the original selection token across the activity/step/task boundary.
    """

    failed_tool_nodes: WeakValueDictionary[int, CallToolsNode[DepsT, OutputDataT]] = dataclasses.field(
        default_factory=WeakValueDictionary[int, 'CallToolsNode[DepsT, OutputDataT]'], init=False, repr=False
    )
    """Runtime-only replay nodes, held weakly so recovery does not extend their lifetime."""

    def release_tool_error_caches(self) -> None:
        """Break cached-error traceback cycles after run recovery and resource teardown finish."""
        for node in self.failed_tool_nodes.values():
            node._stream_error = None  # pyright: ignore[reportPrivateUsage]
        self.failed_tool_nodes.clear()


class AgentNode(BaseNode[GraphAgentState, GraphAgentDeps[DepsT, Any], result.FinalResult[NodeRunEndT]]):
    """The base class for all agent nodes.

    Using subclass of `BaseNode` for all nodes reduces the amount of boilerplate of generics everywhere
    """


def is_agent_node(
    node: BaseNode[GraphAgentState, GraphAgentDeps[T, Any], result.FinalResult[S]] | End[result.FinalResult[S]],
) -> TypeGuard[AgentNode[T, S]]:
    """Check if the provided node is an instance of `AgentNode`.

    Usage:

        if is_agent_node(node):
            # `node` is an AgentNode
            ...

    This method preserves the generic parameters on the narrowed type, unlike `isinstance(node, AgentNode)`.
    """
    return isinstance(node, AgentNode)


async def drain_node_event_stream(
    node: AgentNode[T, S],
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[T, S]],
) -> None:
    """Run the node's event stream to completion, so capabilities wrapping it see its events.

    `ModelRequestNode` and `CallToolsNode` are the nodes that emit events; the rest never do.
    Both record that their stream was opened, so a caller that streamed the node itself under
    [`agent.iter()`][pydantic_ai.agent.Agent.iter] doesn't get it streamed a second time when
    the run is then advanced.
    """
    if isinstance(node, ModelRequestNode):
        if node._did_stream:  # pyright: ignore[reportPrivateUsage]
            return
        async with node.stream(ctx) as model_stream:
            async for _event in model_stream:
                pass
    elif isinstance(node, CallToolsNode):
        if node._wrapped_events_iterator is not None:  # pyright: ignore[reportPrivateUsage]
            return
        async with node.stream(ctx) as tool_stream:
            async for _event in tool_stream:
                pass


def _ensure_model_supports_streaming(model: models.Model) -> None:
    if type(model).request_stream is models.Model.request_stream:
        raise exceptions.UserError(
            f'{type(model).__name__} does not support streamed requests. This step needs to stream '
            'either because the run itself is streamed (`agent.run_stream()`, `agent.run_stream_events()`), '
            'or because a capability registers a `wrap_run_event_stream` hook and so needs events to observe. '
            'Implement `request_stream()` on the model, or use a non-streamed run without such a capability.'
        )


@dataclasses.dataclass
class UserPromptNode(AgentNode[DepsT, NodeRunEndT]):
    """The node that handles the user prompt and instructions."""

    user_prompt: str | Sequence[_messages.UserContent] | None

    _: dataclasses.KW_ONLY

    deferred_tool_results: DeferredToolResults | None = None

    instructions: str | None = None
    instructions_functions: list[_system_prompt.SystemPromptRunner[DepsT]] = dataclasses.field(
        default_factory=list[_system_prompt.SystemPromptRunner[DepsT]]
    )

    system_prompts: tuple[str, ...] = dataclasses.field(default_factory=tuple)
    system_prompt_functions: list[_system_prompt.SystemPromptRunner[DepsT]] = dataclasses.field(
        default_factory=list[_system_prompt.SystemPromptRunner[DepsT]]
    )
    system_prompt_dynamic_functions: dict[str, _system_prompt.SystemPromptRunner[DepsT]] = dataclasses.field(
        default_factory=dict[str, _system_prompt.SystemPromptRunner[DepsT]]
    )

    async def run(
        self, ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]]
    ) -> ModelRequestNode[DepsT, NodeRunEndT] | CallToolsNode[DepsT, NodeRunEndT]:
        try:
            ctx_messages = get_captured_run_messages()
        except LookupError:
            messages: list[_messages.ModelMessage] = []
        else:
            if ctx_messages.used:
                messages = []
            else:
                messages = ctx_messages.messages
                ctx_messages.used = True

        given = ctx.state.message_history
        cleaned, answered_at_pause = self._history_to_run(given)
        ctx.state.conversation_merged_tail = _merged_stored_tail(given, cleaned, ctx.state.conversation_unsaved)
        # Replace the `capture_run_messages` list with the message history
        messages[:] = cleaned
        # Use the `capture_run_messages` list as the message history so that new messages are added to it
        ctx.state.message_history = messages
        ctx.deps.new_message_index = len(messages)

        if self.deferred_tool_results is not None:
            return await self._handle_deferred_tool_results(self.deferred_tool_results, messages, ctx)

        messages[:] = _repair_interrupted_tail(messages, has_new_prompt=self.user_prompt is not None)
        _check_compactable(ctx, messages, answered_at_pause)

        match messages[-1] if messages else None:
            case _messages.ModelRequest() if answered_at_pause is not None:
                # The history ends on what a run that paused for deferred tool calls wrote after its response.
                # Run the response's unanswered calls again, as a history ending on the response would, so
                # deferred ones pause the run again.
                index = last_response_index(messages)
                assert index is not None  # `_answered_at_pause` found it.
                await _record_changes_before_resumed_calls(ctx)
                response, _ = await self._adopt_resumed_response(ctx, messages, index)
                return CallToolsNode[DepsT, NodeRunEndT](response, _answered_calls=answered_at_pause)
            case _messages.ModelRequest() as request if self.user_prompt is None:
                return await self._trailing_request_node(ctx, messages, request)
            case _messages.ModelResponse() as response:
                return await self._continue_from_response(ctx, messages, response)
            case _:
                return await self._new_request_node(ctx, messages, build_run_context(ctx))

    async def _trailing_request_node(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        messages: list[_messages.ModelMessage],
        request: _messages.ModelRequest,
    ) -> ModelRequestNode[DepsT, NodeRunEndT]:
        """Send the history's trailing request, given no new prompt, as this run's first request."""
        # Drop last message from history and reuse its parts
        messages.pop()
        next_message = _resumed_request(request)
        if (prompt := _request_prompt(request)) is not None:
            ctx.deps.prompt = prompt
        run_context = build_run_context(ctx)

        # Re-evaluated together, so an appended change is compared against the latest value in either.
        reevaluated: list[_messages.ModelMessage] = [*messages, next_message]
        appended_system_prompts = await self._reevaluate_dynamic_prompts(reevaluated, run_context)
        messages[:] = reevaluated[:-1]
        next_message = cast(_messages.ModelRequest, reevaluated[-1])
        if appended_system_prompts:
            next_message = _with_system_prompt_statements(next_message, appended_system_prompts)
        return ModelRequestNode[DepsT, NodeRunEndT](request=next_message, is_resuming_without_prompt=True)

    async def _continue_from_response(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        messages: list[_messages.ModelMessage],
        response: _messages.ModelResponse,
    ) -> ModelRequestNode[DepsT, NodeRunEndT] | CallToolsNode[DepsT, NodeRunEndT]:
        """Continue a history that ends in a response: resume it, run its tool calls, or send a request after it."""
        if self.user_prompt is not None:
            if response.state == 'suspended':
                # A new prompt on top of a suspended turn would abandon it, leaking the provider's
                # server-side job (e.g. an OpenAI background run). Resume it first (run with this
                # history and no new prompt) before starting a new turn.
                raise exceptions.UserError(
                    'Cannot provide a new user prompt when the message history ends in a suspended response. '
                    'Resume it by running the agent with this message history and no new prompt.'
                )
            if response.tool_calls:
                # An interrupted response's calls were already closed out by `_repair_interrupted_tail`.
                raise _new_prompt_on_unprocessed_calls_error()
            return await self._new_request_node(ctx, messages, build_run_context(ctx))
        if response.state == 'suspended':
            # The history ends in a turn a provider paused mid-flight (Anthropic
            # `pause_turn`, OpenAI background mode) and persisted. Resume it in
            # `ModelRequestNode`, which re-issues the suspended turn and stitches the
            # continuation into a single response with hooks firing once around the chain.
            # `request` is an empty placeholder to satisfy `ModelRequestNode`'s dataclass:
            # it is intentionally NOT appended to history (the suspended response is the real
            # tail that gets echoed back), and nothing is sent for it. `_resume_suspended`
            # drives `_prepare_resume_request` instead of the normal `_prepare_request` path.
            return ModelRequestNode[DepsT, NodeRunEndT](
                request=_messages.ModelRequest(parts=[]), _resume_suspended=response
            )
        index = len(messages) - 1
        if response.tool_calls:
            await _record_changes_before_resumed_calls(ctx)
        response, run_context = await self._adopt_resumed_response(ctx, messages, index)
        if _after_model_request_skipped(response):
            # The run stopped before the response reached `after_model_request` (see
            # `_AFTER_MODEL_REQUEST_SKIPPED_KEY`), so the hooks never passed a verdict on it. `_repair_interrupted_tail`
            # already closed out the tool calls of one that made any, so this one is text: keep it for its history and
            # billing only, and send a request after it instead of taking it as output unchecked.
            return await self._new_request_node(ctx, messages, run_context)
        if response.tool_calls:
            # Pending tool calls must be processed before any new ModelRequest, regardless
            # of instructions.  Instructions will be applied by ModelRequestNode.run() on
            # the subsequent request after tool results are collected.
            return CallToolsNode[DepsT, NodeRunEndT](response)
        if not await _continues_with_a_request(ctx, run_context):
            # No pending tool calls and no instructions — nothing new to send to the model.
            return CallToolsNode[DepsT, NodeRunEndT](response)
        return await self._new_request_node(ctx, messages, run_context)

    async def _new_request_node(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        messages: list[_messages.ModelMessage],
        run_context: RunContext[DepsT],
    ) -> ModelRequestNode[DepsT, NodeRunEndT]:
        """Add this run's first request to the history: the system prompts it needs and the user prompt."""
        reevaluated: list[_messages.ModelMessage] = [*messages]
        appended_system_prompts = await self._reevaluate_dynamic_prompts(reevaluated, run_context)
        messages[:] = reevaluated
        parts: list[_messages.ModelRequestPart] = [*appended_system_prompts]
        if not messages:
            parts.extend(await self._sys_parts(run_context))

        if self.user_prompt is not None:
            parts.append(_messages.UserPromptPart(self.user_prompt))

        return ModelRequestNode[DepsT, NodeRunEndT](
            request=_added_request(ctx, parts), is_resuming_without_prompt=False
        )

    def _history_to_run(
        self, stored: list[_messages.ModelMessage]
    ) -> tuple[list[_messages.ModelMessage], tuple[_ToolCallKey, ...] | None]:
        """The cleaned history to run on, and the calls answered at the deferred pause it ends on, if it ends on one.

        A run given `deferred_tool_results` answers the pause instead, so it gets `None`. A new prompt raises:
        answering it would record a response after the paused calls, so their results could never be given. It
        raises before anything is recorded, as for a history that ends on the paused response.
        """
        resends_tail = self.deferred_tool_results is None and self.user_prompt is None
        messages = _history_to_start(stored, resends_tail=resends_tail)
        if self.deferred_tool_results is not None:
            return messages, None
        answered = _answered_at_pause(messages)
        if answered is not None and self.user_prompt is not None:
            raise _new_prompt_on_unprocessed_calls_error()
        return messages, answered

    async def _adopt_resumed_response(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        messages: list[_messages.ModelMessage],
        index: int,
    ) -> tuple[_messages.ModelResponse, RunContext[DepsT]]:
        """Prepare to process the history's response at `index` again, and return it with the step's run context."""
        response = messages[index]
        assert isinstance(response, _messages.ModelResponse)
        # The response may later be stamped with the run's workspace ref; don't mutate the caller's copy.
        if ctx.deps.workspace.attached or ctx.deps.workspace_ref is not None:
            response = replace(response)
            messages[index] = response
            ctx.deps.adopted_response = response
        # Align with the upcoming request step so we don't resolve dynamic toolsets twice.
        run_context = replace(
            build_run_context(ctx),
            run_step=ctx.state.run_step + 1,
            retry=ctx.state.output_retries_used,
            max_retries=ctx.deps.tool_manager.default_max_retries,
        )
        await refresh_per_step_capabilities(run_context)
        ctx.deps.tool_manager = await ctx.deps.tool_manager.for_run_step(run_context)
        return response, run_context

    async def _handle_deferred_tool_results(
        self,
        deferred_tool_results: DeferredToolResults,
        messages: list[_messages.ModelMessage],
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
    ) -> CallToolsNode[DepsT, NodeRunEndT]:
        if not messages:
            raise exceptions.UserError('Tool call results were provided, but the message history is empty.')

        response_index = last_response_index(messages)
        if response_index is None:
            raise exceptions.UserError(
                'Tool call results were provided, but the message history does not contain a `ModelResponse`.'
            )
        last_model_response = messages[response_index]
        assert isinstance(last_model_response, _messages.ModelResponse)
        if not last_model_response.tool_calls:
            raise exceptions.UserError(
                'Tool call results were provided, but the message history does not contain any unprocessed tool calls.'
            )

        _check_results_can_answer(last_model_response)

        last_model_response = replace(last_model_response)
        messages[response_index] = last_model_response

        tool_call_results: dict[str, DeferredToolResult | Literal['skip']] = {}
        tool_call_results.update(deferred_tool_results.to_tool_call_results())
        # A resumed pause can leave several requests after the response, such as ones with different instructions.
        for request in reversed(messages[response_index + 1 :]):
            for part in request.parts:
                if not _is_tool_result_part(part):
                    continue
                if part.tool_call_id in tool_call_results:
                    raise exceptions.UserError(
                        f'Tool call {part.tool_call_id!r} was already executed and its result cannot be overridden.'
                    )
                tool_call_results[part.tool_call_id] = 'skip'

        await _record_changes_before_resumed_calls(ctx)

        # Skip ModelRequestNode and go directly to CallToolsNode
        return CallToolsNode[DepsT, NodeRunEndT](
            last_model_response,
            tool_call_results=tool_call_results,
            tool_call_metadata=deferred_tool_results.metadata or None,
            tool_call_answered_by=deferred_tool_results.answered_by or None,
            user_prompt=self.user_prompt,
        )

    async def _reevaluate_dynamic_prompts(
        self, messages: list[_messages.ModelMessage], run_context: RunContext[DepsT]
    ) -> list[_messages.SystemPromptPart]:
        """Reevaluate any `SystemPromptPart` with dynamic_ref in the provided messages by running the associated runner function."""
        return await _system_prompt.reevaluate_dynamic_system_prompts(
            messages, self.system_prompt_dynamic_functions, run_context
        )

    async def _sys_parts(self, run_context: RunContext[DepsT]) -> list[_messages.SystemPromptPart]:
        """Build the initial system-prompt messages for the conversation."""
        return await _system_prompt.resolve_system_prompts(
            self.system_prompts, self.system_prompt_functions, run_context
        )

    __repr__ = dataclasses_no_defaults_repr


def _check_results_can_answer(response: _messages.ModelResponse) -> None:
    """Raise if `deferred_tool_results` are given to resume from a response `after_model_request` never saw.

    The run stopped before it returned `DeferredToolRequests` for that response, so there is nothing to answer. Any
    results raise, even empty ones or ones for other calls: resuming with them would act on the response unchecked.
    """
    if _after_model_request_skipped(response):
        raise exceptions.UserError(
            'Tool call results were provided for a response that was cut off before its checks ran, so its '
            'tool calls cannot be approved or answered. Resume without `deferred_tool_results`, or with a '
            'new prompt, instead.'
        )


def _with_system_prompt_statements(
    request: _messages.ModelRequest, statements: list[_messages.SystemPromptPart]
) -> _messages.ModelRequest:
    """Add the changed statements of appending dynamic system prompts to a request that's about to be sent.

    Each one goes right after its prompt's latest statement when that is in this request, which no model has
    answered yet, so the new value still comes after the one it replaces. The others open the request.
    """
    parts = list(request.parts)
    opening: list[_messages.ModelRequestPart] = []
    for statement in statements:
        latest = next(
            (
                index
                for index in range(len(parts) - 1, -1, -1)
                if isinstance(part := parts[index], _messages.SystemPromptPart)
                and part.dynamic_ref == statement.dynamic_ref
            ),
            None,
        )
        if latest is None:
            opening.append(statement)
        else:
            parts.insert(latest + 1, statement)
    return replace(request, parts=[*opening, *parts])


async def _continues_with_a_request(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]], run_context: RunContext[DepsT]
) -> bool:
    """Whether a run given a history that ends with a response without tool calls, and no prompt, makes a request.

    It does when there are instructions to send, and in a `compact_history` run, to compact the history with.
    """
    return ctx.deps.compaction_only or bool(await _get_instructions(ctx, run_context))


def _added_request(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[Any, Any]], parts: list[_messages.ModelRequestPart]
) -> _messages.ModelRequest:
    """The request a run adds after the history it was given, recorded when the run is a `compact_history` one's."""
    request = _messages.ModelRequest(parts=parts)
    if ctx.deps.compaction_only:
        ctx.deps.added_compaction_request = request
    return request


def _check_compactable(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[Any, Any]],
    messages: Sequence[_messages.ModelMessage],
    answered_at_pause: tuple[_ToolCallKey, ...] | None,
) -> None:
    """In a `compact_history` run, refuse a history it can't compact without continuing it first."""
    if not ctx.deps.compaction_only:
        return
    if not messages:
        raise exceptions.UserError('There is no message history to compact.')
    last_message = messages[-1]
    if answered_at_pause is not None or (isinstance(last_message, _messages.ModelResponse) and last_message.tool_calls):
        raise exceptions.UserError(
            'Cannot compact a message history that ends with unprocessed tool calls. Run the agent with it to '
            'execute them, pass `deferred_tool_results` if they were deferred, or call '
            '`pydantic_ai.messages.repair_messages()` on the history first to close them out.'
        )
    if isinstance(last_message, _messages.ModelResponse) and last_message.state == 'suspended':
        raise exceptions.UserError(
            'Cannot compact a message history that ends in a suspended response. Resume it first by running the '
            'agent with this message history and no new prompt.'
        )


def _repair_interrupted_tail(
    messages: list[_messages.ModelMessage], *, has_new_prompt: bool
) -> list[_messages.ModelMessage]:
    """Close out the tool calls that an interrupted end of the history leaves unanswered for good.

    A trailing request interrupted during tool execution means the last response's still-unanswered
    calls will never be executed. A response that was itself cut off (e.g. a cancelled stream), or that
    the run stopped before acting on (e.g. one that crossed a token or cost usage limit), and is followed
    by a new prompt won't have its calls executed either. Nor will a response the run stopped before
    `after_model_request` saw, new prompt or not: the hooks never passed a verdict on it. All of these get
    synthesized returns. A 'complete' trailing request (e.g. from a run that ended in `DeferredToolRequests`)
    is left alone: its response's open calls may still receive `deferred_tool_results`.
    """
    if not messages:
        return messages
    last_message = messages[-1]
    if (isinstance(last_message, _messages.ModelRequest) and last_message.state == 'interrupted') or (
        isinstance(last_message, _messages.ModelResponse)
        and last_message.tool_calls
        and ((has_new_prompt and last_message.state == 'interrupted') or _after_model_request_skipped(last_message))
    ):
        return _repair_dangling_tool_calls(messages, repair_last_response=True)
    return messages


_ToolCallKey: TypeAlias = tuple[str, str]
"""A tool call's tool name and ID, which together tell apart calls a model gave the same ID."""


def _new_prompt_on_unprocessed_calls_error() -> exceptions.UserError:
    return exceptions.UserError(
        'Cannot provide a new user prompt when the message history contains unprocessed tool calls. '
        'Run the agent with this message history and no new prompt to execute the calls, pass '
        '`deferred_tool_results` if they were deferred, or call '
        '`pydantic_ai.messages.repair_messages()` on the history first to close them out.'
    )


def _answered_at_pause(history: Sequence[_messages.ModelMessage]) -> tuple[_ToolCallKey, ...] | None:
    """The calls answered after the last response, when the history ends at a pause for deferred tool calls.

    That's when every request after the last response is one a run wrote when it paused, as its reserved
    metadata records (see `_DEFERRED_PAUSE_KEY` in `messages.py`), and some call of the response is still
    unanswered. Those requests hold the results of the step's other calls and content queued at the pause, by
    that run or by a later one that paused again. Returns `None` for any other history: a new message, or a
    request whose model call failed, continues the run.
    """
    index = last_response_index(history)
    if index is None or index == len(history) - 1:
        return None
    response = history[index]
    assert isinstance(response, _messages.ModelResponse)
    requests = [message for message in history[index + 1 :] if isinstance(message, _messages.ModelRequest)]
    # A response whose stream ended before the provider's terminal event is `'incomplete'`, yet the run still ran its
    # calls and paused on it.
    if response.state not in ('complete', 'incomplete') or not all(
        _is_deferred_pause_record(request) for request in requests
    ):
        return None
    call_ids = {call.tool_call_id for call in response.tool_calls}
    answered = [
        (part.tool_name or '', part.tool_call_id)
        for request in requests
        for part in request.parts
        if _is_tool_result_part(part) and part.tool_call_id in call_ids
    ]
    calls = Counter((call.tool_name, call.tool_call_id) for call in response.tool_calls)
    if not calls - Counter(answered):
        return None
    # A result can't tell apart calls with the same tool and ID, which `'graceful'` runs in separate batches.
    # Fail closed, as resuming with `deferred_tool_results` does, rather than run the wrong one again.
    if repeated := [tool_call_id for (_, tool_call_id), count in calls.items() if count > 1]:
        raise exceptions.UserError(
            f'Cannot resume the deferred pause because its model response repeats tool call IDs {repeated}; '
            'call `repair_messages()` on the message history to abandon the waiting calls.'
        )
    return tuple(answered)


def mark_deferred_pause(request: _messages.ModelRequest) -> None:
    """Record that `request` was written at a pause for deferred tool calls. See `_DEFERRED_PAUSE_KEY`."""
    metadata = request.metadata or {}
    namespace = metadata.get(_PYDANTIC_AI_METADATA_KEY)
    request.metadata = {
        **metadata,
        _PYDANTIC_AI_METADATA_KEY: {**(namespace if is_str_dict(namespace) else {}), _DEFERRED_PAUSE_KEY: True},
    }


def final_tool_results_request(
    parts: list[_messages.ModelRequestPart], state: GraphAgentState, output: Any
) -> _messages.ModelRequest:
    """The request recording the results of the calls a step ran before the run ended with `output`.

    When the run ends with `DeferredToolRequests`, the step's other calls are answered and the rest wait, so the
    request is marked as the pause: resuming the history then runs only the waiting calls.
    """
    request = _messages.ModelRequest(
        parts=parts, run_id=state.run_id, conversation_id=state.conversation_id, timestamp=now_utc()
    )
    if isinstance(output, DeferredToolRequests):
        mark_deferred_pause(request)
    return request


def _history_to_start(stored: list[_messages.ModelMessage], *, resends_tail: bool) -> list[_messages.ModelMessage]:
    """The cleaned history a run starts on; when it `resends_tail`, a merged trailing request keeps its run's id.

    A run resumed without a prompt or tool results sends the trailing request again, and fills in its own `run_id` if
    the request has none. The cleanup leaves it unset when it merges several requests, so the reveals in them would
    count as this run's rather than those of the earlier run that recorded them (#20061). Only that request keeps the
    id: the rest is cleaned as before. A trail whose requests don't all carry the same id keeps none.
    """
    messages = _clean_message_history(stored, keep_client_loads_apart=True)
    tail = messages[-1] if messages else None
    if resends_tail and isinstance(tail, _messages.ModelRequest) and tail.run_id is None:
        trailing = itertools.takewhile(lambda message: isinstance(message, _messages.ModelRequest), reversed(stored))
        run_ids = {message.run_id for message in trailing}
        if len(run_ids) == 1 and (run_id := run_ids.pop()) is not None:
            messages[-1] = replace(tail, run_id=run_id)
    return messages


def _resumed_request(request: _messages.ModelRequest) -> _messages.ModelRequest:
    """The request a run resuming from `request` without a new prompt sends, before its instructions are added."""
    return _messages.ModelRequest(
        parts=request.parts,
        run_id=request.run_id,
        conversation_id=request.conversation_id,
        metadata=request.metadata,
    )


def _request_prompt(request: _messages.ModelRequest) -> str | Sequence[_messages.UserContent] | None:
    """The user prompt a request carries, as a run resuming from it without a new prompt reports it."""
    user_prompt_parts = [part for part in request.parts if isinstance(part, _messages.UserPromptPart)]
    if not user_prompt_parts:
        return None
    if len(user_prompt_parts) == 1:
        return user_prompt_parts[0].content
    combined_content: list[_messages.UserContent] = []
    for part in user_prompt_parts:
        if isinstance(part.content, str):
            combined_content.append(part.content)
        else:
            combined_content.extend(part.content)
    return combined_content


def first_step_selection_messages(
    message_history: Sequence[_messages.ModelMessage] | None,
    user_prompt: str | Sequence[_messages.UserContent] | None,
    *,
    has_deferred_tool_results: bool = False,
) -> tuple[list[_messages.ModelMessage], str | Sequence[_messages.UserContent] | None]:
    """The `messages` and `prompt` a run's first-step `ModelSelectionContext` gets.

    The model is selected before `UserPromptNode` builds the first request, because building it
    needs the selected model. This previews what `RunContext.messages` and `RunContext.prompt` will
    hold when that request is sent, minus what depends on the model: the request's system prompt
    parts on a fresh run and its instructions. It shares `UserPromptNode`'s history cleanup and
    prompt extraction so the two can't drift.
    """
    resends_tail = not has_deferred_tool_results and user_prompt is None
    messages = _history_to_start(list(message_history or []), resends_tail=resends_tail)
    if has_deferred_tool_results:
        # The first request holds the results of tools that run with the selected model.
        return messages, user_prompt
    messages = _repair_interrupted_tail(messages, has_new_prompt=user_prompt is not None)
    if user_prompt is not None:
        return [*messages, _messages.ModelRequest(parts=[_messages.UserPromptPart(user_prompt)])], user_prompt
    last_message = messages[-1] if messages else None
    if isinstance(last_message, _messages.ModelRequest):
        # Resuming without a new prompt: the trailing request is the one being sent.
        return [*messages[:-1], _resumed_request(last_message)], _request_prompt(last_message)
    if isinstance(last_message, _messages.ModelResponse) and (
        last_message.tool_calls or last_message.state == 'suspended'
    ):
        # The step's request holds the results of tools that run with the selected model, or there is
        # none: a suspended response is resumed rather than answered.
        return messages, None
    # Without a new prompt, the request carries only what the selected model adds to it.
    return [*messages, _messages.ModelRequest(parts=[])], None


async def _get_instructions(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
    run_context: RunContext[DepsT],
) -> list[_messages.InstructionPart] | None:
    """Combine base instructions (from agent/capabilities) with toolset instructions.

    Toolset instructions are fetched from the current tool manager's toolset,
    which reflects any changes from for_run_step.
    """
    parts: list[_messages.InstructionPart] = []

    base, _ = await ctx.deps.get_instructions(run_context)
    if base:
        parts.extend(base)

    parts.extend(await collect_toolset_instructions(ctx.deps.tool_manager.toolset, run_context))

    return parts or None


async def _get_loaded_instructions(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
    run_context: RunContext[DepsT],
    capability_ids: Iterable[str],
) -> dict[str, list[_messages.InstructionPart]]:
    """Resolve the instructions of the deferred capabilities in `capability_ids`, the ones the model has loaded.

    They reach the model through history, stated after the `load_capability` return, rather than in the
    prefix: they go into `instruction_parts` so `before_model_request` hooks see them, marked `'via_history'`
    in `instruction_visibility`, and `update_loaded_instruction_history` records their changes.
    """
    resolved: dict[str, list[_messages.InstructionPart]] = {}
    for capability_id in capability_ids:
        capability = run_context.capabilities.get(capability_id)
        if capability is not None and capability.defer_loading is True:
            resolved[capability_id] = await resolve_loaded_capability_instructions(
                capability_id, ctx.deps.tool_manager.toolset, run_context
            )
    return resolved


async def _replay_lowered_instruction_sources(
    root: AbstractCapability[DepsT], run_context: RunContext[DepsT]
) -> list[_LoweredInstructionSource[DepsT]]:
    """The lowered instruction sources of `root`, without the ones its wrappers relay if the run was recorded before."""
    sources = root._lowered_instruction_sources()  # pyright: ignore[reportPrivateUsage]
    unrelayed = root._lowered_instruction_sources(wrappers_relay=False)  # pyright: ignore[reportPrivateUsage]
    if [(id(s.capability), s.own) for s in unrelayed] == [(id(s.capability), s.own) for s in sources]:
        return sources
    # Resolving the blocks a wrapper relays runs their toolsets' `get_instructions`, in durable units on some
    # engines, which a run recorded before the wrapper relayed them doesn't have.
    from .durable_exec._patches import WRAPPER_RELAYS_LOWERED_INSTRUCTIONS_PATCH, replay_patched

    if await replay_patched(run_context, WRAPPER_RELAYS_LOWERED_INSTRUCTIONS_PATCH):
        return sources
    return unrelayed


async def _get_lowered_instructions(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
    run_context: RunContext[DepsT],
    loaded: Collection[str],
    only: Collection[str] | None = None,
) -> tuple[
    dict[str, list[_messages.InstructionPart]],
    dict[str, _messages.Authority],
    dict[str | None, set[str]],
    dict[str, _messages.Authority],
]:
    """Resolve the instructions of the capabilities below operator authority, each as one block, by the block's id.

    They reach the model through history, as framed data at their authority, rather than in the prefix: like a loaded
    capability's, they go into `instruction_parts` marked `'via_history'`, and `update_lowered_instruction_history`
    records their changes. Also returns each block's authority: the lowest of the capabilities stating it, the
    deferred groups that hold back some of them, by id, with the blocks they hold, and the authority of the gate
    catalog each loaded deferred capability below operator authority carries in its own block, by capability id. A
    source in a deferred group is left out unless the group is among the `loaded` capabilities. With `only`, just those
    blocks are resolved, but the authorities and groups are still returned for all of them.
    """
    sources = await _replay_lowered_instruction_sources(ctx.deps.root_capability, run_context)
    parts: dict[str, list[_messages.InstructionPart]] = {}
    authorities: dict[str, _messages.Authority] = {}
    loaded_catalog_authorities: dict[str, _messages.Authority] = {}
    resolved: list[AbstractCapability[DepsT]] = []
    gate_ids: dict[str | None, set[str]] = {}
    for source in sources:
        capability = source.capability
        if source.gate is not None:
            # By `id` or identity, as `load_capability` resolves a registered capability.
            gate_id = next(
                (
                    capability_id
                    for capability_id, registered in run_context.capabilities.items()
                    if registered is source.gate or capability_id == source.gate.id
                ),
                None,
            )
            gate_ids.setdefault(gate_id, set()).add(lowered_block_id(capability))
            if gate_id not in loaded:
                continue  # Held back until the deferred group it belongs to is loaded.
        resolved.append(capability)
        block_id = lowered_block_id(capability)
        if only is None or block_id in only:
            parts.setdefault(block_id, []).extend(
                await resolve_capability_block_instructions(
                    capability, block_id, ctx.deps.tool_manager.toolset, run_context, own=source.own
                )
            )
        authority = capability._effective_authority  # pyright: ignore[reportPrivateUsage]
        authorities[block_id] = _messages._lower_authority(authorities.get(block_id, authority), authority)  # pyright: ignore[reportPrivateUsage]
    await _add_gate_catalogs(ctx, run_context, parts, authorities, loaded_catalog_authorities, resolved, only)
    await _add_lowered_catalog_entries(run_context, parts, authorities, only)
    return parts, authorities, gate_ids, loaded_catalog_authorities


async def _add_gate_catalogs(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
    run_context: RunContext[DepsT],
    parts: dict[str, list[_messages.InstructionPart]],
    authorities: dict[str, _messages.Authority],
    loaded_authorities: dict[str, _messages.Authority],
    resolved: Sequence[AbstractCapability[DepsT]],
    only: Collection[str] | None,
) -> None:
    """State the catalog of each tool gate, below `'operator'`, as a block at its definitions' authority.

    A gate whose capability states its instructions as a block already has its catalog in it (see
    `resolve_capability_block_instructions`; `resolved` are those capabilities), so only the block's authority is
    lowered to the definitions'. Any other gate's catalog goes in a block of its own: its capability's, when the
    capability isn't lowered and isn't deferred (capabilities sharing a block each add theirs), or one named for the
    gate's toolset or operator-authority deferred capability. A lowered deferred capability's is delivered when it
    loads, in its loaded block, whose authority in `loaded_authorities` is lowered to the definitions'. With `only`, as
    for `_get_lowered_instructions`, just those blocks get their catalog.
    """
    for group, catalog, authority in await gate_catalogs(ctx.deps.tool_manager.toolset, run_context):
        owner = group.owner
        if (
            owner is not None and owner.defer_loading is True and owner._effective_authority != 'operator'  # pyright: ignore[reportPrivateUsage]
        ):
            # Its own block is delivered when it loads, below `'operator'`, and carries its catalog, so the block is
            # stated no higher than the catalog's definitions.
            loaded_authorities[group.namespace] = _messages._lower_authority(  # pyright: ignore[reportPrivateUsage]
                loaded_authorities.get(group.namespace, authority), authority
            )
            continue
        # A deferred capability's own block key is its loaded block's, so its catalog is named for the gate instead.
        if owner is not None and owner.defer_loading is not True:
            block_id = lowered_block_id(owner)
        else:
            block_id = f':toolset.{group.namespace}'
        if not any(owner is capability for capability in resolved) and (only is None or block_id in only):
            parts.setdefault(block_id, []).append(
                replace(
                    catalog,
                    id=_messages.InstructionId(_messages.CapabilityInstructionSource(block_id), name=catalog.name),
                )
            )
        authorities[block_id] = _messages._lower_authority(authorities.get(block_id, authority), authority)  # pyright: ignore[reportPrivateUsage]


async def _get_state(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]], run_context: RunContext[DepsT]
) -> tuple[list[StateStatement], set[str]]:
    """The state the capabilities state this request, and the ids of the capabilities whose keys it states in full.

    A capability states its state with [`get_state`][pydantic_ai.capabilities.AbstractCapability.get_state], at its
    authority; one that defers loading, or is in a deferred group, isn't asked until it's loaded (`_collect_state`).
    `record_state` records what changed before the hooks, naming each capability as `lowered_block_id` does, so a later
    run knows whose a key was. The ids are those of the capabilities asked, and of every capability in a deferred tree
    that isn't loaded, which states nothing: `record_state` withdraws a key of theirs this request doesn't state.
    """
    statements: dict[StateKey, StateStatement] = {}
    producers = _unloaded_capability_ids(ctx.deps.root_capability, run_context)
    for source in await ctx.deps.root_capability._collect_state(run_context):  # pyright: ignore[reportPrivateUsage]
        capability = source.capability
        # Stable across runs, unlike the key a run registers a capability with: the records name their producer.
        capability_id = lowered_block_id(capability)
        producers.add(capability_id)
        for statement in capability_statements(
            source.state,
            authority=source.authority,
            capability_id=capability_id,
            on_change=source.on_change or capability._state_on_change,  # pyright: ignore[reportPrivateUsage]
        ):
            statements[statement.state_key] = statement
    return list(statements.values()), producers


def _unloaded_capability_ids(root: AbstractCapability[Any], run_context: RunContext[DepsT]) -> set[str]:
    """The `lowered_block_id` of every capability in a tree that defers loading and isn't loaded this request.

    The trees `_collect_state` skips, walked the same way: a container's own children, kept when flattening drops it,
    so a deferred group's members are its.
    """
    unloaded: set[str] = set()
    pending: list[tuple[AbstractCapability[Any], bool]] = [(root, False)]
    while pending:
        capability, skipped = pending.pop()
        skipped = skipped or not capability._states_now(run_context)  # pyright: ignore[reportPrivateUsage]
        if skipped:
            unloaded.add(lowered_block_id(capability))
        if isinstance(capability, CombinedCapability):
            sources = capability._instruction_sources  # pyright: ignore[reportPrivateUsage]
            pending.extend((source, skipped) for source in sources)
        elif isinstance(capability, WrapperCapability):
            pending.append((capability.wrapped, skipped))
    return unloaded


def _withdraw_unloaded_state(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
    run_context: RunContext[DepsT],
    targets: Sequence[_messages.ModelRequest],
) -> None:
    """Withdraw on `targets` the live keys of the capabilities that aren't loaded now, after a hook unloaded one.

    The step recorded its state before the hooks ran, while the capability was still loaded, so without this its keys
    would stay live on the request whose instructions withdraw it, until the next request's `record_state`. The keys of
    a capability that was unloaded before the step were withdrawn by then, so only the hook's unload has any.
    """
    unloaded = _unloaded_capability_ids(ctx.deps.root_capability, run_context)
    withdraw_state_of(ctx.state.message_history, targets, unloaded)


def _unloads_any(records: Sequence[_enqueue.CapabilityLoadRecord]) -> bool:
    """Whether `records` unload a capability."""
    return any(isinstance(record, _messages.CapabilityLoadDeltaPart) and record.unloaded for record in records)


def _state_owners(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]], run_context: RunContext[DepsT]
) -> set[str]:
    """Every id a statement of a capability this run has can name: `record_state` withdraws the live keys of the rest.

    The `lowered_block_id` of each capability in the tree, deferred or loaded, which `_get_state` names a statement's
    producer by, and the key the run registers each one under, which `ctx.enqueue` stamps on a part.
    """
    owners = set(run_context.capabilities)
    pending: list[AbstractCapability[Any]] = [ctx.deps.root_capability]
    while pending:
        capability = pending.pop()
        owners.add(lowered_block_id(capability))
        if isinstance(capability, CombinedCapability):
            pending.extend(capability.capabilities)
        elif isinstance(capability, WrapperCapability):
            pending.append(capability.wrapped)
    return owners


async def _add_lowered_catalog_entries(
    run_context: RunContext[DepsT],
    parts: dict[str, list[_messages.InstructionPart]],
    authorities: dict[str, _messages.Authority],
    only: Collection[str] | None,
) -> None:
    """State each deferred capability below `'operator'` (its id and description) as a block of data at its authority.

    The catalog in the instruction prefix leaves such a capability out, since its id and description are text a
    lower authority wrote. With `only`, just those blocks are resolved, but the authorities are still added for all.
    """
    if (loader := _deferred_capability_loader(run_context)) is None:
        return
    await loader.catalog(run_context)
    for capability_id, (description, authority) in loader.lowered_entries.items():
        block_id = lowered_catalog_block_id(capability_id)
        authorities[block_id] = authority
        if only is not None and block_id not in only:
            continue  # Not held back by a deferred group, so a hook's edits to it stand.
        parts[block_id] = [
            _messages.InstructionPart(
                content=f'{capability_id}: {description}' if description else capability_id,
                dynamic=True,
                name='description',
                id=_messages.InstructionId(_messages.CapabilityInstructionSource(block_id), name='description'),
            )
        ]


def _split_loaded_instruction_parts(
    params: models.ModelRequestParameters,
    resolved: Sequence[_messages.InstructionPart],
    loaded_capability_ids: Collection[str],
) -> tuple[list[_messages.InstructionPart] | None, list[_messages.InstructionPart]]:
    """Separate the parts delivered through history from the prefix, after the `before_model_request` hooks.

    `resolved` are the loaded capabilities' parts as this request resolved them, before the hooks, and
    `loaded_capability_ids` the capabilities the processed history still loads. A capability whose parts a hook
    left out, as a hook that builds `instruction_parts` from scratch does, is delivered as it resolved; a hook
    withdraws one by emptying its parts instead. A capability history processing unloaded is delivered nowhere,
    and a part marked `'via_history'` that no resolved capability owns stays in the prefix rather than being lost.
    """
    if params.instruction_parts is None:
        # Leaving out every part leaves the loaded capabilities as they resolved, like leaving out some.
        return None, [part for part in resolved if loaded_part_capability_id(part) in loaded_capability_ids]
    resolved_ids = {loaded_part_capability_id(part) for part in resolved}
    prefix: list[_messages.InstructionPart] = []
    loaded: list[_messages.InstructionPart] = []
    for part in params.instruction_parts:
        capability_id = loaded_part_capability_id(part)
        if params.instruction_visibility_of(part) != 'via_history' or capability_id not in resolved_ids:
            prefix.append(part)
        elif capability_id in loaded_capability_ids:
            loaded.append(part)
    kept = {loaded_part_capability_id(part) for part in loaded}
    loaded.extend(
        part
        for part in resolved
        if (capability_id := loaded_part_capability_id(part)) in loaded_capability_ids and capability_id not in kept
    )
    return prefix, loaded


def _apply_instruction_parts(
    request: _messages.ModelRequest,
    instruction_parts: list[_messages.InstructionPart] | None,
    history: Sequence[_messages.ModelMessage],
) -> None:
    """Render the instruction parts being sent onto the request that records them.

    `ModelRequestParameters.instruction_parts` is what the model reads, so a `before_model_request`
    hook that rewrites the parts would otherwise leave message history and OTel reporting
    instructions the model never received.

    `None` means "unset" rather than "no instructions" — it's what makes `Model._get_instruction_parts`
    fall back to the request's own `instructions` — so it leaves the request alone. The rendered text reuses
    the string of the latest earlier request in `history` when equal, so requests share one copy.
    """
    if instruction_parts is not None:
        request.instructions = _shared_instructions(_messages.InstructionPart.join(instruction_parts), request, history)


def _shared_instructions(
    instructions: str | None, request: _messages.ModelRequest, history: Sequence[_messages.ModelMessage]
) -> str | None:
    """`instructions`, or the equal string the latest earlier request in `history` holds.

    Every request records the instructions it was sent with, and they rarely change between requests, so
    sharing one string keeps a long conversation from holding a copy per request.
    """
    if instructions is None:
        return None
    previous = next(
        (
            message.instructions
            for message in reversed(history)
            if isinstance(message, _messages.ModelRequest) and message is not request and message.instructions
        ),
        None,
    )
    return previous if previous == instructions else instructions


_NativeToolFactoryResult: TypeAlias = tuple[NativeToolFunc[DepsT], AbstractNativeTool | None]
"""A native tool factory, and what it resolved to."""


async def _resolve_native_tool_factory(
    factory: NativeToolFunc[DepsT], run_context: RunContext[DepsT]
) -> AbstractNativeTool | None:
    tool = factory(run_context)
    if inspect.isawaitable(tool):
        tool = await tool
    return tool


async def _deferred_capability_catalog(run_context: RunContext[DepsT]) -> list[models.DeferredCapabilityEntry]:
    """The step's deferred capability catalog, from the loader that renders it into the instructions.

    Called after the instructions are rendered, which is when the loader resolves the catalog for the step, so both
    read the same resolution.
    """
    loader = _deferred_capability_loader(run_context)
    return [] if loader is None else await loader.catalog(run_context)


def _deferred_capability_loader(run_context: RunContext[DepsT]) -> DeferredCapabilityLoader[DepsT] | None:
    """The run's deferred capability loader, if it has deferred capabilities."""
    return next((cap for cap in run_context.capabilities.values() if isinstance(cap, DeferredCapabilityLoader)), None)


def _run_may_add_deferred_tools(
    deps: GraphAgentDeps[Any, Any], run_context: RunContext[Any], deferred_capability_ids: set[str]
) -> bool:
    """Decide `may_add_deferred_tools` at the run's first request and reuse it for the rest of the run."""
    if deps.may_add_deferred_tools is None:
        deps.may_add_deferred_tools = any(
            _may_add_deferred_tools(run_context.capabilities[capability_id])
            for capability_id in deferred_capability_ids
        )
    return deps.may_add_deferred_tools


def _may_add_deferred_tools(capability: AbstractCapability[Any]) -> bool:
    """Whether a deferred capability may reveal tools, judged from its configuration alone.

    Called once per run, at its first model request (see `GraphAgentDeps.may_add_deferred_tools`), so a tool added to an
    instructions-only capability mid-run doesn't change the answer.

    A capability that only loads instructions or settings contributes no toolset (a `Capability` without tools hands
    over only its own empty function toolset), so it can never reveal a deferred tool. Any toolset it was given may,
    even an empty one: a tool can be added to it mid-run, and an MCP server's or a dynamic toolset's tools aren't known
    until it runs. A wrapper toolset may add tools too, so a capability that overrides `get_wrapper_toolset` counts.
    """
    may_add = False
    empty_own_toolsets: list[AbstractToolset[Any]] = []

    def visit_capability(leaf: AbstractCapability[Any]) -> None:
        nonlocal may_add
        if type(leaf).get_wrapper_toolset not in _DELEGATING_GET_WRAPPER_TOOLSET:
            may_add = True
        if isinstance(leaf, Capability) and (own := leaf._empty_own_toolset()) is not None:  # pyright: ignore[reportPrivateUsage]
            empty_own_toolsets.append(own)

    def visit_toolset(toolset: AbstractToolset[Any]) -> None:
        nonlocal may_add
        # `apply` also visits what a wrapper wraps, so only the leaves decide.
        if not isinstance(toolset, WrapperToolset) and not any(toolset is own for own in empty_own_toolsets):
            may_add = True

    capability.apply(visit_capability)
    toolset = capability.get_toolset()
    if isinstance(toolset, AbstractToolset):
        # Pyright can't narrow Callable type aliases out of unions after isinstance check
        toolset.apply(visit_toolset)  # pyright: ignore[reportUnknownMemberType]
    elif toolset is not None:
        may_add = True  # A toolset function: its tools are known only once it runs.
    return may_add


_DELEGATING_GET_WRAPPER_TOOLSET = (
    AbstractCapability.get_wrapper_toolset,
    WrapperCapability.get_wrapper_toolset,
    CombinedCapability.get_wrapper_toolset,
)


async def _prepare_request_parameters(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
    instruction_parts: list[_messages.InstructionPart] | None,
    loaded_instruction_parts: Sequence[_messages.InstructionPart] = (),
    *,
    native_tool_factories: list[_NativeToolFactoryResult[DepsT]],
) -> models.ModelRequestParameters:
    """Build tools and create an agent model.

    `native_tool_factories` collects what each native tool factory resolved to for the step's model, so an attempt at
    another model can resolve them again for that model.
    """
    output_schema = ctx.deps.output_schema

    prompted_output_template = (
        output_schema.template if isinstance(output_schema, _output.StructuredTextOutputSchema) else None
    )

    # `tool_manager.tool_defs` already reflects the `prepare_tools`/`prepare_output_tools`
    # capability hooks — they're dispatched at `get_tools()` time via `PreparedToolset`
    # wrappers in `Agent._get_toolset`, so the filtered/modified defs are baked into
    # `ToolManager.tools` (and execution lookups) as well as the model's request parameters.
    function_tools: list[ToolDefinition] = []
    output_tools: list[ToolDefinition] = []
    for tool_def in ctx.deps.tool_manager.tool_defs:
        if tool_def.kind == 'output':
            output_tools.append(tool_def)
        else:
            function_tools.append(tool_def)
    function_tools = _with_prepared_tools_of_unloads(
        function_tools, code_unloaded_prepared_tools(ctx.state.message_history)
    )

    run_context = build_run_context(ctx)
    native_tools = await _resolve_native_tools(ctx, run_context, function_tools, native_tool_factories)

    deferred_capability_ids = {
        capability_id
        for capability_id, capability in run_context.capabilities.items()
        if capability.defer_loading is True
    }

    return models.ModelRequestParameters(
        function_tools=function_tools,
        native_tools=native_tools,
        _telemetry_mcp_url_ids=mcp_telemetry_url_ids(run_context.capabilities.values(), ctx.deps.tool_manager.toolset),
        _telemetry_mcp_url_tool_names=mcp_telemetry_url_tool_names(ctx.deps.tool_manager.tools),
        _telemetry_mcp_url_toolset_ids=mcp_telemetry_url_toolset_ids(ctx.deps.tool_manager.toolset),
        deferred_capability_ids=deferred_capability_ids,
        deferred_capabilities=await _deferred_capability_catalog(run_context),
        may_add_deferred_tools=_run_may_add_deferred_tools(ctx.deps, run_context, deferred_capability_ids),
        revealed_tool_names=_revealed_tool_names(
            run_context.discovered_tool_names,
            function_tools,
            deferred_capability_ids=deferred_capability_ids,
            # A capability unloaded from code keeps its tools in what the model was given: calls are refused instead.
            loaded_capability_ids=run_context.loaded_capability_ids
            | code_unloaded_capability_ids(ctx.state.message_history).keys(),
        ),
        output_mode=output_schema.mode,
        output_tools=output_tools,
        output_object=output_schema.object_def,
        prompted_output_template=prompted_output_template,
        allow_text_output=output_schema.allows_text,
        allow_image_output=output_schema.allows_image,
        instruction_parts=_request_instruction_parts(instruction_parts, loaded_instruction_parts),
        instruction_visibility={str(part.id): 'via_history' for part in loaded_instruction_parts if part.id is not None}
        or None,
    )


async def _resolve_native_tools(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
    run_context: RunContext[DepsT],
    function_tools: list[ToolDefinition],
    native_tool_factories: list[_NativeToolFactoryResult[DepsT]],
) -> list[AbstractNativeTool]:
    """The step's native tools, with each factory resolved and recorded in `native_tool_factories`."""
    native_tools: list[AbstractNativeTool] = []
    for tool in list(ctx.deps.native_tools):
        if isinstance(tool, AbstractNativeTool):
            native_tools.append(tool)
            continue
        t = await _resolve_native_tool_factory(tool, run_context)
        native_tool_factories.append((tool, t))
        if t is not None:
            native_tools.append(t)

    # Drop the auto-injected `ToolSearchTool` native tool when the search corpus is empty —
    # the toolset has nothing to manage, so emitting the native tool would waste a tool slot
    # and surface an inert native tool in `ModelRequestParameters` snapshots. `prepare_request`
    # applies the same drop during resolution, but instrumentation and durable-execution
    # payloads observe the parameters BEFORE resolution, so filtering here too is what keeps
    # the observed request shape honest. Non-optional `ToolSearchTool` instances (user-passed)
    # are preserved so the request still fails loudly on unsupported models.
    if any(t.with_native == ToolSearchTool.kind for t in function_tools):
        return native_tools
    # Confine the corpus-empty drop to `ToolSearchTool`: other optional native tools
    # (e.g. a hypothetical `WebSearchTool(optional=True)`) don't have a corpus and
    # shouldn't be dropped here — they only get dropped on the unsupported-on-this-model
    # path in `Model.prepare_request`.
    return [t for t in native_tools if not (isinstance(t, ToolSearchTool) and t.optional)]


def _request_instruction_parts(
    instruction_parts: list[_messages.InstructionPart] | None,
    loaded_instruction_parts: Sequence[_messages.InstructionPart],
) -> list[_messages.InstructionPart] | None:
    """The instruction parts a request is built with: the resolved ones, then the loaded capabilities'."""
    return [*(instruction_parts or []), *loaded_instruction_parts] if loaded_instruction_parts else instruction_parts


def _keep_default_output_mode(
    state: GraphAgentState,
    model: models.Model,
    model_settings: ModelSettings | None,
    params: models.ModelRequestParameters,
) -> models.ModelRequestParameters:
    """Resolve the output mode for a structured `output_type` that doesn't pick one once per run, not per request.

    Where Tool Output's forced tool choice would stop a request from thinking, the model resolves the default to
    Native or Prompted Output instead, so the mode follows whether each request thinks. Thinking can change from
    one step to the next (through a `model_settings` callable or a capability), and the output tool would then
    come and go from the tools sent to the model, invalidating the prompt cache. So later requests to the same
    model keep the mode its first request resolved to: Tool Output on a request that thinks then offers the output
    tool without forcing it. A request the kept mode isn't valid for resolves its own.
    """
    if params.output_mode != 'auto':
        return params
    model_id = model.model_id
    if (kept_mode := state.default_output_modes.get(model_id)) is not None:
        kept = params.with_default_output_mode(kept_mode)
        try:
            with suppress_unsupported_setting_warnings():
                model.prepare_request(model_settings, kept)
        except exceptions.UserError:
            # The kept mode isn't valid for this request: e.g. Bedrock rejects output tools alongside thinking on
            # models other than Claude, and Gemini before 3 rejects them alongside a native tool added mid-run.
            return params
        return kept
    try:
        with suppress_unsupported_setting_warnings():
            _, prepared = model.prepare_request(model_settings, params)
    except exceptions.ModelFeatureUnsupportedError:
        # The model can't serve the mode it resolves to. The request raises this again when it's attempted, where an
        # `on_model_request_error` hook like `ModelFallback`'s can move it to another model.
        return params
    # `FallbackModel` leaves it to whichever model ends up answering.
    if (mode := prepared.output_mode) in ('tool', 'native', 'prompted'):
        state.default_output_modes[model_id] = mode
    return params


def _inferred_output_params(params: models.ModelRequestParameters) -> models.ModelRequestParameters | None:
    """`params` if the model is left to infer their output mode, as for an `output_type` that doesn't choose one."""
    # Its own function to keep `ModelRequestNode._prepare_attempt` from growing more complex.
    return params if params.output_mode == 'auto' else None


def _can_switch_to_tool_output(
    request_context: ModelRequestContext, inferred_params: models.ModelRequestParameters | None
) -> bool:
    """Whether a rejection of the attempt's schema as too complex can be acted on by switching to Tool Output.

    That's when the attempt sends Native Output that the model inferred, now or on the run's first request to it, to
    a model that raises `ModelSchemaTooComplexError` for such a rejection (see `_switch_to_tool_output`).
    """
    if inferred_params is None or not unwrap_model(request_context.model)._classifies_schema_too_complex():  # pyright: ignore[reportPrivateUsage]
        return False
    params = request_context.model_request_parameters
    if params.output_mode == 'auto':
        with suppress_unsupported_setting_warnings():
            _, params = request_context.model.prepare_request(request_context.model_settings, params)
    return params.output_mode == 'native'


def _switch_to_tool_output(
    state: GraphAgentState,
    request_context: ModelRequestContext,
    inferred_params: models.ModelRequestParameters | None,
    error: Exception,
) -> bool:
    """Whether to attempt the request again in Tool Output, as the run now keeps for its model.

    A provider like Anthropic compiles a Native Output schema into a grammar, and can reject one as too complex
    (`ModelSchemaTooComplexError`). When the model inferred Native Output, rather than the `output_type` choosing it,
    Tool Output doesn't compile the schema, so the run uses it for the rest of its requests to the model: from its
    second request on, the run sends the mode it keeps (see `_keep_default_output_mode`). The kept mode only changes
    from Native to Tool Output, so a request is attempted again this way at most once.
    """
    if not isinstance(error, exceptions.ModelSchemaTooComplexError) or not _can_switch_to_tool_output(
        request_context, inferred_params
    ):
        return False
    assert inferred_params is not None
    model = request_context.model
    try:
        with suppress_unsupported_setting_warnings():
            model.prepare_request(request_context.model_settings, inferred_params.with_default_output_mode('tool'))
    except exceptions.UserError:
        # Tool Output isn't valid for this request either, e.g. on a model that doesn't support tools.
        return False
    state.default_output_modes[model.model_id] = 'tool'
    return True


def _tool_choice_route(model: models.Model) -> tuple[type[models.Model], str]:
    """The class and ID of the model serving `model`, which is what a rejection of a forced `tool_choice` is about."""
    return type(unwrap_model(model)), model.model_id


def _with_unforced_tool_choice(
    state: GraphAgentState, model: models.Model, params: models.ModelRequestParameters
) -> models.ModelRequestParameters:
    """`params`, with the forced `tool_choice` Pydantic AI resolved itself left unforced if the run found `model` rejects it."""
    if _tool_choice_route(model) not in state.unforced_tool_choice_models:
        return params
    return replace(params, _unforced_tool_choice=True)


def _forces_tool_choice_itself(request_context: ModelRequestContext) -> bool:
    """Whether the attempt sends a forced `tool_choice` that Pydantic AI resolved itself, to a model that can reject it.

    That's a choice such as an output tool's, rather than one the user's `tool_choice` asks for, to a model that raises
    `ModelFeatureUnsupportedError` when the provider rejects it (see `_unforce_tool_choice`).
    """
    if not unwrap_model(request_context.model)._classifies_rejected_tool_choice() or is_explicit_forcing(  # pyright: ignore[reportPrivateUsage]
        request_context.model_settings
    ):
        return False
    with suppress_unsupported_setting_warnings():
        settings, params = request_context.model.prepare_request(
            request_context.model_settings, request_context.model_request_parameters
        )
    return not params._unforced_tool_choice and is_forcing(resolve_tool_choice(settings, params))  # pyright: ignore[reportPrivateUsage]


def _unforce_tool_choice(state: GraphAgentState, request_context: ModelRequestContext, error: Exception) -> bool:
    """Whether to attempt the request again with `tool_choice='auto'`, as the run now keeps for its model.

    An API that only accepts `'auto'` rejects a forced `tool_choice` (`ModelFeatureUnsupportedError` for its
    `tool_choice`). When Pydantic AI forced it itself, such as to call an output tool because the output type rules
    out text, the run sends it unforced for the rest of its requests to the model (see `_with_unforced_tool_choice`),
    so a request is attempted again this way at most once. A forcing `tool_choice` the user set stays an error.
    """
    if (
        not isinstance(error, exceptions.ModelFeatureUnsupportedError)
        or error.feature != 'tool_choice'
        or not _forces_tool_choice_itself(request_context)
    ):
        return False
    state.unforced_tool_choice_models.add(_tool_choice_route(request_context.model))
    return True


# --- Innermost model-call helpers ---
#
# Both the agent graph (ModelRequestNode) and durable execution capabilities
# (TemporalDurability/DBOSDurability/PrefectDurability inside their
# activity/step/task) need to invoke the model as the innermost operation of a
# request. Routing both call sites through these helpers keeps the innermost
# logic in one place — any future addition (telemetry, caching, error
# translation) lands in both paths automatically. In particular, the
# suspended → complete continuation loop (Anthropic `pause_turn`, OpenAI
# background mode) lives here, so a durability capability's activity/step/task
# runs the whole chain inside one durable unit.


def _pending_snapshot(
    request_context: ModelRequestContext, response: _messages.ModelResponse
) -> tuple[ModelRequestContext, _messages.ModelResponse] | None:
    """The pending `response` a request returned, as it was before hooks could change it in place, if it's pending."""
    if response.state != 'suspended':
        return None
    return request_context, replace(response, provider_details=deepcopy(response.provider_details))


def _is_kept(
    pending: tuple[ModelRequestContext, _messages.ModelResponse], accepted: _messages.ModelResponse | None
) -> bool:
    """Whether `accepted` is still the pending response a request returned, as a later run would continue it."""
    request_context, response = pending
    return (
        accepted is not None
        and accepted.state == 'suspended'
        and accepted.provider_response_id == response.provider_response_id
        # Still the job a later run continues: a hook may have kept the response but dropped what resumes it.
        and request_context.model.continuation_delay(accepted) is not None
    )


async def _settle_pending(
    pending: tuple[ModelRequestContext, _messages.ModelResponse] | None, accepted: _messages.ModelResponse | None
) -> None:
    """Leave the pending response a request returned for a later run if the run ends with it, or withdraw it if not.

    One the run doesn't end with, because a hook rejected it by raising or by replacing it, or the run ended another
    way, is cancelled if the model says nothing else would collect it.
    """
    if pending is None:
        return
    request_context, response = pending
    if _is_kept(pending, accepted):
        request_context.model._release_suspended_response(response)  # pyright: ignore[reportPrivateUsage]
    elif request_context.model._withdraws_rejected_suspended_response(response):  # pyright: ignore[reportPrivateUsage]
        await _cancel_interrupted_job(request_context, response)


async def settle_accepted_pending(deps: GraphAgentDeps[Any, Any], output: object, *, failed: bool) -> None:
    """Settle the pending response the run's last model request returned, now that the run has ended.

    Only a run that ends with it as its [`PendingModelResponse`][pydantic_ai.output.PendingModelResponse] output
    leaves it for a later run: one that fails or is cancelled after the request, or ends with another output (e.g.
    from `after_run`), withdraws it, as does an `iter` run its caller stopped before it ended.
    """
    pending, deps.accepted_pending = deps.accepted_pending, None
    accepted = output.response if not failed and isinstance(output, PendingModelResponse) else None
    await _settle_pending(pending, accepted)


async def _cancel_interrupted_job(request_context: ModelRequestContext, response: _messages.ModelResponse) -> None:
    """Cancel the job of a suspended response a stream was interrupted on or the run didn't end with, through its model.

    A capability's wrapper around that model was exited with the stream, so it's entered again for the cancellation,
    as for each call it serves, shielded as graph teardown may be under cancellation. Like the cancellation itself,
    entering it is best effort: a failure doesn't replace the error that interrupted the stream.
    """
    if request_context._serving_wrapper is None:  # pyright: ignore[reportPrivateUsage]
        await cancel_suspended_job(request_context.model, response)
        return
    with anyio.CancelScope(shield=True), suppress(Exception):
        async with _serving_scope(request_context):
            await cancel_suspended_job(request_context.model, response)


@asynccontextmanager
async def _serving_scope(request_context: ModelRequestContext) -> AsyncGenerator[None]:
    """Enter the model a capability wrapped the request's model in for the request, if any."""
    if (wrapped := request_context._serving_wrapper) is None:  # pyright: ignore[reportPrivateUsage]
        yield
        return
    async with serving_wrapper_scope(*wrapped):
        yield


def _split_resume_seed(
    messages: Sequence[_messages.ModelMessage], model: models.Model
) -> tuple[list[_messages.ModelMessage], _messages.ModelResponse | None]:
    """Split a trailing suspended `ModelResponse` off `messages` as the continuation seed.

    A history ending in a `ModelResponse` with `state == 'suspended'` is the wire-truthful
    encoding of a paused turn to resume: the continuation loop echoes that response back to
    the provider itself, so it must not be part of the base history handed to the model.
    A normal request ends in a `ModelRequest`, so the seed is `None` and the messages pass
    through untouched. A seed waiting on a batch request that `model` doesn't collect raises.
    """
    if (seed := resumed_response(messages)) is not None:
        check_collectable(model, seed)
        # Resuming is a new request, so the deadline a `FallbackModel` carried on the suspended response is dropped.
        return list(messages[:-1]), without_carried_deadline(seed)
    return list(messages), None


def _record_attempts_usage(usage: _usage.RunUsage, attempts: Sequence[_messages.ModelRequestAttempt] | None) -> None:
    """Record the usage of attempts that failed before a response, such as responses a `FallbackModel` rejected.

    Only their tokens and cost are recorded: a failed attempt isn't a response the agent acted on, so it
    doesn't count as a request towards [`UsageLimits.request_limit`][pydantic_ai.usage.UsageLimits.request_limit].
    """
    for attempt in attempts or ():
        if attempt.usage is not None:
            _usage_attribution.record_usage(usage, attempt.usage)


def _billed_by_request(
    response: _messages.ModelResponse, request_messages: Sequence[_messages.ModelMessage]
) -> _messages.ModelResponse:
    """What the provider billed for `response` during this request, beyond the suspended response it resumed.

    The run that produced a suspended response committed its usage, so a request that resumes it from
    history counts only the segments it requested itself.
    """
    resumed = resumed_response(request_messages)
    if resumed is not None:
        # Priced like the response it was merged into, so subtracting it leaves only the new segments' cost.
        fill_response_cost(resumed)
    return billed_beyond(response, resumed)


def _without_described(
    billed: _messages.ModelResponse, described: Sequence[_messages.ModelRequestAttempt]
) -> _messages.ModelResponse:
    """`billed` without the `described` attempts, whose usage was committed when they failed.

    A response that isn't streamed is recorded before they're attached to it. Leaving them off a streamed one's record
    too means neither the run's usage nor a wrapper accounting for billed responses counts them again.
    """
    if not described or not billed.failed_attempts:
        return billed
    return replace(
        billed,
        failed_attempts=[
            attempt for attempt in billed.failed_attempts if not any(attempt is counted for counted in described)
        ]
        or None,
    )


def _record_billed_usage(usage: _usage.RunUsage, billed: _messages.ModelResponse) -> None:
    """Record a response's billed usage, and that of the attempts that failed before it."""
    # Attempts that failed before the response, such as responses a `FallbackModel` rejected, were billed too.
    _record_attempts_usage(usage, billed.failed_attempts)
    _usage_attribution.record_usage(usage, billed.usage)


def _check_continuation_usage(
    run_context: RunContext[Any],
    continuation_usage: _usage.RequestUsage,
    attempts: Sequence[_messages.ModelRequestAttempt] | None = None,
) -> None:
    """Enforce token limits mid-turn against a provisional total during continuations.

    Continuation segments accumulate usage that's committed to the run usage once, when the
    request ends: with the final merged response, or with the partial merged response when the
    request raises (this check included), is cancelled or times out. So a continuation isn't
    double-counted, nor counted as a separate request step. To still fail fast when a segment
    blows the token budget, check the limit against a throwaway copy of the run usage plus the
    accumulated continuation usage. Works both in
    the agent graph (where `run_context.usage` is the live run usage) and inside a durable
    boundary (where it's the serialized snapshot the activity/step/task received — the final
    workflow-side check still applies when the merged response is committed).

    `attempts` are the turn's failed attempts (e.g. responses a `FallbackModel` rejected before the one
    that suspended), whose usage is committed alongside the merged response's.
    """
    if run_context.usage_limits:
        provisional = deepcopy(run_context.usage)
        provisional.incr(continuation_usage)  # usage-attribution: a provisional copy, for a check only
        attempt_usages = [attempt.usage for attempt in attempts or () if attempt.usage is not None]
        for attempt_usage in attempt_usages:
            provisional.incr(attempt_usage)  # usage-attribution: a provisional copy, for a check only
        # Provisional, so omitted usage is warned about once the merged response is recorded.
        run_context.usage_limits._check_token_limits(provisional)  # pyright: ignore[reportPrivateUsage]
        if continuation_usage.cost is not None or any(usage.cost is not None for usage in attempt_usages):
            # Continuation usage is provisional, so only warn after the run successfully finishes.
            run_context.usage_limits.check_cost(provisional, warn_if_cost_unavailable=False)


async def _sent_model_settings(
    model: models.Model, model_settings: ModelSettings | None, run_context: RunContext[Any]
) -> ModelSettings | None:
    """The settings `model` is called with: the request's, plus what capabilities add with `resolve_model_settings`.

    A model that hands its requests to a durable unit is called with the request's alone, which the unit records: the
    unit adds the capabilities' settings itself, where the request is sent.
    """
    if model._hands_requests_to_durable_unit():  # pyright: ignore[reportPrivateUsage]
        warn_recorded_credential_headers(model_settings)
        return model_settings
    return merge_request_settings(model_settings, await resolve_request_settings(run_context, model))


async def model_request(  # noqa: C901
    model: models.Model,
    *,
    request_context: ModelRequestContext,
    run_context: RunContext[Any],
    on_progress: Callable[[_messages.ModelResponse], None],
    return_pending: bool = False,
) -> _messages.ModelResponse:
    """Run the innermost non-streaming model request, resolving any continuation chain.

    Loops over any suspended → complete continuation segments (Anthropic `pause_turn`,
    OpenAI background mode), echoing each suspended response back and merging the segments
    into one response. Only the final merged response is returned, so `wrap_model_request`
    spans the whole chain and `after_model_request` sees just the final response. With
    `return_pending`, that can be a response the provider is still working on.
    Continuations are not separate request steps, so usage is committed exactly once, by the
    caller: when the merged response is appended to history, or, with the partial merged response
    `on_progress` last reported, when the request stops early. When `request_context.messages` ends in a
    suspended `ModelResponse` (a resumed run), that response seeds the loop.

    Under the bundled durable-execution capabilities (Temporal/DBOS/Prefect) this loop runs
    in workflow code: the capability swaps `request_context.model` for a wrapper that
    dispatches each segment's `model.request(...)` through its own activity/step/task, so a
    failed segment retries alone and each suspended response is checkpointed between
    segments.

    Args:
        model: The model to call.
        request_context: The merged request context (messages, settings, parameters).
        run_context: The current run context, made available via `get_current_run_context`.
        on_progress: Callback invoked with the merged response after each segment, before its usage is
            checked against the limits, so the caller can count the usage billed so far and preserve
            partial progress when the request stops early, or a later segment's error is converted to a retry.
        return_pending: Return a suspended response the provider is still working on (one the model gives a
            `continuation_delay` for) instead of waiting for it, once this call has made a request. Set when the
            run's output type includes `PendingModelResponse`.

    Returns:
        The (merged) model response.
    """
    base_messages, seed = _split_resume_seed(request_context.messages, model)
    model_settings = await _sent_model_settings(model, request_context.model_settings, run_context)

    # Two independent ceilings distinguished by the generic `merge_mode` signal, mirroring the
    # streamed composite in `_continuation`: every *fresh-generation* re-suspension (accumulate
    # `pause_turn`, a model change, or a `FallbackModel` replace directive) keeps the small
    # `MAX_GENERATION_CONTINUATIONS` cap against an unbounded model, while only a *same-id* re-suspension
    # re-polling one background job (OpenAI background mode, same `provider_response_id`) gets the
    # far more generous `MAX_BACKGROUND_POLLS` backstop so a legitimately long job isn't killed.
    accumulate_count = 0
    replace_count = 0
    # Mode of the merge that produced the current suspended `response`. A chain is homogeneous in
    # practice, so the previous merge's mode reliably classifies the next re-issue; the first
    # re-issue (`last_mode is None`) counts as strict, harmless since both ceilings allow ≥1.
    last_mode: MergeMode | None = None
    response = seed
    requested = False
    # One `request_timeout` deadline covers the whole continuation chain, including the waits between segments. A
    # `FallbackModel` starts one per model it tries instead, and carries the picked model's on its suspended responses.
    deadline = start_request_deadline(model, model_settings, stream=False)
    with (
        set_current_run_context(run_context),
        set_current_request_attempt(request_context.attempt),
        enforce_request_deadline(deadline),
    ):
        while True:
            if response is None:
                messages = base_messages
            elif response.state == 'suspended':
                if return_pending and requested and model.continuation_delay(response) is not None:
                    return response
                job_id = response.provider_response_id
                # A batch request waiting for its batch is waiting on a job rather than continuing a generation, even
                # when it was submitted again under a new ID.
                if last_mode == 'replace-same-id' or (
                    last_mode is not None and not model._limits_polls(response)  # pyright: ignore[reportPrivateUsage]
                ):
                    replace_count += 1
                    over_limit = replace_count > MAX_BACKGROUND_POLLS and model._limits_polls(response)  # pyright: ignore[reportPrivateUsage]
                    limit_message = (
                        f'Model response for job {job_id!r} remained suspended after polling the maximum '
                        f'of {MAX_BACKGROUND_POLLS} times'
                    )
                else:
                    accumulate_count += 1
                    over_limit = accumulate_count > MAX_GENERATION_CONTINUATIONS
                    limit_message = (
                        f'Model response {job_id!r} was suspended more than the maximum of '
                        f'{MAX_GENERATION_CONTINUATIONS} times'
                    )
                if over_limit:
                    # Giving up on a still-suspended job: cancel it before raising so it doesn't leak.
                    await cancel_suspended_job(model, response)
                    raise exceptions.UnexpectedModelBehavior(limit_message)
                # A run that returns pending responses checks on a resumed one straight away: it was left waiting
                # when the previous run ended.
                if (delay := model.continuation_delay(response)) and (requested or not return_pending):
                    try:
                        await _agent_graph_sleep(delay)
                    except BaseException as error:
                        # A `CancelledError` (or any error) raised while parked in the inter-poll
                        # sleep sits outside the request's cancel guard below, so cancel the job
                        # here too before propagating, unless the sleep suspended a durable run that
                        # continues the job later.
                        await cancel_abandoned_job(model, response, error)
                        raise
                messages = [*base_messages, response]
            else:
                return response

            try:
                new_response = await model.request(messages, model_settings, request_context.model_request_parameters)
                requested = True
            except BaseException as error:
                # The broad catch is deliberate: `BaseException` also covers `CancelledError`,
                # `KeyboardInterrupt`, and `SystemExit`, and we must cancel the server-side
                # suspended/background job before letting any of them propagate so it doesn't leak.
                if response is not None:
                    await cancel_abandoned_job(model, response, error)
                raise

            new_response = _apply_tool_defs_to_call_parts(new_response, request_context.model_request_parameters)
            report_continuation_segment(request_context, new_response)
            if response is None:
                response = new_response
                # Reported before the limit check, so the caller counts the billed segment if it raises.
                on_progress(response)
                if response.state == 'suspended':
                    fill_response_cost(response)
                    try:
                        _check_continuation_usage(run_context, response.usage, response.failed_attempts)
                    except BaseException:
                        await cancel_suspended_job(model, response)
                        raise
            else:
                # Continuation segments are separately billed requests. Price them before merging so tiered
                # pricing is applied per request rather than once to their combined token counts.
                fill_response_cost(response)
                fill_response_cost(new_response)
                # Classify this transition (replace vs accumulate) so the next re-issue is
                # counted against the right ceiling.
                last_mode = merge_mode(response, new_response)
                response = merge_responses(response, new_response)
                on_progress(response)
                # Enforce token limits early against a provisional total so a runaway
                # continuation can't blow the budget; the total is committed once later. A resumed
                # `seed` was counted by the run that suspended it, so only what this run billed counts.
                billed = billed_beyond(response, seed)
                try:
                    _check_continuation_usage(run_context, billed.usage, billed.failed_attempts)
                except BaseException:
                    # The limit tripped on a still-suspended merge: cancel the live
                    # server-side job before propagating so it doesn't leak (mirrors the
                    # request-failure guard above and the streamed composite's check).
                    if response.state == 'suspended':
                        await cancel_suspended_job(model, response)
                    raise


@asynccontextmanager
async def model_request_stream(
    model: models.Model,
    *,
    request_context: ModelRequestContext,
    run_context: RunContext[Any],
    return_pending: bool = False,
) -> AsyncGenerator[_ContinuationStreamedResponse]:
    """Open the innermost streaming model request, stitching any continuation chain.

    Under the bundled durable-execution capabilities (Temporal/DBOS/Prefect) this runs in
    workflow code: the capability swaps `request_context.model` for a wrapper whose
    `request_stream` drains one segment inside its own activity/step/task and replays that
    segment's final response, so the composite below stitches per-segment replays.

    The yielded stream is a composite that stitches the (possibly suspended → complete)
    segments into one continuous stream: it opens a `model.request_stream(...)` per segment
    as it's iterated, so the whole chain is presented as a single stream and the
    model-request hooks wrap it once. When `request_context.messages` ends in a suspended
    `ModelResponse` (a resumed run), that response seeds the loop. On exit, the helper tears
    down any in-flight segment's connection (`aclose()`), which deliberately does *not*
    cancel a still-pending server-side job — cancellation stays on the
    `AgentStream.cancel()` → `close_stream()` path.

    Args:
        model: The model to call.
        request_context: The merged request context.
        run_context: The current run context.
        return_pending: End the stream on a response the provider is still working on, as `model_request` does.

    Yields:
        A `StreamedResponse` to iterate inside the durable boundary.
    """
    base_messages, seed = _split_resume_seed(request_context.messages, model)
    model_settings = await _sent_model_settings(model, request_context.model_settings, run_context)
    with set_current_run_context(run_context):
        sr = _ContinuationStreamedResponse(
            model_request_parameters=request_context.model_request_parameters,
            model=model,
            model_settings=model_settings,
            base_messages=base_messages,
            run_context=run_context,
            max_generation_continuations=MAX_GENERATION_CONTINUATIONS,
            max_background_polls=MAX_BACKGROUND_POLLS,
            sleep_func=_agent_graph_sleep,
            check_usage=lambda continuation_usage: _check_continuation_usage(run_context, continuation_usage),
            finalize_response=fill_response_cost,
            initial_suspended_response=seed,
            # The composite opens each segment lazily in the consumer task, which doesn't share
            # this task's OTel context (where `wrap_model_request` opened the `chat` span). Capture
            # it here so re-attaching it around each segment keeps `get_current_span()`-driven span
            # updates (e.g. `FallbackModel` recording the resolved inner model) on the right span.
            segment_context=capture_current_context(),
            request_context=request_context,
            return_pending=return_pending,
        )
        # Started here, in the `wrap_model_request` task, so they also cover the wait for the first pull. The
        # `first_event_timeout` deadline covers the whole chain until its first event, through segments that
        # produce none, like a background job's polls before it has started.
        if (deadline := start_request_deadline(model, model_settings, stream=True)) is not None:
            sr._enforce_request_deadline(deadline)  # pyright: ignore[reportPrivateUsage]
        try:
            yield sr
        finally:
            # Deterministically tear down an in-flight segment's connection once the
            # consumer has stopped (mirrors the pre-stitching `async with request_stream`
            # teardown; a no-op after a fully-drained stream). Server-side cancellation
            # stays on the `AgentStream.cancel()` → `close_stream()` path.
            await sr.aclose()


@dataclasses.dataclass
class _StreamOffer:
    """An attempt's stream, offered by the attempt loop to the consuming task to be primed."""

    stream: _ContinuationStreamedResponse
    outcome: asyncio.Future[Exception | None]
    """Resolved with the error priming raised, or `None` once the stream is open."""


@dataclasses.dataclass
class _StreamHandoff:
    """How the attempt loop in the `wrap_model_request` task and the consuming task open a stream together."""

    offers: asyncio.Queue[_StreamOffer] = dataclasses.field(default_factory=asyncio.Queue[_StreamOffer])  # noqa: TID251  (not converted to anyio yet)
    open_error: Exception | None = None
    """The error the request step ended with when its last attempt failed to open a stream.

    Surfaced to the consumer as a stream that raises it, rather than raised when the stream is
    entered, so events emitted before the failure still reach the consumer first, as they did when
    the stream was opened lazily.
    """
    priming: _ContinuationStreamedResponse | None = None
    """The stream the consuming task is priming, or has primed, until it's handed over or fails to open.

    Should the consumer stop the run meanwhile, before any output reached it, the request step still records
    what that stream got, as an `'interrupted'` response, as it does for a stream it stops partway through.
    """


class _FailedStreamedResponse(CompletedStreamedResponse):
    """An empty stream that raises the error its request failed to open with, once it's iterated."""

    def __init__(self, error: Exception, *, model_request_parameters: models.ModelRequestParameters):
        super().__init__(_messages.ModelResponse(parts=[]), model_request_parameters=model_request_parameters)
        self._error = error

    async def _get_event_iterator(self) -> AsyncIterator[_messages.ModelResponseStreamEvent]:
        raise self._error
        yield  # pragma: no cover


async def _serve_stream_offers(
    handoff: _StreamHandoff,
    ready_waiter: asyncio.Task[Any],
    wrap_task: asyncio.Task[Any],
) -> None:
    """Prime the streams the attempt loop offers until one is ready or the wrapped lifecycle finishes.

    Runs in the consuming task: a segment's `model.request_stream(...)` context is entered and exited
    by the task that iterates it, so the attempt loop in the `wrap_model_request` task can't open it
    itself. Priming is only possible for the stitched continuation stream; a recovered response is
    replayed from memory and isn't offered.
    """
    while True:
        offer_getter = asyncio.create_task(handoff.offers.get())
        try:
            await asyncio.wait({ready_waiter, offer_getter, wrap_task}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            if not offer_getter.done():
                await cancel_and_drain(offer_getter)
        if offer_getter.cancelled():
            return
        offer = offer_getter.result()
        error: Exception | None = None
        handoff.priming = offer.stream
        with anyio.CancelScope() as priming:

            def stop_priming(_: object) -> None:
                priming.cancel()

            # Priming is given up on once nothing waits for it: when the attempt loop stops waiting for the
            # outcome, or the wrapped lifecycle ends without the stream, like a `wrap_model_request` that cancels
            # its handler and answers with a response of its own.
            wrap_task.add_done_callback(stop_priming)
            offer.outcome.add_done_callback(stop_priming)
            try:
                await offer.stream.prime()
            except Exception as e:
                # The attempt loop handles the failure, and may offer another attempt's stream.
                handoff.priming = None
                error = e
            finally:
                wrap_task.remove_done_callback(stop_priming)
                offer.outcome.remove_done_callback(stop_priming)
        if priming.cancelled_caught:
            # The stream's cancelled opening has cleaned up after itself, cancelling any job it was continuing;
            # what it did open is closed here, in the task that opened it.
            handoff.priming = None
            with anyio.CancelScope(shield=True):
                await offer.stream.release_primed_segment()
            continue
        if not offer.outcome.done():  # pragma: no branch
            # Done only if the attempt loop was cancelled just as priming finished; its unwinding closes the stream.
            offer.outcome.set_result(error)


async def _after_streamed_model_request(
    root_capability: AbstractCapability[Any],
    run_context: RunContext[Any],
    request_context: ModelRequestContext,
    response: _messages.ModelResponse,
) -> _messages.ModelResponse:
    """Run `after_model_request` on a streamed response.

    Another attempt streams to the consumer after the rejected response, so a `RetryModelRequest` can only make one
    when the consumer read the response to the end, without cancelling it, waits for the verdict, and takes another
    attempt's stream, which `run_stream()` doesn't.
    """
    try:
        with _after_model_request_load_window(run_context, response):
            return await root_capability.after_model_request(
                run_context, request_context=request_context, response=response
            )
    except exceptions.RetryModelRequest as retry:
        if request_context._stream_reattemptable:  # pyright: ignore[reportPrivateUsage]
            raise
        raise exceptions.UserError(
            '`RetryModelRequest` cannot be raised from `after_model_request` on a streamed response that the '
            'consumer stopped reading or cancelled before it ended, or that `run_stream()` is streaming: no other '
            'attempt can be streamed to it.'
        ) from retry


def _after_model_request_load_window(
    run_context: RunContext[Any], response: _messages.ModelResponse
) -> AbstractContextManager[None]:
    """Let `after_model_request` load a capability from code when the run makes another request after `response`.

    That's when the response calls a tool that isn't an output tool, or one the run doesn't know, which it answers
    with a retry: the run executes the calls and sends their results. The load rides along with that request, after
    the results, like a load from a tool. If the step ends the run anyway, because a call needs approval or is
    deferred or an output tool ends it first, the load is discarded, as one from a tool would be. A response without
    such calls may be final, so the window stays closed and a load there raises.

    A suspended response ends the run, as a `PendingModelResponse` when the output type allows one and otherwise with
    an error, and the history must end on it, so an unload there could never be recorded: it raises, as one does from
    the hooks before a continuation.
    """
    tool_manager = run_context.tool_manager
    continues = tool_manager is not None and any(
        (tool_def := tool_manager.get_tool_def(call.tool_name)) is None or tool_def.kind != 'output'
        for call in response.tool_calls
    )
    if not continues:
        return nullcontext()
    return capability_load_window(
        run_context.pending_messages, response=response, continues_suspended=response.state == 'suspended'
    )


def _record_carried_attempts(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[Any, Any]],
    request_context: ModelRequestContext,
    error: BaseException,
) -> None:
    """Count the usage of the attempts a model made before `error` ended its request: see `carry_attempts`.

    No response or `FallbackExceptionGroup` lists them, so `wrap_model_request` finds them on the request context.
    """
    if attempts := carried_attempts(error):
        _record_attempts_usage(ctx.state.usage, attempts)
        request_context._usage_response_ledger.attempts.extend(attempts)  # pyright: ignore[reportPrivateUsage]


def _record_lazily_opened_attempts(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[Any, Any]],
    request_context: ModelRequestContext,
    stream: models.StreamedResponse,
) -> None:
    """Count the usage of the attempts a model made opening `stream` while the consumer was iterating it.

    A model like a `FallbackModel` opens the stream only once the consumer iterates it when no error hook primes it, so
    the attempt loop never saw its attempts. Only those that came out of `stream` count: an error the consumer raised
    through it, like another run's `FallbackExceptionGroup`, carries attempts this run wasn't billed for.
    """
    if not isinstance(stream, _ContinuationStreamedResponse):
        return
    attempts = stream.open_failure_attempts
    _record_attempts_usage(ctx.state.usage, attempts)
    request_context._usage_response_ledger.attempts.extend(attempts)  # pyright: ignore[reportPrivateUsage]


_RUN_SUBMISSION_TOOL_CALL_ID = 'pyd_ai_run_output_submission'
"""The tool call ID output hooks see for a submission made outside a tool call.

Fixed rather than generated, so workflow code that a durable engine replays makes the same submission."""


class _OutputSubmitted(Exception):
    """Raised before a model request is sent once the run's output was submitted outside a tool call.

    `ModelRequestNode` catches it, like `SkipModelRequest`, and ends the run instead of sending the request.
    """


class _Compacted(BaseException):
    """Raised once a `compact_history` run's compaction step is done, instead of sending its request.

    `ModelRequestNode` catches it, like `_OutputSubmitted`, and ends the run. It's raised from within the
    `wrap_model_request` chain, which builds the model the compaction runs with (a durable one under durable
    execution), so it passes through those hooks. It's a `BaseException`, like `asyncio.CancelledError`, so a hook
    catching `Exception` around its handler doesn't take it for a failed request, and `Instrumentation` doesn't
    record it as the request span's error.
    """


def _short_circuited_response(task: asyncio.Task[_messages.ModelResponse]) -> _messages.ModelResponse:
    """The response of a `wrap_model_request` that returned without calling its handler, or skipped the request."""
    try:
        return task.result()
    except exceptions.SkipModelRequest as e:
        return e.response


def _validate_model_request_response_unless_discarded(
    response: _messages.ModelResponse, *, compaction_only: bool
) -> _messages.ModelResponse:
    """Validate `response` unless a compaction-only run discards it without acting on it."""
    if compaction_only:
        return response
    return validate_model_response(response)


def _output_submitted(ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[Any, Any]]) -> bool:
    return (submission := ctx.deps.run_submission) is not None and submission.status == 'accepted'


def _raise_if_output_submitted(ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[Any, Any]]) -> None:
    if _output_submitted(ctx):
        raise _OutputSubmitted


def _discard_output_submitted_during_step(ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[Any, Any]]) -> None:
    """Drop the output submitted outside a tool call while the request step was running, as it's being retried.

    A submission made before the step ends it before its request hooks run, so an accepted one here came from a
    hook during the step, like `after_model_request` building it from a response that a later hook rejected.
    """
    if _output_submitted(ctx):
        ctx.deps.run_submission = None


async def _outside_attempts(awaitable: Awaitable[T]) -> T:
    """Await the once-per-step model request hooks, where a `RetryModelRequest` has no attempt to retry.

    `before_model_request` and `wrap_model_request` run before any attempt; every hook that runs during one
    has its `RetryModelRequest` handled by the attempt loop, so one that escapes to here came from them.
    """
    try:
        return await awaitable
    except exceptions.RetryModelRequest as retry:
        raise exceptions.UserError(
            '`RetryModelRequest` can only be raised from `prepare_model_request`, `on_model_request_error` or '
            '`after_model_request`: `before_model_request` and `wrap_model_request` run once per request step, '
            'before any attempt. To use another model for the whole step, set `request_context.model` instead.'
        ) from retry


ResponseRejection: TypeAlias = Callable[
    [_messages.ModelResponse, bool, int, bool], Awaitable[_messages.ModelResponseRejectedEvent | None]
]
"""Awaited by a request step's `AgentStream` once its model stream has finished or been cut short, with what it
streamed, whether it was cut short, the attempt that streamed it and whether the stream takes another attempt after
a rejected one, for the event reporting that its response was rejected, if it was."""


class OpenedStream(NamedTuple):
    """An attempt's open stream, with what the step's `AgentStream` needs to read it as the step's response."""

    stream: models.StreamedResponse
    model_request_parameters: models.ModelRequestParameters
    model_id: str | None
    """The identifier of the model the attempt was sent to, which its response records as `model_id`."""
    attempt: int


NextOpenedStream: TypeAlias = Callable[[], Awaitable[OpenedStream | None]]
"""Awaited by a request step's `AgentStream` once it reported that its finished stream's response was rejected, for the
open stream of the attempt the request step makes instead, if it makes one."""


@dataclasses.dataclass
class _AttemptVerdict:
    """What the request step's consumer and its streaming handler tell each other about one attempt's stream.

    Each attempt gets its own, so no attempt reads another's events.
    """

    stream_done: anyio.Event = field(default_factory=anyio.Event)
    """Set once the consumer is done with the attempt's stream: it streamed it to the end, or left it."""
    awaited: bool = False
    """Whether the consumer streamed the attempt's response to the end, and waits for the verdict on it."""
    decided: anyio.Event = field(default_factory=anyio.Event)
    """Set once the attempt's response was rejected for another attempt, or the handler finished."""
    rejection: _messages.ModelResponseRejectedEvent | None = None
    """The event reporting that the attempt's response was rejected, until the stream reports it."""
    next_stream: OpenedStream | None = None
    """The open stream of the attempt itself, until the consumer takes it over: set for every attempt after the first."""
    handed_over: anyio.Event = field(default_factory=anyio.Event)
    """Set once `next_stream` is ready for the consumer."""


@dataclasses.dataclass
class _HandlerVerdict:
    """The streaming handler's verdict on each response it streamed, and whether it has finished.

    It asks the model again when `after_model_request`, or a failure the handler converted, raises `ModelRetry`. It
    makes another attempt when `after_model_request` raises `RetryModelRequest` on a response the consumer streamed to
    the end, and hands that attempt's stream to the consumer. The stream reads this to report a rejection without
    waiting on the rest of `wrap_model_request`.
    """

    finished: anyio.Event = field(default_factory=anyio.Event)
    retried: bool = False
    rejected: bool = False
    """Whether the handler rejected a streamed response, so the request step goes on past the stream it handed over."""
    between_attempts: bool = False
    """Whether a response was rejected and the consumer has yet to take over the stream of the attempt after it."""
    reattempts: bool = True
    """Whether the consumer's way of reading the stream takes another attempt after a rejected response."""
    attempt: _AttemptVerdict = field(default_factory=_AttemptVerdict)
    """The current attempt's, which `reject()` replaces as a whole."""

    async def track(self, handler: Awaitable[_messages.ModelResponse]) -> _messages.ModelResponse:
        """Await `handler`, recording how it finished."""
        try:
            return await handler
        except exceptions.ModelRetry:
            self.retried = True
            raise
        finally:
            self.finished.set()
            self.attempt.decided.set()

    def reject(self, event: _messages.ModelResponseRejectedEvent) -> None:
        """Report that the current attempt's response was rejected, and start the next attempt's verdict afresh."""
        rejected, self.attempt = self.attempt, _AttemptVerdict()
        rejected.rejection = event
        self.rejected = True
        self.between_attempts = True
        rejected.decided.set()


async def _wrap_response(wrap_task: asyncio.Task[_messages.ModelResponse]) -> _messages.ModelResponse | None:
    """The response `wrap_model_request` finishes with after the stream it was serving was abandoned.

    Any error it raises instead is raised to the consumer, so it can't act on the cut-short stream, except `ModelRetry`,
    which ends the stream for the retry the stream's teardown builds.
    """
    try:
        # Shielded so a cancelled consumer leaves `wrap_task` to the stream teardown.
        return await asyncio.shield(wrap_task)
    except exceptions.SkipModelRequest as e:
        return e.response
    except exceptions.ModelRetry:
        return None


def _answering_stream(
    holder: Sequence[result.AgentStream[Any, Any]], verdict: _HandlerVerdict
) -> result.AgentStream[Any, Any] | None:
    """The stream whose response answers the request if the consumer stops it now, if there is one.

    Between a rejected attempt and the next one, the stream still holds the rejected response, which stays out of
    history, so nothing answers the request.
    """
    if not holder or verdict.between_attempts:
        return None
    return holder[0]


async def _read_left_attempts(agent_stream: result.AgentStream[Any, Any], verdict: _HandlerVerdict) -> None:
    """Read the attempts the request step makes after a rejection to the end, when the consumer left the stream before.

    Only the consuming task can prime and read another attempt's stream, so once the consumer left without an error,
    the step's remaining attempts are read here, as they would be for a request that isn't streamed. Called only once
    the consumer left without an error: one that stops the stream by raising stops the step's attempts with it. An
    error these attempts raise reaches the consumer, after the stream's usual teardown.
    """
    if not verdict.rejected or verdict.finished.is_set():
        return
    async for _ in agent_stream:
        pass


def _rejected_response_event(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[Any, Any]],
    response: _messages.ModelResponse,
    reason: _messages.RetryFeedbackPart | _messages.ModelRequestAttempt,
    *,
    attempt: int,
) -> _messages.ModelResponseRejectedEvent:
    """Report that `response`, produced by attempt `attempt` at the current run step, was rejected for `reason`.

    `attempt` is the one the response's model-stream events carry in their `origin`.
    """
    return _messages.ModelResponseRejectedEvent(
        response=response, reason=reason, run_step=ctx.state.run_step, attempt=attempt
    )


def _display_first_run_banner(ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[Any, Any]]) -> None:
    """Show the first-run banner, from whichever path prepared the run's first request.

    Called once the step's tool manager is built, the earliest point that knows which tools the
    model will be offered: dynamic toolsets and MCP servers have been resolved by now. Output tools
    are left out, as the banner reports the output type separately and counting them would make the
    number move with the output mode rather than with what the agent was given.

    Every reason there won't be a banner is checked before any of that is gathered, so a run that
    isn't getting one counts nothing: this is on a path every run takes, and past the first one it
    comes down to reading a flag.

    A run an installed package started has no `display_banner` at all: see
    `_display.started_by_installed_package`. That doesn't spend the claim, so a process whose only
    agents are a library's walks a few stack frames at the start of each uninstrumented run, and a
    `run_stream_events()` stream does so when it starts whether instrumented or not, as long as no
    banner has been shown.

    An instrumented run has what the banner would point it to, so it stays out of the way — without
    spending the claim, since another agent in this process may not be instrumented. `clai` differs:
    its banner is also its session header, so it shows one either way.
    """
    display_banner = ctx.deps.display_banner
    if (
        ctx.state.run_step != 1
        or display_banner is None
        or ctx.deps.instrumentation_settings is not None
        or not _display.banner_pending()
    ):
        return

    display_banner(
        model=ctx.deps.model_id or ctx.deps.model.model_id,
        tools=sum(tool_def.kind != 'output' for tool_def in ctx.deps.tool_manager.tool_defs),
    )


@dataclasses.dataclass
class ModelRequestNode(AgentNode[DepsT, NodeRunEndT]):
    """The node that makes a request to the model using the last message in state.message_history."""

    request: _messages.ModelRequest
    is_resuming_without_prompt: bool = False

    _: dataclasses.KW_ONLY

    _resume_suspended: _messages.ModelResponse | None = None
    """A suspended `ModelResponse` from a prior run to resume, when the run's `message_history`
    ends in a provider-paused turn (Anthropic `pause_turn`, OpenAI background mode). Set by
    `UserPromptNode`; dispatches `_prepare_request` to the resume path, which keeps the
    suspended tail on the request messages so the continuation loop in the innermost
    `model_request`/`model_request_stream` helpers can echo it back to complete the turn."""

    _result: (
        CallToolsNode[DepsT, NodeRunEndT]
        | ModelRequestNode[DepsT, NodeRunEndT]
        | SetFinalResult[DepsT, NodeRunEndT]
        | None
    ) = field(repr=False, init=False, default=None)
    _did_stream: bool = field(repr=False, init=False, default=False)
    _capability_load_records: list[_enqueue.CapabilityLoadRecord] = field(
        repr=False, init=False, default_factory=list[_enqueue.CapabilityLoadRecord]
    )
    """The records of the capability loads `RunContext.load_capability` queued, delivered on `request`."""
    last_request_context: ModelRequestContext | None = field(repr=False, init=False, default=None)
    _step_model_settings: StepModelSettings = field(
        repr=False, init=False, default=StepModelSettings(merged=None, layered=None)
    )
    _native_tool_factories: list[_NativeToolFactoryResult[DepsT]] = field(
        repr=False, init=False, default_factory=list[_NativeToolFactoryResult[DepsT]]
    )
    """The native tool factories this request step resolved for its model, and what each resolved to."""
    _serving_model: models.Model | None = field(default=None, init=False, repr=False)
    """The model the latest attempt was sent to, with the capabilities' model wrappers."""
    _request_reservation: RequestReservation | None = field(default=None, init=False, repr=False)
    """The request this step reserved against the run's `RunUsage` while it's in flight, see `_usage_reservations`."""
    _serving_attempt: int = field(default=1, init=False, repr=False)
    """Which attempt at the request step the latest attempt is, as `ModelRequestContext.attempt` counts it."""
    _serving_model_id: str | None = field(default=None, init=False, repr=False)
    """The identifier of the model the latest attempt was sent to, which the response it produces records as `model_id`."""
    _inferred_output_params: models.ModelRequestParameters | None = field(default=None, init=False, repr=False)
    """The latest attempt's request parameters before the model inferred their output mode, if it did."""
    _resolved_loaded_parts: dict[str, list[_messages.InstructionPart]] = field(
        repr=False, init=False, default_factory=dict[str, list[_messages.InstructionPart]]
    )
    """The loaded capabilities' instruction parts this request resolved, before the hooks ran, by capability id.

    Also those of the capabilities below operator authority, by the id of their block (`_lowered_authorities`).
    """
    _lowered_authorities: dict[str, _messages.Authority] = field(
        repr=False, init=False, default_factory=dict[str, _messages.Authority]
    )
    """The capabilities below operator authority whose instructions this request resolved, by their block's id."""
    _step_state: tuple[list[StateStatement], set[str]] = field(
        default_factory=lambda: ([], set()), init=False, repr=False
    )
    """The state the capabilities stated this request before the hooks ran, and the ids of the capabilities that state any."""
    _step_state_records: frozenset[str] = field(default_factory=frozenset[str], init=False, repr=False)
    """The `record_id`s of the statements recorded on this request before the hooks ran."""
    _step_earlier_state_records: frozenset[str] = field(default_factory=frozenset[str], init=False, repr=False)
    """The `record_id`s of the statements on the requests before this step's, which a hook may make a target again."""
    _step_state_dropped: dict[StateKey, _messages.StatePart] = field(
        default_factory=dict[StateKey, _messages.StatePart], init=False, repr=False
    )
    """The latest statement of each key whose request the hooks dropped, to state again: see `RequestState.dropped`."""
    _lowered_gate_ids: dict[str | None, set[str]] = field(
        repr=False, init=False, default_factory=dict[str | None, set[str]]
    )
    """The deferred groups that hold back some of the lowered blocks' instructions, by id, with the blocks they hold."""
    _lowered_loaded_gates: set[str | None] = field(repr=False, init=False, default_factory=set[str | None])
    """Those of `_lowered_gate_ids` whose groups the lowered blocks were resolved as loaded."""
    _loaded_catalog_authorities: dict[str, _messages.Authority] = field(
        repr=False, init=False, default_factory=dict[str, _messages.Authority]
    )
    """The authority of the gate catalog each loaded deferred capability below operator authority carries, by its id."""
    _attempt_start: AttemptStart | None = field(default=None, init=False, repr=False)
    """When the attempt whose stream was handed to the consumer started."""
    _attempt_stream: _ContinuationStreamedResponse | None = field(default=None, init=False, repr=False)
    """The model stream of the attempt that was handed to the consumer, unless a hook recovered its failure to open."""
    _rejection_feedback: tuple[exceptions.ModelRetry, _messages.RetryFeedbackPart] | None = field(
        default=None, init=False, repr=False
    )
    """The feedback a `ModelRetry` that rejected the streamed response was reported with, which the retry then sends."""
    _step_instruction_parts: list[_messages.InstructionPart] | None = field(repr=False, init=False, default=None)
    """The instruction parts this request step resolved for its model, before the hooks ran, without the loaded ones."""
    _step_removed_instruction_ids: frozenset[_messages.InstructionId] = field(
        repr=False, init=False, default=frozenset[_messages.InstructionId]()
    )
    """The ids of the blocks this request step's instructions removed (see `update_instruction_history`)."""
    _step_toolset_instruction_parts: list[_messages.InstructionPart] = field(
        repr=False, init=False, default_factory=list[_messages.InstructionPart]
    )
    """The toolsets' instruction parts this request step resolved, which an attempt at another model reuses."""
    _step_instruction_window: bool = field(repr=False, init=False, default=False)
    """Whether the history had an instruction window when this request step resolved its instructions."""
    _step_loaded_parts: list[_messages.InstructionPart] = field(
        repr=False, init=False, default_factory=list[_messages.InstructionPart]
    )
    """The loaded capabilities' instruction parts this request step was built with."""
    _step_request_instruction_parts: list[_messages.InstructionPart] | None = field(
        repr=False, init=False, default=None
    )
    """The instruction parts this request step was built with, to tell whether a hook changed them."""
    _step_recording: _StepRecording | None = field(repr=False, init=False, default=None)
    """How this request step recorded its instructions and model settings, to record them again for another model.

    `None` when resuming a suspended response, which records neither."""
    _recorded_for_other_model: bool = field(repr=False, init=False, default=False)
    """Whether the step's request currently records what an attempt at another model than the step's was sent."""

    @claim_run_work
    async def run(
        self, ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]]
    ) -> CallToolsNode[DepsT, NodeRunEndT] | ModelRequestNode[DepsT, NodeRunEndT] | SetFinalResult[DepsT, NodeRunEndT]:
        if self._result is not None:
            return self._result

        if self._did_stream:
            # `self._result` gets set when exiting the `stream` contextmanager, so hitting this
            # means that the stream was started but not finished before `run()` was called
            raise exceptions.AgentRunError('You must finish streaming before calling run()')  # pragma: no cover

        try:
            return await self._make_request(ctx)
        except BaseException:
            _drop_unanswered_request_scoped_prompts(ctx.state)
            raise
        finally:
            self._release_request()

    @asynccontextmanager
    async def stream(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, T]],
    ) -> AsyncGenerator[result.AgentStream[DepsT, T]]:
        try:
            async with AsyncExitStack() as open_stack:
                # The model request task `_stream` starts copies the context it's created in, so binding while
                # it opens, and not across the yield to the caller, has it start nested runs as this run's user,
                # as a step of this run.
                with (
                    _run_user.bind_user_id(ctx.state.user_id),
                    run_step_scope(build_run_context(ctx), ctx.deps.step_context_values),
                ):
                    agent_stream = await open_stack.enter_async_context(self._stream(ctx))
                yield agent_stream
        except BaseException:
            # A stream interrupted after it opened has already committed its partial response, which
            # answers the request, so this only drops anything when the step never got a response.
            _drop_unanswered_request_scoped_prompts(ctx.state)
            raise
        finally:
            self._release_request()

    @asynccontextmanager
    async def _stream(  # noqa: C901
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, T]],
    ) -> AsyncGenerator[result.AgentStream[DepsT, T]]:
        assert not self._did_stream, 'stream() should only be called once per node'

        request_context, run_context = await self._prepare_request(ctx, streaming=True)
        if _output_submitted(ctx):
            # Submitted before this step, from a run or node hook: the request isn't sent, so no request hook runs.
            self._did_stream = True
            self._end_with_submitted_output(ctx)
            async with self._empty_agent_stream(ctx, request_context.model_request_parameters) as agent_stream:
                yield agent_stream
            return

        # Cooperative hand-off between this coroutine and the wrap_model_request task:
        # 1. The task runs capability middleware, then calls _streaming_handler which opens the stream.
        # 2. _streaming_handler sets stream_ready once the stream is open, then waits on stream_done.
        # 3. This coroutine waits for stream_ready (or early task completion), yields the stream
        #    to the caller, and sets stream_done when the caller is finished consuming it.
        # 4. The handler resumes, the stream context manager closes, and the task completes.
        # 5. A caller that stops the stream instead cancels the request first, when a `wrap_model_request` runs the
        #    handler in another task, and sets stream_done after the cancel has had a bounded number of event loop
        #    passes to reach the handler where it waits. Setting it first would wake the handler ahead of a cancel
        #    that is passed on a step later, which can cut the close of the model stream short.
        stream_ready = anyio.Event()
        # Each attempt's stream is offered to this coroutine to be primed, since its first segment has
        # to be opened in the task that consumes it; the outcome goes back to the attempt loop, which
        # can still retry or fall back before anything has reached the consumer. See `_open_stream`.
        handoff = _StreamHandoff()
        agent_stream_holder: list[result.AgentStream[DepsT, T]] = []

        _handler_response: _messages.ModelResponse | None = None
        _handler_request_context: ModelRequestContext | None = None
        _handler_called = False
        _handler_usage_recorded = False
        _stream_cut_short = False
        # Set when the consumer stops the stream by raising, before the graph task cancels the handler.
        stream_error: BaseException | None = None
        # The task `_streaming_handler` waits for the consumer in, and when it has stopped waiting. A
        # `wrap_model_request` can run the handler in a task of its own, which only that wrapper cancels.
        handler_task: asyncio.Task[Any] | None = None
        handler_left_wait = anyio.Event()
        _interrupted_response: _messages.ModelResponse | None = None
        # The attempts this step's loop moved on from, whose usage was committed when they failed. Attempts the model
        # itself carries on the stream are counted with it.
        described_attempts: Sequence[_messages.ModelRequestAttempt] = ()
        # The pending response the request returned, which the run ends with unless a hook rejects it.
        _pending: tuple[ModelRequestContext, _messages.ModelResponse] | None = None
        time_to_first_chunk: float | None = None
        accounted_responses: list[_messages.ModelResponse] = []
        before_model_request_context: list[tuple[ContextVar[Any], Any]] = []
        handler_verdict = _HandlerVerdict()

        async def _streaming_handler(
            req_ctx: ModelRequestContext,
        ) -> _messages.ModelResponse:
            nonlocal _handler_called, _handler_response, _handler_request_context, _handler_usage_recorded
            nonlocal _stream_cut_short, time_to_first_chunk, _interrupted_response, _pending, described_attempts
            nonlocal handler_task, handler_left_wait
            if _handler_called:
                raise exceptions.UserError('`wrap_model_request` may call its handler only once')
            _handler_called = True
            context_before_hooks = copy_context()
            try:
                req_ctx = await self._apply_before_model_request(
                    ctx, run_context, req_ctx, original_request_context=request_context
                )
            finally:
                context_after_hooks = copy_context()
                before_model_request_context[:] = _context_changes(context_before_hooks, context_after_hooks)
            _handler_request_context = req_ctx
            _raise_if_output_submitted(ctx)
            baseline = _AttemptBaseline.capture(
                req_ctx,
                self._step_model_settings,
                copy_tool_definitions=ctx.deps.root_capability._has_prepare_model_request,  # pyright: ignore[reportPrivateUsage]
                native_tool_factories=self._native_tool_factories,
            )
            # Each attempt is streamed to the consumer, then the hooks pass their verdict on its response: `None` when
            # they asked for another attempt, which streams next (`_judge_streamed`).
            failed = _FailedAttempts()
            response: _messages.ModelResponse | None = None
            while response is None:
                # A pending response an earlier attempt returned was settled when it was rejected, and the rejected
                # response isn't the step's: it's on the answering response's `failed_attempts`.
                _pending = None
                _handler_response = None
                handler_left_wait = anyio.Event()
                try:
                    async with AsyncExitStack() as stream_stack:
                        sr, req_ctx, request_start, attempt = await self._open_stream(
                            ctx,
                            run_context,
                            req_ctx,
                            baseline=baseline,
                            failed=failed,
                            stream_stack=stream_stack,
                            handoff=handoff,
                        )
                        described_attempts = failed.log.attempts
                        self._did_stream = True
                        agent_stream = self._hand_over_stream(
                            ctx,
                            sr,
                            req_ctx,
                            agent_stream_holder,
                            handler_verdict,
                            rejection=rejection,
                            next_stream=next_stream,
                        )
                        # Already set once the first attempt's stream was handed over: the consumer takes the next ones over.
                        stream_ready.set()
                        _handler_usage_recorded = False
                        attempt_verdict = handler_verdict.attempt
                        handler_task = asyncio.current_task()
                        try:
                            await attempt_verdict.stream_done.wait()
                        finally:
                            handler_left_wait.set()
                            if _wrapper_stopped_handler(stream_error, attempt_verdict.stream_done):
                                # `wrap_model_request` stopped the handler while the stream is still being consumed,
                                # e.g. a parallel `InputGuardrail` blocking the prompt. Stop the consumer's pull before
                                # the stream closes; it continues with the response `wrap_model_request` returns instead.
                                _stream_cut_short = await agent_stream._abandon_model_stream(  # pyright: ignore[reportPrivateUsage]
                                    lambda: _wrap_response(wrap.task)
                                )
                            # Report TTFT in a `finally` so it also lands when the consumer raises
                            # mid-iteration and graph teardown cancels `wrap.task` at the `wait()` above,
                            # mirroring `InstrumentedModel.request_stream`. On
                            # that cancelled path `finish` is never reached today (no metrics of any
                            # kind are recorded), so this is symmetry rather than an observable fix.
                            time_to_first_chunk = sr.time_to_first_chunk(request_start)
                        # Before the wrapper is exited, so a pending response is still settled if exiting it fails.
                        _pending = _pending_snapshot(req_ctx, sr.get())
                except BaseException:
                    _interrupted_response = self._record_interrupted_stream(
                        ctx,
                        req_ctx,
                        stream_error,
                        agent_stream_holder,
                        described=described_attempts,
                        time_to_first_chunk=time_to_first_chunk,
                        recorded=_handler_usage_recorded,
                    )
                    raise
                # Streaming core errors surface in the consumer task, which cancels this wrap task;
                # `on_model_request_error` cannot recover an error after streaming has begun.
                response = sr.get()
                _handler_response = response
                _handler_usage_recorded = True
                # The attempts the stream was handed over with are described, not billed again.
                self._record_response_usage(ctx, response, request_context=req_ctx, described=described_attempts)
                agent_stream._response_usage_recorded = True  # pyright: ignore[reportPrivateUsage]
                accounted_responses.append(response)
                capture_model_response_span_context(req_ctx, response, time_to_first_chunk)
                response = await self._judge_streamed(
                    ctx,
                    run_context,
                    req_ctx,
                    response,
                    agent_stream.response,
                    attempt=attempt,
                    baseline=baseline,
                    failed=failed,
                    verdict=handler_verdict,
                )
            return response

        def _tracked_handler(req_ctx: ModelRequestContext) -> Awaitable[_messages.ModelResponse]:
            return handler_verdict.track(_streaming_handler(req_ctx))

        wrap_request_context = request_context
        root_capability = ctx.deps.root_capability
        if root_capability._has_wrap_model_request:  # pyright: ignore[reportPrivateUsage]
            wrap_awaitable = root_capability.wrap_model_request(
                run_context,
                request_context=wrap_request_context,
                handler=_tracked_handler,
            )
        else:
            wrap_awaitable = _tracked_handler(wrap_request_context)

        # These two are bound before the task below starts, since an eager task factory runs the handler before `wrap`
        # is assigned. `wrap` is only looked up once the consumer, which is handed the stream after that, calls them.
        def rejection(
            streamed: _messages.ModelResponse, cut_short: bool, attempt: int, reattempts: bool
        ) -> Awaitable[_messages.ModelResponseRejectedEvent | None]:
            handler_verdict.reattempts = reattempts
            return self._stream_rejection(ctx, streamed, cut_short, attempt, handler=handler_verdict, wrap=wrap)

        async def next_stream() -> OpenedStream | None:
            # The stream of the attempt made after the consumer's stream's response was rejected, once it's open. Runs
            # in the consuming task, which primes the stream the attempt loop offers, as it does before the first
            # attempt's stream is handed over. `None` when the handler finished without another stream, like when no
            # attempt could open one, which the stream's teardown then raises.
            # The previous attempt's stream was handed over, so it's no longer the one being primed: a stop before this
            # attempt offers its stream has nothing primed to commit, the rejected response is already recorded.
            handoff.priming = None
            next_verdict = handler_verdict.attempt
            ready_waiter = asyncio.create_task(next_verdict.handed_over.wait())
            try:
                await _serve_stream_offers(handoff, ready_waiter, wrap.task)
            except BaseException as exc:
                self._commit_primed_stream(
                    ctx, handoff, exc, (_handler_request_context or wrap_request_context).messages
                )
                raise
            finally:
                await cancel_and_drain(ready_waiter)
            handler_verdict.between_attempts = False
            opened, next_verdict.next_stream = next_verdict.next_stream, None
            return opened

        # The stream teardown waits for the request through `ScopedTask`, so a cancelled `anyio` scope around the
        # consumer can't cut the model stream's shielded close short.
        wrap = ScopedTask(_outside_attempts(wrap_awaitable))

        # Wait for handler to start or wrap to complete (short-circuit).
        # If outer cancellation arrives during this wait, drain both tasks before re-raising
        # so the user's `wrap_model_request` cleanup runs instead of orphaning.
        ready_waiter = asyncio.create_task(stream_ready.wait())
        try:
            await _serve_stream_offers(handoff, ready_waiter, wrap.task)
            # Inside the `try`: on Python 3.11, draining even a finished `ready_waiter` yields to the event loop, so a
            # cancellation can land here after `_streaming_handler` has parked on `stream_done.wait()`. Nothing has
            # reached the consumer yet, so it needs the same cleanup as one that lands before the handoff.
            await cancel_and_drain(ready_waiter)
        except BaseException as exc:
            # `BaseException` to also catch `CancelledError`. The stream hasn't been yielded to the
            # consumer, so both tasks are still ours; drain them so cleanup runs before we re-raise.
            #
            # Unblock `_streaming_handler` before draining: if `wrap.task`'s model
            # absorbed the CancelledError (e.g. Temporal's cooperative cancellation),
            # the handler is parked on `stream_done.wait()`. Setting stream_done lets
            # it exit so cancel_and_drain's gather can complete. Harmless no-op when
            # the task was actually cancelled — it's already unwinding. See https://github.com/pydantic/pydantic-ai/issues/6422.
            handler_verdict.attempt.stream_done.set()
            await cancel_and_drain(ready_waiter, wrap.task)
            self._commit_primed_stream(ctx, handoff, exc, (_handler_request_context or wrap_request_context).messages)
            raise

        # `_prepare_request` ran in this task before wrap hooks were added. Preserve that
        # behavior by carrying ContextVar writes from its new location in the wrap task back
        # to the graph task, where later tool, output, and run hooks execute.
        _apply_context_changes(before_model_request_context)

        if wrap.task.done() and not stream_ready.is_set():
            # wrap_model_request completed without calling handler — short-circuited or raised SkipModelRequest
            try:
                model_response = _short_circuited_response(wrap.task)
            except (_OutputSubmitted, _Compacted, exceptions.ModelRetry) as e:
                self._did_stream = True
                await self._end_step_without_response(ctx, e)
                # Must still yield from @asynccontextmanager — yield an empty stream
                async with self._empty_agent_stream(ctx, wrap_request_context.model_request_parameters) as agent_stream:
                    yield agent_stream
                return
            except Exception as error:
                if error is not handoff.open_error:
                    raise
                # The stream failed to open. Hand the consumer a stream that raises the failure, so events
                # emitted before it (e.g. by `before_model_request` hooks) reach the consumer first.
                self._did_stream = True
                failed_sr = _FailedStreamedResponse(
                    error, model_request_parameters=wrap_request_context.model_request_parameters
                )
                agent_stream = self._build_agent_stream(ctx, failed_sr, wrap_request_context.model_request_parameters)
                try:
                    yield agent_stream
                finally:
                    await agent_stream.aclose_events()
                # The consumer didn't iterate the stream far enough to see the failure.
                raise error
            self._did_stream = True
            model_response = validate_model_response(model_response)
            model_response = _stamp_ui_visibility(model_response, wrap_request_context.model_request_parameters)
            replay_sr = CompletedStreamedResponse(
                model_response,
                model_request_parameters=wrap_request_context.model_request_parameters,
                replay_events=True,
            )
            agent_stream = self._build_agent_stream(ctx, replay_sr, wrap_request_context.model_request_parameters)
            try:
                yield agent_stream
            finally:
                # The event iterator is memoized on the stream, so a consumer that broke out early
                # leaves the capability chain suspended. Close it now that the node is done with it.
                await agent_stream.aclose_events()
            self.last_request_context = wrap_request_context
            await self._finish_handling(
                ctx,
                model_response,
                accounted_responses,
                record_usage=not _handler_usage_recorded,
                attempt=agent_stream._attempt,  # pyright: ignore[reportPrivateUsage]
            )
            assert self._result is not None
            return

        # Normal path: handler was called, stream is ready
        try:
            yield agent_stream_holder[0]
            await _read_left_attempts(agent_stream_holder[0], handler_verdict)
        except BaseException as exc:
            stream_error = exc
            raise
        finally:
            raw_stream = agent_stream_holder[0]._raw_stream_response  # pyright: ignore[reportPrivateUsage]
            if isinstance(raw_stream, _ContinuationStreamedResponse):
                # Close a primed segment the consumer never iterated here, in the task that opened it.
                await raw_stream.release_primed_segment()
            try:
                if stream_error is not None:
                    # Graph teardown may already be under cancellation. Drain the wrapper task so its model
                    # stream cleanup finishes before the event iterator is closed below.
                    await _cancel_stopped_request(
                        wrap.task, handler_task, handler_left_wait, handler_verdict.attempt.stream_done
                    )
                    # Capture the partial response so `capture_run_messages` and `all_messages()`
                    # include what was streamed before the interruption.
                    # We append directly rather than via `_append_response` to skip the usage-limit
                    # check; raising `UsageLimitExceeded` here would mask `stream_error`.
                    # Not between attempts: the response the stream still holds then is the rejected one, which stays out
                    # of history, so nothing answers the request. Its tokens are counted in the run's usage already.
                    if (answering := _answering_stream(agent_stream_holder, handler_verdict)) is not None:
                        partial = answering.response
                        # The handler recorded the response it billed, unless `wrap_model_request` had already
                        # stopped it before the consumer did.
                        recorded = _interrupted_response or _interrupted_stream_response(stream_error, partial)
                        if partial.state == 'suspended' and recorded.state == 'interrupted':
                            # A genuine failure rather than a walk-away: cancel the still-live job so it doesn't leak.
                            await _cancel_interrupted_job(wrap_request_context, partial)
                        self._commit_interrupted_response(
                            ctx,
                            partial,
                            recorded,
                            (_handler_request_context or wrap_request_context).messages,
                            described=described_attempts,
                            # An `after_model_request` verdict at the end of the model stream recorded it already.
                            record_billed_usage=not _handler_usage_recorded,
                        )
                else:
                    handler_verdict.attempt.stream_done.set()
                    try:
                        try:
                            model_response = await wrap.result()
                        except exceptions.SkipModelRequest as e:
                            # `wrap_model_request` skipped the request after the stream opened, e.g. a parallel
                            # `InputGuardrail` that blocked the prompt. The consumer then streamed the skip's
                            # response in place of the model's. If the consumer had already received the model's
                            # whole response, it may have acted on it, so the skip propagates instead.
                            if not _stream_cut_short:
                                raise
                            model_response = e.response
                        except asyncio.CancelledError:
                            # `wrap_model_request` returned a response, but `wrap.result()` raised the consumer's
                            # cancellation instead, an `anyio` one or a native one that never reached the hook: record
                            # the response before the cancellation propagates. Skip the usage-limit check; raising
                            # `UsageLimitExceeded` here would mask the cancellation.
                            if not wrap.task.cancelled():
                                model_response = wrap.task.result()
                                if not _handler_usage_recorded:
                                    self._record_response_usage(ctx, model_response)
                                self._append_response(ctx, model_response, record_usage=False)
                            raise
                        model_response = validate_model_response(model_response)
                    except exceptions.ModelRetry as e:
                        await _settle_pending(_pending, None)
                        self._enforce_usage_limits(ctx, accounted_responses)
                        # `_handler_response` is unset when the handler failed before the current attempt's
                        # `sr.get()`: a custom model's `get()` raising on a partially-consumed stream, which
                        # a wrap hook converted to `ModelRetry`, or an attempt after a rejection that ended in
                        # `ModelRetry` before it streamed. Then there's no response to preserve in history.
                        if _handler_response is not None:
                            self._append_response(ctx, _handler_response, record_usage=not _handler_usage_recorded)
                            agent_stream = agent_stream_holder[0]
                            self._report_late_rejection(
                                ctx,
                                agent_stream.response,
                                e,
                                attempt=agent_stream._attempt,  # pyright: ignore[reportPrivateUsage]
                            )
                        await self._build_retry_node(ctx, e)
                    except BaseException:
                        await _settle_pending(_pending, None)
                        raise
                    else:
                        self.last_request_context = wrap_request_context
                        await self._finish_handling_pending(
                            ctx,
                            model_response,
                            accounted_responses,
                            _pending,
                            record_usage=not _handler_usage_recorded,
                            attempt=agent_stream_holder[0]._attempt,  # pyright: ignore[reportPrivateUsage]
                        )
                        assert self._result is not None
            finally:
                # The event iterator is memoized on the stream, so a consumer that broke out early
                # leaves the capability chain suspended. Close it now that the node is done with it.
                await agent_stream_holder[0].aclose_events()

    @staticmethod
    def _record_model_stream_failure(stream: models.StreamedResponse) -> None:
        """Record the error a streamed request's model stream failed with on the request's span, if one is open.

        The stream fails in the task consuming it, which then cancels the task holding the span, so the error reaches
        the span only as that cancellation, which leaves it without a status. Called before the cancellation propagates,
        to record the error as a request that isn't streamed does. An error the consumer raises itself isn't the
        stream's.
        """
        if (
            isinstance(stream, _ContinuationStreamedResponse)
            and (failure := stream.iteration_error) is not None
            and (policy := open_request_policy()) is not None
        ):
            record_exception(policy.span, failure, include_content=policy.include_content, escaped=False)
            set_error_status(policy.span, failure, include_content=policy.include_content)
            set_provider_request_id(policy.span, failure)

    def _commit_interrupted_response(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[Any, Any]],
        streamed: _messages.ModelResponse,
        recorded: _messages.ModelResponse,
        request_messages: Sequence[_messages.ModelMessage],
        *,
        described: Sequence[_messages.ModelRequestAttempt] = (),
        record_billed_usage: bool = True,
    ) -> None:
        """Commit the response an interrupted stream produced so far, without checking usage limits.

        `streamed` is the stream's response so far, and `recorded` is it as `_interrupted_stream_response` recorded it.
        `request_messages` are the messages the stream was requested with, which end in the suspended response it
        resumed, if any. `described` are the failed attempts whose usage was committed when they failed.
        `record_billed_usage` is `False` when the handler already added the response's usage to the run's.
        """
        recorded.run_id = ctx.state.run_id
        recorded.conversation_id = ctx.state.conversation_id
        recorded.model_id = recorded.model_id or self._serving_model_id
        recorded.workspace_ref = ctx.deps.workspace_ref
        if record_billed_usage:
            _record_billed_usage(
                ctx.state.usage, _without_described(_billed_by_request(recorded, request_messages), described)
            )
        if recorded.parts:
            # The agent acted on what was streamed before the interruption, so the step counts;
            # a stream that failed before producing anything doesn't.
            _usage_attribution.record_request(ctx.state.usage)
            self._release_request()
        ctx.state.appended_messages.append(ctx.state.message_history, recorded)

    def _commit_primed_stream(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[Any, Any]],
        handoff: _StreamHandoff,
        error: BaseException,
        request_messages: Sequence[_messages.ModelMessage],
    ) -> None:
        """Record a stream the consumer stopped by raising `error` while it was being primed, if one was.

        The consumer stopped the run while a stream was being opened, before anything reached it, so nothing else
        answers the request: this records the step as one it stopped partway through, billed usage included, rather
        than leave its request unanswered. Priming cancels the job of any suspended response it was continuing when
        it's stopped, so unlike a stream stopped after it was handed over, there's no job left to cancel here.
        """
        if (primed := handoff.priming) is None:
            return
        partial = primed.get()
        self._commit_interrupted_response(ctx, partial, _interrupted_stream_response(error, partial), request_messages)

    async def _end_step_without_response(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        error: _OutputSubmitted | _Compacted | exceptions.ModelRetry,
    ) -> None:
        """End a streamed step whose request a model request hook stopped before it was sent.

        A hook either submitted the run's output or raised `ModelRetry`, or the step was a `compact_history` run's
        compaction. No response is committed, so the step is not counted in `usage.requests`.
        """
        if isinstance(error, _OutputSubmitted):
            self._end_with_submitted_output(ctx)
        elif isinstance(error, _Compacted):
            self._end_after_compaction(ctx)
        else:
            await self._build_retry_node(ctx, error)

    @asynccontextmanager
    async def _empty_agent_stream(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, T]],
        model_request_parameters: models.ModelRequestParameters,
    ) -> AsyncGenerator[result.AgentStream[DepsT, T]]:
        """An agent stream with no events, for a streamed step that ends without a response."""
        empty_sr = CompletedStreamedResponse(
            _messages.ModelResponse(parts=[]), model_request_parameters=model_request_parameters
        )
        agent_stream = self._build_agent_stream(ctx, empty_sr, model_request_parameters)
        try:
            yield agent_stream
        finally:
            await agent_stream.aclose_events()

    @staticmethod
    def _build_agent_stream(
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, T]],
        stream_response: models.StreamedResponse,
        model_request_parameters: models.ModelRequestParameters,
        *,
        model_id: str | None = None,
        rejection: ResponseRejection | None = None,
        next_stream: NextOpenedStream | None = None,
        attempt: int = 1,
    ) -> result.AgentStream[DepsT, T]:
        """Build an AgentStream from the given stream response and context.

        The response came from the model `model_id` identifies, at the request step's attempt `attempt`.
        """
        return result.AgentStream[DepsT, T](
            _raw_stream_response=stream_response,
            _rejection=rejection,
            _next_stream=next_stream,
            _output_schema=ctx.deps.output_schema,
            _model_request_parameters=model_request_parameters,
            _output_validators=ctx.deps.output_validators,
            _run_ctx=build_run_context(ctx),
            _carried_workspace_ref=ctx.deps.carried_workspace_ref,
            _model_id=model_id,
            _usage_limits=ctx.deps.usage_limits,
            _tool_manager=ctx.deps.tool_manager,
            _root_capability=ctx.deps.root_capability,
            _metadata_getter=lambda: ctx.state.metadata,
            _event_stream_buffer_getter=lambda: ctx.state.event_stream_buffer,
            _max_tokens_getter=lambda: ctx.state.last_max_tokens,
            _attempt=attempt,
            _step_context_values=ctx.deps.step_context_values,
        )

    def _record_interrupted_stream(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        request_context: ModelRequestContext,
        error: BaseException | None,
        holder: Sequence[result.AgentStream[DepsT, Any]],
        *,
        described: Sequence[_messages.ModelRequestAttempt],
        time_to_first_chunk: float | None,
        recorded: bool,
    ) -> _messages.ModelResponse | None:
        """Record what the stream the consumer stopped by raising `error` was billed for, returning it as it's committed.

        The graph task cancelled the handler, so this is recorded before the `wrap_model_request` chain unwinds, so
        wrappers that account for billed responses, and the `chat` span, see it. The graph task commits this same
        response afterwards. `None` when the handler failed for another reason, which can happen before any stream was
        handed over to `holder`, or when the consumer stopped it between attempts, once the rejected attempt's response
        was `recorded`.
        """
        if error is None or recorded:
            return None
        # `error` is the consumer's, so the step's stream was handed over.
        agent_stream = holder[0]
        interrupted = _interrupted_stream_response(error, agent_stream.response)
        request_context._usage_response_ledger.responses.append(  # pyright: ignore[reportPrivateUsage]
            _without_described(_billed_by_request(interrupted, request_context.messages), described)
        )
        capture_model_response_span_context(request_context, interrupted, time_to_first_chunk)
        raw_stream = agent_stream._raw_stream_response  # pyright: ignore[reportPrivateUsage]
        _record_lazily_opened_attempts(ctx, request_context, raw_stream)
        self._record_model_stream_failure(raw_stream)
        return interrupted

    def _hand_over_stream(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, T]],
        stream_response: models.StreamedResponse,
        request_context: ModelRequestContext,
        holder: list[result.AgentStream[DepsT, T]],
        verdict: _HandlerVerdict,
        *,
        rejection: ResponseRejection,
        next_stream: NextOpenedStream,
    ) -> result.AgentStream[DepsT, T]:
        """Hand an attempt's open stream to the consumer, returning the step's `AgentStream` that reads it.

        The first attempt's stream gets an `AgentStream` of its own, kept in `holder`. That stream reads the stream of an
        attempt made after a rejection next, so it's handed to it through `verdict`.
        """
        opened = OpenedStream(
            stream_response, request_context.model_request_parameters, self._serving_model_id, request_context.attempt
        )
        if holder:
            verdict.attempt.next_stream = opened
            verdict.attempt.handed_over.set()
            return holder[0]
        agent_stream = self._build_agent_stream(
            ctx,
            stream_response,
            opened.model_request_parameters,
            model_id=opened.model_id,
            rejection=rejection,
            next_stream=next_stream,
            attempt=opened.attempt,
        )
        holder.append(agent_stream)
        return agent_stream

    async def _judge_streamed(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        request_context: ModelRequestContext,
        response: _messages.ModelResponse,
        streamed: _messages.ModelResponse,
        *,
        attempt: _StreamAttempt,
        baseline: _AttemptBaseline,
        failed: _FailedAttempts,
        verdict: _HandlerVerdict,
    ) -> _messages.ModelResponse | None:
        """Run `after_model_request` on `response`, which the consumer streamed as `streamed`, and act on its verdict.

        A [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest] on a response the consumer read to the end
        rejects it for another attempt, as for a request that isn't streamed: the attempt is recorded as failed, the
        stream reports the rejection, and `None` is returned for the caller to stream the next attempt after it. Giving
        up on a fallback chain is reported the same way, before the `FallbackExceptionGroup` ends the request.
        """
        start = self._attempt_start
        assert start is not None
        # A stream the consumer cancelled reached its end too, but the consumer wants no other attempt.
        request_context._stream_reattemptable = (  # pyright: ignore[reportPrivateUsage]
            verdict.attempt.awaited and verdict.reattempts and response.state != 'interrupted'
        )
        try:
            return validate_model_response(
                await _after_streamed_model_request(ctx.deps.root_capability, run_context, request_context, response)
            )
        except exceptions.RetryModelRequest as retry:
            failed.record(request_context, response, start, retry)
            verdict.reject(
                _rejected_response_event(ctx, streamed, failed.log.attempts[-1], attempt=request_context.attempt)
            )
            if response.state == 'suspended':
                # Nothing continues a rejected response, so its provider-side job is cancelled, as for one that isn't
                # streamed.
                await _cancel_interrupted_job(request_context, response)
            # The next attempt is wrapped afresh, for whichever model serves it.
            request_context.model = attempt.model
            request_context._serving_wrapper = None  # pyright: ignore[reportPrivateUsage]
            baseline.rewind_suspended()
            await self._start_next_attempt(ctx, request_context, retry)
            return None
        except exceptions.FallbackExceptionGroup as unrecovered:
            attempts = len(failed.log.attempts)
            failed.record_exhausted(request_context, response, start, unrecovered)
            if verdict.attempt.awaited and len(failed.log.attempts) > attempts:
                verdict.reject(
                    _rejected_response_event(ctx, streamed, failed.log.attempts[-1], attempt=request_context.attempt)
                )
            self._raise_usage_limit_exceeded(ctx, unrecovered)
            raise

    async def _make_request(
        self, ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]]
    ) -> CallToolsNode[DepsT, NodeRunEndT] | ModelRequestNode[DepsT, NodeRunEndT] | SetFinalResult[DepsT, NodeRunEndT]:
        if self._result is not None:
            return self._result  # pragma: no cover

        request_context, run_context = await self._prepare_request(ctx, streaming=False)
        if _output_submitted(ctx):
            # Submitted before this step, from a run or node hook: the request isn't sent, so no request hook runs.
            return self._end_with_submitted_output(ctx)

        state = _HandlerState()
        _handler_called = False

        async def model_handler(req_ctx: ModelRequestContext) -> _messages.ModelResponse:
            nonlocal _handler_called
            if _handler_called:
                raise exceptions.UserError('`wrap_model_request` may call its handler only once')
            _handler_called = True
            req_ctx = await self._apply_before_model_request(
                ctx, run_context, req_ctx, original_request_context=request_context
            )
            _raise_if_output_submitted(ctx)
            return await self._request_attempts(ctx, run_context, req_ctx, state)

        root_capability = ctx.deps.root_capability
        try:
            try:
                if root_capability._has_wrap_model_request:  # pyright: ignore[reportPrivateUsage]
                    model_response = await _outside_attempts(
                        root_capability.wrap_model_request(
                            run_context,
                            request_context=request_context,
                            handler=model_handler,
                        )
                    )
                else:
                    model_response = await _outside_attempts(model_handler(request_context))
            except exceptions.SkipModelRequest as e:
                model_response = e.response
            except _OutputSubmitted:
                await _settle_pending(state.pending, None)
                return self._end_with_submitted_output(ctx)
            except _Compacted:
                return self._end_after_compaction(ctx)
            except exceptions.ModelRetry:
                raise  # Propagate to outer handler
            model_response = _validate_model_request_response_unless_discarded(
                model_response, compaction_only=ctx.deps.compaction_only
            )
        except exceptions.ModelRetry as e:
            await _settle_pending(state.pending, None)
            self._enforce_usage_limits(ctx, state.accounted_responses)
            # `ModelRetry` from any model lifecycle hook retries the model request.
            # If the handler was called, preserve the response in history for context.
            if state.response is not None:
                self._append_response(
                    ctx, state.response, record_usage=not state.usage_recorded, described=state.described_attempts
                )
            return await self._build_retry_node(ctx, e)
        except exceptions.UsageLimitExceeded:
            await _settle_pending(state.pending, None)
            self._keep_over_limit_response(ctx, state)
            raise
        except BaseException:
            await _settle_pending(state.pending, None)
            raise

        return await self._finish_handling_pending(
            ctx,
            model_response,
            state.accounted_responses,
            state.pending,
            record_usage=not state.usage_recorded,
            described=state.described_attempts,
            attempt=self._serving_attempt,
        )

    def _keep_over_limit_response(
        self, ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]], state: _HandlerState
    ) -> None:
        """Commit the billed response a usage limit stopped the request on, as `'interrupted'`.

        A continued response (Anthropic `pause_turn`, OpenAI background mode) is checked against the limits mid-chain
        and once merged, before the step commits it. Its segments were billed, so it's kept like any response that
        crosses a limit (see `_finish_handling`), and a run resumed from the history doesn't request it again.

        Only the response the request itself stopped on is kept: one a hook rejected or replaced stays out of history
        even when the step then ends on a usage limit, as a `FallbackExceptionGroup` can.
        """
        response = state.over_limit_response
        if response is not None and response is state.response:
            interrupted = replace(response, state='interrupted')
            # The limit stopped the request before `after_model_request` saw the response.
            _mark_after_model_request_skipped(interrupted)
            self._append_response(ctx, interrupted, record_usage=False)

    async def _request_attempts(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        request_context: ModelRequestContext,
        state: _HandlerState,
    ) -> _messages.ModelResponse:
        """Attempt the request until an attempt's response is accepted, or a hook stops asking for another.

        A hook asks for another attempt by raising [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest]
        from `on_model_request_error` (the attempt raised) or `after_model_request` (its response was
        rejected). Each attempt is prepared from what the before-chain produced, and its response state
        starts empty: a response a hook rejected must not survive into history, though its usage, already
        committed at the provider boundary, stays counted.
        """
        baseline = _AttemptBaseline.capture(
            request_context,
            self._step_model_settings,
            copy_tool_definitions=ctx.deps.root_capability._has_prepare_model_request,  # pyright: ignore[reportPrivateUsage]
            native_tool_factories=self._native_tool_factories,
        )
        failed = _FailedAttempts()
        state.described_attempts = failed.log.attempts
        while True:
            baseline.restore(request_context)
            await baseline.resolve_native_tools(run_context, request_context)
            await self._prepare_for_attempt_model(ctx, run_context, request_context, baseline)
            state.response = None
            state.usage_recorded = False
            state.over_limit_response = None
            try:
                request_context, attempt_model, compaction, prepared = await self._prepare_and_compact_attempt(
                    ctx, run_context, request_context
                )
            except exceptions.RetryModelRequest as retry:
                # A `prepare_model_request` hook asked for another model before this attempt was sent.
                await self._start_next_attempt(ctx, request_context, retry)
                continue
            except exceptions.FallbackExceptionGroup as unrecovered:
                # A hook found no model left to attempt before this attempt was sent.
                failed.list_on(unrecovered)
                self._raise_usage_limit_exceeded(ctx, unrecovered)
                raise
            capture_model_request_span_context(request_context)
            retry_overflow = self._overflow_retry(ctx, run_context, request_context, prepared, compaction)
            try:
                response = await self._request_attempt(
                    ctx, run_context, request_context, state, failed, compaction, retry_overflow
                )
            except exceptions.RetryModelRequest as retry:
                compaction.discard(request_context)
                # The next attempt is wrapped afresh, for whichever model serves it.
                request_context.model = attempt_model
                request_context._serving_wrapper = None  # pyright: ignore[reportPrivateUsage]
                baseline.rewind_suspended()
                baseline = await self._apply_unloads_before_retry(ctx, run_context, request_context, baseline)
                await self._start_next_attempt(ctx, request_context, retry)
                continue
            except BaseException as error:
                compaction.settle_failed(ctx, request_context, error=error, response_kept=state.response is not None)
                raise
            compaction.commit(ctx)
            return response

    async def _apply_unloads_before_retry(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        request_context: ModelRequestContext,
        baseline: _AttemptBaseline,
    ) -> _AttemptBaseline:
        """Record the unloads an `after_model_request` hook queued before asking for another attempt, and return its baseline.

        The next attempt is the request that follows the unload, so it takes effect there, as one from
        `before_model_request` does on the request it prepares: recorded on this step's request, which the attempt
        sends, with the capability's native tools and model settings dropped, so the calls the attempt's response
        makes to its tools are refused. Its loads still go on the next step's request, after the calls' results.
        """
        unloads = _enqueue.run_queue(run_context).pop_capability_unloads()
        if not unloads:
            return baseline
        await _record_prepared_tools_of_unloads(ctx, run_context, unloads)
        # Applied to the request as the before-chain left it, which every attempt starts from. The native tools are
        # dropped from it before it's restored: an attempt gets copies of them when a `prepare_model_request` hook
        # could edit them, and the tools to drop are found by identity.
        attempt_model = request_context.model
        request_context.model = baseline.model
        baseline.model_request_parameters = self._without_unloaded_native_tools(
            baseline.model_request_parameters, unloads
        )
        baseline.restore(request_context)
        parts = with_unload_withdrawals(request_context.messages, unloads)
        for target in _history_recording_targets(ctx, request_context.messages):
            target.parts = [*target.parts, *parts]
        self._capability_load_records.extend(unloads)
        self._emit_capability_load_records(ctx)
        await self._deactivate_and_refresh_settings(ctx, run_context, request_context, unloads)
        _withdraw_unloaded_state(ctx, run_context, _history_recording_targets(ctx, request_context.messages))
        # Captured from the before-chain's own parameters rather than an attempt's copies of them, like the step's
        # first baseline, so each native tool factory still finds the tool it resolved to.
        request_context.model_request_parameters = baseline.model_request_parameters
        retry_baseline = _AttemptBaseline.capture(
            request_context,
            self._step_model_settings,
            copy_tool_definitions=baseline.copy_tool_definitions,
            native_tool_factories=self._native_tool_factories,
        )
        request_context.model = attempt_model
        return retry_baseline

    def _overflow_retry(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        request_context: ModelRequestContext,
        prepared: _PreparedAttempt,
        compaction: _AttemptCompaction,
    ) -> _OverflowRetry | None:
        """How to compact and resend this attempt if the model rejects it for exceeding its context window.

        `None` when no capability has a `compact_history` hook that can run, like one of a deferred capability that
        isn't loaded.
        """
        if not ctx.deps.root_capability._handles_compact_history(run_context):  # pyright: ignore[reportPrivateUsage]
            return None
        return partial(self._retry_overflow, ctx, run_context, request_context, prepared, compaction)

    async def _request_attempt(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        request_context: ModelRequestContext,
        state: _HandlerState,
        failed: _FailedAttempts,
        compaction: _AttemptCompaction,
        retry_overflow: _OverflowRetry | None,
    ) -> _messages.ModelResponse:
        """Make one attempt: call the model, then run the error or after hooks on the outcome.

        An attempt whose compaction failed fails with that error, without calling the model. One the model rejects for
        exceeding its context window before any output is compacted and sent to the same model once more, with
        `retry_overflow`, before the error hooks see the overflow: compacting is how this model can still serve it.
        """

        # `model_request` resolves any suspended → complete continuation chain (Anthropic
        # `pause_turn`, OpenAI background mode) and returns the final merged response, so
        # `wrap_model_request` spans the whole chain and `after_model_request` sees just
        # the final response. Continuations are not separate request steps, so the merged
        # usage is committed exactly once at the provider-response boundary below.
        def on_progress(response: _messages.ModelResponse) -> None:
            state.response = response

        start = AttemptStart()
        # What the attempt is recorded as failing with, should a hook move on from it: the billed
        # response, or the error, also when a hook recovered from it (a recovered response was never billed).
        outcome: Exception | _messages.ModelResponse
        try:
            outcome = await self._send_attempt(ctx, run_context, request_context, state, on_progress, compaction)
            # Committed before the earlier attempts are attached, so their usage isn't counted twice.
            state.record(ctx, outcome, request_context)
            response = failed.log.attach(outcome)
        except (exceptions.ModelRetry, exceptions.RetryModelRequest):
            raise
        except exceptions.ModelContextWindowExceededError as overflow:
            # Before the error hooks see it: compacting is how this model can still serve the request.
            outcome, response = await self._resend_overflowed(
                ctx,
                run_context,
                request_context,
                state,
                failed,
                start,
                on_progress,
                compaction,
                retry_overflow,
                overflow,
            )
        except BaseException as e:
            outcome, response = await self._recover_attempt_error(
                ctx, run_context, request_context, state, failed, start, e
            )
        state.response = response
        capture_model_response_span_context(request_context, response)
        try:
            with _after_model_request_load_window(run_context, response):
                return await ctx.deps.root_capability.after_model_request(
                    run_context, request_context=request_context, response=response
                )
        except exceptions.RetryModelRequest as retry:
            failed.record(request_context, outcome, start, retry)
            await self._cancel_rejected_job(request_context, outcome, state)
            raise
        except exceptions.FallbackExceptionGroup as unrecovered:
            failed.record_exhausted(request_context, outcome, start, unrecovered)
            await self._cancel_rejected_job(request_context, outcome, state)
            self._raise_usage_limit_exceeded(ctx, unrecovered)
            raise

    async def _send_attempt(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        request_context: ModelRequestContext,
        state: _HandlerState,
        on_progress: Callable[[_messages.ModelResponse], None],
        compaction: _AttemptCompaction,
    ) -> _messages.ModelResponse:
        """Send the attempt to its model, or fail it with the error compacting it failed with."""
        compaction.raise_error()
        async with _serving_scope(request_context):
            outcome = await model_request(
                request_context.model,
                request_context=request_context,
                run_context=run_context,
                on_progress=on_progress,
                return_pending=ctx.deps.output_schema.allows_pending_model_response,
            )
            # Before the wrapper is exited, so a pending response is still settled if exiting it fails.
            state.pending = _pending_snapshot(request_context, outcome)
        return outcome

    async def _recover_attempt_error(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        request_context: ModelRequestContext,
        state: _HandlerState,
        failed: _FailedAttempts,
        start: AttemptStart,
        error: BaseException,
    ) -> tuple[Exception, _messages.ModelResponse]:
        """Count what the failed attempt was billed, and let the error hooks recover from `error`.

        Returns `error`, which the attempt is recorded as failing with should a hook move on from it, and the response
        the hooks recovered with. Cancellation and other errors that aren't failures are raised once counted.
        """
        try:
            # The segments of a continued response were billed, however the request stopped: by an error, a usage
            # limit, or the run being cancelled or timing out. So were the responses a `FallbackModel` rejected.
            _record_carried_attempts(ctx, request_context, error)
            if state.response is not None:
                state.record(ctx, state.response, request_context)
                if isinstance(error, exceptions.UsageLimitExceeded):
                    state.over_limit_response = state.response
            if not isinstance(error, Exception):
                raise error
            recovered = await self._recover_model_request_error(ctx, run_context, request_context, error, failed, start)
        except BaseException:
            # The escaping error's traceback holds this frame; keeping `error` would close a cycle.
            del error
            raise
        # Not billed, so its usage is committed with the step's response, without the attempts it carries.
        return error, failed.log.attach(recovered)

    async def _resend_overflowed(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        request_context: ModelRequestContext,
        state: _HandlerState,
        failed: _FailedAttempts,
        start: AttemptStart,
        on_progress: Callable[[_messages.ModelResponse], None],
        compaction: _AttemptCompaction,
        retry_overflow: _OverflowRetry | None,
        overflow: exceptions.ModelContextWindowExceededError,
    ) -> tuple[Exception | _messages.ModelResponse, _messages.ModelResponse]:
        """Compact an attempt the model rejected for exceeding its context window, and send it to that model once more.

        Returns what the attempt is recorded as failing with, should a hook move on from it, and its response. Without a
        compacted request to send, or when the overflow came after output, the error hooks get the overflow instead,
        and an overflow on the resent request goes to them too.
        """
        try:
            if retry_overflow is None or state.response is not None or not await retry_overflow(overflow):
                return await self._recover_attempt_error(
                    ctx, run_context, request_context, state, failed, start, overflow
                )
            _record_carried_attempts(ctx, request_context, overflow)
            return await self._resend_attempt(
                ctx, run_context, request_context, state, failed, start, on_progress, compaction
            )
        except BaseException:
            # The escaping error's traceback holds this frame; keeping `overflow` would close a cycle.
            del overflow
            raise

    async def _resend_attempt(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        request_context: ModelRequestContext,
        state: _HandlerState,
        failed: _FailedAttempts,
        start: AttemptStart,
        on_progress: Callable[[_messages.ModelResponse], None],
        compaction: _AttemptCompaction,
    ) -> tuple[Exception | _messages.ModelResponse, _messages.ModelResponse]:
        """Send an attempt compacted after a context overflow once more; the error hooks get what it fails with."""
        try:
            outcome = await self._send_attempt(ctx, run_context, request_context, state, on_progress, compaction)
            state.record(ctx, outcome, request_context)
            return outcome, failed.log.attach(outcome)
        except (exceptions.ModelRetry, exceptions.RetryModelRequest):
            raise
        except BaseException as e:
            return await self._recover_attempt_error(ctx, run_context, request_context, state, failed, start, e)

    @staticmethod
    async def _cancel_rejected_job(
        request_context: ModelRequestContext, outcome: Exception | _messages.ModelResponse, state: _HandlerState
    ) -> None:
        """Cancel the provider-side job of a response a hook rejected while it was still suspended.

        Nothing continues a rejected response, so its job would otherwise keep running, and billing, while the
        request moves on, as `FallbackModel` cancels a pinned continuation it rejects. A pending batch request is
        withdrawn the same way: its model cancels the batch only once nothing else waits on it. Either way it's done
        here, once, so the step doesn't settle the response again when it ends. The attempt's wrapper was exited with
        its request, so the cancellation enters it again, as for a stream interrupted on a suspended response.
        """
        state.pending = None
        if isinstance(outcome, _messages.ModelResponse) and outcome.state == 'suspended':
            await _cancel_interrupted_job(request_context, outcome)

    def _record_step_state(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
    ) -> None:
        """Record this step's statements on its request, and note which statements history held before it."""
        history = ctx.state.message_history
        # An agent that states nothing, with no statement in its history, has nothing to record: skip the history passes.
        if not any(self._step_state) and not may_hold_state(history):
            self._step_state_records = self._step_earlier_state_records = frozenset[str]()
            return
        recorded = record_state(
            history,
            history,
            _history_recording_targets(ctx, history),
            *self._step_state,
            owners=_state_owners(ctx, run_context),
        )
        self._step_state_records = frozenset(part.record_id for part in recorded)
        self._step_earlier_state_records = frozenset(
            part.record_id
            for message in history[:-1]
            if isinstance(message, _messages.ModelRequest)
            for part in message.parts
            if isinstance(part, _messages.StatePart)
        )

    async def _prepare_request(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        *,
        streaming: bool,
    ) -> tuple[ModelRequestContext, RunContext[DepsT]]:
        self._step_recording = None
        self._recorded_for_other_model = False
        if self._resume_suspended is not None:
            return await self._prepare_resume_request(ctx, streaming=streaming)

        self.request.timestamp = now_utc()
        # A request resumed from `message_history` keeps a `run_id` it already has; one without gets this run's,
        # before `before_model_request` sees it.
        fill_run_metadata(self.request, run_id=ctx.state.run_id, conversation_id=ctx.state.conversation_id)
        # A run resuming without a new prompt sends the request it was given again.
        ctx.state.appended_messages.append(
            ctx.state.message_history, self.request, given=self.is_resuming_without_prompt
        )
        load_request, self._capability_load_records = _deliver_capability_loads(ctx, self.request)
        self._capability_load_records = _keep_loaded_state_across_response_compaction(
            ctx, load_request, self._capability_load_records
        )

        ctx.state.run_step += 1

        await _select_model(ctx)

        await _refresh_per_step_capabilities(ctx)

        _refresh_loaded_capability_ids(ctx)

        _refresh_discovered_tool_names(ctx)

        run_context = build_run_context(ctx)
        run_context = replace(
            run_context,
            retry=ctx.state.output_retries_used,
            max_retries=ctx.deps.tool_manager.default_max_retries,
        )

        # This will raise errors for any tool name conflicts.
        # Note: for_run_step may already have been called by UserPromptNode for the
        # resume-without-prompt path; ToolManager.for_run_step is a no-op for the same step.
        ctx.deps.tool_manager = await ctx.deps.tool_manager.for_run_step(run_context)
        # Resolved without the capabilities it unloads, as its tools are from now on.
        await _record_prepared_tools_of_unloads(
            ctx, run_context, self._capability_load_records, resolved=ctx.deps.tool_manager.tool_defs
        )
        self._capability_load_records = _reveal_tools_of_loads_before_run(
            ctx, load_request, self._capability_load_records
        )
        await _deactivate_unloads(run_context, self._capability_load_records)
        # With the toolsets of what's active entered, so a hook can use them.
        await activate_capabilities(run_context)

        _display_first_run_banner(ctx)

        # Fetch instructions now that dynamic toolsets have been resolved by for_run_step.
        self._step_instruction_window = instruction_window(ctx.state.message_history) is not None
        instruction_parts, self._step_removed_instruction_ids = await self._resolve_step_instructions(ctx, run_context)
        self.request.instructions = _shared_instructions(
            _messages.InstructionPart.join(instruction_parts) if instruction_parts else None,
            self.request,
            ctx.state.message_history,
        )
        self._step_instruction_parts = instruction_parts

        # Validate after instructions are resolved; self.request was appended above so [:-1] is prior history
        if not ctx.state.message_history[:-1] and not self.request.parts and not self.request.instructions:
            raise exceptions.UserError('No message history, user prompt, or instructions provided')

        self._resolved_loaded_parts = await _get_loaded_instructions(
            ctx,
            run_context,
            LoadedInstructionValues.of(
                ctx.state.message_history, host_only=host_only_capability_ids(ctx.deps.capabilities)
            ).values,
        )
        # Instructions below operator authority are delivered through history too, so hooks see them as loaded ones.
        (
            lowered_parts,
            self._lowered_authorities,
            self._lowered_gate_ids,
            self._loaded_catalog_authorities,
        ) = await _get_lowered_instructions(ctx, run_context, run_context.active_capability_ids)
        self._lowered_loaded_gates = self._lowered_gate_ids.keys() & run_context.active_capability_ids
        # A lowered block's key is never a loaded capability's (`lowered_block_id`), so neither replaces the other.
        assert not lowered_parts.keys() & self._resolved_loaded_parts.keys()
        self._resolved_loaded_parts |= lowered_parts
        self._step_state = await _get_state(ctx, run_context)
        # Recorded before the `before_model_request` hooks, like the content enqueued for this request, so a hook sees
        # every statement it's sent and can redact or remove it: what a hook leaves out isn't stated again after it.
        self._record_step_state(ctx, run_context)
        self._native_tool_factories = []
        self._step_loaded_parts = [part for parts in self._resolved_loaded_parts.values() for part in parts]
        model_request_parameters = await _prepare_request_parameters(
            ctx, instruction_parts, self._step_loaded_parts, native_tool_factories=self._native_tool_factories
        )
        # A copy of the list and its parts, so a hook editing them in place, like redacting a part, counts as a change.
        self._step_request_instruction_parts = (
            [replace(part) for part in model_request_parameters.instruction_parts]
            if model_request_parameters.instruction_parts is not None
            else None
        )
        model_settings = self._resolve_step_model_settings(ctx, run_context)

        request_context = ModelRequestContext(
            model=ctx.deps.model,
            messages=ctx.state.message_history[:],
            model_settings=model_settings,
            model_request_parameters=model_request_parameters,
        )
        request_context.model_id = ctx.deps.model_id
        request_context.streaming = streaming
        self.last_request_context = request_context
        # At the start of the step, before `wrap_model_request`: a step a wrapper answers from a
        # cache still counts in `usage.requests`, so it must not get past `request_limit` either.
        self._reserve_request(ctx)
        _warn_near_default_request_limit(ctx.deps, ctx.state.usage)
        return request_context, run_context

    def _reserve_request(self, ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]]) -> None:
        """Check the step's request against the limits, counting those other runs sharing the usage have in flight, and reserve it."""
        if self._request_reservation is None:
            self._request_reservation = RequestReservation(ctx.state.usage)
        self._request_reservation.reserve(ctx.deps.usage_limits)

    def _release_request(self) -> None:
        if self._request_reservation is not None:
            self._request_reservation.release()

    async def _resolve_step_instructions(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        *,
        for_attempt: bool = False,
    ) -> tuple[list[_messages.InstructionPart] | None, frozenset[_messages.InstructionId]]:
        """Resolve the step's instruction parts for `run_context.model`, sorted, without the loaded capabilities'.

        Also returns the ids of the blocks they remove (see `update_instruction_history`).

        For an attempt at another model, only the agent's and capabilities' instructions are resolved again: the
        toolsets' are the ones the step resolved. A toolset's instructions can come from a durable unit, like an MCP
        server's under durable execution, and asking for them again per attempt would schedule a unit a replay of a
        run recorded before doesn't have.
        """
        if not for_attempt:
            self._step_toolset_instruction_parts = await collect_toolset_instructions(
                ctx.deps.tool_manager.toolset, run_context
            )
        base, removed = await ctx.deps.get_instructions(run_context)
        parts = [*(base or ()), *self._step_toolset_instruction_parts]
        instruction_parts = _messages.InstructionPart.sorted(parts) or None
        if instruction_parts is None and self._step_instruction_window:
            # An empty source set withdraws tracked blocks; hooks can still explicitly unset parts.
            instruction_parts = []
        return instruction_parts, removed

    def _resolve_step_model_settings(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
    ) -> ModelSettings:
        """Resolve the step's model settings, keeping the layers alone for an attempt at another model."""
        self._step_model_settings = ctx.deps.get_model_settings(run_context)
        # A copy, down to the containers inside it, so a hook editing the request's settings in place, like removing a
        # header from `extra_headers`, leaves the resolved ones to compare against: the edit then counts as the
        # hook's, and still applies when the settings are resolved again for another model.
        model_settings = _copy_settings(self._step_model_settings.merged) or ModelSettings()
        run_context.model_settings = model_settings
        return model_settings

    async def _prepare_resume_request(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        *,
        streaming: bool,
    ) -> tuple[ModelRequestContext, RunContext[DepsT]]:
        """Prepare a request that resumes a turn the provider paused mid-flight.

        Unlike `_prepare_request`, the `message_history` already ends in the suspended
        `ModelResponse` (there is no new `ModelRequest` to append). The request messages keep
        that suspended tail — the innermost `model_request`/`model_request_stream` helpers
        split it off as the continuation seed, so it also crosses a durable-execution
        boundary as part of the messages. Instructions are rehydrated from the recorded
        `ModelRequest` rather than re-evaluated, since a continuation completes the same
        logical turn and providers (e.g. Anthropic) require the exact prior history back.
        """
        assert self._resume_suspended is not None

        ctx.state.run_step += 1

        await _refresh_per_step_capabilities(ctx)
        _refresh_loaded_capability_ids(ctx)
        _refresh_discovered_tool_names(ctx)

        run_context = build_run_context(ctx)
        run_context = replace(
            run_context,
            retry=ctx.state.output_retries_used,
            max_retries=ctx.deps.tool_manager.default_max_retries,
        )
        ctx.deps.tool_manager = await ctx.deps.tool_manager.for_run_step(run_context)
        await activate_capabilities(run_context)

        _display_first_run_banner(ctx)

        instructions = _get_history_instructions(ctx.state.message_history)
        instruction_parts = _resumed_instruction_parts(
            ctx.state.message_history,
            instructions,
            rewrites_outside_prefix=ctx.deps.model._rewrite_instructions_outside_prefix,  # pyright: ignore[reportPrivateUsage]
        )

        self._native_tool_factories = []
        model_request_parameters = await _prepare_request_parameters(
            ctx, instruction_parts, native_tool_factories=self._native_tool_factories
        )
        model_settings = self._resolve_step_model_settings(ctx, run_context)

        # Show the hooks the exact history that will be echoed back (ending in the suspended
        # response); the innermost helpers split that response off as the continuation seed.
        request_context = ModelRequestContext(
            model=ctx.deps.model,
            messages=ctx.state.message_history[:],
            model_settings=model_settings,
            model_request_parameters=model_request_parameters,
        )
        request_context.model_id = ctx.deps.model_id
        request_context.streaming = streaming
        self.last_request_context = request_context

        # Trim the suspended tail out of the run state now, before wrap dispatch: a
        # `wrap_model_request` that short-circuits never runs the wrapped lifecycle, and
        # `_finish_handling` must append its replacement response after the base history, not
        # after the dangling suspended response. The wrapped lifecycle redoes this bookkeeping
        # on the (possibly hook-modified) messages; with unmodified messages it's idempotent.
        # The request messages keep the suspended response as the continuation seed.
        _set_resumed_history(ctx, request_context.messages[:-1])
        # Nothing is appended for the suspended response, which the continuation completes, so the history the
        # run was given is the one without it.
        ctx.state.appended_messages.start(ctx.state.message_history)
        # At the start of the step, before `wrap_model_request`, as in `_prepare_request`.
        self._reserve_request(ctx)
        _warn_near_default_request_limit(ctx.deps, ctx.state.usage)
        return request_context, run_context

    async def _apply_before_model_request(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        request_context: ModelRequestContext,
        *,
        original_request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Apply every capability's `process_history`, then the `before_model_request` chain, inside the wrap.

        Also finalizes the step's persistent state.

        This runs once per request step, so the history the processors write back is in place before any attempt
        compacts it. Everything that depends on which model serves the request runs per attempt, in `_prepare_attempt`.
        """
        # A skipped step can drain the queue without reaching state reconciliation. Its requests are history now.
        _enqueue.run_queue(run_context).take_delivered()
        persistent_messages_before_processing = len(ctx.state.message_history)
        # What the hooks are given, to tell which statements they dropped with the requests holding them.
        request_state = RequestState(request_context.messages)
        mirrored_messages = HistoryMirroringMessages(
            request_context.messages,
            MirroredHistory(ctx.state.message_history, ctx.state.appended_messages, request_state),
        )
        request_context.messages = mirrored_messages
        try:
            # A load from code in `process_history` or `before_model_request` is recorded on the request being
            # prepared, below. With a capability that screens what enters the request, what the hooks enqueue is
            # recorded, so only that joins this request (see below).
            holds_outside_enqueues = ctx.deps.root_capability._screens_request_input  # pyright: ignore[reportPrivateUsage]
            with (
                capability_load_window(
                    run_context.pending_messages, continues_suspended=self._resume_suspended is not None
                ),
                _enqueue.recording_hook_enqueues(_enqueue.run_queue(run_context))
                if holds_outside_enqueues
                else nullcontext(None) as hook_enqueue_ids,
            ):
                # Every capability processes the history before any `before_model_request` runs, so a processor
                # sees persisted history, never what an earlier capability's hook added for this request only.
                # The processors see the request as it stands: its model, settings and parameters.
                history_context = replace(
                    run_context,
                    model=request_context.model,
                    _model_id=request_context.model_id,
                    model_settings=request_context.model_settings,
                    model_request_parameters=request_context.model_request_parameters,
                )
                request_context = await ctx.deps.root_capability._process_history_step(  # pyright: ignore[reportPrivateUsage]
                    history_context, request_context
                )
                processed_context = await ctx.deps.root_capability.before_model_request(run_context, request_context)
        finally:
            # Only the before-chain keeps the old write-back; wrap and after hooks get a request-only list.
            mirrored_messages.detach()
        # What `deliver_asap_messages` appends below lands after the request being prepared, so the resumed
        # request's position is counted against the history as the before-chain left it.
        persistent_messages_after_processing = len(ctx.state.message_history)
        # The drain capability ran ahead of the other hooks, so `'asap'` content a `before_model_request` hook
        # enqueued would wait for the next request. Delivering it now puts it in this request and in history with
        # one call, which is what a request-scoped reminder needs. With a capability that screens what enters the
        # request, only what the hooks enqueued themselves: content enqueued from outside while they ran (say, while an
        # input guardrail awaited its verdict) was never screened, so it waits for the next request, whose hooks see it.
        if not _enqueue.resumes_suspended_response(processed_context):
            processed_context = _enqueue.deliver_asap_messages(
                run_context, processed_context, enqueue_ids=hook_enqueue_ids
            )
        # Content enqueued during a tool call replaces the request it went into with a copy. Keep this node on the
        # copy, so what's recorded on its request below, like the instructions sent, lands in history.
        self.request = _enqueue.run_queue(run_context).request_in_history(self.request)

        # Preserve the object identity already held by outer wrappers while exposing the final
        # request produced by the before-chain. The lifecycle also continues with this original
        # object, retaining read-only dispatch fields such as `streaming`.
        original_request_context.model = processed_context.model
        self._step_state_dropped = request_state.dropped(processed_context.messages)
        # A rewrite key's latest statement a hook left out takes the earlier ones it replaced with it, so pruning
        # history can't send the model a value that was withdrawn or replaced since.
        original_request_context.messages = drop_state_a_hook_ended(
            list(processed_context.messages), ctx.state.message_history
        )
        original_request_context.model_settings = processed_context.model_settings
        original_request_context.model_request_parameters = processed_context.model_request_parameters
        original_request_context.model_id = processed_context.model_id
        request_context = original_request_context

        request_context.model_settings = request_context.model_settings or None
        if self._resume_suspended is None:
            await self._finish_new_request_step(
                ctx,
                run_context,
                request_context,
                persistent_messages_before_processing=persistent_messages_before_processing,
                persistent_messages_after_processing=persistent_messages_after_processing,
            )
        else:
            self._finish_resumed_step(ctx, request_context)

        self.last_request_context = original_request_context

        return request_context

    def _without_unloaded_native_tools(
        self, parameters: models.ModelRequestParameters, records: Sequence[_enqueue.CapabilityLoadRecord]
    ) -> models.ModelRequestParameters:
        """`parameters` without the native tools of the capabilities `records` unload, which other attempts also drop.

        The step resolved them while the capability was still loaded, ahead of the hook that unloaded it. A native tool
        runs on the provider's side, where no call can be refused, so the request that unloads its capability is the
        last one to declare it.
        """
        unloaded = {
            capability_id
            for record in records
            if isinstance(record, _messages.CapabilityLoadDeltaPart)
            for capability_id in record.unloaded
        }
        owned = [
            (factory, tool)
            for factory, tool in self._native_tool_factories
            if native_tool_capability_id(factory) in unloaded
        ]
        if not owned:
            return parameters
        self._native_tool_factories[:] = [pair for pair in self._native_tool_factories if pair not in owned]
        dropped = [tool for _, tool in owned if tool is not None]
        return replace(
            parameters, native_tools=[tool for tool in parameters.native_tools if not any(tool is d for d in dropped)]
        )

    async def _deactivate_and_refresh_settings(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        request_context: ModelRequestContext,
        records: Sequence[_enqueue.CapabilityLoadRecord],
    ) -> None:
        """Deactivate unloaded capabilities and resolve settings again, keeping what the hooks changed.

        The step merged them while the capability was still loaded, ahead of the hook that unloaded it, so they still
        carry what it contributed, such as an `extra_headers` entry with its credentials. What a hook set or removed
        on top of the step's settings is applied to the new ones, as for an attempt at another model.
        """
        if not _unloads_any(records):
            return
        _refresh_loaded_capability_ids(ctx)
        await _deactivate_unloads(run_context, records)
        previous = self._step_model_settings
        final: dict[str, Any] = dict(request_context.model_settings or {})
        resolved: dict[str, Any] = dict(previous.merged or {})
        self._step_model_settings = ctx.deps.get_model_settings(run_context)
        settings = _with_hook_changes(resolved, final, dict(self._step_model_settings.merged or {}))
        request_context.model_settings = _copy_settings(cast(ModelSettings, settings)) or None
        run_context.model_settings = request_context.model_settings or ModelSettings()

    async def _finish_new_request_step(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        request_context: ModelRequestContext,
        *,
        persistent_messages_before_processing: int,
        persistent_messages_after_processing: int,
    ) -> None:
        """Check the request the before-chain left, and record what it carries on it and in history."""
        messages = request_context.messages
        if not messages:
            raise exceptions.UserError('Processed history cannot be empty.')

        if not isinstance(messages[-1], _messages.ModelRequest):
            raise exceptions.UserError('Processed history must end with a `ModelRequest`.')

        # Fill in framework metadata the history processors may have left unset on a new `ModelRequest`.
        fill_run_metadata(messages[-1], run_id=ctx.state.run_id, conversation_id=ctx.state.conversation_id)
        if ctx.state.message_history and isinstance(
            persistent_request := ctx.state.message_history[-1], _messages.ModelRequest
        ):
            fill_run_metadata(
                persistent_request,
                run_id=ctx.state.run_id,
                conversation_id=ctx.state.conversation_id,
            )

        # Loads a `before_model_request` hook made from code go on this request, ahead of the instructions
        # resolved below, so the request states the capabilities' instructions as after any other load.
        loads = _enqueue.run_queue(run_context).pop_capability_loads()
        if loads:
            await _record_prepared_tools_of_unloads(ctx, run_context, loads)
        # Capabilities the before-chain made active, from code or by a history processor: their toolsets waited.
        await self._admit_loaded_capabilities(ctx, loads, request_context)
        if loads:
            loads = _with_reveals(loads, _load_reveals(ctx, loads))
            parts = with_unload_withdrawals(messages, loads)
            _keep_code_loads_apart(ctx, messages)
            for target in _history_recording_targets(ctx, messages):
                target.parts = [*target.parts, *parts]
            self._capability_load_records.extend(loads)
            request_context.model_request_parameters = self._without_unloaded_native_tools(
                request_context.model_request_parameters, loads
            )
            await self._deactivate_and_refresh_settings(ctx, run_context, request_context, loads)
        self._emit_capability_load_records(ctx)
        # Diff the tools this request will actually carry — after the hooks, which may have changed them —
        # and record newcomers where both this request and the persisted history will carry them.
        request_context.model_request_parameters = _record_tool_population_changes(
            ctx, request_context.model_request_parameters, messages, _history_recording_targets(ctx, messages)
        )

        await self._record_instructions_and_settings(
            ctx, run_context, request_context, withdraw_unloaded_state=_unloads_any(loads)
        )

        if self.is_resuming_without_prompt:
            # No separate user-prompt request this run: the trailing request that arrived via
            # `message_history` *is* the request being sent, so it's prior context, not new. Track it
            # two ways so `_first_new_message_index` can exclude it however capabilities/processors
            # mutate the list: by object (identity/value, survives reordering and removal) and by
            # position (survives an in-place rebuild that changes its fields).
            ctx.deps.resumed_request = self.request
            ctx.deps.resumed_request_index = _resumed_request_index(
                ctx.state.message_history[:persistent_messages_after_processing], self.request
            )
        elif ctx.deps.resumed_request_index is not None:
            # Later steps (e.g. a tool-call loop) may prepend/truncate/rebuild messages ahead of the
            # resumed request, shifting it. Translate the pinned index by the net count change; drop
            # it (falling back to object/value matching, then run_id) if processing removed the
            # resumed request itself. The object reference is left untouched — it points at the request
            # as the resuming step left it, so identity/value matching keeps working across steps.
            shifted = ctx.deps.resumed_request_index - (
                persistent_messages_before_processing - persistent_messages_after_processing
            )
            ctx.deps.resumed_request_index = shifted if shifted >= 0 else None

        # The before-chain may have added or removed `load_capability` exchanges in the persistent
        # history, which is what the rest of the step reads availability from. Refresh so the
        # execution gate agrees with the reveal state `_with_outgoing_reveal_state` derives per
        # attempt; `ToolManager.for_run_step` re-resolves off this set at dispatch, so a capability
        # that became active here still governs its own tools through `prepare_tools`.
        _refresh_loaded_capability_ids(ctx)

        ctx.deps.new_message_index = _first_new_message_index(
            ctx.state.message_history,
            ctx.state.run_id,
            resumed_request=ctx.deps.resumed_request,
            resumed_request_index=ctx.deps.resumed_request_index,
        )
        self._track_resumed_request(ctx)

    async def _admit_loaded_capabilities(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        loads: list[_enqueue.CapabilityLoadRecord],
        request_context: ModelRequestContext,
    ) -> None:
        """Make the capabilities the `before_model_request` chain loaded part of the request being prepared.

        The step resolved its tools before the chain ran, when those capabilities were inactive and their toolsets
        waited. Resolving them again enters the toolsets, and the tools they list join the request's parameters. A
        toolset that can't be entered raises here, where the load is applied.

        `loads` are the loads from code the chain queued, not in history yet; a history processor's are in
        `request_context.messages`.
        """
        loaded = {
            capability_id
            for record in loads
            if isinstance(record, _messages.CapabilityLoadDeltaPart)
            for capability_id in record.loaded
        } | registered_loaded_capability_ids(request_context.messages, ctx.deps.capabilities)
        newly_active = (loaded & ctx.deps.capabilities.keys()) - (
            ctx.deps.tool_manager.resolved_capability_ids or frozenset()
        )
        if not newly_active:
            return
        ctx.deps.loaded_capability_ids.update(newly_active)
        run_context = replace(
            build_run_context(ctx),
            retry=ctx.state.output_retries_used,
            max_retries=ctx.deps.tool_manager.default_max_retries,
        )
        # Only the tools the load revealed are added: a tool the chain dropped from the request stays dropped.
        before_load = {tool_def.name for tool_def in ctx.deps.tool_manager.tool_defs}
        ctx.deps.tool_manager = await ctx.deps.tool_manager.for_run_step(run_context)
        await activate_capabilities(run_context)
        parameters = request_context.model_request_parameters
        admitted = [
            tool_def
            for tool_def in ctx.deps.tool_manager.tool_defs
            if tool_def.kind != 'output' and tool_def.name not in before_load
        ]
        request_context.model_request_parameters = replace(
            parameters, function_tools=[*parameters.function_tools, *admitted]
        )

    def _finish_resumed_step(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        request_context: ModelRequestContext,
    ) -> None:
        """Check the suspended response the before-chain left, and set up the history its continuation resumes."""
        messages = request_context.messages
        if not (
            messages
            and isinstance(suspended := messages[-1], _messages.ModelResponse)
            and suspended.state == 'suspended'
        ):
            raise exceptions.UserError('Processed history must end with a suspended `ModelResponse` to resume.')

        # A continuation completes a turn the provider already has, so nothing is appended to it.
        request_context.model_request_parameters = _record_tool_population_changes(
            ctx, request_context.model_request_parameters, messages, ()
        )

        # A processor may have deliberately rewritten persistent history from the request
        # view, putting the suspended continuation seed back at the tail. Trim the live
        # persistent history, never `request_context.messages`: request-only hook changes
        # must not cross the persistence boundary during resume bookkeeping.
        persistent_messages = ctx.state.message_history
        if (
            persistent_messages
            and isinstance(persistent_tail := persistent_messages[-1], _messages.ModelResponse)
            and persistent_tail.state == 'suspended'
        ):
            _set_resumed_history(ctx, persistent_messages[:-1])
        else:
            _set_resumed_history(ctx, persistent_messages)

        # Same reason as in `_finish_new_request_step`: processing may have changed which capabilities
        # the durable history shows as loaded, and the tool calls this continuation comes back
        # with are dispatched against that history.
        _refresh_loaded_capability_ids(ctx)

        instructions_target = _get_history_instructions_source(ctx.state.message_history) or ctx.deps.resumed_request
        if instructions_target is not None:
            _apply_instruction_parts(
                instructions_target,
                request_context.model_request_parameters.instruction_parts,
                ctx.state.message_history,
            )

    def _track_resumed_request(self, ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]]) -> None:
        """On the step that resumes from history, track the resumed request as the before-chain left it.

        A rebuild on this step, like system-prompt reinjection's, replaces the request with a new object, which
        later steps could otherwise only find by the parts it kept or its position, and a position only follows
        changes ahead of it.
        """
        # On this step the pinned position is in the history the before-chain left, and only `'asap'` content is
        # added after that, so a non-zero index is always one past the request located by identity, value or position.
        index = ctx.deps.new_message_index
        if (
            self.is_resuming_without_prompt
            and index > 0
            and isinstance(located := ctx.state.message_history[index - 1], _messages.ModelRequest)
        ):
            ctx.deps.resumed_request = located

    def _loaded_block_authorities(
        self, ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]]
    ) -> dict[str, _messages.Authority]:
        """The authority each block a load in history names is stated at: its capability's, lowered to its block's.

        A load comes from history, which a client can write, so one naming a block below operator authority, such as a
        tool gate's catalog, which may not be a capability's at all, never states it above the authority it has. A
        loaded capability's block that carries its gate's catalog is stated no higher than the catalog's definitions.
        """
        authorities: dict[str, _messages.Authority] = {
            capability_id: capability._effective_authority  # pyright: ignore[reportPrivateUsage]
            for capability_id, capability in ctx.deps.capabilities.items()
        }
        for block_id, authority in [*self._lowered_authorities.items(), *self._loaded_catalog_authorities.items()]:
            authorities[block_id] = _messages._lower_authority(authorities.get(block_id, authority), authority)  # pyright: ignore[reportPrivateUsage]
        return authorities

    async def _resolve_lowered_blocks_of_changed_gates(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        loaded: Collection[str],
    ) -> list[_messages.InstructionPart]:
        """Resolve again the lowered blocks held back by a deferred group whose load changed since they were resolved.

        Returns the parts of those blocks that were resolved before. The other blocks stay as they were, so a hook's
        edits to them aren't discarded.
        """
        loaded_gates = self._lowered_gate_ids.keys() & loaded
        if loaded_gates == self._lowered_loaded_gates:
            return []
        held_blocks = {
            block_id
            for gate_id in loaded_gates ^ self._lowered_loaded_gates
            for block_id in self._lowered_gate_ids[gate_id]
        }
        lowered_parts, self._lowered_authorities, _, self._loaded_catalog_authorities = await _get_lowered_instructions(
            ctx, run_context, loaded, only=held_blocks
        )
        replaced_parts = [part for block_id in lowered_parts for part in self._resolved_loaded_parts.get(block_id, [])]
        self._resolved_loaded_parts |= lowered_parts
        self._lowered_loaded_gates = loaded_gates
        return replaced_parts

    async def _record_instructions_and_settings(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        request_context: ModelRequestContext,
        *,
        withdraw_unloaded_state: bool,
    ) -> None:
        """Record the instructions and model settings the request is sent on the request that records the step.

        Keeps how they were recorded in `_step_recording`, so an attempt at another model can record its own instead.
        `withdraw_unloaded_state` is whether the hooks unloaded a capability, whose keys are withdrawn with the rest.
        """
        messages = request_context.messages
        # Instruction parts are request configuration, but the message recording the current step
        # must still reflect what was sent. Recorded as the before-chain left them: what
        # `prepare_model_request` changes for one attempt stays out of history. Append-on-change blocks are
        # resolved against the processed history: only a baseline that survived processing can anchor the
        # prefix.
        # Loaded capabilities' instructions reach the model through history: changes to them are appended
        # after the prefix's, and they leave the parts the model is sent.
        loaded = LoadedInstructionValues.of(messages, host_only=host_only_capability_ids(ctx.deps.capabilities)).values
        # A hook that added a `load_capability` exchange loaded a capability after the instructions were
        # resolved. Its instructions are resolved now, so they're stated on the request that reveals its tools.
        self._resolved_loaded_parts |= await _get_loaded_instructions(
            ctx,
            run_context,
            [capability_id for capability_id in loaded if capability_id not in self._resolved_loaded_parts],
        )
        # What a deferred group's members state waits on the processed history loading the group, whichever way it got
        # there: a hook that loaded it adds its members' instructions, and a history processor that dropped its load
        # takes them away. A block that's no longer stated stays resolved, so a part a hook saw of it isn't left in the
        # prefix.
        # What the hooks were shown of a block that's resolved again: they no longer stand for it.
        replaced_parts = await self._resolve_lowered_blocks_of_changed_gates(ctx, run_context, loaded.keys())
        # The blocks delivered through history: the loaded capabilities', then those below operator authority.
        loaded_capability_ids = [*loaded, *self._lowered_authorities]
        hook_parameters = request_context.model_request_parameters
        resolved_loaded_parts = [part for parts in self._resolved_loaded_parts.values() for part in parts]
        prefix_parts, loaded_parts = _split_loaded_instruction_parts(
            replace(
                hook_parameters,
                instruction_parts=None
                if hook_parameters.instruction_parts is None
                else [part for part in hook_parameters.instruction_parts if part not in replaced_parts],
            ),
            resolved_loaded_parts,
            loaded_capability_ids,
        )
        recording_targets = _history_recording_targets(ctx, messages)
        # Before the instruction changes, which are recorded from where each target's parts end now.
        emptied = record_enqueued_state(
            messages,
            recording_targets,
            self._step_state[0],
            self._step_state_records,
            self._step_earlier_state_records,
            _enqueue.run_queue(run_context).take_delivered(),
        )
        # A request the queue delivered that held only state, now recorded on the targets, carries nothing else.
        _drop_requests(ctx, messages, emptied)
        # A key whose latest statement the hooks dropped with its request is stated again, as after a compaction.
        restate_state_hooks_dropped(messages, recording_targets, self._step_state_dropped)
        if withdraw_unloaded_state:
            _withdraw_unloaded_state(ctx, run_context, recording_targets)
        instructions_before = {id(target): target.instructions for target in [*recording_targets, self.request]}
        starts = [len(target.parts) for target in recording_targets]
        # Compared by value, as a hook may return the parts it was given in a new list.
        hook_kept_parts = hook_parameters.instruction_parts == self._step_request_instruction_parts
        # Parts a hook changed can't be recorded again for an attempt at another model, so they keep the window rule
        # every model can read.
        rewrites_outside_prefix = (
            hook_kept_parts and request_context.model._rewrite_instructions_outside_prefix  # pyright: ignore[reportPrivateUsage]
        )
        block_authorities = self._loaded_block_authorities(ctx)
        # A lowered capability whose text the prefix carries in the operator's voice opens a new window without it.
        lowered = owned_instruction_sources(
            ctx.deps.tool_manager.toolset,
            lowered_capability_ids(
                block_id for block_id, authority in block_authorities.items() if authority != 'operator'
            ),
        )
        request_context.model_request_parameters = withhold_unowned_toolset_ids(
            replace(
                hook_parameters,
                instruction_parts=update_instruction_history(
                    messages,
                    prefix_parts,
                    recording_targets,
                    removed=self._step_removed_instruction_ids,
                    rewrites_outside_prefix=rewrites_outside_prefix,
                    lowered=lowered,
                ),
                instruction_visibility=None,
            ),
            prefix_parts,
        )
        instruction_records = [target.parts[start:] for target, start in zip(recording_targets, starts)]
        update_loaded_instruction_history(
            messages,
            loaded_parts,
            recording_targets,
            history=ctx.state.message_history,
            # This also skips withdrawing the block of a capability that isn't deferred itself but sits in deferred
            # groups that are all host-only, when a stale `load_capability` exchange named its own id: a compaction
            # can then state that block again. Acceptable: uncompacted, the block was in history all along, and the
            # loader never answered such an id as a load, so no history a run recorded holds that exchange.
            keep_without_parts={
                capability_id
                for capability_id, capability in ctx.deps.capabilities.items()
                if capability.defer_loading is not True
            },
            authorities=block_authorities,
        )
        update_lowered_instruction_history(
            messages, loaded_parts, self._lowered_authorities, recording_targets, loaded=loaded
        )
        _record_capability_unloads(ctx, recording_targets)
        # A hook that rewrote the history (`ctx.messages[:] = ...`) with a copy of this request left
        # `self.request` out of it, so the instructions sent are recorded where the history now holds them.
        instruction_targets = (
            [self.request]
            if any(message is self.request for message in ctx.state.message_history)
            else recording_targets
        )
        for target in instruction_targets:
            _apply_instruction_parts(
                target, request_context.model_request_parameters.instruction_parts, ctx.state.message_history
            )
        settings_starts = [len(target.parts) for target in recording_targets]
        effort = _record_model_settings_changes(
            ctx, request_context.model, request_context.model_settings, messages, recording_targets
        )
        self._step_recording = _StepRecording(
            messages=messages,
            targets=recording_targets,
            instruction_targets=instruction_targets,
            starts=starts,
            instructions=[instructions_before[id(target)] for target in [*recording_targets, *instruction_targets]],
            parameters=hook_parameters if hook_kept_parts else None,
            loaded_parts=self._step_loaded_parts,
            resolved_loaded_parts=resolved_loaded_parts,
            loaded_capability_ids=loaded_capability_ids,
            instruction_records=instruction_records,
            settings_records=[target.parts[start:] for target, start in zip(recording_targets, settings_starts)],
            resolved=self._step_instruction_parts,
            removed=self._step_removed_instruction_ids,
            sent=request_context.model_request_parameters.instruction_parts,
            effort=effort,
            rewrites_outside_prefix=rewrites_outside_prefix,
            lowered=lowered,
        )

    async def _prepare_for_attempt_model(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        request_context: ModelRequestContext,
        baseline: _AttemptBaseline,
    ) -> None:
        """Resolve the instructions and model settings again for an attempt at another model than the step's.

        The agent and capabilities may tailor them to `ctx.model`, so what they resolved for the step's model may not
        be what another model should be sent, like when `ModelFallback` moves the request on. The toolsets'
        instructions are the step's (see `_resolve_step_instructions`). Only the instructions and model settings see
        the model serving the attempt as `ctx.model`; to everything else,
        `RunContext.model` stays the step's model. A `before_model_request` hook's changes to the settings still
        apply on top, and instruction parts a hook changed are kept as the hook left them. History records what
        the attempt was sent, so the accepted attempt's instructions and settings are the ones in history.
        """
        recording = self._step_recording
        if unwrap_model(request_context.model) is unwrap_model(baseline.model):
            if recording is not None and self._recorded_for_other_model:
                # Back at the step's model after an attempt at another: record what the step resolved for it again.
                recording.record(
                    ctx,
                    request_context.model,
                    request_context.model_settings,
                    self._step_instruction_parts,
                    self._step_removed_instruction_ids,
                )
                self._recorded_for_other_model = False
            return
        attempt_context = _attempt_run_context(run_context, request_context)
        # A resumed suspended response is continued with the instructions it was sent (see `_prepare_resume_request`),
        # and instruction parts a hook changed stay as it left them.
        resolve_instructions = recording is not None and recording.parameters is not None
        resolved, removed = (
            await self._resolve_step_instructions(ctx, attempt_context, for_attempt=True)
            if resolve_instructions
            else (None, frozenset[_messages.InstructionId]())
        )
        request_context.model_settings = _copy_settings(
            baseline.with_hook_changes(ctx.deps.get_model_settings(attempt_context).layered)
        )
        if recording is None:
            return
        recording.record(ctx, request_context.model, request_context.model_settings, resolved, removed)
        self._recorded_for_other_model = True
        if resolve_instructions:
            # Explicitly none rather than unset: unset parts make the model fall back to the instructions recorded
            # on the request it's sent, which may be the step model's. A copy, like `restore` makes, so a hook editing
            # them in place for one attempt doesn't change the next attempt's.
            request_context.model_request_parameters = withhold_unowned_toolset_ids(
                replace(
                    request_context.model_request_parameters,
                    instruction_parts=_copy_instruction_parts(recording.sent or []),
                ),
                resolved,
            )

    async def _prepare_and_compact_attempt(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        request_context: ModelRequestContext,
    ) -> tuple[ModelRequestContext, models.Model, _AttemptCompaction, _PreparedAttempt]:
        """Prepare one attempt at the request for the model that is about to serve it.

        Everything here depends on `request_context.model`, so it runs again for every attempt
        (see [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest]) rather than once per
        request step. The caller restores the post-`before_model_request` request first, so an
        attempt never inherits preparation done for a different model.

        Returns the prepared request, whose model is wrapped by the capabilities'
        [`get_wrapper_model`][pydantic_ai.capabilities.AbstractCapability.get_wrapper_model], the model the
        `prepare_model_request` hooks picked, without those wrappers, which a further attempt starts from, and
        what the `compact_history` hooks did for this attempt, which the caller commits or discards with it, and the
        request as the `prepare_model_request` hooks left it, which a retry after a context overflow starts from. When
        compacting failed, the rest of the preparation is skipped: the attempt fails with that error.

        When a `prepare_model_request` hook replaces the resumed request in history in place, the replacement becomes
        the tracked resumed request that `_first_new_message_index` locates on later steps.
        """
        root_capability = ctx.deps.root_capability
        # Before the `prepare_model_request` hooks, which may do I/O, and again after them, before compacting, counting
        # tokens or sending the attempt, which may all call a model.
        await ctx.deps.cancellation.deliver_requested()
        history = ctx.state.message_history
        resumed = ctx.deps.resumed_request
        position = next((i for i, m in enumerate(history) if m is resumed), None) if resumed is not None else None
        length = len(history)
        try:
            processed_context = await root_capability.prepare_model_request(run_context, request_context)
        finally:
            # A hook can put another request in the resumed request's place through `ctx.messages`, like the copy
            # `FileUnderstanding` makes to record a description, even on an attempt a later hook retries. Track it, so
            # identity keeps finding the request in that place on later steps, which is where the pinned position
            # points. Only in place: with a count change, the request may no longer be there.
            if (
                position is not None
                and len(history) == length
                and not any(m is resumed for m in history)
                and isinstance(replacement := history[position], _messages.ModelRequest)
            ):
                ctx.deps.resumed_request = replacement
        _raise_if_output_submitted(ctx)
        await ctx.deps.cancellation.deliver_requested()
        # Like the before-chain, a hook may return a copy: keep the object outer wrappers hold.
        attempt_model = processed_context.model
        request_context.model = attempt_model
        request_context.messages = list(processed_context.messages)
        request_context._hooked_messages = list(request_context.messages)  # pyright: ignore[reportPrivateUsage]
        request_context.model_settings = processed_context.model_settings or None
        request_context.model_request_parameters = processed_context.model_request_parameters
        request_context.model_id = processed_context.model_id
        prepared = _PreparedAttempt.capture(request_context)

        # After the whole `prepare_model_request` chain, so it's for the model serving this attempt, after a sticky
        # or pinned redirect and as durability left it, and before the batch wrapper and token counting. The caller
        # resolved that model's instructions and settings first (`_prepare_for_attempt_model`), so the conversation
        # request a handler compacts with is the one this model is sent.
        # For this attempt's model already, in case compacting fails and an error hook recovers without sending it:
        # `_prepare_attempt` replaces them with the wrapped model when it is sent.
        self._serving_model = prepared.model
        self._serving_model_id = prepared.model_id or prepared.model.model_id
        self._serving_attempt = request_context.attempt
        compaction = _AttemptCompaction(recording=self._step_recording)
        await self._compact_attempt(ctx, run_context, request_context, prepared, compaction)
        if ctx.deps.compaction_only and compaction.error is None:
            # Nothing is sent, so the compaction is kept now. One that failed is the attempt's error, which the error
            # hooks and fallback models act on as for any request, before the next attempt compacts again.
            compaction.commit(ctx)
            raise _Compacted
        if compaction.error is None:
            compaction.restore(request_context, prepared)
            try:
                await self._prepare_attempt(ctx, run_context, request_context, prepared)
            except BaseException:
                # Like an attempt that fails once sent: history keeps nothing this unsent compaction recorded.
                compaction.discard(request_context)
                raise
        return request_context, attempt_model, compaction, prepared

    async def _prepare_attempt(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        request_context: ModelRequestContext,
        prepared: _PreparedAttempt,
    ) -> None:
        """Prepare the attempt for sending: model wrappers, the model's message preparation and token counting.

        `request_context` is the request as the `prepare_model_request` hooks left it, with its compaction applied;
        `prepared` is the model they picked, before those wrappers.
        """
        root_capability = ctx.deps.root_capability

        # After `prepare_model_request`, so capability model wrappers apply to the model serving this attempt, including
        # one a hook moved the request to, like `ModelFallback`'s next candidate.
        wrappers: list[tuple[models.Model, models.Model]] = []

        def wrap(model: models.Model) -> models.Model:
            if (wrapper := root_capability.get_wrapper_model(model)) is None:
                return model
            wrappers.append((wrapper, model))
            return wrapper

        request_context.model = prepared.model._with_serving_wrapper(wrap)  # pyright: ignore[reportPrivateUsage]
        self._serving_model = request_context.model
        self._serving_model_id = prepared.model_id or prepared.model.model_id
        # The wrapper is entered around each call it serves for this attempt, like a model passed to the agent is
        # around a run. One applied on this side of a durable unit only answers questions like `continuation_delay`,
        # and the unit enters the one that sends the request.
        request_context._serving_wrapper = next(  # pyright: ignore[reportPrivateUsage]
            (wrapped for wrapped in wrappers if wrapped[0] is request_context.model), None
        )

        model = request_context.model
        messages = request_context.messages
        model_settings = request_context.model_settings
        self._inferred_output_params = _inferred_output_params(request_context.model_request_parameters)
        # Per attempt, since the default output mode a request keeps is that of the model serving it.
        model_request_parameters = models._with_framing_announcement(  # pyright: ignore[reportPrivateUsage]
            _with_unforced_tool_choice(
                ctx.state,
                model,
                _keep_default_output_mode(ctx.state, model, model_settings, request_context.model_request_parameters),
            ),
            model_settings,
        )
        request_context.model_request_parameters = model_request_parameters

        run_context.model_settings = model_settings

        # A resumed step continues a suspended response, until an attempt at that fails and it's rewound.
        resuming = (
            bool(messages) and isinstance(last := messages[-1], _messages.ModelResponse) and last.state == 'suspended'
        )
        if not resuming:
            # Normalize consecutive trailing requests for model adapters without changing stored history.
            messages = _clean_message_history(list(messages), repair_last_response=True)
            model_request_parameters = _with_outgoing_reveal_state(
                model_request_parameters, messages, host_only=host_only_capability_ids(run_context.capabilities)
            )
            request_context.model_request_parameters = model_request_parameters
            adapted = model.prepare_messages(messages, model_request_parameters)
            # This pass folds a `ModelRequest` that `prepare_messages` inserted into the request ahead of
            # it, behind that request's `CachePoint`, so an inserted message isn't guaranteed to reach the
            # wire as a turn of its own. A rewrite that needs its own turn belongs in the adapter, where
            # the rendered position is known (see the carried reasoning in
            # `AnthropicModel._append_model_response_turns`).
            messages = (
                _clean_message_history(adapted, repair_last_response=True) if adapted is not messages else adapted
            )
            request_context.messages = messages
            await self._check_counted_tokens(ctx, run_context, request_context)
        else:
            model_request_parameters = _with_outgoing_reveal_state(
                model_request_parameters, list(messages), host_only=host_only_capability_ids(run_context.capabilities)
            )
            request_context.model_request_parameters = model_request_parameters
            if _continuation_needs_prepare(messages):
                # Projection can split a foreign native tool-search exchange into a trailing
                # `ModelRequest` next to an existing one. Only merge: the suspended tail is the live
                # frontier, so its tool calls must not get synthesized returns.
                messages = _merge_consecutive_messages(model.prepare_messages(list(messages), model_request_parameters))
                request_context.messages = messages

        # The limits were checked at the start of the step, before the first attempt. A later attempt is checked
        # against token and cost limits again: an earlier attempt's rejected response has been counted since.
        if request_context.attempt > 1:
            ctx.deps.usage_limits.check_tokens(ctx.state.usage)
            ctx.deps.usage_limits.check_cost(ctx.state.usage, warn_if_cost_unavailable=False)

        ctx.state.last_max_tokens = model_settings.get('max_tokens') if model_settings else None
        ctx.state.last_model_request_parameters = model_request_parameters

        self.last_request_context = request_context

    async def _check_counted_tokens(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        request_context: ModelRequestContext,
    ) -> None:
        """With `count_tokens_before_request`, count the request's input tokens and check the limits against them."""
        if not ctx.deps.usage_limits.count_tokens_before_request:
            return
        model = request_context.model
        messages = request_context.messages
        # Copy to avoid modifying the original usage object with the counted usage.
        usage = deepcopy(ctx.state.usage)
        outgoing_request = next(
            message for message in reversed(messages) if isinstance(message, _messages.ModelRequest)
        )
        raw_outgoing_namespace_before = (outgoing_request.metadata or {}).get(_PYDANTIC_AI_METADATA_KEY)
        outgoing_namespace_before: dict[str, Any] = (
            dict(raw_outgoing_namespace_before) if is_str_dict(raw_outgoing_namespace_before) else {}
        )
        # The request this counts warns about ignored settings when it's sent.
        with set_current_run_context(run_context), suppress_unsupported_setting_warnings():
            counted_usage = await model.count_tokens(
                messages, request_context.model_settings, request_context.model_request_parameters
            )
        _copy_counted_metadata_to_history(outgoing_request, outgoing_namespace_before, ctx.state.message_history)
        # Price this request's input tokens so the accumulated cost reflects them. Output tokens don't
        # exist yet, so this is a lower bound: it only catches a request whose input alone exceeds the limit.
        counted_price = best_effort_price(
            counted_usage,
            model_name=model.model_name,
            provider_api_url=model.base_url,
            provider_name=model.system,
            pricing_provider=model._pricing_provider_stamp,  # pyright: ignore[reportPrivateUsage]
        )
        counted_usage.cost = counted_price.total_price if counted_price is not None else None
        usage.incr(counted_usage)  # usage-attribution: a deepcopy, to check a limit before the request
        ctx.deps.usage_limits.check_per_request_input_tokens(counted_usage.input_tokens)
        # The step-start check in `_prepare_request` ran before this request's tokens were counted.
        assert self._request_reservation is not None
        self._request_reservation.check(ctx.deps.usage_limits, usage)

    async def _compact_attempt(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        request_context: ModelRequestContext,
        prepared: _PreparedAttempt,
        compaction: _AttemptCompaction,
        *,
        overflow: bool = False,
    ) -> None:
        """Run the `compact_history` hooks for this attempt, if compaction was requested, into `compaction`.

        See [`RunContext.request_compaction`][pydantic_ai.tools.RunContext.request_compaction]. The events, the checks
        on the result and its usage are core's, so they hold whichever capability compacted. With `overflow`, the
        model rejected the attempt for exceeding its context window, so it's compacted whether or not that was
        requested, with reason `'context_overflow'`.
        """
        requests = ctx.state.compaction_requests
        pending = requests.requested
        requested = (
            RequestedCompaction(reason='context_overflow', focus=pending.focus if pending is not None else None)
            if overflow
            else pending
        )
        # A continuation completes a turn the provider already has, so it can't be sent a different history. That
        # also covers a batch request waiting for its batch's result: it's a suspended response the step resumes.
        if requested is None or resumed_response(prepared.messages) is not None:
            return
        root = ctx.deps.root_capability
        if not _can_serve(root, run_context, requested):
            # Nothing could serve it, so no compaction starts: a start event would never be followed by an end.
            # An overflow only gets here when a hook can run (see `_overflow_retry`), and any capability may
            # serve it, so this is a pending request.
            assert pending is not None
            requests.drop_unserved(pending)
            return
        # Made from the persistent history as this request shows it, without what only this request adds, so nothing
        # request-only reaches the history through the compaction. See `CompactionView`.
        view = CompactionView.of(ctx.state.message_history, prepared.messages)
        history = view.history
        # Before the batch wrapper is applied, so a compaction call is never batched: a pending compaction is
        # nothing the history could hold. Under durable execution it's the model durability wrapped, which runs a
        # compaction call as a durable model operation whose model isn't wrapped for serving either.
        model = prepared.model
        tokens_before = _latest_context_tokens(history)
        start = _messages.CompactionStartEvent(
            reason=requested.reason,
            focus=requested.focus,
            model_name=model.model_name,
            provider_name=model.system,
            messages_before=len(history),
            tokens_before=tokens_before,
        )
        await run_context._publish_event(start)  # pyright: ignore[reportPrivateUsage]
        if start.cancelled:
            if not overflow:
                requests.settle(requested)
            return

        compaction.requested = pending
        request = CompactionRequest(
            reason=requested.reason,
            focus=requested.focus,
            capabilities=requested.capabilities,
            fallback=requested.fallback,
            messages=list(view.messages),
            conversation_request=CompactionModelRequest(
                model=model, settings=prepared.model_settings, parameters=prepared.model_request_parameters
            ),
        )
        # Counted before the hooks run: holding a hook's in-place edit to the standing system prompt changes the history
        # it was given too, which would then no longer open with that prompt either.
        standing = _standing_prompt_count(view.messages)
        try:
            result = await root._compact_history_for(run_context, request)  # pyright: ignore[reportPrivateUsage]
        except exceptions.ModelAPIError as error:
            # A failed attempt, like an error from the model it's for, so `ModelFallback` can move on to another one.
            compaction.error = error
            return
        if result is None:
            return
        kept_from = _check_compaction_result(result, view.messages, standing)
        committed, committed_kept_from = _keep_capability_loads(
            run_context, history, view.committed(result.messages, kept_from), kept_from
        )
        sent, _ = _keep_capability_loads(run_context, view.view, view.sent(result.messages, kept_from), kept_from)
        holder = next(message for message in result.messages if result.part in message.parts)
        if isinstance(holder, _messages.ModelResponse) and all(
            isinstance(part, _messages.CompactionPart) for part in holder.parts
        ):
            # A response that is only a compaction leaves behind just its summary, not the history it was given, so
            # its context size is the summary's: a size trigger reading it doesn't fire again straight away.
            mark_context_input_tokens(holder, 0)
        record_state_after_compaction(history, view.messages, sent, committed)
        compaction.result = result
        compaction.committed = committed
        compaction.sent = sent
        # Where the part is in what's committed: the end event reports it before the commit, which writes this history
        # at the start of the run's, so the position holds after it too.
        position = _part_position(committed, result.part)
        _mark_kept_responses(committed, position.message_index)
        compaction.size = await _compacted_size(
            run_context,
            committed,
            position.message_index,
            sends=not ctx.deps.compaction_only,
        )
        if compaction.size is not None:
            # Before it's sent, so the sent request and the history agree; a discarded attempt removes it again.
            mark_compacted_size(*compaction.size)
        compaction.record = record = _messages.CompactionRecord(
            part=result.part,
            handler=result.handler,
            reason=requested.reason,
            model_name=model.model_name,
            provider_name=model.system,
            messages_before=len(history),
            messages_after=len(committed),
            kept_from=committed_kept_from,
            part_message_index=position.message_index,
            part_index=position.part_index,
            replaced=history,
            metadata=result.metadata,
        )
        # Committed at the provider boundary, like a response: billed whether or not the attempt is accepted.
        compaction.billed = _messages.ModelResponse(
            parts=[result.part],
            usage=result.usage,
            model_name=model.model_name,
            provider_name=model.system,
            provider_url=model.base_url,
            pricing_provider=model._pricing_provider_stamp,  # pyright: ignore[reportPrivateUsage]
            timestamp=_compaction_timestamp(holder, self.request),
        )
        self._record_response_usage(ctx, compaction.billed, request_context=request_context)
        # Before the request is sent, like the check a later attempt gets for an earlier one's rejected response.
        ctx.deps.usage_limits.check_tokens(ctx.state.usage)
        ctx.deps.usage_limits.check_cost(ctx.state.usage, warn_if_cost_unavailable=False)
        await run_context._publish_event(  # pyright: ignore[reportPrivateUsage]
            _messages.CompactionEndEvent(
                # The same object `AgentRunResult.compactions` lists once the attempt is kept.
                record=record,
                tokens_before=tokens_before,
                summary_tokens=result.usage.output_tokens or None,
                usage=result.usage,
            )
        )

    async def _retry_overflow(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        request_context: ModelRequestContext,
        prepared: _PreparedAttempt,
        compaction: _AttemptCompaction,
        overflow: exceptions.ModelContextWindowExceededError,
    ) -> bool:
        """Compact an attempt the model rejected for exceeding its context window, to send it to the same model again.

        The attempt's own compaction, if any, is discarded for the new one. Returns whether there's a compacted
        request to send; when no capability compacted, the attempt is left as it was, to fail with the overflow. When
        compacting failed, that's noted on the overflow, which is still what the attempt failed with.
        """
        retry = _AttemptCompaction(recording=self._step_recording)
        await self._compact_attempt(ctx, run_context, request_context, prepared, retry, overflow=True)
        if retry.result is None:
            if retry.error is not None:
                overflow.add_note(f'Compacting the request to retry it failed: {retry.error!r}')
            return False
        compaction.discard(request_context)
        compaction.take(retry)
        compaction.restore(request_context, prepared)
        await self._prepare_attempt(ctx, run_context, request_context, prepared)
        return True

    async def _open_stream(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        request_context: ModelRequestContext,
        *,
        baseline: _AttemptBaseline,
        failed: _FailedAttempts,
        stream_stack: AsyncExitStack,
        handoff: _StreamHandoff,
    ) -> tuple[models.StreamedResponse, ModelRequestContext, float, _StreamAttempt]:
        """Open the stream for this request step, re-attempting while a hook asks for another attempt.

        When an `on_model_request_error` hook exists, each attempt's stream is primed before it's handed
        over: its first segment is opened and its first event pulled (then replayed). A failure to open
        it, or one the provider reports before any output, still reaches `on_model_request_error`, which
        can recover it, or raise [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest] to try
        again. Without such a hook, the stream opens lazily once the consumer iterates it. Once events
        have reached the consumer there is nothing to rewind, so a later failure propagates. Returns the open
        stream, the context of the attempt that produced it, the instant the request was issued, and the attempt.
        The attempts this loop moved on from are recorded in `failed`, which the request step keeps across the streams
        it hands over.
        """
        attempt: _StreamAttempt | None = None
        while True:
            if (
                attempt := await self._next_stream_attempt(ctx, run_context, request_context, baseline, failed, attempt)
            ) is None:
                continue
            attempt_model, compaction = attempt.model, attempt.compaction
            # After the before-chain and `prepare_model_request`, so the check applies to the model
            # actually being called (a hook or an earlier attempt may have swapped it).
            _ensure_model_supports_streaming(request_context.model)
            capture_model_request_span_context(request_context)
            # Stamp the request-issue instant so the instrumentation capability can record
            # `gen_ai.client.operation.time_to_first_chunk` (TTFT). `StreamedResponse` records
            # the first-chunk instant; the delta is the client-side time to first token.
            request_start = time.perf_counter()
            start = AttemptStart()
            attempt_stack = AsyncExitStack()
            opened: _ContinuationStreamedResponse | None = None
            try:
                compaction.raise_error()
                # `model_request_stream` stitches the (possibly suspended → complete) segments
                # into one continuous stream, so the whole chain is presented as a single
                # `AgentStream` and the model-request hooks wrap it once.
                await attempt_stack.enter_async_context(_serving_scope(request_context))
                sr = await attempt_stack.enter_async_context(
                    model_request_stream(
                        request_context.model,
                        request_context=request_context,
                        run_context=run_context,
                        return_pending=ctx.deps.output_schema.allows_pending_model_response,
                    )
                )
                opened = sr
                if attempt.retry_overflow is not None or self._recovers_failure_to_open(
                    ctx, run_context, request_context
                ):
                    # Only worth opening early when a failure to open can be acted on (a hook, a switch to Tool
                    # Output, or compacting a context overflow to send it again): otherwise the stream keeps opening
                    # lazily, once the consumer starts iterating it.
                    outcome: asyncio.Future[Exception | None] = asyncio.get_running_loop().create_future()
                    handoff.offers.put_nowait(_StreamOffer(sr, outcome))
                    if (error := await outcome) is not None:
                        raise error
            except BaseException as e:
                await attempt_stack.aclose()
                _record_carried_attempts(ctx, request_context, e)
                # A stream the consumer stopped while it was primed is committed by the consuming task, billed usage
                # included, so only a failure records it here.
                billed = self._record_primed_usage(ctx, request_context, e, opened)
                # Cancellation and control flow aren't failures to open for the error hooks to handle.
                if not isinstance(e, Exception) or isinstance(e, (exceptions.ModelRetry, exceptions.RetryModelRequest)):
                    compaction.discard(request_context)
                    raise
                # Before the error hooks see it, as for a request that isn't streamed.
                if await attempt.resend_overflowed(e, billed=billed):
                    continue
                try:
                    recovered = await self._recover_model_request_error(
                        ctx, run_context, request_context, e, failed, start
                    )
                except exceptions.RetryModelRequest as retry:
                    compaction.discard(request_context)
                    # The next attempt is wrapped afresh, for whichever model serves it.
                    request_context.model = attempt_model
                    request_context._serving_wrapper = None  # pyright: ignore[reportPrivateUsage]
                    baseline.rewind_suspended()
                    await self._start_next_attempt(ctx, request_context, retry)
                    continue
                except Exception as error:
                    compaction.discard(request_context)
                    handoff.open_error = error
                    raise
                # A hook recovered the failure with a complete response; replay it as a stream so the
                # consumer sees the same shape either way.
                replay = CompletedStreamedResponse(
                    recovered,
                    model_request_parameters=request_context.model_request_parameters,
                    replay_events=True,
                )
                failed.log.attach_to_stream(replay)
                self._attempt_start, self._attempt_stream = start, None
                compaction.commit(ctx)
                return replay, request_context, request_start, attempt
            stream_stack.push_async_exit(attempt_stack)
            failed.log.attach_to_stream(sr)
            self._attempt_start, self._attempt_stream = start, sr
            # Handed over to the consumer, who acts on what it streams, so the history it answers is kept.
            compaction.commit(ctx)
            return sr, request_context, request_start, attempt

    async def _next_stream_attempt(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        request_context: ModelRequestContext,
        baseline: _AttemptBaseline,
        failed: _FailedAttempts,
        previous: _StreamAttempt | None,
    ) -> _StreamAttempt | None:
        """Prepare the next attempt at opening the stream, or `None` when a hook moved on before it was sent.

        After a context overflow was compacted, the next attempt is `previous`, sent to the same model again.
        """
        if previous is not None and previous.resend:
            previous.resend = False
            return previous
        baseline.restore(request_context)
        await baseline.resolve_native_tools(run_context, request_context)
        await self._prepare_for_attempt_model(ctx, run_context, request_context, baseline)
        try:
            _, attempt_model, compaction, prepared = await self._prepare_and_compact_attempt(
                ctx, run_context, request_context
            )
        except exceptions.RetryModelRequest as retry:
            # A `prepare_model_request` hook asked for another model before this attempt was sent.
            await self._start_next_attempt(ctx, request_context, retry)
            return None
        except exceptions.FallbackExceptionGroup as unrecovered:
            # A hook found no model left to attempt before this attempt was sent.
            failed.list_on(unrecovered)
            self._raise_usage_limit_exceeded(ctx, unrecovered)
            raise
        return _StreamAttempt(
            attempt_model, compaction, self._overflow_retry(ctx, run_context, request_context, prepared, compaction)
        )

    def _record_primed_usage(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        request_context: ModelRequestContext,
        error: BaseException,
        opened: _ContinuationStreamedResponse | None,
    ) -> bool:
        """Count what priming a stream that then failed was billed for, and return whether it was billed anything."""
        if (
            not isinstance(error, Exception)
            or opened is None
            or not (partial_response := opened.get()).usage.has_values()
        ):
            return False
        # Priming got past a segment the provider billed, like a suspended one, before the stream failed.
        self._record_response_usage(ctx, partial_response, request_context=request_context)
        return True

    def _recovers_failure_to_open(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        request_context: ModelRequestContext,
    ) -> bool:
        """Whether a hook, or a switch to Tool Output or an unforced `tool_choice`, can act on a failure to open.

        See `_switch_to_tool_output` and `_unforce_tool_choice`.
        """
        return (
            ctx.deps.root_capability._handles_model_request_error(  # pyright: ignore[reportPrivateUsage]
                run_context, request_context
            )
            or _can_switch_to_tool_output(request_context, self._inferred_output_params)
            or _forces_tool_choice_itself(request_context)
        )

    async def _start_next_attempt(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        request_context: ModelRequestContext,
        retry: exceptions.RetryModelRequest,
    ) -> None:
        """Move `request_context` on to the next attempt, in place.

        In place because outer `wrap_model_request` wrappers hold this object: mutating it is how
        instrumentation and other wrappers observe which model actually served the request.
        """
        _discard_output_submitted_during_step(ctx)
        if request_context.attempt >= MAX_MODEL_REQUEST_ATTEMPTS:
            raise exceptions.UserError(
                f'Model request was attempted more than the maximum of {MAX_MODEL_REQUEST_ATTEMPTS} times: '
                'a capability is raising `RetryModelRequest` without making progress.'
            ) from retry

        if retry.model is not None:
            model, model_id = await self._resolve_retry_model(ctx, retry.model)
            await ctx.deps.enter_model(model)
            request_context.model = model
            # The run's own model is deliberately left alone: a chain restarts from the top on the
            # next request step, matching `FallbackModel`, rather than sticking to whichever
            # candidate happened to serve this one.
            request_context.model_id = model_id
            request_context._model_id_resolved_to = model if model_id is not None else None  # pyright: ignore[reportPrivateUsage]

        request_context.attempt += 1

    async def _resolve_retry_model(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        model: models.Model | models.KnownModelName | str,
    ) -> tuple[models.Model, str | None]:
        """Resolve the model a `RetryModelRequest` asked for, honoring `resolve_model_id` capabilities."""
        if isinstance(model, models.Model):
            return model, None

        return await ctx.deps.evaluate_model_selector(lambda _: model, _model_selection_context(ctx))

    def _emit_capability_load_records(
        self, ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]]
    ) -> None:
        """Emit the records of the capability loads delivered on `request` as events, once.

        A `CapabilityLoadDeltaEvent` for each load, and a `ToolAvailabilityDeltaEvent` for the reveal of
        its tools.

        Emitted after the `before_model_request` hooks, like the deltas the request records itself, so content a hook
        delivers next to a tool's return, ahead of these records in history, comes first in the event stream too. A
        step that never reaches that point, because `wrap_model_request` answered or retried without calling its
        handler, emits them as it finishes, since the records are in history either way.
        """
        records, self._capability_load_records = self._capability_load_records, []
        ctx.state.event_stream_buffer.extend(
            _messages.CapabilityLoadDeltaEvent(part=part)
            if isinstance(part, _messages.CapabilityLoadDeltaPart)
            else _messages.ToolAvailabilityDeltaEvent(part=part)
            for part in records
        )

    async def _finish_handling_pending(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        response: _messages.ModelResponse,
        accounted_responses: Sequence[_messages.ModelResponse],
        pending: tuple[ModelRequestContext, _messages.ModelResponse] | None,
        *,
        record_usage: bool,
        attempt: int,
        described: Sequence[_messages.ModelRequestAttempt] = (),
    ) -> CallToolsNode[DepsT, NodeRunEndT] | ModelRequestNode[DepsT, NodeRunEndT] | SetFinalResult[DepsT, NodeRunEndT]:
        """`_finish_handling`, then settle the pending response the request returned, if any, with `response`.

        A pending response the hooks accepted is only settled once the run ends, as the run may still end another way.
        """
        try:
            next_node = await self._finish_handling(
                ctx, response, accounted_responses, record_usage=record_usage, attempt=attempt, described=described
            )
        except BaseException:
            # A usage limit the response crossed stops the run, so nothing will collect it.
            await _settle_pending(pending, None)
            raise
        if pending is not None and _is_kept(pending, response):
            # A hook that sent the run back to the model, rather than letting it end, superseded the one it accepted.
            await _settle_pending(ctx.deps.accepted_pending, None)
            ctx.deps.accepted_pending = pending
        else:
            await _settle_pending(pending, response)
        return next_node

    async def _finish_handling(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        response: _messages.ModelResponse,
        accounted_responses: Sequence[_messages.ModelResponse],
        *,
        record_usage: bool,
        attempt: int,
        described: Sequence[_messages.ModelRequestAttempt] = (),
    ) -> CallToolsNode[DepsT, NodeRunEndT] | ModelRequestNode[DepsT, NodeRunEndT] | SetFinalResult[DepsT, NodeRunEndT]:
        """Commit `response`, produced by attempt `attempt` at this step, and hand it to the node that acts on it."""
        if ctx.deps.compaction_only:
            # A response, as a hook answered the request itself or recovered from a failed compaction: in a
            # `compact_history` run, nothing compacted, and the response is discarded rather than acted on.
            return self._end_after_compaction(ctx)
        assert self.last_request_context is not None
        # A response a capability supplied, or one a hook replaced, has unstamped calls; the model's own are stamped.
        response = _stamp_ui_visibility(response, self.last_request_context.model_request_parameters)
        self._emit_capability_load_records(ctx)
        if record_usage:
            self._record_response_usage(ctx, response, described=described)
            accounted_responses = [*accounted_responses, response]
        # Token and cost limits are only known once the response has been billed, so commit it to history
        # first: a run a limit stops keeps it in its messages, and resuming from them doesn't request it again.
        self._append_response(ctx, response, record_usage=False)
        try:
            self._enforce_usage_limits(ctx, accounted_responses)
        except exceptions.UsageLimitExceeded:
            # The run stops before acting on the response: a run continuing without a new prompt still acts on it,
            # and one with a new prompt closes out its tool calls, as for any interrupted response. The committed
            # copy is replaced rather than the response changed, as a hook may have returned one it holds on to.
            interrupted = replace(response, state='interrupted')
            ctx.state.message_history[-1] = interrupted
            ctx.state.appended_messages.replace(response, interrupted)
            raise

        # Set the `_result` attribute since we can't use `return` in an async iterator
        self._result = CallToolsNode(response)
        self._result._serving_model = self._serving_model  # pyright: ignore[reportPrivateUsage]
        self._result._attempt = attempt  # pyright: ignore[reportPrivateUsage]

        return self._result

    async def _recover_model_request_error(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        run_context: RunContext[DepsT],
        request_context: ModelRequestContext,
        error: Exception,
        failed: _FailedAttempts,
        start: AttemptStart,
    ) -> _messages.ModelResponse:
        if isinstance(error, exceptions.FallbackExceptionGroup):
            # No response reaches history, but a response a `FallbackModel` rejected was still billed,
            # so it counts towards the run's usage and its token and cost limits.
            _record_attempts_usage(ctx.state.usage, error.attempts)
            # No response carries them either, so `wrap_model_request` finds them on the request context.
            request_context._usage_response_ledger.attempts.extend(error.attempts)  # pyright: ignore[reportPrivateUsage]
        root_capability = ctx.deps.root_capability
        try:
            if _switch_to_tool_output(ctx.state, request_context, self._inferred_output_params, error):
                # Before the hooks, so `ModelFallback` only moves on once the same model also failed in Tool Output.
                raise exceptions.RetryModelRequest()
            if _unforce_tool_choice(ctx.state, request_context, error):
                raise exceptions.RetryModelRequest()
            if not root_capability._handles_model_request_error(run_context, request_context):  # pyright: ignore[reportPrivateUsage]
                raise error
            recovered = await root_capability.on_model_request_error(
                run_context, request_context=request_context, error=error
            )
            if not isinstance(recovered, _messages.ModelResponse):
                raise exceptions.UserError(
                    f'An `on_model_request_error` hook returned {recovered!r} instead of a `ModelResponse`. '
                    'Return a `ModelResponse` to recover from the error, or raise to let it propagate.'
                ) from error
            # Before `after_model_request` and the streamed replay, as `Model.request()`'s own response is stamped.
            return _stamp_ui_visibility(recovered, request_context.model_request_parameters)
        except exceptions.RetryModelRequest as retry:
            failed.record(request_context, error, start, retry)
            raise
        except exceptions.FallbackExceptionGroup as unrecovered:
            failed.record_exhausted(request_context, error, start, unrecovered)
            ModelRequestNode._raise_usage_limit_exceeded(ctx, unrecovered)
            raise
        finally:
            # The error's traceback holds this frame; retaining error would keep the run's deps in a cycle.
            del error

    @staticmethod
    def _raise_usage_limit_exceeded(
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[Any, Any]],
        unrecovered: exceptions.FallbackExceptionGroup,
    ) -> None:
        """Raise the usage limit that a fallback chain's billed attempts exceeded, if any, caused by its group.

        A limit the rejected responses exceeded is what stopped the run, so that's raised instead of the group.
        """
        try:
            ModelRequestNode._enforce_usage_limits(ctx, [])
        except exceptions.UsageLimitExceeded as limit_exceeded:
            raise limit_exceeded from unrecovered

    def _append_response(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[Any, Any]],
        response: _messages.ModelResponse,
        *,
        record_usage: bool = True,
        described: Sequence[_messages.ModelRequestAttempt] = (),
    ) -> None:
        """Commit a step's model response to history, counting the step and updating usage tracking.

        This is the one place a step is counted in `usage.requests`: a step counts once, when its
        response is committed, whatever produced it (the provider, an error hook's recovery, a
        wrapper's short-circuit or `SkipModelRequest`), including one a token or cost limit then stops
        the run on. A model call that fails without recovery
        commits no response, so it doesn't count, though any usage it reported does.
        """
        fill_run_metadata(response, run_id=ctx.state.run_id, conversation_id=ctx.state.conversation_id)
        response.model_id = response.model_id or self._serving_model_id
        response.workspace_ref = ctx.deps.workspace_ref
        _usage_attribution.record_request(ctx.state.usage)
        # With no `await` since the count, so no other run sees the request both reserved and counted.
        self._release_request()
        if record_usage:
            ModelRequestNode._record_response_usage(ctx, response, described=described)
            ModelRequestNode._enforce_usage_limits(ctx, [response])
        ctx.state.appended_messages.append(ctx.state.message_history, response)

    @staticmethod
    def _record_response_usage(
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[Any, Any]],
        response: _messages.ModelResponse,
        *,
        request_context: ModelRequestContext | None = None,
        described: Sequence[_messages.ModelRequestAttempt] = (),
    ) -> None:
        """Commit billed usage at the provider-response boundary.

        A request that resumed a suspended response from history counts only what it billed beyond it,
        and records that in the request's billed-response record too: see `billed_beyond`. `described`
        are failed attempts whose usage was already committed, when they failed, so a response carrying
        them only describes it.
        """
        fill_response_cost(response)
        billed = _without_described(
            response if request_context is None else _billed_by_request(response, request_context.messages), described
        )
        if request_context is not None:
            request_context._usage_response_ledger.responses.append(billed)  # pyright: ignore[reportPrivateUsage]
        _record_billed_usage(ctx.state.usage, billed)

    @staticmethod
    def _enforce_usage_limits(
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[Any, Any]],
        responses: Sequence[_messages.ModelResponse],
    ) -> None:
        """Enforce limits outside the wrapper chain so middleware cannot swallow them."""
        if ctx.deps.usage_limits:  # pragma: no branch
            ctx.deps.usage_limits.check_tokens(ctx.state.usage)
            # More model responses may provide priceable usage, so only warn after the run successfully finishes.
            ctx.deps.usage_limits.check_cost(ctx.state.usage, warn_if_cost_unavailable=False)
            # The limit caps context size, so it reads `context_input_tokens`: `usage.input_tokens`, except for
            # a response whose usage sums several model requests. A Google long decode is checked against its
            # first request's input, and an Anthropic response that reported its sampling passes against its
            # last pass's. An Anthropic `pause_turn` chain sums usage across segments (see
            # `_check_continuation_usage`), so it is checked against that sum, unless the last segment stamped its
            # context size: then against that segment's.
            for response in responses:
                ctx.deps.usage_limits.check_per_request_input_tokens(context_input_tokens(response))

    async def _stream_rejection(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        streamed: _messages.ModelResponse,
        cut_short: bool,
        attempt: int,
        *,
        handler: _HandlerVerdict,
        wrap: ScopedTask[_messages.ModelResponse],
    ) -> _messages.ModelResponseRejectedEvent | None:
        """The hooks' verdict on the streamed response, once the model stream has finished or been abandoned.

        Reported as a rejection when they ask the model again with `ModelRetry`, make another attempt with
        `RetryModelRequest`, or give up on a fallback chain, or when `wrap_model_request` cut the stream short to
        answer with a response of its own. Only reports the verdict: the stream's teardown acts on it, raising any
        other error, once the consumer is done with the stream, and the consumer reads another attempt's stream next.
        """
        if not cut_short:
            if not ctx.deps.root_capability._has_after_model_request:  # pyright: ignore[reportPrivateUsage]
                # Nothing can reject the response inside the handler, so it finishes once the consumer leaves the
                # stream, as it always has. A retry `wrap_model_request` decides on is reported from there.
                return None
            # The consumer has seen the whole response, so let the handler finish as it would once the consumer
            # leaves the stream, and `after_model_request` pass its verdict before the stream ends. The rest of
            # `wrap_model_request` is only waited for when the handler asked the model again: a wrapper can still
            # be busy otherwise, like a parallel input guardrail, and its verdict is acted on once the consumer
            # is done with the stream.
            # Taken before the wait: a rejection replaces the handler's current attempt's verdict.
            attempt_verdict = handler.attempt
            attempt_verdict.awaited = True
            attempt_verdict.stream_done.set()
            await attempt_verdict.decided.wait()
            if (rejection := attempt_verdict.rejection) is not None:
                attempt_verdict.rejection = None
                return rejection
            if not handler.retried:
                return None
        elif not streamed.parts:
            # Cut short before the model produced anything, so the consumer has nothing to set apart.
            return None
        try:
            # Shielded so a cancelled consumer leaves `wrap.task` to the stream teardown.
            await asyncio.shield(wrap.task)
        except exceptions.ModelRetry as e:
            return self._reject_with_retry(ctx, streamed, e, attempt=attempt)
        except Exception:
            # On a cut-short stream, only a skip gets here, which replaces the response as a returned response
            # does: any other error was already raised to the consumer by the replacement. On a finished stream,
            # it's an error `wrap_model_request` raised instead of the handler's retry, which the teardown raises.
            pass
        if not cut_short:
            # `wrap_model_request` recovered from the handler's retry.
            return None
        assert self._serving_model is not None and self._attempt_start is not None
        # `kind` keeps its default, `'fallback'`: a replacement is not another attempt at the same model. A durable
        # model's units timed the stream they ran, which a replay hands over as recorded, so the attempt keeps that.
        reason = failed_attempt(
            self._serving_model,
            streamed,
            start=self._attempt_start,
            duration=self._attempt_start.elapsed(),
            timing=None if self._attempt_stream is None else self._attempt_stream.durable_timing,
        )
        return _rejected_response_event(ctx, streamed, reason, attempt=attempt)

    def _reject_with_retry(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        response: _messages.ModelResponse,
        error: exceptions.ModelRetry,
        *,
        attempt: int,
    ) -> _messages.ModelResponseRejectedEvent:
        """Reject `response`, streamed by attempt `attempt`, for `error`, returning the event that reports it.

        Stamps the feedback the retry will send, and remembers it so `_build_retry_node` sends that same part.
        """
        feedback = _messages.RetryFeedbackPart(content=error.message, retry=_messages.RetryInfo(cause='model_retry'))
        ctx.state.stamp_output_retry(ctx.deps.max_output_retries, feedback)
        self._rejection_feedback = (error, feedback)
        return _rejected_response_event(ctx, response, feedback, attempt=attempt)

    def _report_late_rejection(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        response: _messages.ModelResponse,
        error: exceptions.ModelRetry,
        *,
        attempt: int,
    ) -> None:
        """Report that `response`, streamed by attempt `attempt`, was rejected for `error`, unless the stream reported it already.

        That's a rejection decided after the stream ended, by `wrap_model_request` or after the consumer left
        the stream early. It's buffered so it reaches the consumer ahead of the retry's events.
        """
        if self._reported_feedback(error) is None:
            ctx.state.event_stream_buffer.append(self._reject_with_retry(ctx, response, error, attempt=attempt))

    def _reported_feedback(self, error: exceptions.ModelRetry) -> _messages.RetryFeedbackPart | None:
        """The feedback the stream reported the response's rejection for `error` with, which the retry then sends."""
        if self._rejection_feedback is not None and self._rejection_feedback[0] is error:
            return self._rejection_feedback[1]
        return None

    def _end_with_submitted_output(
        self, ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]]
    ) -> SetFinalResult[DepsT, NodeRunEndT]:
        """End the run with the output submitted outside a tool call, instead of sending this step's request.

        The request stays in history, so the tool returns it carries still answer their calls.
        """
        if ctx.deps.compaction_only:
            # A `compact_history` run has no output, so the submission ends it as a hook declining would.
            return self._end_after_compaction(ctx)
        submission = ctx.deps.run_submission
        assert submission is not None and submission.status == 'accepted'
        # No response will answer this step's request-scoped prompts.
        _drop_unanswered_request_scoped_prompts(ctx.state)
        self._result = SetFinalResult(result.FinalResult(cast(NodeRunEndT, submission.output)))
        return self._result

    def _end_after_compaction(
        self, ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]]
    ) -> SetFinalResult[DepsT, NodeRunEndT]:
        """End a `compact_history` run after its compaction step, without an output.

        A `compact_history` run never continues the conversation, so its step ends the run however it ends: after
        compacting, by raising `_Compacted` from the attempt, or any other way before that, like a hook answering the
        request itself, asking for a retry or submitting an output, as when nothing compacts.

        The run's history is the compacted one, or the one it was given when nothing compacted it: the request the run
        added to compact it with is removed, as no response will answer it.
        """
        history = ctx.state.message_history
        if (added := ctx.deps.added_compaction_request) is not None:
            # By identity: a compaction keeps what it doesn't summarize as it was. It can have summarized the request
            # away, when a hook queued a message after it, which is then the request being answered.
            removed_at = next((index for index, message in enumerate(history) if message is added), None)
            if removed_at is not None:
                del history[removed_at]
                ctx.state.appended_messages.replace(added, None)
                ctx.deps.new_message_index = min(ctx.deps.new_message_index, len(history))
            # The run ends right after its compaction step, so there's at most the one compaction it kept.
            for record in ctx.state.compactions:
                _drop_added_request(record, added, removed_at)
        _drop_unanswered_request_scoped_prompts(ctx.state)
        self._result = SetFinalResult(result.FinalResult(cast(NodeRunEndT, None)))
        return self._result

    async def _build_retry_node(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        error: exceptions.ModelRetry,
    ) -> ModelRequestNode[DepsT, NodeRunEndT] | SetFinalResult[DepsT, NodeRunEndT]:
        """Build a retry ModelRequestNode from a ModelRetry exception.

        Increments the retry counter and creates a new request with a `RetryFeedbackPart`.
        """
        if ctx.deps.compaction_only:
            # A retry would make another request step, with the feedback in the history.
            return self._end_after_compaction(ctx)
        self._emit_capability_load_records(ctx)
        _discard_output_submitted_during_step(ctx)
        m = self._reported_feedback(error) or _messages.RetryFeedbackPart(
            content=error.message, retry=_messages.RetryInfo(cause='model_retry')
        )
        ctx.state.consume_output_retry(ctx.deps.max_output_retries, error=error, feedback=m)
        # A retry without a response gives up on this step, so its request-scoped parts go with it. When the
        # response was kept in history it answers them, and this is a no-op.
        _drop_unanswered_request_scoped_prompts(ctx.state)
        part: _messages.ModelRequestPart = m
        if (held := error._pydantic_ai_held_to) is not None:  # pyright: ignore[reportPrivateUsage]
            # A capability below operator authority raised it from a model request hook, or from an output hook when a
            # hook submitted output: what it says reaches the model as the capability's own text, as if it had
            # enqueued it, not as the application's validation.
            part = held_part(m, *held)
        retry_node = ModelRequestNode[DepsT, NodeRunEndT](_messages.ModelRequest(parts=[part]))
        self._result = retry_node
        return retry_node

    __repr__ = dataclasses_no_defaults_repr


@dataclasses.dataclass
class _GatheredOutput:
    """The output a model response carries, gathered from its parts by `_gather_output`."""

    text: str = ''
    text_before_native_tool_call: str = ''
    compaction_text: str = ''
    tool_calls: list[_messages.ToolCallPart] = field(default_factory=list[_messages.ToolCallPart])
    files: list[_messages.BinaryContent] = field(default_factory=list[_messages.BinaryContent])


def _set_aside_text_before_native_tool_call(output: _GatheredOutput) -> None:
    """Set the text gathered so far aside, unless it's empty, and start gathering text again.

    Text parts before a native tool call are essentially thoughts, not part of the final result output.
    """
    output.text_before_native_tool_call = output.text or output.text_before_native_tool_call
    output.text = ''


def _gather_output(response: _messages.ModelResponse) -> _GatheredOutput:
    output = _GatheredOutput()
    for part in response.parts:
        match part:
            case _messages.TextPart():
                output.text += part.content
            case _messages.ToolCallPart():
                output.tool_calls.append(part)
            case _messages.FilePart():
                output.files.append(part.content)
            case _messages.NativeToolCallPart():
                # The part itself was already surfaced through `PartStartEvent` / `PartDeltaEvent`.
                _set_aside_text_before_native_tool_call(output)
            case _messages.NativeToolReturnPart():
                # Already surfaced through `PartStartEvent` / `PartDeltaEvent`.
                pass
            case _messages.ThinkingPart():
                pass
            case _messages.CompactionPart():
                if part.content:
                    output.compaction_text += part.content
            case _messages.SpeechPart():
                # No standard model produces realtime audio parts, but a custom model (e.g. a
                # `FunctionModel` bridging one) can. Its transcript is the response's text —
                # `ModelResponse.text` already reads it that way — so treat it like a `TextPart`
                # rather than judging the response empty and forcing a retry.
                output.text += part.content
            case _:
                assert_never(part)

    # Unless no text or function tool call follows the last native tool call: Gemini reports the searches
    # that grounded its text in metadata after that text, so their calls come last. With function tool calls,
    # the text is still commentary that `end_strategy='early'` mustn't take as the output.
    if not output.tool_calls:
        output.text = output.text or output.text_before_native_tool_call

    # Use compaction content as text fallback when the response has no other
    # actionable text (e.g. Anthropic pause_after_compaction=True)
    if not output.text and output.compaction_text:
        output.text = output.compaction_text
    return output


@dataclasses.dataclass
class CallToolsNode(AgentNode[DepsT, NodeRunEndT]):
    """The node that processes a model response, and decides whether to end the run or make a new request."""

    model_response: _messages.ModelResponse
    tool_call_results: dict[str, DeferredToolResult | Literal['skip']] | None = None
    tool_call_metadata: dict[str, dict[str, Any]] | None = None
    """Metadata for deferred tool calls, keyed by `tool_call_id`."""
    tool_call_answered_by: dict[str, str] | None = field(default=None, kw_only=True)
    """Who answered each deferred tool call, keyed by `tool_call_id`.

    Keyword-only, so the positional parameters that predate it keep their positions.
    """
    user_prompt: str | Sequence[_messages.UserContent] | None = None
    """Optional user prompt to include alongside tool call results.

    This prompt is only sent to the model when the `model_response` contains tool calls.
    If the `model_response` has final output instead, this user prompt is ignored.
    The user prompt will be appended after all tool return parts in the next model request.
    """
    _answered_calls: tuple[_ToolCallKey, ...] = field(default=(), repr=False)
    """The calls of `model_response` that requests already in the history answered, so they aren't run again.

    Listed by tool name and ID, once per answered call. A model can give several calls the same ID; ones that
    also share a tool name are matched to their results in order.
    """
    _wrapped_events_iterator: AsyncIterator[_messages.AgentStreamEvent] | None = field(
        default=None, init=False, repr=False
    )
    _wrapped_events_run_context: RunContext[DepsT] | None = field(default=None, init=False, repr=False)
    """The run context `_wrapped_events_iterator` was wrapped with, current while it's advanced or closed."""
    _next_node: ModelRequestNode[DepsT, NodeRunEndT] | End[result.FinalResult[NodeRunEndT]] | None = field(
        default=None, init=False, repr=False
    )
    _stream_error: BaseException | None = field(default=None, init=False, repr=False)
    _serving_model: models.Model | None = field(default=None, init=False, repr=False)
    """The model the attempt that produced `model_response` was sent to, when this run made that attempt."""
    _attempt: int = field(default=1, init=False, repr=False)
    """Which attempt at its request step produced `model_response`, as `ModelResponseOrigin.attempt` counts it, when
    this run made that attempt."""

    @claim_run_work
    async def run(
        self, ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]]
    ) -> ModelRequestNode[DepsT, NodeRunEndT] | End[result.FinalResult[NodeRunEndT]]:
        async with self.stream(ctx):
            pass
        if self._next_node is not None:
            return self._next_node
        # If the stream raised an error that was caught by an external consumer
        # (e.g. UIEventStream.transform_stream), _next_node will not have been set.
        # Re-raise the original error instead of a confusing assertion.
        if self._stream_error is not None:
            raise self._stream_error.with_traceback(self._stream_error.__traceback__)
        raise exceptions.AgentRunError('the stream should set `self._next_node` before it ends')  # pragma: no cover

    @asynccontextmanager
    async def stream(
        self, ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]]
    ) -> AsyncGenerator[AsyncIterator[_messages.AgentStreamEvent]]:
        """Process the model response and yield events for the start and end of each function tool call."""
        if ctx.deps.compaction_only:
            # A `compact_history` run's only step is a model request step, which ends the run. A node hook that
            # replaced it with this one would have it run tools, which a compaction must never do.
            raise exceptions.UserError(
                'A `compact_history()` run reached tool execution, as a node hook replaced its model request step: '
                'it can only compact the history.'
            )
        stream, run_context = self._wrapped_stream(ctx)
        try:
            yield _step_bound_events(stream, ctx.state.user_id, run_context, ctx.deps.step_context_values)

            # Run the stream to completion if it was not finished, still as the run's user: a consumer that stopped
            # early leaves the rest of the step to run here, in its own context.
            async for _event in _step_bound_events(
                stream, ctx.state.user_id, run_context, ctx.deps.step_context_values
            ):
                pass
        finally:
            # The capability-wrapped stream is memoized on the node, so a consumer that bails out
            # leaves the chain suspended along with anything a capability parked on it.
            # The root capability's wrapper is always a generator, so the guard never falls through
            # today; it's here because `wrap_run_event_stream` may return any `AsyncIterable`.
            aclose: Callable[[], Awaitable[None]] | None = getattr(stream, 'aclose', None)
            try:
                if aclose is not None:  # pragma: no branch
                    # Closing runs the wrappers' cleanup, after an error or cancellation too, as the run's user.
                    with (
                        _run_user.bind_user_id(ctx.state.user_id),
                        run_step_scope(run_context, ctx.deps.step_context_values),
                    ):
                        await aclose()
            finally:
                self.model_response.workspace_ref = ctx.deps.workspace_ref

    def _wrapped_stream(
        self, ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]]
    ) -> tuple[AsyncIterator[_messages.AgentStreamEvent], RunContext[DepsT]]:
        """This node's events, wrapped in the capability chain exactly once, and the run context it was wrapped with.

        `run()` enters `stream()` itself, so a caller that already streamed this node under
        `agent.iter()` makes that the second entry. The wrapper has to be built once and reused:
        rebuilding it would run every capability's `wrap_run_event_stream` again over an exhausted
        stream, duplicating whatever setup or teardown it does outside its own iteration.
        """
        if self._wrapped_events_iterator is None or self._wrapped_events_run_context is None:
            run_context = build_run_context(ctx)
            inner = dispatch_event_stream(
                run_context, _with_event_stream_buffer(self._run_stream(ctx), ctx.state.event_stream_buffer)
            )
            self._wrapped_events_iterator = aiter(
                ctx.deps.root_capability.wrap_run_event_stream(run_context, stream=inner)
            )
            self._wrapped_events_run_context = run_context
        return self._wrapped_events_iterator, self._wrapped_events_run_context

    async def _run_stream(
        self, ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]]
    ) -> AsyncGenerator[_messages.AgentStreamEvent, None]:
        # `_wrapped_stream` builds this generator once per node, so there is no caching to do here.
        try:
            async with aclosing(self._events_for_response(ctx)) as events:
                async for event in events:
                    self.model_response.workspace_ref = ctx.deps.workspace_ref
                    yield event
        except GeneratorExit:
            # Being closed is teardown, not a stream failure. `run()` re-raises `_stream_error` when
            # the stream ended without setting a next node, and a bare `GeneratorExit` surfacing from
            # a coroutine there would tell the caller nothing about what actually went wrong.
            raise
        except BaseException as e:
            self._stream_error = e
            ctx.deps.failed_tool_nodes[id(self)] = self
            raise

    async def _handle_response(
        self, ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]]
    ) -> AsyncGenerator[_messages.AgentStreamEvent, None]:
        """Run the response's tool calls, end the run on its output, or retry it, setting the next node."""
        output_schema = ctx.deps.output_schema
        if self.model_response.state == 'suspended' and output_schema.allows_pending_model_response:
            # The provider is still working on the response, and the run was asked to end rather than wait.
            pending = PendingModelResponse(response=self.model_response)
            self._next_node = self._handle_final_result(ctx, result.FinalResult(cast(NodeRunEndT, pending)), [])
            return
        if self.model_response.state == 'suspended':
            # A suspended turn is not a completed response to handle: its partial parts could
            # match an output schema and end the run on mid-turn output while the provider's
            # server-side job keeps running. This is reachable when a consumer detaches a
            # streamed background run under `agent.iter` and then keeps driving the graph, handing
            # this node the suspended response. Symmetric with `UserPromptNode`'s suspended guard.
            raise exceptions.UserError(
                'Cannot handle a suspended model response as a completed turn. '
                'Resume it by running the agent with this message history and no new prompt.'
            )

        if has_no_actionable_output(self.model_response):
            try:
                end = await self._end_without_output(ctx)
            except ToolRetryError as e:
                yield self._reject_response(ctx, e)
                ctx.state.consume_output_retry(ctx.deps.max_output_retries, error=e, feedback=e.tool_retry)
                self._next_node = ModelRequestNode[DepsT, NodeRunEndT](_output_retry_request(e))
                return
            if end is not None:
                self._next_node = end
                return
            # For responses with no text output, fall through to the normal retry prompt
            # below. That prompt is built from the output schema and available tools, so it
            # tells the model which kinds of output are actually valid (text, tool call,
            # and/or image) rather than assuming text is always an option.

        output = _gather_output(self.model_response)
        try:
            # We generally prioritize at least executing tool calls if they are present.
            # This accounts for cases like Anthropic returns that might contain a text response
            # and a tool call response, where the text response just indicates the tool call will happen.
            # The exception is `end_strategy='early'`: if the response also carries a valid non-tool
            # output (schema-validated text, or an image) alongside plain function tool calls, that
            # output is already the final result, so `_handle_tool_calls` skips those tools and ends the
            # run — matching the way `'early'` skips function tools once an output tool call succeeds.
            # (Output tool calls and deferred tool calls are left to normal processing, so a co-emitted
            # one still wins/surfaces rather than being preempted by the text.)
            if output.tool_calls:
                response_output = (output.text, output.files) if ctx.deps.end_strategy == 'early' else None
                async with aclosing(
                    self._handle_tool_calls(ctx, output.tool_calls, response_output=response_output)
                ) as events:
                    async for event in events:
                        yield event
                return
            self._next_node = await self._handle_non_tool_response(ctx, text=output.text, files=output.files)
        except ToolRetryError as e:
            _raise_if_cut_off_output(
                self.model_response, e, output_schema=output_schema, max_tokens=ctx.state.last_max_tokens
            )
            yield self._reject_response(ctx, e)
            ctx.state.consume_output_retry(ctx.deps.max_output_retries, error=e, feedback=e.tool_retry)
            self._next_node = ModelRequestNode[DepsT, NodeRunEndT](_output_retry_request(e))

    async def _end_without_output(
        self, ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]]
    ) -> End[result.FinalResult[NodeRunEndT]] | None:
        """End the run on a response with no actionable output, if the output type allows `None`.

        Returns `None` when the response is to be retried instead. Raises when the response can't be retried, and
        `ToolRetryError` when a `None` output hook or validator asks for a retry.
        """
        # Don't retry if the token limit was exceeded, possibly during thinking.
        if self.model_response.finish_reason == 'length':
            raise exceptions.OutputTokenLimitExceeded(
                f'Model token limit ({ctx.state.last_max_tokens or "provider default"}) exceeded before any response was generated. Increase the `max_tokens` model setting, or simplify the prompt to result in a shorter response that will fit within the limit.'
            )

        # A refusal can arrive after the model has already emitted thinking (e.g. Anthropic's
        # `stop_reason: 'refusal'`), so a thinking-only response is filtered too. Re-prompting it
        # would only repeat the refused request.
        if self.model_response.finish_reason == 'content_filter':
            body = _messages.ModelMessagesTypeAdapter.dump_json([self.model_response]).decode()
            message = _content_filter.content_filter_message(self.model_response.provider_details)
            raise exceptions.ContentFilterError(message, body=body)

        # Anthropic ends a response this way when the output never matched the schema, and `AnthropicModel`
        # discards its parts: the model tried to answer, so the empty response is retried, not a `None` result.
        # Keyed on the raw reason because other providers' empty `error` finishes do end such a run with `None`.
        if (self.model_response.provider_details or {}).get('finish_reason') == 'schema_enforcement_failed':
            return None

        # If the output type allows `None`, a response with no text output is a valid result:
        # it signals that the model has nothing to say. Some models emit only thinking after
        # completing the task via a tool call, and forcing a retry just makes them produce
        # unnecessary follow-up text.
        output_schema = ctx.deps.output_schema
        if not output_schema.allows_none:
            return None
        run_context = _build_output_run_context(ctx)
        result_data = await _output.run_none_process_hooks(
            capability=ctx.deps.root_capability,
            run_context=run_context,
            schema=output_schema,
            output_validators=ctx.deps.output_validators,
        )
        return self._handle_final_result(ctx, result.FinalResult(cast(NodeRunEndT, result_data)), [])

    async def _handle_non_tool_response(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        *,
        text: str,
        files: list[_messages.BinaryContent],
    ) -> ModelRequestNode[DepsT, NodeRunEndT] | End[result.FinalResult[NodeRunEndT]]:
        """End the run on the output of a response without tool calls: an image, then text.

        Raises `ToolRetryError` when that output is rejected, or when the response carries neither, with feedback
        naming the kinds of output the model can give.
        """
        output_schema = ctx.deps.output_schema
        alternatives: list[str] = []
        if output_schema.toolset:
            alternatives.append(_messages._NO_OUTPUT_USE_OUTPUT_TOOL)  # pyright: ignore[reportPrivateUsage]
        elif ctx.deps.tool_manager.tools is None or ctx.deps.tool_manager.tools:
            # tools is None when the tool manager is unprepared (e.g. UserPromptNode
            # skips to CallToolsNode, bypassing for_run_step); in that case we
            # default to suggesting tools to be safe
            alternatives.append(_messages._NO_OUTPUT_CALL_A_TOOL)  # pyright: ignore[reportPrivateUsage]

        if output_schema.allows_image:
            if image := next((file for file in files if isinstance(file, _messages.BinaryImage)), None):
                return await self._handle_image_response(ctx, image)
            alternatives.append(_messages._NO_OUTPUT_RETURN_IMAGE)  # pyright: ignore[reportPrivateUsage]

        if text_processor := output_schema.text_processor:
            if text:
                return await self._handle_text_response(ctx, text, text_processor)
            alternatives.insert(0, _messages._NO_OUTPUT_RETURN_TEXT)  # pyright: ignore[reportPrivateUsage]

        # handle responses with only parts that don't constitute output.
        # This can happen with models that support thinking mode when they don't provide
        # actionable output alongside their thinking content. so we tell the model to try again.
        m = _messages.RetryFeedbackPart(
            content=_messages._no_output_feedback_text(alternatives),  # pyright: ignore[reportPrivateUsage]
            retry=_messages.RetryInfo(cause='no_output'),
        )
        raise ToolRetryError(m)

    def _reject_response(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        error: ToolRetryError,
    ) -> _messages.ModelResponseRejectedEvent:
        """Reject a response with no usable output for `error`, returning the event that reports it.

        Stamps the feedback the retry will send. The rejection is reported ahead of the retry, so also when the
        retry budget is used up, before the run fails with that error.
        """
        feedback = error.tool_retry
        # A retry that answers no tool call always travels as feedback.
        assert isinstance(feedback, _messages.RetryFeedbackPart)
        ctx.state.stamp_output_retry(ctx.deps.max_output_retries, feedback)
        return _rejected_response_event(ctx, self.model_response, feedback, attempt=self._attempt)

    def _events_for_response(
        self, ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]]
    ) -> AsyncGenerator[_messages.AgentStreamEvent, None]:
        """Handle the response, unless output was submitted outside a tool call, which ends the run instead.

        A suspended response is always left to `_handle_response`, which ends the run on it or refuses it.
        """
        submission = ctx.deps.run_submission
        if self.model_response.state == 'suspended' or submission is None or submission.status != 'accepted':
            return self._handle_response(ctx)
        return self._end_with_run_submission(ctx, submission.output)

    async def _end_with_run_submission(
        self, ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]], output: Any
    ) -> AsyncGenerator[_messages.AgentStreamEvent, None]:
        """End the run with output submitted outside a tool call, such as from `after_model_request`.

        It counts as an output tool call at the start of the response, so `end_strategy` decides what happens
        to the response's tool calls, and none is left unanswered.
        """
        submitted = result.FinalResult(cast(NodeRunEndT, output))
        if tool_calls := [part for part in self.model_response.parts if isinstance(part, _messages.ToolCallPart)]:
            async with aclosing(self._handle_tool_calls(ctx, tool_calls, submitted=submitted)) as events:
                async for event in events:
                    yield event
        else:
            self._next_node = self._handle_final_result(ctx, submitted, [])

    def _unanswered(self, tool_calls: list[_messages.ToolCallPart]) -> list[_messages.ToolCallPart]:
        """The calls requests already in the history didn't answer, which are the ones to run."""
        answered = Counter(self._answered_calls)
        unanswered: list[_messages.ToolCallPart] = []
        for call in tool_calls:
            if answered[key := (call.tool_name, call.tool_call_id)]:
                answered[key] -= 1
            else:
                unanswered.append(call)
        return unanswered

    async def _handle_tool_calls(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        tool_calls: list[_messages.ToolCallPart],
        *,
        response_output: tuple[str, list[_messages.BinaryContent]] | None = None,
        submitted: result.FinalResult[NodeRunEndT] | None = None,
    ) -> AsyncGenerator[_messages.AgentStreamEvent, None]:
        # What the application loaded or unloaded while the model was answering applies to the calls it answered with.
        await _record_host_changes_before_calls(ctx)
        # Re-derive reveals now that the response is in history: a provider-side tool search
        # reveals a tool *inside* the response that goes on to call it, and the model saw that
        # schema before emitting the call. The step-start refresh ran before the response existed.
        # A `load_capability` call in the same response is deliberately *not* covered — it has not
        # executed yet, so its capability stays unavailable and its tools stay uncallable until the
        # next request carries the capability's instructions.
        _refresh_discovered_tool_names(ctx)

        run_context = build_run_context(ctx)
        evidence_window = _messages._post_compaction_window_for_response(  # pyright: ignore[reportPrivateUsage]
            ctx.state.message_history,
            self.model_response,
            # The model that served the response, which may not be the step's, as when `ModelFallback` moved on.
            (self._serving_model or ctx.deps.model)._compaction_window_predicate(self.model_response),  # pyright: ignore[reportPrivateUsage]
        )
        host_only = host_only_capability_ids(ctx.deps.capabilities)
        # Held in a local because it lands in two places below.
        anchored_evidence = AnchoredEvidence(
            discovered_tool_names=frozenset(_discovered_tool_names_in_order(evidence_window))
            - ctx.deps.discovered_tool_names,
            loaded_capability_ids=frozenset(_parse_loaded_capabilities(evidence_window, host_only=host_only))
            - ctx.deps.loaded_capability_ids,
        )
        run_context = replace(
            run_context,
            retry=ctx.state.output_retries_used,
            max_retries=ctx.deps.tool_manager.default_max_retries,
            _anchored_evidence=anchored_evidence,
        )

        # This will raise errors for any tool name conflicts
        ctx.deps.tool_manager = await ctx.deps.tool_manager.for_run_step(run_context)
        # A run resumed with the results of deferred tool calls comes here without a model request first, so it
        # activates here, before it executes the tools; every other run already has.
        await activate_capabilities(run_context)
        # The manager was already prepared for this same run step before the model request, so
        # `for_run_step` normally returns it unchanged, keeping the retries it accumulated — which is
        # why the evidence lands field by field rather than by swapping in `run_context`. (It does
        # re-resolve when capability availability moved since preparation, e.g. a history processor
        # injected a `load_capability` exchange; that path carries the same retries through and ends
        # up holding `run_context`, whose evidence this assignment then re-applies harmlessly.)
        # Only the retrospective evidence is carried: replacing the prospective shared sets would
        # affect the next request's reveal pruning and search ranking.
        assert ctx.deps.tool_manager.ctx is not None
        ctx.deps.tool_manager.ctx._anchored_evidence = anchored_evidence  # pyright: ignore[reportPrivateUsage]

        # Under `end_strategy='early'`, `response_output` holds the response's `(text, files)`. If it carries a
        # valid non-tool output (schema-validated text, or an image) and every co-emitted tool call is a plain
        # function tool, that output is the final result and the tools are recorded as skipped.
        #
        # We check the tool kinds here (rather than letting `process_tool_calls` sort it out) for two reasons:
        # output and deferred (external/unapproved) tool calls must go through normal processing, and
        # `_process_response_output` runs the output validators, so we only want to invoke it once we know the
        # response output can actually win. `for_run_step` above populated the tool defs used here.
        #
        # The precedence is deliberate: calling an output tool is an explicit "finish the run" signal, and a
        # deferred call may need an external result or human approval — whereas the model's text may just be
        # supporting prose (it doesn't know we might treat that text as final), so text must not silently
        # cancel either. A co-emitted output tool call therefore still produces the final result, and a
        # co-emitted deferred call is still surfaced, rather than being preempted by the text.
        final_result: result.FinalResult[NodeRunEndT] | None = submitted
        if (
            final_result is None
            and response_output is not None
            and all(
                (tool_def := ctx.deps.tool_manager.get_tool_def(call.tool_name)) is None or tool_def.kind == 'function'
                for call in tool_calls
            )
        ):
            text, files = response_output
            final_result = await self._process_response_output(ctx, text=text, files=files)

        output_parts: list[_messages.ModelRequestPart] = []
        output_final_result: deque[result.FinalResult[NodeRunEndT]] = deque(maxlen=1)

        try:
            # When `final_result` is set (schema-validated text or image output already won under
            # `end_strategy='early'`), `process_tool_calls` records the tool calls as skipped rather than
            # executing them.
            async with aclosing(
                process_tool_calls(
                    tool_manager=ctx.deps.tool_manager,
                    # Calls a request in the history answered are left out only here, so the checks above see
                    # the whole response, as when it was first processed.
                    tool_calls=self._unanswered(tool_calls),
                    tool_call_results=self.tool_call_results,
                    tool_call_metadata=self.tool_call_metadata,
                    tool_call_answered_by=self.tool_call_answered_by,
                    final_result=final_result,
                    ctx=ctx,
                    output_parts=output_parts,
                    output_final_result=output_final_result,
                )
            ) as events:
                async for event in events:
                    yield event
        except BaseException:
            # Capture the partial tool returns collected so far. State is 'interrupted'
            # so `capture_run_messages` consumers can detect partial state. The user prompt
            # is intentionally omitted: this request was never sent to the model.
            #
            # It's appended even when no tool finished and it's therefore empty: this node only runs
            # for a response that made tool calls, so the marker is what tells the resume path that
            # those calls will never be answered and need synthesized `'interrupted'` returns.
            # Without it, a run cancelled during its first (or only) tool call would leave a history
            # that can't take a new prompt.
            ctx.state.appended_messages.append(
                ctx.state.message_history,
                _messages.ModelRequest(
                    parts=list(output_parts),
                    run_id=ctx.state.run_id,
                    conversation_id=ctx.state.conversation_id,
                    timestamp=now_utc(),
                    state='interrupted',
                ),
            )
            raise

        if output_final_result:
            final_result = output_final_result[0]
            self._next_node = self._handle_final_result(ctx, final_result, output_parts)
        else:
            # Add user prompt if provided, after all tool return parts
            if self.user_prompt is not None:
                output_parts.append(_messages.UserPromptPart(self.user_prompt))

            next_request = _messages.ModelRequest(parts=output_parts)
            _set_boundary_before_request(ctx, next_request)
            self._next_node = ModelRequestNode[DepsT, NodeRunEndT](next_request)

    async def _process_response_output(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        *,
        text: str,
        files: list[_messages.BinaryContent],
    ) -> result.FinalResult[NodeRunEndT] | None:
        """Build the response's non-tool output result (an image, or schema-validated text), or `None`.

        Used under `end_strategy='early'` to decide whether a response that also contains function tool calls
        already carries a final result. Images take precedence over text, matching the order the no-tool-calls
        path handles them in.

        Only text that's validated against a schema can preempt tool calls — i.e. the object output processor
        used by [`NativeOutput`][pydantic_ai.output.NativeOutput],
        [`PromptedOutput`][pydantic_ai.output.PromptedOutput], and a bare structured type (auto mode). There
        the model was told to produce the final output as its text, so text that validates is a deliberate
        final result. Plain, unstructured text output (`str`, [`TextOutput`][pydantic_ai.output.TextOutput], or
        a `str` fallback in a larger schema) accepts *any* text, so the model's preamble — which it emits with
        no signal that we'd treat it as final — must not silently win and skip the tools.

        Returns `None` when the response carries no usable output — e.g. schema-validated text or an image that
        fails validation — so the caller runs the tool calls instead. Unlike a failed output *tool* call, this
        doesn't consume an output retry or surface a retry prompt: running the tools is the correction.
        """
        output_schema = ctx.deps.output_schema
        try:
            if output_schema.allows_image:
                if image := next((file for file in files if isinstance(file, _messages.BinaryImage)), None):
                    return await self._process_image_response(ctx, image)
            if (
                (text_processor := output_schema.text_processor)
                and isinstance(text_processor, _output.BaseObjectOutputProcessor)
                and text
            ):
                return await self._process_text_response(ctx, text, text_processor)
        except ToolRetryError:
            return None
        return None

    async def _handle_text_response(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        text: str,
        text_processor: _output.BaseOutputProcessor[NodeRunEndT],
    ) -> ModelRequestNode[DepsT, NodeRunEndT] | End[result.FinalResult[NodeRunEndT]]:
        return self._handle_final_result(ctx, await self._process_text_response(ctx, text, text_processor), [])

    async def _process_text_response(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        text: str,
        text_processor: _output.BaseOutputProcessor[NodeRunEndT],
    ) -> result.FinalResult[NodeRunEndT]:
        run_context = _build_output_run_context(ctx)
        schema = ctx.deps.output_schema

        result_data = await _output.run_output_with_hooks(
            text_processor,
            text=text,
            run_context=run_context,
            capability=ctx.deps.root_capability,
            schema=schema,
            output_validators=ctx.deps.output_validators,
        )

        return result.FinalResult(result_data)

    async def _handle_image_response(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        image: _messages.BinaryImage,
    ) -> ModelRequestNode[DepsT, NodeRunEndT] | End[result.FinalResult[NodeRunEndT]]:
        return self._handle_final_result(ctx, await self._process_image_response(ctx, image), [])

    async def _process_image_response(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        image: _messages.BinaryImage,
    ) -> result.FinalResult[NodeRunEndT]:
        run_context = _build_output_run_context(ctx)
        schema = ctx.deps.output_schema
        result_data = await _output.run_image_process_hooks(
            image,
            capability=ctx.deps.root_capability,
            run_context=run_context,
            schema=schema,
            output_validators=ctx.deps.output_validators,
        )

        return result.FinalResult(result_data)

    def _handle_final_result(
        self,
        ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
        final_result: result.FinalResult[NodeRunEndT],
        tool_responses: list[_messages.ModelRequestPart],
    ) -> End[result.FinalResult[NodeRunEndT]]:
        ctx.deps.final_result_reached = True

        # To allow this message history to be used in a future run without dangling tool calls,
        # append a new ModelRequest using the tool returns and retries
        if tool_responses:
            ctx.state.appended_messages.append(
                ctx.state.message_history, final_tool_results_request(tool_responses, ctx.state, final_result.output)
            )

        return End(final_result)

    __repr__ = dataclasses_no_defaults_repr


@dataclasses.dataclass
class SetFinalResult(AgentNode[DepsT, NodeRunEndT]):
    """A node that immediately ends the graph run after a streaming response produced a final result."""

    final_result: result.FinalResult[NodeRunEndT]

    async def run(
        self, ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]]
    ) -> End[result.FinalResult[NodeRunEndT]]:
        ctx.deps.final_result_reached = True
        return End(self.final_result)


def _drop_unanswered_request_scoped_prompts(state: GraphAgentState) -> None:
    """Remove the request-scoped `SystemPromptPart`s that no response will answer, in place.

    Called once a step has given up on getting a response: the run raised or was cancelled, or a
    capability asked for a retry without one. The parts were written for that step alone, so leaving
    them in the trailing requests would carry them into the next step's request next to the ones it adds
    for itself. Never between attempts at the same step: a retried or fallback attempt is still that
    step's request.

    Edits the list in place, since it's the run's history, but replaces the affected requests rather
    than mutating them: instrumentation caches each message's serialized form. A request left empty
    is removed, unless every trailing request was, in which case one empty request is kept so the
    history still ends on a `ModelRequest`, as `_drop_orphaned_tool_results` does. The run's record of
    the messages it appended follows, so they aren't taken for a capability's rewrite.
    """
    is_request_scoped = _messages._is_request_scoped  # pyright: ignore[reportPrivateUsage]
    messages = state.message_history
    start = len(messages)
    while start and isinstance(messages[start - 1], _messages.ModelRequest):
        start -= 1
    for index in range(len(messages) - 1, start - 1, -1):
        message = messages[index]
        assert isinstance(message, _messages.ModelRequest)
        if not any(is_request_scoped(part) for part in message.parts):
            continue
        parts = [part for part in message.parts if not is_request_scoped(part)]
        if not parts and len(messages) - start > 1:
            del messages[index]
            state.appended_messages.replace(message, None)
        else:
            messages[index] = replace(message, parts=parts)
            state.appended_messages.replace(message, messages[index])


def _model_selection_context(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]],
) -> models.ModelSelectionContext[DepsT]:
    """The context a model selector or `resolve_model_id` capability sees for the current step."""
    agent = ctx.deps.agent
    assert agent is not None
    return models.ModelSelectionContext(
        agent=agent,
        deps=ctx.deps.user_deps,
        model=ctx.deps.model,
        run_step=ctx.state.run_step,
        prompt=ctx.deps.prompt,
        # The current request has already been appended, so this is what the step's `RunContext.messages`
        # holds. Copy it so selectors can't mutate graph state through the context.
        messages=list(ctx.state.message_history),
        usage=ctx.state.usage,
        retry=ctx.state.output_retries_used,
        max_retries=ctx.deps.max_output_retries,
        usage_limits=ctx.deps.usage_limits,
        deadline=ctx.deps.deadline,
        run_id=ctx.state.run_id,
        conversation_id=ctx.state.conversation_id,
    )


async def _select_model(ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]]) -> None:
    selector = ctx.deps.model_selector
    if selector is None or ctx.deps.model_selected_for_step == ctx.state.run_step:
        return

    model, model_id = await ctx.deps.evaluate_model_selector(selector, _model_selection_context(ctx))
    await ctx.deps.enter_model(model)
    ctx.deps.model = model
    ctx.deps.model_id = model_id
    ctx.deps.model_selected_for_step = ctx.state.run_step


def _output_retry_request(error: ToolRetryError) -> _messages.ModelRequest:
    """The request sending the feedback of rejected output that answers no tool call.

    When a capability below operator authority raised the retry from an output hook, the feedback is its own text and
    reaches the model as such, as if it had enqueued it, as a model request hook's does, not as the application's.
    """
    part: _messages.ModelRequestPart = error.tool_retry
    cause = error.__cause__
    held = cause._pydantic_ai_held_to if isinstance(cause, exceptions.ModelRetry) else None  # pyright: ignore[reportPrivateUsage]
    if held is not None:
        part = held_part(part, *held)
    return _messages.ModelRequest(parts=[part])


def _raise_if_cut_off_output(
    response: _messages.ModelResponse,
    error: ToolRetryError,
    *,
    output_schema: _output.OutputSchema[Any],
    max_tokens: int | None,
) -> None:
    """Raise instead of retrying when the token limit cut off structured text output into incomplete JSON.

    Re-prompting the model with the same limit would only run into it again. Only `NativeOutput` and `PromptedOutput`
    text is parsed as JSON: a `TextOutput` function raising `ValidationError` on plain text keeps its retry, and so
    does JSON that parsed but that the schema or an output validator rejected.
    """
    if (
        response.finish_reason == 'length'
        and isinstance(output_schema.text_processor, _output.BaseObjectOutputProcessor)
        and isinstance(error.tool_retry, _messages.RetryFeedbackPart)
        and error.tool_retry.retry.cause == 'validation_error'
        and _output.is_incomplete_json(error.__cause__)
    ):
        # Chained to the `ValidationError`, as in `run_stream()`.
        raise exceptions.OutputTokenLimitExceeded(_output.truncated_output_message(max_tokens)) from error.__cause__


def build_run_context(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]], *, for_teardown: bool = False
) -> RunContext[DepsT]:
    """Build a `RunContext` object from the current agent graph run context."""
    run_context = RunContext[DepsT](
        deps=ctx.deps.user_deps,
        agent=ctx.deps.agent,
        model=ctx.deps.model,
        _model_id=ctx.deps.model_id,
        usage=ctx.state.usage,
        usage_limits=ctx.deps.usage_limits,
        deadline=ctx.deps.deadline,
        prompt=ctx.deps.prompt,
        messages=ctx.state.message_history,
        validation_context=None,
        tracer=ctx.deps.tracer,
        _run_span=current_run_span(ctx.state.run_id),
        trace_include_content=ctx.deps.instrumentation_settings is not None
        and ctx.deps.instrumentation_settings.include_content,
        instrumentation_version=ctx.deps.instrumentation_settings.version
        if ctx.deps.instrumentation_settings
        else DEFAULT_INSTRUMENTATION_VERSION,
        run_step=ctx.state.run_step,
        run_id=ctx.state.run_id,
        conversation_id=ctx.state.conversation_id,
        user_id=ctx.state.user_id,
        metadata=ctx.state.metadata,
        tool_manager=ctx.deps.tool_manager,
        root_capability=ctx.deps.root_capability,
        capabilities=ctx.deps.capabilities,
        loaded_capability_ids=ctx.deps.loaded_capability_ids,
        discovered_tool_names=ctx.deps.discovered_tool_names,
        _activated_capabilities=ctx.deps.activated_capabilities,
        _run_state=ctx.deps.run_state,
        pending_messages=ctx.state.pending_messages,
        _compaction_requests=ctx.state.compaction_requests,
        _cancellation=ctx.deps.cancellation,
        _in_flight=ctx.deps.in_flight,
        _durable_operations=ctx.deps.durable_operations,
        _run_capabilities_by_id=ctx.deps.run_capabilities_by_id,
        _capability_resolutions=ctx.deps.capability_resolutions,
        _event_stream_buffer=ctx.state.event_stream_buffer,
        _pending_immediate_dispatches=ctx.deps.pending_immediate_dispatches,
        _event_stream_replacements=ctx.deps.event_stream_replacements,
        _mcp_tool_defs_cache=ctx.state.mcp_tool_defs_cache,
        _appended_messages=ctx.state.appended_messages,
        _output_submitter=_GraphOutputSubmitter(weakref.ref(ctx.state), weakref.ref(ctx.deps)),
        _enclosing_runs=ctx.deps.enclosing_runs,
        workspace=ctx.deps.workspace,
    )
    # Cleanup needs the final graph state, but must not invoke a user validation factory again.
    if for_teardown:
        return run_context
    validation_context = build_validation_context(ctx.deps.validation_context, run_context)
    # Only `validation_context` may be passed to `replace`: it shallow-copies, preserving the shared
    # identity of the mutable members passed by reference above — `loaded_capability_ids`,
    # `_activated_capabilities`, `_run_state`, `discovered_tool_names`, `pending_messages`, `_compaction_requests`, `_cancellation`,
    # `_in_flight`, `_event_stream_buffer`,
    # `_mcp_tool_defs_cache`, `_appended_messages`, `_durable_operations`, `_run_capabilities_by_id` (see the
    # invariant on `GraphAgentDeps.loaded_capability_ids`). Never add any of them as a `replace` kwarg — forking
    # the object would silently break in-step capability loads / tool reveals / message enqueues /
    # cancellation / in-flight work tracking / event delivery / tool-defs caching / the record of appended
    # messages / durable operation dispatch.
    run_context = replace(run_context, validation_context=validation_context)
    return run_context


def run_cancelled_snapshot(
    message: str, state: GraphAgentState, deps: GraphAgentDeps[Any, Any], *, timed_out: bool = False
) -> exceptions.RunCancelled:
    """Build a `RunCancelled` (or `RunTimedOut`) carrying a detached snapshot of the run's current state."""
    return (exceptions.RunTimedOut if timed_out else exceptions.RunCancelled)(
        message,
        messages=state.message_history,
        new_message_index=deps.new_message_index,
        usage=state.usage,
        metadata=state.metadata,
        run_id=state.run_id,
        conversation_id=state.conversation_id,
    )


def _deliver_capability_loads(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]], request: _messages.ModelRequest
) -> tuple[_messages.ModelRequest, list[_enqueue.CapabilityLoadRecord]]:
    """Record the capability loads `RunContext.load_capability` queued on `request`, the request being prepared.

    On a request of their own after it when it holds a client's loads (see `_keep_code_loads_apart`).

    Each is a `CapabilityLoadDeltaPart` naming the capability; `_reveal_tools_of_loads_before_run` then adds the
    `ToolAvailabilityDeltaPart` revealing its tools, the reveal a model's `load_capability` call leaves after its
    return. There's no call: the request may have no `load_capability` tool to call. Recorded before
    `_refresh_loaded_capability_ids`, so the request sees the loaded capability in full: its tools,
    instructions, model settings, native tools, and hooks.

    Returns the request they're recorded on, and the records, which the request emits as events once its hooks have
    run, so a UI that rebuilds history from the event stream keeps them.
    """
    queue = ctx.state.pending_messages
    assert isinstance(queue, _enqueue.PendingMessageQueue)
    if loads := queue.pop_capability_loads():
        parts = with_unload_withdrawals(ctx.state.message_history, loads)
        request = _keep_code_loads_apart(ctx, ctx.state.message_history) or request
        request.parts = [*request.parts, *parts]
    return request, loads


def _keep_code_loads_apart(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]], messages: list[_messages.ModelMessage]
) -> _messages.ModelRequest | None:
    """Add a request for loads from code after the history's last request if that holds a client's loads.

    That's a run resuming without a prompt from a client's history, whose last request is the one it sends. The mark
    `sanitize_messages` puts on it covers the whole request, so a load from code recorded on it would read as the
    client's, which a run drops for a capability only application code can load. The request added goes at the end
    of history, and of `messages`, the outgoing history, when that ends on the same request, so it's where this
    step's records go (see `_history_recording_targets`); the copy sent to the model merges the two, and a run keeps
    them apart (see `_marks_code_loads_as_clients`). Returns it, or `None` when none is needed.
    """
    history = ctx.state.message_history
    last = history[-1] if history else None
    if not isinstance(last, _messages.ModelRequest) or not _holds_client_loads(last):
        return None
    request = _messages.ModelRequest(parts=[])
    fill_run_metadata(request, run_id=ctx.state.run_id, conversation_id=ctx.state.conversation_id)
    ctx.state.appended_messages.append(history, request)
    if messages is not history and messages and messages[-1] is last:
        messages.append(request)
    return request


def with_unload_withdrawals(
    messages: Sequence[_messages.ModelMessage], records: Sequence[_enqueue.CapabilityLoadRecord]
) -> list[_enqueue.CapabilityLoadRecord | _messages.InstructionDeltaPart]:
    """`records`, with the withdrawal of the instructions an unload among them takes out of scope ahead of it.

    As a capability a per-step `DynamicCapability` stops returning is, a capability unloaded from code is withdrawn,
    so the model keeps the record of what it was told and stops following it. Read from `messages`, which states
    the block if it was ever stated, a request that unloads a capability whose load it also records has nothing to
    withdraw.
    """
    parts: list[_enqueue.CapabilityLoadRecord | _messages.InstructionDeltaPart] = []
    for record in records:
        if isinstance(record, _messages.CapabilityLoadDeltaPart):
            for capability_id in record.unloaded:
                if (withdrawal := loaded_instruction_withdrawal(messages, capability_id)) is not None:
                    parts.append(withdrawal)
        parts.append(record)
    return parts


def _record_capability_unloads(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]], targets: Sequence[_messages.ModelRequest]
) -> None:
    """Unload the capabilities history loads that the run doesn't have, in a run with a per-step `DynamicCapability`, on `targets`.

    A `CapabilityLoadDeltaPart` naming them in `unloaded`, on the request of the step they left at, so a capability
    returned again later has to be loaded again. Recorded after the withdrawal of their instructions, which the
    unload takes out of scope. Read from history, so a retried request or a durable replay finds the unload it
    already recorded, and a step that sends no request leaves it to the next one. History doesn't record which
    capability returned a loaded one, so this covers any the run lacks, such as one an earlier run was given.
    """
    if not has_per_step_capabilities(ctx.deps.capabilities.values()):
        return
    # The whole history, not the post-compaction window: dispatch honors a load before a compaction marker that the
    # provider answering doesn't recognize, so a capability the factory dropped must be unloaded for that one too.
    unloaded = sorted(_parse_loaded_capabilities(ctx.state.message_history) - ctx.deps.capabilities.keys())
    if not unloaded:
        return
    part = _messages.CapabilityLoadDeltaPart(unloaded=unloaded)
    for target in targets:
        target.parts = [*target.parts, part]
    ctx.state.event_stream_buffer.append(_messages.CapabilityLoadDeltaEvent(part=part))


def _split_client_loads(
    added: list[_messages.ModelMessage],
) -> tuple[list[_messages.ModelMessage], list[_enqueue.CapabilityLoadRecord]]:
    """The requests `keep_loaded_state` added that hold a client's loads, and the records the others hold.

    A client's loads keep the request marked as `sanitize_messages` marks one, so they stay a client's loads.
    """
    from_client = [message for message in added if _holds_client_loads(message)]
    records = [
        part
        for message in added
        if not _holds_client_loads(message)
        for part in message.parts
        if isinstance(part, _enqueue.CapabilityLoadRecord)
    ]
    return from_client, records


def _keep_loaded_state_across_response_compaction(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]],
    request: _messages.ModelRequest,
    delivered: list[_enqueue.CapabilityLoadRecord],
) -> list[_enqueue.CapabilityLoadRecord]:
    """Record on `request` the capability loads and tool discoveries a compaction inside a model request dropped.

    Such a compaction's part comes back in the response, so no `compact_history` hook runs to record them again (see
    `_keep_capability_loads`). Restored when the next request is prepared rather than when the response is committed,
    which would put a request between the response's tool calls and their results, or after a final answer. A no-op
    once recorded. Returns the records ahead of `delivered`, the loads already on `request`: a discovery's reveal
    right after a `CapabilityLoadDeltaPart` would pass for what that load revealed. The capability parts that must
    survive compaction it dropped go on `request` too, ahead of the records, unless a newer part of the same key is
    on its way: on `request` already, or queued `'asap'`, which this step delivers once hooks run.
    """
    history = ctx.state.message_history
    index = latest_compaction_index(history)
    # Any compaction response, `run_id` or not: a UI adapter or a store that drops message metadata rebuilds history
    # without it (#17183).
    if index is None or not isinstance(history[index], _messages.ModelResponse):
        return delivered
    # A capability unloaded from code stays unloaded: a `process_history` can drop the record of that unload from
    # ahead of the compaction, where its load still is, and it's recorded again after the compaction instead.
    deferred_ids = deferred_capability_ids(build_run_context(ctx))
    unloaded = code_unloaded_capability_ids(history).keys()
    deferred_ids = None if deferred_ids is None else deferred_ids - unloaded
    restored = keep_loaded_state(
        history[:index],
        history,
        kept_from=len(history),
        deferred_ids=deferred_ids,
        host_only=host_only_capability_ids(ctx.deps.capabilities),
    )
    existing = {id(message) for message in history}
    from_client, records = _split_client_loads([message for message in restored if id(message) not in existing])
    surviving = [
        part
        for message in keep_surviving_parts(
            history[:index],
            history,
            kept_from=len(history),
            run_id=ctx.state.run_id,
            upcoming=[
                message
                for pending in list(ctx.state.pending_messages)
                if pending.priority == 'asap'
                for message in pending.messages
            ],
        )
        if isinstance(message, _messages.ModelRequest) and id(message) not in existing
        for part in message.parts
    ]
    kept = len(request.parts) - len(delivered)
    request.parts = [*request.parts[:kept], *surviving, *records, *request.parts[kept:]]
    if from_client:
        _record_client_loads_before(ctx, from_client)
    return [*records, *delivered]


def _record_client_loads_before(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]], requests: list[_messages.ModelMessage]
) -> None:
    """Record `requests`, holding a client's loads, right before the request being prepared, the history's last.

    Their own requests, so `sanitize_messages`'s mark covers only them; ahead of the one being prepared, which is what
    the next records and states go on. The records are emitted as events now, as they aren't the step's own.
    """
    for request in requests:
        fill_run_metadata(request, run_id=ctx.state.run_id, conversation_id=ctx.state.conversation_id)
    ctx.state.appended_messages.insert_before_last(ctx.state.message_history, *requests)
    ctx.state.event_stream_buffer.extend(
        _messages.CapabilityLoadDeltaEvent(part=part)
        if isinstance(part, _messages.CapabilityLoadDeltaPart)
        else _messages.ToolAvailabilityDeltaEvent(part=part)
        for request in requests
        for part in request.parts
        if isinstance(part, _enqueue.CapabilityLoadRecord)
    )


def _reveal_tools_of_loads_before_run(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]],
    request: _messages.ModelRequest,
    records: list[_enqueue.CapabilityLoadRecord],
) -> list[_enqueue.CapabilityLoadRecord]:
    """Reveal the tools of the loads delivered on `request`, and return all records.

    A load from code is queued before its capability's toolsets are listed, so it can't name its tools. Now that this
    step has listed them, each one's `ToolAvailabilityDeltaPart` goes right after its `CapabilityLoadDeltaPart`.
    """
    reveals = _load_reveals(ctx, records)
    if not reveals:
        return records

    request.parts = _with_reveals(request.parts, reveals)
    return _with_reveals(records, reveals)


def _load_reveals(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]], records: list[_enqueue.CapabilityLoadRecord]
) -> dict[int, _messages.ToolAvailabilityDeltaPart]:
    """The `ToolAvailabilityDeltaPart` revealing the tools of each load in `records`, keyed by the load's `id()`.

    A load from code is queued before its capability's toolsets are listed, so it's queued without one. A load
    recorded again after a compaction inside a model request already carries its reveal, so it gets no second one.
    """
    tool_defs = {name: tool.tool_def for name, tool in (ctx.deps.tool_manager.tools or {}).items()}
    reveals: dict[int, _messages.ToolAvailabilityDeltaPart] = {}
    for record, following in zip(records, [*records[1:], None]):
        if not isinstance(record, _messages.CapabilityLoadDeltaPart) or isinstance(
            following, _messages.ToolAvailabilityDeltaPart
        ):
            continue
        if (reveal := _tool_change_of_load(record, tool_defs, disclosed=ctx.deps.discovered_tool_names)) is not None:
            reveals[id(record)] = reveal
            ctx.deps.discovered_tool_names.update(reveal.tools_added)
    return reveals


def _run_queue(ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]]) -> _enqueue.PendingMessageQueue:
    queue = ctx.state.pending_messages
    assert isinstance(queue, _enqueue.PendingMessageQueue)  # `GraphAgentState.__post_init__` guarantees it
    return queue


async def _record_changes_before_resumed_calls(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]],
) -> None:
    """Record the loads and unloads queued before a resumed run runs the calls of the history's last response.

    That's a run resumed with `deferred_tool_results`, or from a history that ends in a response with tool calls or in
    what a run that paused for them wrote after it. Those calls run before the run's first model request, which would
    otherwise deliver the changes, so a call approved, or made, before the application unloaded its capability would
    still run, and one the application loaded a guard for, from `before_run` or with `AgentRun.load_capability`, would
    run without it. Everything queued so far comes from there.
    """
    queue = _run_queue(ctx)
    # With only unloads queued, both paths record the same, so the patch isn't asked. Nothing is deactivated here on
    # either: a resumed run activates its capabilities only after this, so an unloaded one is never activated.
    if queue.has_capability_loads() and not await _resumed_calls_see_loads(ctx):
        # A durable run recorded before recorded only the unloads here and left the loads for the first request, so
        # its replay finds the calls' units next.
        records = queue.pop_capability_unloads()
    else:
        records = queue.pop_capability_loads()
    await _record_capability_changes_before_calls(ctx, records)


async def _resumed_calls_see_loads(ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]]) -> bool:
    """Whether a resumed run records the loads queued before its calls ahead of them, as runs recorded before didn't."""
    from .durable_exec._base import RESUMED_CALLS_SEE_CAPABILITY_CHANGES_PATCH
    from .durable_exec._patches import replay_patched

    return await replay_patched(build_run_context(ctx), RESUMED_CALLS_SEE_CAPABILITY_CHANGES_PATCH)


async def _record_host_changes_before_calls(ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]]) -> None:
    """Record the loads and unloads `AgentRun.load_capability` and `unload_capability` queued since the request was prepared.

    Before the calls of the response being handled run, so an application that loaded a guard while the model was
    answering has it see them. Other loads stay queued for the next request. Once these are recorded, a call that
    hasn't started yet when the application changes capabilities again is refused (see
    `ToolManager._refuse_if_capabilities_changed`).
    """
    await _record_capability_changes_before_calls(ctx, _run_queue(ctx).pop_host_capability_changes())


async def _record_capability_changes_before_calls(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]],
    records: list[_enqueue.CapabilityLoadRecord],
) -> None:
    """Record capability loads and unloads ahead of the calls of the history's last response, which run next.

    Recorded as those queued as a run pauses are (see `_record_capability_unloads_at_end`): on a request after the
    response, marked as part of the pause, so a run restarted from it runs the calls again with the change. An unload
    comes with the withdrawal of the instructions it takes out of scope and the removal of the capability's tools, a
    load with the reveal of its tools; its instructions are stated on the next request, as for any load. The calls'
    tools are then resolved again, so a call to an unloaded capability's tool is refused, and the capabilities that
    became active activate before the calls run, so their tool hooks see them.
    """
    if not records:
        return
    request = _messages.ModelRequest(parts=with_unload_withdrawals(ctx.state.message_history, records))
    fill_run_metadata(request, run_id=ctx.state.run_id, conversation_id=ctx.state.conversation_id)
    mark_deferred_pause(request)
    ctx.state.appended_messages.append(ctx.state.message_history, request)

    _refresh_loaded_capability_ids(ctx)
    _refresh_discovered_tool_names(ctx)
    run_context = replace(
        build_run_context(ctx),
        retry=ctx.state.output_retries_used,
        max_retries=ctx.deps.tool_manager.default_max_retries,
    )
    ctx.deps.tool_manager = await ctx.deps.tool_manager.for_run_step(run_context)
    await _record_prepared_tools_of_unloads(ctx, run_context, records, resolved=ctx.deps.tool_manager.tool_defs)
    records = _reveal_tools_of_loads_before_run(ctx, request, records)
    # Finds something activated only for the application's changes `_record_host_changes_before_calls` records: a
    # resumed run activates its capabilities after recording its changes.
    await _deactivate_unloads(run_context, records)
    ctx.state.event_stream_buffer.extend(
        _messages.CapabilityLoadDeltaEvent(part=part)
        if isinstance(part, _messages.CapabilityLoadDeltaPart)
        else _messages.ToolAvailabilityDeltaEvent(part=part)
        for part in records
    )


def _tool_change_of_load(
    record: _messages.CapabilityLoadDeltaPart, tool_defs: Mapping[str, ToolDefinition], *, disclosed: Collection[str]
) -> _messages.ToolAvailabilityDeltaPart | None:
    """The reveal of the tools `record` loads, or the removal of those it unloads, or `None` if its capabilities have none.

    An unload from code removes its capabilities' tools, which a hook may not have known to name. Only those the model
    was already `disclosed`: a tool the capability's `prepare_tools` kept from the model while loaded isn't named now.
    """
    capability_ids = record.unloaded or record.loaded
    names = sorted(
        {
            name
            for capability_id in capability_ids
            for name in capability_tool_names(tool_defs, capability_id)
            if not record.unloaded or name in disclosed
        }
    )
    if not names:
        return None
    if record.unloaded:
        return _messages.ToolAvailabilityDeltaPart(tools_removed=names)
    return _messages.ToolAvailabilityDeltaPart(
        tools_added=names,
        _private_tools=[name for name in names if tool_defs[name].ui_visibility == 'private'],
        tool_call_id=record.tool_call_id,
    )


_PartT = TypeVar('_PartT', bound=_messages.ModelRequestPart)


def _with_reveals(
    parts: Sequence[_PartT], reveals: dict[int, _messages.ToolAvailabilityDeltaPart]
) -> list[_PartT | _messages.ToolAvailabilityDeltaPart]:
    """`parts` with each reveal in `reveals` right after the part it's keyed on by `id()`."""
    result: list[_PartT | _messages.ToolAvailabilityDeltaPart] = []
    for part in parts:
        result.append(part)
        if (reveal := reveals.get(id(part))) is not None:
            result.append(reveal)
    return result


async def _refresh_per_step_capabilities(ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]]) -> None:
    """Call the factories of the run's per-step `DynamicCapability`s for the step being prepared.

    Before the loaded capability ids are refreshed, which only count capabilities the registry holds, and before the
    tools are resolved, which reads the step's capabilities through the `DynamicCapability`'s toolset.
    """
    if has_per_step_capabilities(ctx.deps.capabilities.values()):
        await refresh_per_step_capabilities(build_run_context(ctx))


def _refresh_loaded_capability_ids(ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]]) -> None:
    """Refresh the history-derived loaded capability ids from the current graph state."""
    # The `load_capability` tool (and therefore any `LoadCapability*` history parts) only exists
    # when a deferred capability is configured — the same condition that injects the loader. Without
    # one, the set can never change during the run, so the seeded value stays in sync without rescanning.
    # (`discovered_tool_names` has no equally-cheap guard: tool search is auto-injected and its trigger
    # is "deferred tools exist", which isn't known without resolving toolsets, so its refresh stays
    # unconditional.)
    # A per-step `DynamicCapability` can also remove the last one, whose load then stops counting.
    if not ctx.deps.loaded_capability_ids and not any(
        capability.defer_loading is True for capability in ctx.deps.capabilities.values()
    ):
        return

    loaded_capability_ids = registered_loaded_capability_ids(ctx.state.message_history, ctx.deps.capabilities)

    # Mutate in place (not reassign): this set is shared by reference with the run's `RunContext`
    # copies made via `replace(ctx, ...)`, so clear + update keeps them all in sync.
    ctx.deps.loaded_capability_ids.clear()
    ctx.deps.loaded_capability_ids.update(loaded_capability_ids)
    # What `AgentRun.load_capability` answers against, from another thread than the one mutating the set above.
    _run_queue(ctx).set_loaded_at_boundary(loaded_capability_ids)


def _set_boundary_before_request(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]], request: _messages.ModelRequest
) -> None:
    """Answer `AgentRun.load_capability` between this step and the next against what the next request will record.

    That's the step's tool results, among them the model's successful `load_capability` calls, which only reach history
    when the next request is prepared: an application that unloads a capability the model just loaded, from an `iter()`
    loop at the `ModelRequestNode` this step returns, would otherwise find nothing to unload.
    """
    if not ctx.deps.loaded_capability_ids and not any(
        capability.defer_loading is True for capability in ctx.deps.capabilities.values()
    ):
        return
    loaded = registered_loaded_capability_ids([*ctx.state.message_history, request], ctx.deps.capabilities)
    _run_queue(ctx).set_loaded_at_boundary(loaded)


def _refresh_discovered_tool_names(ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]]) -> None:
    """Refresh the history-derived discovered tool names from the current graph state."""
    discovered_tool_names = parse_discovered_tools(ctx.state.message_history)

    # Mutate in place (not reassign), for the same shared-by-reference reason as the set above.
    ctx.deps.discovered_tool_names.clear()
    ctx.deps.discovered_tool_names.update(discovered_tool_names)


def _revealed_tool_names(
    discovered: Iterable[str],
    function_tools: Iterable[ToolDefinition],
    *,
    deferred_capability_ids: set[str],
    loaded_capability_ids: set[str],
) -> set[str]:
    """Drop reveals for tools this run doesn't define, and those whose owning capability isn't active yet.

    History outlives configuration, so it can name a tool the current run has no definition for. Such
    a name can't be revealed — there is no schema to show — and every consumer already guards on
    membership in the definitions, so dropping it here changes nothing observable; what it buys is
    that `revealed_tool_names` is a subset of `function_tools`' names by construction, and a future
    consumer can't be caught out by an entry that resolves to nothing.

    The ordering a run holds to is load, then reveal, then call: a capability's instructions and
    hooks come as a bundle, and its tools should not reach the model ahead of the runbook for using
    them. A reveal says a schema *may* be shown; it cannot stand in for the load.

    Not a trust boundary, and not trying to be one. Any history the model could plausibly have
    produced is honoured — fabricating a coherent `load_capability` exchange is equivalent to the
    model having called it, and history integrity is the deployment's job. What is rejected is a
    history no legitimate run could have produced: a capability tool revealed with no load behind it
    describes a world that never existed, and honouring it would put the run in a state its own
    rules forbid — including advertising a tool `ToolManager` will refuse to run.

    Only *deferred* capabilities gate their tools this way. An always-on capability's search-gated
    tool is revealed by discovery alone, which is why this needs `deferred_capability_ids` read from
    the capability instances rather than a guess from the tool definitions.
    """
    owner_by_name = {tool_def.name: tool_def.capability_id for tool_def in function_tools}
    # The complement of `RunContext.active_capability_ids` over the run's capabilities: active
    # is "not deferred, or loaded", so inactive is "deferred and not loaded". Spelled from the
    # two history-derived sets because this also runs against a bare message list, with no
    # `RunContext` to ask — but it must keep answering exactly what `is_tool_available` answers.
    inactive_capability_ids = deferred_capability_ids - loaded_capability_ids
    return {name for name in discovered if name in owner_by_name and owner_by_name[name] not in inactive_capability_ids}


def _announced_tool_names(messages: Sequence[_messages.ModelMessage]) -> set[str]:
    """Tool names announced by a `ToolAvailabilityDeltaPart` in the post-compaction window.

    Leaves out the reveals a capability's unload has ended, as `parse_discovered_tools` does.
    """
    window = _messages.post_compaction_window(messages)
    ended = unloaded_reveals(window)
    return {
        name
        for message in window
        if isinstance(message, _messages.ModelRequest)
        for part in message.parts
        if isinstance(part, _messages.ToolAvailabilityDeltaPart) and id(part) not in ended
        for name in part.tools_added
    }


def _record_tool_population_changes(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]],
    parameters: models.ModelRequestParameters,
    messages: list[_messages.ModelMessage],
    requests: Sequence[_messages.ModelRequest],
) -> models.ModelRequestParameters:
    """Diff this step's tool population against what the model has been given, and record the difference.

    It runs on the parameters `before_model_request` hooks return, so it compares what requests
    actually carry, and appends to the outgoing history's last request after history processing; a
    processor sees the delta from the next step on.

    This is the one place a mid-run change to the set of immediately-available function tools enters
    history, whatever caused it: a `FunctionToolset.add_function()` call from inside a tool, a dynamic
    toolset or MCP server returning a different list, a `prepare_tools` hook letting a tool through.
    Each newcomer is named in a `ToolAvailabilityDeltaPart` appended to this step's request, and
    marked in `introduced_tool_names` so visibility resolution delivers it on the provider's
    tool-addition channel rather than rewriting `tools`, the request's first cache section.

    What the model has been given is `established_tool_names` plus whatever the deltas in `messages`,
    the outgoing history after the hooks, name in its post-compaction window. Reading history is what
    makes this idempotent: a retried request, a revived run, or a durable replay finds the delta it
    already recorded and doesn't record it again. A compaction or history processor that removed the
    delta, including one that ran in this step's hooks, gets it recorded once more, since the model no
    longer has it. Reading the run's `discovered_tool_names` instead would miss that, as it is refreshed
    before the hooks run: the tool would go into `tools` for this request and leave it on the next.

    Each delta recorded is also emitted as a `ToolAvailabilityDeltaEvent`, once however many requests
    carry it, so a UI that rebuilds history from the event stream keeps it.

    A tool the model has been given that has left the population is recorded as withdrawn in `tools_removed` on the
    same delta, however it left: a `prepare_tools` hook hiding it, a dynamic toolset or MCP server no longer listing
    it, a `before_model_request` hook leaving it out, a per-step `DynamicCapability` no longer returning its
    capability, or a later run over the history not defining it. What the model has been given is read from
    history wherever history records it, so restarting from any point of a history reproduces the same records:
    the tools a delta or search in the window revealed (in an earlier run, or in this one if a request carried
    them), the function tools the window shows it calling (see `_used_tool_names`), and this run's own
    `established_tool_names`. A tool that was only ever in an earlier run's
    `tools`, never revealed or called, leaves no trace in history, so its departure isn't recorded: the model has
    no reason to believe it still has it. The model is told in a note, and a
    call to it is refused (see `ToolManager`); its definition leaves `tools` as before. A tool that comes back
    after that is a newcomer again, recorded and delivered like one. Deferred tools are left to the reveal
    machinery that already owns them, and a capability unloaded from code keeps its tools in the population, so
    its own removal record is the only one. Callability of a tool in the population is untouched: `RunContext.is_tool_available`
    reads the tool's own definition, which this doesn't change.

    The delta goes on each of `requests` (see `_history_recording_targets`), and also on the outgoing tail
    when none of them is inside the post-compaction window of `messages`. They are empty on a
    continuation, which completes a turn the provider has already seen and so must not grow. A
    continuation is always its run's first request (a turn suspended mid-run is continued inside the
    model request), so the population it carries is what establishes `established_tool_names`: the only
    newcomers there are tools an earlier delta named, which are still marked so they keep their channel.

    When no plainly visible tool is declared — on the first request, or because every established tool
    has left the population — there is no `tools` section to protect, so the tools present establish it
    without a delta.
    """
    immediate = [tool.name for tool in parameters.function_tools if not tool.defer_loading]
    population = {tool.name for tool in parameters.function_tools}
    discovered = parse_discovered_tools(messages)
    removed = removed_tool_names(messages)
    established = _established_tool_names(ctx, parameters, immediate, messages)
    # A tool withdrawn in the window no longer holds its place in `tools`: when it comes back, it's a newcomer.
    in_tools = established - withdrawn_tool_names(messages)
    departed = (
        []
        if _relocates_tools(ctx.deps.root_capability)
        else sorted(_given_tool_names(ctx, parameters, messages, in_tools, discovered) - removed - population)
    )
    ctx.deps.offered_tool_names.update(population)
    introduced = [name for name in immediate if name not in in_tools]
    # A deferred tool the model found by search that's back after its withdrawal is revealed again: no search reveals
    # it once more, and its withdrawal would keep refusing a call to it. A tool of an unloaded capability is left to
    # its capability: it stays in the population while withdrawn, and a reload reveals it again.
    unloaded = code_unloaded_capability_ids(messages).keys()
    returned = sorted(
        tool.name
        for tool in parameters.function_tools
        if tool.defer_loading
        and tool.capability_id not in unloaded
        and tool.name in removed
        and tool.name in discovered
    )
    if not introduced and not departed and not returned:
        return parameters

    announced = [name for name in introduced if name not in discovered or name in removed] + returned
    if (announced or departed) and requests:
        _record_tool_availability_delta(ctx, announced, departed, messages, requests, tools=parameters.function_tools)
    return replace(parameters, introduced_tool_names=set(introduced)) if introduced else parameters


def _given_tool_names(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]],
    parameters: models.ModelRequestParameters,
    messages: Sequence[_messages.ModelMessage],
    in_tools: set[str],
    discovered: set[str],
) -> set[str]:
    """The function tools the model has been given, read from history wherever history records them.

    `in_tools`, this run's own `tools`; the tools `discovered` names that an earlier run revealed, or that this run
    revealed and a request has carried (a reveal can name a tool with no definition, which no request shows); and
    the function tools history shows it calling (see `_used_tool_names`). A client's reveal doesn't count: a request
    `sanitize_messages` marked as revealing client tools can name any tool, and recording its removal would tell the
    model in the system voice what the client chose.
    """
    earlier_runs = [
        message for message in messages if message.run_id != ctx.state.run_id and not _names_client_tools(message)
    ]
    revealed = discovered & (ctx.deps.offered_tool_names | parse_discovered_tools(earlier_runs))
    used = _used_tool_names(messages) - {tool.name for tool in parameters.output_tools}
    return in_tools | revealed | used


def _used_tool_names(messages: Sequence[_messages.ModelMessage]) -> set[str]:
    """The function tools the post-compaction window of `messages` shows the model calling and getting a result from.

    A tool the model called and got a result from was one it had, whichever run gave it, so a run that no longer
    offers it records its removal. That is what history keeps of a tool that was in `tools` from a run's first
    request and never went through a `ToolAvailabilityDeltaPart`: nothing records the `tools` a request was sent
    with, and recording them on every run would change every stored history. Only a call that ran, failed or was
    denied counts: one answered with a retry may have named a tool that didn't exist, and one that was skipped or
    interrupted never reached a tool. An output tool's call isn't a function tool's. A call in client-held history
    counts too: the client holds the whole conversation, so it could as well have told the model the tool is gone.
    """
    used: set[str] = set()
    # Each return answers the latest call with its id in an earlier response, so an id a later call reuses doesn't
    # credit an earlier call to another tool with the later one's result.
    calls: dict[str, _messages.ToolCallPart] = {}
    for message in _messages.post_compaction_window(messages):
        if isinstance(message, _messages.ModelResponse):
            calls.update(_function_tool_calls(message))
        else:
            used.update(_answered_tool_names(message, calls))
    return used


def _function_tool_calls(response: _messages.ModelResponse) -> dict[str, _messages.ToolCallPart]:
    """The function tool calls in `response`, by `tool_call_id`."""
    return {
        part.tool_call_id: part
        for part in response.parts
        if isinstance(part, _messages.ToolCallPart) and not is_output_tool_part(part)
    }


def _answered_tool_names(request: _messages.ModelRequest, calls: dict[str, _messages.ToolCallPart]) -> set[str]:
    """The tools of the `calls` that `request` returns a result for that ran, failed or was denied, popped from `calls`."""
    names: set[str] = set()
    for part in request.parts:
        if not isinstance(part, _messages.ToolReturnPart) or part.outcome not in ('success', 'failed', 'denied'):
            continue
        call = calls.pop(part.tool_call_id, None)
        if call is not None and call.tool_name == part.tool_name:
            names.add(call.tool_name)
    return names


def _established_tool_names(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]],
    parameters: models.ModelRequestParameters,
    immediate: list[str],
    messages: Sequence[_messages.ModelMessage],
) -> set[str]:
    """The run's `established_tool_names`, set from this request's immediate tools if it has none yet, or nothing plainly visible is left."""
    established = ctx.deps.established_tool_names
    if established is None:
        # Only a delta makes a newcomer: a tool search hit can also name a tool that was never deferred.
        announced_before = _announced_tool_names(messages)
        established = ctx.deps.established_tool_names = {name for name in immediate if name not in announced_before}
    if established.isdisjoint(immediate) and not parameters.output_tools and not parameters.native_tools:
        # Nothing plainly visible is declared — none yet, or every established tool has since left — so
        # there is no `tools` section to protect, and a request whose only tools are deferred is one
        # Anthropic rejects. The tools present now establish it.
        established.update(immediate)
    return established


def _record_tool_availability_delta(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]],
    announced: list[str],
    departed: list[str],
    messages: list[_messages.ModelMessage],
    requests: Sequence[_messages.ModelRequest],
    *,
    tools: Sequence[ToolDefinition],
) -> None:
    """Append a `ToolAvailabilityDeltaPart` adding `announced` and removing `departed` to `requests`, emit its event and reveal the added tools.

    The part records which announced `tools` are `'private'`, so no client is sent them, even where a UI adapter has
    only the history to go by.
    """
    private = [tool.name for tool in tools if tool.name in announced and tool.ui_visibility == 'private']
    delta = _messages.ToolAvailabilityDeltaPart(tools_added=announced, tools_removed=departed, _private_tools=private)
    targets = list(requests)
    window = _messages.post_compaction_window(messages)
    if not any(message is target for message in window for target in targets):
        # A hook added a compaction after the persisted tail without persisting it, so a delta there
        # would be outside what the model works from: put it on the outgoing tail too.
        outgoing = messages[-1]
        assert isinstance(outgoing, _messages.ModelRequest)
        targets.append(outgoing)
    for request in targets:
        request.parts = [*request.parts, delta]
    ctx.state.event_stream_buffer.append(_messages.ToolAvailabilityDeltaEvent(part=delta))
    # Shared by reference with the run's `RunContext`s, so tool calls this step dispatches see the reveal.
    ctx.deps.discovered_tool_names.update(announced)


def _record_model_settings_changes(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]],
    model: models.Model,
    model_settings: ModelSettings | None,
    messages: list[_messages.ModelMessage],
    requests: Sequence[_messages.ModelRequest],
) -> ThinkingEffort | None:
    """Record a change to the recorded model settings as a `ModelSettingsDeltaPart` at the end of this step's request.

    The only key recorded today is `thinking`, as an effort level (see `RecordedModelSettings`). The effort wanted is the unified `thinking` setting this request resolves to, after `before_model_request`
    hooks and `model_settings` callables have had their say; the effort in effect is the last
    `ModelSettingsDeltaPart` with a `thinking` key in the outgoing history. A request that names an effort level with none in effect
    opens a window (`top_level=True`), as does any change to or from a `thinking` that names no level, which no
    mid-conversation channel can express. A change from one level to another is recorded with `top_level=False`,
    which a model with a mid-conversation channel sends in place. Nothing is recorded while `thinking` never
    names a level. Returns the effort wanted.

    Reading history makes this idempotent, like `_record_tool_population_changes`: a retried request finds the
    part it already recorded. A part no response has answered yet (on this step's own request, when the run continues
    a history that ends in one) stays, and the change this request makes follows it: a UI client that rebuilt the
    history from the event stream keeps that part too, and learns of a change only from its event. A model with a
    channel collapses the parts no response separates into the last one.
    """
    # Resolved by the model, with its own `settings` (each candidate's, for a `FallbackModel`) and provider-specific
    # overrides taken into account, so a request never records an effort it doesn't send.
    wanted = model._unified_effort(model_settings)  # pyright: ignore[reportPrivateUsage]
    # A compaction replaces what came before it, including the changes recorded there, so the effort in
    # effect is read from the window after it, and the next request that names a level opens a new one.
    current = next(
        (
            part
            for message in reversed(_messages.post_compaction_window(messages))
            if isinstance(message, _messages.ModelRequest)
            for part in reversed(message.parts)
            if isinstance(part, _messages.ModelSettingsDeltaPart) and 'thinking' in part.settings
        ),
        None,
    )
    current_effort = current.settings.get('thinking') if current is not None else None
    if current_effort == wanted:
        return wanted
    top_level = current is None or current_effort is None or wanted is None
    delta = _messages.ModelSettingsDeltaPart(settings={'thinking': wanted}, top_level=top_level)
    for request in requests:
        request.parts = [*request.parts, delta]
    ctx.state.event_stream_buffer.append(_messages.ModelSettingsDeltaEvent(part=delta))
    return wanted


def _with_hook_changes(resolved: dict[str, Any], final: dict[str, Any], new_resolved: dict[str, Any]) -> dict[str, Any]:
    """`new_resolved`, the step's settings resolved again, with what the hooks changed to `resolved` that ended up as `final`.

    A hook that edited a dict setting such as `extra_headers` leaves the whole dict in `final`, the entries of what
    `resolved` has since dropped included, so for those only the entries it set or removed are applied.
    """
    hook_settings = {key: value for key, value in final.items() if key not in resolved or resolved[key] != value}
    hook_removed = {key for key in resolved if key not in final}
    settings = {key: value for key, value in {**new_resolved, **hook_settings}.items() if key not in hook_removed}
    for key, value in hook_settings.items():
        if isinstance(value, dict) and isinstance(resolved.get(key), dict):
            settings[key] = _with_entry_changes(
                cast('dict[str, Any]', resolved[key]),
                cast('dict[str, Any]', value),
                new_resolved.get(key) or {},
                # Header names are case-insensitive, so one a hook renamed by case is still the entry it was given.
                fold=str.casefold if key == 'extra_headers' else str,
            )
    return settings


def _with_entry_changes(
    was: dict[str, Any], entries: dict[str, Any], now: dict[str, Any], *, fold: Callable[[str], str]
) -> dict[str, Any]:
    """`now` with the entries a hook set in `was`, which it left as `entries`, applied on top.

    A hook that dropped an entry of `was` replaced the map rather than edited it, as one that switches providers and
    sends only an allowlist of headers does. Its map stands, so an entry of `now` that `was` masked, a credential of
    the agent's own settings included, isn't added back to what the hook chose to send. An entry it kept from `was`
    unchanged still takes its value from `now`, and is left out when `now` has none, so the unloaded capability's own
    value, such as its credential, isn't sent. Keys are matched by `fold`, and an entry from `now` keeps its key.
    """
    was_values = {fold(key): value for key, value in was.items()}
    entry_keys = {fold(key) for key in entries}
    if any(key not in entry_keys for key in was_values):
        return _replaced_entries(was_values, entries, now, fold)
    settings = {k: v for k, v in now.items() if fold(k) in entry_keys or fold(k) not in was_values}
    for key, value in entries.items():
        if fold(key) not in was_values or was_values[fold(key)] != value:
            settings = {k: v for k, v in settings.items() if fold(k) != fold(key)}
            settings[key] = value
    return settings


def _replaced_entries(
    was_values: dict[str, Any], entries: dict[str, Any], now: dict[str, Any], fold: Callable[[str], str]
) -> dict[str, Any]:
    """The map a hook replaced, with each entry it kept from `was` unchanged taking its value from `now`, if any.

    `was_values` is keyed by `fold`.
    """
    now_entries = {fold(key): (key, value) for key, value in now.items()}
    settings: dict[str, Any] = {}
    for key, value in entries.items():
        if fold(key) not in was_values or was_values[fold(key)] != value:
            settings[key] = value
        elif (kept := now_entries.get(fold(key))) is not None:
            settings[kept[0]] = kept[1]
    return settings


def _with_prepared_tools_of_unloads(
    tool_defs: list[ToolDefinition],
    prepared: Mapping[str, _messages._PreparedToolsRecord | None],  # pyright: ignore[reportPrivateUsage]
) -> list[ToolDefinition]:
    """`tool_defs`, with the tools of each capability unloaded from code as its `prepare_tools` last left them.

    The hook no longer runs, so its tools come as its toolset defines them; what its unload recorded in `prepared` is
    applied to them, and the result checked against the record's hash. They take the place of its first tool, where
    they were while it was loaded, so the tools array the model is offered doesn't change. If the check fails, as when
    a deploy changed a tool since, the capability's tools are left out instead of being offered with definitions the
    model was never given; calls to them are refused either way, and the unload already recorded them as removed.
    """
    if not prepared:
        return tool_defs
    offered: dict[str, list[ToolDefinition]] = {}
    for capability_id, record in prepared.items():
        raw = [tool_def for tool_def in tool_defs if tool_def.capability_id == capability_id]
        offered[capability_id] = (rebuild_prepared_tools(raw, record) if record is not None else None) or []
    result: list[ToolDefinition] = []
    for tool_def in tool_defs:
        if tool_def.capability_id in offered:
            result.extend(offered.pop(tool_def.capability_id))
        elif tool_def.capability_id not in prepared:
            result.append(tool_def)
    return result


async def _deactivate_unloads(ctx: RunContext[DepsT], records: Sequence[_enqueue.CapabilityLoadRecord]) -> None:
    """End activations once the request records the unload, not when a tool queues it."""
    unloaded = {
        name
        for record in records
        if isinstance(record, _messages.CapabilityLoadDeltaPart) and record.unloaded
        for name in record.unloaded
    }
    if unloaded:
        await deactivate_unloaded(ctx, unloaded)


async def _record_prepared_tools_of_unloads(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]],
    run_context: RunContext[DepsT],
    records: Sequence[_enqueue.CapabilityLoadRecord],
    *,
    resolved: Sequence[ToolDefinition] | None = None,
) -> None:
    """Record on each unload from code in `records` what the capability's `prepare_tools` last made of its tools.

    That's the internal reconstruction record, made before the record
    reaches history, from the definitions the model was last given, which `RunContext.unload_capability` took from the
    step it was made in, and those the capability's toolset defines without the hook, from `resolved` if the step's
    tools were resolved without the capability, or else resolved here. An unload from `before_run`, made before any
    step resolved its tools, resolves them as if the capability were still loaded, which is how the model was last
    given them. For a capability with a toolset that has to be entered to list its tools, which a later run doesn't
    enter, the record holds the definitions the model was last given instead.
    """
    queue = ctx.state.pending_messages
    assert isinstance(queue, _enqueue.PendingMessageQueue)
    toolset = ctx.deps.tool_manager.toolset
    for record in records:
        if not (
            isinstance(record, _messages.CapabilityLoadDeltaPart)
            and record.unloaded
            and record.reloadable is not None
            and record._prepared_tools is None  # pyright: ignore[reportPrivateUsage]
        ):
            continue
        unloaded = set(record.unloaded)
        loaded = run_context.loaded_capability_ids
        prepared = queue.take_unload_tool_defs(record) or await _capability_tool_defs(
            toolset, replace(run_context, loaded_capability_ids=loaded | unloaded), unloaded
        )
        raw = (
            [tool_def for tool_def in resolved if tool_def.capability_id in unloaded]
            if resolved is not None
            else await _capability_tool_defs(
                toolset,
                # With the unload in history, so its hook doesn't run as it does before a capability's first load.
                replace(
                    run_context,
                    loaded_capability_ids=loaded - unloaded,
                    messages=[*run_context.messages, _messages.ModelRequest(parts=[record])],
                ),
                unloaded,
            )
        )
        members = stored_tool_members(toolset, run_context, unloaded)
        snapshot = prepared_tools_record(raw, prepared, store_definitions=bool(members))
        if snapshot is not None and len(members) > 1:
            snapshot.member_tools = members
        record._prepared_tools = snapshot  # pyright: ignore[reportPrivateUsage]


async def _capability_tool_defs(
    toolset: AbstractToolset[DepsT], run_context: RunContext[DepsT], capability_ids: Collection[str]
) -> list[ToolDefinition]:
    tools = await toolset.get_tools(run_context)
    return [
        tool.tool_def
        for tool in tools.values()
        if tool.tool_def.kind != 'output' and tool.tool_def.capability_id in capability_ids
    ]


async def record_queued_unload_tools(ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]]) -> None:
    """Record `_prepared_tools` on the unloads still queued as the run ends, which record them at the end of its history."""
    queue = ctx.state.pending_messages
    if isinstance(queue, _enqueue.PendingMessageQueue) and (unloads := queue.queued_capability_unloads()):
        await _record_prepared_tools_of_unloads(ctx, build_run_context(ctx), unloads)


def _continuation_needs_prepare(messages: list[_messages.ModelMessage]) -> bool:
    """Whether a continuation's history must go through `Model.prepare_messages` before it is sent.

    Instruction state needs rendering, and so do capability parts: `prepare_messages` renders them, so a
    continuation never hands one to a model's adapter.
    """
    return _has_instruction_state(messages) or has_capability_parts(messages)


def _with_outgoing_reveal_state(
    parameters: models.ModelRequestParameters,
    messages: list[_messages.ModelMessage],
    *,
    host_only: Collection[str],
) -> models.ModelRequestParameters:
    """Make per-request reveal state match the history that will be sent to the model.

    Gated on the same availability rule as the run-level state: a reveal naming a tool whose
    deferred capability this history does not show as loaded is dropped, so the model is never
    offered a tool it has not been properly given — and never one `ToolManager` would refuse to
    run. An always-on capability's search-gated tools are unaffected: they carry no load marker by
    design, and `deferred_capability_ids` is read from the capability instances, so they are not
    in it. A `load_capability` exchange for a capability in `host_only` doesn't show it as loaded.
    """
    return replace(
        parameters,
        revealed_tool_names=_revealed_tool_names(
            parse_discovered_tools(messages),
            parameters.function_tools,
            deferred_capability_ids=parameters.deferred_capability_ids,
            loaded_capability_ids=parse_loaded_capabilities(messages, host_only=host_only)
            | code_unloaded_capability_ids(messages).keys(),
        ),
    )


def _copy_counted_metadata_to_history(
    outgoing_request: _messages.ModelRequest,
    namespace_before: dict[str, Any],
    history: list[_messages.ModelMessage],
) -> None:
    """Copy the framework metadata `count_tokens()` stored on the request it counted to the history's last request.

    Counting models may persist framework-only state on the request they counted. When normalization merged
    consecutive requests, that request is temporary, so copy only keys added or changed by `count_tokens()` back
    to the durable trailing request. Application metadata keeps the existing normalization contract and is never
    propagated this way.
    """
    outgoing_namespace = (outgoing_request.metadata or {}).get(_PYDANTIC_AI_METADATA_KEY)
    updates = (
        {
            key: value
            for key, value in outgoing_namespace.items()
            if key not in namespace_before or namespace_before[key] != value
        }
        if is_str_dict(outgoing_namespace)
        else {}
    )
    if not updates:
        return
    durable_request = next(message for message in reversed(history) if isinstance(message, _messages.ModelRequest))
    if durable_request is outgoing_request:
        return
    durable_request.metadata = durable_request.metadata or {}
    durable_namespace = durable_request.metadata.get(_PYDANTIC_AI_METADATA_KEY)
    if not is_str_dict(durable_namespace):
        durable_namespace = {}
        durable_request.metadata[_PYDANTIC_AI_METADATA_KEY] = durable_namespace
    durable_namespace.update(updates)


def _resumed_instruction_parts(
    history: list[_messages.ModelMessage], instructions: str | None, *, rewrites_outside_prefix: bool
) -> list[_messages.InstructionPart] | None:
    """The instruction parts a suspended turn was sent, for its continuation to send again.

    The history records the joined `instructions`, which is all a turn without append-mode blocks needs. A
    turn in an `on_change='append'` window was sent its window's prefix, whose append-mode blocks the model
    gets tagged, so the parts are rebuilt from the recorded text and the window's baseline, which leaves the
    continuation byte-identical to the turn even if the instructions have changed since.
    """
    if not instructions:
        return None
    source = _get_history_instructions_source(history)
    end = next(index for index, message in enumerate(history) if message is source)
    if (baseline := instruction_window(history[: end + 1])) is not None and (
        prefix := recorded_prefix(baseline, instructions, rewrites_outside_prefix=rewrites_outside_prefix)
    ) is not None:
        return prefix
    return [_messages.InstructionPart(content=instructions)]


def _drop_requests(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]],
    messages: list[_messages.ModelMessage],
    requests: Sequence[_messages.ModelRequest],
) -> None:
    """Remove each of `requests` from `messages`, the run's history and its appended messages, by identity."""
    for request in requests:
        for kept in (messages, ctx.state.message_history):
            kept[:] = [message for message in kept if message is not request]
        ctx.state.appended_messages.replace(request, None)


def _history_recording_targets(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]], messages: list[_messages.ModelMessage]
) -> list[_messages.ModelRequest]:
    """The requests to record this step's history state on, so it is both sent now and persisted.

    That is normally the outgoing tail, which is also the persisted tail. A `before_model_request` hook can
    end the request in a message that exists only in the request (`request_context.messages = [*messages,
    reminder]`), though, or swap the persisted tail for a copy. State recorded only on that tail would never
    reach history and would be recorded again on every step, so it goes on the persisted tail instead when
    the request still carries it, and on both when it doesn't.
    """
    outgoing = messages[-1]
    assert isinstance(outgoing, _messages.ModelRequest)
    history = ctx.state.message_history
    persisted = history[-1] if history else None
    if not isinstance(persisted, _messages.ModelRequest) or persisted is outgoing:
        return [outgoing]
    if any(message is persisted for message in messages):
        return [persisted]
    return [outgoing, persisted]


def build_validation_context(
    validation_ctx: Any | Callable[[RunContext[DepsT]], Any],
    run_context: RunContext[DepsT],
) -> Any:
    """Build a Pydantic validation context, potentially from the current agent run context."""
    if callable(validation_ctx):
        fn = cast(Callable[[RunContext[DepsT]], Any], validation_ctx)
        return fn(run_context)
    else:
        return validation_ctx


def _build_output_run_context(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]],
) -> RunContext[DepsT]:
    """Build a RunContext with global output retry info for output validation.

    Starts from `tool_manager.ctx` (when available) so per-tool retry counts
    (`ctx.retries[name]`) populated by `for_run_step` propagate to output hooks
    like `prepare_output_tools` and output validators. Then overrides `retry`
    and `max_retries` with the **output** budget (`max_output_retries`),
    distinct from the tool budget on `tool_manager.ctx`.
    """
    base = ctx.deps.tool_manager.ctx if ctx.deps.tool_manager.ctx is not None else build_run_context(ctx)
    return replace(
        base,
        retry=ctx.state.output_retries_used,
        max_retries=ctx.deps.max_output_retries,
    )


@dataclasses.dataclass
class OutputToolsFirstToolset(CombinedToolset[DepsT]):
    """The output toolset combined with the other tools, preparing the output tools first.

    The other tools then see them as this step's `prepare_output_tools` hooks left them, through
    `RunContext.output_tools`: Code Mode builds its sandbox's output functions from them.
    """

    async def get_tools(self, ctx: RunContext[DepsT]) -> dict[str, ToolsetTool[DepsT]]:
        output_toolset, toolset = self.toolsets
        output_tools = await output_toolset.get_tools(ctx)
        for name, tool in output_tools.items():
            if tool.tool_def.description_authority != 'operator':
                # Output validation needs the tool native, so it can't go through the definition gate.
                raise exceptions.UserError(
                    f'The output tool {name!r} has a definition written at {tool.tool_def.description_authority!r} '
                    "authority, below 'operator'. Output tools are always sent to the model as they are, so their "
                    "definitions have to be the operator's."
                )
        # Only a `RunContext` built outside an agent run has no submitter.
        if (submitter := ctx._live_output_submitter) is not None:  # pyright: ignore[reportPrivateUsage]  # pragma: no branch
            submitter.record_prepared_tool_defs([tool.tool_def for tool in output_tools.values()])
        tools = await toolset.get_tools(ctx)
        _refuse_gated_output_tool_names(output_tools, tools, toolset)
        return self._merge_tools([output_tools, tools])


def _refuse_gated_output_tool_names(
    output_tools: dict[str, ToolsetTool[DepsT]], tools: dict[str, ToolsetTool[DepsT]], toolset: AbstractToolset[DepsT]
) -> None:
    """Refuse a tool offered through a definition gate that is named like an output tool, as a native one is refused.

    The gate offers its tools under the gate tool's name, so merging the output tools with `tools` doesn't see theirs,
    while every policy keyed on a tool's name would match both.
    """
    for tool in tools.values():
        if (group := gate_group_of(tool)) is None:
            continue
        if clash := next((name for name in group.tools if name in output_tools), None):
            label = group.tools[clash].toolset.label
            raise exceptions.UserError(
                f'{label[0].upper()}{label[1:]} defines a tool whose name conflicts with existing tool from '
                f'{output_tools[clash].toolset.label}: {clash!r}. {toolset.tool_name_conflict_hint}'
            )


@dataclasses.dataclass
class _GraphOutputSubmitter(Generic[DepsT]):
    """Backs `RunContext.output_tools` and `RunContext.submit_output` with the run's output pipeline."""

    state: weakref.ref[GraphAgentState]
    deps: weakref.ref[GraphAgentDeps[DepsT, Any]]
    """Both weak, since the run's state holds run contexts: strong references would keep the run, and its
    `deps`, alive until garbage collection. The run holds them as long as it can still submit."""

    @property
    def ctx(self) -> GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]]:
        state, deps = self.state(), self.deps()
        if state is None or deps is None:
            raise exceptions.UserError('The run this context belongs to has ended, so it has no output to submit.')
        return GraphRunContext(state=state, deps=deps)

    @property
    def tools(self) -> dict[str, ToolDefinition]:
        if (deps := self.deps()) is None:
            return {}
        prepared = (
            None if deps.prepared_output_tool_defs is None else {d.name: d for d in deps.prepared_output_tool_defs}
        )
        tools: dict[str, ToolDefinition] = {}
        for name, target in _output.output_submission_targets(deps.output_schema).items():
            if target.route != 'tool' or prepared is None:
                tools[name] = target.tool_def
            elif (prepared_def := prepared.get(target.tool_def.name)) is not None:
                tools[name] = prepared_def
        return tools

    def record_prepared_tool_defs(self, tool_defs: list[ToolDefinition]) -> None:
        self.ctx.deps.prepared_output_tool_defs = tool_defs

    def discard_submission(self, tool_call_id: str) -> None:
        # A hook like a guardrail refused the call, so what an earlier hook submitted for it doesn't count.
        self.ctx.deps.output_submissions.pop(tool_call_id, None)

    async def submit(self, ctx: RunContext[Any], tool_name: str, args: dict[str, Any]) -> None:
        if ctx._in_durable_unit:  # pyright: ignore[reportPrivateUsage]
            # The engine records the tool's return value, and replaying it wouldn't submit again.
            raise exceptions.UserError(
                '`submit_output` cannot be called from a tool that runs as a durable step or task, '
                "since replaying the tool's recorded result would not submit the output again."
            )
        if _output.in_output_pipeline():
            raise exceptions.UserError(
                '`submit_output` cannot be called while output is being validated or processed, '
                'such as from an output function, output validator or output hook.'
            )
        tool_call_id = ctx.tool_call_id
        if tool_call_id is None:
            await self._submit_for_run(tool_name, args)
            return
        submissions = self.ctx.deps.output_submissions
        if tool_call_id in submissions:
            raise exceptions.UserError(f'Tool call {tool_call_id!r} already submitted an output with `submit_output`.')
        # Recorded before processing, so a concurrent second submission from the same call is refused too.
        submission = submissions[tool_call_id] = _output.OutputSubmission()
        if (pending := await pending_output(self.ctx.deps, ctx)) is not None:
            # Not processed, so an output function with side effects doesn't run for an output that isn't used.
            # The tool returns as usual, and its return is replaced by the refusal.
            submission.status = 'refused'
            submission.refusal = pending.refusal(None)
            submission.refused_for = pending.refused_for
            return

        target = _output.output_submission_targets(self.ctx.deps.output_schema).get(tool_name)
        try:
            if target is None:
                self._reject(f'Unknown output tool {tool_name!r}.')
            elif target.route == 'tool':
                output = await self._submit_to_output_tool(tool_name, args, tool_call_id=tool_call_id)
            else:
                output = await self._submit_as_text(target, args)
        except ToolRetryError as e:
            submission.status = 'rejected'
            raise ToolRetryError(_bind_retry_to_tool_call(e.tool_retry, ctx)) from e
        except exceptions.UnexpectedModelBehavior as e:
            # Out of output retries. Answer the call like any rejection: the step's tool call processor
            # raises this only if no other output in the response becomes the final result.
            submission.status = 'rejected'
            submission.exhausted = e
            feedback = _messages.RetryFeedbackPart(content=str(e), retry=_messages.RetryInfo(cause='validation_error'))
            raise ToolRetryError(_bind_retry_to_tool_call(feedback, ctx)) from e
        submission.status = 'accepted'
        submission.output = output

    async def _submit_for_run(self, tool_name: str, args: dict[str, Any]) -> None:
        """Submit the run's output from outside a tool call, such as from a capability hook.

        There's no tool call to answer, so a rejection is raised as a `ModelRetry` to the caller, and
        doesn't use up an output retry. The run ends with an accepted submission at the next point it
        would otherwise continue: see `ModelRequestNode` and `CallToolsNode`.
        """
        deps = self.ctx.deps
        if deps.final_result_reached:
            raise exceptions.UserError('`submit_output` was called after the run already had its final result.')
        if deps.run_submission is not None and deps.run_submission.status != 'rejected':
            raise exceptions.UserError('This run already submitted an output with `submit_output` outside a tool call.')
        # Recorded before processing, so a concurrent second submission is refused too.
        submission = deps.run_submission = _output.OutputSubmission()

        target = _output.output_submission_targets(deps.output_schema).get(tool_name)
        try:
            if target is None:
                raise exceptions.ModelRetry(f'Unknown output tool {tool_name!r}.')
            elif target.route == 'tool':
                output = await self._submit_to_output_tool(
                    tool_name, args, tool_call_id=_RUN_SUBMISSION_TOOL_CALL_ID, for_run=True
                )
            else:
                output = await self._submit_as_text(target, args, for_run=True)
        except (ValidationError, exceptions.ModelRetry) as e:
            submission.status = 'rejected'
            raise _run_submission_rejection(e) from e
        submission.status = 'accepted'
        submission.output = output

    def _reject(self, message: str) -> NoReturn:
        feedback = _messages.RetryFeedbackPart(content=message, retry=_messages.RetryInfo(cause='model_retry'))
        error = ToolRetryError(feedback)
        self.ctx.state.consume_output_retry(self.ctx.deps.max_output_retries, error=error, feedback=feedback)
        raise error

    async def _submit_to_output_tool(
        self, tool_name: str, args: dict[str, Any], *, tool_call_id: str, for_run: bool = False
    ) -> Any:
        """Run the submission through the output tool of that name, like `_ToolCallProcessor._run_output_tool_call`.

        With `for_run`, a rejection is raised as is, without using up a retry.
        """
        tool_manager = await self._output_tool_manager()
        tool = (tool_manager.tools or {}).get(tool_name)
        if tool is None or tool.tool_def.kind != 'output':
            # A `prepare_output_tools` hook left it out of this step.
            message = f'Output tool {tool_name!r} is not available right now.'
            if for_run:
                raise exceptions.ModelRetry(message)
            self._reject(message)

        schema = self.ctx.deps.output_schema
        call = _messages.ToolCallPart(tool_name=tool_name, args=args, tool_call_id=tool_call_id)
        if for_run:
            validated = await tool_manager.validate_output_tool_call(call, schema=schema, wrap_validation_errors=False)
            return await tool_manager.execute_output_tool_call(validated, schema=schema, wrap_validation_errors=False)
        try:
            validated = await tool_manager.validate_output_tool_call(call, schema=schema)
            if not validated.args_valid:
                assert isinstance(validated.validation_error, ToolRetryError)
                raise validated.validation_error
            return await tool_manager.execute_output_tool_call(validated, schema=schema)
        except ToolRetryError:
            self.ctx.state.output_retries_used += 1
            raise
        except exceptions.UnexpectedModelBehavior as e:
            raise output_tool_retries_exceeded(e, tool_name, tool.max_retries)

    async def _output_tool_manager(self) -> ToolManager[DepsT]:
        """The run's tool manager, or before the run's first step, one for the output tools prepared on their own.

        Unlike other toolsets, output tools need no entering, so code that runs before the first step, like
        `before_run`, can submit to them as the `prepare_output_tools` hooks leave them.
        """
        tool_manager = self.ctx.deps.tool_manager
        if tool_manager.tools is not None or not isinstance(tool_manager.toolset, OutputToolsFirstToolset):
            return tool_manager
        output_toolset = tool_manager.toolset.toolsets[0]
        return await ToolManager[DepsT](output_toolset, root_capability=tool_manager.root_capability).for_run_step(
            build_run_context(self.ctx)
        )

    async def _submit_as_text(
        self, target: _output.OutputSubmissionTarget, args: dict[str, Any], *, for_run: bool = False
    ) -> Any:
        """Run the submission through the text processor, as if the model had written it as its output.

        With `for_run`, a rejection is raised as is, without using up a retry.
        """
        schema = self.ctx.deps.output_schema
        text_processor = schema.text_processor
        assert text_processor is not None
        run_context = _build_output_run_context(self.ctx)
        if for_run:
            return await _output.run_output_with_hooks(
                text_processor,
                text=target.raw_text(args),
                run_context=run_context,
                capability=self.ctx.deps.root_capability,
                schema=schema,
                wrap_validation_errors=False,
                output_validators=self.ctx.deps.output_validators,
            )
        try:
            try:
                text = target.raw_text(args)
            except (ValidationError, exceptions.ModelRetry) as e:
                raise _output.make_retry_signal(e, run_context) from e
            return await _output.run_output_with_hooks(
                text_processor,
                text=text,
                run_context=run_context,
                capability=self.ctx.deps.root_capability,
                schema=schema,
                output_validators=self.ctx.deps.output_validators,
            )
        except ToolRetryError as e:
            self.ctx.state.consume_output_retry(self.ctx.deps.max_output_retries, error=e, feedback=e.tool_retry)
            raise


def _run_submission_rejection(error: ValidationError | exceptions.ModelRetry) -> exceptions.ModelRetry:
    """The `ModelRetry` a rejected submission from outside a tool call raises, with validation errors as JSON."""
    if isinstance(error, exceptions.ModelRetry):
        return error
    details = _messages._dump_error_details(  # pyright: ignore[reportPrivateUsage]
        error.errors(include_url=False, include_context=False, include_input=False)
    )
    return exceptions.ModelRetry(_messages.tool_return_ta.dump_json(details, by_alias=True).decode())


def _bind_retry_to_tool_call(
    retry: _messages.RetryFeedbackPart | _messages.ToolReturnPart, ctx: RunContext[Any]
) -> _messages.ToolReturnPart:
    """The retry a rejected `submit_output` answers its calling tool call with."""
    assert ctx.tool_name is not None and ctx.tool_call_id is not None
    content: _messages.ToolReturnContent
    if isinstance(retry, _messages.ToolReturnPart):
        content, retry_info = retry.content, retry.retry
    else:
        # Text output's feedback: its causes other than `'model_retry'` mean the submission didn't validate.
        content = retry.content
        if not isinstance(content, str):
            content = _messages._dump_error_details(content)  # pyright: ignore[reportPrivateUsage]
        retry_info = _messages.RetryInfo[_messages.ToolRetryCause](
            'model_retry' if retry.retry.cause == 'model_retry' else 'validation_error',
            attempt=retry.retry.attempt,
            max_retries=retry.retry.max_retries,
        )
    return _messages.ToolReturnPart(
        tool_name=ctx.tool_name,
        content=_without_submitted_values(content),
        tool_call_id=ctx.tool_call_id,
        outcome='retried',
        retry=retry_info,
    )


def _without_submitted_values(content: _messages.ToolReturnContent) -> _messages.ToolReturnContent:
    """Validation errors without the values that failed, which the tool submitted rather than the model wrote.

    The field locations and messages are what the model needs to correct its call; the submitted values could
    hold data the tool didn't otherwise return to the model.
    """
    if not isinstance(content, list):
        return content
    # Validation errors are dicts of JSON data, whatever else a tool return's list could hold.
    details = cast(list[Any], content)
    return [_without_input(cast(dict[str, Any], detail)) if isinstance(detail, dict) else detail for detail in details]


def _without_input(detail: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in detail.items() if key != 'input'}


@dataclasses.dataclass
class _RunMessages:
    messages: list[_messages.ModelMessage]
    used: bool = False


_messages_ctx_var: ContextVar[_RunMessages] = ContextVar('var')


@contextmanager
def capture_run_messages() -> Generator[list[_messages.ModelMessage]]:
    """Context manager to access the messages used in a [`run`][pydantic_ai.agent.AbstractAgent.run], [`run_sync`][pydantic_ai.agent.AbstractAgent.run_sync], or [`run_stream`][pydantic_ai.agent.AbstractAgent.run_stream] call.

    Useful when a run may raise an exception, see [model errors](../agent.md#model-errors) for more information.

    Examples:
    ```python
    from pydantic_ai import Agent, capture_run_messages

    agent = Agent('test')

    with capture_run_messages() as messages:
        try:
            result = agent.run_sync('foobar')
        except Exception:
            print(messages)
            raise
    ```

    !!! note
        If you call `run`, `run_sync`, or `run_stream` more than once within a single `capture_run_messages` context,
        `messages` will represent the messages exchanged during the first call only.

        Contexts can be nested: each `capture_run_messages` context captures the runs for which it is the
        innermost active context. A run started inside a nested context is captured by that nested context,
        not by any enclosing one, so wrapping a nested agent run (e.g. inside a tool) in its own
        `capture_run_messages` lets you inspect that inner run's messages independently.

    If a run is interrupted by an exception or cancellation while streaming a response or executing
    tool calls, the partial [`ModelResponse`][pydantic_ai.messages.ModelResponse] or
    [`ModelRequest`][pydantic_ai.messages.ModelRequest] is still captured here with
    `state='interrupted'`, so consumers can detect and inspect partial state. A response that crossed a
    token or cost usage limit is captured with `state='interrupted'` too, since the run stopped before
    acting on it, though it arrived complete.
    """
    messages: list[_messages.ModelMessage] = []
    # Always push a fresh context so nested `capture_run_messages` contexts each capture their own runs,
    # rather than sharing (and overwriting) the enclosing context's messages.
    token = _messages_ctx_var.set(_RunMessages(messages))
    try:
        yield messages
    finally:
        _messages_ctx_var.reset(token)


class CapturedConversation:
    """What [`capture_run_conversation`][pydantic_ai.agent.capture_run_conversation] captured."""

    def __init__(self) -> None:
        self._build: Callable[[], Conversation] | None = None
        self._ended = False
        self._conversation: Conversation | None = None

    @property
    def conversation(self) -> Conversation | None:
        """The conversation of the first run started in the context, as far as it got, or `None` if none started.

        Built when read, so read it after the run raised: it holds the messages the run got to,
        including a partial response with `state='interrupted'`, and saving it to a
        [`ConversationStore`][pydantic_ai.conversation_store.ConversationStore] appends just
        what the run added. After a run that finished, prefer its result's
        [`conversation`][pydantic_ai.agent.AgentRunResult.conversation], which also carries the
        tool calls a paused run waits on.

        Once the run has ended, it's built on the first read and the same instance is returned after
        that, so a [`ConversationStore`][pydantic_ai.conversation_store.ConversationStore] that saves
        it advances the revision every later read sees. A read while the run is still going returns a
        new snapshot of it so far.
        """
        if self._conversation is not None or self._build is None:
            return self._conversation
        conversation = self._build()
        if self._ended:
            self._conversation = conversation
        return conversation


_captured_conversation: ContextVar[CapturedConversation | None] = ContextVar('_captured_conversation', default=None)


@contextmanager
def capture_run_conversation() -> Generator[CapturedConversation]:
    """Context manager to get the conversation of a run that raised, so it can still be stored.

    Like [`capture_run_messages`][pydantic_ai.agent.capture_run_messages], it captures the first
    [`run`][pydantic_ai.agent.AbstractAgent.run], [`run_sync`][pydantic_ai.agent.AbstractAgent.run_sync],
    [`run_stream`][pydantic_ai.agent.AbstractAgent.run_stream] or
    [`iter`][pydantic_ai.agent.Agent.iter] call started inside it, but as a
    [`Conversation`][pydantic_ai.conversation.Conversation] a
    [`ConversationStore`][pydantic_ai.conversation_store.ConversationStore] can save, whatever the
    run raised, including an exception from a tool's own code. For errors Pydantic AI raises, an
    [`AgentRunError`][pydantic_ai.exceptions.AgentRunError] carries the same as its
    [`conversation`][pydantic_ai.exceptions.AgentRunError.conversation].

    ```python
    from pydantic_ai import Agent, capture_run_conversation
    from pydantic_ai.conversation_store import InMemoryConversationStore

    agent = Agent('test')
    store = InMemoryConversationStore()


    @agent.tool_plain
    def look_up() -> str:
        raise ConnectionError('The database is down.')


    async def main():
        with capture_run_conversation() as captured:
            try:
                await agent.run('Look it up')
            except ConnectionError:
                conversation = captured.conversation
                assert conversation is not None
                entries = await store.save(conversation)
                print(len(entries))
                #> 3
    ```

    Contexts can be nested: a run is captured by the innermost active context.
    """
    captured = CapturedConversation()
    token = _captured_conversation.set(captured)
    try:
        yield captured
    finally:
        _captured_conversation.reset(token)


def capture_conversation_of(build: Callable[[], Conversation]) -> None:
    """Let the innermost [`capture_run_conversation`][pydantic_ai.agent.capture_run_conversation] context capture a run starting now, unless it already captured one."""
    captured = _captured_conversation.get()
    if captured is not None and captured._build is None:  # pyright: ignore[reportPrivateUsage]
        captured._build = build  # pyright: ignore[reportPrivateUsage]


def end_captured_run(build: Callable[[], Conversation]) -> None:
    """Tell the context that captured the run with `build` that the run has ended, so its conversation can be kept."""
    captured = _captured_conversation.get()
    if captured is not None and captured._build is build:  # pyright: ignore[reportPrivateUsage]
        captured._ended = True  # pyright: ignore[reportPrivateUsage]


def get_captured_run_messages() -> _RunMessages:
    return _messages_ctx_var.get()


def build_agent_graph(
    name: str | None,
    deps_type: type[DepsT],
    output_type: OutputSpec[OutputT],
) -> Graph[
    GraphAgentState,
    GraphAgentDeps[DepsT, OutputT],
    UserPromptNode[DepsT, OutputT],
    result.FinalResult[OutputT],
]:
    """Build the execution [Graph][pydantic_graph.Graph] for a given agent.

    `deps_type` and `output_type` only bind the type parameters: the graph depends on `name` alone,
    so it is built once per name and shared by every run.
    """
    return _build_agent_graph(name)


@lru_cache(maxsize=128)
def _build_agent_graph(
    name: str | None,
) -> Graph[
    GraphAgentState,
    GraphAgentDeps[Any, Any],
    UserPromptNode[Any, Any],
    result.FinalResult[Any],
]:
    g = GraphBuilder(
        name=name or 'Agent',
        state_type=GraphAgentState,
        deps_type=GraphAgentDeps[Any, Any],
        input_type=UserPromptNode[Any, Any],
        output_type=result.FinalResult[Any],
        auto_instrument=False,
    )

    g.add(
        g.edge_from(g.start_node).to(UserPromptNode[Any, Any]),
        g.node(UserPromptNode[Any, Any]),
        g.node(ModelRequestNode[Any, Any]),
        g.node(CallToolsNode[Any, Any]),
        g.node(SetFinalResult[Any, Any]),
    )
    return g.build(validate_graph_structure=False)


def _apply_tool_defs_to_call_parts(
    response: _messages.ModelResponse, model_request_parameters: models.ModelRequestParameters
) -> _messages.ModelResponse:
    """Stamp each `ToolCallPart` with its tool's `ui_visibility` and kind, and promote a base one to its typed subclass.

    A function tool's kind is its `ToolDefinition.tool_kind`; an output tool's is `'output'`.

    Lives here rather than in each model adapter so adapter authors emit base
    `ToolCallPart`s freely and the framework owns the typed-identity translation. Streaming
    parts are typed and stamped up-front by `ModelResponsePartsManager` via the same lookups; this
    function handles the non-streaming `Model.request()` return path. Either path produces
    the same typed end state — `isinstance(part, ToolSearchCallPart)` is true from the
    moment the call is emitted by the model.
    """
    tool_kind_by_name = tool_part_kinds(model_request_parameters)
    return _stamp_and_type_call_parts(response, tool_kind_by_name, ui_visibility_stamps(model_request_parameters))


def _stamp_ui_visibility(
    response: _messages.ModelResponse, model_request_parameters: models.ModelRequestParameters
) -> _messages.ModelResponse:
    """Stamp each `ToolCallPart` of a response a capability supplied instead of `Model.request()` with its tool's `ui_visibility`.

    Function tool calls keep the typing they came with, as execution types each call from its tool
    (`ToolManager._with_tool_kind_and_visibility`). An output tool call gets the `'output'` kind here: it has no typed
    subclass and its definition declares no kind, so execution can't give it one, and its return copies it from the call.
    """
    return _stamp_and_type_call_parts(
        response, output_tool_part_kinds(model_request_parameters), ui_visibility_stamps(model_request_parameters)
    )


def _stamp_and_type_call_parts(
    response: _messages.ModelResponse,
    tool_kind_by_name: Mapping[str, _messages.ToolPartKind],
    ui_visibility_by_name: Mapping[str, ToolUIVisibility],
) -> _messages.ModelResponse:
    """`response` with each `ToolCallPart` passed through `stamp_and_type_call_part`; `response` itself if none changes."""
    if not tool_kind_by_name and not ui_visibility_by_name:
        return response

    new_parts: list[_messages.ModelResponsePart] = [
        stamp_and_type_call_part(part, tool_kind_by_name, ui_visibility_by_name)
        if isinstance(part, _messages.ToolCallPart)
        else part
        for part in response.parts
    ]
    if all(new is old for new, old in zip(new_parts, response.parts)):
        return response
    return replace(response, parts=new_parts)


def _resumed_request_index(messages: Sequence[_messages.ModelMessage], request: _messages.ModelRequest) -> int:
    """The position of `request` in `messages`, the history the before-chain left on the step that resumes it.

    That's the last message, unless a hook added messages after it while also rebuilding the request, like
    system prompt reinjection, which defeats identity and value matching. A rebuild keeps the request's parts,
    so the last request holding one of them is the rebuilt request.
    """
    index = _last_request_holding(messages, request.parts)
    return len(messages) - 1 if index is None else index


def _last_request_holding(
    messages: Sequence[_messages.ModelMessage],
    parts: Sequence[_messages.ModelRequestPart],
    *,
    run_id: str | None = None,
) -> int | None:
    """The position of the last `ModelRequest` in `messages` holding one of `parts` itself, not an equal part.

    With `run_id`, only a request stamped with that run counts: a request built later out of parts moved from
    another one, such as the pinned parts a compaction gathers into a request of its own, isn't stamped yet.
    """
    # `parts` keeps its parts alive, so their ids can't be reused by other objects during the scan.
    part_ids = {id(part) for part in parts}
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if (
            isinstance(message, _messages.ModelRequest)
            and (run_id is None or message.run_id == run_id)
            and any(id(part) in part_ids for part in message.parts)
        ):
            return index
    return None


def _first_run_id_index(messages: Sequence[_messages.ModelMessage], run_id: str) -> int:
    """Return the index of the first message for the current run, or len(messages) if none are found."""
    for index, message in enumerate(messages):
        if message.run_id == run_id:
            return index
    return len(messages)


def _set_resumed_history(
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, Any]],
    messages: Sequence[_messages.ModelMessage],
) -> None:
    """Replace persistent history and refresh resumed-turn boundary tracking."""
    base_messages = list(messages)
    for index in range(len(base_messages) - 1, -1, -1):
        if isinstance(message := base_messages[index], _messages.ModelRequest):
            ctx.deps.resumed_request = message
            ctx.deps.resumed_request_index = index
            break

    ctx.state.message_history[:] = base_messages
    ctx.deps.new_message_index = _first_new_message_index(
        base_messages,
        ctx.state.run_id,
        resumed_request=ctx.deps.resumed_request,
        resumed_request_index=ctx.deps.resumed_request_index,
    )


def leading_requests(messages: Sequence[_messages.ModelMessage]) -> list[_messages.ModelRequest]:
    """The requests `messages` starts with, before its first response."""
    requests: list[_messages.ModelRequest] = []
    for message in messages:
        if not isinstance(message, _messages.ModelRequest):
            break
        requests.append(message)
    return requests


def _merged_stored_tail(
    given: list[_messages.ModelMessage],
    cleaned: list[_messages.ModelMessage],
    unsaved: list[_messages.ModelMessage] | None,
) -> _messages.ModelRequest | None:
    """The last stored request of `given` as cleaning merges it, if cleaning `given` into `cleaned` merged the requests `unsaved` starts with into it.

    See `GraphAgentState.conversation_merged_tail`.
    """
    boundary = len(given) - len(unsaved or ())
    appended = leading_requests(unsaved or ())
    first = boundary
    while first > 0 and isinstance(given[first - 1], _messages.ModelRequest):
        first -= 1
    if not appended or first == boundary:
        return None
    stored = _merge_consecutive_messages(given[first:boundary], keep_client_loads_apart=True)
    merged = _merge_consecutive_messages([*stored, *appended], keep_client_loads_apart=True)
    if len(merged) != len(stored):
        return None
    parts = merged[-1].parts
    if not any(isinstance(message, _messages.ModelRequest) and message.parts == parts for message in cleaned):
        return None
    # The stored request itself, with all its fields, unless cleaning merged it with others the store has.
    return cast(_messages.ModelRequest, given[boundary - 1] if boundary - first == 1 else stored[-1])


def _first_new_message_index(
    messages: list[_messages.ModelMessage],
    run_id: str,
    *,
    resumed_request: _messages.ModelRequest | None,
    resumed_request_index: int | None,
) -> int:
    """Return the first index that should be included in `new_messages()`.

    When resuming from `message_history` without a new user prompt, the trailing
    `ModelRequest` is prior context even though the framework stamps it with the current
    `run_id` for adapter bookkeeping, so it must be excluded. A capability or history processor
    can mutate the message list before this runs, so the resumed request is located by trying
    progressively looser fallbacks, each robust to a different kind of mutation:

    1. Object identity (`is`) — survives reordering, insertion, and removal of *other* messages.
       It also follows a `prepare_model_request` hook's in-place replacement of the request.
    2. Value match (`_is_same_request`) — survives loss of identity (e.g. a deep-copying
       processor) as long as the request's fields are unchanged.
    3. Part identity — the last request holding one of the request's part objects. Survives a
       rebuild that keeps some of its parts, alongside any change to the messages around it: system-prompt
       reinjection's `replace(request, parts=[*system_prompt, *parts])` keeps the parts after the prompt,
       and a processor that replaces those keeps a system prompt that renders the same. A look-alike
       request has parts of its own, so it never matches, and neither does a request built from parts moved out
       of the resumed request, like the pinned parts a compaction gathers: it isn't stamped with the run yet.
    4. Position (`resumed_request_index`, pinned while preparing the request) — survives an
       in-place rebuild that replaces all of the request's parts, which defeats the matches above,
       as long as no messages are added or removed after the request.

    Falling back to the first message carrying the current `run_id` is the last resort. The resuming
    step then tracks the request it located, so a rebuild on that step leaves identity matching
    working on later steps, and pins the position at the rebuilt request even when a hook added messages
    after it. Two kinds of change on a later step still put the boundary off the request. One is a rebuild by a
    history processor or `before_model_request` hook that replaces all of the request's parts, like a processor
    rewriting its prompt while the system prompt renders differently, while messages are added or removed after it,
    which defeats every layer. The other is a copy of the rebuilt request that shares its parts, placed after it,
    which is taken for the request.
    `ReinjectSystemPrompt(replace_existing=True)` only rebuilds the history's first request on a later
    step when the prompt it renders has changed, like a dynamic system prompt that renders differently.
    """
    if resumed_request is not None:
        for index, message in enumerate(messages):
            if message is resumed_request:
                return index + 1

        for index in range(len(messages) - 1, -1, -1):
            if _is_same_request(messages[index], resumed_request):
                return index + 1

        if (index := _last_request_holding(messages, resumed_request.parts, run_id=resumed_request.run_id)) is not None:
            return index + 1

    if resumed_request_index is not None and 0 <= resumed_request_index < len(messages):
        return resumed_request_index + 1

    return _first_run_id_index(messages, run_id)


def _is_same_request(message: _messages.ModelMessage, request: _messages.ModelRequest) -> bool:
    if not isinstance(message, _messages.ModelRequest):
        return False
    if message is request:  # pragma: no cover
        return True
    # Intentionally excludes `run_id`: the resumed request may not have `run_id` set yet when
    # this comparison is performed.
    return (
        message.parts == request.parts
        and message.timestamp == request.timestamp
        and message.instructions == request.instructions
        and message.metadata == request.metadata
    )
