from __future__ import annotations as _annotations

import asyncio
import functools
import inspect
from abc import ABC, abstractmethod
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Generator,
    Mapping,
    Sequence,
)
from concurrent.futures import Executor
from contextlib import AbstractAsyncContextManager, asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from types import FrameType, TracebackType
from typing import TYPE_CHECKING, Any, Generic, Literal, Self, TypeAlias, overload

import anyio
from anyio.streams.memory import MemoryObjectReceiveStream
from pydantic import TypeAdapter
from typing_extensions import TypedDict, TypeIs, TypeVar

from pydantic_graph import End, GraphRunContext

from .. import (
    _agent_graph,
    _display,
    _instructions,
    _system_prompt,
    _utils,
    exceptions,
    messages as _messages,
    models,
    result,
    tool_manager,
    usage as _usage,
)
from .._cancel import CancellationToken, RunBinding, provide_run_binding
from .._compaction_requests import compaction_only_run
from .._ephemeral import (
    EphemeralTools,
    build_ephemeral_note,
    ephemeral_run,
    prepare_ephemeral_inputs,
    resolve_durable_conversation_id,
)
from .._json_schema import JsonSchema
from .._output import types_from_output_spec
from .._run_context import check_realtime_durability, set_current_run_context
from .._run_conversation import failed_run_conversation
from ..capabilities import AgentCapability
from ..capabilities._dynamic import wrap_capability_funcs
from ..conversation import Conversation
from ..exceptions import RunCancelled
from ..output import OutputDataT, OutputSpec, PendingModelResponse
from ..result import AgentStream, FinalResult, StreamedRunResult
from ..run import AgentRun, AgentRunResult, AgentRunResultEvent, CompactionRunResult, EphemeralRunResult
from ..settings import ModelSettings
from ..template import TemplateStr
from ..tool_manager import ToolManager
from ..tools import (
    AgentDepsT,
    AgentNativeTool,
    DeferredToolRequests,
    DeferredToolResults,
    RunContext,
    Tool,
    ToolFuncEither,
)
from ..toolsets import AbstractToolset
from ..workspaces import Workspace, WorkspaceBackend, WorkspaceRef

if TYPE_CHECKING:
    from pydantic_ai.agent.spec import AgentSpec
    from pydantic_ai.capabilities import CombinedCapability
    from pydantic_ai.models.instrumented import InstrumentationSettings
    from pydantic_ai.realtime import (
        AudioRetention,
        KnownRealtimeModelName,
        RealtimeClientSecret,
        RealtimeModel,
        RealtimeModelProfile,
        RealtimeModelSettings,
        RealtimeProviderSession,
        RealtimeSession,
        WebRTCAnswer,
    )


T = TypeVar('T')
S = TypeVar('S')
NoneType = type(None)
RunOutputDataT = TypeVar('RunOutputDataT')
"""Type variable for the result data of a run where `output_type` was customized on the run call."""

EventStreamHandler: TypeAlias = Callable[
    [RunContext[AgentDepsT], 'AsyncIterable[_messages.AgentStreamEvent]'], Awaitable[None]
]
"""A function that receives agent [`RunContext`][pydantic_ai.tools.RunContext] and an async iterable of events from the model's streaming response and the agent's execution of tools."""

EventStreamProcessor: TypeAlias = Callable[
    [RunContext[AgentDepsT], 'AsyncIterable[_messages.AgentStreamEvent]'],
    'AsyncIterator[_messages.AgentStreamEvent]',
]
"""An async generator that receives agent [`RunContext`][pydantic_ai.tools.RunContext] and an async iterable of events and yields a potentially modified stream.

Used with the [`ProcessEventStream`][pydantic_ai.capabilities.ProcessEventStream] capability to modify, drop, or add events visible to the rest of the capability chain."""


AgentMetadata = dict[str, Any] | Callable[[RunContext[AgentDepsT]], dict[str, Any]]

AgentInstructions = _instructions.AgentInstructions
"""Type alias for agent instructions — a string, `TemplateStr`, callable, or sequence thereof."""

Instructions = AgentInstructions  # TODO(v3): remove the `Instructions` alias
"""Deprecated: use `AgentInstructions` instead."""

AgentModelSettings = ModelSettings | Callable[[RunContext[AgentDepsT]], ModelSettings]
"""Type alias for agent model settings — a static `ModelSettings` dict, or a callable receiving `RunContext` that returns one dynamically per request."""


class AgentRetries(TypedDict, total=False):
    """Per-category retry budgets for an [`Agent`][pydantic_ai.agent.Agent].

    Pass to `Agent(retries=...)` as a dict to set different budgets per category.

    A bare `int` is shorthand for setting both `tools` and `output` to that value — the same at
    every call site (`Agent(retries=N)`, `run()`, `iter()`, `override()`, and a run-time `spec`).
    To set only one budget, pass a dict, e.g. `retries={'tools': ...}` or `retries={'output': ...}`.

    Keys:
        tools: Default number of retries for tool calls before raising an error. Applies to function
            tools, output tools, and MCP tools, unless a more specific per-tool or per-toolset limit
            is set.
        output: Maximum number of retries for output validation. On the text path
            this is a global per-run budget; on the tool path it is the default
            per-tool `max_retries` for each output tool, overridable via
            [`ToolOutput(max_retries=...)`][pydantic_ai.output.ToolOutput.max_retries].
    """

    tools: int
    output: int


class CompactionOptions(TypedDict, total=False):
    """How a run compacts its message history before its first model request, with `compact=` on a run method.

    `compact=True` is shorthand for `{'reason': 'manual'}`. The request is served like
    [`RunContext.request_compaction`][pydantic_ai.tools.RunContext.request_compaction], by the capabilities'
    [`compact_history`](../capabilities/compaction.md#the-compaction-hook) hooks.

    Keys:
        reason: Why the history is compacted, reported on the compaction events and the run's
            [`compactions`][pydantic_ai.agent.AgentRunResult.compactions]. Default: `'manual'`.
        focus: What the compaction should keep, like the argument to a `/compact` command.
    """

    reason: _messages.CompactionReason
    focus: str


_RunStreamEventsRunner: TypeAlias = Callable[[EventStreamHandler[Any]], Awaitable[AgentRunResult[OutputDataT]]]
"""Starts the background agent run with the internal event-forwarding handler and returns its result."""


class AgentRunEvents(
    Generic[OutputDataT], AsyncIterator[_messages.AgentStreamEvent | AgentRunResultEvent[OutputDataT]]
):
    """The event iterator returned by [`run_stream_events()`][pydantic_ai.agent.AbstractAgent.run_stream_events].

    Lazily starts a background `run()` task on the first `__anext__()` and forwards its events over a memory
    object stream, ending with a single trailing `AgentRunResultEvent` that carries the run's result. Entering
    the context manager without iterating therefore never starts a run (https://github.com/pydantic/pydantic-ai/issues/6162).

    This is a hand-written iterator class rather than an `async def` generator on purpose: generator cleanup
    runs by throwing `GeneratorExit` into the suspended frame during finalization, which on Python 3.11
    can resume the frame under a different `Context` and raise the `pydantic_ai.current_run_context` token
    error (https://github.com/pydantic/pydantic-ai/issues/5132). Driving cleanup explicitly through `aclose()` keeps teardown in the caller's task and
    context.

    The handle can cancel the whole run and exposes its live messages and usage after iteration has
    started. After successful completion, `result` contains the final run result.

    `cancel()` and the state accessors (`all_messages()`, `new_messages()`, `usage`) require the run
    to be driven through the standard [`Agent.iter()`][pydantic_ai.agent.Agent.iter] path, which binds
    the run to this handle. The built-in `Agent` and the durable wrapper agents do this; a custom
    [`AbstractAgent`][pydantic_ai.agent.AbstractAgent] subclass whose `run()`/`iter()` chain doesn't
    consume that binding gets a `cancel()` that silently no-ops and state accessors that raise
    `UserError`, even after iteration has started.
    """

    def __init__(self, run_agent: _RunStreamEventsRunner[OutputDataT]) -> None:
        self._run_agent = run_agent
        self._binding = RunBinding()
        self._receive_stream: (
            MemoryObjectReceiveStream[_messages.AgentStreamEvent | AgentRunResultEvent[OutputDataT]] | None
        ) = None
        self._task: asyncio.Task[AgentRunResult[OutputDataT]] | None = None
        # Set once the trailing `AgentRunResultEvent` has been produced, so further `__anext__()` calls stop.
        self._result_yielded = False
        self._closed = False

    def __aiter__(self) -> AsyncIterator[_messages.AgentStreamEvent | AgentRunResultEvent[OutputDataT]]:
        return self

    async def __anext__(self) -> _messages.AgentStreamEvent | AgentRunResultEvent[OutputDataT]:
        if self._closed or self._result_yielded:
            raise StopAsyncIteration

        if self._task is None and self._binding.cancellation.cancel_requested:
            raise RunCancelled('The agent run was cancelled.')

        await self._ensure_started()
        assert self._receive_stream is not None
        assert self._task is not None

        try:
            return await self._receive_stream.receive()
        except anyio.EndOfStream:
            # The run closed its send stream, so all events have been delivered: surface the run result as a
            # final event. Awaiting the task here also re-raises any error it failed with, to the consumer.
            await self._receive_stream.aclose()
            self._result_yielded = True
            result = await self._task
            return AgentRunResultEvent(result)

    def cancel(self) -> None:
        """Request cancellation of the whole run.

        This method is idempotent, is a no-op after completion, and is safe to call from another
        task (e.g. a TUI's key handler) or thread — the underlying controller marshals onto the
        run's event loop, just like [`CancellationToken.cancel()`][pydantic_ai.CancellationToken.cancel].
        It does not affect external cancellation of the consumer task. If iteration continues, cancellation surfaces as
        [`RunCancelled`][pydantic_ai.exceptions.RunCancelled]; leaving the context instead performs
        quiet teardown. Cancelling before the first iteration prevents the run from starting at
        all; iterating afterwards raises `RunCancelled` with empty `messages`.
        """
        self._binding.cancellation.cancel()

    def request_compaction(self, *, reason: _messages.CompactionReason = 'manual', focus: str | None = None) -> None:
        """Ask for the message history to be compacted before the run's next model request attempt.

        See [`AgentRun.request_compaction`][pydantic_ai.run.AgentRun.request_compaction]. To compact before the
        run's first request, pass `compact=` to `run_stream_events()` instead.

        Raises:
            UserError: If called before the first iteration has started the run, or after it has ended.
        """
        self._agent_run().request_compaction(reason=reason, focus=focus)

    def all_messages(self) -> list[_messages.ModelMessage]:
        """Return all messages from the run, including messages supplied as history.

        Raises `UserError` if accessed before the first iteration has started the run.
        """
        return self._agent_run().all_messages()

    def new_messages(self) -> list[_messages.ModelMessage]:
        """Return only messages created by the run.

        Raises `UserError` if accessed before the first iteration has started the run.
        """
        return self._agent_run().new_messages()

    @property
    def usage(self) -> _usage.RunUsage:
        """Return the run's current usage.

        Raises `UserError` if accessed before the first iteration has started the run.
        """
        return self._agent_run().usage

    @property
    def result(self) -> AgentRunResult[OutputDataT] | None:
        """Return the successful run result once complete, otherwise `None`."""
        task = self._task
        if task is not None and task.done() and not task.cancelled() and task.exception() is None:
            return task.result()
        return None

    def _agent_run(self) -> AgentRun[Any, OutputDataT]:
        agent_run = self._binding.agent_run
        if agent_run is None:
            raise exceptions.UserError('The run has not started; iterate the events first.')
        return agent_run

    def _attach_run_state(self, exc: BaseException) -> None:
        """Attach the run's state to an external cancellation of the consumer task.

        The background run's own `CancelledError` (carrying the state attached by the translation
        funnel) is consumed by `aclose()`'s drain, so the state is rebuilt from the live run and
        attached to the consumer's propagating exception for `RunCancelled.from_cancellation()`.
        No-op if the run never started.
        """
        agent_run = self._binding.agent_run
        if agent_run is None:
            return
        cancelled = _agent_graph.run_cancelled_snapshot(
            'The agent run was cancelled by an external asyncio cancellation.',
            agent_run.ctx.state,
            agent_run.ctx.deps,
        )
        cancelled._pydantic_ai_conversation = (  # pyright: ignore[reportPrivateUsage]
            None
            if agent_run.ctx.deps.ephemeral_turn is not None
            else failed_run_conversation(agent_run.ctx.state, agent_run.ctx.deps)
        )
        cancelled._attach_to(exc)  # pyright: ignore[reportPrivateUsage]

    async def aclose(self) -> None:
        """Cancel the background run (if started) and close the receive stream, idempotently."""
        if self._closed:
            return

        self._closed = True
        # Cancel the run first so it tears down via its own cancellation, unblocking a run that's
        # parked pushing an event into the zero-buffer stream. But if the run *absorbs* that
        # cancellation (e.g. a durable step under Temporal's cooperative cancellation) it can resume
        # and block again on `send`, so close the receive end before draining: the blocked `send` then
        # fails with `BrokenResourceError` and the drain can complete instead of deadlocking. A run
        # that unwound normally is unaffected. If iteration was never started, `_task` is `None`.
        if self._task is not None:
            self._task.cancel()
        if self._receive_stream is not None:
            await self._receive_stream.aclose()
        if self._task is not None:
            await _utils.cancel_and_drain(self._task)

    async def _ensure_started(self) -> None:
        if self._task is not None:
            return

        # Whoever is iterating is on the stack now, but not in the background task that runs the agent.
        if _display.banner_pending():
            self._binding.started_by_installed_package = _display.started_by_installed_package(inspect.currentframe())

        # Zero-buffer stream: the run blocks on `send` until this iterator pulls, giving natural backpressure
        # and keeping the run no more than one event ahead of the consumer.
        send_stream, receive_stream = anyio.create_memory_object_stream[
            _messages.AgentStreamEvent | AgentRunResultEvent[OutputDataT]
        ]()
        self._receive_stream = receive_stream

        async def event_stream_handler(_: RunContext[Any], events: AsyncIterable[_messages.AgentStreamEvent]) -> None:
            async for event in events:
                await send_stream.send(event)

        async def run_agent() -> AgentRunResult[OutputDataT]:
            # Closing the send stream on exit is what surfaces `EndOfStream` to the consumer once the run ends.
            async with send_stream:
                with provide_run_binding(self._binding):
                    result = await self._run_agent(event_stream_handler)
                # This background task owns the run: if a step absorbed an external cancellation
                # of this task, re-assert it here so a cancelled run never yields a normal
                # `AgentRunResultEvent` to the consumer.
                _utils.raise_if_cancelling()
                return result

        self._task = asyncio.create_task(run_agent())


class _RunStreamEventsContext(Generic[OutputDataT], AbstractAsyncContextManager[AgentRunEvents[OutputDataT]]):
    """The async context manager returned by [`run_stream_events()`][pydantic_ai.agent.AbstractAgent.run_stream_events].

    Hands out a single `AgentRunEvents` on entry and closes it on exit, so an early `break` out of
    the event loop still cancels and drains the background run.
    """

    def __init__(self, run_agent: _RunStreamEventsRunner[OutputDataT]) -> None:
        self._run_agent = run_agent
        self._iterator: AgentRunEvents[OutputDataT] | None = None

    async def __aenter__(self) -> AgentRunEvents[OutputDataT]:
        # Single-entry: re-entering would orphan a first iterator that had already started (and leak its
        # background task), so fail loudly instead of silently. `__aexit__` still cleans up the one live
        # iterator.
        if self._iterator is not None:
            raise RuntimeError('`run_stream_events()` context manager cannot be entered more than once')
        self._iterator = AgentRunEvents(self._run_agent)
        return self._iterator

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._iterator is not None:
            try:
                await self._iterator.aclose()
            except asyncio.CancelledError as exc:
                # An external cancellation landing during teardown escapes the drain. It's the run's own
                # `CancelledError`, already carrying the run state, unless the run's teardown turned its
                # cancellation into another error: `asyncio.gather` then raises a fresh, bare one.
                if RunCancelled.from_cancellation(exc) is None:
                    self._iterator._attach_run_state(exc)  # pyright: ignore[reportPrivateUsage]
                raise
            # An external cancellation of the consumer task keeps propagating as `CancelledError`;
            # ride the run state along on it, mirroring the translation funnel's behavior for
            # `run()`/`iter()`. Attached after `aclose()` so teardown-committed history is included.
            if isinstance(exc_value, asyncio.CancelledError):
                self._iterator._attach_run_state(exc_value)  # pyright: ignore[reportPrivateUsage]


def _recorded_at_pause(output: object, added: list[_messages.ModelMessage]) -> list[_messages.ModelMessage]:
    """What the run's end added to the history, when it paused for deferred tools; nothing at any other end."""
    return added if isinstance(output, DeferredToolRequests) else []


@dataclass
class _FinalResultCut:
    """Truncates a model request's event stream at its `FinalResultEvent`, keeping that event."""

    final_result_event: _messages.FinalResultEvent | None = None

    async def events(self, stream: AgentStream[Any, Any]) -> AsyncIterator[_messages.AgentStreamEvent]:
        async for event in stream:
            yield event
            if isinstance(event, _messages.FinalResultEvent):
                self.final_result_event = event
                break


class AbstractAgent(Generic[AgentDepsT, OutputDataT], ABC):
    """Abstract superclass for [`Agent`][pydantic_ai.agent.Agent], [`WrapperAgent`][pydantic_ai.agent.WrapperAgent], and your own custom agent implementations."""

    @property
    @abstractmethod
    def model(self) -> models.Model | models.KnownModelName | str | None:
        """The default model configured for this agent."""
        raise NotImplementedError

    @property
    @abstractmethod
    def name(self) -> str | None:
        """The name of the agent, used for logging.

        If `None`, we try to infer the agent name from the call frame when the agent is first run.
        """
        raise NotImplementedError

    @name.setter
    @abstractmethod
    def name(self, value: str | None) -> None:
        """Set the name of the agent, used for logging."""
        raise NotImplementedError

    @property
    @abstractmethod
    def description(self) -> str | None:
        """A human-readable description of the agent."""
        raise NotImplementedError

    @description.setter
    @abstractmethod
    def description(self, value: TemplateStr[AgentDepsT] | str | None) -> None:
        """Set the description of the agent."""
        raise NotImplementedError

    @property
    @abstractmethod
    def deps_type(self) -> type:
        """The type of dependencies used by the agent."""
        raise NotImplementedError

    @property
    @abstractmethod
    def output_type(self) -> OutputSpec[OutputDataT]:
        """The type of data output by agent runs, used to validate the data returned by the model, defaults to `str`."""
        raise NotImplementedError

    @property
    @abstractmethod
    def event_stream_handler(self) -> EventStreamHandler[AgentDepsT] | None:
        """Optional handler for events from the model's streaming response and the agent's execution of tools."""
        raise NotImplementedError

    @property
    def root_capability(self) -> CombinedCapability[AgentDepsT]:
        """The root capability of the agent, containing all registered capabilities."""
        raise NotImplementedError

    def _get_validation_context(self) -> Any | Callable[[RunContext[AgentDepsT]], Any]:
        """Return the agent's private validation-context specification."""
        return None

    @property
    @abstractmethod
    def toolsets(self) -> Sequence[AbstractToolset[AgentDepsT]]:
        """All toolsets registered on the agent.

        Output tools are not included.
        """
        raise NotImplementedError

    async def system_prompt_parts(
        self,
        *,
        deps: AgentDepsT = None,
        model: models.Model | models.KnownModelName | str | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        prompt: str | Sequence[_messages.UserContent] | None = None,
        usage: _usage.RunUsage | None = None,
        model_settings: ModelSettings | None = None,
    ) -> list[_messages.SystemPromptPart]:
        """Resolve the agent's configured system prompts into `SystemPromptPart`s.

        Returns a list suitable for prepending to a `ModelRequest`. Static strings and
        runners decorated with [`@agent.system_prompt`][pydantic_ai.agent.Agent.system_prompt]
        are evaluated using a minimal `RunContext` built from the provided kwargs — useful
        when reconstructing a `message_history` that should carry the agent's configured
        system prompt (e.g. in UI adapters or after history compaction).

        Dynamic runners produce parts with `dynamic_ref` set so they can continue to be
        re-evaluated by the standard agent graph path on subsequent turns.

        Args:
            deps: Optional dependencies for dynamic system prompt functions.
            model: Optional model to use for `RunContext.model`. Falls back to the
                agent's configured model; required only if the agent has no model set.
            message_history: Optional message history to expose as `RunContext.messages`.
            prompt: Optional user prompt to expose as `RunContext.prompt`.
            usage: Optional usage to expose as `RunContext.usage`.
            model_settings: Optional settings to expose as `RunContext.model_settings`.
        """
        # Concrete subclasses override this.
        return []

    def output_json_schema(self, output_type: OutputSpec[OutputDataT | RunOutputDataT] | None = None) -> JsonSchema:
        """The output return JSON schema."""
        if output_type is None:
            output_type = self.output_type

        return_types = types_from_output_spec(output_spec=output_type)

        json_schemas: list[JsonSchema] = []
        for return_type in return_types:
            json_schema = TypeAdapter(return_type).json_schema(mode='serialization')
            if json_schema not in json_schemas:
                json_schemas.append(json_schema)

        if len(json_schemas) == 1:
            return json_schemas[0]
        else:
            json_schemas, all_defs = _utils.merge_json_schema_defs(json_schemas)
            json_schema: JsonSchema = {'anyOf': json_schemas}
            if all_defs:
                json_schema['$defs'] = all_defs
            return json_schema

    @overload
    async def run(
        self,
        user_prompt: str | Sequence[_messages.UserContent] | None = None,
        *,
        output_type: None = None,
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        deferred_tool_results: DeferredToolResults | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        compact: bool | CompactionOptions = False,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> AgentRunResult[OutputDataT]: ...

    @overload
    async def run(
        self,
        user_prompt: str | Sequence[_messages.UserContent] | None = None,
        *,
        output_type: OutputSpec[RunOutputDataT],
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        deferred_tool_results: DeferredToolResults | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        compact: bool | CompactionOptions = False,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> AgentRunResult[RunOutputDataT]: ...

    async def run(
        self,
        user_prompt: str | Sequence[_messages.UserContent] | None = None,
        *,
        output_type: OutputSpec[RunOutputDataT] | None = None,
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        deferred_tool_results: DeferredToolResults | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        compact: bool | CompactionOptions = False,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> AgentRunResult[Any]:
        """Run the agent with a user prompt in async mode.

        This method builds an internal agent graph (using system prompts, tools and output schemas) and then
        runs the graph to completion. The result of the run is returned.

        Example:
        ```python
        from pydantic_ai import Agent

        agent = Agent('openai:gpt-5.2')

        async def main():
            agent_run = await agent.run('What is the capital of France?')
            print(agent_run.output)
            #> The capital of France is Paris.
        ```

        Args:
            user_prompt: User input to start/continue the conversation.
            output_type: Custom output type to use for this run, `output_type` may only be used if the agent has no
                output validators since output validators would expect an argument that matches the agent's output type.
            conversation: The conversation to continue, in place of passing its `message_history`, `usage` and
                `conversation_id` separately. Passing both raises `UserError`.
            message_history: History of the conversation so far.
            deferred_tool_results: Optional results for deferred tool calls in the message history.
            conversation_id: ID of the conversation this run belongs to. Pass `'new'` to start a fresh conversation, ignoring any `conversation_id` already on `message_history`. If omitted, falls back to the most recent `conversation_id` on `message_history` or a freshly generated UUID7, except that an agent with a `TemporalDurability`, `DBOSDurability` or `PrefectDurability` capability, run inside a workflow or flow, gets one derived from the `run_id` so it stays the same when the engine re-executes the run.
            run_id: Optional ID for this agent run. Unlike `conversation_id`, never inherited from `message_history`. Passing an empty string, or a value that already appears on `message_history`, raises `UserError` because both break `new_messages()`; use `conversation_id` to correlate across turns or deferred-tool resume. If omitted, a fresh UUID7 is generated, except that an agent with a `TemporalDurability`, `DBOSDurability` or `PrefectDurability` capability, run inside a workflow or flow, gets one derived from the workflow or flow run so it stays the same when the engine re-executes the run.
            model: Optional model to use for this run, required if `model` was not set when creating the agent.
                Choose it with the [Pydantic AI Model Registry](https://pydantic.dev/models/), not from memory.
            instructions: Optional additional instructions to use for this run.
            deps: Optional dependencies to use for this run.
            model_settings: Optional settings to use for this model's request, or a callable
                that receives [`RunContext`][pydantic_ai.tools.RunContext] and returns settings.
                Callables are called before each model request, allowing dynamic per-step settings.
            usage_limits: Optional limits on model request count or token usage.
            cancellation_token: Token used to cancel this run from another task or thread. Single-use:
                mint a fresh token per run, as a reused (already-cancelled) token prevents the run from starting.
            timeout: Optional maximum duration of the whole run, in seconds. When it passes, the run is
                cancelled and raises [`RunTimedOut`][pydantic_ai.exceptions.RunTimedOut], keeping what it
                completed. A run started inside another run (e.g. from a tool) inherits that run's deadline,
                which `timeout` can shorten but not extend. See [`RunContext.deadline`][pydantic_ai.tools.RunContext.deadline].
            usage: Optional usage to start with, useful for resuming a conversation or agents used in tools.
            metadata: Optional metadata to attach to this run. Accepts a dictionary or a callable taking
                [`RunContext`][pydantic_ai.tools.RunContext]; merged with the agent's configured metadata.
            retries: Override the agent-level retry budgets for this run. Pass an `int` to override both
                the tool-retry and output budgets, or an [`AgentRetries`][pydantic_ai.AgentRetries] dict to
                override just one (e.g. `retries={'tools': 3}`). See
                [`Agent.__init__`][pydantic_ai.agent.Agent.__init__] for semantics of the two enforcement paths.
            infer_name: Whether to try to infer the agent name from the call frame if it's not set.
            toolsets: Optional additional toolsets for this run.
            event_stream_handler: Optional handler for events from the model's streaming response and the agent's execution of tools to use for this run. Under a durability capability, this per-run handler runs workflow-side; model events are replayed after each model request completes. For handler I/O inside the durable boundary, pass `event_stream_handler=` to the durability capability.
            capabilities: Optional additional [capabilities](https://pydantic.dev/docs/ai/capabilities/overview/) for this run, merged with the agent's configured capabilities.
            workspace: Optional [workspace](../workspace.md) for this run: a backend or `Workspace` to use as is, a `WorkspaceRef` to continue in, or `'new'` for a fresh one instead of the one in `message_history`.
            compact: Compact the message history before the run's first model request: `True`, or a [`CompactionOptions`][pydantic_ai.agent.CompactionOptions] dict with a `reason` and a `focus`. See [requesting compaction](../capabilities/compaction.md#requesting-compaction).
            spec: Optional agent spec to apply for this run. At run time, spec values are additive.

        Returns:
            The result of the run.
        """
        if infer_name and self.name is None:
            self._infer_name(inspect.currentframe())

        event_stream_handler = event_stream_handler or self.event_stream_handler

        agent_run = node = _stream_step = None
        try:
            async with self.iter(
                user_prompt=user_prompt,
                output_type=output_type,
                conversation=conversation,
                message_history=message_history,
                deferred_tool_results=deferred_tool_results,
                conversation_id=conversation_id,
                run_id=run_id,
                model=model,
                instructions=instructions,
                deps=deps,
                model_settings=model_settings,
                usage_limits=usage_limits,
                cancellation_token=cancellation_token,
                timeout=timeout,
                usage=usage,
                metadata=metadata,
                retries=retries,
                toolsets=toolsets,
                capabilities=capabilities,
                workspace=workspace,
                compact=compact,
                spec=spec,
                infer_name=False,
            ) as agent_run:
                # Drive via next() so capability hooks fire for each node. `next()` already streams a
                # node when a capability's `wrap_run_event_stream` needs its events; a `run()`-level
                # `event_stream_handler` needs the stream handed to it as well, which takes a custom
                # step function. Either way, streaming happens AFTER before_node_run (which may
                # replace the node) and INSIDE wrap_node_run.
                _stream_step: (
                    Callable[
                        [_agent_graph.AgentNode[AgentDepsT, Any]],
                        Awaitable[_agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]],
                    ]
                    | None
                ) = None
                if (_handler := event_stream_handler) is not None:

                    async def _stream_and_advance(
                        n: _agent_graph.AgentNode[AgentDepsT, Any],
                    ) -> _agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]:
                        assert agent_run is not None
                        if self.is_model_request_node(n) or self.is_call_tools_node(n):
                            # `node.stream()` applies the capability chain, so the handler sees the same
                            # events a capability's `wrap_run_event_stream` yields.
                            async with n.stream(agent_run.ctx) as stream:
                                await self._hand_events_to(
                                    _handler, _agent_graph.build_run_context(agent_run.ctx), stream
                                )
                        return await agent_run._advance_graph(n)  # pyright: ignore[reportPrivateUsage]

                    _stream_step = _stream_and_advance

                node = agent_run.next_node
                while not isinstance(node, End):
                    # Handle wrap_run short-circuit: result is already available, skip the graph.
                    if agent_run.result is not None:
                        break
                    if _stream_step is not None:
                        node = await agent_run._run_node_with_hooks(node, _stream_step, event_stream_handler)  # pyright: ignore[reportPrivateUsage]
                    else:
                        node = await agent_run.next(node)  # pyright: ignore[reportArgumentType]

            assert agent_run.result is not None, 'The graph run did not finish properly'
            return agent_run.result
        finally:
            # An escaping error's traceback holds this frame; context exit may already have recovered a body error,
            # so the run is dropped only once the result is returned or the failure propagates.
            agent_run = node = _stream_step = None

    @overload
    def run_sync(
        self,
        user_prompt: str | Sequence[_messages.UserContent] | None = None,
        *,
        output_type: None = None,
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        deferred_tool_results: DeferredToolResults | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        compact: bool | CompactionOptions = False,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> AgentRunResult[OutputDataT]: ...

    @overload
    def run_sync(
        self,
        user_prompt: str | Sequence[_messages.UserContent] | None = None,
        *,
        output_type: OutputSpec[RunOutputDataT],
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        deferred_tool_results: DeferredToolResults | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        compact: bool | CompactionOptions = False,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> AgentRunResult[RunOutputDataT]: ...

    def run_sync(
        self,
        user_prompt: str | Sequence[_messages.UserContent] | None = None,
        *,
        output_type: OutputSpec[RunOutputDataT] | None = None,
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        deferred_tool_results: DeferredToolResults | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        compact: bool | CompactionOptions = False,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> AgentRunResult[Any]:
        """Synchronously run the agent with a user prompt.

        This is a convenience method that wraps [`self.run`][pydantic_ai.agent.AbstractAgent.run] with `loop.run_until_complete(...)`.
        You therefore can't use this method inside async code or if there's an active event loop.

        This method cannot be used inside a synchronous tool, output function, or other function called
        during an agent run. To delegate to another agent, make the function `async def` and
        `await` [`self.run`][pydantic_ai.agent.AbstractAgent.run] instead. See
        [Agent delegation](../multi-agent-applications.md#agent-delegation).

        Example:
        ```python
        from pydantic_ai import Agent

        agent = Agent('openai:gpt-5.2')

        result_sync = agent.run_sync('What is the capital of Italy?')
        print(result_sync.output)
        #> The capital of Italy is Rome.
        ```

        Args:
            user_prompt: User input to start/continue the conversation.
            output_type: Custom output type to use for this run, `output_type` may only be used if the agent has no
                output validators since output validators would expect an argument that matches the agent's output type.
            conversation: The conversation to continue, in place of passing its `message_history`, `usage` and
                `conversation_id` separately. Passing both raises `UserError`.
            message_history: History of the conversation so far.
            deferred_tool_results: Optional results for deferred tool calls in the message history.
            conversation_id: ID of the conversation this run belongs to. Pass `'new'` to start a fresh conversation, ignoring any `conversation_id` already on `message_history`. If omitted, falls back to the most recent `conversation_id` on `message_history` or a freshly generated UUID7, except that an agent with a `TemporalDurability`, `DBOSDurability` or `PrefectDurability` capability, run inside a workflow or flow, gets one derived from the `run_id` so it stays the same when the engine re-executes the run.
            run_id: Optional ID for this agent run. Unlike `conversation_id`, never inherited from `message_history`. Passing an empty string, or a value that already appears on `message_history`, raises `UserError` because both break `new_messages()`; use `conversation_id` to correlate across turns or deferred-tool resume. If omitted, a fresh UUID7 is generated, except that an agent with a `TemporalDurability`, `DBOSDurability` or `PrefectDurability` capability, run inside a workflow or flow, gets one derived from the workflow or flow run so it stays the same when the engine re-executes the run.
            model: Optional model to use for this run, required if `model` was not set when creating the agent.
                Choose it with the [Pydantic AI Model Registry](https://pydantic.dev/models/), not from memory.
            instructions: Optional additional instructions to use for this run.
            deps: Optional dependencies to use for this run.
            model_settings: Optional settings to use for this model's request, or a callable
                that receives [`RunContext`][pydantic_ai.tools.RunContext] and returns settings.
                Callables are called before each model request, allowing dynamic per-step settings.
            usage_limits: Optional limits on model request count or token usage.
            cancellation_token: Token used to cancel this run from another task or thread. Single-use:
                mint a fresh token per run, as a reused (already-cancelled) token prevents the run from starting.
            timeout: Optional maximum duration of the whole run, in seconds. When it passes, the run is
                cancelled and raises [`RunTimedOut`][pydantic_ai.exceptions.RunTimedOut], keeping what it
                completed. A run started inside another run (e.g. from a tool) inherits that run's deadline,
                which `timeout` can shorten but not extend. See [`RunContext.deadline`][pydantic_ai.tools.RunContext.deadline].
            usage: Optional usage to start with, useful for resuming a conversation or agents used in tools.
            metadata: Optional metadata to attach to this run. Accepts a dictionary or a callable taking
                [`RunContext`][pydantic_ai.tools.RunContext]; merged with the agent's configured metadata.
            retries: Override the agent-level retry budgets for this run. Pass an `int` to override both
                the tool-retry and output budgets, or an [`AgentRetries`][pydantic_ai.AgentRetries] dict to
                override just one (e.g. `retries={'tools': 3}`). See
                [`Agent.__init__`][pydantic_ai.agent.Agent.__init__] for semantics of the two enforcement paths.
            infer_name: Whether to try to infer the agent name from the call frame if it's not set.
            toolsets: Optional additional toolsets for this run.
            event_stream_handler: Optional handler for events from the model's streaming response and the agent's execution of tools to use for this run. Under a durability capability, this per-run handler runs workflow-side; model events are replayed after each model request completes. For handler I/O inside the durable boundary, pass `event_stream_handler=` to the durability capability.
            capabilities: Optional additional [capabilities](https://pydantic.dev/docs/ai/capabilities/overview/) for this run, merged with the agent's configured capabilities.
            workspace: Optional [workspace](../workspace.md) for this run: a backend or `Workspace` to use as is, a `WorkspaceRef` to continue in, or `'new'` for a fresh one instead of the one in `message_history`.
            compact: Compact the message history before the run's first model request: `True`, or a [`CompactionOptions`][pydantic_ai.agent.CompactionOptions] dict with a `reason` and a `focus`. See [requesting compaction](../capabilities/compaction.md#requesting-compaction).
            spec: Optional agent spec to apply for this run. At run time, spec values are additive.

        Returns:
            The result of the run.
        """
        _utils.check_no_nested_sync_run()

        if infer_name and self.name is None:
            self._infer_name(inspect.currentframe())

        return _utils.run_until_complete(
            self.run(
                user_prompt,
                output_type=output_type,
                conversation=conversation,
                message_history=message_history,
                deferred_tool_results=deferred_tool_results,
                conversation_id=conversation_id,
                run_id=run_id,
                model=model,
                instructions=instructions,
                deps=deps,
                model_settings=model_settings,
                usage_limits=usage_limits,
                cancellation_token=cancellation_token,
                timeout=timeout,
                usage=usage,
                metadata=metadata,
                retries=retries,
                infer_name=False,
                toolsets=toolsets,
                event_stream_handler=event_stream_handler,
                capabilities=capabilities,
                workspace=workspace,
                compact=compact,
                spec=spec,
            )
        )

    async def compact_history(
        self,
        message_history: Sequence[_messages.ModelMessage],
        *,
        focus: str | None = None,
        reason: _messages.CompactionReason = 'manual',
        conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> CompactionRunResult:
        """Compact a message history without continuing the conversation, for example while the user is idle.

        It's a run that ends after its compaction step: like [`run()`][pydantic_ai.agent.AbstractAgent.run] with
        `compact=`, it compacts the history before its first model request, with the capabilities'
        [`compact_history`](../capabilities/compaction.md#the-compaction-hook) hooks and the
        [compaction events](../capabilities/compaction.md#compaction-events), and then ends instead of sending that
        request. Its whole lifecycle runs, so `after_run` gets its result, with an `output` of `None`, and under
        [durable execution](../durable_execution/overview.md) it's a run like any other. No model request is sent, so
        `after_model_request` hooks don't run.

        If no capability compacts, or a [`CompactionStartEvent`][pydantic_ai.messages.CompactionStartEvent] listener
        cancels the compaction, the result holds the history as it was given and no compactions. On an agent with no
        capability that has a `compact_history` hook, no compaction starts and the run also warns, with a
        `UserWarning`, that the request was dropped. A capability that answers the request itself, like a
        `wrap_model_request` that doesn't call its handler, or that ends the step another way, such as with a retry or
        a submitted output, also means nothing is compacted: its response is discarded, and the run never continues
        the conversation. A message a hook queues during the run with
        [`RunContext.enqueue`][pydantic_ai.tools.RunContext.enqueue] isn't answered, so `all_messages()` ends with it
        as a request, and the next run sends it with its prompt.

        It relies on this agent's [`run()`][pydantic_ai.agent.AbstractAgent.run] reaching an
        [`Agent`][pydantic_ai.agent.Agent] run, and the first `Agent` run it starts is the one that compacts: a
        `run()` that first runs another agent, like a router or a guardrail, has that one compact instead. A `run()`
        that never reaches an `Agent` run raises [`UserError`][pydantic_ai.exceptions.UserError] once it returns.

        Example:
        ```python {test="skip"}
        from pydantic_ai import Agent
        from pydantic_ai.capabilities import NativeCompaction

        agent = Agent('anthropic:claude-sonnet-4-6', capabilities=[NativeCompaction()])

        async def main():
            result = await agent.run('Our API uses PostgreSQL 17 behind pgbouncer. Note that down.')
            compacted = await agent.compact_history(result.all_messages(), focus='the infrastructure decisions')
            result = await agent.run('Which database do we use?', message_history=compacted.all_messages())
        ```

        Args:
            message_history: The history to compact. It can't end with tool calls that weren't answered yet, or with
                a suspended response, which a run has to continue first.
            focus: What the compaction should keep, like the argument to a `/compact` command, given to the hooks as
                [`CompactionRequest.focus`][pydantic_ai.capabilities.CompactionRequest.focus].
            reason: Why the history is compacted, reported on the compaction events and the result's
                [`compactions`][pydantic_ai.agent.CompactionRunResult.compactions], like `'cache_expiry'` when
                compacting before the prompt cache expires.
            conversation_id: ID of the conversation the history belongs to. If omitted, falls back to the most
                recent `conversation_id` on `message_history`, as for [`run()`][pydantic_ai.agent.AbstractAgent.run].
            run_id: Optional ID for this run, as for [`run()`][pydantic_ai.agent.AbstractAgent.run].
            model: Optional model to compact for, required if `model` was not set when creating the agent.
            instructions: Optional additional instructions for the conversation's request the history is compacted
                with.
            deps: Optional dependencies to use for this run.
            model_settings: Optional settings for the conversation's request the history is compacted with.
            usage_limits: Optional limits on token usage.
            cancellation_token: Token used to cancel this run from another task or thread.
            timeout: Optional maximum duration of the run, in seconds.
            usage: Optional usage to start with.
            metadata: Optional metadata to attach to this run.
            infer_name: Whether to try to infer the agent name from the call frame if it's not set.
            toolsets: Optional additional toolsets for this run.
            event_stream_handler: Optional handler for this run's events, such as the compaction events.
            capabilities: Optional additional [capabilities](https://pydantic.dev/docs/ai/capabilities/overview/)
                for this run, merged with the agent's configured capabilities.
            spec: Optional agent spec to apply for this run. At run time, spec values are additive.

        Returns:
            The compacted history, the compaction's record and the run's usage.
        """
        if infer_name and self.name is None:
            self._infer_name(inspect.currentframe())

        compact: CompactionOptions = {'reason': reason}
        if focus is not None:
            compact['focus'] = focus
        # Through `run()`, so an agent wrapper's run methods, like a durable agent's, see a run like any other.
        with compaction_only_run() as pending:
            run_result = await self.run(
                message_history=message_history,
                conversation_id=conversation_id,
                run_id=run_id,
                model=model,
                instructions=instructions,
                deps=deps,
                model_settings=model_settings,
                usage_limits=usage_limits,
                cancellation_token=cancellation_token,
                timeout=timeout,
                usage=usage,
                metadata=metadata,
                infer_name=False,
                toolsets=toolsets,
                event_stream_handler=event_stream_handler,
                capabilities=capabilities,
                compact=compact,
                spec=spec,
            )
        if not pending.claimed:
            # The run that returned ran however its `run()` runs, so its history may well continue the conversation.
            raise exceptions.UserError(
                f'`compact_history()` needs the `run()` of {type(self).__name__} to reach an `Agent` run, which '
                'compacts the history and ends, but it returned without starting one: nothing was compacted.'
            )
        return CompactionRunResult._of(run_result)  # pyright: ignore[reportPrivateUsage]

    @overload
    async def run_ephemeral(
        self,
        user_prompt: str | Sequence[_messages.UserContent],
        *,
        output_type: None = None,
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        tools: EphemeralTools[AgentDepsT] = 'none',
        record_summary: bool | Callable[[OutputDataT], str] = False,
        side_conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> EphemeralRunResult[OutputDataT]: ...

    @overload
    async def run_ephemeral(
        self,
        user_prompt: str | Sequence[_messages.UserContent],
        *,
        output_type: OutputSpec[RunOutputDataT],
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        tools: EphemeralTools[AgentDepsT] = 'none',
        record_summary: bool | Callable[[RunOutputDataT], str] = False,
        side_conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> EphemeralRunResult[RunOutputDataT]: ...

    async def run_ephemeral(
        self,
        user_prompt: str | Sequence[_messages.UserContent],
        *,
        output_type: OutputSpec[RunOutputDataT] | None = None,
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        tools: EphemeralTools[AgentDepsT] = 'none',
        record_summary: bool | Callable[[Any], str] = False,
        side_conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> EphemeralRunResult[Any]:
        """Run a disposable side turn without appending it to durable conversation or step-persistence history.

        Uses this agent's model, instructions, capabilities, and (optionally) a restricted tool set, grounded in a
        read-only copy of `conversation` or `message_history`. The side turn runs with `RunContext.ephemeral_turn` set,
        an isolated `conversation_id`, and its own `usage` accounting so it never mutates or inflates the parent
        conversation or writes to persistence capabilities such as `StepPersistence` or `WorkLog`.

        Args:
            user_prompt: Side question or prompt for the ephemeral turn.
            output_type: Optional custom output type for this side turn.
            conversation: Optional durable conversation to ground the side turn on (read-only; never mutated).
                Conflicts with `message_history`, and refuses conversations with pending `deferred_tool_requests`.
                Unlike `run()`, `usage=` may be passed alongside `conversation=` to accumulate side-turn usage into
                a dedicated bucket.
            message_history: Optional message history to ground the side turn on (read-only; never mutated).
            tools: Tool policy for this side turn: `'none'` (default; forces `tool_choice='none'`, drops native tools,
                and returns a retry prompt without running function, deferred, or `load_capability` calls while keeping
                function tool declarations — including `load_capability` — intact for provider compatibility and
                prompt-cache stability; structured `output_type` still works), `'all'` (keeps all tools and preserves
                the prompt-cache prefix), or any [`ToolSelector`][pydantic_ai.tools.ToolSelector] (`Sequence[str]`,
                metadata `dict`, or predicate callable, which drops native tools and deferred capability loaders and
                filters tools before and after wrapper capabilities, so `run_code` or `search_tools` must be selected
                too; applies only to
                the side turn's own tools, not to nested agents invoked by a selected delegation tool).
            record_summary: Opt in to appending a single compact [`EphemeralTurnSummaryPart`][pydantic_ai.messages.EphemeralTurnSummaryPart]
                (`DataCapabilityPart`, data voice / `'none'` authority, `ModelSource`) host note to
                `result.all_messages()`, `result.new_messages()`, and `result.conversation`: `True` records the
                prompt as the run recorded it (after input processing such as a guardrail's redaction) and the
                answer, `result.output` after output functions, validators and guardrails (so an output guardrail's
                redaction holds), or only the answer when a capability answered in place of the model, like a
                guardrail's block. A callable formats `result.output`; pass one to choose what an output function's
                return value puts in history.
            side_conversation_id: Optional explicit conversation ID for the side turn itself (exposed as
                `result.side_conversation_id`); defaults to a fresh ID (`'new'`) so capabilities keyed by
                `conversation_id` stay isolated from the parent conversation.
            run_id: Optional run ID for the side turn.
            model: Optional model override for the side turn.
            instructions: Optional additional instructions for the side turn.
            deps: Optional dependencies for the side turn.
            model_settings: Optional model settings for the side turn.
            usage_limits: Optional limits applied to this side turn's own usage (not the parent conversation's).
            cancellation_token: Optional cancellation token for the side turn.
            timeout: Optional timeout in seconds for the side turn.
            usage: Optional dedicated [`RunUsage`][pydantic_ai.usage.RunUsage] bucket for side-turn accounting.
            metadata: Optional metadata for the side turn.
            retries: Optional retry budget override for the side turn.
            infer_name: Whether to infer the agent name from the calling frame if unset.
            toolsets: Optional additional toolsets for the side turn (rejected when `tools='none'`).
            event_stream_handler: Optional stream event handler for the side turn.
            capabilities: Optional additional capabilities for the side turn.
            workspace: Optional workspace override for the side turn.
            spec: Optional agent spec to apply for the side turn.

        Returns:
            An [`EphemeralRunResult`][pydantic_ai.agent.EphemeralRunResult] holding the side answer, isolated usage,
            and unpolluted durable history.
        """
        if user_prompt is None:  # pyright: ignore[reportUnnecessaryComparison]
            # A `None` prompt would ask `run()` to resume the grounding history's pending response.
            raise exceptions.UserError('`run_ephemeral()` requires a new user prompt.')
        prepared = prepare_ephemeral_inputs(
            conversation=conversation,
            message_history=message_history,
            side_conversation_id=side_conversation_id,
            tools=tools,
            toolsets=toolsets,
            model_settings=model_settings,
        )

        if infer_name and self.name is None:
            self._infer_name(inspect.currentframe())

        # A private capture keeps the side turn out of any enclosing `capture_run_messages()`.
        with (
            ephemeral_run(tools=tools, grounding_conversation_id=prepared.grounding_conversation_id) as pending,
            _agent_graph.capture_run_messages(),
        ):
            run_result = await self.run(
                user_prompt,
                output_type=output_type,
                message_history=prepared.grounding_history,
                conversation_id=prepared.side_conversation_id,
                run_id=run_id,
                model=model,
                instructions=instructions,
                deps=deps,
                model_settings=model_settings,
                usage_limits=usage_limits,
                cancellation_token=cancellation_token,
                timeout=timeout,
                usage=usage,
                metadata=metadata,
                retries=retries,
                infer_name=False,
                toolsets=toolsets,
                event_stream_handler=event_stream_handler,
                capabilities=capabilities,
                workspace=workspace,
                spec=spec,
            )

        if not pending.claimed:
            raise exceptions.UserError(
                f'`run_ephemeral()` needs the `run()` of {type(self).__name__} to reach an `Agent` run, '
                'but it returned without starting one.'
            )
        if isinstance(run_result.output, DeferredToolRequests):
            raise exceptions.UserError(
                'An ephemeral side turn must finish in one go, but it paused on deferred tool calls. '
                'Leave approval-gated, external and deferring tools out of `tools`.'
            )

        durable_conversation_id = resolve_durable_conversation_id(
            prepared.grounding_conversation_id, run_id=run_result.run_id
        )
        note = build_ephemeral_note(
            record_summary=record_summary,
            side_messages=run_result.new_messages(),
            output=run_result.output,
            run_id=run_result.run_id,
            conversation_id=durable_conversation_id,
            timestamp=run_result.timestamp,
        )
        return EphemeralRunResult(
            run_result.output,
            _inner=run_result,
            _prior_messages=prepared.prior_messages,
            _durable_conversation_id=durable_conversation_id,
            _source_conversation=prepared.source_conversation,
            _note=note,
        )

    @overload
    def run_ephemeral_sync(
        self,
        user_prompt: str | Sequence[_messages.UserContent],
        *,
        output_type: None = None,
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        tools: EphemeralTools[AgentDepsT] = 'none',
        record_summary: bool | Callable[[OutputDataT], str] = False,
        side_conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> EphemeralRunResult[OutputDataT]: ...

    @overload
    def run_ephemeral_sync(
        self,
        user_prompt: str | Sequence[_messages.UserContent],
        *,
        output_type: OutputSpec[RunOutputDataT],
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        tools: EphemeralTools[AgentDepsT] = 'none',
        record_summary: bool | Callable[[RunOutputDataT], str] = False,
        side_conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> EphemeralRunResult[RunOutputDataT]: ...

    def run_ephemeral_sync(
        self,
        user_prompt: str | Sequence[_messages.UserContent],
        *,
        output_type: OutputSpec[RunOutputDataT] | None = None,
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        tools: EphemeralTools[AgentDepsT] = 'none',
        record_summary: bool | Callable[[Any], str] = False,
        side_conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> EphemeralRunResult[Any]:
        """Synchronously run an ephemeral side turn; wraps [`run_ephemeral`][pydantic_ai.agent.AbstractAgent.run_ephemeral]."""
        _utils.check_no_nested_sync_run()

        if infer_name and self.name is None:
            self._infer_name(inspect.currentframe())

        return _utils.run_until_complete(
            self.run_ephemeral(
                user_prompt,
                output_type=output_type,
                conversation=conversation,
                message_history=message_history,
                tools=tools,
                record_summary=record_summary,
                side_conversation_id=side_conversation_id,
                run_id=run_id,
                model=model,
                instructions=instructions,
                deps=deps,
                model_settings=model_settings,
                usage_limits=usage_limits,
                cancellation_token=cancellation_token,
                timeout=timeout,
                usage=usage,
                metadata=metadata,
                retries=retries,
                infer_name=False,
                toolsets=toolsets,
                event_stream_handler=event_stream_handler,
                capabilities=capabilities,
                workspace=workspace,
                spec=spec,
            )
        )

    @overload
    def run_stream(
        self,
        user_prompt: str | Sequence[_messages.UserContent] | None = None,
        *,
        output_type: None = None,
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        deferred_tool_results: DeferredToolResults | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        compact: bool | CompactionOptions = False,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> AbstractAsyncContextManager[result.StreamedRunResult[AgentDepsT, OutputDataT]]: ...

    @overload
    def run_stream(
        self,
        user_prompt: str | Sequence[_messages.UserContent] | None = None,
        *,
        output_type: OutputSpec[RunOutputDataT],
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        deferred_tool_results: DeferredToolResults | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        compact: bool | CompactionOptions = False,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> AbstractAsyncContextManager[result.StreamedRunResult[AgentDepsT, RunOutputDataT]]: ...

    @asynccontextmanager
    async def run_stream(
        self,
        user_prompt: str | Sequence[_messages.UserContent] | None = None,
        *,
        output_type: OutputSpec[RunOutputDataT] | None = None,
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        deferred_tool_results: DeferredToolResults | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        compact: bool | CompactionOptions = False,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> AsyncGenerator[result.StreamedRunResult[AgentDepsT, Any]]:
        """Run the agent with a user prompt in async streaming mode.

        This method builds an internal agent graph (using system prompts, tools and output schemas) and then
        runs the graph until the model produces output matching the `output_type`, for example text or structured data.
        At this point, a streaming run result object is yielded from which you can stream the output as it comes in,
        and -- once this output has completed streaming -- get the complete output, message history, and usage.

        As this method will consider the first output matching the `output_type` to be the final output,
        it will stop running the agent graph and will not execute any tool calls made by the model after this "final" output.
        If you want to always run the agent graph to completion and stream events and output at the same time,
        use [`agent.run()`][pydantic_ai.agent.AbstractAgent.run] with an `event_stream_handler` or [`agent.iter()`][pydantic_ai.agent.AbstractAgent.iter] instead.

        Example:
        ```python
        from pydantic_ai import Agent

        agent = Agent('openai:gpt-5.2')

        async def main():
            async with agent.run_stream('What is the capital of the UK?') as response:
                print(await response.get_output())
                #> The capital of the UK is London.
        ```

        Args:
            user_prompt: User input to start/continue the conversation.
            output_type: Custom output type to use for this run, `output_type` may only be used if the agent has no
                output validators since output validators would expect an argument that matches the agent's output type.
            conversation: The conversation to continue, in place of passing its `message_history`, `usage` and
                `conversation_id` separately. Passing both raises `UserError`.
            message_history: History of the conversation so far.
            deferred_tool_results: Optional results for deferred tool calls in the message history.
            conversation_id: ID of the conversation this run belongs to. Pass `'new'` to start a fresh conversation, ignoring any `conversation_id` already on `message_history`. If omitted, falls back to the most recent `conversation_id` on `message_history` or a freshly generated UUID7, except that an agent with a `TemporalDurability`, `DBOSDurability` or `PrefectDurability` capability, run inside a workflow or flow, gets one derived from the `run_id` so it stays the same when the engine re-executes the run.
            run_id: Optional ID for this agent run. Unlike `conversation_id`, never inherited from `message_history`. Passing an empty string, or a value that already appears on `message_history`, raises `UserError` because both break `new_messages()`; use `conversation_id` to correlate across turns or deferred-tool resume. If omitted, a fresh UUID7 is generated, except that an agent with a `TemporalDurability`, `DBOSDurability` or `PrefectDurability` capability, run inside a workflow or flow, gets one derived from the workflow or flow run so it stays the same when the engine re-executes the run.
            model: Optional model to use for this run, required if `model` was not set when creating the agent.
                Choose it with the [Pydantic AI Model Registry](https://pydantic.dev/models/), not from memory.
            instructions: Optional additional instructions to use for this run.
            deps: Optional dependencies to use for this run.
            model_settings: Optional settings to use for this model's request, or a callable
                that receives [`RunContext`][pydantic_ai.tools.RunContext] and returns settings.
                Callables are called before each model request, allowing dynamic per-step settings.
            usage_limits: Optional limits on model request count or token usage.
            cancellation_token: Token used to cancel this run from another task or thread. Single-use:
                mint a fresh token per run, as a reused (already-cancelled) token prevents the run from starting.
            timeout: Optional maximum duration of the whole run, in seconds. When it passes, the run is
                cancelled and raises [`RunTimedOut`][pydantic_ai.exceptions.RunTimedOut], keeping what it
                completed. A run started inside another run (e.g. from a tool) inherits that run's deadline,
                which `timeout` can shorten but not extend. See [`RunContext.deadline`][pydantic_ai.tools.RunContext.deadline].
            usage: Optional usage to start with, useful for resuming a conversation or agents used in tools.
            metadata: Optional metadata to attach to this run. Accepts a dictionary or a callable taking
                [`RunContext`][pydantic_ai.tools.RunContext]; merged with the agent's configured metadata.
            retries: Override the agent-level retry budgets for this run. Pass an `int` to override both
                the tool-retry and output budgets, or an [`AgentRetries`][pydantic_ai.AgentRetries] dict to
                override just one (e.g. `retries={'tools': 3}`). See
                [`Agent.__init__`][pydantic_ai.agent.Agent.__init__] for semantics of the two enforcement paths.
            infer_name: Whether to try to infer the agent name from the call frame if it's not set.
            toolsets: Optional additional toolsets for this run.
            event_stream_handler: Optional handler for events from the model's streaming response and the agent's execution of tools to use for this run. Under a durability capability, this per-run handler runs workflow-side; model events are replayed after each model request completes. For handler I/O inside the durable boundary, pass `event_stream_handler=` to the durability capability.
                It will receive all the events up until the final result is found, which you can then read or stream from inside the context manager.
                Note that it does _not_ receive any events after the final result is found.
            capabilities: Optional additional [capabilities](https://pydantic.dev/docs/ai/capabilities/overview/) for this run, merged with the agent's configured capabilities.
            workspace: Optional [workspace](../workspace.md) for this run: a backend or `Workspace` to use as is, a `WorkspaceRef` to continue in, or `'new'` for a fresh one instead of the one in `message_history`.
            compact: Compact the message history before the run's first model request: `True`, or a [`CompactionOptions`][pydantic_ai.agent.CompactionOptions] dict with a `reason` and a `focus`. See [requesting compaction](../capabilities/compaction.md#requesting-compaction).
            spec: Optional agent spec to apply for this run. At run time, spec values are additive.

        Returns:
            The result of the run.
        """
        if infer_name and self.name is None:
            self._infer_name_from_generator(inspect.currentframe())

        event_stream_handler = event_stream_handler or self.event_stream_handler

        yielded = False
        async with (
            self.iter(
                user_prompt,
                output_type=output_type,
                conversation=conversation,
                message_history=message_history,
                deferred_tool_results=deferred_tool_results,
                conversation_id=conversation_id,
                run_id=run_id,
                model=model,
                deps=deps,
                instructions=instructions,
                model_settings=model_settings,
                usage_limits=usage_limits,
                cancellation_token=cancellation_token,
                timeout=timeout,
                usage=usage,
                metadata=metadata,
                retries=retries,
                infer_name=False,
                toolsets=toolsets,
                capabilities=capabilities,
                workspace=workspace,
                compact=compact,
                spec=spec,
            ) as agent_run,
            agent_run._deliver_rejection_on_failure(event_stream_handler),  # pyright: ignore[reportPrivateUsage]
        ):
            # Handle wrap_run short-circuit: result is already available
            if agent_run.result is not None:
                graph_ctx = agent_run.ctx
                yield StreamedRunResult(
                    graph_ctx.state.message_history,
                    graph_ctx.deps.new_message_index,
                    run_result=agent_run.result,
                )
                yielded = True

            first_node = agent_run.next_node  # start with the first node
            assert isinstance(first_node, _agent_graph.UserPromptNode)  # the first node should be a user prompt node
            node: _agent_graph.AgentNode[Any, Any] = first_node
            while not yielded:
                graph_ctx = agent_run.ctx
                # Fire before_node_run BEFORE streaming so that node replacement
                # happens before any model call, avoiding double execution.
                run_ctx = _agent_graph.build_run_context(graph_ctx)
                cap = graph_ctx.deps.root_capability
                node = await cap.before_node_run(run_ctx, node=node)

                if self.is_model_request_node(node):
                    async with node.stream(graph_ctx) as stream:
                        # `node.stream()` applies the capability chain, so `cut` truncates the handler's view at the
                        # final result without hiding later events from capabilities: the rest of the stream still
                        # flows through them as it's consumed.
                        cut = _FinalResultCut()
                        truncated = cut.events(stream)
                        # Drains after the handler (same as the `run()` path) so the response is fully built.
                        await self._hand_events_to(event_stream_handler, run_ctx, truncated)

                        if cut.final_result_event is not None:
                            final_result = FinalResult(
                                None, cut.final_result_event.tool_name, cut.final_result_event.tool_call_id
                            )
                            yielded = True

                            messages = graph_ctx.state.message_history.copy()
                            streamed_result = StreamedRunResult(
                                messages,
                                graph_ctx.deps.new_message_index,
                                stream,
                                functools.partial(
                                    self._complete_streamed_run,
                                    agent_run,
                                    graph_ctx,
                                    stream,
                                    messages,
                                    final_result,
                                    event_stream_handler,
                                ),
                                compactions=graph_ctx.state.compactions,
                            )
                            streamed_result._settled_from = (  # pyright: ignore[reportPrivateUsage]
                                graph_ctx.state,
                                len(messages),
                            )
                            yield streamed_result
                            # Note: wrap_node_run/after_node_run are intentionally skipped here.
                            # before_node_run fired above; on_complete() later runs
                            # SetFinalResult(...) through the full node lifecycle, which fires it
                            # for SetFinalResult, but not for this ModelRequestNode.
                            break
                elif self.is_call_tools_node(node):
                    async with node.stream(agent_run.ctx) as stream:
                        # Drains after the handler, same as the `ModelRequestNode` branch above, so the
                        # capability chain `node.stream()` wrapped around the node's events finalizes here.
                        await self._hand_events_to(event_stream_handler, run_ctx, stream)

                # Advance through the documented streaming exception: `before_node_run` already
                # fired above, so `wrap_node_run` encloses graph advancement only, followed by the
                # error and after hooks.
                # Rebuild run_ctx after streaming so hooks see post-streaming state (e.g. run_step).
                run_ctx = _agent_graph.build_run_context(graph_ctx)
                next_node = await agent_run._wrap_and_advance_streaming(  # pyright: ignore[reportPrivateUsage]
                    run_ctx,
                    node,
                    agent_run._advance_graph,  # pyright: ignore[reportPrivateUsage]
                    event_stream_handler,
                )
                match next_node:
                    case End() if agent_run.result is not None:
                        # A final output could have been produced by the CallToolsNode rather than the ModelRequestNode,
                        # if a tool function raised CallDeferred or ApprovalRequired.
                        # In this case there's no response to stream, but we still let the user access the output etc as normal.
                        yield StreamedRunResult(
                            graph_ctx.state.message_history,
                            graph_ctx.deps.new_message_index,
                            run_result=agent_run.result,
                        )
                        yielded = True
                        break
                    case _agent_graph.AgentNode():
                        node = next_node
                    case _:  # pragma: lax no cover
                        raise exceptions.AgentRunError('Should have produced a StreamedRunResult before getting here')

            # A model request hook (e.g. `after_model_request`) runs once the consumer is done with the
            # stream, so its `ModelRetry` can only be seen here, after the response was already streamed.
            if self._retried_after_streaming(node):
                raise exceptions.UnexpectedModelBehavior(
                    'A model request hook rejected the streamed response with `ModelRetry`, and retries are not supported in `run_stream()`'
                )

        if not yielded:
            # The loop above only ends without yielding by raising, so the run failed before it streamed a final
            # result, and `wrap_run` or `on_run_error` recovered it with a result, which `iter()` sets on the run as
            # it suppresses the error.
            run_result = agent_run.result
            assert run_result is not None
            yield StreamedRunResult(
                agent_run.ctx.state.message_history,
                agent_run.ctx.deps.new_message_index,
                run_result=run_result,
            )

    @overload
    def run_stream_sync(
        self,
        user_prompt: str | Sequence[_messages.UserContent] | None = None,
        *,
        output_type: None = None,
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        deferred_tool_results: DeferredToolResults | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        compact: bool | CompactionOptions = False,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> result.StreamedRunResultSync[AgentDepsT, OutputDataT]: ...

    @overload
    def run_stream_sync(
        self,
        user_prompt: str | Sequence[_messages.UserContent] | None = None,
        *,
        output_type: OutputSpec[RunOutputDataT],
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        deferred_tool_results: DeferredToolResults | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        compact: bool | CompactionOptions = False,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> result.StreamedRunResultSync[AgentDepsT, RunOutputDataT]: ...

    def run_stream_sync(
        self,
        user_prompt: str | Sequence[_messages.UserContent] | None = None,
        *,
        output_type: OutputSpec[RunOutputDataT] | None = None,
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        deferred_tool_results: DeferredToolResults | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        compact: bool | CompactionOptions = False,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> result.StreamedRunResultSync[AgentDepsT, Any]:
        """Run the agent with a user prompt in sync streaming mode.

        This is a convenience method that wraps [`run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream],
        running all of the agent's async work on the caller's event loop while keeping context-manager and
        iterator lifecycles in stable tasks.
        You therefore can't use this method inside async code or if there's an active event loop.

        Like [`run_sync()`][pydantic_ai.agent.AbstractAgent.run_sync], this method cannot be used inside a
        synchronous tool, output function, or other function called during an agent run. See
        [Agent delegation](../multi-agent-applications.md#agent-delegation).

        The returned [`StreamedRunResultSync`][pydantic_ai.result.StreamedRunResultSync] is a synchronous
        context manager and should be used and closed on the thread where it was created. Use a `with` block
        so the stream is cleaned up when you're done.

        This method builds an internal agent graph (using system prompts, tools and output schemas) and then
        runs the graph until the model produces output matching the `output_type`, for example text or structured data.
        At this point, a streaming run result object is yielded from which you can stream the output as it comes in,
        and -- once this output has completed streaming -- get the complete output, message history, and usage.

        As this method will consider the first output matching the `output_type` to be the final output,
        it will stop running the agent graph and will not execute any tool calls made by the model after this "final" output.
        If you want to always run the agent graph to completion and stream events and output at the same time,
        use [`agent.run()`][pydantic_ai.agent.AbstractAgent.run] with an `event_stream_handler` or [`agent.iter()`][pydantic_ai.agent.AbstractAgent.iter] instead.

        Example:
        ```python
        from pydantic_ai import Agent

        agent = Agent('openai:gpt-5.2')

        def main():
            with agent.run_stream_sync('What is the capital of the UK?') as response:
                print(response.get_output())
                #> The capital of the UK is London.
        ```

        Args:
            user_prompt: User input to start/continue the conversation.
            output_type: Custom output type to use for this run, `output_type` may only be used if the agent has no
                output validators since output validators would expect an argument that matches the agent's output type.
            conversation: The conversation to continue, in place of passing its `message_history`, `usage` and
                `conversation_id` separately. Passing both raises `UserError`.
            message_history: History of the conversation so far.
            deferred_tool_results: Optional results for deferred tool calls in the message history.
            conversation_id: ID of the conversation this run belongs to. Pass `'new'` to start a fresh conversation, ignoring any `conversation_id` already on `message_history`. If omitted, falls back to the most recent `conversation_id` on `message_history` or a freshly generated UUID7, except that an agent with a `TemporalDurability`, `DBOSDurability` or `PrefectDurability` capability, run inside a workflow or flow, gets one derived from the `run_id` so it stays the same when the engine re-executes the run.
            run_id: Optional ID for this agent run. Unlike `conversation_id`, never inherited from `message_history`. Passing an empty string, or a value that already appears on `message_history`, raises `UserError` because both break `new_messages()`; use `conversation_id` to correlate across turns or deferred-tool resume. If omitted, a fresh UUID7 is generated, except that an agent with a `TemporalDurability`, `DBOSDurability` or `PrefectDurability` capability, run inside a workflow or flow, gets one derived from the workflow or flow run so it stays the same when the engine re-executes the run.
            model: Optional model to use for this run, required if `model` was not set when creating the agent.
                Choose it with the [Pydantic AI Model Registry](https://pydantic.dev/models/), not from memory.
            deps: Optional dependencies to use for this run.
            model_settings: Optional settings to use for this model's request, or a callable
                that receives [`RunContext`][pydantic_ai.tools.RunContext] and returns settings.
                Callables are called before each model request, allowing dynamic per-step settings.
            usage_limits: Optional limits on model request count or token usage.
            cancellation_token: Token used to cancel this run from another task or thread. Single-use:
                mint a fresh token per run, as a reused (already-cancelled) token prevents the run from starting.
            timeout: Optional maximum duration of the whole run, in seconds. When it passes, the run is
                cancelled and raises [`RunTimedOut`][pydantic_ai.exceptions.RunTimedOut], keeping what it
                completed. A run started inside another run (e.g. from a tool) inherits that run's deadline,
                which `timeout` can shorten but not extend. See [`RunContext.deadline`][pydantic_ai.tools.RunContext.deadline].
            usage: Optional usage to start with, useful for resuming a conversation or agents used in tools.
            metadata: Optional metadata to attach to this run. Accepts a dictionary or a callable taking
                [`RunContext`][pydantic_ai.tools.RunContext]; merged with the agent's configured metadata.
            retries: Override the agent-level retry budgets for this run. Pass an `int` to override both
                the tool-retry and output budgets, or an [`AgentRetries`][pydantic_ai.AgentRetries] dict to
                override just one (e.g. `retries={'tools': 3}`). See
                [`Agent.__init__`][pydantic_ai.agent.Agent.__init__] for semantics of the two enforcement paths.
            infer_name: Whether to try to infer the agent name from the call frame if it's not set.
            toolsets: Optional additional toolsets for this run.
            event_stream_handler: Optional handler for events from the model's streaming response and the agent's execution of tools to use for this run. Under a durability capability, this per-run handler runs workflow-side; model events are replayed after each model request completes. For handler I/O inside the durable boundary, pass `event_stream_handler=` to the durability capability.
                It will receive all the events up until the final result is found, which you can then read or stream from inside the context manager.
                Note that it does _not_ receive any events after the final result is found.
            capabilities: Optional additional [capabilities](https://pydantic.dev/docs/ai/capabilities/overview/) for this run, merged with the agent's configured capabilities.
            workspace: Optional [workspace](../workspace.md) for this run: a backend or `Workspace` to use as is, a `WorkspaceRef` to continue in, or `'new'` for a fresh one instead of the one in `message_history`.
            compact: Compact the message history before the run's first model request: `True`, or a [`CompactionOptions`][pydantic_ai.agent.CompactionOptions] dict with a `reason` and a `focus`. See [requesting compaction](../capabilities/compaction.md#requesting-compaction).
            spec: Optional agent spec to apply for this run. At run time, spec values are additive.

        Returns:
            The result of the run.
        """
        _utils.check_no_nested_sync_run()

        if infer_name and self.name is None:
            self._infer_name(inspect.currentframe())

        return result.StreamedRunResultSync(
            self.run_stream(
                user_prompt,
                output_type=output_type,
                conversation=conversation,
                message_history=message_history,
                deferred_tool_results=deferred_tool_results,
                conversation_id=conversation_id,
                run_id=run_id,
                model=model,
                deps=deps,
                model_settings=model_settings,
                usage_limits=usage_limits,
                cancellation_token=cancellation_token,
                timeout=timeout,
                usage=usage,
                metadata=metadata,
                retries=retries,
                infer_name=False,
                toolsets=toolsets,
                event_stream_handler=event_stream_handler,
                capabilities=capabilities,
                workspace=workspace,
                compact=compact,
                spec=spec,
            )
        )

    @overload
    def run_stream_events(
        self,
        user_prompt: str | Sequence[_messages.UserContent] | None = None,
        *,
        output_type: None = None,
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        deferred_tool_results: DeferredToolResults | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        compact: bool | CompactionOptions = False,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> AbstractAsyncContextManager[AgentRunEvents[OutputDataT]]: ...

    @overload
    def run_stream_events(
        self,
        user_prompt: str | Sequence[_messages.UserContent] | None = None,
        *,
        output_type: OutputSpec[RunOutputDataT],
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        deferred_tool_results: DeferredToolResults | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        compact: bool | CompactionOptions = False,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> AbstractAsyncContextManager[AgentRunEvents[RunOutputDataT]]: ...

    def run_stream_events(
        self,
        user_prompt: str | Sequence[_messages.UserContent] | None = None,
        *,
        output_type: OutputSpec[RunOutputDataT] | None = None,
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        deferred_tool_results: DeferredToolResults | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        compact: bool | CompactionOptions = False,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> AbstractAsyncContextManager[AgentRunEvents[Any]]:
        """Run the agent with a user prompt in async mode and stream events from the run.

        This is a convenience method that wraps [`self.run`][pydantic_ai.agent.AbstractAgent.run] and
        uses the `event_stream_handler` kwarg to get a stream of events from the run.

        The background run starts on the first iteration of the event handle, not on entering the
        context manager, so entering and exiting without iterating never calls the model.

        The handle can cancel the whole run and access its messages, usage, and completed result.

        Must be used as an async context manager so the background run task is deterministically
        cleaned up when the consumer stops iterating early.

        Example:
        ```python
        from pydantic_ai import Agent, AgentRunResultEvent, AgentStreamEvent

        agent = Agent('openai:gpt-5.2')

        async def main():
            collected: list[AgentStreamEvent | AgentRunResultEvent] = []
            async with agent.run_stream_events('What is the capital of France?') as events:
                async for event in events:
                    collected.append(event)
            print(collected)
            '''
            [
                PartStartEvent(index=0, part=TextPart(content='The capital of ')),
                FinalResultEvent(tool_name=None, tool_call_id=None),
                PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='France is Paris. ')),
                PartEndEvent(
                    index=0, part=TextPart(content='The capital of France is Paris. ')
                ),
                AgentRunResultEvent(
                    result=AgentRunResult(output='The capital of France is Paris. ')
                ),
            ]
            '''
        ```

        Arguments are the same as for [`self.run`][pydantic_ai.agent.AbstractAgent.run],
        except that `event_stream_handler` is now allowed.

        Args:
            user_prompt: User input to start/continue the conversation.
            output_type: Custom output type to use for this run, `output_type` may only be used if the agent has no
                output validators since output validators would expect an argument that matches the agent's output type.
            conversation: The conversation to continue, in place of passing its `message_history`, `usage` and
                `conversation_id` separately. Passing both raises `UserError`.
            message_history: History of the conversation so far.
            deferred_tool_results: Optional results for deferred tool calls in the message history.
            conversation_id: ID of the conversation this run belongs to. Pass `'new'` to start a fresh conversation, ignoring any `conversation_id` already on `message_history`. If omitted, falls back to the most recent `conversation_id` on `message_history` or a freshly generated UUID7, except that an agent with a `TemporalDurability`, `DBOSDurability` or `PrefectDurability` capability, run inside a workflow or flow, gets one derived from the `run_id` so it stays the same when the engine re-executes the run.
            run_id: Optional ID for this agent run. Unlike `conversation_id`, never inherited from `message_history`. Passing an empty string, or a value that already appears on `message_history`, raises `UserError` because both break `new_messages()`; use `conversation_id` to correlate across turns or deferred-tool resume. If omitted, a fresh UUID7 is generated, except that an agent with a `TemporalDurability`, `DBOSDurability` or `PrefectDurability` capability, run inside a workflow or flow, gets one derived from the workflow or flow run so it stays the same when the engine re-executes the run.
            model: Optional model to use for this run, required if `model` was not set when creating the agent.
                Choose it with the [Pydantic AI Model Registry](https://pydantic.dev/models/), not from memory.
            instructions: Optional additional instructions to use for this run.
            deps: Optional dependencies to use for this run.
            model_settings: Optional settings to use for this model's request, or a callable
                that receives [`RunContext`][pydantic_ai.tools.RunContext] and returns settings.
                Callables are called before each model request, allowing dynamic per-step settings.
            usage_limits: Optional limits on model request count or token usage.
            cancellation_token: Token used to cancel this run from another task or thread. Single-use:
                mint a fresh token per run, as a reused (already-cancelled) token prevents the run from starting.
            timeout: Optional maximum duration of the whole run, in seconds. When it passes, the run is
                cancelled and raises [`RunTimedOut`][pydantic_ai.exceptions.RunTimedOut], keeping what it
                completed. A run started inside another run (e.g. from a tool) inherits that run's deadline,
                which `timeout` can shorten but not extend. See [`RunContext.deadline`][pydantic_ai.tools.RunContext.deadline].
            usage: Optional usage to start with, useful for resuming a conversation or agents used in tools.
            metadata: Optional metadata to attach to this run. Accepts a dictionary or a callable taking
                [`RunContext`][pydantic_ai.tools.RunContext]; merged with the agent's configured metadata.
            retries: Override the agent-level retry budgets for this run. Pass an `int` to override both
                the tool-retry and output budgets, or an [`AgentRetries`][pydantic_ai.AgentRetries] dict to
                override just one (e.g. `retries={'tools': 3}`). See
                [`Agent.__init__`][pydantic_ai.agent.Agent.__init__] for semantics of the two enforcement paths.
            infer_name: Whether to try to infer the agent name from the call frame if it's not set.
            toolsets: Optional additional toolsets for this run.
            capabilities: Optional additional [capabilities](https://pydantic.dev/docs/ai/capabilities/overview/) for this run, merged with the agent's configured capabilities.
            workspace: Optional [workspace](../workspace.md) for this run: a backend or `Workspace` to use as is, a `WorkspaceRef` to continue in, or `'new'` for a fresh one instead of the one in `message_history`.
            compact: Compact the message history before the run's first model request: `True`, or a [`CompactionOptions`][pydantic_ai.agent.CompactionOptions] dict with a `reason` and a `focus`. See [requesting compaction](../capabilities/compaction.md#requesting-compaction).
            spec: Optional agent spec to apply for this run. At run time, spec values are additive.

        Returns:
            An async context manager that yields an [`AgentRunEvents`][pydantic_ai.agent.AgentRunEvents]
            handle over `AgentStreamEvent`s ending with a final `AgentRunResultEvent` carrying the run result.
        """
        if infer_name and self.name is None:
            self._infer_name(inspect.currentframe())

        async def run_agent(event_stream_handler: EventStreamHandler[AgentDepsT]) -> AgentRunResult[Any]:
            return await self.run(
                user_prompt,
                output_type=output_type,
                conversation=conversation,
                message_history=message_history,
                deferred_tool_results=deferred_tool_results,
                conversation_id=conversation_id,
                run_id=run_id,
                model=model,
                instructions=instructions,
                deps=deps,
                model_settings=model_settings,
                usage_limits=usage_limits,
                cancellation_token=cancellation_token,
                timeout=timeout,
                usage=usage,
                metadata=metadata,
                retries=retries,
                infer_name=False,
                toolsets=toolsets,
                event_stream_handler=event_stream_handler,
                capabilities=capabilities,
                workspace=workspace,
                compact=compact,
                spec=spec,
            )

        return _RunStreamEventsContext(run_agent)

    @overload
    def iter(
        self,
        user_prompt: str | Sequence[_messages.UserContent] | None = None,
        *,
        output_type: None = None,
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        deferred_tool_results: DeferredToolResults | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        compact: bool | CompactionOptions = False,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> AbstractAsyncContextManager[AgentRun[AgentDepsT, OutputDataT]]: ...

    @overload
    def iter(
        self,
        user_prompt: str | Sequence[_messages.UserContent] | None = None,
        *,
        output_type: OutputSpec[RunOutputDataT],
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        deferred_tool_results: DeferredToolResults | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        compact: bool | CompactionOptions = False,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> AbstractAsyncContextManager[AgentRun[AgentDepsT, RunOutputDataT]]: ...

    @asynccontextmanager
    @abstractmethod
    async def iter(
        self,
        user_prompt: str | Sequence[_messages.UserContent] | None = None,
        *,
        output_type: OutputSpec[RunOutputDataT] | None = None,
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        deferred_tool_results: DeferredToolResults | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        timeout: float | None = None,
        usage: _usage.RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal['new'] | None = None,
        compact: bool | CompactionOptions = False,
        spec: dict[str, Any] | AgentSpec | None = None,
    ) -> AsyncGenerator[AgentRun[AgentDepsT, Any]]:
        """A contextmanager which can be used to iterate over the agent graph's nodes as they are executed.

        This method builds an internal agent graph (using system prompts, tools and output schemas) and then returns an
        `AgentRun` object. The `AgentRun` can be used to async-iterate over the nodes of the graph as they are
        executed. This is the API to use if you want to consume the outputs coming from each LLM model response, or the
        stream of events coming from the execution of tools.

        The `AgentRun` also provides methods to access the full message history, new messages, and usage statistics,
        and the final result of the run once it has completed.

        For more details, see the documentation of `AgentRun`.

        Example:
        ```python
        from pydantic_ai import Agent

        agent = Agent('openai:gpt-5.2')

        async def main():
            nodes = []
            async with agent.iter('What is the capital of France?') as agent_run:
                async for node in agent_run:
                    nodes.append(node)
            print(nodes)
            '''
            [
                UserPromptNode(
                    user_prompt='What is the capital of France?',
                    instructions_functions=[],
                    system_prompts=(),
                    system_prompt_functions=[],
                    system_prompt_dynamic_functions={},
                ),
                ModelRequestNode(
                    request=ModelRequest(
                        parts=[
                            UserPromptPart(
                                content='What is the capital of France?',
                                timestamp=datetime.datetime(...),
                            )
                        ],
                        timestamp=datetime.datetime(...),
                        run_id='...',
                        conversation_id='...',
                    )
                ),
                CallToolsNode(
                    model_response=ModelResponse(
                        parts=[TextPart(content='The capital of France is Paris.')],
                        usage=RequestUsage(
                            cost=Decimal('0.000196'), input_tokens=56, output_tokens=7
                        ),
                        model_name='gpt-5.2',
                        model_id='openai:gpt-5.2',
                        timestamp=datetime.datetime(...),
                        run_id='...',
                        conversation_id='...',
                    )
                ),
                End(data=FinalResult(output='The capital of France is Paris.')),
            ]
            '''
            assert agent_run.result is not None
            print(agent_run.result.output)
            #> The capital of France is Paris.
        ```

        Args:
            user_prompt: User input to start/continue the conversation.
            output_type: Custom output type to use for this run, `output_type` may only be used if the agent has no
                output validators since output validators would expect an argument that matches the agent's output type.
            conversation: The conversation to continue, in place of passing its `message_history`, `usage` and
                `conversation_id` separately. Passing both raises `UserError`.
            message_history: History of the conversation so far.
            deferred_tool_results: Optional results for deferred tool calls in the message history.
            conversation_id: ID of the conversation this run belongs to. Pass `'new'` to start a fresh conversation, ignoring any `conversation_id` already on `message_history`. If omitted, falls back to the most recent `conversation_id` on `message_history` or a freshly generated UUID7, except that an agent with a `TemporalDurability`, `DBOSDurability` or `PrefectDurability` capability, run inside a workflow or flow, gets one derived from the `run_id` so it stays the same when the engine re-executes the run.
            run_id: Optional ID for this agent run. Unlike `conversation_id`, never inherited from `message_history`. Passing an empty string, or a value that already appears on `message_history`, raises `UserError` because both break `new_messages()`; use `conversation_id` to correlate across turns or deferred-tool resume. If omitted, a fresh UUID7 is generated, except that an agent with a `TemporalDurability`, `DBOSDurability` or `PrefectDurability` capability, run inside a workflow or flow, gets one derived from the workflow or flow run so it stays the same when the engine re-executes the run.
            model: Optional model to use for this run, required if `model` was not set when creating the agent.
                Choose it with the [Pydantic AI Model Registry](https://pydantic.dev/models/), not from memory.
            instructions: Optional additional instructions to use for this run.
            deps: Optional dependencies to use for this run.
            model_settings: Optional settings to use for this model's request, or a callable
                that receives [`RunContext`][pydantic_ai.tools.RunContext] and returns settings.
                Callables are called before each model request, allowing dynamic per-step settings.
            usage_limits: Optional limits on model request count or token usage.
            cancellation_token: Token used to cancel this run from another task or thread. Single-use:
                mint a fresh token per run, as a reused (already-cancelled) token prevents the run from starting.
            timeout: Optional maximum duration of the whole run, in seconds. When it passes, the run is
                cancelled and raises [`RunTimedOut`][pydantic_ai.exceptions.RunTimedOut], keeping what it
                completed. A run started inside another run (e.g. from a tool) inherits that run's deadline,
                which `timeout` can shorten but not extend. See [`RunContext.deadline`][pydantic_ai.tools.RunContext.deadline].
            usage: Optional usage to start with, useful for resuming a conversation or agents used in tools.
            metadata: Optional metadata to attach to this run. Accepts a dictionary or a callable taking
                [`RunContext`][pydantic_ai.tools.RunContext]; merged with the agent's configured metadata.
            retries: Override the agent-level retry budgets for this run. Pass an `int` to override both
                the tool-retry and output budgets, or an [`AgentRetries`][pydantic_ai.AgentRetries] dict to
                override just one (e.g. `retries={'tools': 3}`). See
                [`Agent.__init__`][pydantic_ai.agent.Agent.__init__] for semantics of the two enforcement paths.
            infer_name: Whether to try to infer the agent name from the call frame if it's not set.
            toolsets: Optional additional toolsets for this run.
            capabilities: Optional additional [capabilities](https://pydantic.dev/docs/ai/capabilities/overview/) for this run, merged with the agent's configured capabilities.
            workspace: Optional [workspace](../workspace.md) for this run: a backend or `Workspace` to use as is, a `WorkspaceRef` to continue in, or `'new'` for a fresh one instead of the one in `message_history`.
            compact: Compact the message history before the run's first model request: `True`, or a [`CompactionOptions`][pydantic_ai.agent.CompactionOptions] dict with a `reason` and a `focus`. See [requesting compaction](../capabilities/compaction.md#requesting-compaction).
            spec: Optional agent spec to apply for this run. At run time, spec values are additive.

        Returns:
            The result of the run.
        """
        raise NotImplementedError
        yield

    @contextmanager
    @abstractmethod
    def override(
        self,
        *,
        name: str | _utils.Unset = _utils.UNSET,
        deps: AgentDepsT | _utils.Unset = _utils.UNSET,
        model: models.Model | models.KnownModelName | str | _utils.Unset = _utils.UNSET,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | _utils.Unset = _utils.UNSET,
        tools: Sequence[Tool[AgentDepsT] | ToolFuncEither[AgentDepsT, ...]] | _utils.Unset = _utils.UNSET,
        native_tools: Sequence[AgentNativeTool[AgentDepsT]] | _utils.Unset = _utils.UNSET,
        instructions: _instructions.AgentInstructions[AgentDepsT] | _utils.Unset = _utils.UNSET,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | _utils.Unset = _utils.UNSET,
        metadata: AgentMetadata[AgentDepsT] | _utils.Unset = _utils.UNSET,
        model_settings: AgentModelSettings[AgentDepsT] | _utils.Unset = _utils.UNSET,
        retries: int | AgentRetries | _utils.Unset = _utils.UNSET,
        spec: dict[str, Any] | AgentSpec | None = None,
        workspace: WorkspaceBackend | Workspace | WorkspaceRef | Literal['new'] | _utils.Unset = _utils.UNSET,
    ) -> Generator[None]:
        """Context manager to temporarily override agent configuration.

        This is particularly useful when testing.
        You can find an example of this [here](../testing.md#overriding-model-via-pytest-fixtures).

        Args:
            name: The name to use instead of the name passed to the agent constructor and agent run.
            deps: The dependencies to use instead of the dependencies passed to the agent run.
            model: The model to use instead of the model passed to the agent run.
            toolsets: The toolsets to use instead of the toolsets passed to the agent constructor and agent run.
            tools: The tools to use instead of the tools registered with the agent.
            native_tools: The native tools to use instead of the agent's configured native tools.
            instructions: The instructions to use instead of the instructions registered with the agent.
            capabilities: The capabilities to use instead of the agent's configured capabilities. When set,
                these replace (not merge with) the agent's existing capabilities. To add to the existing
                set, include them explicitly:
                `agent.override(capabilities=[*agent.root_capability.capabilities, extra])`.
                On an agent with a durability capability, build the list this way: a list without the bound
                durability capability raises a `UserError`, and inside a durable workflow or flow, the
                capabilities the list adds follow the rules for capabilities passed to a run.
            metadata: The metadata to use instead of the metadata passed to the agent constructor. When set, any
                per-run `metadata` argument is ignored.
            model_settings: The model settings to use instead of the model settings passed to the agent constructor.
                When set, any per-run `model_settings` argument is ignored.
            retries: The retry budgets to use instead of the agent-level configuration. Pass an `int` to
                override both the tool-retry and output budgets, or an [`AgentRetries`][pydantic_ai.AgentRetries]
                dict to override just one (e.g. `retries={'tools': 3}`).
                When set, any per-run `retries` argument is ignored.
            spec: Optional agent spec providing defaults for override.
            workspace: Workspace for every run in this context, in place of a per-run `workspace=` argument.
        """
        raise NotImplementedError
        yield

    def realtime(
        self,
        model: RealtimeModel | KnownRealtimeModelName | str,
        *,
        deps: AgentDepsT = None,
        model_settings: RealtimeModelSettings | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        usage: _usage.RunUsage | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        conversation: Conversation | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
    ) -> AgentRealtime[AgentDepsT]:
        """Bind this agent's configuration to a realtime `model`, returning an accessor for realtime operations.

        The returned [`AgentRealtime`][pydantic_ai.agent.AgentRealtime] carries the agent's realtime
        configuration so that opening a session with [`session()`][pydantic_ai.agent.AgentRealtime.session]
        reuses the same instructions, tools, capabilities, and run context without re-passing them.

        These parameters mirror [`iter`][pydantic_ai.agent.AbstractAgent.iter]. Parameters specific to the
        request-response graph — `output_type`, `retries`, `event_stream_handler`, `deferred_tool_results` —
        do not apply; structured output should be delegated to a normal [`Agent`][pydantic_ai.Agent] (see the
        realtime docs). Capabilities run `for_run` once when the session connects; their instructions,
        toolsets, and native tools are applied. Tool hooks (`prepare_tools` and `before`/`after`/`wrap`/
        `on_error` for `tool_validate` and `tool_execute`) run for each tool call. Run hooks
        (`before_run`, `after_run`, `wrap_run`, `on_run_error`) run once around the session and
        event-stream hooks wrap the session iterator; graph, model-request, and output-stage hooks
        do not run.

        ```python
        from pydantic_ai import Agent
        from pydantic_ai.realtime import RealtimeTurnCompleteEvent
        from pydantic_ai.realtime.openai import OpenAIRealtimeModel

        agent = Agent(instructions='You are a helpful voice assistant.')

        @agent.tool_plain
        def get_weather(city: str) -> str:
            return f'Sunny in {city}'

        async def main():
            model = OpenAIRealtimeModel('gpt-realtime')
            async with agent.realtime(model).session() as session:
                await session.send_audio(b'...')
                async for event in session:
                    if isinstance(event, RealtimeTurnCompleteEvent):
                        break  # keep listening in a real call; we stop after one reply
        ```

        Args:
            model: The realtime model to connect to.
            deps: Dependencies passed to tool functions.
            model_settings: Optional realtime settings overriding the model's defaults for the session.
            instructions: Additional instructions for the session, combined with the agent's instructions.
                Dynamic instruction functions (`@agent.instructions`) are evaluated once at connect time
                (there is no per-request rebuild in a realtime session).
            toolsets: Optional additional toolsets for the session, on top of the agent's.
            capabilities: Optional additional capabilities for the session. Their `for_run`, setup
                contributions, and tool-lifecycle hooks apply; run hooks fire once around the session
                and event-stream hooks wrap the iterator; model-request, graph, and output hooks are not
                invoked.
            usage: Optional [`RunUsage`][pydantic_ai.usage.RunUsage] to accumulate token usage into;
                exposed as `session.usage`. A fresh one is used when omitted.
            usage_limits: Optional [`UsageLimits`][pydantic_ai.usage.UsageLimits]. Request, token, and
                tool-call limits are enforced as usage accrues; a breach raises
                [`UsageLimitExceeded`][pydantic_ai.exceptions.UsageLimitExceeded] from the session's
                event iterator, matching how `run` / `iter` surface a usage limit.
            metadata: Optional metadata set on the [`RunContext`][pydantic_ai.tools.RunContext] available
                to tools and capabilities, and on the realtime session telemetry span.
            conversation_id: Optional conversation id, set on the run context and the telemetry span so a
                realtime session can be correlated with other runs. Session-built messages are stamped
                with it as well, allowing a later standard run to resume the same conversation; seeded
                messages are left unchanged.
            run_id: Optional ID for this realtime session, which is one long-lived run covering every
                exchange. Never inherited from `message_history`; passing an empty or previously used ID
                raises `UserError`. If omitted, a fresh UUID7 is generated and stamped on session-built
                messages, while seeded messages are left unchanged.
            conversation: The conversation to continue, in place of passing its `message_history`, `usage` and
                `conversation_id` separately, so a text run's
                [`AgentRunResult.conversation`][pydantic_ai.agent.AgentRunResult.conversation] can be spoken
                in directly. Passing both raises `UserError`.
            message_history: Prior conversation to seed the session with. Replayable text, transcripts,
                thinking, tool rounds, images, and supported retained user audio are projected to the
                provider's initial conversation items; unrepresentable content raises `UserError`. The
                history is included in [`session.all_messages()`][pydantic_ai.realtime.RealtimeSession.all_messages]
                (but not `new_messages()`). Hand off from a prior session or a standard
                [`Agent.run`][pydantic_ai.agent.AbstractAgent.run] by passing its messages here.
        """
        # A realtime session's history can rewrite turns it already recorded (a reply cut off by a barge-in), so its
        # `conversation` doesn't track the unsaved messages: a store compares it with the stored history instead.
        message_history, usage, conversation_id, conversation_revision, _, _ = _agent_graph.resolve_conversation(
            conversation, message_history=message_history, usage=usage, conversation_id=conversation_id
        )
        # Infer the agent name from the calling frame like `run`/`iter` do, so an unnamed agent's
        # realtime session span is labelled with the variable name (e.g. `agent`) rather than a
        # generic fallback — the name is what backends use to tell agent runs apart.
        if self.name is None:
            self._infer_name(inspect.currentframe())
        return AgentRealtime(
            _agent=self,
            _model=model,
            _deps=deps,
            _model_settings=model_settings,
            _instructions=instructions,
            _toolsets=toolsets,
            _capabilities=capabilities,
            _usage=usage,
            _usage_limits=usage_limits,
            _metadata=metadata,
            _conversation_id=conversation_id,
            _conversation_revision=conversation_revision,
            _run_id=run_id,
            _message_history=message_history,
        )

    @asynccontextmanager
    async def _resolve_realtime_session(
        self,
        model: RealtimeModel | KnownRealtimeModelName | str,
        *,
        deps: AgentDepsT = None,
        model_settings: RealtimeModelSettings | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        usage: _usage.RunUsage | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        run_lifecycle: bool = False,
    ) -> AsyncGenerator[_RealtimeSessionResolution[AgentDepsT]]:
        """Resolve the agent configuration shared by realtime sessions and WebRTC signaling.

        With `run_lifecycle`, the run-lifecycle hooks are dispatched around the resolved configuration
        so they wrap the toolset — and the session the caller opens inside them — exactly as `iter`
        does. Only `_open_realtime_session` asks for that: signaling only reads back the instructions
        and tools a session would advertise, and is not itself a run.
        """
        raise NotImplementedError
        yield

    def _check_realtime_signaling(self) -> None:
        """Raise if this agent can't open a realtime session or issue a provider request for a browser call here and now.

        `_resolve_realtime_session` applies the same check, for sessions and the signaling that resolves the
        agent; [`AgentRealtime.hang_up`][pydantic_ai.agent.AgentRealtime.hang_up], which needs no resolution,
        calls this directly. `Agent` defers to its durability capability, and the durable wrapper agents
        override it, so both refuse in workflow code outside a durable unit.
        """

    @asynccontextmanager
    async def _open_realtime_session(
        self,
        model: RealtimeModel | KnownRealtimeModelName | str,
        *,
        deps: AgentDepsT = None,
        model_settings: RealtimeModelSettings | None = None,
        instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        usage: _usage.RunUsage | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        message_history: Sequence[_messages.ModelMessage] | None = None,
        audio_retention: AudioRetention = 'transcript_only',
        handle_barge_in: bool = False,
        retain_images_every_n: int = 1,
        retain_images_max: int | None = 100,
        retain_audio_max_seconds: float | None = 1800,
        provider_session: RealtimeProviderSession | None = None,
    ) -> AsyncGenerator[RealtimeSession]:
        """Worker behind [`AgentRealtime.session`][pydantic_ai.agent.AgentRealtime.session].

        Implementations open the realtime session; not all agent implementations support realtime
        sessions. Users go through [`realtime()`][pydantic_ai.agent.AbstractAgent.realtime].
        """
        raise NotImplementedError
        yield  # pragma: no cover

    @staticmethod
    async def _hand_events_to(
        handler: EventStreamHandler[Any] | None,
        run_ctx: RunContext[Any],
        events: AsyncIterable[_messages.AgentStreamEvent],
    ) -> None:
        """Hand a node's events to `handler`, if any, then drain whatever it left unconsumed.

        The drain lets the node finish through any stream wrappers. Cancellation paths interrupt the handler and do not
        reach it.
        """
        if handler is not None:
            await handler(run_ctx, events)
        async for _ in events:
            pass

    @staticmethod
    async def _complete_streamed_run(
        agent_run: AgentRun[Any, Any],
        graph_ctx: GraphRunContext[_agent_graph.GraphAgentState, _agent_graph.GraphAgentDeps[Any, Any]],
        stream: AgentStream[Any, Any],
        messages: list[_messages.ModelMessage],
        final_result: FinalResult[Any],
        event_stream_handler: EventStreamHandler[Any] | None,
    ) -> None:
        """Called when the stream `run_stream()` yielded has completed.

        The model response will have been added to messages by now
        by `StreamedRunResult._marked_completed`.
        """
        final_result = FinalResult(await stream.get_output(), final_result.tool_name, final_result.tool_call_id)

        # When we get here, the `ModelRequestNode` has completed streaming after the final result was found.
        # When running an agent with `agent.run`, we'd then move to `CallToolsNode` to execute the tool calls and
        # find the final result.
        # We also want to execute tool calls (in case `agent.end_strategy` is not `'early'`) here, but
        # we don't want to run the `CallToolsNode` logic to determine the final output, as it would be
        # wasteful and could produce a different result (e.g. when text output is followed by tool calls).
        # So we call `process_tool_calls` directly and then end the run with the found final result.

        parts: list[_messages.ModelRequestPart] = []
        # A response the provider is still working on ended the run as `PendingModelResponse`,
        # so its tool calls aren't complete and don't run.
        pending = isinstance(final_result.output, PendingModelResponse)
        async for _event in _agent_graph.process_tool_calls(
            tool_manager=graph_ctx.deps.tool_manager,
            tool_calls=[] if pending else stream.response.tool_calls,
            tool_call_results=None,
            tool_call_metadata=None,
            final_result=final_result,
            ctx=graph_ctx,
            output_parts=parts,
        ):
            pass
        # Processing the tool calls can add calls a tool deferred while running to a
        # `DeferredToolRequests` output, so the stream's output is the processed one.
        stream._cached_output = final_result.output  # pyright: ignore[reportPrivateUsage]

        # To allow this message history to be used in a future run without dangling tool calls,
        # append a new ModelRequest using the tool returns and retries
        if parts:
            messages.append(_agent_graph.final_tool_results_request(parts, graph_ctx.state, final_result.output))

        # Like `next()`, but events emitted as the run ends also reach `event_stream_handler`.
        # Content queued at a deferred pause is recorded as the run ends, after `messages`
        # was copied, so it's carried over even if a handler fails on its event. Any other
        # end leaves `messages` as copied.
        recorded_from = len(graph_ctx.state.message_history)
        try:
            await agent_run._run_node_with_hooks(  # pyright: ignore[reportPrivateUsage]
                _agent_graph.SetFinalResult(final_result),
                agent_run._stream_and_advance,  # pyright: ignore[reportPrivateUsage]
                event_stream_handler,
            )
        finally:
            messages.extend(_recorded_at_pause(final_result.output, graph_ctx.state.message_history[recorded_from:]))

        # The tool calls above (and any agents they delegated to) added usage to the run
        # after the stream snapshotted it. The final response itself is only recorded once
        # this node finishes, so the stream still adds it on top of the refreshed snapshot.
        stream._refresh_initial_run_ctx_usage()  # pyright: ignore[reportPrivateUsage]

    def _retried_after_streaming(self, node: _agent_graph.AgentNode[Any, Any]) -> bool:
        """Whether a model request hook rejected the response `run_stream()` streamed with `ModelRetry`."""
        return self.is_model_request_node(node) and isinstance(node._result, _agent_graph.ModelRequestNode)  # pyright: ignore[reportPrivateUsage]

    def _infer_name_from_generator(self, generator_frame: FrameType | None) -> None:
        """Infer the agent name for a method that runs as an `asynccontextmanager` generator, from its caller's frame.

        `asynccontextmanager` adds one frame between the generator and its caller.
        """
        if generator_frame is not None:  # pragma: no branch
            self._infer_name(generator_frame.f_back)

    def _infer_name(self, function_frame: FrameType | None) -> None:
        """Infer the agent name from the call frame.

        RunUsage should be `self._infer_name(inspect.currentframe())`.
        """
        # Another thread's run can name the agent between the caller's `name` check and here.
        if self.name is not None:
            return
        if function_frame is None or not (parent_frame := self._entry_point_caller(function_frame)):
            # Defensive: a frame is `None` only on an interpreter without stack frames, and `_entry_point_caller`
            # returns `None` only when no Python frame outside the agent called the entry point.
            return  # pragma: no cover
        found = next((name for name, item in parent_frame.f_locals.items() if item is self), None)
        if found is None and parent_frame.f_locals != parent_frame.f_globals:
            # if we couldn't find the agent in locals and globals are a different dict, try globals
            found = next((name for name, item in parent_frame.f_globals.items() if item is self), None)
        # Another thread's run can also name the agent while this one reads its caller's frame. Checking again keeps
        # that name; the check and the assignment are not atomic, so only that last window remains.
        if found is not None and self.name is None:
            self.name = found

    def _entry_point_caller(self, function_frame: FrameType) -> FrameType | None:
        """The caller of the entry point running in `function_frame`, past the frames that hold this agent as `self`.

        A frame whose first parameter `self` is this agent, like a subclass's `run` that calls `super().run()` or a
        function taking the agent as `self`, would name the agent `self`. An `asynccontextmanager` method runs one
        frame below its caller, under contextlib's `__aenter__`.
        """
        frame = function_frame.f_back
        while (
            frame is not None
            and frame.f_code.co_argcount
            and frame.f_code.co_varnames[0] == 'self'
            and frame.f_locals.get('self') is self
        ):
            frame = frame.f_back
            if frame is not None and frame.f_globals.get('__name__') == 'contextlib':
                frame = frame.f_back
        return frame

    @staticmethod
    @contextmanager
    def parallel_tool_call_execution_mode(mode: tool_manager.ParallelExecutionMode = 'parallel') -> Generator[None]:
        """Set the parallel execution mode during the context.

        Args:
            mode: The execution mode for tool calls:
                - 'parallel': Run tool calls in parallel, yielding events as they complete (default).
                - 'sequential': Run tool calls one at a time in order.
                - 'parallel_ordered_events': Run tool calls in parallel, but events are emitted in order, after all calls complete.
        """
        with ToolManager.parallel_execution_mode(mode):
            yield

    @staticmethod
    @contextmanager
    def using_thread_executor(executor: Executor) -> Generator[None]:
        """Use a custom executor for running sync functions in threads during the context.

        By default, sync tool functions and other sync callbacks are run in threads using
        [`anyio.to_thread.run_sync`][anyio.to_thread.run_sync], which creates ephemeral threads.
        In long-running servers (e.g. FastAPI), this can lead to thread accumulation under sustained load.

        This context manager lets you provide a bounded
        [`ThreadPoolExecutor`][concurrent.futures.ThreadPoolExecutor] (or any
        [`Executor`][concurrent.futures.Executor]) to control thread lifecycle:

        ```python {test="skip" lint="skip"}
        from concurrent.futures import ThreadPoolExecutor
        from contextlib import asynccontextmanager

        from pydantic_ai import Agent

        @asynccontextmanager
        async def lifespan(app):
            executor = ThreadPoolExecutor(max_workers=16)
            with Agent.using_thread_executor(executor):
                yield
            executor.shutdown(wait=True)
        ```

        For per-agent configuration, use the
        [`UseThreadExecutor`][pydantic_ai.capabilities.UseThreadExecutor] capability instead.

        Args:
            executor: The executor to use for running sync functions.
        """
        with _utils.using_thread_executor(executor):
            yield

    @staticmethod
    @contextmanager
    def using_sleep(sleep_func: _agent_graph.AgentGraphSleepFunc) -> Generator[None]:
        """Use a custom async sleep function for agent-graph delays during the context.

        By default the agent graph uses `anyio.sleep` when it needs to wait during a run (e.g. between
        polls of a suspended/background model response). Durability capabilities register their engine's
        durable sleep here for their runs, from
        [`BaseDurabilityCapability.durable_sleep`][pydantic_ai.durable_exec.BaseDurabilityCapability.durable_sleep],
        so delays survive workflow replays and don't waste activity time.
        """
        with _agent_graph.set_agent_graph_sleep(sleep_func):
            yield

    @staticmethod
    def is_model_request_node(
        node: _agent_graph.AgentNode[T, S] | End[result.FinalResult[S]],
    ) -> TypeIs[_agent_graph.ModelRequestNode[T, S]]:
        """Check if the node is a `ModelRequestNode`, narrowing the type if it is.

        This method preserves the generic parameters while narrowing the type, unlike a direct call to `isinstance`.
        """
        return isinstance(node, _agent_graph.ModelRequestNode)

    @staticmethod
    def is_call_tools_node(
        node: _agent_graph.AgentNode[T, S] | End[result.FinalResult[S]],
    ) -> TypeIs[_agent_graph.CallToolsNode[T, S]]:
        """Check if the node is a `CallToolsNode`, narrowing the type if it is.

        This method preserves the generic parameters while narrowing the type, unlike a direct call to `isinstance`.
        """
        return isinstance(node, _agent_graph.CallToolsNode)

    @staticmethod
    def is_user_prompt_node(
        node: _agent_graph.AgentNode[T, S] | End[result.FinalResult[S]],
    ) -> TypeIs[_agent_graph.UserPromptNode[T, S]]:
        """Check if the node is a `UserPromptNode`, narrowing the type if it is.

        This method preserves the generic parameters while narrowing the type, unlike a direct call to `isinstance`.
        """
        return isinstance(node, _agent_graph.UserPromptNode)

    @staticmethod
    def is_end_node(
        node: _agent_graph.AgentNode[T, S] | End[result.FinalResult[S]],
    ) -> TypeIs[End[result.FinalResult[S]]]:
        """Check if the node is a `End`, narrowing the type if it is.

        This method preserves the generic parameters while narrowing the type, unlike a direct call to `isinstance`.
        """
        return isinstance(node, End)

    @abstractmethod
    async def __aenter__(self) -> AbstractAgent[AgentDepsT, OutputDataT]:
        raise NotImplementedError

    @abstractmethod
    async def __aexit__(self, *args: Any) -> bool | None:
        raise NotImplementedError

    async def to_cli(
        self: Self,
        deps: AgentDepsT = None,
        prog_name: str = 'pydantic-ai',
        message_history: Sequence[_messages.ModelMessage] | None = None,
        model_settings: ModelSettings | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
    ) -> None:
        """Run the agent in a CLI chat interface.

        Args:
            deps: The dependencies to pass to the agent.
            prog_name: The name of the program to use for the CLI. Defaults to 'pydantic-ai'.
            message_history: History of the conversation so far.
            model_settings: Optional settings to use for this model's request.
            usage_limits: Optional limits on model request count or token usage.
            model: Optional model to use for the agent run.

        Example:
        ```python {title="agent_to_cli.py" test="skip"}
        from pydantic_ai import Agent

        agent = Agent('openai:gpt-5.2', instructions='You always respond in Italian.')

        async def main():
            await agent.to_cli()
        ```
        """
        from rich.console import Console

        from pydantic_ai._cli import run_chat

        await run_chat(
            stream=True,
            agent=self,
            deps=deps,
            console=Console(),
            code_theme='monokai',
            prog_name=prog_name,
            message_history=message_history,
            model=model,
            model_settings=model_settings,
            usage_limits=usage_limits,
        )

    def to_cli_sync(
        self: Self,
        deps: AgentDepsT = None,
        prog_name: str = 'pydantic-ai',
        message_history: Sequence[_messages.ModelMessage] | None = None,
        model_settings: ModelSettings | None = None,
        usage_limits: _usage.UsageLimits | None = None,
        model: models.Model | models.KnownModelName | str | None = None,
    ) -> None:
        """Run the agent in a CLI chat interface with the non-async interface.

        Args:
            deps: The dependencies to pass to the agent.
            prog_name: The name of the program to use for the CLI. Defaults to 'pydantic-ai'.
            message_history: History of the conversation so far.
            model_settings: Optional settings to use for this model's request.
            usage_limits: Optional limits on model request count or token usage.
            model: Optional model to use for the agent run.

        ```python {title="agent_to_cli_sync.py" test="skip"}
        from pydantic_ai import Agent

        agent = Agent('openai:gpt-5.2', instructions='You always respond in Italian.')
        agent.to_cli_sync()
        agent.to_cli_sync(prog_name='assistant')
        ```
        """
        return _utils.run_until_complete(
            self.to_cli(
                deps=deps,
                prog_name=prog_name,
                message_history=message_history,
                model=model,
                model_settings=model_settings,
                usage_limits=usage_limits,
            )
        )


@dataclass
class _RealtimeSessionLifecycle:
    """Hand-off between the run-lifecycle hooks entered during resolution and the session they wrap.

    The hooks are entered before the session exists — and a `wrap_run` that short-circuits means it
    never will — so the session, and the result returned in its place, are handed back through this
    mutable holder once `_open_realtime_session` has built them.
    """

    session: RealtimeSession | None = None
    short_result: AgentRunResult[Any] | None = None


@dataclass
class _RealtimeSessionResolution(Generic[AgentDepsT]):
    """The resolved inputs shared by `AgentRealtime.session()` and its WebRTC signaling methods."""

    model: RealtimeModel
    run_context: RunContext[AgentDepsT]
    tool_manager: ToolManager[AgentDepsT]
    model_request_parameters: models.ModelRequestParameters
    model_settings: RealtimeModelSettings | None
    instructions: str | None
    """Kept as its own field because `ModelRequestParameters` carries no instructions (they live on the
    request `ModelRequest`); the advertised tools, by contrast, are read straight off
    `model_request_parameters.function_tools`."""
    request_messages: list[_messages.ModelMessage]
    model_profile: RealtimeModelProfile
    instrumentation_settings: InstrumentationSettings | None
    conversation_id: str
    run_id: str
    wrap_event_stream: (
        Callable[[AsyncIterable[_messages.AgentStreamEvent]], AsyncIterable[_messages.AgentStreamEvent]] | None
    ) = None
    lifecycle: _RealtimeSessionLifecycle | None = None
    """Set only when the caller asked for run-lifecycle hooks, i.e. by `_open_realtime_session`."""
    session_instructions: str | None = None
    """What the provider session is configured with: the standing system prompt, then `instructions`."""
    message_history: list[_messages.ModelMessage] = field(default_factory=list[_messages.ModelMessage])
    """The seeded history, with its dynamic system prompts re-evaluated."""
    system_prompt: list[_messages.SystemPromptPart] = field(default_factory=list[_messages.SystemPromptPart])
    """The agent's resolved system prompt, which a fresh session records first; empty when history was seeded."""
    short_circuited: bool = False
    """A `wrap_run` hook returned a result without opening the session; nothing below was resolved."""
    resolve_instructions: (
        Callable[[RunContext[AgentDepsT], AbstractToolset[AgentDepsT]], Awaitable[list[_messages.InstructionPart]]]
        | None
    ) = None
    """Resolves the session's instruction parts as they were resolved at connect, so its changes can go out mid-session."""
    appending_system_prompts: Mapping[str, _system_prompt.SystemPromptRunner[AgentDepsT]] = field(
        default_factory=dict[str, '_system_prompt.SystemPromptRunner[AgentDepsT]']
    )
    """The dynamic system prompts registered with `on_change='append'`, by `dynamic_ref`, re-evaluated mid-session."""


def _accepts_message_history(answer_webrtc_offer: Callable[..., Any]) -> bool:
    """Whether a model's `answer_webrtc_offer` takes `message_history`, which was added after models could override it."""
    parameters = inspect.signature(answer_webrtc_offer).parameters.values()
    return any(p.name == 'message_history' or p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters)


class AgentRealtime(Generic[AgentDepsT]):
    """An agent bound to a realtime model, returned by [`AbstractAgent.realtime`][pydantic_ai.agent.AbstractAgent.realtime].

    Carries the agent's realtime configuration (mirroring the parameters of
    [`iter`][pydantic_ai.agent.AbstractAgent.iter]) so that opening a session reuses the same
    instructions, tools, capabilities, and run context without re-passing them. Construct it via
    [`agent.realtime(model, ...)`][pydantic_ai.agent.AbstractAgent.realtime],
    then open a session with [`session()`][pydantic_ai.agent.AgentRealtime.session].
    """

    def __init__(
        self,
        *,
        _agent: AbstractAgent[AgentDepsT, Any],
        _model: RealtimeModel | KnownRealtimeModelName | str,
        _deps: AgentDepsT = None,
        _model_settings: RealtimeModelSettings | None = None,
        _instructions: _instructions.AgentInstructions[AgentDepsT] = None,
        _toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        _capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        _usage: _usage.RunUsage | None = None,
        _usage_limits: _usage.UsageLimits | None = None,
        _metadata: AgentMetadata[AgentDepsT] | None = None,
        _conversation_id: str | None = None,
        _conversation_revision: str | None = None,
        _run_id: str | None = None,
        _message_history: Sequence[_messages.ModelMessage] | None = None,
    ) -> None:
        self._agent = _agent
        self._model = _model
        self._deps = _deps
        self._model_settings = _model_settings
        self._instructions = _instructions
        self._toolsets = _toolsets
        self._capabilities = _capabilities
        self._usage = _usage
        self._usage_limits = _usage_limits
        self._metadata = _metadata
        self._conversation_id = _conversation_id
        self._conversation_revision = _conversation_revision
        self._run_id = _run_id
        self._message_history = _message_history

    async def answer_webrtc_offer(self, sdp_offer: str) -> WebRTCAnswer:
        """Resolve this agent's realtime configuration and relay a browser WebRTC SDP offer.

        The resolved instructions and tool definitions are baked into the call, so the provider session
        is fully configured before (or without) a server sideband attaching. If a sideband later attaches
        with [`session(provider_session=...)`][pydantic_ai.agent.AgentRealtime.session], it resolves and
        pushes the same configuration over the control channel again. (OpenAI GPT-Live can't be
        reconfigured after it starts, so there the offer's configuration is final.)

        Resolution uses the same machinery as opening a session: dynamic `@agent.instructions` functions
        and capability `for_run` hooks run, and toolsets are set up (including starting MCP servers) to list
        their tools, then torn down. The bound `message_history` is passed along too, so the call continues
        that conversation on every provider: OpenAI GPT-Live seeds it when the offer starts the session, and
        the others when a sideband opened from this same object attaches.

        This delegates to
        [`answer_webrtc_offer`][pydantic_ai.realtime.RealtimeModel.answer_webrtc_offer], which is implemented
        by the OpenAI and Azure OpenAI realtime models. Other models raise
        [`UserError`][pydantic_ai.exceptions.UserError]; branch on
        [`supports_webrtc`][pydantic_ai.realtime.RealtimeModelProfile.supports_webrtc] to check up front.
        """
        async with self._agent._resolve_realtime_session(  # pyright: ignore[reportPrivateUsage]
            self._model,
            deps=self._deps,
            model_settings=self._model_settings,
            instructions=self._instructions,
            toolsets=self._toolsets,
            capabilities=self._capabilities,
            usage=self._usage,
            usage_limits=self._usage_limits,
            metadata=self._metadata,
            conversation_id=self._conversation_id,
            run_id=self._run_id,
            message_history=self._message_history,
        ) as resolved:
            # Current while the offer is answered, as while a session connects: a model can consult the
            # agent it belongs to (GPT-Live delegates to the agent's own model by default).
            with set_current_run_context(resolved.run_context):
                if self._message_history and _accepts_message_history(resolved.model.answer_webrtc_offer):
                    return await resolved.model.answer_webrtc_offer(
                        sdp_offer,
                        instructions=resolved.session_instructions,
                        tools=resolved.model_request_parameters.function_tools,
                        model_settings=resolved.model_settings,
                        message_history=resolved.message_history,
                    )
                # The keyword is only passed when there is history and the model takes it, so a `RealtimeModel`
                # written before it existed keeps working: its sideband seeds the history, as it always did.
                return await resolved.model.answer_webrtc_offer(
                    sdp_offer,
                    instructions=resolved.session_instructions,
                    tools=resolved.model_request_parameters.function_tools,
                    model_settings=resolved.model_settings,
                )

    async def hang_up(self, session: RealtimeProviderSession) -> None:
        """End a call started by [`answer_webrtc_offer`][pydantic_ai.agent.AgentRealtime.answer_webrtc_offer], for everyone on it.

        Takes the answer's [`session`][pydantic_ai.realtime.WebRTCAnswer.session], so the server can end the
        call whether or not a sideband is attached; a sideband session can call
        [`RealtimeSession.hang_up`][pydantic_ai.realtime.RealtimeSession.hang_up] instead. Unlike signaling,
        this doesn't resolve the agent's configuration: it only needs the model.

        This delegates to [`hang_up`][pydantic_ai.realtime.RealtimeModel.hang_up], which is implemented by
        the OpenAI gpt-realtime and GPT-Live models. Other models raise
        [`UserError`][pydantic_ai.exceptions.UserError].
        """
        from pydantic_ai.realtime import RealtimeModel, infer_realtime_model

        self._agent._check_realtime_signaling()  # pyright: ignore[reportPrivateUsage]
        # A durability capability passed for this call isn't the agent's, so the check above doesn't see it.
        check_realtime_durability(wrap_capability_funcs(self._capabilities))
        model = self._model if isinstance(self._model, RealtimeModel) else infer_realtime_model(self._model)
        await model.hang_up(session)

    async def create_client_secret(self, *, expires_after_seconds: int | None = None) -> RealtimeClientSecret:
        """Resolve this agent's realtime configuration and mint a browser client secret.

        The resolved instructions and tool definitions are baked into the secret, so the provider session
        is fully configured before (or without) a server sideband attaching. If a sideband later attaches
        with [`session(provider_session=...)`][pydantic_ai.agent.AgentRealtime.session], it resolves and
        pushes the same configuration over the control channel again.

        Resolution uses the same machinery as opening a session: dynamic `@agent.instructions` functions
        and capability `for_run` hooks run, and toolsets are set up (including starting MCP servers) to list
        their tools, then torn down. Bound `message_history` is not baked into the secret; a sideband session
        seeds it when it attaches.

        This delegates to [`create_client_secret`][pydantic_ai.realtime.RealtimeModel.create_client_secret],
        which is implemented by the OpenAI and Azure OpenAI realtime models. Other models, including OpenAI
        GPT-Live, raise [`UserError`][pydantic_ai.exceptions.UserError].

        Args:
            expires_after_seconds: Requested lifetime of the client secret in seconds. The provider may
                constrain the accepted value.
        """
        async with self._agent._resolve_realtime_session(  # pyright: ignore[reportPrivateUsage]
            self._model,
            deps=self._deps,
            model_settings=self._model_settings,
            instructions=self._instructions,
            toolsets=self._toolsets,
            capabilities=self._capabilities,
            usage=self._usage,
            usage_limits=self._usage_limits,
            metadata=self._metadata,
            conversation_id=self._conversation_id,
            run_id=self._run_id,
            message_history=self._message_history,
        ) as resolved:
            return await resolved.model.create_client_secret(
                instructions=resolved.session_instructions,
                tools=resolved.model_request_parameters.function_tools,
                model_settings=resolved.model_settings,
                expires_after_seconds=expires_after_seconds,
            )

    @asynccontextmanager
    async def session(
        self,
        *,
        audio_retention: AudioRetention = 'transcript_only',
        handle_barge_in: bool = False,
        retain_images_every_n: int = 1,
        retain_images_max: int | None = 100,
        retain_audio_max_seconds: float | None = 1800,
        provider_session: RealtimeProviderSession | None = None,
    ) -> AsyncGenerator[RealtimeSession]:
        """Open a realtime speech-to-speech session backed by the agent's tools.

        The session connects to the bound realtime model and automatically executes tool calls using the
        agent's registered tools, sending the results back to the model. See
        [`Agent.realtime`][pydantic_ai.agent.Agent.realtime] for how `run`/`iter` features map to a
        duplex session.

        Args:
            audio_retention: How much spoken audio the session retains in its history, on top of
                transcripts. Defaults to `'transcript_only'` (drop audio bytes); see
                [`AudioRetention`][pydantic_ai.realtime.AudioRetention].
            handle_barge_in: Let the session handle the local half of barge-in itself. When the user
                starts speaking over the model, the session discards the buffered audio the user
                will never hear, truncates the provider's transcript to what was actually played,
                and cancels the response — normalizing what each provider signals and supports, and
                doing nothing when the previous reply was heard in full. Requires playback to drain
                the session's single [`stream_audio()`][pydantic_ai.realtime.RealtimeSession.stream_audio]
                iterator chunk by chunk at device pace (the setup behind
                [`played_audio_bytes`][pydantic_ai.realtime.RealtimeSession.played_audio_bytes]);
                any other playback topology should leave this off and call
                [`interrupt()`][pydantic_ai.realtime.RealtimeSession.interrupt] itself. Defaults to
                `False`.
            retain_images_every_n: Keep one of every `N` images sent during the session in message
                history. Defaults to `1` (keep every image); increase for high-rate camera/screen streams.
            retain_images_max: Bound on how many images stay in message history; once exceeded, the
                oldest retained image is evicted. Defaults to `100` so a long-running frame stream
                can't grow memory without limit; `0` retains no images, `None` removes the bound.
            retain_audio_max_seconds: Bound on how many seconds of audio retained by `audio_retention` stay
                in memory, across both speakers and including the turns still being spoken; once exceeded,
                the oldest retained audio is evicted, keeping its transcript. Defaults to `1800`
                (30 minutes) so a long-running session can't grow memory without limit; `0` retains no
                audio, `None` removes the bound. Audio in a seeded `message_history` is kept as given, and
                an event not yet delivered to your app (a queued `PartEndEvent`, say) keeps its part's audio
                until it is consumed.
            provider_session: A [`RealtimeProviderSession`][pydantic_ai.realtime.RealtimeProviderSession] to attach a **sideband**
                control session to, from
                [`answer_webrtc_offer`][pydantic_ai.realtime.RealtimeModel.answer_webrtc_offer]. When set,
                the browser exchanges audio with the provider directly over WebRTC and this session runs
                only the control plane (instructions, tools, transcripts, history) — the audio methods
                (`send_audio`/`commit_audio`/`clear_audio`) are unavailable and `audio_retention` must be
                left at `'transcript_only'`. See the realtime docs for the full browser/WebRTC flow.
        """
        async with self._agent._open_realtime_session(  # pyright: ignore[reportPrivateUsage]
            self._model,
            deps=self._deps,
            model_settings=self._model_settings,
            instructions=self._instructions,
            toolsets=self._toolsets,
            capabilities=self._capabilities,
            usage=self._usage,
            usage_limits=self._usage_limits,
            metadata=self._metadata,
            conversation_id=self._conversation_id,
            run_id=self._run_id,
            message_history=self._message_history,
            audio_retention=audio_retention,
            handle_barge_in=handle_barge_in,
            retain_images_every_n=retain_images_every_n,
            retain_images_max=retain_images_max,
            retain_audio_max_seconds=retain_audio_max_seconds,
            provider_session=provider_session,
        ) as session:
            # Only the session's `conversation` and result carry the revision, so it is handed to the
            # session here rather than through every agent's `_open_realtime_session`.
            session._conversation_revision = self._conversation_revision  # pyright: ignore[reportPrivateUsage]
            yield session
