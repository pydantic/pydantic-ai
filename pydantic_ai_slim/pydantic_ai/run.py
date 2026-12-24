from __future__ import annotations as _annotations

import dataclasses
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from copy import deepcopy
from datetime import datetime
from functools import cache
from typing import TYPE_CHECKING, Any, Generic, Literal, NotRequired, Required, cast, overload

import anyio
from pydantic import ConfigDict, GetJsonSchemaHandler, TypeAdapter, model_serializer, model_validator, with_config
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema
from pydantic_core.core_schema import IncExCall, SerializationInfo, SerializerFunctionWrapHandler
from typing_extensions import TypedDict

from pydantic_graph import BaseNode, End, EndMarker, ErrorMarker, GraphRun, GraphRunContext, GraphTaskRequest, JoinItem
from pydantic_graph.step import NodeStep

from . import (
    _agent_graph,
    _run_user,
    _utils,
    exceptions,
    messages as _messages,
    usage as _usage,
)
from ._compaction_requests import RequestedCompaction
from ._enqueue import (
    EnqueueContent,
    PendingMessage,
    PendingMessagePriority,
    PendingMessageQueue,
)
from ._instrumentation import current_otel_traceparent
from ._run_context import (
    CustomEventT,
    no_workspace,
    run_step_scope,
)
from ._run_conversation import conversation_from_state, full_history, keep_full_history
from .capabilities._pending_messages import drain_pending_messages_at_end
from .conversation import Conversation
from .messages import PendingMessagePlacement as PendingMessagePlacement
from .output import OutputDataT
from .tools import AgentDepsT, DeferredToolRequests
from .toolsets._deferred_capability_loader import host_load_capability, host_unload_capability

if TYPE_CHECKING:
    from ._run_context import RunContext
    from .agent.abstract import EventStreamHandler
    from .capabilities.abstract import AbstractCapability
    from .result import FinalResult
    from .workspaces import Workspace


@with_config(ConfigDict(title='AgentRunResult'))
class _AgentRunResultData(TypedDict, Generic[OutputDataT]):
    """The final result of an agent run."""

    # The serialized shape. Its title and docstring are what the published serialization JSON schema
    # shows, so they name the public class rather than this one.
    output: NotRequired[OutputDataT]
    messages: list[_messages.ModelMessage]
    new_message_index: NotRequired[int]
    output_tool_name: NotRequired[str | None]
    usage: NotRequired[_usage.RunUsage]
    run_id: NotRequired[str]
    conversation_id: NotRequired[str]
    conversation_revision: NotRequired[str | None]
    conversation_unsaved: NotRequired[list[_messages.ModelMessage]]
    conversation_unchecked: NotRequired[bool]
    conversation_saved: NotRequired[bool]
    conversation_merged_tail: NotRequired[_messages.ModelRequest]
    # Only when a capability dropped or rewrote messages the run was given or added: the conversation's full
    # history, where an int stands for the message at that index of `messages`, and where the run's own start.
    conversation_messages: NotRequired[list[_messages.ModelMessage | int]]
    conversation_run_start: NotRequired[int]
    metadata: NotRequired[dict[str, Any] | None]
    traceparent: NotRequired[str | None]
    compactions: NotRequired[list[_messages.CompactionRecord]]


@with_config(ConfigDict(title='AgentRunResult'))
class _AgentRunResultInput(TypedDict, Generic[OutputDataT], total=False):
    """The final result of an agent run."""

    # The shape `AgentRunResult` validates, as its published validation JSON schema describes it: the
    # serialized shape with only `output` required, since `_validate_serialized` fills in a default for
    # every other key. The legacy private-field shape it also accepts is deliberately not described,
    # so nothing new is built against it. Title and docstring are what the published schema shows.
    output: Required[OutputDataT]
    messages: list[_messages.ModelMessage]
    new_message_index: int
    output_tool_name: str | None
    usage: _usage.RunUsage
    run_id: str
    conversation_id: str
    conversation_revision: str | None
    conversation_unsaved: list[_messages.ModelMessage]
    conversation_unchecked: bool
    conversation_saved: bool
    conversation_merged_tail: _messages.ModelRequest
    conversation_messages: list[_messages.ModelMessage | int]
    conversation_run_start: int
    metadata: dict[str, Any] | None
    traceparent: str | None
    compactions: list[_messages.CompactionRecord]


@cache
def _input_core_schema() -> CoreSchema:
    """The core schema of `_AgentRunResultInput`, with `output` left as `Any` for each caller to fill in."""
    return TypeAdapter(_AgentRunResultInput[Any]).core_schema


def _with_output_schema(schema: CoreSchema, output_schema: CoreSchema) -> CoreSchema:
    """Return a copy of the `_AgentRunResultInput` schema whose `output` field validates as `output_schema`."""
    schema = deepcopy(schema)
    typed_dict = schema
    while typed_dict['type'] != 'typed-dict':
        # Wrapped in `definitions` when any field's type is recursive, as a message history is.
        typed_dict = cast('CoreSchema', typed_dict['schema'])  # pyright: ignore[reportGeneralTypeIssues,reportTypedDictNotRequiredAccess]
    # Each parameterization has its own `output`, so it can't share one definition: published under
    # this schema's own ref, `AgentRunResult[str]` and `AgentRunResult[City]` in one API would both
    # point at whichever was generated first. Without it, the shape is inlined into the definition of
    # the `AgentRunResult[...]` it belongs to.
    typed_dict.pop('ref', None)
    typed_dict['fields']['output']['schema'] = output_schema
    return schema


def _output_field_schema(schema: CoreSchema) -> CoreSchema:
    """Find the schema of the dataclass's `output` field, resolved for this parameterization."""
    while schema['type'] != 'dataclass-args':
        schema = cast('CoreSchema', schema['schema'])  # pyright: ignore[reportGeneralTypeIssues,reportTypedDictNotRequiredAccess]
    return next(field['schema'] for field in schema['fields'] if field['name'] == 'output')


_STATE_KEYS = (
    'usage',
    'run_id',
    'conversation_id',
    'conversation_revision',
    'conversation_unsaved',
    'conversation_unchecked',
    'conversation_saved',
    'conversation_merged_tail',
    'metadata',
    'compactions',
)
"""Serialized keys that live on `GraphAgentState` rather than on `AgentRunResult` itself."""


def _filtered_value(value: Any, spec: Any, *, keep: bool) -> Any:
    """Apply one key's nested `include`/`exclude` spec to the value itself.

    Filters the container rather than re-serializing it, so the value stays whatever the outer
    schema expects. That bounds what can be applied: a plain set of keys or indices, against a
    mapping or a sequence — `exclude={'metadata': {'api_key'}}` and `exclude={'messages': {0}}`,
    the forms a caller reaches for to redact an entry or drop a message — or the same keys mapped
    to `True`, which Pydantic treats as that set. A deeper spec, or one aimed at a key whose value
    is neither (`usage`), would need that value re-serialized against a sub-schema, so it is left
    alone; see `_filter_serialized`.
    """
    if isinstance(spec, Mapping):
        sub_specs = cast('Mapping[Any, Any]', spec)
        # An empty mapping names no keys, but `all()` alone would accept it as an empty key set.
        if not (sub_specs and all(sub_spec is True for sub_spec in sub_specs.values())):
            return value
        spec = set(sub_specs)
    if not isinstance(spec, set):
        return value
    if isinstance(value, Mapping):
        items = cast('Mapping[Any, Any]', value)
        return {key: item for key, item in items.items() if (key in spec) is keep}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        items = cast('Sequence[Any]', value)
        return [item for index, item in enumerate(items) if (index in spec) is keep]
    return value


def _filter_serialized(data: Mapping[str, Any], info: SerializationInfo) -> dict[str, Any]:
    """Apply the caller's `include`/`exclude` to the keys `AgentRunResult._serialize` synthesizes.

    Pydantic applies them to a model's own fields, which here are the private ones the public shape
    replaces, so without this `exclude={'messages'}` would quietly dump the messages anyway, and a
    spec reaching *inside* a key (`exclude={'metadata': {'api_key'}}`) would emit in full the value
    it was asked to redact.

    What `_filtered_value` can apply bounds this: one level, against a mapping or sequence value.
    A deeper spec (`exclude={'messages': {'__all__': {'parts'}}}`), or one aimed at `usage`, means
    re-serializing that value against a sub-schema — Pydantic's per-field machinery rebuilt for
    nine synthesized keys — and is not applied.
    """
    include, exclude = info.include, info.exclude
    if include is not None:
        data = {key: value for key, value in data.items() if key in include}
    if exclude is not None:
        # A nested spec is a set or a mapping; anything else (`True`, `...`) drops the whole key.
        dropped = (
            exclude
            if isinstance(exclude, set)
            else {key for key, spec in exclude.items() if not isinstance(spec, (set, dict))}
        )
        data = {key: value for key, value in data.items() if key not in dropped}
    return _apply_nested_specs(data, include, exclude)


def _apply_nested_specs(data: Mapping[str, Any], include: IncExCall, exclude: IncExCall) -> dict[str, Any]:
    """Apply each key's nested `include`/`exclude` spec to the value of a key `data` still has."""
    filtered = dict(data)
    for spec, keep in ((include, True), (exclude, False)):
        if not isinstance(spec, Mapping):
            continue
        for key, sub_spec in cast('Mapping[Any, Any]', spec).items():
            if key in filtered:
                filtered[key] = _filtered_value(filtered[key], sub_spec, keep=keep)
    return filtered


@dataclasses.dataclass(repr=False)
class AgentRun(Generic[AgentDepsT, OutputDataT]):
    """A stateful, async-iterable run of an [`Agent`][pydantic_ai.agent.Agent].

    You generally obtain an `AgentRun` instance by calling `async with my_agent.iter(...) as agent_run:`.

    Once you have an instance, you can use it to iterate through the run's nodes as they execute. When an
    [`End`][pydantic_graph.basenode.End] is reached, the run finishes and [`result`][pydantic_ai.agent.AgentRun.result]
    becomes available.

    Example:
    ```python
    from pydantic_ai import Agent

    agent = Agent('openai:gpt-5.2')

    async def main():
        nodes = []
        # Iterate through the run, recording each node along the way:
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

    You can also manually drive the iteration using the [`next`][pydantic_ai.agent.AgentRun.next] method for
    more granular control.
    """

    _graph_run: GraphRun[
        _agent_graph.GraphAgentState, _agent_graph.GraphAgentDeps[AgentDepsT, Any], FinalResult[OutputDataT]
    ]
    _result_override: AgentRunResult[OutputDataT] | None = dataclasses.field(default=None, repr=False, init=False)
    # Cached errors retain step tracebacks. Those completed frames must drop this run and
    # bound callbacks to avoid a run -> error -> traceback -> run cycle.
    _node_error: BaseException | None = dataclasses.field(default=None, repr=False, init=False)
    """Stores the original exception from node execution, before context manager __aexit__ may transform it."""
    _last_yielded_node: _agent_graph.AgentNode[AgentDepsT, OutputDataT] | End[FinalResult[OutputDataT]] | None = (
        dataclasses.field(default=None, repr=False, init=False)
    )
    """The node most recently yielded by `__anext__`, run on the following iteration."""

    @overload
    def _traceparent(self, *, required: Literal[False]) -> str | None: ...
    @overload
    def _traceparent(self) -> str: ...
    def _traceparent(self, *, required: bool = True) -> str | None:
        traceparent = self._graph_run._traceparent(required=False)  # type: ignore[reportPrivateUsage]
        if traceparent is None:
            # Fall back to the active OTel span, which is the agent run span
            # when the Instrumentation capability is active.
            traceparent = current_otel_traceparent()
        if traceparent is None and required:  # pragma: no cover
            raise AttributeError('No span was created for this agent run')
        return traceparent

    @property
    def ctx(self) -> GraphRunContext[_agent_graph.GraphAgentState, _agent_graph.GraphAgentDeps[AgentDepsT, Any]]:
        """The current context of the agent run."""
        return GraphRunContext[_agent_graph.GraphAgentState, _agent_graph.GraphAgentDeps[AgentDepsT, Any]](
            state=self._graph_run.state, deps=self._graph_run.deps
        )

    @property
    def next_node(
        self,
    ) -> _agent_graph.AgentNode[AgentDepsT, OutputDataT] | End[FinalResult[OutputDataT]]:
        """The next node that will be run in the agent graph.

        This is the next node that will be used during async iteration, or if a node is not passed to `self.next(...)`.
        """
        task = self._graph_run.next_task
        if isinstance(task, ErrorMarker):
            raise task.error
        return self._task_to_node(task)

    @property
    def result(self) -> AgentRunResult[OutputDataT] | None:
        """The final result of the run if it has ended, otherwise `None`.

        Once the run returns an [`End`][pydantic_graph.basenode.End] node, `result` is populated
        with an [`AgentRunResult`][pydantic_ai.agent.AgentRunResult].
        """
        result = self._result_override
        if result is None:
            graph_run_output = self._graph_run.output
            if graph_run_output is None:
                return None
            result = AgentRunResult(
                graph_run_output.output,
                graph_run_output.tool_name,
                self._graph_run.state,
                self._graph_run.deps.new_message_index,
                self._traceparent(required=False),
            )
        # Not a dataclass field: Temporal serializes a result's dataclass fields, and a live workspace can't be.
        # Always this run's: a result an `after_run` hook returns may come from another run.
        result.__dict__['_workspace'] = self._graph_run.deps.workspace
        return result

    @property
    def workspace(self) -> Workspace:
        """The [`Workspace`][pydantic_ai.workspaces.Workspace] this run works in, chosen before its first request.

        It is the workspace tools use through `ctx.workspace`, and [`result`][pydantic_ai.agent.AgentRun.result]
        carries the same object once the run ends. A run without a workspace has a placeholder.
        """
        return self._graph_run.deps.workspace

    def all_messages(self) -> list[_messages.ModelMessage]:
        """Return all messages for the run so far.

        Messages from older runs are included.
        """
        return self.ctx.state.message_history

    def all_messages_json(self, *, output_tool_return_content: str | None = None) -> bytes:
        """Return all messages from [`all_messages`][pydantic_ai.agent.AgentRun.all_messages] as JSON bytes.

        Returns:
            JSON bytes representing the messages.
        """
        return _messages.ModelMessagesTypeAdapter.dump_json(self.all_messages())

    def new_messages(self) -> list[_messages.ModelMessage]:
        """Return the messages produced during this run so far.

        Messages provided via `message_history` and messages from older runs are excluded.
        """
        return self.all_messages()[self.ctx.deps.new_message_index :]

    def new_messages_json(self) -> bytes:
        """Return new messages from [`new_messages`][pydantic_ai.agent.AgentRun.new_messages] as JSON bytes.

        Returns:
            JSON bytes representing the new messages.
        """
        return _messages.ModelMessagesTypeAdapter.dump_json(self.new_messages())

    def __aiter__(
        self,
    ) -> AsyncIterator[_agent_graph.AgentNode[AgentDepsT, OutputDataT] | End[FinalResult[OutputDataT]]]:
        """Provide async-iteration over the nodes in the agent run."""
        return self

    async def __anext__(
        self,
    ) -> _agent_graph.AgentNode[AgentDepsT, OutputDataT] | End[FinalResult[OutputDataT]]:
        """Advance to the next node automatically based on the last returned node.

        Yields each node before it runs, ending with the [`End`][pydantic_graph.basenode.End] node.
        Advancing goes through [`next()`][pydantic_ai.run.AgentRun.next], so capability hooks fire
        exactly as they do for [`agent.run()`][pydantic_ai.agent.AbstractAgent.run].
        """
        try:
            if self._result_override is not None:
                raise StopAsyncIteration

            previous = self._last_yielded_node
            if isinstance(previous, End):
                # The run already completed; a trailing `__anext__` (e.g. the one `async for` performs
                # after yielding `End`) must stop cleanly even if `cancel()` was requested as the final
                # step finished — cancelling an already-finished run is a no-op.
                raise StopAsyncIteration

            self.ctx.deps.cancellation.bind()
            if self.ctx.deps.cancellation.cancel_requested:
                # Honor a first-party cancellation (`cancel()` on this run, possibly from the caller's
                # previous loop body) before yielding another node the caller would go on to run. The
                # first node is yielded before it runs, so unlike `self.next(previous)` this boundary
                # has no awaited step to carry the pending `task.cancel()`: yield to the scheduler so
                # it's delivered here on every Python version (`raise_if_cancelling` only re-asserts on
                # 3.11+, and neither path awaits).
                await anyio.lowlevel.checkpoint()
            _utils.raise_if_cancelling()

            if previous is None:
                # The first node hasn't run yet: yield it so the caller can inspect (or replace) it,
                # and run it on the next iteration.
                node = self.next_node
            elif (current := self.next_node) is not previous:
                # The loop body advanced the run itself, e.g. by calling `next()` on the node we just
                # yielded. Running `previous` again here would execute it — and its hooks — a second
                # time, so surface where the graph actually is instead.
                node = current
            else:
                try:
                    node = await self.next(previous)
                except BaseException as exc:
                    self._node_error = exc
                    raise

            self._last_yielded_node = node
            return node
        finally:
            # See _node_error: cached tracebacks must not retain this run or bound callbacks.
            del self

    def _task_to_node(
        self, task: EndMarker[FinalResult[OutputDataT]] | JoinItem | Sequence[GraphTaskRequest]
    ) -> _agent_graph.AgentNode[AgentDepsT, OutputDataT] | End[FinalResult[OutputDataT]]:
        if isinstance(task, Sequence) and len(task) == 1:
            first_task = task[0]
            if isinstance(first_task.inputs, BaseNode):  # pragma: no branch
                base_node: BaseNode[  # pyright: ignore[reportUnknownVariableType]
                    _agent_graph.GraphAgentState,
                    _agent_graph.GraphAgentDeps[AgentDepsT, OutputDataT],
                    FinalResult[OutputDataT],
                ] = first_task.inputs  # pyright: ignore[reportUnknownMemberType]
                if _agent_graph.is_agent_node(node=base_node):  # pragma: no branch
                    return base_node
        if isinstance(task, EndMarker):
            return End(task.value)
        raise exceptions.AgentRunError(f'Unexpected node: {task}')  # pragma: no cover

    def _node_to_task(self, node: _agent_graph.AgentNode[AgentDepsT, OutputDataT]) -> GraphTaskRequest:
        return GraphTaskRequest(NodeStep(type(node)).id, inputs=node, fork_stack=())

    def _sync_graph_state(self, result: _agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]) -> None:
        """Synchronize the graph runner's state to match a hook-modified result.

        After a capability hook changes the result (e.g. `on_node_run_error` recovering,
        `after_node_run` converting `End` ↔ node, or `wrap_node_run` replacing the handler result),
        the graph runner's internal `_next` must be updated so that `output` and `next_node`
        reflect the hook's decision.
        """
        if isinstance(result, End):
            self._graph_run.override_next(EndMarker(result.data))
        else:
            self._graph_run.override_next([self._node_to_task(result)])

    def _graph_pending_node(self) -> _agent_graph.AgentNode[AgentDepsT, Any] | None:
        """The node the graph runner is pending on, or `None` if it isn't pointing at one.

        Unlike `next_node` and `_task_to_node`, this never raises: an `ErrorMarker`, an `EndMarker`
        or a shape it doesn't recognise all read as "no pending node".
        """
        task = self._graph_run.next_task
        if isinstance(task, Sequence) and len(task) == 1:
            node = task[0].inputs
            if isinstance(node, BaseNode):  # pragma: no branch
                base_node: BaseNode[  # pyright: ignore[reportUnknownVariableType]
                    _agent_graph.GraphAgentState,
                    _agent_graph.GraphAgentDeps[AgentDepsT, Any],
                    FinalResult[Any],
                ] = node
                if _agent_graph.is_agent_node(base_node):  # pragma: no branch
                    return base_node
        # Defensive fallback, like the two guarded branches above: reached only if a wrapper
        # returns a *node* while the graph holds an `EndMarker`/`ErrorMarker` or an unrecognised
        # shape — no streamed node's handler can produce that state in the current lifecycle.
        return None

    def _graph_reflects(self, result: _agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]) -> bool:
        """Whether the graph runner's own state already records `result` as the step's outcome.

        False whenever the two have diverged, whatever the cause: the graph is still pending on the
        node a hook short-circuited past, or holds an `ErrorMarker` for an error a hook handled, or
        advanced to the handler's node while the hook returned something else.
        """
        if isinstance(result, End):
            task = self._graph_run.next_task
            return isinstance(task, EndMarker) and task.value is result.data
        return self._graph_pending_node() is result

    async def _advance_graph(
        self,
        node: _agent_graph.AgentNode[AgentDepsT, Any],
    ) -> _agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]:
        """Execute a single graph step without firing capability hooks."""
        try:
            task = [self._node_to_task(node)]
            try:
                # The tasks of the model request and tool call nodes, and the function tool tasks the latter starts,
                # claim the step's run work (`claim_run_work()`), so a `RunContext.cancel()` from them lands at the
                # caller's next `await`; other tasks they start are left alone.
                with self.ctx.deps.cancellation.running_work():
                    task = await self._graph_run.next(task)
            except StopAsyncIteration:
                pass
            return self._task_to_node(task)
        finally:
            # See _node_error: cached tracebacks must not retain this run or bound callbacks.
            del self

    async def _wrap_and_advance_streaming(
        self,
        run_context: RunContext[AgentDepsT],
        node: _agent_graph.AgentNode[AgentDepsT, Any],
        step_fn: Callable[
            [_agent_graph.AgentNode[AgentDepsT, Any]],
            Awaitable[_agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]],
        ],
        events_handler: EventStreamHandler[AgentDepsT] | None = None,
    ) -> _agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]:
        """Run the post-stream portion of the node lifecycle with this run's `user_id` bound, as a step of the run.

        As `_run_node_with_hooks` does.
        """
        try:
            with (
                _run_user.bind_user_id(self.ctx.state.user_id),
                run_step_scope(run_context, self.ctx.deps.step_context_values),
            ):
                return await self._wrap_and_advance_streaming_unbound(run_context, node, step_fn, events_handler)
        finally:
            # See _node_error: cached tracebacks must not retain this run or bound callbacks.
            del self, run_context, node, step_fn, events_handler

    async def _wrap_and_advance_streaming_unbound(
        self,
        run_context: RunContext[AgentDepsT],
        node: _agent_graph.AgentNode[AgentDepsT, Any],
        step_fn: Callable[
            [_agent_graph.AgentNode[AgentDepsT, Any]],
            Awaitable[_agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]],
        ],
        events_handler: EventStreamHandler[AgentDepsT] | None = None,
    ) -> _agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]:
        """Run the post-stream portion of the node lifecycle.

        This is the documented `run_stream()` exception to wrap-outermost ordering:
        `before_node_run` has already fired before streaming, so `wrap_node_run` encloses only
        graph advancement, followed by `on_node_run_error` recovery and `after_node_run`.
        """
        self.ctx.deps.cancellation.bind()
        cap = self.ctx.deps.root_capability
        try:
            if cap._has_wrap_node_run:  # pyright: ignore[reportPrivateUsage]
                result = await cap.wrap_node_run(run_context, node=node, handler=step_fn)
            else:
                result = await step_fn(node)
        except Exception as e:
            if not cap._has_on_node_run_error:  # pyright: ignore[reportPrivateUsage]
                raise
            result = await cap.on_node_run_error(run_context, node=node, error=e)
            # on_node_run_error recovered by returning a result.
            # The graph runner is in ErrorMarker state; update it to match.
            self._sync_graph_state(result)
        else:
            # `wrap_node_run` owns the outcome, but the graph runner only knows what the handler
            # did: nothing at all if the hook short-circuited past it, an error the hook went on to
            # swallow, or a step whose result the hook then replaced. Sync whenever they disagree,
            # so `next_node` and `result` follow the hook rather than the graph.
            if not self._graph_reflects(result):
                self._sync_graph_state(result)
        # If the step (or a hook wrapping it) absorbed an external cancellation, re-assert it
        # before `after_node_run` fires; the step's messages are already recorded.
        _utils.raise_if_cancelling()
        pre_hook_result = result
        result = await cap.after_node_run(run_context, node=node, result=result)
        result = await self.ctx.deps.in_flight._after_step(run_context, result)  # pyright: ignore[reportPrivateUsage]
        if isinstance(result, End):
            # An ending run records the unloads still queued at the end of its history.
            await _agent_graph.record_queued_unload_tools(self.ctx)
        result = await drain_pending_messages_at_end(run_context, result)

        # If a capability hook or the pending-message drain changed the result, sync the graph
        # runner state so agent_run.result correctly reflects whether the run is finished.
        if result is not pre_hook_result:
            self._sync_graph_state(result)
        await self._deliver_leftover_events(result, events_handler)

        _utils.raise_if_cancelling()
        if isinstance(result, End):
            keep_full_history(self.ctx.state)
        return result

    async def _run_node_with_hooks(
        self,
        node: _agent_graph.AgentNode[AgentDepsT, Any],
        step_fn: Callable[
            [_agent_graph.AgentNode[AgentDepsT, Any]],
            Awaitable[_agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]],
        ],
        events_handler: EventStreamHandler[AgentDepsT] | None = None,
        *,
        can_continue: bool = True,
    ) -> _agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]:
        """Run the node's lifecycle with this run's `user_id` as what a run started from it inherits.

        Bound for the node alone rather than for the run's lifetime, so interleaved runs, or one driven from
        another task, each start nested runs as their own user. The node is a step of the run (see `run_step_scope`):
        its run context, and what the run's `wrap_run` and `before_run` set, are current for the node alone too, so
        each step of each run sees that run's own, and the caller's code between steps sees its own.

        Without `can_continue`, the caller ends the run whatever the node returns, so content still queued as it ends
        stays queued rather than being drained into a model request that never runs.
        """
        run_context = _agent_graph.build_run_context(self.ctx)
        try:
            with (
                _run_user.bind_user_id(self.ctx.state.user_id),
                run_step_scope(run_context, self.ctx.deps.step_context_values),
            ):
                return await self._run_node_with_hooks_unbound(
                    run_context, node, step_fn, events_handler, can_continue=can_continue
                )
        finally:
            # See _node_error: cached tracebacks must not retain this run or bound callbacks.
            del self, run_context, node, step_fn, events_handler

    async def _run_node_with_hooks_unbound(
        self,
        run_context: RunContext[AgentDepsT],
        node: _agent_graph.AgentNode[AgentDepsT, Any],
        step_fn: Callable[
            [_agent_graph.AgentNode[AgentDepsT, Any]],
            Awaitable[_agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]],
        ],
        events_handler: EventStreamHandler[AgentDepsT] | None = None,
        *,
        can_continue: bool = True,
    ) -> _agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]:
        """Run the complete node lifecycle inside `wrap_node_run`.

        The wrapped handler runs `before_node_run`, the step with `on_node_run_error` recovery,
        and `after_node_run`. When the run ends, events emitted after the node's stream closed go to
        `events_handler`, the handler `step_fn` streams the node's events to, if any.
        """
        # Bind before `before_node_run` awaits: when the run is driven from a different task than
        # the previous step (manual `next()` from another task), the controller must target this
        # driver so `cancel()` interrupts the hook, not the old task. `_wrap_and_advance` re-binds
        # (idempotently) for the `run_stream()` path, which fires `before_node_run` separately.
        try:
            self.ctx.deps.cancellation.bind()
            cap = self.ctx.deps.root_capability

            async def lifecycle(
                lifecycle_node: _agent_graph.AgentNode[AgentDepsT, Any],
            ) -> _agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]:
                # Ruff needs explicit shared cells when the outer finally deletes them.
                nonlocal self, step_fn
                lifecycle_node = await cap.before_node_run(run_context, node=lifecycle_node)
                # A `before_node_run` hook that absorbed an external cancellation must not
                # let the node itself start.
                _utils.raise_if_cancelling()
                try:
                    result = await step_fn(lifecycle_node)
                except Exception as e:
                    if not cap._has_on_node_run_error:  # pyright: ignore[reportPrivateUsage]
                        raise
                    result = await cap.on_node_run_error(run_context, node=lifecycle_node, error=e)
                    # The graph runner is in `ErrorMarker` state; update it to match the recovery.
                    self._sync_graph_state(result)
                # If the step or recovery absorbed an external cancellation, re-assert it before
                # `after_node_run` fires; the step's messages are already recorded.
                _utils.raise_if_cancelling()
                pre_hook_result = result
                result = await cap.after_node_run(run_context, node=lifecycle_node, result=result)
                if result is not pre_hook_result:
                    self._sync_graph_state(result)
                _utils.raise_if_cancelling()
                return result

            async with self._deliver_settled_events_on_failure(events_handler):
                if cap._has_wrap_node_run:  # pyright: ignore[reportPrivateUsage]
                    result = await cap.wrap_node_run(run_context, node=node, handler=lifecycle)
                else:
                    result = await lifecycle(node)
            # After every capability hook, `wrap_node_run` included, so a message a hook enqueued while
            # the run was ending still gets its turn instead of being lost. In-flight work the run waits for
            # before it ends queues its results first.
            result = await self.ctx.deps.in_flight._after_step(run_context, result)  # pyright: ignore[reportPrivateUsage]
            if isinstance(result, End):
                # An ending run records the unloads still queued at the end of its history.
                await _agent_graph.record_queued_unload_tools(self.ctx)
            result = await drain_pending_messages_at_end(run_context, result, can_continue=can_continue)
            if not self._graph_reflects(result):
                self._sync_graph_state(result)
            await self._deliver_leftover_events(result, events_handler)
            if isinstance(result, End):
                keep_full_history(self.ctx.state)
            return result
        finally:
            # See _node_error: cached tracebacks must not retain this run or bound callbacks.
            del self, step_fn

    async def next(
        self,
        node: _agent_graph.AgentNode[AgentDepsT, OutputDataT],
    ) -> _agent_graph.AgentNode[AgentDepsT, OutputDataT] | End[FinalResult[OutputDataT]]:
        """Manually drive the agent run by passing in the node you want to run next.

        This lets you inspect or mutate the node before continuing execution, or skip certain nodes
        under dynamic conditions. The agent run should be stopped when you return an [`End`][pydantic_graph.basenode.End]
        node.

        Example:
        ```python
        from pydantic_ai import Agent
        from pydantic_graph import End

        agent = Agent('openai:gpt-5.2')

        async def main():
            async with agent.iter('What is the capital of France?') as agent_run:
                next_node = agent_run.next_node  # start with the first node
                nodes = [next_node]
                while not isinstance(next_node, End):
                    next_node = await agent_run.next(next_node)
                    nodes.append(next_node)
                # Once `next_node` is an End, we've finished:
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
                print('Final result:', agent_run.result.output)
                #> Final result: The capital of France is Paris.
        ```

        Args:
            node: The node to run next in the graph.

        Returns:
            The next node returned by the graph logic, or an [`End`][pydantic_graph.basenode.End] node if
            the run has completed.
        """
        # Note: It might be nice to expose a synchronous interface for iteration, but we shouldn't do it
        # on this class, or else IDEs won't warn you if you accidentally use `for` instead of `async for` to iterate.
        try:
            return await self._run_node_with_hooks(node, self._stream_and_advance)
        finally:
            # See _node_error: cached tracebacks must not retain this run or bound callbacks.
            del self

    async def _deliver_leftover_events(
        self,
        result: _agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]],
        events_handler: EventStreamHandler[AgentDepsT] | None,
    ) -> None:
        """When the run ends with queued content settled, deliver the events emitted after the last node stream.

        That's the `EnqueuedMessagesEvent` for content a deferred-tool pause recorded, and the one for content the
        final drain skipped as already in history (`already_in_history`), whose owner settles it on that event. A run
        that ends any other way leaves the buffer as it always has.
        """
        if not isinstance(result, End):
            return
        pause = isinstance(result.data.output, DeferredToolRequests)
        if any(
            isinstance(event, _messages.EnqueuedMessagesEvent) and (pause or event.already_in_history)
            for event in self.ctx.state.event_stream_buffer
        ):
            await self._deliver_buffered_events(events_handler)

    @asynccontextmanager
    async def _deliver_settled_events_on_failure(
        self, events_handler: EventStreamHandler[AgentDepsT] | None
    ) -> AsyncGenerator[None]:
        """When an error escapes the block, deliver the buffered events that settle something before it propagates.

        A rejection decided after the request step's stream closed, like a `ModelRetry` that `wrap_model_request`
        raises after its handler returned, waits in the buffer for the next request's stream. When the error ends
        the run instead, as a retry that uses up the output retry budget does, no such stream comes, so the buffer is
        delivered.

        So does the `EnqueuedMessagesEvent` for content a drain skipped as already in history (`already_in_history`),
        when the run fails before the model request whose stream would deliver it, as a `before_model_request` hook
        that raises makes it. Its owner settles the content on that event, and the copy in history is the delivered
        one whether or not the run fails. Only those events are delivered: content the failed request took in is lost
        with it unless the host saves it, so its owner must not see it delivered. Any other failure leaves the buffer
        as is.
        """
        try:
            yield
        except Exception:
            buffer = self.ctx.state.event_stream_buffer
            if any(isinstance(event, _messages.ModelResponseRejectedEvent) for event in buffer):
                await self._deliver_buffered_events(events_handler)
            elif any(_settles_held_content(event) for event in buffer):
                await self._deliver_buffered_events(events_handler, only=_settles_held_content)
            raise
        finally:
            # See _node_error: cached tracebacks must not retain this run or bound callbacks.
            del self, events_handler

    async def _deliver_buffered_events(
        self,
        events_handler: EventStreamHandler[AgentDepsT] | None,
        *,
        only: Callable[[_messages.AgentStreamEvent], bool] | None = None,
    ) -> None:
        """Deliver the events buffered after the run's last node stream closed, or with `only`, those it accepts.

        Events `only` rejects stay buffered, in order.

        Listeners such as a capability's `@on_event` method see them through the capability chain, as they see a
        node's events, and so does `events_handler`, the run's stream handler. Without either, the events stay
        buffered, as a node's events do when nothing streams it.

        Listeners see every event before `events_handler` sees the first: `SubAgents` acknowledges a recorded
        report on its event, so a handler that stops partway must not leave later reports unacknowledged.
        """
        capability = self.ctx.deps.root_capability
        if events_handler is None and not (capability.has_wrap_run_event_stream or capability.has_on_event):
            return
        run_context = _agent_graph.build_run_context(self.ctx)
        # Delivered from a node's lifecycle, or as an error ends the run: a step of the run either way.
        with run_step_scope(run_context, self.ctx.deps.step_context_values):
            buffer = self.ctx.state.event_stream_buffer
            selected: list[_messages.AgentStreamEvent] | None = None
            if only is not None:
                selected = []
                kept: list[_messages.AgentStreamEvent] = []
                for event in buffer:
                    (selected if only(event) else kept).append(event)
                buffer[:] = kept
            stream = _agent_graph.leftover_event_stream(self.ctx, selected)
            try:
                events = [event async for event in stream]
            finally:
                await _utils.aclose_if_supported(stream)
            if events_handler is not None:
                await events_handler(run_context, _agent_graph.buffered_events(events))

    async def _stream_and_advance(
        self,
        node: _agent_graph.AgentNode[AgentDepsT, Any],
    ) -> _agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]:
        """Execute a single graph step, streaming the node first if capabilities need its events.

        A capability that overrides `wrap_run_event_stream` only sees events if the node is
        streamed, so streaming is enabled for it here the same way `agent.run()` enables it.
        `node.stream()` applies the capability chain itself, so draining it is all that's needed.
        """
        try:
            if self.ctx.deps.root_capability.has_wrap_run_event_stream or self.ctx.deps.root_capability.has_on_event:
                await _agent_graph.drain_node_event_stream(node, self.ctx)
            return await self._advance_graph(node)
        finally:
            # See _node_error: cached tracebacks must not retain this run or bound callbacks.
            del self

    @property
    def usage(self) -> _usage.RunUsage:
        """Get usage statistics for the run so far, including token usage, model requests, and so on."""
        return self._graph_run.state.usage

    @property
    def metadata(self) -> dict[str, Any] | None:
        """Metadata associated with this agent run, if configured."""
        return self._graph_run.state.metadata

    @property
    def run_id(self) -> str:
        """The unique identifier for the agent run."""
        return self._graph_run.state.run_id

    @property
    def compactions(self) -> list[_messages.CompactionRecord]:
        """The compactions this run kept so far, in the order it kept them.

        The message history only shows the compacted history:
        [`new_messages()`][pydantic_ai.agent.AgentRun.new_messages] are this run's messages still in it. Each
        [`CompactionRecord`][pydantic_ai.messages.CompactionRecord] says what it replaced, so you can tell which
        messages were summarized, for example to store the conversation's full log. A compaction made for an attempt
        that then failed isn't included.
        """
        return self._graph_run.state.compactions

    @property
    def conversation_id(self) -> str:
        """The unique identifier for the conversation this run belongs to."""
        return self._graph_run.state.conversation_id

    @property
    def pending_messages(self) -> list[PendingMessage]:
        """Live view of the queue mutated by `enqueue` and drained by the internal `PendingMessageDrainCapability`.

        While the run is live, use [`enqueue`][pydantic_ai.run.AgentRun.enqueue] to add messages,
        and [`dequeue`][pydantic_ai.run.AgentRun.dequeue] or [`set_enqueue_priority`][pydantic_ai.run.AgentRun.set_enqueue_priority]
        to change them. After a run pauses, it holds what the pause left undelivered, which can be read but
        no longer changed; see [Injecting messages mid-run](../message-history.md#injecting-messages-mid-run).
        """
        return self._graph_run.state.pending_messages

    async def emit(self, event: CustomEventT, /) -> CustomEventT:
        """Emit a [`CustomEvent`][pydantic_ai.messages.CustomEvent] into this run's event stream.

        Lets code driving [`Agent.iter`][pydantic_ai.agent.AbstractAgent.iter] inject application-defined
        events (e.g. from an external harness or event bus) into the stream, alongside events emitted from
        tools via [`RunContext.emit`][pydantic_ai.tools.RunContext.emit].
        The event surfaces on the next pull from the run's node stream.

        Designed to be called from the same event loop driving `agent.iter()`. If you're forwarding events
        from a different thread, submit the coroutine to the agent's loop
        (e.g. `asyncio.run_coroutine_threadsafe(agent_run.emit(event), loop)`).

        Args:
            event: The [`CustomEvent`][pydantic_ai.messages.CustomEvent] to emit.

        Returns:
            The event as emitted.

        Raises:
            UserError: If the run has already ended (no stream remains to deliver the event), or if
                passed a [`CapabilityEvent`][pydantic_ai.messages.CapabilityEvent]: those belong
                to capabilities, and code driving the run is application code.
        """
        if self.result is not None:
            raise exceptions.UserError(
                '`emit` cannot be called after the run has ended: nothing remains to deliver the event.'
            )
        if isinstance(event, _messages.CapabilityEvent):
            raise exceptions.UserError(
                'Capability events belong to capabilities and can only be emitted from a capability hook, '
                "capability-contributed tool or capability's wrapper toolset. Application code should emit a "
                '`CustomEvent`; it can re-emit a received capability event as one.'
            )
        self._graph_run.state.event_stream_buffer.append(event)
        return event

    def enqueue(
        self,
        *content: EnqueueContent,
        priority: PendingMessagePriority = 'asap',
        placement: PendingMessagePlacement = 'append',
    ) -> str | None:
        """Enqueue content to be injected into the conversation.

        Safe to call directly from synchronous or asynchronous code, including
        a callback running in another thread.

        Args:
            *content: One or more [`EnqueueContent`][pydantic_ai.run.EnqueueContent] items.
                Adjacent [`UserContent`][pydantic_ai.messages.UserContent] (a `str` or multi-modal
                content like an [`ImageUrl`][pydantic_ai.messages.ImageUrl]) is gathered into one
                [`UserPromptPart`][pydantic_ai.messages.UserPromptPart], and each
                [`ModelRequestPart`][pydantic_ai.messages.ModelRequestPart] (e.g. a
                [`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart]) is coalesced with adjacent
                part-style items into one [`ModelRequest`][pydantic_ai.messages.ModelRequest]; a complete
                [`ModelRequest`][pydantic_ai.messages.ModelRequest] or
                [`ModelResponse`][pydantic_ai.messages.ModelResponse] is kept as its own message. The
                assembled sequence must end in a request. Calling with no positional args is a no-op.
            priority: When to deliver:
                `'asap'` (default) — at the earliest opportunity (next model request,
                    or a redirect if the agent would otherwise end; a run that pauses adds the
                    content to the history instead, or leaves it queued; see
                    [Injecting messages mid-run](../message-history.md#injecting-messages-mid-run)).
                `'when_idle'` — only when the agent would otherwise end, after `'asap'` messages.
            placement: Where the content lands when it's delivered into a model request, as in
                [`RunContext.enqueue`][pydantic_ai.tools.RunContext.enqueue]: `'append'` (default) after what
                the history already holds, or `'before_prompt'` right before the user prompt in the request
                being sent, when it holds one, for data capability parts only.

        Returns:
            The `enqueue_id` of the queued message, echoed on the
            [`EnqueuedMessagesEvent`][pydantic_ai.messages.EnqueuedMessagesEvent] emitted when it's
            delivered, or `None` when there was nothing to enqueue (an empty call).

        Raises:
            UserError: If the run has ended, since there'd be nowhere to deliver the message, or if content
                placed `'before_prompt'` is anything but data capability parts.
        """
        pending = PendingMessage.from_content(*content, priority=priority, placement=placement)
        if pending is None:
            return None
        self._graph_run.state.pending_messages.append(pending)
        return pending.enqueue_id

    def request_compaction(
        self,
        *,
        reason: _messages.CompactionReason = 'manual',
        focus: str | None = None,
        capability: AbstractCapability[Any] | None = None,
        fallback: bool = False,
    ) -> None:
        """Ask for the message history to be compacted before the run's next model request attempt.

        Like [`RunContext.request_compaction`][pydantic_ai.tools.RunContext.request_compaction], from outside the run:
        between steps of an [`iter()`][pydantic_ai.agent.AbstractAgent.iter] loop, or from a key handler. The
        capabilities' [`compact_history`](../capabilities/compaction.md#the-compaction-hook) hooks compact for the
        model that serves the next attempt, and the run records it on
        [`compactions`][pydantic_ai.agent.AgentRunResult.compactions]. A call while a request is pending merges into
        it, keeping the more important reason and every focus, as `RunContext.request_compaction` describes. To
        compact before the run's first request, pass `compact=` to the run method instead.

        A request made directly with `capability=` isn't kept in stored run state, so it's lost if the run is stored and
        resumed before the next model request (for example across an approval wait). A threshold scoped with
        `capability=` asks again after a restore, so it's unaffected.

        Args:
            reason: Why compaction is needed, passed on to the hooks and the compaction events.
            focus: What the compaction should keep, like the argument to a `/compact` command.
            capability: The capability to compact with, or `None` for any of them, as
                [`RunContext.request_compaction`][pydantic_ai.tools.RunContext.request_compaction] describes.
            fallback: Let the other capabilities compact when `capability` declines. Only valid with `capability`.

        Raises:
            UserError: If the run has ended, since there's no next request to compact for, or if `fallback` is set
                without `capability`.
        """
        if self._result_override is not None or self._graph_run.output is not None:
            raise exceptions.UserError('The run has ended, so there is no next request to compact for.')
        self._graph_run.state.compaction_requests.request(
            RequestedCompaction.scoped(reason=reason, focus=focus, capability=capability, fallback=fallback)
        )

    def load_capability(self, capability: str | AbstractCapability[AgentDepsT]) -> bool:
        """Load an [on-demand capability](../capabilities/on-demand.md#loading-and-unloading-from-your-application) from your application.

        Like [`RunContext.load_capability`][pydantic_ai.tools.RunContext.load_capability], from outside the run: between
        steps of an [`iter()`][pydantic_ai.agent.AbstractAgent.iter] loop, before its first step, or from another
        thread while a step runs, such as a UI toggle. Safe to call from synchronous or asynchronous code, and from any
        thread. The load is recorded in message history as a
        [`CapabilityLoadDeltaPart`][pydantic_ai.messages.CapabilityLoadDeltaPart], so it survives
        [resuming the conversation](../capabilities/on-demand.md#resumable-across-runs), and it works for a capability
        with `model_loadable=False` too, which the model itself can't load.

        The run applies it at the first of these points it reaches:

        - before it prepares its next model request, which then gets the capability's instructions and tools;
        - before it runs the tool calls of the model response it's handling, or of the history's last response when it
          resumes, so the capability's tool hooks, such as `before_tool_execute`, see those calls.

        A tool call that hasn't started when the load is queued after that second point isn't run: the model is asked to
        call it again, and its next request has the capability. Calls already running finish as they are. A load that
        no step reaches, because the run ends first, is dropped.

        Durable execution engines don't support it yet: in a run started inside a durable workflow or flow, it raises
        `UserError`, from any thread. Load from a capability hook there instead, such as with `ctx.load_capability()` in
        `before_run`.

        Args:
            capability: The capability to load: its `id` in this run, or the capability instance itself.

        Returns:
            `True` if the load was queued, or `False` if the capability was loaded at the run's last step boundary or
            its load is already queued. Answered against what was loaded at that boundary and what's queued since: a
            load the model makes with its `load_capability` tool counts once its step ends, not while it runs, but one
            queued from code, such as by a capability hook, does right away. Loading a capability whose unload is still
            queued cancels the unload instead, and returns `True`.

        Raises:
            UserError: If the run has ended, if it was started inside a durable workflow or flow, if the capability
                isn't registered in this run, or if it isn't deferred (an always-on capability, or a member of a
                deferred group, which loads with the group).
        """
        self._check_capabilities_changeable('load_capability')
        return host_load_capability(capability, self._graph_run.deps.capabilities, self._queue)

    def unload_capability(self, capability: str | AbstractCapability[AgentDepsT], *, reloadable: bool = True) -> bool:
        """Unload an [on-demand capability](../capabilities/on-demand.md#loading-and-unloading-from-your-application) from your application.

        The mirror of [`load_capability`][pydantic_ai.run.AgentRun.load_capability], callable from the same places and
        applied at the same points, and like
        [`RunContext.unload_capability`][pydantic_ai.tools.RunContext.unload_capability] in what it records: the
        capability's instructions are withdrawn, its tools are refused, and its model settings and hooks stop applying.

        Args:
            capability: The capability to unload: its `id` in this run, or the capability instance itself.
            reloadable: Whether the model can load the capability again. If `False`, only the application can. A
                capability with `model_loadable=False` is never reloadable by the model.

        Returns:
            `True` if the unload was queued, or `False` if there's nothing to unload: the capability wasn't loaded at the
            run's last step boundary or by a load queued since, or its unload is already queued. A load the model makes
            with its `load_capability` tool counts once its step ends, such as at the `ModelRequestNode` an `iter()`
            loop gets next, but one queued from code, such as by a capability hook, does right away. Unloading a
            capability whose load is still queued cancels the load instead, and returns `True`.

        Raises:
            UserError: If the run has ended, if it was started inside a durable workflow or flow, if the capability
                isn't registered in this run, or if it isn't deferred (an always-on capability, or a member of a
                deferred group, which unloads with the group).
        """
        self._check_capabilities_changeable('unload_capability')
        return host_unload_capability(capability, self._graph_run.deps.capabilities, self._queue, reloadable=reloadable)

    def _check_capabilities_changeable(self, method: Literal['load_capability', 'unload_capability']) -> None:
        if self._result_override is not None or self._graph_run.output is not None:
            raise exceptions.UserError(f'`AgentRun.{method}()` is not available because the agent run has ended.')
        # Decided for the whole run, not the calling code: a call from another thread is outside the engine's context
        # too, but its change would still reach the run without the engine recording it.
        if self._graph_run.deps.in_durable_context:
            raise exceptions.UserError(
                f"`AgentRun.{method}()` isn't supported in a durable run yet: a change made from another thread "
                "isn't recorded, so a recovered run would replay without it, and one made between steps is only "
                'replayed if the workflow code repeats it. Change capabilities from a capability hook instead, such '
                f'as with `ctx.{method}()` in `before_run`.'
            )

    def dequeue(self, enqueue_id: str) -> bool:
        """Remove a message queued with [`enqueue`][pydantic_ai.run.AgentRun.enqueue] before it's delivered.

        Works like [`RunContext.dequeue`][pydantic_ai.tools.RunContext.dequeue], and is safe to call
        from the same places as `enqueue`.

        Args:
            enqueue_id: The ID `enqueue` returned.

        Returns:
            `True` if the message was still queued and is now removed, or `False` if it was already
            delivered, dequeued, or never queued in this run, including once the run has ended.
        """
        return self._queue.dequeue(enqueue_id)

    def set_enqueue_priority(self, enqueue_id: str, priority: PendingMessagePriority) -> bool:
        """Change when a message queued with [`enqueue`][pydantic_ai.run.AgentRun.enqueue] is delivered.

        Works like [`RunContext.set_enqueue_priority`][pydantic_ai.tools.RunContext.set_enqueue_priority]: the message
        keeps its place and its `enqueue_id`.

        Args:
            enqueue_id: The ID `enqueue` returned.
            priority: The new priority, with the same meaning as in `enqueue`.

        Returns:
            `True` if the message was still queued, or `False` if it was already delivered, dequeued,
            or never queued in this run, including once the run has ended.
        """
        return self._queue.set_enqueue_priority(enqueue_id, priority)

    @property
    def _queue(self) -> PendingMessageQueue:
        queue = self._graph_run.state.pending_messages
        assert isinstance(queue, PendingMessageQueue)  # `GraphAgentState.__post_init__` guarantees it
        return queue

    def cancel(self) -> None:
        """Cancel the whole agent run.

        The run stops what it is doing — the in-flight model request is torn down, in-flight tool
        tasks are cancelled and drained, a suspended server-side job is best-effort cancelled — and
        the code driving the run sees `asyncio.CancelledError`. When the `agent.iter()` context
        exits, this becomes [`RunCancelled`][pydantic_ai.exceptions.RunCancelled] (including for
        `agent.run()`, which wraps `iter()`). Everything that completed before the cancellation took
        effect is preserved in message history.
        [`RunCancelled.all_messages()`][pydantic_ai.exceptions.RunCancelled.all_messages] returns a
        complete snapshot that can be passed to a new run as `message_history` to resume the
        conversation.

        Cancellation is terminal: capability hooks (`wrap_run`, `wrap_node_run`, `on_run_error`)
        may observe it and clean up, but cannot recover the run into a successful result.

        Unlike [`StreamedRunResult.cancel()`][pydantic_ai.result.StreamedRunResult.cancel], which
        only stops the current model response and lets the run continue, this ends the run itself.

        Safe to call from another task or thread (e.g. a TUI's key handler while the run is
        awaited elsewhere). Idempotent; a no-op once the run has finished — where "finished" means
        the `agent.iter()`/`agent.run()` context has exited. A `cancel()` issued inside the context
        after the run has already produced its result (e.g. after iterating to `End`) is still
        honored and surfaces as `RunCancelled` on exit, so that a hook running at context exit (like
        `after_run`) can still cancel the run; only after the context has exited is `cancel()` a true
        no-op. Externally cancelling the task running the agent (`asyncio.Task.cancel()`) remains
        supported and keeps raising `asyncio.CancelledError` instead; when both happen, the external
        cancellation wins.

        Raises:
            UserError: If the run's event loop can't be reached from the calling thread or loop, as
                with a run inside a Temporal workflow cancelled from outside it (see
                [Temporal cancellation](../harness/temporal.md#cancellation)). The run is
                left untouched.
        """
        self.ctx.deps.cancellation.cancel()

    def __repr__(self) -> str:  # pragma: no cover
        result = self._graph_run.output
        result_repr = '<run not finished>' if result is None else repr(result.output)
        return f'<{type(self).__name__} result={result_repr} usage={self.usage}>'


def _settles_held_content(event: _messages.AgentStreamEvent) -> bool:
    """Whether `event` settles content a drain skipped because the history the run started from already holds it."""
    return isinstance(event, _messages.EnqueuedMessagesEvent) and event.already_in_history


def _appended_messages_data(data: dict[str, Any]) -> dict[str, Any]:
    """The `GraphAgentState.appended_messages` a serialized result's `conversation_messages` and `conversation_run_start` describe.

    An int in `conversation_messages` stands for the message at that index of `messages`; one out of range fails
    validation, as does a `conversation_run_start` outside the conversation.
    """
    messages = data.get('messages')
    history = cast('list[Any]', messages) if isinstance(messages, list) else []
    full = data['conversation_messages']
    if not isinstance(full, list):
        raise ValueError('`conversation_messages` must be a list.')
    messages_data: list[Any] = []
    for item in cast('list[Any]', full):
        if type(item) is int and not 0 <= item < len(history):
            raise ValueError(
                f'`conversation_messages` refers to message {item}, but `messages` holds {len(history)} messages.'
            )
        messages_data.append(history[item] if type(item) is int else item)
    run_start = data.get('conversation_run_start', 0)
    if type(run_start) is not int or not 0 <= run_start <= len(messages_data):
        raise ValueError(
            f'`conversation_run_start` is {run_start}, but `conversation_messages` holds {len(messages_data)} messages.'
        )
    return {'messages': messages_data, 'new_message_index': run_start, 'full': True}


def _from_legacy_shape(data: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """The public shape of an `AgentRunResult` serialized with its private fields, `_state` among them.

    Serialized before the public shape existed, when every private field was exposed directly,
    `GraphAgentState`'s run-local scratch included; that scratch is dropped here. Public keys still
    win, so a payload carrying both reads as the public one.
    """
    restored: dict[str, Any] = {
        'new_message_index': data.get('_new_message_index', 0),
        'output_tool_name': data.get('_output_tool_name'),
        'traceparent': data.get('_traceparent_value'),
    }
    if 'message_history' in state:
        restored['messages'] = state['message_history']
    for key in _STATE_KEYS:
        if key in state:
            restored[key] = state[key]
    return {**restored, **{key: item for key, item in data.items() if not key.startswith('_')}}


@dataclasses.dataclass
class AgentRunResult(Generic[OutputDataT]):
    """The final result of an agent run."""

    output: OutputDataT
    """The output data from the agent run."""

    _output_tool_name: str | None = dataclasses.field(repr=False, compare=False, default=None)
    _state: _agent_graph.GraphAgentState = dataclasses.field(
        repr=False, compare=False, default_factory=_agent_graph.GraphAgentState
    )
    _new_message_index: int = dataclasses.field(repr=False, compare=False, default=0)
    _traceparent_value: str | None = dataclasses.field(repr=False, compare=False, default=None)

    @property
    def workspace(self) -> Workspace:
        """The [`Workspace`][pydantic_ai.workspaces.Workspace] the run used, still usable after it.

        Pass it as `workspace=` to continue in it. A result not produced by a run has a placeholder.
        """
        # Set by `AgentRun.result`; see there.
        workspace = self.__dict__.get('_workspace')
        return workspace if workspace is not None else no_workspace()

    def __getstate__(self) -> dict[str, Any]:
        # DBOS pickles workflow results. The live workspace can hold secrets (`LocalWorkspace(env=)`) and
        # means nothing in another process; its ref stays in the messages' `workspace_ref`.
        state = self.__dict__.copy()
        state.pop('_workspace', None)
        if compactions := self._state.compactions:
            # A compaction record's replaced history is held in memory only, as when the result is serialized.
            state['_state'] = dataclasses.replace(
                self._state, compactions=[dataclasses.replace(record, replaced=None) for record in compactions]
            )
        return state

    @classmethod
    def __get_pydantic_json_schema__(cls, core_schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        """Publish the shape `_validate_serialized` accepts, not the private dataclass fields.

        The validator replaces the dataclass fields with the public ones, but the JSON schema is
        generated from the dataclass, so without this an `AgentRunResult` in an API request model
        advertises `_state` and everything it references. `__get_pydantic_core_schema__` isn't
        called for a parameterized generic dataclass, so the schema can't be replaced at the core
        level; this hook is called for both forms, with `output` already resolved.
        """
        if handler.mode != 'validation':
            return handler(core_schema)
        return handler(_with_output_schema(_input_core_schema(), _output_field_schema(core_schema)))

    @model_validator(mode='before')
    @classmethod
    def _validate_serialized(cls, value: Any) -> Any:
        """Accept the public serialized shape, and the private one older versions produced.

        Returns the private field names the dataclass schema validates, so `messages`, `usage`,
        `run_id`, `conversation_id` and `metadata` land back on `_state`.
        """
        if not isinstance(value, dict):
            return value
        data = cast('dict[str, Any]', value)

        if isinstance(legacy_state := data.get('_state'), dict):
            data = _from_legacy_shape(data, cast('dict[str, Any]', legacy_state))

        state_data: dict[str, Any] = {}
        if 'messages' in data:
            state_data['message_history'] = data['messages']
        for key in _STATE_KEYS:
            if key in data:
                state_data[key] = data[key]
        if 'conversation_messages' in data:
            state_data['appended_messages'] = _appended_messages_data(data)

        validated: dict[str, Any] = {
            '_output_tool_name': data.get('output_tool_name'),
            '_state': state_data,
            '_new_message_index': data.get('new_message_index', 0),
            '_traceparent_value': data.get('traceparent'),
        }
        if 'output' in data:
            # Left out when absent so the dataclass reports it missing rather than rejecting `None`.
            validated['output'] = data['output']
        return validated

    @model_serializer(mode='wrap')
    def _serialize(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo) -> _AgentRunResultData[Any]:
        # `output` is typed by the generic parameter, and only the dataclass serializer `handler`
        # wraps knows what that resolved to — a serializer's own return annotation is not
        # parameterized, so it would fall back to `OutputDataT`'s default. Hand it a stand-in
        # carrying just the output; handing it `self` would serialize all of `_state`'s run-local
        # scratch only to discard it.
        serialized = cast('dict[str, Any]', handler(AgentRunResult(output=self.output)))
        data: _AgentRunResultData[Any] = {
            'messages': self._state.message_history,
            'new_message_index': self._new_message_index,
            'output_tool_name': self._output_tool_name,
            'usage': self._state.usage,
            'run_id': self._state.run_id,
            'conversation_id': self._state.conversation_id,
            'metadata': self._state.metadata,
            'traceparent': self._traceparent_value,
        }
        # Only for a run that continued a stored conversation, so other results keep their shape.
        if self._state.conversation_revision is not None:
            data['conversation_revision'] = self._state.conversation_revision
        if self._state.conversation_unsaved is not None:
            data['conversation_unsaved'] = self._state.conversation_unsaved
        if self._state.conversation_unchecked:
            data['conversation_unchecked'] = True
        if self._state.conversation_saved:
            data['conversation_saved'] = True
        if compactions := self._state.compactions:
            # Only when there are any, so a run that didn't compact serializes as it always has.
            data['compactions'] = compactions
        if self._state.conversation_merged_tail is not None:
            data['conversation_merged_tail'] = self._state.conversation_merged_tail
        if (full := full_history(self._state)) is not None:
            # The messages the history still holds are referred to by their index in it rather than repeated.
            positions = {id(message): index for index, message in enumerate(self._state.message_history)}
            data['conversation_messages'] = [positions.get(id(message), message) for message in full[0]]
            data['conversation_run_start'] = full[1]
        if 'output' in serialized:
            # Absent when the caller filtered it out: an explicit `exclude={'output'}`, or
            # `exclude_none=True` on a `None` output. The handler applies those filters to the
            # stand-in, so honor them here instead of failing the dump that was asked for.
            data['output'] = serialized['output']
        filtered = _filter_serialized(data, info)
        if filtered.get('messages') is not self._state.message_history:
            # The caller left out messages, which the full history would hold again and its indices point into,
            # and the merged tail would hold again.
            filtered.pop('conversation_messages', None)
            filtered.pop('conversation_run_start', None)
            filtered.pop('conversation_merged_tail', None)
        return cast('_AgentRunResultData[Any]', filtered)

    @overload
    def _traceparent(self, *, required: Literal[False]) -> str | None: ...
    @overload
    def _traceparent(self) -> str: ...
    def _traceparent(self, *, required: bool = True) -> str | None:
        if self._traceparent_value is None and required:  # pragma: no cover
            raise AttributeError('No span was created for this agent run')
        return self._traceparent_value

    def _set_output_tool_return(self, return_content: str) -> list[_messages.ModelMessage]:
        """Set return content for the output tool.

        Useful if you want to continue the conversation and want to set the response to the output tool call.
        """
        if not self._output_tool_name:
            raise ValueError('Cannot set output tool return content when the return type is `str`.')

        messages = self._state.message_history
        last_message = messages[-1]
        for idx, part in enumerate(last_message.parts):
            if isinstance(part, _messages.ToolReturnPart) and part.tool_name == self._output_tool_name:
                # Only do deepcopy when we have to modify
                copied_messages = list(messages)
                copied_last = deepcopy(last_message)
                copied_last.parts[idx].content = return_content  # type: ignore[misc]
                copied_messages[-1] = copied_last
                return copied_messages

        raise LookupError(f'No tool call found with tool name {self._output_tool_name!r}.')

    def all_messages(self, *, output_tool_return_content: str | None = None) -> list[_messages.ModelMessage]:
        """Return the history of _messages.

        Args:
            output_tool_return_content: The return content of the tool call to set in the last message.
                This provides a convenient way to modify the content of the output tool call if you want to continue
                the conversation and want to set the response to the output tool call. If `None`, the last message will
                not be modified.

        Returns:
            List of messages.
        """
        if output_tool_return_content is not None:
            return self._set_output_tool_return(output_tool_return_content)
        else:
            return self._state.message_history

    def all_messages_json(self, *, output_tool_return_content: str | None = None) -> bytes:
        """Return all messages from [`all_messages`][pydantic_ai.agent.AgentRunResult.all_messages] as JSON bytes.

        Args:
            output_tool_return_content: The return content of the tool call to set in the last message.
                This provides a convenient way to modify the content of the output tool call if you want to continue
                the conversation and want to set the response to the output tool call. If `None`, the last message will
                not be modified.

        Returns:
            JSON bytes representing the messages.
        """
        return _messages.ModelMessagesTypeAdapter.dump_json(
            self.all_messages(output_tool_return_content=output_tool_return_content)
        )

    def new_messages(self, *, output_tool_return_content: str | None = None) -> list[_messages.ModelMessage]:
        """Return the messages produced during this run.

        Messages provided via `message_history` and messages from older runs are excluded.

        Args:
            output_tool_return_content: The return content of the tool call to set in the last message.
                This provides a convenient way to modify the content of the output tool call if you want to continue
                the conversation and want to set the response to the output tool call. If `None`, the last message will
                not be modified.

        Returns:
            List of new messages.
        """
        return self.all_messages(output_tool_return_content=output_tool_return_content)[self._new_message_index :]

    def new_messages_json(self, *, output_tool_return_content: str | None = None) -> bytes:
        """Return new messages from [`new_messages`][pydantic_ai.agent.AgentRunResult.new_messages] as JSON bytes.

        Args:
            output_tool_return_content: The return content of the tool call to set in the last message.
                This provides a convenient way to modify the content of the output tool call if you want to continue
                the conversation and want to set the response to the output tool call. If `None`, the last message will
                not be modified.

        Returns:
            JSON bytes representing the new messages.
        """
        return _messages.ModelMessagesTypeAdapter.dump_json(
            self.new_messages(output_tool_return_content=output_tool_return_content)
        )

    @property
    def response(self) -> _messages.ModelResponse:
        """Return the last response from the message history."""
        # The response may not be the very last item if it contained an output tool call. See `CallToolsNode._handle_final_result`.
        for message in reversed(self.all_messages()):
            if isinstance(message, _messages.ModelResponse):
                return message
        raise ValueError('No response found in the message history')  # pragma: no cover

    @property
    def usage(self) -> _usage.RunUsage:
        """Return the usage of the whole run."""
        return self._state.usage

    @property
    def compactions(self) -> list[_messages.CompactionRecord]:
        """The compactions this run kept, in the order it kept them.

        The message history only shows the compacted history:
        [`new_messages()`][pydantic_ai.agent.AgentRunResult.new_messages] are this run's messages still in it. Each
        [`CompactionRecord`][pydantic_ai.messages.CompactionRecord] says what it replaced, so you can tell which
        messages were summarized, for example to store the conversation's full log. A compaction made for an attempt
        that then failed isn't included.
        """
        return self._state.compactions

    @property
    def conversation(self) -> Conversation:
        """This run's [`Conversation`][pydantic_ai.conversation.Conversation], ready to carry into the next one.

        Bundles the messages, usage and conversation ID that a following run — text, streamed, or
        realtime — needs, so none of them is dropped on the way, and, when this run paused with
        [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] as its output, the requests
        it is waiting on. The messages list and the usage are copies, so the returned conversation
        can be stored, carried into another run, and mutated without touching this result's own
        accounting.

        Each access builds a new conversation. A
        [`ConversationStore`][pydantic_ai.conversation_store.ConversationStore] advances the
        [`revision`][pydantic_ai.conversation.Conversation.revision] of the conversation it saves,
        so keep that one in a variable to carry into the next run or save again.

        When this run continued a conversation that knows which of its messages are stored, its
        [`new_message_index`][pydantic_ai.conversation.Conversation.new_message_index] points at
        the messages the store doesn't have yet: the ones this run added, and any the conversation
        hadn't saved before the run.

        A capability that trims or rewrites the history, like
        [`ProcessHistory`][pydantic_ai.capabilities.ProcessHistory], changes what the model is sent
        and what [`all_messages()`][pydantic_ai.agent.AgentRunResult.all_messages] returns, not the
        conversation: when it dropped or rewrote messages this run was given or added, the messages
        are the history as the run was given it followed by every message the run added, with any
        message the capability put in the history, like a summary, right after the ones it dropped.
        Storing or carrying the conversation keeps them all, and the capability trims or compacts the
        full history again on the next run. That full history is fixed when the run ends, so an edit
        to `all_messages()` after the run doesn't reach it. Otherwise the messages are the same as
        `all_messages()`, including any message a capability added, and edits to it after the run.

        The run sends a stored request and the request you appended after it, like an output tool's
        result and your next prompt, as one request. The conversation keeps them apart, as they
        were stored and appended, so its store gets neither again.
        """
        output = self.output
        return conversation_from_state(
            self._state,
            self._new_message_index,
            messages=list(self.all_messages()),
            deferred_tool_requests=output if isinstance(output, DeferredToolRequests) else None,
        )

    def _conversation_saved(self, revision: str) -> None:
        """Record that a store saved this result's conversation, so its `conversation` continues from the new revision."""
        self._state.conversation_revision = revision
        self._state.conversation_unchecked = False
        self._state.conversation_saved = True

    @property
    def timestamp(self) -> datetime:
        """Return the timestamp of last response."""
        return self.response.timestamp

    @property
    def metadata(self) -> dict[str, Any] | None:
        """Metadata associated with this agent run, if configured."""
        return self._state.metadata

    @property
    def run_id(self) -> str:
        """The unique identifier for the agent run."""
        return self._state.run_id

    @property
    def conversation_id(self) -> str:
        """The unique identifier for the conversation this run belongs to."""
        return self._state.conversation_id


@dataclasses.dataclass(eq=False)
class CompactionRunResult:
    """The result of [`compact_history`][pydantic_ai.agent.AbstractAgent.compact_history]: the compacted history, without an output.

    When no capability compacted the history, [`all_messages()`][pydantic_ai.agent.CompactionRunResult.all_messages] is
    the history it was given and [`compactions`][pydantic_ai.agent.CompactionRunResult.compactions] is empty.
    """

    _: dataclasses.KW_ONLY

    _state: _agent_graph.GraphAgentState = dataclasses.field(repr=False)
    _new_message_index: int = dataclasses.field(repr=False, default=0)
    """Where the messages the run added, like one a hook queued, start in the history, as for `AgentRunResult`."""

    def __repr__(self) -> str:
        return (
            f'{type(self).__name__}(run_id={self.run_id!r}, messages={len(self.all_messages())}, '
            f'compactions={len(self.compactions)})'
        )

    @classmethod
    def _of(cls, run_result: AgentRunResult[Any]) -> CompactionRunResult:
        return cls(
            _state=run_result._state,  # pyright: ignore[reportPrivateUsage]
            _new_message_index=run_result._new_message_index,  # pyright: ignore[reportPrivateUsage]
        )

    def all_messages(self) -> list[_messages.ModelMessage]:
        """The compacted message history, to continue the conversation with in place of the one that was compacted."""
        return self._state.message_history

    def all_messages_json(self) -> bytes:
        """Return all messages from [`all_messages`][pydantic_ai.agent.CompactionRunResult.all_messages] as JSON bytes."""
        return _messages.ModelMessagesTypeAdapter.dump_json(self.all_messages())

    def new_messages(self) -> list[_messages.ModelMessage]:
        """The messages of [`all_messages()`][pydantic_ai.agent.CompactionRunResult.all_messages] that weren't in the history it was given.

        They're the messages the compaction wrote in place of the ones it summarized, which hold the summary, up to
        its record's [`kept_from`][pydantic_ai.messages.CompactionRecord.kept_from], and a message a hook queued
        during the run with [`RunContext.enqueue`][pydantic_ai.tools.RunContext.enqueue], which ends the history.
        Empty when nothing was compacted or queued.
        """
        messages = self.all_messages()
        written = compactions[-1].kept_from if (compactions := self._state.compactions) else 0
        # The messages the run added come after the ones the compaction kept from the history it was given.
        return [*messages[:written], *messages[max(written, self._new_message_index) :]]

    def new_messages_json(self) -> bytes:
        """Return new messages from [`new_messages`][pydantic_ai.agent.CompactionRunResult.new_messages] as JSON bytes."""
        return _messages.ModelMessagesTypeAdapter.dump_json(self.new_messages())

    @property
    def compactions(self) -> list[_messages.CompactionRecord]:
        """The compaction the run kept, if any, as a list like [`AgentRunResult.compactions`][pydantic_ai.agent.AgentRunResult.compactions].

        Its [`CompactionRecord`][pydantic_ai.messages.CompactionRecord] says what the compaction replaced, for
        example to store the conversation's full log. Empty when no capability compacted the history.
        """
        return self._state.compactions

    @property
    def usage(self) -> _usage.RunUsage:
        """The usage of the run: the compaction's, with no request step, plus any usage the run started with."""
        return self._state.usage

    @property
    def metadata(self) -> dict[str, Any] | None:
        """Metadata associated with this run, if configured."""
        return self._state.metadata

    @property
    def run_id(self) -> str:
        """The unique identifier for the run."""
        return self._state.run_id

    @property
    def conversation_id(self) -> str:
        """The unique identifier for the conversation the compacted history belongs to."""
        return self._state.conversation_id


@dataclasses.dataclass(repr=False)
class AgentRunResultEvent(Generic[OutputDataT]):
    """An event indicating the agent run ended and containing the final result of the agent run."""

    result: AgentRunResult[OutputDataT]
    """The result of the run."""

    _: dataclasses.KW_ONLY

    event_kind: Literal['agent_run_result'] = 'agent_run_result'
    """Event type identifier, used as a discriminator."""

    __repr__ = _utils.dataclasses_no_defaults_repr
