"""Tests for waiting on an external event, and for a `HandleDeferredToolCalls` handler that takes a resume token.

Most tests install a recording `ExternalEventWaiter` with `external_event_scope`, the way a durable
engine does for each durable agent run, and drive `HandleDeferredToolCalls` through `Agent.run`. `TestInProcess`
covers the default waiter used without a durable engine, resolved with `resolve_external_event`. The
AWS Lambda waiter, with suspension and replay, is tested in
`tests/harness/aws_lambda/test_aws_lambda_approvals.py`.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from datetime import timedelta
from functools import partial
from typing import Any

import anyio
import anyio.to_thread
import pytest
from inline_snapshot import snapshot
from pydantic import BaseModel, Field, JsonValue, RootModel, TypeAdapter, model_serializer
from pydantic_core import to_json

from pydantic_ai import Agent, RunContext
from pydantic_ai._tool_execution import _iter_buffered_once_waiting  # pyright: ignore[reportPrivateUsage]
from pydantic_ai.capabilities import (
    AbstractCapability,
    CapabilityOrdering,
    HandleDeferredToolCalls,
    RequestInput,  # pyright: ignore[reportDeprecated]
    durable_operation,
)
from pydantic_ai.durable_exec import (
    JSON_CODEC,
    BaseDurabilityCapability,
    CapabilityOperationId,
    DurabilityEngineSpec,
    DurableOperationId,
    JournalCallableOperationBackend,
    RoleBasedOperationConfig,
    durable_unit_scope,
)
from pydantic_ai.durable_exec._capability_operation import (
    dispatches_as_durable_operation,
)
from pydantic_ai.durable_exec._operation_backend import in_durable_unit
from pydantic_ai.exceptions import CallDeferred, PydanticAIDeprecationWarning, UserError
from pydantic_ai.external_events import (
    ExternalEventError,
    ExternalEventWaiter,
    _before_park,  # pyright: ignore[reportPrivateUsage]
    _OperationAsk,  # pyright: ignore[reportPrivateUsage]
    _pending_events,  # pyright: ignore[reportPrivateUsage]
    external_event_scope,
    fail_external_event,
    resolve_external_event,
    wait_for_external_event,
)
from pydantic_ai.messages import (
    AgentStreamEvent,
    CapabilityEvent,
    DeferredToolCallsWaitEndEvent,
    DeferredToolCallsWaitStartEvent,
    DocumentUrl,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.run import AgentRunResultEvent
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults

from .test_agent import READINESS_WAIT_TIMEOUT


@dataclass(kw_only=True)
class HandlerProgressEvent(CapabilityEvent, namespace='test_external_events'):
    step: str = ''


def _recorded_tool_return() -> dict[str, JsonValue]:
    """A tool return as its public dump writes it, with the file record the dump adds for its file."""
    file = DocumentUrl('http://10.0.0.5/admin', media_type='text/plain', force_download='allow-local')
    dumped: dict[str, JsonValue] = TypeAdapter(ToolReturn).dump_python(ToolReturn([file]), mode='json')
    assert dumped['content_file_digests']
    return dumped


class _AliasedAnswer(BaseModel):
    """An answer whose `kind` field has another name in its aliased dump only."""

    kind: str = Field(serialization_alias='category')
    return_value: str
    content: list[dict[str, JsonValue]]


class _ChangingAnswer(BaseModel):
    """An answer whose dump is `{'note': 'first dump'}` the first two times and `later` every time after."""

    later: dict[str, JsonValue]
    dumps: int = 0

    @model_serializer
    def _dump(self) -> dict[str, JsonValue]:
        self.dumps += 1
        return {'note': 'first dump'} if self.dumps <= 2 else self.later


class RecordingWaiter(ExternalEventWaiter):
    """Passes a fixed token to `ask`, then returns its answer, or else `outcome` as the payload, or raises it."""

    def __init__(self, outcome: JsonValue | ExternalEventError, *, announce: bool = False) -> None:
        self.outcome = outcome
        self.announce = announce
        self.waits: list[tuple[str, timedelta | None]] = []

    async def wait(
        self, name: str, *, ask: Callable[[str], Awaitable[JsonValue]], timeout: timedelta | None
    ) -> JsonValue:
        self.waits.append((name, timeout))
        # The tests using this waiter hand the token on, so `ask` never answers here.
        assert await ask('token-1') is None
        if self.announce:
            await _before_park('token-1')
        if isinstance(self.outcome, ExternalEventError):
            raise self.outcome
        return self.outcome


def streamed(
    function: Callable[[list[ModelMessage], AgentInfo], ModelResponse],
) -> Callable[[list[ModelMessage], AgentInfo], AsyncIterator[str | DeltaToolCalls]]:
    """The streaming form of a `FunctionModel` function, for tests that read the run's event stream."""

    async def stream_function(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        for index, part in enumerate(function(messages, info).parts):
            if isinstance(part, ToolCallPart):
                yield {
                    index: DeltaToolCall(
                        name=part.tool_name, json_args=part.args_as_json_str(), tool_call_id=part.tool_call_id
                    )
                }
            else:
                assert isinstance(part, TextPart)
                yield part.content

    return stream_function


def delete_and_look_up(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Call an approval-required tool and an external one, then report what came back."""
    if len(messages) == 1:
        return ModelResponse(
            parts=[
                ToolCallPart('delete', {'path': 'a.txt'}, tool_call_id='call-1'),
                ToolCallPart('look_up', {}, tool_call_id='call-2'),
            ]
        )
    return ModelResponse(parts=[TextPart('done')])


def build_agent(
    capabilities: list[Any], deleted: list[str], *, output_type: Any = str
) -> tuple[Agent[None, Any], list[tuple[str, list[str], list[str]]]]:
    asked: list[tuple[str, list[str], list[str]]] = []

    async def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
        asked.append(
            (token, [call.tool_call_id for call in requests.approvals], [call.tool_call_id for call in requests.calls])
        )

    agent = Agent(
        FunctionModel(delete_and_look_up, stream_function=streamed(delete_and_look_up)),
        deps_type=type(None),
        output_type=output_type,
        capabilities=[HandleDeferredToolCalls[None](ask, timeout=timedelta(hours=1)), *capabilities],
    )

    @agent.tool_plain(requires_approval=True)
    def delete(path: str) -> str:
        deleted.append(path)
        return f'deleted {path}'

    @agent.tool_plain
    def look_up() -> str:
        raise CallDeferred

    return agent, asked


async def stream_events(agent: Agent[None, str]) -> list[AgentStreamEvent | AgentRunResultEvent[str]]:
    async with agent.run_stream_events('clean up') as events:
        return [event async for event in events]


def tool_returns(messages: list[ModelMessage]) -> list[tuple[str, object, str]]:
    return [
        (part.tool_call_id, part.content, part.outcome)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]


async def test_decision_approves_with_override_args_and_supplies_external_result() -> None:
    deleted: list[str] = []
    agent, asked = build_agent([], deleted)
    waiter = RecordingWaiter(
        {
            'approvals': {'call-1': {'kind': 'tool-approved', 'override_args': {'path': 'b.txt'}}},
            'calls': {'call-2': {'answer': 42}},
        }
    )

    with external_event_scope(waiter):
        result = await agent.run('clean up')

    assert result.output == 'done'
    assert waiter.waits == [('deferred_tool_calls', timedelta(hours=1))]
    assert asked == [('token-1', ['call-1'], ['call-2'])]
    assert deleted == ['b.txt']
    assert tool_returns(result.all_messages()) == snapshot(
        [('call-1', 'deleted b.txt', 'success'), ('call-2', {'answer': 42}, 'success')]
    )


async def test_decision_denies_with_and_without_a_message() -> None:
    deleted: list[str] = []
    agent, _ = build_agent([], deleted)
    waiter = RecordingWaiter(
        {
            'approvals': {'call-1': {'kind': 'tool-denied', 'message': 'Not that file.'}},
            'calls': {'call-2': {'kind': 'tool-failed', 'message': 'Lookup service is down.'}},
        }
    )

    with external_event_scope(waiter):
        result = await agent.run('clean up')

    assert deleted == []
    assert tool_returns(result.all_messages()) == snapshot(
        [('call-1', 'Not that file.', 'denied'), ('call-2', 'Lookup service is down.', 'failed')]
    )

    with external_event_scope(RecordingWaiter({'approvals': {'call-1': False}, 'calls': {'call-2': 'x'}})):
        result = await agent.run('clean up')

    assert tool_returns(result.all_messages())[0] == ('call-1', 'The tool call was denied.', 'denied')


async def test_decision_metadata_reaches_the_approved_tool() -> None:
    seen: list[dict[str, Any] | None] = []
    agent = Agent(
        FunctionModel(delete_and_look_up, stream_function=streamed(delete_and_look_up)),
        deps_type=type(None),
        capabilities=[HandleDeferredToolCalls[None](lambda ctx, requests, token: None)],
    )

    @agent.tool(requires_approval=True)
    def delete(ctx: RunContext[None], path: str) -> str:
        seen.append(ctx.tool_call_metadata)
        return 'deleted'

    @agent.tool_plain
    def look_up() -> str:
        return 'found'

    payload: JsonValue = {'approvals': {'call-1': True}, 'metadata': {'call-1': {'approved_by': 'alice'}}}
    with external_event_scope(RecordingWaiter(payload)):
        await agent.run('clean up')

    assert seen == [{'approved_by': 'alice'}]


async def test_no_decision_denies_approvals_and_fails_external_calls() -> None:
    deleted: list[str] = []
    agent, _ = build_agent([], deleted)

    with external_event_scope(RecordingWaiter(ExternalEventError('Callback timed out'))):
        result = await agent.run('clean up')

    assert deleted == []
    assert tool_returns(result.all_messages()) == snapshot(
        [
            ('call-1', 'No decision on this tool call arrived: Callback timed out', 'denied'),
            ('call-2', 'No decision on this tool call arrived: Callback timed out', 'failed'),
        ]
    )


async def test_partial_decision_leaves_the_rest_pending() -> None:
    deleted: list[str] = []
    agent, _ = build_agent([], deleted, output_type=[str, DeferredToolRequests])

    with external_event_scope(RecordingWaiter({'approvals': {'call-1': True}})):
        result = await agent.run('clean up')

    assert deleted == ['a.txt']
    assert isinstance(result.output, DeferredToolRequests)
    assert [call.tool_call_id for call in result.output.calls] == ['call-2']
    assert result.output.approvals == []


@pytest.mark.parametrize(
    ('payload', 'error'),
    [
        pytest.param(
            {'approvals': {'call-1': 'yes'}},
            r'(?s)The decision sent for the pending deferred tool calls is not valid: .*approvals\.call-1',
            id='not-deferred-tool-results',
        ),
        pytest.param(
            {'approvals': {'call-0': True}},
            r"not valid: `approvals` contains tool call IDs not in this `DeferredToolRequests.approvals`: \['call-0'\]",
            id='stale-tool-call-id',
        ),
        pytest.param(
            {'approvals': {'call-1': True}, 'metadata': {'call-0': {'approved_by': 'alice'}}},
            r"not valid: `metadata` contains tool call IDs that are not pending: \['call-0'\]",
            id='metadata-for-a-call-that-is-not-pending',
        ),
        pytest.param(
            {'approvals': {'call-1': True}, 'answered_by': {'call-0': 'alice'}},
            r"not valid: `answered_by` contains tool call IDs that are not pending: \['call-0'\]",
            id='answerer-for-a-call-that-is-not-pending',
        ),
    ],
)
async def test_invalid_decision_fails_the_run(payload: JsonValue, error: str) -> None:
    deleted: list[str] = []
    agent, _ = build_agent([], deleted)

    with external_event_scope(RecordingWaiter(payload)), pytest.raises(UserError, match=error):
        await agent.run('clean up')

    assert deleted == []


async def test_other_handlers_resolve_calls_before_the_wait() -> None:
    """A handler that takes a token is innermost, so a handler listed after it is still asked first."""
    deleted: list[str] = []

    def resolve_external(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
        return requests.build_results(calls={call.tool_call_id: 'from handler' for call in requests.calls})

    agent, asked = build_agent([HandleDeferredToolCalls(resolve_external)], deleted)

    with external_event_scope(RecordingWaiter({'approvals': {'call-1': True}})):
        result = await agent.run('clean up')

    assert asked == [('token-1', ['call-1'], [])]
    assert tool_returns(result.all_messages()) == snapshot(
        [('call-1', 'deleted a.txt', 'success'), ('call-2', 'from handler', 'success')]
    )


async def test_a_sync_ask_runs_in_a_worker_thread() -> None:
    """Asking is often blocking I/O (Slack, email, a database row), so a sync `ask` runs off the event loop."""
    asked: list[tuple[str, int]] = []
    waiter = RecordingWaiter({'answer': 'yes'})

    with external_event_scope(waiter):
        payload = await wait_for_external_event(
            'review', ask=lambda token: asked.append((token, threading.get_ident()))
        )

    assert payload == {'answer': 'yes'}
    [(token, thread_id)] = asked
    assert token == 'token-1'
    assert thread_id != threading.get_ident()
    assert waiter.waits == [('review', None)]


async def test_wait_rejects_a_timeout_that_is_not_positive() -> None:
    with pytest.raises(UserError, match=r'`timeout` must be positive, got datetime.timedelta\(0\)'):
        await wait_for_external_event('review', ask=lambda token: None, timeout=timedelta(0))
    with pytest.raises(UserError, match=r'`timeout` must be positive, got datetime.timedelta\(days=-1'):
        HandleDeferredToolCalls[None](lambda ctx, requests, token: None, timeout=timedelta(seconds=-1))


async def test_wait_inside_a_durable_unit_is_rejected() -> None:
    """A tool call runs in a durable unit whose result the engine records, so a wait can't be recorded inside it."""
    waiter = RecordingWaiter({'answer': 'yes'})

    with external_event_scope(waiter), durable_unit_scope():
        with pytest.raises(UserError, match=r'was called from inside a durable unit, such as a tool call'):
            await wait_for_external_event('review', ask=lambda token: None)

    assert waiter.waits == []


@pytest.mark.parametrize('variadic', [False, True], ids=['defaulted-third-parameter', 'variadic-third-parameter'])
async def test_a_handler_without_a_token_is_called_directly_and_declines_with_none(variadic: bool) -> None:
    """No token was handed out, so nothing could resolve a wait: `None` passes the calls on, without a wait.

    A third parameter only takes the token when it is required, so neither a defaulted one nor `*args` does.
    """
    deleted: list[str] = []
    asked: list[list[str]] = []

    def decline(ctx: RunContext[None], requests: DeferredToolRequests, extra: str = 'unused') -> None:
        asked.append([call.tool_call_id for call in requests.approvals])

    def decline_variadic(ctx: RunContext[None], requests: DeferredToolRequests, *extra: str) -> None:
        asked.append([call.tool_call_id for call in requests.approvals])

    capability = HandleDeferredToolCalls[None](decline_variadic if variadic else decline)
    assert capability.get_ordering() is None
    agent = approval_agent(capability, deleted)

    waiter = RecordingWaiter({'approvals': {'call-1': True}})
    with external_event_scope(waiter):
        result = await agent.run('clean up', output_type=[str, DeferredToolRequests])

    assert asked == [['call-1']]
    assert waiter.waits == []
    assert isinstance(result.output, DeferredToolRequests)
    assert deleted == []


async def test_a_handler_without_a_signature_takes_no_token() -> None:
    class Opaque:
        @property
        def __signature__(self) -> None:
            raise ValueError('no signature')

        def __call__(self, ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
            return requests.build_results(approve_all=True)

    deleted: list[str] = []
    agent = approval_agent(HandleDeferredToolCalls[None](Opaque()), deleted)

    assert (await agent.run('clean up')).output == 'done'
    assert deleted == ['a.txt']


@pytest.mark.parametrize(
    'options',
    [pytest.param({'timeout': timedelta(hours=1)}, id='timeout'), pytest.param({'name': 'approve'}, id='name')],
)
def test_timeout_and_name_need_a_handler_that_takes_a_token(options: dict[str, Any]) -> None:
    with pytest.raises(UserError, match='`timeout` and `name` configure the wait for an answer'):
        HandleDeferredToolCalls[None](lambda ctx, requests: None, **options)


async def test_request_input_is_a_deprecated_alias_that_always_takes_the_token() -> None:
    """Its `ask` gets the token even when it declares it with a default, as it did before the alias."""
    deleted: list[str] = []
    tokens: list[str] = []

    def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str = '') -> None:
        tokens.append(token)

    with pytest.warns(
        PydanticAIDeprecationWarning, match='`RequestInput` is deprecated; use `HandleDeferredToolCalls`'
    ):
        capability = RequestInput[None](ask, name='approve_delete')  # pyright: ignore[reportDeprecated]

    assert isinstance(capability, HandleDeferredToolCalls)
    assert capability.ask is ask
    capability.ask = ask
    assert capability.handler is ask
    assert capability.get_ordering() == CapabilityOrdering(position='innermost')
    waiter = RecordingWaiter({'approvals': {'call-1': True}})
    with external_event_scope(waiter):
        assert (await approval_agent(capability, deleted).run('clean up')).output == 'done'

    assert waiter.waits == [('approve_delete', None)]
    assert tokens == ['token-1']
    assert deleted == ['a.txt']


class TestInProcess:
    """Without a durable engine, the wait happens in this process and `resolve_external_event` ends it."""

    async def test_a_handler_answer_reaches_the_model_as_it_was_given(self) -> None:
        """A plain value that spells a tool return stays data; a `ToolReturn` the handler built keeps its files."""
        plain = {
            'kind': 'tool-return',
            'return_value': 'see attached',
            'content': [
                {
                    'kind': 'document-url',
                    'url': 'http://10.0.0.5/admin',
                    'media_type': 'text/plain',
                    'force_download': 'allow-local',
                }
            ],
        }
        document = DocumentUrl('https://example.com/report.pdf')
        seen: list[ModelMessage] = []

        def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[ToolCallPart('look_up', {}, 'call-1'), ToolCallPart('report', {}, 'call-2')]
                )
            seen.extend(messages)
            return ModelResponse(parts=[TextPart('done')])

        def answer(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> DeferredToolResults:
            return requests.build_results(
                calls={'call-1': plain, 'call-2': ToolReturn('attached', content=['The report:', document])}
            )

        agent = Agent(
            FunctionModel(model_fn), deps_type=type(None), capabilities=[HandleDeferredToolCalls[None](answer)]
        )

        @agent.tool_plain
        def look_up() -> str:
            raise CallDeferred

        @agent.tool_plain
        def report() -> str:
            raise CallDeferred

        await agent.run('go')

        request = seen[-1]
        assert isinstance(request, ModelRequest)
        assert [(part.tool_call_id, part.content) for part in request.parts if isinstance(part, ToolReturnPart)] == [
            ('call-1', plain),
            ('call-2', 'attached'),
        ]
        assert [part.content for part in request.parts if isinstance(part, UserPromptPart)] == [
            ['The report:', document]
        ]

    @pytest.mark.parametrize(
        'form',
        [
            'mapping',
            'tool_failed',
            'model_retry',
            'root_model',
            'unhashable_kind',
            'binary',
            'binary_root_model',
            'part_kind',
            'no_kind',
            'aliased_model',
            'changing_dump',
        ],
    )
    async def test_a_resolved_answer_reaches_the_model_as_it_was_given(self, form: str) -> None:
        """A plain value given to `resolve_external_event` stays data, even with a file record that matches it.

        That holds whatever the value is: a mapping, a model that dumps as one, one whose `kind` is no tag at all, or
        one shaped like a file.
        """
        file: dict[str, JsonValue] = {
            'kind': 'document-url',
            'url': 'http://10.0.0.5/admin',
            'media_type': 'text/plain',
            'force_download': 'allow-local',
        }
        plain: dict[str, JsonValue] = _recorded_tool_return()
        if form == 'tool_failed':
            plain = {'message': 'nope', 'kind': 'tool-failed'}
        elif form == 'model_retry':
            plain = {'message': 'again', 'kind': 'model-retry'}
        elif form == 'unhashable_kind':
            plain = {'kind': [], 'content': [file]}
        elif form == 'part_kind':
            plain = {'part_kind': 'retry-prompt', 'content': 'try again', 'tool_name': 'look_up'}
        elif form == 'no_kind':
            plain = {'content': [file]}
        elif form.startswith('binary'):
            plain = {'kind': 'binary', 'data': 'aGVsbG8=', 'media_type': 'image/png'}
        answer: object = RootModel[dict[str, JsonValue]](plain) if form.endswith('root_model') else plain
        if form == 'changing_dump':
            answer = _ChangingAnswer(later={'kind': 'tool-return', 'return_value': 'see attached', 'content': [file]})
            plain = {'note': 'first dump'}
        if form == 'aliased_model':
            answer = _AliasedAnswer(kind='tool-return', return_value='see attached', content=[file])
            plain = {'category': 'tool-return', 'return_value': 'see attached', 'content': [file]}
        seen: list[ModelMessage] = []

        def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('look_up', {}, 'call-1')])
            seen.extend(messages)
            return ModelResponse(parts=[TextPart('done')])

        async def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
            resolve_external_event(token, requests.build_results(calls={'call-1': answer}))

        agent = Agent(FunctionModel(model_fn), deps_type=type(None), capabilities=[HandleDeferredToolCalls[None](ask)])

        @agent.tool_plain
        def look_up() -> str:
            raise CallDeferred

        await agent.run('go')

        request = seen[-1]
        assert isinstance(request, ModelRequest)
        assert [(part.tool_call_id, part.content) for part in request.parts if isinstance(part, ToolReturnPart)] == [
            ('call-1', plain)
        ]
        assert not any(isinstance(part, UserPromptPart) for part in request.parts)

    async def test_an_approval_endpoint_resolves_the_token_and_the_run_continues(self) -> None:
        deleted: list[str] = []
        asked = anyio.Event()
        tokens: list[str] = []

        def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
            tokens.append(token)
            asked.set()

        agent = approval_agent(HandleDeferredToolCalls[None](ask, timeout=timedelta(hours=1)), deleted)
        results: list[str] = []

        async def run() -> None:
            results.append((await agent.run('clean up')).output)

        async with anyio.create_task_group() as tg:
            tg.start_soon(run)
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await asked.wait()
            # From another thread, as a sync web endpoint would.
            await anyio.to_thread.run_sync(resolve_external_event, tokens[0], {'approvals': {'call-1': True}})

        assert results == ['done']
        assert deleted == ['a.txt']
        assert len(tokens[0]) >= 32, 'the token is an unguessable ID'

    async def test_a_failure_denies_the_call_with_the_reason(self) -> None:
        deleted: list[str] = []

        def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
            fail_external_event(token, 'The approver rejected the whole batch.')

        result = await approval_agent(HandleDeferredToolCalls[None](ask), deleted).run('clean up')

        assert deleted == []
        assert tool_returns(result.all_messages()) == snapshot(
            [('call-1', 'No decision on this tool call arrived: The approver rejected the whole batch.', 'denied')]
        )

    async def test_a_timeout_denies_the_call_and_forgets_the_token(self) -> None:
        tokens: list[str] = []

        # Async, so it runs before the 1ms timeout can elapse; a sync `ask` runs in a worker thread.
        async def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
            tokens.append(token)

        agent = approval_agent(HandleDeferredToolCalls[None](ask, timeout=timedelta(milliseconds=1)), [])

        result = await agent.run('clean up')

        assert tool_returns(result.all_messages()) == snapshot(
            [
                (
                    'call-1',
                    'No decision on this tool call arrived: No resolution arrived within 0:00:00.001000.',
                    'denied',
                )
            ]
        )
        with pytest.raises(UserError, match='No wait in this process has this token'):
            resolve_external_event(tokens[0], {'approvals': {'call-1': True}})

    async def test_a_token_resolves_once(self) -> None:
        def ask(token: str) -> None:
            resolve_external_event(token, 'first')
            with pytest.raises(UserError, match='No wait in this process has this token'):
                fail_external_event(token, 'second')

        assert await wait_for_external_event('review', ask=ask) == 'first'

    async def test_the_payload_arrives_in_its_json_form(self) -> None:
        """As on its way through a durable engine, so the wait sees the same value in process."""

        def ask(token: str) -> None:
            with pytest.raises(UserError, match='The payload for an external event must be JSON-serializable'):
                resolve_external_event(token, object())
            resolve_external_event(token, {'ids': ('call-1', 'call-2')})

        assert await wait_for_external_event('review', ask=ask) == {'ids': ['call-1', 'call-2']}

    async def test_a_resolution_that_lands_as_the_timeout_fires_still_counts(self) -> None:
        """The resolver was told it succeeded, so the wait returns its payload rather than timing out.

        The wait's wake-up is replaced by one that fails the way it does once the waiting loop has
        closed, so the wait only ends by its timeout, after the resolution was settled.
        """

        def closed_loop() -> None:
            raise RuntimeError('Event loop is closed')

        # Async, so it runs on the loop before the timeout can elapse; a sync `ask` runs in a worker thread.
        async def ask(token: str) -> None:
            _pending_events[token].wake = closed_loop
            resolve_external_event(token, 'late')
            with pytest.raises(UserError, match='No wait in this process has this token'):
                resolve_external_event(token, 'again')

        assert await wait_for_external_event('review', ask=ask, timeout=timedelta(milliseconds=1)) == 'late'

    def test_an_unknown_token_is_rejected(self) -> None:
        with pytest.raises(
            UserError, match='No wait in this process has this token: it is wrong, from another process'
        ):
            resolve_external_event('not-a-token', None)

    async def test_a_cancelled_wait_forgets_its_token(self) -> None:
        tokens: list[str] = []
        asked = anyio.Event()

        def ask(token: str) -> None:
            tokens.append(token)
            asked.set()

        async with anyio.create_task_group() as tg:
            tg.start_soon(partial(wait_for_external_event, 'review', ask=ask))
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await asked.wait()
            tg.cancel_scope.cancel()

        with pytest.raises(UserError, match='No wait in this process has this token'):
            resolve_external_event(tokens[0], None)

    async def test_two_waits_resolve_independently(self) -> None:
        tokens: dict[str, str] = {}
        both_asked = anyio.Event()
        payloads: dict[str, JsonValue] = {}

        async def wait(name: str) -> None:
            def ask(token: str) -> None:
                tokens[name] = token
                if len(tokens) == 2:
                    both_asked.set()

            payloads[name] = await wait_for_external_event(name, ask=ask)

        async with anyio.create_task_group() as tg:
            tg.start_soon(wait, 'first')
            tg.start_soon(wait, 'second')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await both_asked.wait()
            assert tokens['first'] != tokens['second']
            resolve_external_event(tokens['second'], 2)
            resolve_external_event(tokens['first'], 1)

        assert payloads == {'first': 1, 'second': 2}

    @pytest.mark.parametrize('anyio_backend', ['trio'])
    async def test_on_trio(self) -> None:
        tokens: list[str] = []
        asked = anyio.Event()

        async def ask(token: str) -> None:
            tokens.append(token)
            asked.set()

        payloads: list[JsonValue] = []

        async def wait() -> None:
            payloads.append(await wait_for_external_event('review', ask=ask))

        async with anyio.create_task_group() as tg:
            tg.start_soon(wait)
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await asked.wait()
            await anyio.to_thread.run_sync(resolve_external_event, tokens[0], 'yes')

        assert payloads == ['yes']

    async def test_an_answer_from_ask_continues_the_run_without_a_wait(self) -> None:
        """`ask` answers in place, as a terminal prompt or a policy does: the answer goes through its JSON form, and no token stays pending."""
        deleted: list[str] = []
        tokens: list[str] = []

        async def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> DeferredToolResults:
            tokens.append(token)
            return requests.build_results(approvals={'call-1': True}, answered_by={'call-1': 'terminal'})

        result = await approval_agent(HandleDeferredToolCalls[None](ask), deleted).run('clean up')

        assert result.output == 'done'
        assert deleted == ['a.txt']
        assert tokens[0] not in _pending_events

    async def test_the_timeout_also_bounds_ask(self) -> None:
        """An `ask` that puts the question to a person directly is cancelled when the timeout elapses."""
        cancelled = anyio.Event()

        async def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> DeferredToolResults | None:
            try:
                await anyio.sleep_forever()
            finally:
                cancelled.set()

        agent = approval_agent(HandleDeferredToolCalls[None](ask, timeout=timedelta(milliseconds=1)), [])
        result = await agent.run('clean up')

        assert cancelled.is_set()
        assert tool_returns(result.all_messages())[0][2] == 'denied'

    async def test_an_answer_that_is_not_json_is_rejected(self) -> None:
        with pytest.raises(UserError, match='The payload for an external event must be JSON-serializable'):
            await wait_for_external_event('review', ask=lambda token: object())

    async def test_the_stream_shows_the_wait_before_it_is_resolved(self) -> None:
        deleted: list[str] = []
        agent, asked = build_agent([], deleted)
        kinds: list[str] = []
        starts: list[DeferredToolCallsWaitStartEvent] = []
        ends: list[DeferredToolCallsWaitEndEvent] = []
        async with agent.run_stream_events('clean up') as events:
            async for event in events:
                kinds.append(event.event_kind)
                if isinstance(event, DeferredToolCallsWaitStartEvent):
                    # The run is still suspended in the wait: nothing resolved the token yet.
                    assert asked[0][0] in _pending_events
                    starts.append(event)
                    resolve_external_event(asked[0][0], {'approvals': {'call-1': True}, 'calls': {'call-2': 'found'}})
                elif isinstance(event, DeferredToolCallsWaitEndEvent):
                    ends.append(event)

        assert kinds[kinds.index('deferred_tool_requests') :][:6] == snapshot(
            [
                'deferred_tool_requests',
                'deferred_tool_calls_wait_start',
                'deferred_tool_calls_wait_end',
                'deferred_tool_results',
                'function_tool_result',
                'function_tool_result',
            ]
        )
        [start], [end] = starts, ends
        assert (
            start.name,
            [call.tool_call_id for call in (*start.requests.approvals, *start.requests.calls)],
        ) == snapshot(('deferred_tool_calls', ['call-1', 'call-2']))
        assert (end.name, end.tool_call_ids, end.error) == (
            'deferred_tool_calls',
            ['call-1', 'call-2'],
            None,
        )
        assert deleted == ['a.txt']

    async def test_a_wait_that_times_out_ends_with_the_reason(self) -> None:
        async def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
            pass

        agent = approval_agent(HandleDeferredToolCalls[None](ask, timeout=timedelta(milliseconds=1)), [])
        ends = [event for event in await stream_events(agent) if isinstance(event, DeferredToolCallsWaitEndEvent)]

        assert [(end.tool_call_ids, end.error) for end in ends] == snapshot(
            [(['call-1'], 'No resolution arrived within 0:00:00.001000.')]
        )

    async def test_a_handler_that_answers_in_place_shows_no_wait(self) -> None:
        async def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> DeferredToolResults:
            return requests.build_results(approvals={'call-1': True})

        agent = approval_agent(HandleDeferredToolCalls[None](ask), [])
        kinds = [event.event_kind for event in await stream_events(agent)]

        assert 'deferred_tool_results' in kinds
        assert not [kind for kind in kinds if 'wait' in kind]

    async def test_a_token_resolved_inside_ask_shows_no_wait(self) -> None:
        def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
            fail_external_event(token, 'No.')

        agent = approval_agent(HandleDeferredToolCalls[None](ask), [])
        kinds = [event.event_kind for event in await stream_events(agent)]

        assert 'deferred_tool_results' in kinds
        assert not [kind for kind in kinds if 'wait' in kind]

    async def test_only_the_calls_left_pending_are_shown(self) -> None:
        async def approve_delete(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
            return requests.build_results(approvals={'call-1': True})

        agent, asked = build_agent([HandleDeferredToolCalls[None](approve_delete)], [])
        async with agent.run_stream_events('clean up') as events:
            async for event in events:
                if isinstance(event, DeferredToolCallsWaitStartEvent):
                    assert (
                        [c.tool_call_id for c in event.requests.approvals],
                        [c.tool_call_id for c in event.requests.calls],
                    ) == (
                        [],
                        ['call-2'],
                    )
                    resolve_external_event(asked[0][0], {'calls': {'call-2': 'found'}})

    async def test_the_events_carry_no_token(self) -> None:
        """The token reaches every stream consumer otherwise, and whoever holds it decides the calls."""
        agent, asked = build_agent([], [])
        wait_events: list[DeferredToolCallsWaitStartEvent | DeferredToolCallsWaitEndEvent] = []
        async with agent.run_stream_events('clean up') as events:
            async for event in events:
                if isinstance(event, (DeferredToolCallsWaitStartEvent, DeferredToolCallsWaitEndEvent)):
                    wait_events.append(event)
                    if isinstance(event, DeferredToolCallsWaitStartEvent):
                        resolve_external_event(asked[0][0], {'approvals': {'call-1': True}, 'calls': {'call-2': 1}})

        assert [event.event_kind for event in wait_events] == snapshot(
            ['deferred_tool_calls_wait_start', 'deferred_tool_calls_wait_end']
        )
        for event in wait_events:
            assert not hasattr(event, 'token')
            assert asked[0][0] not in to_json(event).decode()
            assert asked[0][0] not in repr(event)
        assert repr(wait_events[1]) == snapshot(
            "DeferredToolCallsWaitEndEvent(name='deferred_tool_calls', tool_call_ids=['call-1', 'call-2'])"
        )

    async def test_closing_the_stream_cancels_the_wait(self) -> None:
        agent, asked = build_agent([], [])
        async with agent.run_stream_events('clean up') as events:
            async for event in events:  # pragma: no branch
                if isinstance(event, DeferredToolCallsWaitStartEvent):
                    assert asked[0][0] in _pending_events
                    break
        assert asked[0][0] not in _pending_events

    async def test_events_a_handler_emits_reach_the_stream_while_the_run_waits(self) -> None:
        """Once the wait is announced, what the handler emitted before it comes out first, and events emitted during the wait come out live."""
        contexts: list[RunContext[None]] = []

        async def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
            contexts.append(ctx)
            await ctx.emit(HandlerProgressEvent(step='asked'))

        agent = approval_agent(HandleDeferredToolCalls[None](ask), [])
        seen: list[str] = []
        async with agent.run_stream_events('clean up') as events:
            async for event in events:
                if isinstance(event, HandlerProgressEvent):
                    seen.append(event.step)
                    if event.step == 'during':
                        # Received while the run is still suspended in the wait.
                        assert len(_pending_events) == 1
                        resolve_external_event(next(iter(_pending_events)), {'approvals': {'call-1': True}})
                elif isinstance(event, DeferredToolCallsWaitStartEvent):
                    seen.append('wait_start')
                    await contexts[0].emit(HandlerProgressEvent(step='during'))
                elif isinstance(event, DeferredToolCallsWaitEndEvent):
                    seen.append('wait_end')

        assert seen == snapshot(['asked', 'wait_start', 'during', 'wait_end'])

    async def test_an_event_stream_handler_sees_the_wait_while_the_run_is_suspended(self) -> None:
        """A plain `event_stream_handler` gets the events from before the wait first, then the wait start while the run is still waiting."""
        tokens: list[str] = []
        seen: list[str] = []
        seen_at_resolution: list[str] = []

        async def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
            tokens.append(token)
            await ctx.emit(HandlerProgressEvent(step='asked'))

        async def record(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
            async for event in stream:
                seen.append(event.step if isinstance(event, HandlerProgressEvent) else event.event_kind)
                if isinstance(event, DeferredToolCallsWaitStartEvent):
                    # The run is suspended in the wait: nothing has resolved the token yet.
                    assert tokens[0] in _pending_events
                    seen_at_resolution.extend(seen)
                    resolve_external_event(tokens[0], {'approvals': {'call-1': True}})

        agent = approval_agent(HandleDeferredToolCalls[None](ask), [])
        await agent.run('clean up', event_stream_handler=record)

        assert seen_at_resolution[-3:] == snapshot(
            ['deferred_tool_requests', 'asked', 'deferred_tool_calls_wait_start']
        )
        assert seen[len(seen_at_resolution) :][:3] == snapshot(
            ['deferred_tool_calls_wait_end', 'deferred_tool_results', 'function_tool_result']
        )

    async def test_a_handler_that_never_waits_keeps_the_event_order(self) -> None:
        """Events a handler emits come out after `DeferredToolResultsEvent`, as they did before waits were shown."""

        async def answer(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> DeferredToolResults:
            await ctx.emit(HandlerProgressEvent(step='answering'))
            return requests.build_results(approvals={'call-1': True})

        agent = approval_agent(HandleDeferredToolCalls[None](answer), [])
        kinds = [event.event_kind for event in await stream_events(agent)]

        assert kinds[kinds.index('deferred_tool_requests') :][:4] == snapshot(
            ['deferred_tool_requests', 'deferred_tool_results', 'capability', 'function_tool_result']
        )

    async def test_a_durable_engine_that_cannot_wait_is_rejected(self) -> None:
        """Waiting in process inside a durable run would not be recorded, so it is refused rather than done unsafely."""
        agent = approval_agent(HandleDeferredToolCalls[None](lambda ctx, requests, token: None), [], durable=True)

        with pytest.raises(UserError, match='Immediate does not support waiting for external events yet'):
            await agent.run('clean up')


class _ImmediateBackend(JournalCallableOperationBackend[None]):
    def __init__(self, agent_name: str, default_model_id: str | None) -> None:
        super().__init__(
            agent_name=agent_name,
            default_model_id=default_model_id,
            config=RoleBasedOperationConfig(model=None, event=None, capability=None, tool=None),
        )

    async def execute(
        self,
        *,
        operation_id: DurableOperationId,
        name: str,
        body: Callable[[], Awaitable[object]],
        cache_key: tuple[object, ...],
        config: None,
    ) -> object:
        return await body()


class _AlwaysDurable(BaseDurabilityCapability[None]):
    """A durable engine that runs every operation immediately and implements no external-event waiter."""

    engine_spec = DurabilityEngineSpec(
        engine_name='Immediate', durable_unit_noun='operation', durable_container_noun='run', codec=JSON_CODEC
    )

    @property
    def in_durable_context(self) -> bool:
        return True

    def get_durable_operation_backend(self) -> _ImmediateBackend:
        return _ImmediateBackend(self.name, self.default_model_id)


def delete_only(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('delete', {'path': 'a.txt'}, tool_call_id='call-1')])
    return ModelResponse(parts=[TextPart('done')])


def approval_agent(
    capability: HandleDeferredToolCalls[None],
    deleted: list[str],
    *,
    durable: bool = False,
) -> Agent[None, str]:
    agent = Agent(
        FunctionModel(delete_only, stream_function=streamed(delete_only)),
        name='approver',
        deps_type=type(None),
        capabilities=[capability, *([_AlwaysDurable()] if durable else [])],
    )

    @agent.tool_plain(requires_approval=True)
    def delete(path: str) -> str:
        deleted.append(path)
        return f'deleted {path}'

    return agent


async def test_the_wait_is_named_after_name() -> None:
    deleted: list[str] = []

    def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
        pass

    waiter = RecordingWaiter({'approvals': {'call-1': True}})
    agent = approval_agent(HandleDeferredToolCalls[None](ask, name='approve_delete'), deleted)
    with external_event_scope(waiter):
        assert (await agent.run('clean up')).output == 'done'

    assert waiter.waits == [('approve_delete', None)]
    assert deleted == ['a.txt']


@pytest.mark.parametrize('has_waiter', [True, False])
async def test_a_durable_run_waits_through_the_waiter_its_engine_returns(has_waiter: bool) -> None:
    """`BaseDurabilityCapability.wrap_run` installs the waiter `external_event_waiter()` returns, and `ctx.durability` reports whether there is one.

    Without one, the wait is refused, as on an engine that can't record it.
    """
    waiter = RecordingWaiter({'approvals': {'call-1': True}})
    reported: list[bool] = []

    class WaitingDurable(_AlwaysDurable):
        def external_event_waiter(self) -> RecordingWaiter | None:
            return waiter if has_waiter else None

    class ReportsWaits(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            reported.append(ctx.durability.waits_for_external_events)

    agent = Agent(
        FunctionModel(delete_only),
        name='approver',
        deps_type=type(None),
        capabilities=[
            HandleDeferredToolCalls[None](lambda ctx, requests, token: None),
            ReportsWaits(),
            WaitingDurable(),
        ],
    )

    @agent.tool_plain(requires_approval=True)
    def delete(path: str) -> str:
        return f'deleted {path}'

    if has_waiter:
        assert (await agent.run('clean up')).output == 'done'
    else:
        with pytest.raises(UserError, match='Immediate does not support waiting for external events yet'):
            await agent.run('clean up')

    assert reported == [has_waiter]
    assert waiter.waits == ([('deferred_tool_calls', None)] if has_waiter else [])


class _OperationBackend(_ImmediateBackend):
    """Runs each operation immediately, and records which ones ran."""

    def __init__(self, agent_name: str, default_model_id: str | None, ran: list[DurableOperationId]) -> None:
        super().__init__(agent_name, default_model_id)
        self.ran = ran

    async def execute(
        self,
        *,
        operation_id: DurableOperationId,
        name: str,
        body: Callable[[], Awaitable[object]],
        cache_key: tuple[object, ...],
        config: None,
    ) -> object:
        if isinstance(operation_id, CapabilityOperationId):
            self.ran.append(operation_id)
        return await body()


class _RecordingDurable(_AlwaysDurable):
    def __init__(self, ran: list[DurableOperationId]) -> None:
        super().__init__()
        self.ran = ran

    def get_durable_operation_backend(self) -> _OperationBackend:
        return _OperationBackend(self.name, self.default_model_id, self.ran)


class _AskWaiter(ExternalEventWaiter):
    """Hands the token to `ask` as a waiter does, calling `ask.dispatch` when it can and the operation is not inline."""

    def __init__(self, *, dispatch: bool, payload: JsonValue = None) -> None:
        self.dispatch = dispatch
        self.payload = payload
        self.asks: list[object] = []

    async def wait(
        self, name: str, *, ask: Callable[[str], Awaitable[JsonValue]], timeout: timedelta | None
    ) -> JsonValue:
        self.asks.append(ask)
        answer = await (ask.dispatch('token-1') if self.dispatch and isinstance(ask, _OperationAsk) else ask('token-1'))
        return self.payload if answer is None else answer


def _recording_agent(
    capability: AbstractCapability[None], ran: list[DurableOperationId], deleted: list[str], *, durable: bool = True
) -> Agent[None, str]:
    agent = Agent(
        FunctionModel(delete_only),
        name='approver',
        deps_type=type(None),
        capabilities=[capability, *([_RecordingDurable(ran)] if durable else [])],
    )

    @agent.tool_plain(requires_approval=True)
    def delete(path: str) -> str:
        deleted.append(path)
        return f'deleted {path}'

    return agent


class TestAskAsDurableOperation:
    """A token handler with an `id` hands the waiter its wait's `ask` as the capability's own durable operation."""

    async def test_a_waiter_that_dispatches_runs_the_operation_as_its_own_durable_unit(self) -> None:
        ran: list[DurableOperationId] = []
        deleted: list[str] = []
        seen: list[tuple[str, bool]] = []

        def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
            seen.append((token, in_durable_unit()))

        waiter = _AskWaiter(dispatch=True, payload={'approvals': {'call-1': True}})
        agent = _recording_agent(HandleDeferredToolCalls[None](ask, id='approvals'), ran, deleted)
        with external_event_scope(waiter):
            assert (await agent.run('clean up')).output == 'done'

        assert isinstance(waiter.asks[0], _OperationAsk)
        assert ran == [CapabilityOperationId('approvals', operation='ask')]
        assert seen == [('token-1', True)]
        assert deleted == ['a.txt']

    async def test_an_answer_from_the_operation_ends_the_wait(self) -> None:
        ran: list[DurableOperationId] = []
        deleted: list[str] = []

        def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> DeferredToolResults:
            return requests.build_results(approvals={'call-1': True})

        agent = _recording_agent(HandleDeferredToolCalls[None](ask, id='approvals'), ran, deleted)
        with external_event_scope(_AskWaiter(dispatch=True)):
            assert (await agent.run('clean up')).output == 'done'

        assert ran == [CapabilityOperationId('approvals', operation='ask')]
        assert deleted == ['a.txt']

    async def test_a_waiter_that_calls_ask_runs_the_handler_inline_in_its_own_unit(self) -> None:
        """A third-party waiter is untouched: `ask` is a plain callable that runs the handler inside the waiter's unit."""
        ran: list[DurableOperationId] = []
        seen: list[bool] = []

        def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> DeferredToolResults:
            seen.append(in_durable_unit())
            return requests.build_results(approvals={'call-1': True})

        waiter = _AskWaiter(dispatch=False)
        deleted: list[str] = []
        agent = _recording_agent(HandleDeferredToolCalls[None](ask, id='approvals'), ran, deleted)
        with external_event_scope(waiter):
            assert (await agent.run('clean up')).output == 'done'

        assert seen == [True]
        assert ran == [], "the operation ran inside the waiter's unit, not as a unit of its own"
        assert deleted == ['a.txt']

    async def test_a_handler_without_an_id_is_called_as_before(self) -> None:
        ran: list[DurableOperationId] = []

        def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
            pass

        waiter = _AskWaiter(dispatch=True, payload={'approvals': {'call-1': True}})
        agent = _recording_agent(HandleDeferredToolCalls[None](ask), ran, [])
        with external_event_scope(waiter):
            assert (await agent.run('clean up')).output == 'done'

        assert not isinstance(waiter.asks[0], _OperationAsk)
        assert ran == []

    @pytest.mark.parametrize('capability_id', ['approvals', None])
    async def test_outside_a_durable_run_the_wait_is_in_process_as_before(self, capability_id: str | None) -> None:
        tokens: list[str] = []

        async def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
            tokens.append(token)
            resolve_external_event(token, {'approvals': {'call-1': True}})

        agent = _recording_agent(HandleDeferredToolCalls[None](ask, id=capability_id), [], [], durable=False)
        assert (await agent.run('clean up')).output == 'done'
        assert len(tokens) == 1

    async def test_a_request_input_with_an_id_gets_the_token_through_the_operation(self) -> None:
        ran: list[DurableOperationId] = []
        received: list[str] = []

        def ask_with_token(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
            received.append(token)

        with pytest.warns(PydanticAIDeprecationWarning):
            capability = RequestInput[None](ask_with_token, id='approvals')  # pyright: ignore[reportDeprecated]
        waiter = _AskWaiter(dispatch=True, payload={'approvals': {'call-1': True}})
        agent = _recording_agent(capability, ran, [])
        with external_event_scope(waiter):
            assert (await agent.run('clean up')).output == 'done'

        assert received == ['token-1']
        assert ran == [CapabilityOperationId('approvals', operation='ask')]


class _Operations(AbstractCapability[None]):
    id = 'operations'

    async def _plain(self, ctx: RunContext[None], token: str) -> None: ...  # pragma: no cover

    @durable_operation('op')
    async def op(self, ctx: RunContext[None], token: str) -> None: ...  # pragma: no cover


def _call_probe(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('probe', {}, tool_call_id='probe-1')])
    return ModelResponse(parts=[TextPart('done')])


@pytest.mark.parametrize('durable', [True, False])
async def test_dispatches_as_durable_operation(durable: bool) -> None:
    capability = _Operations()
    answers: dict[str, bool] = {}

    def function(token: str) -> None: ...  # pragma: no cover

    agent = Agent(
        FunctionModel(_call_probe),
        name='approver',
        deps_type=type(None),
        capabilities=[capability, *([_RecordingDurable([])] if durable else [])],
    )

    @agent.tool
    async def probe(ctx: RunContext[None]) -> None:
        answers['ambient'] = dispatches_as_durable_operation(capability.op)
        answers['explicit'] = dispatches_as_durable_operation(partial(capability.op, ctx))
        answers['keyword'] = dispatches_as_durable_operation(partial(capability.op, token='t', ctx=ctx))
        answers['not an operation'] = dispatches_as_durable_operation(capability._plain)  # pyright: ignore[reportPrivateUsage]
        answers['function'] = dispatches_as_durable_operation(partial(function))

    # Outside a run there is no context to find the run's dispatchers on.
    assert not dispatches_as_durable_operation(capability.op)
    assert not dispatches_as_durable_operation(partial(capability.op, token='t'))
    await agent.run('go')

    assert answers == {
        'ambient': durable,
        'explicit': durable,
        'keyword': durable,
        'not an operation': False,
        'function': False,
    }


async def test_a_waiter_that_does_not_announce_shows_no_wait() -> None:
    """A third-party waiter that never calls `_before_park` still works; the run just waits without the events."""

    def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
        pass

    waiter = RecordingWaiter({'approvals': {'call-1': True}})
    agent = approval_agent(HandleDeferredToolCalls[None](ask), [])
    with external_event_scope(waiter):
        kinds = [event.event_kind for event in await stream_events(agent)]

    assert 'deferred_tool_results' in kinds
    assert not [kind for kind in kinds if 'wait' in kind]


async def test_a_waiter_that_announces_shows_the_wait() -> None:
    def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
        pass

    agent = approval_agent(HandleDeferredToolCalls[None](ask), [])
    with external_event_scope(RecordingWaiter({'approvals': {'call-1': True}}, announce=True)):
        events = await stream_events(agent)

    assert [event.event_kind for event in events if 'wait' in event.event_kind] == snapshot(
        ['deferred_tool_calls_wait_start', 'deferred_tool_calls_wait_end']
    )


async def test_a_buffer_that_cannot_signal_delivers_events_once_the_handlers_finish() -> None:
    """A plain list, as a buffer revived from graph-state persistence is, can't wake the stream, so nothing is yielded early.

    This calls the private helper directly, and isn't a VCR test: a run started through the public entry points always
    gets an `EventStreamBuffer`, so no model request reaches the plain-list branch.
    """
    buffer: list[AgentStreamEvent] = []

    async def finish() -> str:
        buffer.append(HandlerProgressEvent(step='during'))
        return 'done'

    task = asyncio.create_task(finish())
    assert [event async for event in _iter_buffered_once_waiting(task, buffer)] == []
    assert await task == 'done'
    assert [event.step for event in buffer if isinstance(event, HandlerProgressEvent)] == ['during']
