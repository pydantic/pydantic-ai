"""Settings a capability adds with `resolve_model_settings` under Temporal: sent with the request, never in the history.

Not VCR tests: what's under test is what the workflow history records, which only a Temporal server shows, and the
scripted model reports the settings the activity sent it with.
"""

from __future__ import annotations

import base64
import json
import sys
import uuid
from collections.abc import AsyncIterable, AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any, cast

import pytest

from pydantic_ai import Agent, ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.capabilities import AbstractCapability, CompactionThreshold, NativeCompaction, durable_operation
from pydantic_ai.messages import AgentStreamEvent
from pydantic_ai.models import Model, ModelRequestContext, ModelResolutionContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings, ToolOrOutput
from pydantic_ai.tools import RunContext
from pydantic_ai.toolsets import FunctionToolset, ToolsetTool

try:
    from temporalio import workflow
    from temporalio.client import Client, WorkflowHandle, WorkflowHistory
    from temporalio.contrib.pydantic import pydantic_data_converter
    from temporalio.worker import Replayer, UnsandboxedWorkflowRunner, Worker

    from pydantic_ai.durable_exec.temporal import (
        AgentPlugin,
        TemporalAgent,  # pyright: ignore[reportDeprecated]
        TemporalDurability,
    )
except ImportError:  # pragma: lax no cover
    pytest.skip('temporal not installed', allow_module_level=True)

if sys.version_info >= (3, 14):  # pragma: lax no cover
    pytest.skip(
        'temporalio sandbox is incompatible with Python 3.14: '
        'sandbox module state accumulates across validation cycles causing import failures after ~22 workflows '
        '(remove when https://github.com/temporalio/sdk-python/issues/1326 closes)',
        allow_module_level=True,
    )

with workflow.unsafe.imports_passed_through():
    from pydantic_ai_harness.compaction import InContextCompaction

    from ...function_model_prefix import COMPACTION_REWRITES_HISTORY
    from .._request_settings import COUNTED, CountingCompactingModel, compactable_history
    from ._shared import BASE_ACTIVITY_CONFIG, TASK_QUEUE

pytestmark = [pytest.mark.xdist_group(name='temporal-request-settings')]

SECRET = 's3cret-acme'
_SECRETS = {'acme': f'Bearer {SECRET}'}


@dataclass
class TenantCredentials(AbstractCapability[str]):
    """Looks the tenant's credential up where the request is sent: only the tenant's name is in `deps`."""

    async def resolve_model_settings(self, ctx: ModelResolutionContext[str], *, model: Model) -> ModelSettings | None:
        return {'extra_headers': {'Authorization': _SECRETS[ctx.deps]}}


_sent_settings: list[ModelSettings | None] = []


def _reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    # Runs in the model activity, with the settings the request is sent with.
    _sent_settings.append(info.model_settings)
    return ModelResponse(parts=[TextPart('done')])


async def _stream_reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    _sent_settings.append(info.model_settings)
    yield 'done'


async def _drain(ctx: RunContext[str], events: AsyncIterable[AgentStreamEvent]) -> None:
    async for _ in events:
        pass


_agent = Agent(
    FunctionModel(_reply, stream_function=_stream_reply),
    name='request_settings',
    deps_type=str,
    capabilities=[TenantCredentials(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class RequestSettingsWorkflow:
    @workflow.run
    async def run(self, tenant: str) -> str:
        result = await _agent.run('go', deps=tenant, model_settings={'extra_headers': {'X-Request-Id': 'r1'}})
        return result.output


def _legacy_agent(name: str, *, streamed: bool) -> TemporalAgent[str, str]:  # pyright: ignore[reportDeprecated]
    return TemporalAgent(  # pyright: ignore[reportDeprecated]
        Agent(
            FunctionModel(_reply, stream_function=_stream_reply),
            name=name,
            deps_type=str,
            capabilities=[TenantCredentials()],
        ),
        activity_config=BASE_ACTIVITY_CONFIG,
        event_stream_handler=_drain if streamed else None,
    )


# With an event stream handler, the deprecated agent's model streams its requests in their own activity.
_legacy_agents = [
    _legacy_agent('legacy_request_settings', streamed=False),
    _legacy_agent('legacy_streamed_request_settings', streamed=True),
]


@workflow.defn
class LegacyRequestSettingsWorkflow:
    @workflow.run
    async def run(self, tenant: str) -> list[str]:
        settings: ModelSettings = {'extra_headers': {'X-Request-Id': 'r1'}}
        return [(await agent.run('go', deps=tenant, model_settings=settings)).output for agent in _legacy_agents]


def _recorded_payloads(history: WorkflowHistory) -> str:
    """Every payload the history records, decoded: the inputs and results of the workflow and its activities."""
    decoded: list[str] = []

    def collect(value: object) -> None:
        if isinstance(value, dict):
            for key, item in cast(dict[str, object], value).items():
                if key == 'data' and isinstance(item, str):
                    decoded.append(base64.b64decode(item).decode(errors='replace'))
                else:
                    collect(item)
        elif isinstance(value, list):
            for item in cast(list[object], value):
                collect(item)

    collect(json.loads(history.to_json()))
    return '\n'.join(decoded)


async def test_resolved_settings_are_sent_but_never_recorded(client: Client):
    """The activity sends the credential with the run's own header, the history never holds it, and a replay asks for none."""
    _sent_settings.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[RequestSettingsWorkflow],
        plugins=[AgentPlugin(_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            RequestSettingsWorkflow.run,
            args=['acme'],
            id=f'{RequestSettingsWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        assert await handle.result() == 'done'
        history = await handle.fetch_history()

    assert _sent_settings == [{'extra_headers': {'X-Request-Id': 'r1', 'Authorization': f'Bearer {SECRET}'}}]
    recorded = _recorded_payloads(history)
    # The run's own header is recorded with the activity's input, as every static setting is.
    assert 'X-Request-Id' in recorded
    assert SECRET not in recorded

    _sent_settings.clear()
    replay = await Replayer(
        workflows=[RequestSettingsWorkflow],
        plugins=[AgentPlugin(_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    ).replay_workflow(history)
    assert replay.replay_failure is None
    assert _sent_settings == []


_sent_by_kind: list[tuple[str, ModelSettings | None]] = []

_counting_compacting_agent = Agent(
    CountingCompactingModel(_sent_by_kind),
    name='count_and_compact_settings',
    deps_type=str,
    capabilities=[TenantCredentials(), NativeCompaction(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class CountAndCompactSettingsWorkflow:
    @workflow.run
    async def run(self, tenant: str) -> str:
        result = await _counting_compacting_agent.run(
            'go',
            deps=tenant,
            message_history=compactable_history(),
            model_settings={'extra_headers': {'X-Request-Id': 'r1'}},
            compact=True,
            usage_limits=COUNTED,
        )
        return result.output


async def test_token_counts_and_native_compactions_are_sent_resolved_settings(client: Client):
    """The activities that count and compact add the credential like the request's, and the history never holds it."""
    _sent_by_kind.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[CountAndCompactSettingsWorkflow],
        plugins=[AgentPlugin(_counting_compacting_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            CountAndCompactSettingsWorkflow.run,
            args=['acme'],
            id=f'{CountAndCompactSettingsWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        assert await handle.result() == 'done'
        history = await handle.fetch_history()

    sent: ModelSettings = {'extra_headers': {'X-Request-Id': 'r1', 'Authorization': f'Bearer {SECRET}'}}
    assert _sent_by_kind == [('compact_messages', sent), ('count_tokens', sent), ('request', sent)]
    assert SECRET not in _recorded_payloads(history)

    _sent_by_kind.clear()
    replay = await Replayer(
        workflows=[CountAndCompactSettingsWorkflow],
        plugins=[AgentPlugin(_counting_compacting_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    ).replay_workflow(history)
    assert replay.replay_failure is None
    assert _sent_by_kind == []


async def test_legacy_temporal_agent_sends_resolved_settings_without_recording_them(client: Client):
    """The deprecated `TemporalAgent`'s request and streamed request activities add the settings where they're sent too."""
    _sent_settings.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[LegacyRequestSettingsWorkflow],
        activities=[activity for agent in _legacy_agents for activity in agent.temporal_activities],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            LegacyRequestSettingsWorkflow.run,
            args=['acme'],
            id=f'{LegacyRequestSettingsWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        assert await handle.result() == ['done', 'done']
        history = await handle.fetch_history()

    sent: ModelSettings = {'extra_headers': {'X-Request-Id': 'r1', 'Authorization': f'Bearer {SECRET}'}}
    assert _sent_settings == [sent, sent]
    recorded = _recorded_payloads(history)
    assert 'X-Request-Id' in recorded
    assert SECRET not in recorded


_sub_sent: list[ModelSettings | None] = []


def _sub_reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    _sub_sent.append(info.model_settings)
    return ModelResponse(parts=[TextPart('sub done')])


_sub_agent = Agent(FunctionModel(_sub_reply, model_name='sub'), name='request_settings_sub')


class _Delegating(FunctionToolset[str]):
    """Runs the sub-agent itself rather than through `FunctionToolset.call_tool`, on the activity worker."""

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[str], tool: ToolsetTool[str]
    ) -> Any:
        return (await _sub_agent.run('do this')).output


_delegating = _Delegating(id='delegating')


@_delegating.tool_plain
def delegate() -> str:  # pragma: no cover
    raise AssertionError('_Delegating runs the sub-agent itself')


def _delegating_reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('delegate', {})])
    return ModelResponse(parts=[TextPart('done')])


_delegating_agent = Agent(
    FunctionModel(_delegating_reply),
    name='request_settings_delegating',
    deps_type=str,
    toolsets=[_delegating],
    capabilities=[TenantCredentials(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class DelegatingWorkflow:
    @workflow.run
    async def run(self, tenant: str) -> str:
        return (await _delegating_agent.run('go', deps=tenant)).output


async def test_a_sub_agent_a_tool_activity_runs_does_not_get_the_outer_credential(client: Client):
    """The tool's activity restores the run's context, and a sub-agent the toolset runs there isn't asked about by it."""
    _sub_sent.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DelegatingWorkflow],
        plugins=[AgentPlugin(_delegating_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            DelegatingWorkflow.run,
            args=['acme'],
            id=f'{DelegatingWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        assert await handle.result() == 'done'

    assert _sub_sent == [None]


# `ToolOrOutput` across the activity boundary, at every kind of model call.

_TOOL_CHOICE: ModelSettings = {'tool_choice': ToolOrOutput(function_tools=[])}
_RECORDED_TOOL_CHOICE = '"tool_choice":{"function_tools":[]}'
_tool_choice_sent: list[tuple[str, ModelSettings | None]] = []


def _record_request(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    _tool_choice_sent.append(('request', info.model_settings))
    return ModelResponse(parts=[TextPart('done')])


async def _record_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    _tool_choice_sent.append(('stream', info.model_settings))
    yield 'done'


async def _drain_any(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
    async for _ in events:
        pass


_tool_choice_counting_agent = Agent(
    CountingCompactingModel(_tool_choice_sent),
    name='tool_choice_count_and_compact',
    model_settings=_TOOL_CHOICE,
    capabilities=[NativeCompaction(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)
_tool_choice_streaming_agent = Agent(
    FunctionModel(_record_request, stream_function=_record_stream),
    name='tool_choice_stream',
    model_settings=_TOOL_CHOICE,
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class ToolChoiceWorkflow:
    @workflow.run
    async def run(self) -> None:
        await _tool_choice_counting_agent.run(
            'go', message_history=compactable_history(), compact=True, usage_limits=COUNTED
        )
        await _tool_choice_streaming_agent.run('go', event_stream_handler=_drain_any)


def _tool_choice_legacy_agent(name: str, *, streamed: bool) -> TemporalAgent[object, str]:  # pyright: ignore[reportDeprecated]
    return TemporalAgent(  # pyright: ignore[reportDeprecated]
        Agent(FunctionModel(_record_request, stream_function=_record_stream), name=name, model_settings=_TOOL_CHOICE),
        activity_config=BASE_ACTIVITY_CONFIG,
        event_stream_handler=_drain_any if streamed else None,
    )


_tool_choice_legacy_agents = [
    _tool_choice_legacy_agent('legacy_tool_choice', streamed=False),
    _tool_choice_legacy_agent('legacy_streamed_tool_choice', streamed=True),
]


@workflow.defn
class LegacyToolChoiceWorkflow:
    @workflow.run
    async def run(self) -> None:
        for agent in _tool_choice_legacy_agents:
            await agent.run('go')


async def _run_tool_choice(client: Client, workflow_type: type, worker: Worker) -> WorkflowHistory:
    _tool_choice_sent.clear()
    async with worker:
        handle: WorkflowHandle[object, object] = await client.start_workflow(
            workflow_type.__name__, id=f'{workflow_type.__name__}-{uuid.uuid4()}', task_queue=TASK_QUEUE
        )
        await handle.result()
        return await handle.fetch_history()


async def test_every_model_call_reads_tool_choice_back(client: Client):
    """Each activity hands the model a `ToolOrOutput`, the history records the mapping, and it replays.

    Not a VCR test: what's under test is the type that crosses the activity boundary, which no provider sees.
    """
    plugins = [AgentPlugin(_tool_choice_counting_agent), AgentPlugin(_tool_choice_streaming_agent)]
    history = await _run_tool_choice(
        client,
        ToolChoiceWorkflow,
        Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=[ToolChoiceWorkflow],
            plugins=plugins,
            workflow_runner=UnsandboxedWorkflowRunner(),
        ),
    )

    assert _tool_choice_sent == [
        (kind, _TOOL_CHOICE) for kind in ('compact_messages', 'count_tokens', 'request', 'stream')
    ]
    assert _recorded_payloads(history).count(_RECORDED_TOOL_CHOICE) == 4
    replay = await Replayer(
        workflows=[ToolChoiceWorkflow],
        plugins=plugins,
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    ).replay_workflow(history)
    assert replay.replay_failure is None


async def test_legacy_temporal_agent_reads_tool_choice_back(client: Client):
    """The deprecated `TemporalAgent`'s request and streamed request activities do too.

    Not a VCR test: what's under test is the type that crosses the activity boundary, which no provider sees.
    """
    history = await _run_tool_choice(
        client,
        LegacyToolChoiceWorkflow,
        Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=[LegacyToolChoiceWorkflow],
            activities=[activity for agent in _tool_choice_legacy_agents for activity in agent.temporal_activities],
            workflow_runner=UnsandboxedWorkflowRunner(),
        ),
    )

    assert _tool_choice_sent == [('request', _TOOL_CHOICE), ('stream', _TOOL_CHOICE)]
    assert _RECORDED_TOOL_CHOICE in _recorded_payloads(history)


# `ToolOrOutput` on compaction's record request.

_SEARCH_ONLY = ToolOrOutput(function_tools=['search'])


def _record_compaction(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    last = messages[-1].parts[-1]
    asks_for_record = isinstance(last, UserPromptPart) and '<compaction>' in str(last.content)
    _tool_choice_sent.append(('record' if asks_for_record else 'request', info.model_settings))
    return ModelResponse(parts=[TextPart('<summary>Explored.</summary>' if asks_for_record else 'done')])


def search() -> str:
    raise AssertionError('not called')  # pragma: no cover


def _search_at_first_step(ctx: RunContext[None]) -> ModelSettings:
    return {'tool_choice': ['search']} if ctx.run_step <= 1 else {}


def _compacting_agent(
    name: str, model_settings: Callable[[RunContext[None]], ModelSettings] | None
) -> Agent[None, str]:
    return Agent(
        FunctionModel(_record_compaction),
        name=name,
        deps_type=type(None),
        tools=[search],
        model_settings=model_settings,
        capabilities=[
            CompactionThreshold(tokens=1),
            InContextCompaction[None](),
            TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
        ],
    )


_per_step_compacting_agent = _compacting_agent('tool_choice_per_step_compaction', _search_at_first_step)
_run_level_compacting_agent = _compacting_agent('tool_choice_run_compaction', None)


def _earlier_turn() -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart('explore')]),
        ModelResponse(parts=[TextPart('explored the repository ' * 50)]),
    ]


@workflow.defn
class CompactionToolChoiceWorkflow:
    @workflow.run
    async def run(self, run_level: bool) -> None:
        if run_level:
            await _run_level_compacting_agent.run(
                'go', message_history=_earlier_turn(), model_settings={'tool_choice': _SEARCH_ONLY}
            )
        else:
            await _per_step_compacting_agent.run('go', message_history=_earlier_turn())


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
@pytest.mark.parametrize(
    ('run_level', 'request_tool_choice'), [(False, ['search']), (True, _SEARCH_ONLY)], ids=['per-step', 'run-level']
)
async def test_compaction_record_request_reads_tool_choice_back(
    client: Client, run_level: bool, request_tool_choice: list[str] | ToolOrOutput
):
    """The record request's activity hands the model a `ToolOrOutput`.

    Compaction relaxes a `tool_choice` list to one, and passes on one the run sets.

    Not a VCR test: what's under test is the type that crosses the activity boundary, which no provider sees.
    """
    _tool_choice_sent.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[CompactionToolChoiceWorkflow],
        plugins=[AgentPlugin(_per_step_compacting_agent), AgentPlugin(_run_level_compacting_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        await client.execute_workflow(
            CompactionToolChoiceWorkflow.run,
            run_level,
            id=f'{CompactionToolChoiceWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )

    assert [(kind, (settings or {}).get('tool_choice')) for kind, settings in _tool_choice_sent] == [
        ('record', _SEARCH_ONLY),
        ('request', request_tool_choice),
    ]


# A streamed run after a durable hook.


class _ClassifiesRejectedToolChoice(FunctionModel):
    """Like `OpenAIChatModel`, so the run checks whether it forced a `tool_choice` itself before it opens a stream."""

    def _classifies_rejected_tool_choice(self) -> bool:
        return True


class _UnchangedDurableHook(AbstractCapability[None]):
    id = 'unchanged_durable_hook'

    @durable_operation('before_model_request')
    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        return request_context


_hooked_streaming_agent = Agent(
    _ClassifiesRejectedToolChoice(_record_request, stream_function=_record_stream),
    name='tool_choice_stream_after_durable_hook',
    deps_type=type(None),
    tools=[search],
    model_settings={'tool_choice': _SEARCH_ONLY},
    capabilities=[_UnchangedDurableHook(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class HookedStreamingToolChoiceWorkflow:
    @workflow.run
    async def run(self) -> None:
        await _hooked_streaming_agent.run('go', event_stream_handler=_drain_any)


async def test_streamed_run_after_durable_hook_reads_tool_choice_back(client: Client):
    """A durable hook hands the workflow the mapping, which the run reads back before it opens the stream.

    Not a VCR test: what's under test is the type that crosses the activity boundary, which no provider sees.
    """
    await _run_tool_choice(
        client,
        HookedStreamingToolChoiceWorkflow,
        Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=[HookedStreamingToolChoiceWorkflow],
            plugins=[AgentPlugin(_hooked_streaming_agent)],
            workflow_runner=UnsandboxedWorkflowRunner(),
        ),
    )

    assert [(kind, (settings or {}).get('tool_choice')) for kind, settings in _tool_choice_sent] == [
        ('stream', _SEARCH_ONLY)
    ]
