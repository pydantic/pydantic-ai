from __future__ import annotations

import json
import re
import sys
import uuid
import warnings
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, Literal, cast
from unittest.mock import patch

import pytest

from pydantic_ai import (
    Agent,
    ExternalToolset,
    FunctionToolset,
    InstructionDeltaPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PrefixedToolset,
    RequestUsage,
    RetryInfo,
    RunContext,
    RunUsage,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    ToolsetTool,
    UserPromptPart,
    WebSearchTool,
    WebSearchUserLocation,
)
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.capabilities import (
    Capability,
    DynamicCapability,
    Instrumentation,
    ModelFallback,
    NativeTool,
    RetryOnModelErrors,
    WrapperCapability,
    durable_operation,
)
from pydantic_ai.capabilities.abstract import (
    AbstractCapability,
)
from pydantic_ai.capabilities.combined import CombinedCapability
from pydantic_ai.durable_exec._operation import (
    ToolsetCallToolId,
)
from pydantic_ai.exceptions import (
    FallbackExceptionGroup,
    ModelAPIError,
    ModelAuthenticationError,
    ModelHTTPError,
    ModelRetry,
    ModelUnavailableError,
    UnsupportedSettingWarning,
    UserError,
)
from pydantic_ai.messages import ModelRequestAttempt
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.run import AgentRunResult
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets._dynamic import DynamicToolset
from pydantic_ai.toolsets.external import TOOL_SCHEMA_VALIDATOR

from ..durable_unsupported_cases import RUN_CAPABILITY_CASES, DurableUnsupportedCapability, durable_unsupported_message
from ..span_utils import drop_fastmcp_client_spans

try:
    from temporalio import workflow
    from temporalio.client import (
        Client,
        WorkflowFailureError,
    )
    from temporalio.common import RetryPolicy
    from temporalio.worker import (
        Replayer,
        UnsandboxedWorkflowRunner,
        Worker,
    )
    from temporalio.workflow import ActivityConfig

    from pydantic_ai.durable_exec._patches import WRAPPER_RELAYS_LOWERED_INSTRUCTIONS_PATCH
    from pydantic_ai.durable_exec.temporal import (
        AgentPlugin,
        PydanticAIPlugin,
        TemporalDurability,
    )
    from pydantic_ai.durable_exec.temporal._spec import TEMPORAL_ENGINE_SPEC


except ImportError:  # pragma: lax no cover
    pytest.skip('temporal not installed', allow_module_level=True)


# The 3.14 durable-exec CI leg takes this skip; every other leg falls through. `lax` rather than
# plain because which of the two arms a run measures depends on its Python version.
if sys.version_info >= (3, 14):  # pragma: lax no cover
    pytest.skip(
        'temporalio sandbox is incompatible with Python 3.14: '
        'sandbox module state accumulates across validation cycles causing import failures after ~22 workflows '
        '(remove when https://github.com/temporalio/sdk-python/issues/1326 closes)',
        allow_module_level=True,
    )

try:
    from logfire.testing import CaptureLogfire
except ImportError:  # pragma: lax no cover
    pytest.skip('logfire not installed', allow_module_level=True)

try:
    from fastmcp.client.transports import StdioTransport

    from pydantic_ai.mcp import MCPToolset
except ImportError:  # pragma: lax no cover
    pytest.skip('mcp not installed', allow_module_level=True)


with workflow.unsafe.imports_passed_through():
    # Workaround for a race condition when running `logfire.info` inside an activity with attributes to serialize and pandas importable:
    # AttributeError: partially initialized module 'pandas' has no attribute '_pandas_parser_CAPI' (most likely due to a circular import)
    try:
        import pandas  # pyright: ignore[reportUnusedImport] # noqa: F401
    except ImportError:  # pragma: lax no cover
        pass

    # https://github.com/temporalio/sdk-python/blob/3244f8bffebee05e0e7efefb1240a75039903dda/tests/test_client.py#L112C1-L113C1

    from ..._inline_snapshot import snapshot

    # Loads `vcr`, which Temporal doesn't like without passing through the import
    from ...conftest import IsDatetime, IsList, IsStr

    # `_shared` loads the same sandbox-sensitive modules, so import it passed-through as well.
    from ._shared import (
        BASE_ACTIVITY_CONFIG,
        TASK_QUEUE,
        Answer,
        BasicSpan,
        Deps,
        Response,
        _durability_fn_model,  # pyright: ignore[reportPrivateUsage]
        _scheduled_activity_count,  # pyright: ignore[reportPrivateUsage]
        _workflow_failure_cause,  # pyright: ignore[reportPrivateUsage]
        event_stream_handler,
        get_country,
        get_weather,
        model,
        scheduled_activity_types,
        web_search_model,
        workflow_raises,
    )


# `TemporalAgent` is deprecated in favor of `capabilities=[TemporalDurability(...)]`.
# These tests exercise the wrapper-agent path on purpose; suppress the warning here
# rather than globally in `pyproject.toml`. The `pytestmark` entry below covers warnings
# emitted *inside* test functions; the `filterwarnings` call below covers warnings emitted
# at module import time (e.g. module-level construction of `TemporalAgent`).
warnings.filterwarnings('ignore', message='`TemporalAgent` is deprecated', category=PydanticAIDeprecationWarning)

# No `xdist_group`: see `temporal_env` in `conftest.py`.
pytestmark = [
    pytest.mark.vcr,
    pytest.mark.filterwarnings(
        'ignore:`TemporalAgent` is deprecated:pydantic_ai._warnings.PydanticAIDeprecationWarning'
    ),
]


simple_durability = TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)


simple_durable_agent = Agent(_durability_fn_model, name='durability_simple_agent', capabilities=[simple_durability])


@workflow.defn
class SimpleDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await simple_durable_agent.run(prompt)
        return result.output


@workflow.defn
class RunSyncDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return simple_durable_agent.run_sync(prompt).output


async def test_durability_run_sync_in_workflow_fails_the_workflow(client: Client):
    """`agent.run_sync()` inside a workflow fails the workflow with a clear error instead of hanging.

    Temporal's workflow event loop leaves `run_until_complete()` (and `is_closed()`) unimplemented, so
    before this was detected up front, `run_sync()` raised the bare `NotImplementedError` `asyncio`'s
    abstract loop raises. That type isn't among the plugin's `workflow_failure_exception_types`, so it
    failed the workflow *task*, which Temporal retries forever -- the caller hung instead of seeing an
    error. `UserError` is in that list, so the failure now reaches the caller.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[RunSyncDurableAgentWorkflow],
        plugins=[AgentPlugin(simple_durable_agent)],
    ):
        with pytest.raises(WorkflowFailureError) as exc_info:
            await client.execute_workflow(
                RunSyncDurableAgentWorkflow.run,
                args=['What is the capital of Mexico?'],
                id=RunSyncDurableAgentWorkflow.__name__,
                task_queue=TASK_QUEUE,
            )

    assert 'does not implement `run_until_complete()`' in str(exc_info.value.cause)
    assert '`await agent.run()` rather than `agent.run_sync()`' in str(exc_info.value.cause)


async def test_durability_simple_agent_run_in_workflow(client: Client):
    """TemporalDurability routes model requests through activities."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SimpleDurableAgentWorkflow],
        plugins=[AgentPlugin(simple_durable_agent)],
    ):
        output = await client.execute_workflow(
            SimpleDurableAgentWorkflow.run,
            args=['What is the capital of Mexico?'],
            id=SimpleDurableAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == 'Echo: What is the capital of Mexico?'


class _OverrideOperation(AbstractCapability[object]):
    id = 'override_operation'

    @durable_operation('fetch')
    async def fetch(self, ctx: RunContext[object]) -> str:  # pragma: no cover
        return 'fetched'


@workflow.defn
class StackedOverrideDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str, added: Literal['operation', 'instrumentation']) -> str:
        extra = _OverrideOperation() if added == 'operation' else Instrumentation(InstrumentationSettings())
        with simple_durable_agent.override(capabilities=[*simple_durable_agent.root_capability.capabilities, extra]):
            return (await simple_durable_agent.run(prompt)).output


async def test_durability_override_capabilities_in_workflow(client: Client):
    """Inside a workflow, stacking onto `root_capability.capabilities` keeps the bound `TemporalDurability`.

    Re-binding it there would raise, as it cannot register activities once the workflow runs. What the override
    adds follows the per-run rules: `Instrumentation` is allowed, and a capability with `@durable_operation` methods,
    which have no registered activities, fails the workflow.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[StackedOverrideDurableAgentWorkflow],
        plugins=[AgentPlugin(simple_durable_agent)],
    ):
        output = await client.execute_workflow(
            StackedOverrideDurableAgentWorkflow.run,
            args=['What is the capital of Mexico?', 'instrumentation'],
            id=f'{StackedOverrideDurableAgentWorkflow.__name__}_instrumentation',
            task_queue=TASK_QUEUE,
        )
        assert output == 'Echo: What is the capital of Mexico?'

        with pytest.raises(WorkflowFailureError) as exc_info:
            await client.execute_workflow(
                StackedOverrideDurableAgentWorkflow.run,
                args=['What is the capital of Mexico?', 'operation'],
                id=f'{StackedOverrideDurableAgentWorkflow.__name__}_operation',
                task_queue=TASK_QUEUE,
            )

    assert 'Capabilities added per-run inside a Temporal workflow are not supported: _OverrideOperation.' in str(
        exc_info.value.cause
    )


@workflow.defn
class DurableUnsupportedRunWorkflow:
    @workflow.run
    async def run(self, case: str) -> str:
        if case == 'override':
            with simple_durable_agent.override(
                capabilities=[*simple_durable_agent.root_capability.capabilities, DurableUnsupportedCapability()]
            ):
                result = await simple_durable_agent.run('Hello')
        else:
            result = await simple_durable_agent.run('Hello', capabilities=[RUN_CAPABILITY_CASES[case]()])
        return result.output  # pragma: no cover


@pytest.mark.parametrize('case', [*RUN_CAPABILITY_CASES, 'override'])
async def test_durability_refuses_a_durable_unsupported_run_capability_in_workflow(client: Client, case: str):
    """Refused once the run resolves it, before the per-run registration check, including a capability function or
    a `DynamicCapability` (#15737)."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurableUnsupportedRunWorkflow],
        plugins=[AgentPlugin(simple_durable_agent)],
    ):
        with workflow_raises(UserError, durable_unsupported_message(TEMPORAL_ENGINE_SPEC)):
            await client.execute_workflow(
                DurableUnsupportedRunWorkflow.run,
                args=[case],
                id=f'{DurableUnsupportedRunWorkflow.__name__}_{case}',
                task_queue=TASK_QUEUE,
            )


async def test_durability_takes_a_durable_unsupported_run_capability_outside_a_workflow():
    """Outside a workflow the durability capability is transparent."""
    result = await simple_durable_agent.run('Hello', capabilities=[DurableUnsupportedCapability()])
    assert result.output == 'Echo: Hello'


# --- Durability with the `ModelFallback` capability ---


def _failing_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    raise ModelAPIError(model_name='failing', message='boom')


def _fallback_target_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('from fallback')])


fallback_durable_agent = Agent(
    FunctionModel(_failing_model_fn, model_name='failing'),
    name='durability_fallback_agent',
    capabilities=[
        # The default `fallback_on`: the model error reaches the workflow as itself, not as `ActivityError`.
        ModelFallback('fallback_target'),
        TemporalDurability(
            activity_config=BASE_ACTIVITY_CONFIG,
            models={'fallback_target': FunctionModel(_fallback_target_fn, model_name='fallback_target')},
        ),
    ],
)


@workflow.defn
class FallbackDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> tuple[str, str | None]:
        result = await fallback_durable_agent.run(prompt)
        return result.output, result.response.model_id


async def test_durability_fallback_attempts_run_as_activities(client: Client):
    """Each model `ModelFallback` moves to runs in its own activity, not inline in workflow code."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[FallbackDurableAgentWorkflow],
        plugins=[AgentPlugin(fallback_durable_agent)],
    ):
        wf = await client.start_workflow(
            FallbackDurableAgentWorkflow.run,
            args=['hello'],
            id=FallbackDurableAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        output = await wf.result()
        history = await wf.fetch_history()
    # The response records the candidate that answered, which is what the workflow resumes a continuation on.
    assert output == ('from fallback', 'fallback_target')
    # The failed attempt on the agent's model and the one on the fallback model.
    assert _scheduled_activity_count(history) == 2


def _echo_sent_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart(f'{info.instructions} {(info.model_settings or {}).get("temperature")}')])


def _per_model_instructions(ctx: RunContext[Any]) -> str:
    return f'You are {ctx.model.model_name}.'


def _per_model_settings(ctx: RunContext[Any]) -> ModelSettings:
    return {'temperature': 0.9 if ctx.model.model_name == 'per_model_target' else 0.1}


per_model_fallback_durable_agent = Agent(
    FunctionModel(_failing_model_fn, model_name='failing'),
    name='durability_per_model_fallback_agent',
    instructions=_per_model_instructions,
    model_settings=_per_model_settings,
    capabilities=[
        ModelFallback('per_model_target'),
        TemporalDurability(
            activity_config=BASE_ACTIVITY_CONFIG,
            models={'per_model_target': FunctionModel(_echo_sent_fn, model_name='per_model_target')},
        ),
    ],
)


@workflow.defn
class PerModelFallbackDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> tuple[str, str | None]:
        result = await per_model_fallback_durable_agent.run(prompt)
        request = result.all_messages()[0]
        assert isinstance(request, ModelRequest)
        return result.output, request.instructions


async def test_durability_fallback_resolves_instructions_and_settings_for_the_candidate(client: Client):
    """In workflow code, the instructions and settings are resolved again for the model `ModelFallback` moves to."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[PerModelFallbackDurableAgentWorkflow],
        plugins=[AgentPlugin(per_model_fallback_durable_agent)],
    ):
        output = await client.execute_workflow(
            PerModelFallbackDurableAgentWorkflow.run,
            args=['hello'],
            id=PerModelFallbackDurableAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
    assert output == ('You are per_model_target. 0.9', 'You are per_model_target.')


def _echo_instructions_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart(info.instructions or '')])


mcp_instructions_fallback_durable_agent = Agent(
    FunctionModel(_failing_model_fn, model_name='failing'),
    name='durability_mcp_instructions_fallback_agent',
    instructions=_per_model_instructions,
    toolsets=[
        MCPToolset(
            StdioTransport(command='python', args=['-m', 'tests.mcp_server']),
            id='mcp_instructions',
            include_instructions=True,
            init_timeout=20,
        )
    ],
    capabilities=[
        ModelFallback('mcp_instructions_target'),
        TemporalDurability(
            activity_config=BASE_ACTIVITY_CONFIG,
            models={
                'mcp_instructions_target': FunctionModel(_echo_instructions_fn, model_name='mcp_instructions_target')
            },
        ),
    ],
)


@workflow.defn
class MCPInstructionsFallbackDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await mcp_instructions_fallback_durable_agent.run(prompt)).output


@pytest.mark.subprocess(reason='connects to `tests.mcp_server` over stdio')
async def test_durability_fallback_reuses_durable_toolset_instructions(client: Client):
    """An attempt at another model resolves the agent's instructions again, but not a toolset's from a durable unit.

    Asking an MCP server for its instructions again would schedule an activity that a replay of a history recorded
    before doesn't have, so the step's are reused.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[MCPInstructionsFallbackDurableAgentWorkflow],
        plugins=[AgentPlugin(mcp_instructions_fallback_durable_agent)],
    ):
        wf = await client.start_workflow(
            MCPInstructionsFallbackDurableAgentWorkflow.run,
            args=['hello'],
            id=MCPInstructionsFallbackDurableAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        output = await wf.result()
        history = await wf.fetch_history()
    assert output == snapshot("""\
<pyai:context id="toolset:mcp_instructions">
Be a helpful assistant.
</pyai:context>
A later <pyai:context> element with the same id replaces the earlier one and stays in effect until replaced again.

You are mcp_instructions_target.\
""")
    assert [name for name in scheduled_activity_types(history) if name.endswith('__get_instructions')] == snapshot(
        ['agent__durability_mcp_instructions_fallback_agent__mcp_server__mcp_instructions__get_instructions']
    )


def _done_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('done')])


# The wrapper isn't lowered itself: the container it wraps is, so the MCP server's instructions are its child's block.
wrapper_relay_durable_agent = Agent(
    FunctionModel(_done_fn, model_name='wrapper_relay'),
    name='durability_wrapper_relay_agent',
    capabilities=[
        WrapperCapability(
            CombinedCapability(
                [
                    Capability(
                        id='relay_child',
                        toolsets=[
                            MCPToolset(
                                StdioTransport(command='python', args=['-m', 'tests.mcp_server']),
                                id='relay_mcp',
                                include_instructions=True,
                                init_timeout=20,
                            )
                        ],
                    )
                ]
            ).with_authority('user')
        ),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class WrapperRelayDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[tuple[str, str]]:
        result = await wrapper_relay_durable_agent.run(prompt)
        return [
            (str(part.id), part.content)
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, InstructionDeltaPart) and isinstance(part.content, str)
        ]


@pytest.mark.subprocess(reason='connects to `tests.mcp_server` over stdio')
@pytest.mark.parametrize('record_patched', [False, True])
async def test_durability_wrapper_relays_lowered_instructions_only_in_patched_histories(
    client: Client, monkeypatch: pytest.MonkeyPatch, record_patched: bool
):
    """A history recorded before a wrapper relayed a wrapped container's lowered instructions replays without them.

    Relaying them asks the MCP server for its instructions in an activity, which that history doesn't have. A new run
    relays them, and its history replays too. Not a VCR test: a FunctionModel isolates Temporal markers and activities.
    """
    if not record_patched:
        patched = workflow.patched

        def unpatched(patch_id: str) -> bool:
            return False if patch_id == WRAPPER_RELAYS_LOWERED_INSTRUCTIONS_PATCH else patched(patch_id)

        monkeypatch.setattr(workflow, 'patched', unpatched)
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[WrapperRelayDurableAgentWorkflow],
        plugins=[AgentPlugin(wrapper_relay_durable_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        wf = await client.start_workflow(
            WrapperRelayDurableAgentWorkflow.run,
            args=['hello'],
            id=f'{WrapperRelayDurableAgentWorkflow.__name__}-{record_patched}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        statements = await wf.result()
        history = await wf.fetch_history()
    monkeypatch.undo()

    get_instructions = [name for name in scheduled_activity_types(history) if name.endswith('__get_instructions')]
    if record_patched:
        assert any('Be a helpful assistant.' in content for _, content in statements)
        assert get_instructions == ['agent__durability_wrapper_relay_agent__mcp_server__relay_mcp__get_instructions']
    else:
        # Lowered with the container, the MCP server's tools are offered through a gate tool, and their catalog is
        # stated in the container's block. It's built from the tool list the history already has an activity for.
        assert [(part_id, json.loads(content)['toolset']) for part_id, content in statements] == [
            ('capability:relay_child', 'relay_child')
        ]
        assert get_instructions == []

    replay = await Replayer(
        workflows=[WrapperRelayDurableAgentWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ).replay_workflow(history)
    assert replay.replay_failure is None


def _sticky_target_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if any(isinstance(part, UserPromptPart) for part in messages[-1].parts):
        return ModelResponse(parts=[ToolCallPart('sticky_noop')])
    return ModelResponse(parts=[TextPart('from sticky target')])


def _down_target_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    raise ModelAPIError(model_name='down_target', message='boom')


def _working_primary_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('from primary')])


def sticky_noop() -> str:
    return 'ok'


sticky_fallback_durable_agent = Agent(
    FunctionModel(_failing_model_fn, model_name='failing'),
    name='durability_sticky_fallback_agent',
    toolsets=[FunctionToolset(tools=[sticky_noop], id='sticky_noop')],
    capabilities=[
        ModelFallback('sticky_target', sticky=True),
        TemporalDurability(
            activity_config=BASE_ACTIVITY_CONFIG,
            models={'sticky_target': FunctionModel(_sticky_target_fn, model_name='sticky_target')},
        ),
    ],
)


sticky_wrap_around_durable_agent = Agent(
    FunctionModel(_working_primary_fn, model_name='primary'),
    name='durability_sticky_wrap_around_agent',
    capabilities=[
        ModelFallback('down_target', sticky=True),
        TemporalDurability(
            activity_config=BASE_ACTIVITY_CONFIG,
            models={'down_target': FunctionModel(_down_target_fn, model_name='down_target')},
        ),
    ],
)


def _served_and_recorded(messages: list[ModelMessage]) -> list[tuple[str | None, str | None]]:
    """The model behind each response, and the model it records it came from, which `sticky` follows."""
    return [(message.model_name, message.model_id) for message in messages if isinstance(message, ModelResponse)]


@workflow.defn
class StickyFallbackDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[list[tuple[str | None, str | None]]]:
        first = await sticky_fallback_durable_agent.run(prompt)
        second = await sticky_fallback_durable_agent.run(prompt, message_history=first.all_messages())
        return [_served_and_recorded(first.new_messages()), _served_and_recorded(second.new_messages())]


@workflow.defn
class StickyWrapAroundDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[tuple[str | None, str | None]]:
        history: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart('earlier')]),
            # An answer the conversation fell back to after the primary failed.
            ModelResponse(
                parts=[TextPart('earlier answer')],
                model_name='down_target',
                model_id='down_target',
                failed_attempts=[
                    ModelRequestAttempt(
                        model_name='primary',
                        outcome='error',
                        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
                        duration=timedelta(),
                    )
                ],
            ),
        ]
        result = await sticky_wrap_around_durable_agent.run(prompt, message_history=history)
        return _served_and_recorded(result.new_messages())


async def test_durability_sticky_fallback_goes_straight_to_the_candidate(client: Client):
    """Under durable execution, sticky steps and runs skip the failing primary, though the step's model is wrapped."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[StickyFallbackDurableAgentWorkflow],
        plugins=[AgentPlugin(sticky_fallback_durable_agent)],
    ):
        wf = await client.start_workflow(
            StickyFallbackDurableAgentWorkflow.run,
            args=['hello'],
            id=StickyFallbackDurableAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        output = await wf.result()
        history = await wf.fetch_history()
    sticky = ('sticky_target', 'sticky_target')
    assert output == [[sticky, sticky], [sticky, sticky]]
    # The primary is attempted once, at the first run's first step; every other step goes straight to the candidate.
    model_requests = [
        event
        for event in history.events
        if event.activity_task_scheduled_event_attributes.activity_type.name.endswith('__model_request')
    ]
    assert len(model_requests) == 5


async def test_durability_sticky_fallback_wraps_around_to_the_wrapped_primary(client: Client):
    """When the sticky candidate fails, the chain comes back around to the wrapped primary, whose answer records it."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[StickyWrapAroundDurableAgentWorkflow],
        plugins=[AgentPlugin(sticky_wrap_around_durable_agent)],
    ):
        wf = await client.start_workflow(
            StickyWrapAroundDurableAgentWorkflow.run,
            args=['hello'],
            id=StickyWrapAroundDurableAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        output = await wf.result()
        history = await wf.fetch_history()
    # The answer records the primary, so the conversation goes back to starting from it.
    assert output == [('primary', 'function:primary')]
    # The failed attempt on the sticky candidate, then the primary.
    assert _scheduled_activity_count(history) == 2


class _IgnoresStopSequences(FunctionModel):
    unsupported_settings = frozenset({'stop_sequences'})


unsupported_setting_fallback_durable_agent = Agent(
    _IgnoresStopSequences(_fallback_target_fn, model_name='ignores_stop'),
    name='durability_unsupported_setting_fallback_agent',
    model_settings={'stop_sequences': ['STOP']},
    capabilities=[
        ModelFallback('fallback_target', fallback_on=(ModelAPIError, UnsupportedSettingWarning)),
        TemporalDurability(
            activity_config=BASE_ACTIVITY_CONFIG,
            models={'fallback_target': FunctionModel(_fallback_target_fn, model_name='fallback_target')},
        ),
    ],
)


@workflow.defn
class UnsupportedSettingFallbackDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> tuple[str, str | None, list[str]]:
        result = await unsupported_setting_fallback_durable_agent.run(prompt)
        attempts = [f'{a.model_name} {a.outcome}' for a in result.response.failed_attempts or []]
        return result.output, result.response.model_id, attempts


async def test_durability_fallback_on_unsupported_setting_warning(client: Client):
    """The `UnsupportedSettingWarning` a model raises in its activity reaches `ModelFallback` as itself, unretried."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[UnsupportedSettingFallbackDurableAgentWorkflow],
        plugins=[AgentPlugin(unsupported_setting_fallback_durable_agent)],
    ):
        wf = await client.start_workflow(
            UnsupportedSettingFallbackDurableAgentWorkflow.run,
            args=['hello'],
            id=UnsupportedSettingFallbackDurableAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=30),
        )
        output = await wf.result()
        history = await wf.fetch_history()
    assert output == ('from fallback', 'fallback_target', ['ignores_stop error'])
    # One attempt each: the skipped one isn't retried.
    assert _scheduled_activity_count(history) == 2


exhausted_fallback_durable_agent = Agent(
    FunctionModel(_failing_model_fn, model_name='failing'),
    name='durability_exhausted_fallback_agent',
    capabilities=[
        ModelFallback('also_failing'),
        TemporalDurability(
            activity_config=BASE_ACTIVITY_CONFIG,
            models={'also_failing': FunctionModel(_failing_model_fn, model_name='also_failing')},
        ),
    ],
)


@workflow.defn
class ExhaustedFallbackDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> AgentRunResult[str]:
        return await exhausted_fallback_durable_agent.run(prompt)


async def test_durability_exhausted_fallback_fails_the_workflow(client: Client):
    """A `ModelFallback` chain that runs out raises its group in workflow code, which fails the workflow.

    Failing only the workflow task instead would have Temporal retry it until the execution times out.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ExhaustedFallbackDurableAgentWorkflow],
        plugins=[AgentPlugin(exhausted_fallback_durable_agent)],
    ):
        with pytest.raises(WorkflowFailureError) as exc_info:
            await client.execute_workflow(
                ExhaustedFallbackDurableAgentWorkflow.run,
                args=['hello'],
                id=ExhaustedFallbackDurableAgentWorkflow.__name__,
                task_queue=TASK_QUEUE,
                execution_timeout=timedelta(seconds=30),
            )
    cause = _workflow_failure_cause(exc_info.value)
    assert cause.type == FallbackExceptionGroup.__name__


# --- Durability with the `RetryOnModelErrors` capability ---


def _unavailable_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    raise ModelHTTPError.for_category(
        ModelUnavailableError, status_code=503, model_name='unavailable', headers={'retry-after-ms': '10'}
    )


retry_durable_agent = Agent(
    FunctionModel(_unavailable_model_fn, model_name='unavailable'),
    name='durability_retry_agent',
    capabilities=[
        RetryOnModelErrors(max_attempts=2),
        ModelFallback('fallback_target'),
        TemporalDurability(
            activity_config=BASE_ACTIVITY_CONFIG,
            models={'fallback_target': FunctionModel(_fallback_target_fn, model_name='fallback_target')},
        ),
    ],
)


@workflow.defn
class RetryDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> tuple[str, list[tuple[str, str, float | None]]]:
        result = await retry_durable_agent.run(prompt)
        attempts = result.response.failed_attempts or []
        return result.output, [(attempt.model_name, attempt.kind, attempt.retry_after) for attempt in attempts]


async def test_durability_retry_waits_on_a_durable_timer(client: Client):
    """Each retry is an activity of its own, and the wait before it is a workflow timer, not a sleep in workflow code.

    Once the model's attempts are used up, `ModelFallback` moves on to the next model, without a wait.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[RetryDurableAgentWorkflow],
        plugins=[AgentPlugin(retry_durable_agent)],
    ):
        wf = await client.start_workflow(
            RetryDurableAgentWorkflow.run,
            args=['hello'],
            id=RetryDurableAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        output = await wf.result()
        history = await wf.fetch_history()
    assert output == (
        'from fallback',
        [('unavailable', 'retry', 0.01), ('unavailable', 'fallback', 0.01)],
    )
    assert _scheduled_activity_count(history) == 3
    assert len([e for e in history.events if e.HasField('timer_started_event_attributes')]) == 1


def test_durability_warns_that_retry_on_model_errors_ignores_non_retryable_model_errors():
    """With `RetryOnModelErrors`, an explicit `non_retryable_model_errors` other than the default has no effect.

    Every model error is non-retryable in the model activity then, so the agent warns that the list is ignored.
    """
    with pytest.warns(
        UserWarning, match='`non_retryable_model_errors` is ignored because the agent has `RetryOnModelErrors`'
    ):
        Agent(
            FunctionModel(_fallback_target_fn, model_name='ignored'),
            name='durability_ignored_non_retryable_agent',
            capabilities=[
                RetryOnModelErrors(),
                TemporalDurability(
                    activity_config=BASE_ACTIVITY_CONFIG, non_retryable_model_errors=[ModelUnavailableError]
                ),
            ],
        )


def test_durability_does_not_warn_about_the_default_non_retryable_model_errors():
    """`RetryOnModelErrors` with the default `non_retryable_model_errors` is the normal setup, so it doesn't warn."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        Agent(
            FunctionModel(_fallback_target_fn, model_name='default'),
            name='durability_default_non_retryable_agent',
            capabilities=[RetryOnModelErrors(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
        )


dynamic_retry_durable_agent = Agent(
    FunctionModel(_fallback_target_fn, model_name='dynamic_retry'),
    name='durability_dynamic_retry_agent',
    capabilities=[
        DynamicCapability(lambda ctx: RetryOnModelErrors(), id='dynamic_retry'),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class DynamicRetryDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await dynamic_retry_durable_agent.run(prompt)).output


async def test_durability_rejects_a_retry_on_model_errors_only_a_run_resolves(client: Client):
    """A `RetryOnModelErrors` a `DynamicCapability` returns is only seen once the run has started.

    The model activity's retry policy was set when the agent was bound, so rather than have the activity and the
    capability both retry model errors, the run fails with a `UserError`.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DynamicRetryDurableAgentWorkflow],
        plugins=[AgentPlugin(dynamic_retry_durable_agent)],
    ):
        with pytest.raises(WorkflowFailureError) as exc_info:
            await client.execute_workflow(
                DynamicRetryDurableAgentWorkflow.run,
                args=['hello'],
                id=DynamicRetryDurableAgentWorkflow.__name__,
                task_queue=TASK_QUEUE,
                execution_timeout=timedelta(seconds=30),
            )
    cause = _workflow_failure_cause(exc_info.value)
    assert cause.type == UserError.__name__
    assert 'must be one of the capabilities the agent is built with' in str(cause)


@workflow.defn
class FirstSharedAgentWorkflow:
    __pydantic_ai_agents__ = [simple_durable_agent]

    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await simple_durable_agent.run(prompt)).output


@workflow.defn
class SecondSharedAgentWorkflow:
    __pydantic_ai_agents__ = [simple_durable_agent]

    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await simple_durable_agent.run(prompt)).output


async def test_durability_agent_shared_by_workflows_and_agent_plugin(client: Client):
    """An agent listed on several workflows and also passed to `AgentPlugin` registers its activities once."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[FirstSharedAgentWorkflow, SecondSharedAgentWorkflow],
        plugins=[AgentPlugin(simple_durable_agent)],
    ):
        outputs = [
            await client.execute_workflow(
                workflow_class.run, args=['Hi'], id=workflow_class.__name__, task_queue=TASK_QUEUE
            )
            for workflow_class in (FirstSharedAgentWorkflow, SecondSharedAgentWorkflow)
        ]

    assert outputs == ['Echo: Hi', 'Echo: Hi']


_fallback_group_attempts = 0


def _unavailable_on_first_attempt_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    global _fallback_group_attempts
    _fallback_group_attempts += 1
    if _fallback_group_attempts == 1:
        raise ModelHTTPError.for_category(ModelUnavailableError, status_code=503, model_name='primary')
    return ModelResponse(parts=[TextPart('answer')])


def _always_unavailable_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    raise ModelHTTPError.for_category(ModelUnavailableError, status_code=503, model_name='backup')


def _unauthenticated_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    global _fallback_group_attempts
    _fallback_group_attempts += 1
    raise ModelHTTPError.for_category(ModelAuthenticationError, status_code=401, model_name='primary')


def _unauthenticated_backup_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    raise ModelHTTPError.for_category(ModelAuthenticationError, status_code=401, model_name='backup')


_RETRYING_ACTIVITY_CONFIG = ActivityConfig(
    start_to_close_timeout=timedelta(seconds=60),
    retry_policy=RetryPolicy(maximum_attempts=3, initial_interval=timedelta(milliseconds=10)),
)


retryable_fallback_group_agent = Agent(
    FallbackModel(
        FunctionModel(_unavailable_on_first_attempt_fn, model_name='primary'),
        FunctionModel(_always_unavailable_fn, model_name='backup'),
    ),
    name='durability_retryable_fallback_group',
    capabilities=[TemporalDurability(activity_config=_RETRYING_ACTIVITY_CONFIG)],
)


non_retryable_fallback_group_agent = Agent(
    FallbackModel(
        FunctionModel(_unauthenticated_fn, model_name='primary'),
        FunctionModel(_unauthenticated_backup_fn, model_name='backup'),
    ),
    name='durability_non_retryable_fallback_group',
    capabilities=[TemporalDurability(activity_config=_RETRYING_ACTIVITY_CONFIG)],
)


policy_named_fallback_group_agent = Agent(
    FallbackModel(
        FunctionModel(_unavailable_on_first_attempt_fn, model_name='primary'),
        FunctionModel(_always_unavailable_fn, model_name='backup'),
    ),
    name='durability_policy_named_fallback_group',
    capabilities=[
        TemporalDurability(
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60),
                retry_policy=RetryPolicy(
                    maximum_attempts=3,
                    initial_interval=timedelta(milliseconds=10),
                    non_retryable_error_types=['ModelHTTPError'],
                ),
            )
        )
    ],
)


@workflow.defn
class PolicyNamedFallbackGroupWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await policy_named_fallback_group_agent.run('hello')).output


@workflow.defn
class RetryableFallbackGroupWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await retryable_fallback_group_agent.run('hello')).output


@workflow.defn
class NonRetryableFallbackGroupWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await non_retryable_fallback_group_agent.run('hello')).output


async def test_durability_retries_a_fallback_model_whose_models_were_unavailable(client: Client):
    """When every model of a `FallbackModel` fails with an error a retry can fix, the model activity is retried.

    A single unavailable model is retried by the activity's retry policy, so a chain of them is too.
    """
    global _fallback_group_attempts
    _fallback_group_attempts = 0
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[RetryableFallbackGroupWorkflow],
        plugins=[AgentPlugin(retryable_fallback_group_agent)],
    ):
        output = await client.execute_workflow(
            RetryableFallbackGroupWorkflow.run,
            id=RetryableFallbackGroupWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
    assert output == 'answer'
    assert _fallback_group_attempts == 2


async def test_durability_does_not_retry_a_fallback_model_whose_models_all_failed_for_good(client: Client):
    """When every model of a `FallbackModel` fails with an error a retry can't fix, the activity isn't retried."""
    global _fallback_group_attempts
    _fallback_group_attempts = 0
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[NonRetryableFallbackGroupWorkflow],
        plugins=[AgentPlugin(non_retryable_fallback_group_agent)],
    ):
        with pytest.raises(WorkflowFailureError) as exc_info:
            await client.execute_workflow(
                NonRetryableFallbackGroupWorkflow.run,
                id=NonRetryableFallbackGroupWorkflow.__name__,
                task_queue=TASK_QUEUE,
            )
    cause = _workflow_failure_cause(exc_info.value)
    assert (cause.type, cause.non_retryable) == ('FallbackExceptionGroup', True)
    assert _fallback_group_attempts == 1


async def test_durability_does_not_retry_a_fallback_model_whose_errors_the_retry_policy_names(client: Client):
    """A retry policy that names `ModelHTTPError` stops a chain of 503s on its first attempt, as it does one model."""
    global _fallback_group_attempts
    _fallback_group_attempts = 0
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[PolicyNamedFallbackGroupWorkflow],
        plugins=[AgentPlugin(policy_named_fallback_group_agent)],
    ):
        with pytest.raises(WorkflowFailureError) as exc_info:
            await client.execute_workflow(
                PolicyNamedFallbackGroupWorkflow.run,
                id=PolicyNamedFallbackGroupWorkflow.__name__,
                task_queue=TASK_QUEUE,
            )
    cause = _workflow_failure_cause(exc_info.value)
    assert (cause.type, cause.non_retryable) == ('FallbackExceptionGroup', True)
    assert _fallback_group_attempts == 1


unsupported_setting_fallback_group_agent = Agent(
    FallbackModel(
        _IgnoresStopSequences(_fallback_target_fn, model_name='primary'),
        _IgnoresStopSequences(_fallback_target_fn, model_name='backup'),
        fallback_on=(UnsupportedSettingWarning,),
    ),
    name='durability_unsupported_setting_fallback_group',
    model_settings={'stop_sequences': ['STOP']},
    capabilities=[TemporalDurability(activity_config=_RETRYING_ACTIVITY_CONFIG)],
)


@workflow.defn
class UnsupportedSettingFallbackGroupWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await unsupported_setting_fallback_group_agent.run('hello')).output


async def test_durability_does_not_retry_a_fallback_model_whose_models_all_ignore_a_setting(client: Client):
    """A chain whose models all raised an `UnsupportedSettingWarning` for `fallback_on` fails on its first attempt.

    Each model raises it before sending anything, so another attempt would raise it again.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[UnsupportedSettingFallbackGroupWorkflow],
        plugins=[AgentPlugin(unsupported_setting_fallback_group_agent)],
    ):
        wf = await client.start_workflow(
            UnsupportedSettingFallbackGroupWorkflow.run,
            id=UnsupportedSettingFallbackGroupWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        with pytest.raises(WorkflowFailureError) as exc_info:
            await wf.result()
        history = await wf.fetch_history()
    cause = _workflow_failure_cause(exc_info.value)
    assert (cause.type, cause.non_retryable) == ('FallbackExceptionGroup', True)
    attempts = [
        event.activity_task_started_event_attributes.attempt
        for event in history.events
        if event.HasField('activity_task_started_event_attributes')
    ]
    assert attempts == [1]


# --- Durability outside workflow (transparent passthrough) ---


async def test_durability_outside_workflow_is_transparent():
    """TemporalDurability is a no-op outside a workflow — calls pass through to the real model."""
    result = await simple_durable_agent.run('Hello')
    assert result.output == 'Echo: Hello'


@pytest.mark.parametrize(
    'kwargs,expected',
    [
        pytest.param(
            {'activity_config': {'timeout': timedelta(seconds=1)}},
            'Invalid Temporal `ActivityConfig` in `activity_config`',
            id='activity_config',
        ),
        pytest.param(
            {'model_activity_config': {'start_to_close': timedelta(seconds=1)}},
            'Invalid Temporal `ActivityConfig` in `model_activity_config`',
            id='model_activity_config',
        ),
        pytest.param(
            {'event_stream_handler_activity_config': {'summry': 'oops', 'task_q': 'oops'}},
            'Invalid Temporal `ActivityConfig` in `event_stream_handler_activity_config`',
            id='event_stream_handler_activity_config',
        ),
        pytest.param(
            {'toolset_activity_config': {'my_toolset': {'my_tool': False}}},
            "Invalid Temporal `ActivityConfig` in `toolset_activity_config['my_toolset']`",
            id='toolset_activity_config',
        ),
        pytest.param(
            {'model_activity_config': {'start_to_close_timeout': 'five minutes'}},
            'Invalid Temporal `ActivityConfig` in `model_activity_config`',
            id='unusable-value',
        ),
    ],
)
def test_durability_rejects_unknown_activity_config_keys(kwargs: dict[str, Any], expected: str):
    """An `ActivityConfig` key Temporal doesn't know fails at construction, not mid-workflow.

    `ActivityConfig` is a `total=False` `TypedDict`, so an unknown key survives construction and
    would only fail when it's splatted into `workflow.start_activity()` inside workflow code —
    where the resulting `TypeError` isn't a `workflow_failure_exception_types` member and so fails
    the workflow *task*, which Temporal retries forever. The last case is the shape reported in
    #6917: a per-tool map (which belongs in tool `metadata`) passed as a toolset's config.
    """
    with pytest.raises(UserError, match=re.escape(expected)):
        TemporalDurability(**kwargs)


def test_durability_coerces_activity_config_values():
    """Validation keeps the coerced config, not the caller's raw one.

    A config that round-tripped through JSON carries `'PT5M'` where Temporal wants a `timedelta`.
    That validates fine, so only *keeping* the coerced result stops the raw string from reaching
    `workflow.start_activity()` and wedging the workflow task — the same failure an unknown key
    causes, just via a value.
    """
    durability = TemporalDurability(
        activity_config={'start_to_close_timeout': 'PT5M'},  # pyright: ignore[reportArgumentType]
        toolset_activity_config={'my_toolset': {'schedule_to_close_timeout': 'PT9M'}},  # pyright: ignore[reportArgumentType]
    )

    assert durability.activity_config.get('start_to_close_timeout') == timedelta(minutes=5)
    assert durability._model_activity_config.get('start_to_close_timeout') == timedelta(minutes=5)  # pyright: ignore[reportPrivateUsage]
    toolset_config = durability._toolset_activity_config['my_toolset']  # pyright: ignore[reportPrivateUsage]
    assert toolset_config.get('schedule_to_close_timeout') == timedelta(minutes=9)


# --- Toolset without ID raises UserError ---


def test_durability_rejects_a_url_mcp_toolset_with_only_a_derived_id():
    """A URL `MCPToolset`'s hostname-derived `id` doesn't name activities: Temporal requires one chosen for it."""
    toolset = MCPToolset('https://mcp.example.com/mcp')
    assert toolset.id == 'mcp.example.com'
    with pytest.raises(UserError, match='need to have a unique `id` in order to be used with Temporal'):
        Agent(_durability_fn_model, name='derived_id_test', toolsets=[toolset], capabilities=[TemporalDurability()])


async def test_durability_resolves_supported_and_rejected_tool_activity_opt_outs():
    """Capability-owned config preserves every legacy `metadata={'temporal': False}` outcome."""

    async def async_tool() -> str: ...  # pragma: no branch

    def sync_tool() -> str: ...  # pragma: no branch

    toolset = FunctionToolset[None](id='opt_out_tools')
    toolset.add_function(async_tool, metadata={'temporal': False})
    toolset.add_function(sync_tool, metadata={'temporal': False})
    agent = Agent(
        TestModel(),
        name='opt_outs',
        deps_type=type(None),
        toolsets=[toolset],
        capabilities=[TemporalDurability()],
    )
    durability = TemporalDurability.from_agent(agent)
    assert durability is not None
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tools = await toolset.get_tools(ctx)

    assert (
        durability._resolve_temporal_tool_config(  # pyright: ignore[reportPrivateUsage]
            ToolsetCallToolId('function', toolset_id='opt_out_tools'), tools['async_tool'], 'async_tool'
        )
        is False
    )
    with pytest.raises(UserError, match='non-async tools are run in threads'):
        durability._resolve_temporal_tool_config(  # pyright: ignore[reportPrivateUsage]
            ToolsetCallToolId('function', toolset_id='opt_out_tools'), tools['sync_tool'], 'sync_tool'
        )

    with pytest.raises(UserError, match='dynamic-toolset tools cannot run inside the workflow'):
        durability._resolve_temporal_tool_config(  # pyright: ignore[reportPrivateUsage]
            ToolsetCallToolId('dynamic', toolset_id='dynamic_opt_out'), tools['async_tool'], 'async_tool'
        )

    mcp_toolset = MCPToolset(StdioTransport(command='python', args=['-m', 'tests.mcp_server']), id='mcp_opt_out')
    mcp_tool = ToolsetTool(
        toolset=mcp_toolset,
        tool_def=ToolDefinition(name='mcp_tool', metadata={'temporal': False}),
        max_retries=1,
        args_validator=TOOL_SCHEMA_VALIDATOR,
    )
    with pytest.raises(UserError, match='MCP tools require the use of IO'):
        durability._resolve_temporal_tool_config(  # pyright: ignore[reportPrivateUsage]
            ToolsetCallToolId('mcp', toolset_id='mcp_opt_out'), mcp_tool, 'mcp_tool'
        )


async def test_durability_tool_opt_out_without_mcp_extra(monkeypatch: pytest.MonkeyPatch):
    """A plain tool opting out of activities must not import `pydantic_ai.mcp`.

    Regression test for #8249: the opt-out branch used an unguarded `from pydantic_ai.mcp import
    MCPToolset`, which raised `ImportError` for every tool with `metadata={'temporal': False}` -- even
    non-MCP function tools -- when the optional `mcp` extra was not installed. Simulate that install by
    making `pydantic_ai.mcp` unimportable.
    """

    async def async_tool() -> str: ...  # pragma: no branch

    toolset = FunctionToolset[None](id='opt_out_without_mcp')
    toolset.add_function(async_tool, metadata={'temporal': False})
    agent = Agent(
        TestModel(),
        name='opt_out_without_mcp',
        deps_type=type(None),
        toolsets=[toolset],
        capabilities=[TemporalDurability()],
    )
    durability = TemporalDurability.from_agent(agent)
    assert durability is not None
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tools = await toolset.get_tools(ctx)

    monkeypatch.setitem(sys.modules, 'pydantic_ai.mcp', None)
    assert (
        durability._resolve_temporal_tool_config(  # pyright: ignore[reportPrivateUsage]
            ToolsetCallToolId('function', toolset_id='opt_out_without_mcp'), tools['async_tool'], 'async_tool'
        )
        is False
    )


async def test_durability_mcp_opt_out_identified_by_operation_kind():
    """An MCP tool's opt-out is rejected via the operation kind, not `tool.toolset` identity.

    `PrefixedToolset` rewrites `ToolsetTool.toolset` to the wrapper, so an `isinstance(tool.toolset,
    MCPToolset)` check cannot identify an MCP tool once wrapped; the durable operation's `toolset_kind`
    can, and it also avoids importing the optional `mcp` package in this path (#8249).
    """

    mcp_toolset = MCPToolset(StdioTransport(command='python', args=['-m', 'tests.mcp_server']), id='mcp_wrapped')
    prefixed = PrefixedToolset[Any](mcp_toolset, prefix='wrapped')
    prefixed_tool = ToolsetTool(
        toolset=prefixed,
        tool_def=ToolDefinition(name='wrapped_mcp_tool', metadata={'temporal': False}),
        max_retries=1,
        args_validator=TOOL_SCHEMA_VALIDATOR,
    )
    agent = Agent(
        TestModel(),
        name='mcp_wrapped',
        deps_type=type(None),
        toolsets=[prefixed],
        capabilities=[TemporalDurability()],
    )
    durability = TemporalDurability.from_agent(agent)
    assert durability is not None
    with pytest.raises(UserError, match='MCP tools require the use of IO'):
        durability._resolve_temporal_tool_config(  # pyright: ignore[reportPrivateUsage]
            ToolsetCallToolId('mcp', toolset_id='mcp_wrapped'), prefixed_tool, 'wrapped_mcp_tool'
        )


async def test_durability_mcp_instructions_use_operation_activity_summary(monkeypatch: pytest.MonkeyPatch):
    """The common MCP instructions operation retains Temporal's legacy activity summary."""
    mcp_toolset = MCPToolset(
        StdioTransport(command='python', args=['-m', 'tests.mcp_server']),
        id='instructions_summary',
        include_instructions=True,
    )
    agent = Agent(
        TestModel(),
        name='instructions_summary',
        toolsets=[mcp_toolset],
        capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
    )
    durability = TemporalDurability.from_agent(agent)
    assert durability is not None
    wrapped = durability._toolsets_by_id['instructions_summary']  # pyright: ignore[reportPrivateUsage]
    dispatched_summaries: list[str] = []

    async def execute_activity(*args: Any, **config: Any) -> str:
        dispatched_summaries.append(config['summary'])
        return 'server instructions'

    monkeypatch.setattr('pydantic_ai.durable_exec.temporal._operation_backend.execute_activity', execute_activity)
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    with patch('pydantic_ai.durable_exec.temporal._durability.workflow.in_workflow', return_value=True):
        assert await wrapped.get_instructions(ctx) == 'server instructions'
    assert dispatched_summaries == ['get instructions: instructions_summary']


# ==========================================
# TemporalDurability capability — parity with TemporalAgent wrapper tests
# ==========================================
#
# Each test below is the capability-path equivalent of a `TemporalAgent`-based
# test earlier in this file. They assert the same behaviors but use
# `Agent(..., capabilities=[TemporalDurability(...)])` and `AgentPlugin`
# instead of wrapping the agent.


# --- Complex agent: full Logfire span tree ---

complex_durability_for_logfire = TemporalDurability[Deps](
    deps_type=Deps,
    event_stream_handler=event_stream_handler,
    activity_config=BASE_ACTIVITY_CONFIG,
    model_activity_config=ActivityConfig(start_to_close_timeout=timedelta(seconds=90)),
    toolset_activity_config={
        'durability_complex_country': ActivityConfig(start_to_close_timeout=timedelta(seconds=120)),
    },
)


complex_durable_logfire_agent = Agent(
    model,
    deps_type=Deps,
    output_type=Response,
    capabilities=[complex_durability_for_logfire],
    toolsets=[
        FunctionToolset[Deps](tools=[get_country], id='durability_complex_country'),
        MCPToolset(
            StdioTransport(command='python', args=['-m', 'tests.mcp_server']),
            id='durability_complex_mcp',
            init_timeout=20,
        ),
        ExternalToolset(tool_defs=[ToolDefinition(name='external')], id='durability_complex_external'),
    ],
    tools=[get_weather],
    name='durability_complex_agent_logfire',
)


@workflow.defn
class ComplexDurableAgentLogfireWorkflow:
    @workflow.run
    async def run(self, prompt: str, deps: Deps) -> Response:
        result = await complex_durable_logfire_agent.run(prompt, deps=deps)
        return result.output


@pytest.mark.subprocess(reason='connects to `tests.mcp_server` over stdio')
async def test_durability_complex_agent_logfire_span_tree(
    allow_model_requests: None, client_with_logfire: Client, capfire: CaptureLogfire
):
    """Capability-path equivalent of `test_complex_agent_run_in_workflow`.

    Asserts the Logfire span tree shape — span names will use
    `agent__durability_complex_agent_logfire__*` instead of `agent__complex_agent__*`,
    but the structure should otherwise match. Run with `--inline-snapshot=create`
    to populate the expected value on first run; needs a fresh VCR cassette under
    the new test name (record in CI / locally with `--record-mode=once`).
    """
    async with Worker(
        client_with_logfire,
        task_queue=TASK_QUEUE,
        workflows=[ComplexDurableAgentLogfireWorkflow],
        plugins=[AgentPlugin(complex_durable_logfire_agent)],
    ):
        output = await client_with_logfire.execute_workflow(
            ComplexDurableAgentLogfireWorkflow.run,
            args=[
                'Tell me: the capital of the country; the weather there; the product name',
                Deps(country='Mexico'),
            ],
            id=ComplexDurableAgentLogfireWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == snapshot(
            Response(
                answers=[
                    Answer(label='Capital of the country', answer='Mexico City'),
                    Answer(label='Weather in the capital', answer='Sunny'),
                    Answer(label='Product Name', answer='Pydantic AI'),
                ]
            )
        )
    exporter = capfire.exporter

    spans = exporter.exported_spans_as_dict()
    basic_spans_by_id = {
        span['context']['span_id']: BasicSpan(
            parent_id=span['parent']['span_id'] if span['parent'] else None,
            content=attributes.get('event') or attributes.get('logfire.msg') or span['name'],
        )
        for span in spans
        if (attributes := span.get('attributes'))
    }
    root_span = None
    for basic_span in basic_spans_by_id.values():
        if basic_span.parent_id is None:
            root_span = basic_span
        else:
            parent_id = basic_span.parent_id
            parent_span = basic_spans_by_id[parent_id]
            parent_span.children.append(basic_span)

    def _normalize_json_spans(span: BasicSpan) -> None:
        """Normalize non-deterministic tool_call_ids in JSON event spans."""
        for child in span.children:
            if child.content.startswith('{'):
                try:
                    data = json.loads(child.content)
                    _strip_volatile_fields(data)
                    child.content = json.dumps(data)
                except json.JSONDecodeError:
                    pass
            _normalize_json_spans(child)

    def _strip_volatile_fields(obj: dict[str, Any]) -> None:
        for k, v in obj.items():
            if k in ('tool_call_id', 'timestamp'):
                obj[k] = None
            elif isinstance(v, dict):
                _strip_volatile_fields(cast(dict[str, Any], v))

    assert root_span is not None
    drop_fastmcp_client_spans(root_span)
    _normalize_json_spans(root_span)

    assert root_span == snapshot(
        BasicSpan(
            content='StartWorkflow:ComplexDurableAgentLogfireWorkflow',
            children=[
                BasicSpan(content='RunWorkflow:ComplexDurableAgentLogfireWorkflow'),
                BasicSpan(
                    content='durability_complex_agent_logfire run',
                    children=IsList(
                        BasicSpan(
                            content='StartActivity:agent__durability_complex_agent_logfire__mcp_server__durability_complex_mcp__get_tools',
                            children=[
                                BasicSpan(
                                    content='RunActivity:agent__durability_complex_agent_logfire__mcp_server__durability_complex_mcp__get_tools',
                                    children=[BasicSpan(content='tools/list')],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='chat gpt-4o',
                            children=[
                                BasicSpan(
                                    content='StartActivity:agent__durability_complex_agent_logfire__model_request_stream',
                                    children=[
                                        BasicSpan(
                                            content='RunActivity:agent__durability_complex_agent_logfire__model_request_stream',
                                            children=[
                                                BasicSpan(content='ctx.run_step=1'),
                                                BasicSpan(
                                                    content='{"model_name": "gpt-4o-2024-08-06", "provider_name": "openai", "replaces": null, "event_kind": "model_response_start"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "part": {"tool_name": "get_country", "args": "", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "previous_part_kind": null, "canonical_system": null, "event_kind": "part_start"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "{}", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "part": {"tool_name": "get_country", "args": "{}", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "next_part_kind": "tool-call", "canonical_system": null, "event_kind": "part_end"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 1, "part": {"tool_name": "get_product_name", "args": "", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "previous_part_kind": "tool-call", "canonical_system": null, "event_kind": "part_start"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 1, "delta": {"tool_name_delta": null, "args_delta": "{}", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 1, "part": {"tool_name": "get_product_name", "args": "{}", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "next_part_kind": null, "canonical_system": null, "event_kind": "part_end"}'
                                                ),
                                                BasicSpan(
                                                    content=IsStr(
                                                        regex=r'\{"status": "complete", "response": .*"event_kind": "model_response_end"\}'
                                                    )
                                                ),
                                            ],
                                        )
                                    ],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='StartActivity:agent__durability_complex_agent_logfire__event_stream_handler',
                            children=[
                                BasicSpan(
                                    content='RunActivity:agent__durability_complex_agent_logfire__event_stream_handler',
                                    children=[
                                        BasicSpan(content='ctx.run_step=1'),
                                        BasicSpan(
                                            content='{"part": {"tool_name": "get_country", "args": "{}", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "args_valid": true, "event_kind": "function_tool_call"}'
                                        ),
                                        BasicSpan(content='ctx.run_step=1'),
                                        BasicSpan(
                                            content='{"part": {"tool_name": "get_product_name", "args": "{}", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "args_valid": true, "event_kind": "function_tool_call"}'
                                        ),
                                    ],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='running tool: get_country',
                            children=[
                                BasicSpan(
                                    content='StartActivity:agent__durability_complex_agent_logfire__toolset__durability_complex_country__call_tool',
                                    children=[
                                        BasicSpan(
                                            content='RunActivity:agent__durability_complex_agent_logfire__toolset__durability_complex_country__call_tool'
                                        )
                                    ],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='StartActivity:agent__durability_complex_agent_logfire__event_stream_handler',
                            children=[
                                BasicSpan(
                                    content='RunActivity:agent__durability_complex_agent_logfire__event_stream_handler',
                                    children=[
                                        BasicSpan(content='ctx.run_step=1'),
                                        BasicSpan(
                                            content='{"part": {"tool_name": "get_country", "content": "Mexico", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "metadata": null, "timestamp": null, "outcome": "success", "retry": null, "answered_by": null, "part_kind": "tool-return"}, "content": null, "event_kind": "function_tool_result"}'
                                        ),
                                    ],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='running tool: get_product_name',
                            children=[
                                BasicSpan(
                                    content='StartActivity:agent__durability_complex_agent_logfire__mcp_server__durability_complex_mcp__call_tool',
                                    children=[
                                        BasicSpan(
                                            content='RunActivity:agent__durability_complex_agent_logfire__mcp_server__durability_complex_mcp__call_tool',
                                            children=[BasicSpan(content='tools/call get_product_name')],
                                        )
                                    ],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='StartActivity:agent__durability_complex_agent_logfire__event_stream_handler',
                            children=[
                                BasicSpan(
                                    content='RunActivity:agent__durability_complex_agent_logfire__event_stream_handler',
                                    children=[
                                        BasicSpan(content='ctx.run_step=1'),
                                        BasicSpan(
                                            content='{"part": {"tool_name": "get_product_name", "content": "Pydantic AI", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "metadata": null, "timestamp": null, "outcome": "success", "retry": null, "answered_by": null, "part_kind": "tool-return"}, "content": null, "event_kind": "function_tool_result"}'
                                        ),
                                    ],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='chat gpt-4o',
                            children=[
                                BasicSpan(
                                    content='StartActivity:agent__durability_complex_agent_logfire__model_request_stream',
                                    children=[
                                        BasicSpan(
                                            content='RunActivity:agent__durability_complex_agent_logfire__model_request_stream',
                                            children=[
                                                BasicSpan(content='ctx.run_step=2'),
                                                BasicSpan(
                                                    content='{"model_name": "gpt-4o-2024-08-06", "provider_name": "openai", "replaces": null, "event_kind": "model_response_start"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "part": {"tool_name": "get_weather", "args": "", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "previous_part_kind": null, "canonical_system": null, "event_kind": "part_start"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "{\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "city", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\":\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "Mexico", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": " City", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\"}", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "part": {"tool_name": "get_weather", "args": "{\\"city\\":\\"Mexico City\\"}", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "next_part_kind": null, "canonical_system": null, "event_kind": "part_end"}'
                                                ),
                                                BasicSpan(
                                                    content=IsStr(
                                                        regex=r'\{"status": "complete", "response": .*"event_kind": "model_response_end"\}'
                                                    )
                                                ),
                                            ],
                                        )
                                    ],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='StartActivity:agent__durability_complex_agent_logfire__event_stream_handler',
                            children=[
                                BasicSpan(
                                    content='RunActivity:agent__durability_complex_agent_logfire__event_stream_handler',
                                    children=[
                                        BasicSpan(content='ctx.run_step=2'),
                                        BasicSpan(
                                            content='{"part": {"tool_name": "get_weather", "args": "{\\"city\\":\\"Mexico City\\"}", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "args_valid": true, "event_kind": "function_tool_call"}'
                                        ),
                                    ],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='running tool: get_weather',
                            children=[
                                BasicSpan(
                                    content='StartActivity:agent__durability_complex_agent_logfire__toolset__<agent>__call_tool',
                                    children=[
                                        BasicSpan(
                                            content='RunActivity:agent__durability_complex_agent_logfire__toolset__<agent>__call_tool'
                                        )
                                    ],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='StartActivity:agent__durability_complex_agent_logfire__event_stream_handler',
                            children=[
                                BasicSpan(
                                    content='RunActivity:agent__durability_complex_agent_logfire__event_stream_handler',
                                    children=[
                                        BasicSpan(content='ctx.run_step=2'),
                                        BasicSpan(
                                            content='{"part": {"tool_name": "get_weather", "content": "sunny", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "metadata": null, "timestamp": null, "outcome": "success", "retry": null, "answered_by": null, "part_kind": "tool-return"}, "content": null, "event_kind": "function_tool_result"}'
                                        ),
                                    ],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='chat gpt-4o',
                            children=[
                                BasicSpan(
                                    content='StartActivity:agent__durability_complex_agent_logfire__model_request_stream',
                                    children=[
                                        BasicSpan(
                                            content='RunActivity:agent__durability_complex_agent_logfire__model_request_stream',
                                            children=[
                                                BasicSpan(content='ctx.run_step=3'),
                                                BasicSpan(
                                                    content='{"model_name": "gpt-4o-2024-08-06", "provider_name": "openai", "replaces": null, "event_kind": "model_response_start"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "part": {"tool_name": "final_result", "args": "", "tool_call_id": null, "tool_kind": "output", "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "previous_part_kind": null, "canonical_system": null, "event_kind": "part_start"}'
                                                ),
                                                BasicSpan(
                                                    content='{"tool_name": "final_result", "tool_call_id": null, "event_kind": "final_result"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "{\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "answers", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\":[", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "{\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "label", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\":\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "Capital", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": " of", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": " the", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": " country", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\",\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "answer", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\":\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "Mexico", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": " City", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\"},{\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "label", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\":\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "Weather", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": " in", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": " the", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": " capital", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\",\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "answer", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\":\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "Sunny", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\"},{\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "label", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\":\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "Product", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": " Name", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\",\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "answer", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\":\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "P", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "yd", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "antic", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": " AI", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\"}", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "]}", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "part": {"tool_name": "final_result", "args": "{\\"answers\\":[{\\"label\\":\\"Capital of the country\\",\\"answer\\":\\"Mexico City\\"},{\\"label\\":\\"Weather in the capital\\",\\"answer\\":\\"Sunny\\"},{\\"label\\":\\"Product Name\\",\\"answer\\":\\"Pydantic AI\\"}]}", "tool_call_id": null, "tool_kind": "output", "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "next_part_kind": null, "canonical_system": null, "event_kind": "part_end"}'
                                                ),
                                                BasicSpan(
                                                    content=IsStr(
                                                        regex=r'\{"status": "complete", "response": .*"event_kind": "model_response_end"\}'
                                                    )
                                                ),
                                            ],
                                        )
                                    ],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='StartActivity:agent__durability_complex_agent_logfire__event_stream_handler',
                            children=[
                                BasicSpan(
                                    content='RunActivity:agent__durability_complex_agent_logfire__event_stream_handler',
                                    children=[
                                        BasicSpan(content='ctx.run_step=3'),
                                        BasicSpan(
                                            content='{"part": {"tool_name": "final_result", "args": "{\\"answers\\":[{\\"label\\":\\"Capital of the country\\",\\"answer\\":\\"Mexico City\\"},{\\"label\\":\\"Weather in the capital\\",\\"answer\\":\\"Sunny\\"},{\\"label\\":\\"Product Name\\",\\"answer\\":\\"Pydantic AI\\"}]}", "tool_call_id": null, "tool_kind": "output", "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "args_valid": true, "event_kind": "output_tool_call"}'
                                        ),
                                    ],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='StartActivity:agent__durability_complex_agent_logfire__event_stream_handler',
                            children=[
                                BasicSpan(
                                    content='RunActivity:agent__durability_complex_agent_logfire__event_stream_handler',
                                    children=[
                                        BasicSpan(content='ctx.run_step=3'),
                                        BasicSpan(
                                            content='{"part": {"tool_name": "final_result", "content": "Final result processed.", "tool_call_id": null, "tool_kind": "output", "ui_visibility": null, "metadata": null, "timestamp": null, "outcome": "success", "retry": null, "answered_by": null, "part_kind": "tool-return"}, "event_kind": "output_tool_result"}'
                                        ),
                                    ],
                                )
                            ],
                        ),
                        check_order=False,
                    ),
                ),
                BasicSpan(content='CompleteWorkflow:ComplexDurableAgentLogfireWorkflow'),
            ],
        )
    )


# --- Model retry ---


_durability_model_retry_agent = Agent(model, name='durability_model_retry_agent', capabilities=[TemporalDurability()])


@_durability_model_retry_agent.tool_plain
def durability_get_weather_in_city(city: str) -> str:
    if city != 'Mexico City':
        raise ModelRetry('Did you mean Mexico City?')
    return 'sunny'


@workflow.defn
class DurabilityModelRetryWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> AgentRunResult[str]:
        result = await _durability_model_retry_agent.run(prompt)
        return result


async def test_durability_agent_with_model_retry(allow_model_requests: None, client: Client):
    """Capability-path equivalent of `test_temporal_agent_with_model_retry`.

    Needs a fresh VCR cassette (different test name from the wrapper test);
    record locally with `--record-mode=once`.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityModelRetryWorkflow],
        plugins=[AgentPlugin(_durability_model_retry_agent)],
    ):
        wf = await client.start_workflow(
            DurabilityModelRetryWorkflow.run,
            args=['What is the weather in CDMX?'],
            id=DurabilityModelRetryWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        result = await wf.result()
        assert result.output == snapshot('The weather in Mexico City is currently sunny.')
        assert result.all_messages() == snapshot(
            [
                ModelRequest(
                    parts=[UserPromptPart(content='What is the weather in CDMX?', timestamp=IsDatetime())],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='durability_get_weather_in_city',
                            args='{"city":"CDMX"}',
                            tool_call_id='call_TtLEMpCeAhnG48btCDrw8lhl',
                        )
                    ],
                    usage=RequestUsage(
                        input_tokens=48,
                        output_tokens=20,
                        details={
                            'accepted_prediction_tokens': 0,
                            'audio_tokens': 0,
                            'reasoning_tokens': 0,
                            'rejected_prediction_tokens': 0,
                        },
                        cost=Decimal('0.00032'),
                        output_reasoning_tokens=0,
                    ),
                    model_name='gpt-4o-2024-08-06',
                    model_id='openai:gpt-4o',
                    timestamp=IsDatetime(),
                    provider_name='openai',
                    provider_url='https://api.openai.com/v1/',
                    canonical_system='openai',
                    provider_details={
                        'finish_reason': 'tool_calls',
                        'service_tier': 'default',
                        'timestamp': '2026-05-08T21:37:16Z',
                    },
                    provider_response_id='chatcmpl-DdNAiT49qrYrZOaeeAd39RynAa1g7',
                    finish_reason='tool_call',
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                    metadata={'__pydantic_ai__': {'context_window': {'model_name': 'gpt-4o', 'tokens': 128000}}},
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            content='Did you mean Mexico City?',
                            tool_name='durability_get_weather_in_city',
                            tool_call_id='call_TtLEMpCeAhnG48btCDrw8lhl',
                            timestamp=IsDatetime(),
                            outcome='retried',
                            retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                        )
                    ],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='durability_get_weather_in_city',
                            args='{"city":"Mexico City"}',
                            tool_call_id='call_d8k0Vk8dw6eWKFWF8Dj0rCL6',
                        )
                    ],
                    usage=RequestUsage(
                        input_tokens=93,
                        output_tokens=20,
                        details={
                            'accepted_prediction_tokens': 0,
                            'audio_tokens': 0,
                            'reasoning_tokens': 0,
                            'rejected_prediction_tokens': 0,
                        },
                        cost=Decimal('0.0004325'),
                        output_reasoning_tokens=0,
                    ),
                    model_name='gpt-4o-2024-08-06',
                    model_id='openai:gpt-4o',
                    timestamp=IsDatetime(),
                    provider_name='openai',
                    provider_url='https://api.openai.com/v1/',
                    canonical_system='openai',
                    provider_details={
                        'finish_reason': 'tool_calls',
                        'service_tier': 'default',
                        'timestamp': '2026-05-08T21:37:17Z',
                    },
                    provider_response_id='chatcmpl-DdNAjt5pJt1nYbeCdbHGbo4ntTKy8',
                    finish_reason='tool_call',
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                    metadata={'__pydantic_ai__': {'context_window': {'model_name': 'gpt-4o', 'tokens': 128000}}},
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='durability_get_weather_in_city',
                            content='sunny',
                            tool_call_id='call_d8k0Vk8dw6eWKFWF8Dj0rCL6',
                            timestamp=IsDatetime(),
                        )
                    ],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[TextPart(content='The weather in Mexico City is currently sunny.')],
                    usage=RequestUsage(
                        input_tokens=127,
                        output_tokens=10,
                        details={
                            'accepted_prediction_tokens': 0,
                            'audio_tokens': 0,
                            'reasoning_tokens': 0,
                            'rejected_prediction_tokens': 0,
                        },
                        cost=Decimal('0.0004175'),
                        output_reasoning_tokens=0,
                    ),
                    model_name='gpt-4o-2024-08-06',
                    model_id='openai:gpt-4o',
                    timestamp=IsDatetime(),
                    provider_name='openai',
                    provider_url='https://api.openai.com/v1/',
                    canonical_system='openai',
                    provider_details={
                        'finish_reason': 'stop',
                        'service_tier': 'default',
                        'timestamp': '2026-05-08T21:37:18Z',
                    },
                    provider_response_id='chatcmpl-DdNAkzvAFU1knSut20EiutyMs7PZy',
                    finish_reason='stop',
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                    metadata={'__pydantic_ai__': {'context_window': {'model_name': 'gpt-4o', 'tokens': 128000}}},
                ),
            ]
        )


# --- Web search builtin tool ---

_durability_web_search_agent = Agent(
    web_search_model,
    name='durability_web_search_agent',
    capabilities=[
        NativeTool(WebSearchTool(user_location=WebSearchUserLocation(city='Mexico City', country='MX'))),
        TemporalDurability(
            activity_config=BASE_ACTIVITY_CONFIG,
            model_activity_config=ActivityConfig(start_to_close_timeout=timedelta(seconds=300)),
        ),
    ],
)


@workflow.defn
class DurabilityWebSearchAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await _durability_web_search_agent.run(prompt)
        return result.output


async def test_durability_web_search_in_workflow(allow_model_requests: None, client: Client):
    """Capability-path equivalent of `test_web_search_agent_run_in_workflow`.

    Needs a fresh VCR cassette (different test name from the wrapper test);
    record in CI / locally with `--record-mode=once`.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityWebSearchAgentWorkflow],
        plugins=[AgentPlugin(_durability_web_search_agent)],
    ):
        output = await client.execute_workflow(
            DurabilityWebSearchAgentWorkflow.run,
            args=['In one sentence, what is the top news story in my country today?'],
            id=DurabilityWebSearchAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == snapshot(
            "Mexico's central bank cut its benchmark interest rate by 25 basis points to 6.50%--effective today, May 8, 2026--signaling the end of its rate‐cut cycle. ([banxico.org.mx](https://www.banxico.org.mx/publicaciones-y-prensa/anuncios-de-las-decisiones-de-politica-monetaria/%7B8A05C722-0A97-4527-2166-0CE802CE6838%7D.pdf?utm_source=openai))"
        )


# --- @agent.toolset returning an MCP toolset ---

_durability_mcp_dynamic_toolset_agent = Agent(
    model,
    name='durability_mcp_dynamic_toolset_agent',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@_durability_mcp_dynamic_toolset_agent.toolset(id='durability_mcp_toolset')
def _durability_my_mcp_dynamic_toolset(ctx: RunContext[object]) -> MCPToolset[object]:
    # Exercised only by the skipped test below.
    return MCPToolset('https://mcp.deepwiki.com/mcp')  # pragma: no cover


@workflow.defn
class DurabilityMCPDynamicToolsetAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        # This body runs only under the skipped test below.
        result = await _durability_mcp_dynamic_toolset_agent.run(prompt)  # pragma: no cover
        return result.output  # pragma: no cover


@pytest.mark.skip(
    reason=(
        'Pending: replays of this MCP toolset workflow trip the Temporal sandbox with '
        '`Module certifi was imported after initial workflow load`. Issue tracked.'
    )
)
async def test_durability_mcp_dynamic_toolset_in_workflow(allow_model_requests: None, client: Client):
    """Capability-path equivalent of `test_mcp_dynamic_toolset_in_workflow`.

    Needs a fresh VCR cassette (different test name from the wrapper test);
    record in CI / locally with `--record-mode=once`.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityMCPDynamicToolsetAgentWorkflow],
        plugins=[AgentPlugin(_durability_mcp_dynamic_toolset_agent)],
    ):
        output = await client.execute_workflow(
            DurabilityMCPDynamicToolsetAgentWorkflow.run,
            args=['Can you tell me about the pydantic/pydantic-ai repo? Keep it short.'],
            id='test_durability_mcp_dynamic_toolset_workflow',
            task_queue=TASK_QUEUE,
        )
        # The deepwiki MCP server should return info about the pydantic-ai repo
        assert 'pydantic' in output.lower() or 'agent' in output.lower()


# --- MCPToolset over HTTP ---

_durability_mcptoolset_agent = Agent(
    model,
    name='durability_mcptoolset_agent',
    toolsets=[MCPToolset('https://mcp.deepwiki.com/mcp', id='durability_deepwiki')],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class DurabilityMCPToolsetAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        # This body runs only under the skipped test below.
        result = await _durability_mcptoolset_agent.run(prompt)  # pragma: no cover
        return result.output  # pragma: no cover


@pytest.mark.skip(
    reason=(
        'Pending: replays of this MCP toolset workflow trip the Temporal sandbox with '
        '`Module certifi was imported after initial workflow load`. Issue tracked.'
    )
)
async def test_durability_mcptoolset_in_workflow(allow_model_requests: None, client: Client):
    """Capability-path equivalent of `test_mcptoolset_in_temporal_workflow`.

    Needs a fresh VCR cassette (different test name from the wrapper test);
    record in CI / locally with `--record-mode=once`.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityMCPToolsetAgentWorkflow],
        plugins=[AgentPlugin(_durability_mcptoolset_agent)],
    ):
        output = await client.execute_workflow(
            DurabilityMCPToolsetAgentWorkflow.run,
            args=['Can you tell me more about the pydantic/pydantic-ai repo? Keep your answer short'],
            id=DurabilityMCPToolsetAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == snapshot()


@workflow.defn
class DurabilityRuntimeFunctionToolsetWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await simple_durable_agent.run(prompt, toolsets=[FunctionToolset()])
        return result.output  # pragma: no cover


async def test_durability_rejects_runtime_executing_toolsets_in_workflow(allow_model_requests: None, client: Client):
    """Capability-path equivalent of `test_temporal_agent_run_in_workflow_with_executing_toolsets`.

    Executing toolsets can't be added per-run inside a workflow because their activities must
    be registered with the worker before the workflow runs.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityRuntimeFunctionToolsetWorkflow],
        plugins=[AgentPlugin(simple_durable_agent)],
    ):
        with workflow_raises(
            UserError,
            snapshot(
                "FunctionToolset cannot be added at runtime with Temporal, because toolsets that execute their own tools or resolve dynamically must be registered for durable execution when the agent is constructed. Pass them to the agent constructor instead -- not to `run(toolsets=...)` or `override(toolsets=...)`, and not via a post-construction `@agent.toolset`. Non-executing toolsets like `ExternalToolset` can be passed at runtime. Async tools that don't need durable wrapping can opt out with durable=False (or metadata={'temporal': False}, which takes precedence when set) to be allowed at runtime."
            ),
        ):
            await client.execute_workflow(
                DurabilityRuntimeFunctionToolsetWorkflow.run,
                args=['What is the capital of Mexico?'],
                id=DurabilityRuntimeFunctionToolsetWorkflow.__name__,
                task_queue=TASK_QUEUE,
            )


@workflow.defn
class DurabilityOverriddenExecutingToolsetWorkflow:
    @workflow.run
    async def run(self, kind: str) -> None:
        toolsets = {
            'function': FunctionToolset(id='override_fn'),
            'mcp': MCPToolset(StdioTransport(command='python', args=['-m', 'tests.mcp_server']), id='override_mcp'),
            'dynamic': DynamicToolset(lambda _: FunctionToolset(), id='override_dynamic'),
        }
        with simple_durable_agent.override(toolsets=[toolsets[kind]]):
            await simple_durable_agent.run('Hello')


@pytest.mark.parametrize('kind', ['function', 'mcp', 'dynamic'])
async def test_durability_rejects_overridden_executing_toolsets_in_workflow(client: Client, kind: str):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityOverriddenExecutingToolsetWorkflow],
        plugins=[AgentPlugin(simple_durable_agent)],
    ):
        labels = {'function': 'FunctionToolset', 'mcp': 'MCPToolset', 'dynamic': 'DynamicToolset'}
        message = (
            f"{labels[kind]} 'override_{'fn' if kind == 'function' else kind}' cannot be added at runtime with "
            'Temporal, because toolsets that execute their own tools or resolve dynamically must be registered '
            'for durable execution when the agent is constructed. Pass them to the agent constructor instead -- '
            'not to `run(toolsets=...)` or `override(toolsets=...)`, and not via a post-construction '
            '`@agent.toolset`. Non-executing toolsets like `ExternalToolset` can be passed at runtime.'
        ) + (
            " Async tools that don't need durable wrapping can opt out with durable=False (or "
            "metadata={'temporal': False}, which takes precedence when set) to be allowed at runtime."
            if kind == 'function'
            else ''
        )
        with workflow_raises(UserError, message):
            await client.execute_workflow(
                DurabilityOverriddenExecutingToolsetWorkflow.run,
                args=[kind],
                id=f'{DurabilityOverriddenExecutingToolsetWorkflow.__name__}-{kind}',
                task_queue=TASK_QUEUE,
            )


async def test_durability_allows_overridden_toolsets_outside_workflow(allow_model_requests: None):
    with simple_durable_agent.override(toolsets=[FunctionToolset(id='override_outside')]):
        result = await simple_durable_agent.run('Hello outside')
    assert result.output == 'Echo: Hello outside'
