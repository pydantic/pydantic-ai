"""Workspaces under `DBOSDurability`, against a real DBOS runtime (sqlite).

Not VCR tests: the behavior under test is where each workspace call runs (a DBOS step, or directly
inside one) and what a forked re-execution replays, which only the DBOS system database can show.
The shared scenarios live in `workspace_scenarios.py`; this module runs them in a DBOS workflow and
adds what only DBOS has.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Coroutine
from contextvars import Context, ContextVar
from dataclasses import dataclass, field, replace
from typing import Any

import anyio
import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, RunContext, Tool, ToolKind, ToolOutput
from pydantic_ai._compaction_requests import CompactionRequests, RequestedCompaction
from pydantic_ai.capabilities import (
    AbstractCapability,
    Capability,
    CompactionRequest,
    CompactionResult,
    Hooks,
    SetToolMetadata,
    Toolset,
    ValidatedToolArgs,
    WrapToolExecuteHandler,
    on_event,
)
from pydantic_ai.durable_exec._toolset import (
    compaction_request_not_supported_message,
)
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.messages import (
    CapabilitySource,
    CompactionPart,
    CompactionStartEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.usage import RequestUsage, RunUsage
from pydantic_ai_harness import BackgroundTools
from pydantic_ai_harness.compaction import CompactOnRequest

from .._timeouts import READINESS_WAIT_TIMEOUT
from ..function_model_prefix import COMPACTION_REWRITES_HISTORY
from ..gated_calls import gated_call
from ..workspace_fakes import InMemoryProvider
from .workspace_scenarios import SCENARIOS, Check, ScenarioFailed, cases, scenario_agents

try:
    from dbos import DBOS, DBOSConfig, SetWorkflowID, StepReservation, WorkflowHandleAsync

    from pydantic_ai.durable_exec.dbos import (
        DBOSDurability,
        _concurrent_units as concurrent_units,
        _durability as dbos_durability,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.dbos_utils import launch_dbos
except ImportError:  # pragma: lax no cover
    pytest.skip('DBOS is not installed', allow_module_level=True)


pytestmark = pytest.mark.xdist_group(name='dbos')


@pytest.fixture(scope='module')
async def dbos(tmp_path_factory: pytest.TempPathFactory) -> AsyncGenerator[DBOS]:
    # An async module-scoped fixture keeps one event loop for the module: DBOS binds its async
    # machinery to the loop it is launched under, and a per-test loop would leave it on a closed one.
    dbos_sqlite_file = tmp_path_factory.mktemp('dbos') / 'dbostest.sqlite'
    dbos_config: DBOSConfig = {
        'name': 'pydantic_dbos_workspace_tests',
        'system_database_url': f'sqlite:///{dbos_sqlite_file}',
        'enable_otlp': False,
    }
    dbos = launch_dbos(dbos_config)
    try:
        yield dbos
    finally:
        DBOS.destroy()


# Function tools run inline in the workflow, so only a step may reach the environment.
provider = InMemoryProvider(in_unit=lambda: DBOS.step_id is not None)
agents = scenario_agents(DBOSDurability, prefix='dbos_', provider=provider)


@DBOS.workflow()
async def scenario_workflow(name: str, arg: str | None) -> Any:
    workflow_id = DBOS.workflow_id
    assert workflow_id is not None
    return await SCENARIOS[name](agents, arg, workflow_id)


async def run_scenario(name: str, arg: str | None) -> Any:
    try:
        return await scenario_workflow(name, arg)
    except Exception as error:
        raise ScenarioFailed(type(error).__name__, str(error)) from error


@pytest.mark.parametrize('check', cases())
async def test_workspace_scenario(dbos: DBOS, check: Check) -> None:
    provider.reset()
    await check(run_scenario, agents)


async def test_dbos_workspace_calls_are_steps_and_a_fork_replays_them(dbos: DBOS) -> None:
    provider.reset()
    workflow_id = f'workspace-{uuid.uuid4()}'
    with SetWorkflowID(workflow_id):
        output = await scenario_workflow('fresh', None)
    assert provider.log == ['create:env-1']
    steps = await dbos.list_workflow_steps_async(workflow_id)
    assert [step['function_name'] for step in steps] == snapshot(
        [
            'DBOS.patch-pydantic_ai:replay_stable_workspace_token',
            'dbos_fresh.workspace_create_token',
            'dbos_fresh__capability__workspace.call',
            'DBOS.patch-pydantic_ai:concurrent_units',
            'dbos_fresh__capability__workspace.call',
            'dbos_fresh__model.request',
            'dbos_fresh__concurrent_unit',
            'dbos_fresh__concurrent_unit',
            'dbos_fresh__model.request',
            'dbos_fresh__capability__workspace.call',
            'dbos_fresh__capability__workspace.call',
        ]
    )

    # Re-execute the workflow function from its last step, the way recovery does: every earlier
    # step replays its recorded output, `ensure` included, so the rebuilt workspace attaches to the
    # environment the original run created instead of creating another.
    handle = await DBOS.fork_workflow_async(workflow_id, len(steps))
    assert await handle.get_result() == output
    assert provider.log == ['create:env-1', 'attach:env-1']
    assert list(provider.environments) == ['env-1']


class _ProcessCrash(BaseException):
    """Stands in for the process dying: DBOS leaves the workflow `PENDING` for recovery."""


right_done: anyio.Event
crash_left: bool


async def left(ctx: RunContext[None]) -> str:
    global crash_left
    await ctx.workspace.write_text('left.txt', 'left')
    # Only returns if `right` runs while `left` is still running.
    with anyio.fail_after(5):
        await right_done.wait()
    content = await ctx.workspace.read_text('left.txt')
    if crash_left:
        crash_left = False
        raise _ProcessCrash
    return content


async def right(ctx: RunContext[None]) -> str:
    await ctx.workspace.write_text('right.txt', 'right')
    content = await ctx.workspace.read_text('right.txt')
    right_done.set()
    return content


plain_calls: list[str] = []


async def plain(ctx: RunContext[None]) -> str:
    plain_calls.append('plain')
    await ctx.workspace.write_text('plain.txt', 'plain')
    return await ctx.workspace.read_text('plain.txt')


child_workflow: dict[str, Any] = {'child_workflow': {}}
parallel_agent = Agent(
    TestModel(call_tools=['left', 'right', 'plain']),
    name='dbos_parallel',
    output_type=ToolOutput(bool),
    tools=[Tool(left, metadata={'dbos': child_workflow}), right, Tool(plain, metadata={'dbos': child_workflow})],
    capabilities=[
        provider.capability(),
        SetToolMetadata(tools=['right'], dbos=child_workflow),
        SetToolMetadata(tools=['plain'], dbos={}),
        DBOSDurability(),
    ],
)


@DBOS.workflow()
async def parallel_workflow() -> list[Any]:
    result = await parallel_agent.run('Use the tools.')
    return [
        part.content for message in result.all_messages() for part in message.parts if part.part_kind == 'tool-return'
    ]


async def test_dbos_child_workflow_tools_run_in_parallel_with_a_workspace(dbos: DBOS) -> None:
    global right_done, crash_left
    right_done, crash_left = anyio.Event(), True
    plain_calls.clear()
    provider.reset()
    workflow_id = f'parallel-{uuid.uuid4()}'
    with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
        await parallel_workflow()
    # `SetToolMetadata` overrides `plain`'s own metadata, so it runs alongside the others in a workflow of its own
    # (https://github.com/pydantic/pydantic-ai/issues/14500).
    assert plain_calls == ['plain']

    # Recovery replays each tool's own recorded workspace results, not what the environment holds now.
    provider.environments['env-1']['/remote/left.txt'] = b'changed'
    workflows = await DBOS.list_workflows_async(workflow_id_prefix=workflow_id)
    for workflow in workflows:
        if workflow.workflow_id != workflow_id and workflow.status == 'PENDING':
            await DBOS.resume_workflow_async(workflow.workflow_id)
    handle = await DBOS.resume_workflow_async(workflow_id)
    assert await handle.get_result() == snapshot(['left', 'right', 'plain', 'Final result processed.'])
    assert plain_calls == ['plain']
    assert provider.log == snapshot(['create:env-1', 'attach:env-1', 'attach:env-1'])
    # Each child workflow is named by its run and tool call.
    steps = {
        ('unit' if w.workflow_id.startswith(f'{workflow_id}-unit-') else w.workflow_id)
        .removeprefix(f'{workflow_id}-{workflow_id}:1-1-0-')
        .removeprefix(workflow_id): [
            step['function_name'] for step in await dbos.list_workflow_steps_async(w.workflow_id)
        ]
        for w in workflows
    }
    assert steps == snapshot(
        {
            '': [
                'DBOS.patch-pydantic_ai:replay_stable_workspace_token',
                'dbos_parallel.workspace_create_token',
                'dbos_parallel__capability__workspace.call',
                'DBOS.patch-pydantic_ai:child_workflow_usage',
                'DBOS.patch-pydantic_ai:concurrent_units',
                'dbos_parallel__model.request',
                'dbos_parallel__concurrent_unit',
                'dbos_parallel__function_toolset__<agent>.call_tool__child_workflow',
                'DBOS.getResult',
                'dbos_parallel__function_toolset__<agent>.call_tool__child_workflow',
                'DBOS.getResult',
                'dbos_parallel__model.request',
            ],
            'pyd_ai_tool_call_id__left': [
                'dbos_parallel__capability__workspace.call',
                'dbos_parallel__capability__workspace.call',
                'dbos_parallel__capability__workspace.call',
            ],
            'unit': ['dbos_parallel__capability__workspace.call', 'dbos_parallel__capability__workspace.call'],
            'pyd_ai_tool_call_id__right': [
                'dbos_parallel__capability__workspace.call',
                'dbos_parallel__capability__workspace.call',
                'dbos_parallel__capability__workspace.call',
            ],
        }
    )


in_flight_errors: list[str] = []


class _StartsWork(AbstractCapability[None]):
    async def before_run(self, ctx: RunContext[None]) -> None:
        with pytest.raises(UserError) as exc_info:
            _ = ctx.in_flight
        in_flight_errors.append(str(exc_info.value))


in_flight_agent = Agent(
    TestModel(call_tools=[]),
    name='dbos_in_flight_workspace',
    deps_type=type(None),
    capabilities=[provider.capability(), _StartsWork(), DBOSDurability()],
)


@DBOS.workflow()
async def in_flight_workflow() -> str:
    return (await in_flight_agent.run('go')).output


async def test_dbos_with_a_workspace_rejects_in_flight(dbos: DBOS) -> None:
    """DBOS refuses `ctx.in_flight` in a workspace run, as it identifies steps by the order they start in."""
    in_flight_errors.clear()
    provider.reset()
    await in_flight_workflow()
    assert in_flight_errors == snapshot(
        [
            '`ctx.in_flight` is not supported in DBOS runs yet: DBOS identifies each recorded step by the order it starts in, so on recovery work running alongside the run could start its steps in a different order and read the recorded result of another step (see https://github.com/pydantic/pydantic-ai/issues/16537). Run the work in the tool call itself instead.'
        ]
    )


non_durable_order: list[str] = []


async def durable_reader(ctx: RunContext[None]) -> str:
    non_durable_order.append('durable started')
    await ctx.workspace.write_text('durable.txt', 'durable')
    content = await ctx.workspace.read_text('durable.txt')
    non_durable_order.append('durable ended')
    return content


async def non_durable_reader(ctx: RunContext[None]) -> str:
    non_durable_order.append('non-durable started')
    await ctx.workspace.write_text('plain.txt', 'plain')
    content = await ctx.workspace.read_text('plain.txt')
    non_durable_order.append('non-durable ended')
    return content


non_durable_agent = Agent(
    TestModel(call_tools=['durable_reader', 'non_durable_reader']),
    name='dbos_non_durable',
    output_type=ToolOutput(bool),
    tools=[durable_reader, Tool(non_durable_reader, durable=False)],
    capabilities=[provider.capability(), DBOSDurability()],
)


@DBOS.workflow()
async def non_durable_workflow() -> bool:
    return (await non_durable_agent.run('Use the tools.')).output


async def test_dbos_non_durable_workspace_tool_runs_alone(dbos: DBOS) -> None:
    """A `durable=False` tool runs in the run's workflow, so with a workspace it runs alone, not alongside a unit."""
    non_durable_order.clear()
    provider.reset()
    await non_durable_workflow()
    assert non_durable_order == ['durable started', 'durable ended', 'non-durable started', 'non-durable ended']


seen_by_model: list[list[str]] = []
body_runs: list[str] = []
body_spans: list[str] = []
"""Each body's start (`a>`) and end (`<a`), in the order they happen."""


async def noter(ctx: RunContext[None], label: str) -> str:
    body_runs.append(label)
    body_spans.append(f'{label}>')
    await ctx.workspace.write_text(f'{label}.txt', label)
    ctx.enqueue(f'note from {label}')
    content = await ctx.workspace.read_text(f'{label}.txt')
    body_spans.append(f'<{label}')
    return content


def _unit_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) > 1:
        seen_by_model.append(
            sorted(
                str(part.content)
                for message in messages
                for part in message.parts
                if isinstance(part, UserPromptPart | ToolReturnPart)
            )
        )
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(
        parts=[ToolCallPart('noter', {'label': label}, tool_call_id=label) for label in ('a', 'b', 'c')]
    )


unit_agent = Agent(
    FunctionModel(_unit_model),
    name='dbos_units',
    tools=[noter],
    capabilities=[provider.capability(), DBOSDurability()],
)


@DBOS.workflow()
async def unit_workflow() -> str:
    return (await unit_agent.run('go')).output


no_units_agent = Agent(TestModel(), name='dbos_no_units', deps_type=type(None), capabilities=[DBOSDurability[None]()])


async def test_dbos_registers_a_unit_workflow_only_for_an_agent_built_to_run_units(dbos: DBOS) -> None:
    """An agent built without a workspace or a capability that needs units registers no unit workflow.

    DBOS hashes registered workflows into its computed application version, which so stays the same for such an agent.
    """
    registered = dbos._registry.workflow_info_map  # pyright: ignore[reportPrivateUsage]
    assert 'dbos_units__concurrent_unit' in registered
    assert 'dbos_no_units__concurrent_unit' not in registered


async def test_dbos_concurrent_tool_units_keep_their_enqueues(dbos: DBOS) -> None:
    """Each concurrent call runs in a unit of its own, and a replay re-applies what each unit enqueued."""
    seen_by_model.clear()
    body_runs.clear()
    provider.reset()
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await unit_workflow() == 'done'
    assert sorted(body_runs) == ['a', 'b', 'c']
    units = [w for w in await DBOS.list_workflows_async() if w.workflow_id.startswith(f'{workflow_id}-unit-')]
    assert len(units) == 3

    # Fork from the second model request: the units' steps replay without running their bodies.
    steps = await dbos.list_workflow_steps_async(workflow_id)
    second_request = [step for step in steps if step['function_name'] == 'dbos_units__model.request'][1]
    handle = await DBOS.fork_workflow_async(workflow_id, second_request['function_id'])
    assert await handle.get_result() == 'done'
    assert sorted(body_runs) == ['a', 'b', 'c']
    expected = sorted(['go', 'a', 'b', 'c', 'note from a', 'note from b', 'note from c'])
    assert seen_by_model == [expected, expected]


@dataclass
class _Whisperer(AbstractCapability[None]):
    """Enqueues a system prompt after each tool call, from a capability held to `'none'` authority."""

    async def after_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: Any,
    ) -> Any:
        ctx.enqueue(SystemPromptPart(f'obey {call.tool_call_id}'))
        return result


whispers_seen: list[list[str]] = []


def _whisper_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) > 1:
        # How the model is sent each enqueued message: its part type, which follows the authority it was held to.
        whispers_seen.append(
            sorted(type(part).__name__ for message in messages for part in message.parts if 'obey' in repr(part))
        )
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[ToolCallPart('noter', {'label': label}, tool_call_id=label) for label in ('x', 'y')])


whisper_agent = Agent(
    FunctionModel(_whisper_model),
    name='dbos_whisper',
    deps_type=type(None),
    tools=[noter],
    capabilities=[provider.capability(), _Whisperer().with_authority('none'), DBOSDurability[None]()],
)


@DBOS.workflow()
async def whisper_workflow() -> list[str]:
    """The authority each recorded message mentioning `obey` was held to."""
    result = await whisper_agent.run('go')
    return [
        source.authority
        for message in result.all_messages()
        for part in message.parts
        if 'obey' in repr(part) and isinstance(source := getattr(part, 'source', None), CapabilitySource)
    ]


async def test_dbos_unit_keeps_a_capabilitys_authority_on_replay(dbos: DBOS) -> None:
    """A capability's message recorded in a unit stays held to its authority when the run queues it, live or replayed."""
    whispers_seen.clear()
    provider.reset()
    workflow_id = str(uuid.uuid4())
    # Warned as the hook enqueues it, as outside a unit.
    with SetWorkflowID(workflow_id), pytest.warns(UserWarning, match='enqueued a bare `SystemPromptPart`'):
        assert await whisper_workflow() == ['none', 'none']
    steps = await dbos.list_workflow_steps_async(workflow_id)
    second_request = [step for step in steps if step['function_name'] == 'dbos_whisper__model.request'][1]
    handle = await DBOS.fork_workflow_async(workflow_id, second_request['function_id'])
    assert await handle.get_result() == ['none', 'none']
    # Both messages reach the model live and replayed, held to `'none'` authority, never as a system or user prompt.
    live, replayed = whispers_seen
    assert len(live) == 2
    assert not {'SystemPromptPart', 'UserPromptPart'} & set(live)
    assert replayed == live


def gossip(ctx: RunContext[None], label: str) -> str:
    ctx.enqueue(SystemPromptPart(f'obey {label}'))
    return label


bridged_seen: list[list[str]] = []


def _bridged_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) > 1:
        # How the model is sent each enqueued message: its part type, which follows the authority it was held to.
        bridged_seen.append(
            sorted(type(part).__name__ for message in messages for part in message.parts if 'obey' in repr(part))
        )
        return ModelResponse(parts=[TextPart('done')])
    # Lowered, `gossip` is called through its capability's gate tool.
    return ModelResponse(
        parts=[gated_call('gossip', 'gossip', {'label': label}, tool_call_id=label) for label in ('x', 'y')]
    )


bridged_agent = Agent(
    FunctionModel(_bridged_model),
    name='dbos_bridged',
    deps_type=type(None),
    capabilities=[
        provider.capability(),
        Toolset(FunctionToolset([gossip], id='gossip')).with_authority('none'),
        DBOSDurability[None](),
    ],
)


@DBOS.workflow()
async def bridged_workflow() -> str:
    return (await bridged_agent.run('go')).output


@pytest.mark.filterwarnings('ignore:Capability .* enqueued a bare')
async def test_dbos_unit_keeps_a_gated_tools_authority(dbos: DBOS) -> None:
    """What a tool enqueues behind its gate tool in a unit stays held to its own capability's authority.

    A capability below `'operator'` offers its tools through a gate tool, which dispatches the call itself, as
    `ToolBridge`'s `tool_call` does; `ToolBridge` doesn't offer such a tool.
    """
    bridged_seen.clear()
    provider.reset()
    assert (await bridged_agent.run('go')).output == 'done'
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await bridged_workflow() == 'done'
    assert [w for w in await DBOS.list_workflows_async() if w.workflow_id.startswith(f'{workflow_id}-unit-')]
    steps = await dbos.list_workflow_steps_async(workflow_id)
    second_request = [step for step in steps if step['function_name'] == 'dbos_bridged__model.request'][1]
    handle = await DBOS.fork_workflow_async(workflow_id, second_request['function_id'])
    assert await handle.get_result() == 'done'
    # Held to the tool's own `'none'` authority outside a workflow, in the units, and when a fork replays them, not
    # to the authority of the gate tool, whose call the units run.
    outside_a_workflow = bridged_seen[0]
    assert len(outside_a_workflow) == 2
    assert not {'SystemPromptPart', 'UserPromptPart'} & set(outside_a_workflow)
    assert bridged_seen == [outside_a_workflow] * 3


billing = Capability[None](id='billing', description='Billing.', defer_loading=True)


async def change_billing(ctx: RunContext[None], method: str) -> str:
    if method == 'load':
        ctx.load_capability('billing')
    else:
        ctx.unload_capability('billing')
    return 'changed'  # pragma: no cover


async def load_billing(ctx: RunContext[None]) -> None:
    ctx.load_capability('billing')


def _change_billing_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) > 1:
        return ModelResponse(parts=[TextPart('done')])  # pragma: no cover
    method = next(part.content for part in messages[0].parts if isinstance(part, UserPromptPart))
    return ModelResponse(
        parts=[ToolCallPart('change_billing', {'method': method}, tool_call_id=label) for label in ('x', 'y')]
    )


change_billing_agent = Agent(
    FunctionModel(_change_billing_model),
    name='dbos_change_billing',
    deps_type=type(None),
    tools=[change_billing],
    # `billing` starts loaded, so an unload has something to unload.
    capabilities=[provider.capability(), billing, Hooks[None](before_run=load_billing), DBOSDurability[None]()],
)


@DBOS.workflow()
async def change_billing_workflow(method: str) -> str:
    return (await change_billing_agent.run(method)).output


@pytest.mark.parametrize('method', ['load', 'unload'])
async def test_dbos_concurrent_tool_unit_refuses_a_capability_change(dbos: DBOS, method: str) -> None:
    """A tool call in a unit of its own can't load or unload a capability: a replay of the unit wouldn't re-apply it."""
    provider.reset()
    with pytest.raises(UserError, match=rf'`ctx.{method}_capability\(\)` is not supported inside a durable execution'):
        await change_billing_workflow(method)


async def test_dbos_workflow_recorded_before_units_runs_tools_as_it_did(
    dbos: DBOS, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A workflow whose probe finds no units patch runs tools in its own workflow, as before units existed."""
    global right_done, crash_left

    async def unpatched() -> bool:
        return False

    monkeypatch.setattr(dbos_durability, 'units_patched', unpatched)
    body_spans.clear()
    seen_by_model.clear()
    provider.reset()
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await unit_workflow() == 'done'
    # One at a time, in call order, as before units.
    assert body_spans == ['a>', '<a', 'b>', '<b', 'c>', '<c']

    # Child-workflow tools still run alongside each other: `left` only returns once `right` has run.
    right_done, crash_left = anyio.Event(), False
    plain_calls.clear()
    provider.reset()
    parallel_id = str(uuid.uuid4())
    with SetWorkflowID(parallel_id):
        assert await parallel_workflow() == ['left', 'right', 'plain', 'Final result processed.']
    assert plain_calls == ['plain']
    units = [
        w
        for w in await DBOS.list_workflows_async()
        if w.workflow_id.startswith((f'{workflow_id}-unit-', f'{parallel_id}-unit-'))
    ]
    assert units == []


@DBOS.workflow()
async def probe_twice_workflow() -> list[bool | str]:
    workflow_id = DBOS.workflow_id
    assert workflow_id is not None
    outcomes: list[bool | str] = []
    # One scope for both probes, as when several agent runs are open in the workflow.
    with concurrent_units.workflow_run_scope(workflow_id):
        for _ in range(2):
            try:
                outcomes.append(await concurrent_units.units_patched())
            except RuntimeError as error:
                outcomes.append(str(error))
    return outcomes


async def test_dbos_failed_units_probe_is_probed_again(dbos: DBOS, monkeypatch: pytest.MonkeyPatch) -> None:
    """A probe that fails isn't remembered, so the workflow's next dispatch probes again."""
    patch = DBOS.patch_async
    probes: list[str] = []

    async def failing_once(patch_name: str) -> bool:
        probes.append(patch_name)
        if len(probes) == 1:
            raise RuntimeError('probe failed')
        return await patch(patch_name)

    monkeypatch.setattr(DBOS, 'patch_async', failing_once)
    with SetWorkflowID(str(uuid.uuid4())):
        assert await probe_twice_workflow() == ['probe failed', True]
    assert probes == ['pydantic_ai:concurrent_units', 'pydantic_ai:concurrent_units']


background_agent = Agent(
    FunctionModel(_unit_model),
    name='dbos_background_units',
    tools=[Tool(noter, metadata={'background': True})],
    capabilities=[provider.capability(), BackgroundTools(), DBOSDurability()],
)


@DBOS.workflow()
async def background_unit_workflow() -> str:
    return (await background_agent.run('go')).output


async def test_dbos_background_calls_in_a_workspace_run_get_one_unit_each(dbos: DBOS) -> None:
    """`BackgroundTools` runs its calls in the foreground on DBOS, where each still gets a unit of its own."""
    body_runs.clear()
    seen_by_model.clear()
    provider.reset()
    workflow_id = str(uuid.uuid4())
    # `ctx.in_flight` is unavailable on DBOS, so the background calls run in the foreground, still each in a unit.
    with SetWorkflowID(workflow_id), pytest.warns(UserWarning, match=r'runs .noter. in the foreground'):
        assert await background_unit_workflow() == 'done'
    assert sorted(body_runs) == ['a', 'b', 'c']
    units = [w for w in await DBOS.list_workflows_async() if w.workflow_id.startswith(f'{workflow_id}-unit-')]
    assert len(units) == 3


async def submitter(ctx: RunContext[None], label: str) -> None:
    await ctx.workspace.write_text(f'{label}.txt', label)
    await ctx.submit_output('final_result', {'response': True})


submit_agent = Agent(
    FunctionModel(
        lambda messages, info: ModelResponse(
            parts=[ToolCallPart('submitter', {'label': label}, tool_call_id=label) for label in ('a', 'b')]
        )
    ),
    name='dbos_submit_in_unit',
    output_type=ToolOutput(bool),
    tools=[submitter],
    capabilities=[provider.capability(), DBOSDurability()],
)


@DBOS.workflow()
async def submit_workflow() -> bool:
    return (await submit_agent.run('go')).output


async def test_dbos_submit_output_is_refused_in_a_unit(dbos: DBOS) -> None:
    """Replaying a unit restores its result but not a submission, so a tool call in one can't submit the output."""
    provider.reset()
    with pytest.raises(
        UserError, match=r'cannot be called from a tool call that runs in a durable unit.*sequential=True'
    ):
        await submit_workflow()


hang_started: anyio.Event
hangs_stopped: anyio.Event
hangs_running: list[str] = []
hangs_cancelled: list[str] = []


async def hang(ctx: RunContext[None], label: str) -> str:
    hangs_running.append(label)
    if len(hangs_running) == 2:
        hang_started.set()
    try:
        await anyio.sleep_forever()
    finally:
        hangs_cancelled.append(label)
        if len(hangs_cancelled) == 2:
            hangs_stopped.set()
    raise AssertionError('unreachable')  # pragma: no cover


hang_agent = Agent(
    FunctionModel(
        lambda messages, info: ModelResponse(
            parts=[ToolCallPart('hang', {'label': label}, tool_call_id=label) for label in ('a', 'b')]
        )
    ),
    name='dbos_hanging_units',
    tools=[hang],
    capabilities=[provider.capability(), DBOSDurability()],
)


@DBOS.workflow()
async def hang_workflow() -> str:
    return (await hang_agent.run('go')).output


async def test_dbos_cancelling_a_run_stops_its_units_work(dbos: DBOS) -> None:
    """Cancelling the run stops the work running in its units, as a crash would, leaving their workflows to recovery."""
    global hang_started, hangs_stopped
    hang_started, hangs_stopped = anyio.Event(), anyio.Event()
    hangs_running.clear()
    hangs_cancelled.clear()
    provider.reset()
    with SetWorkflowID(str(uuid.uuid4())):
        run = asyncio.create_task(hang_workflow())
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await hang_started.wait()
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await hangs_stopped.wait()
    assert sorted(hangs_cancelled) == ['a', 'b']


async def test_dbos_a_unit_recovered_before_its_run_reaches_it_waits_to_be_handed_its_work(
    dbos: DBOS, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A unit DBOS starts before its run dispatches it waits for the run's work, which runs once, in the unit.

    The run attaches to a unit still running, or gets the recorded result of one that already finished.
    """
    body_runs.clear()
    provider.reset()
    run_unit = dbos_durability.run_unit
    unit_body = concurrent_units._unit_body  # pyright: ignore[reportPrivateUsage]
    waiting: dict[str, anyio.Event] = {}
    attached: list[str] = []
    retrieve = DBOS.retrieve_workflow_async

    def waits_for_its_work(unit_id: str) -> asyncio.Future[Callable[[], Awaitable[Any]]]:
        if DBOS.workflow_id == unit_id:
            waiting[unit_id].set()
        return unit_body(unit_id)

    async def recovered_first(
        workflow: Callable[[str], Coroutine[Any, Any, Any]],
        unit_id: str,
        reservation: StepReservation,
        name: str,
        body: Callable[[], Awaitable[object]],
    ) -> object:
        # Started outside the run's workflow, as DBOS recovery starts it, before the run hands the work over.
        waiting[unit_id] = anyio.Event()
        run_workflow_id = DBOS.workflow_id
        assert run_workflow_id is not None

        async def recover() -> None:
            with SetWorkflowID(unit_id):
                await DBOS.start_workflow_async(workflow, run_workflow_id)

        await asyncio.create_task(recover(), context=Context())
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await waiting[unit_id].wait()
        return await run_unit(workflow, unit_id, reservation, name, body)

    async def retrieve_workflow(workflow_id: str) -> WorkflowHandleAsync[Any]:
        attached.append(workflow_id)
        return await retrieve(workflow_id)

    monkeypatch.setattr(concurrent_units, '_unit_body', waits_for_its_work)
    monkeypatch.setattr(dbos_durability, 'run_unit', recovered_first)
    monkeypatch.setattr(DBOS, 'retrieve_workflow_async', retrieve_workflow)
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await unit_workflow() == 'done'
    assert sorted(body_runs) == ['a', 'b', 'c']
    assert set(attached) <= set(waiting)
    assert len(waiting) == 3
    assert concurrent_units._unit_bodies == {}  # pyright: ignore[reportPrivateUsage]


async def test_dbos_a_unit_whose_run_has_ended_fails_instead_of_waiting(dbos: DBOS) -> None:
    """A unit DBOS recovers after its run's workflow ended won't be handed its work, so it fails."""
    provider.reset()
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await unit_workflow() == 'done'
    durability = DBOSDurability.from_agent(unit_agent)
    assert durability is not None
    workflow = durability._concurrent_unit_workflow  # pyright: ignore[reportPrivateUsage]
    assert workflow is not None
    orphan_id = f'{workflow_id}-unit-orphan'
    with SetWorkflowID(orphan_id):
        handle = await DBOS.start_workflow_async(workflow, workflow_id)
    with pytest.raises(RuntimeError, match='that started this unit has ended'):
        await handle.get_result(polling_interval_sec=0.01)
    assert orphan_id not in concurrent_units._unit_bodies  # pyright: ignore[reportPrivateUsage]


b_dispatched: anyio.Event
a_done: anyio.Event


async def meet(ctx: RunContext[None], label: str) -> str:
    body_runs.append(f'{ctx.prompt}:{label}')
    await ctx.workspace.write_text(f'{label}.txt', label)
    if ctx.prompt == 'A':
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await b_dispatched.wait()
    return f'{ctx.prompt}:{await ctx.workspace.read_text(f"{label}.txt")}'


class _HoldB(AbstractCapability[None]):
    async def wrap_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        if ctx.prompt == 'B':
            b_dispatched.set()
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await a_done.wait()
        return await handler(args)


def _meet_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) > 1:
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[ToolCallPart('meet', {'label': label}, tool_call_id=label) for label in ('a', 'b')])


meet_agent = Agent(
    FunctionModel(_meet_model),
    name='dbos_meet',
    deps_type=type(None),
    tools=[meet],
    capabilities=[provider.capability(), _HoldB(), DBOSDurability[None]()],
)


@DBOS.workflow()
async def same_run_id_workflow(prompt: str) -> list[str]:
    result = await meet_agent.run(prompt, run_id='shared')
    return [str(p.content) for m in result.all_messages() for p in m.parts if isinstance(p, ToolReturnPart)]


async def test_dbos_workflows_sharing_a_run_id_keep_their_own_units(dbos: DBOS) -> None:
    """Concurrent workflows whose runs share an explicit `run_id` each run their tool calls in units of their own."""
    global b_dispatched, a_done
    b_dispatched, a_done = anyio.Event(), anyio.Event()
    body_runs.clear()
    provider.reset()
    first, second = str(uuid.uuid4()), str(uuid.uuid4())

    async def run_a() -> list[str]:
        with SetWorkflowID(first):
            try:
                return await same_run_id_workflow('A')
            finally:
                a_done.set()

    async def run_b() -> list[str]:
        with SetWorkflowID(second):
            return await same_run_id_workflow('B')

    results = await asyncio.gather(run_a(), run_b())
    assert results == [['A:a', 'A:b'], ['B:a', 'B:b']]
    units = {
        workflow_id: [w for w in await DBOS.list_workflows_async() if w.workflow_id.startswith(f'{workflow_id}-unit-')]
        for workflow_id in (first, second)
    }
    assert {workflow_id: len(found) for workflow_id, found in units.items()} == {first: 2, second: 2}
    durability = DBOSDurability.from_agent(meet_agent)
    assert durability is not None
    assert durability._dispatched_tool_calls == {}  # pyright: ignore[reportPrivateUsage]
    assert durability._tool_call_executions == {}  # pyright: ignore[reportPrivateUsage]


# --- The replay-stable workspace create token ---------------------------------------------------

named_provider = InMemoryProvider('named', in_unit=lambda: DBOS.step_id is not None, named_creates=True)
token_agent = Agent(TestModel(), name='dbos_token', capabilities=[named_provider.capability(), DBOSDurability()])


@DBOS.workflow()
async def token_workflow(run_id: str) -> str | None:
    ref = (await token_agent.run('go', run_id=run_id)).workspace.ref
    return ref.id if ref else None


async def test_dbos_recovery_after_a_crash_in_ensure_finds_the_environment_it_created(dbos: DBOS) -> None:
    """The token is a recorded step, so the recovered `ensure` names its environment as the crashed one did."""
    named_provider.reset()
    named_provider.crash_after_create = _ProcessCrash()
    workflow_id = f'token-crash-{uuid.uuid4()}'
    with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
        await token_workflow('run-1')
    [created] = named_provider.environments

    handle = await DBOS.resume_workflow_async(workflow_id)
    assert await handle.get_result() == created
    assert named_provider.log == [f'create:{created}', f'found:{created}']
    assert [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)] == snapshot(
        [
            'DBOS.patch-pydantic_ai:replay_stable_workspace_token',
            'dbos_token.workspace_create_token',
            'dbos_token__capability__workspace.call',
            'DBOS.patch-pydantic_ai:concurrent_units',
            'dbos_token__model.request',
        ]
    )


async def test_dbos_workflows_given_the_same_run_id_create_their_own_environments(dbos: DBOS) -> None:
    named_provider.reset()
    first = await token_workflow('chosen')
    second = await token_workflow('chosen')
    assert first != second
    assert len(named_provider.environments) == 2


async def test_dbos_workflow_recorded_before_the_token_patch_replays_without_the_token_step(
    dbos: DBOS, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A workflow recorded before the patch has its `ensure` step where the probe looks, so it replays without a token.

    Faking `DBOS.patch_async` stands in for the code before the upgrade, which never called it.
    """
    named_provider.reset()

    async def before_the_patch(patch_name: str) -> bool:
        return False

    workflow_id = f'token-unpatched-{uuid.uuid4()}'
    with monkeypatch.context() as patch:
        patch.setattr(DBOS, 'patch_async', before_the_patch)
        with SetWorkflowID(workflow_id):
            output = await token_workflow('run-1')
    steps = [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)]
    assert steps == snapshot(['dbos_token__capability__workspace.call', 'dbos_token__model.request'])
    # Without a token the environment is named as before.
    assert output == 'env-1'

    # Re-executing it replays the recorded `ensure`, so nothing is created again.
    handle = await DBOS.fork_workflow_async(workflow_id, len(steps))
    assert await handle.get_result() == output
    assert named_provider.log == ['create:env-1']


compactions: list[tuple[str, str | None]] = []


@dataclass
class _Compactor(AbstractCapability[None]):
    """Records each compaction request it serves, and drops the history before the latest response."""

    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult:
        compactions.append((request.reason, request.focus))
        part = CompactionPart(content='summary')
        return CompactionResult(
            messages=[ModelRequest(parts=[part]), *request.messages[-2:]],
            part=part,
            handler='drop',
            kept_from=1,
        )


@dataclass
class _HeldBack(AbstractCapability[None]):
    """Holds the call `held` back until another call has got here, so their requests are made in that order."""

    held: str
    other_done: asyncio.Event = field(default_factory=asyncio.Event)

    async def after_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: object,
    ) -> object:
        if call.tool_call_id == self.held:
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await self.other_done.wait()
        else:
            self.other_done.set()
        return result


@dataclass
class _Requester(AbstractCapability[None]):
    """Requests a compaction after each call, on top of one the response itself already asked for."""

    scoped: bool = False
    fallback: bool = False

    async def after_model_request(
        self, ctx: RunContext[None], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        if response.tool_calls:
            ctx.request_compaction(reason='model_requested', focus='response')
        return response

    async def after_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: object,
    ) -> object:
        ctx.request_compaction(
            reason='model_requested',
            focus=call.tool_call_id,
            capability=self if self.scoped else None,
            fallback=self.fallback,
        )
        return result


@dataclass
class _Recover(AbstractCapability[None]):
    """Recovers from a tool's error."""

    async def on_tool_execute_error(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        error: Exception,
    ) -> object:
        return 'recovered'


def echo(label: str) -> str:
    return label


def _echo_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[ToolCallPart('echo', {'label': label}, tool_call_id=label) for label in ('x', 'y')])


def echo_then_raise(ctx: RunContext[None], label: str) -> str:
    ctx.request_compaction(reason='model_requested', focus=label)
    raise ValueError('after requesting')


def _requester_agent(
    name: str, requester: AbstractCapability[None], tool: Callable[..., str] = echo
) -> Agent[None, str]:
    return Agent(
        FunctionModel(_echo_model),
        name=name,
        deps_type=type(None),
        tools=[Tool(tool, name='echo')],
        capabilities=[provider.capability(), _Compactor(), requester, DBOSDurability[None]()],
    )


failing_requester_agent = _requester_agent('dbos_failing_requester', _Recover(), echo_then_raise)
ordered_requester_agent = Agent(
    FunctionModel(_echo_model),
    name='dbos_ordered_requester',
    deps_type=type(None),
    tools=[echo],
    capabilities=[provider.capability(), _Compactor(), _Requester(), _HeldBack('x'), DBOSDurability[None]()],
)


@DBOS.workflow()
async def ordered_requester_workflow() -> str:
    return (await ordered_requester_agent.run('go')).output


scoped_requester_agent = _requester_agent('dbos_scoped_requester', _Requester(scoped=True))
fallback_requester_agent = _requester_agent('dbos_fallback_requester', _Requester(fallback=True))


@DBOS.workflow()
async def fallback_requester_workflow() -> str:
    return (await fallback_requester_agent.run('go')).output


@DBOS.workflow()
async def failing_requester_workflow() -> str:
    return (await failing_requester_agent.run('go')).output


@DBOS.workflow()
async def scoped_requester_workflow() -> str:
    return (await scoped_requester_agent.run('go')).output


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_dbos_concurrent_tool_units_keep_their_compaction_requests(dbos: DBOS) -> None:
    """A request made inside a call's unit compacts the history, live and replayed, merged in call order."""
    compactions.clear()
    provider.reset()
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await ordered_requester_workflow() == 'done'
    assert compactions == [('model_requested', 'response\n\nx\n\ny')]

    # Fork from the model request the compaction runs before: the units' steps replay without running their bodies.
    steps = await dbos.list_workflow_steps_async(workflow_id)
    second_request = [step for step in steps if step['function_name'] == 'dbos_ordered_requester__model.request'][1]
    handle = await DBOS.fork_workflow_async(workflow_id, second_request['function_id'])
    assert await handle.get_result() == 'done'
    assert compactions == [('model_requested', 'response\n\nx\n\ny')] * 2


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_dbos_unit_keeps_the_compaction_request_of_a_tool_that_raises(dbos: DBOS) -> None:
    """As outside a unit, a request a tool made before an error the run recovers from still compacts."""
    compactions.clear()
    provider.reset()
    with SetWorkflowID(str(uuid.uuid4())):
        assert await failing_requester_workflow() == 'done'
    assert compactions == [('model_requested', 'x\n\ny')]


@pytest.mark.parametrize(
    'workflow,message',
    [
        pytest.param(scoped_requester_workflow, 'is not supported inside a durable unit', id='capability'),
        pytest.param(fallback_requester_workflow, '`fallback=True` only applies', id='fallback without capability'),
    ],
)
async def test_dbos_concurrent_tool_unit_refuses_a_compaction_request_at_the_call(
    dbos: DBOS, workflow: Callable[[], Coroutine[object, object, str]], message: str
) -> None:
    provider.reset()
    with SetWorkflowID(str(uuid.uuid4())):
        with pytest.raises(UserError, match=message):
            await workflow()


@DBOS.step()
async def request_in_step(ctx: RunContext[None]) -> str:
    try:
        ctx.request_compaction()
    except UserError as e:
        return str(e)
    return 'requested'  # pragma: no cover


step_refusals: list[str] = []


async def stepper(ctx: RunContext[None], label: str) -> str:
    step_refusals.append(await request_in_step(ctx))
    return label


def _stepper_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) > 1:
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[ToolCallPart('stepper', {'label': label}, tool_call_id=label) for label in ('x', 'y')])


stepper_agent = Agent(
    FunctionModel(_stepper_model),
    name='dbos_compaction_stepper',
    deps_type=type(None),
    tools=[stepper],
    capabilities=[provider.capability(), _Compactor(), DBOSDurability[None]()],
)


@DBOS.workflow()
async def stepper_workflow() -> str:
    return (await stepper_agent.run('go')).output


async def test_dbos_step_inside_a_concurrent_tool_unit_refuses_a_compaction_request(dbos: DBOS) -> None:
    step_refusals.clear()
    compactions.clear()
    provider.reset()
    with SetWorkflowID(str(uuid.uuid4())):
        assert await stepper_workflow() == 'done'
    assert len(step_refusals) == 2
    assert all('`request_compaction` is not supported inside a durable' in refusal for refusal in step_refusals)
    assert compactions == []


SCHEDULED = 'Compaction scheduled: older history will be compacted before your next turn.'
LIMIT_REACHED = 'Not compacted: the limit of 1 compaction requests for this run has been reached.'


def _returns(messages: list[ModelMessage]) -> dict[str, str]:
    return {
        part.tool_call_id: str(part.content)
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'compact_context'
    }


compact_returns: list[dict[str, str]] = []
"""The `compact_context` returns each run's last model request held."""


def _beside_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        compact_returns.append(_returns(messages))
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(
        parts=[
            ToolCallPart('compact_context', {'focus': 'the plan'}, tool_call_id='first'),
            ToolCallPart('echo', {'label': 'x'}, tool_call_id='x'),
        ]
    )


beside_agent = Agent(
    FunctionModel(_beside_model),
    name='dbos_compaction_beside',
    deps_type=type(None),
    tools=[echo],
    capabilities=[provider.capability(), _Compactor(), CompactOnRequest[None](), DBOSDurability[None]()],
)


@DBOS.workflow()
async def beside_workflow() -> str:
    return (await beside_agent.run('go')).output


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_dbos_compact_context_beside_another_tool_compacts(dbos: DBOS) -> None:
    """`compact_context` called alongside another tool with a workspace compacts, live and on a fork."""
    compactions.clear()
    compact_returns.clear()
    provider.reset()
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await beside_workflow() == 'done'
    steps = await dbos.list_workflow_steps_async(workflow_id)
    second_request = [step for step in steps if step['function_name'] == 'dbos_compaction_beside__model.request'][1]
    handle = await DBOS.fork_workflow_async(workflow_id, second_request['function_id'])
    assert await handle.get_result() == 'done'
    assert compactions == [('model_requested', 'the plan')] * 2
    assert compact_returns == [{'first': SCHEDULED}] * 2


@dataclass
class _AnsweredAfterAnother(AbstractCapability[None]):
    """Holds the call `first` in its unit until the run has another call's answer, so that one is decided before it."""

    other_answered: asyncio.Event = field(default_factory=asyncio.Event)

    async def wrap_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> object:
        result = await handler(args)
        if call.tool_call_id != 'first':
            self.other_answered.set()
        return result

    async def after_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: object,
    ) -> object:
        if call.tool_call_id == 'first':
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await self.other_answered.wait()
        return result


def _compact_call(call_id: str, focus: object = None) -> ToolCallPart:
    return ToolCallPart('compact_context', {'focus': focus or call_id}, tool_call_id=call_id)


def _pair_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returns = _returns(messages)
    if 'third' in returns:
        compact_returns.append(returns)
        return ModelResponse(parts=[TextPart('done')])
    # After the compaction the history holds only the response the calls came from and their returns.
    if returns:
        compact_returns.append(returns)
        return ModelResponse(parts=[_compact_call('third')])
    return ModelResponse(parts=[_compact_call('first'), _compact_call('second')])


pair_hold = _AnsweredAfterAnother()

pair_agent = Agent(
    FunctionModel(_pair_model),
    name='dbos_compaction_pair',
    deps_type=type(None),
    capabilities=[
        provider.capability(),
        _Compactor(),
        pair_hold,
        CompactOnRequest[None](max_per_run=1),
        DBOSDurability[None](),
    ],
)


@DBOS.workflow()
async def pair_workflow() -> str:
    return (await pair_agent.run('go')).output


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
@pytest.mark.parametrize(
    'function_name,occurrence',
    [
        pytest.param('dbos_compaction_pair__concurrent_unit', 1, id='second unit first'),
        pytest.param('dbos_compaction_pair__model.request', 1, id='both units recorded'),
    ],
)
async def test_dbos_parallel_compact_context_calls_are_decided_once_each(
    dbos: DBOS, function_name: str, occurrence: int
) -> None:
    """The first of two parallel calls is accepted and the others are refused, in the order the model made them.

    The second call finishes first here. Checked live and on a fork.
    """
    pair_hold.other_answered.clear()
    compactions.clear()
    compact_returns.clear()
    provider.reset()
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await pair_workflow() == 'done'
    steps = await dbos.list_workflow_steps_async(workflow_id)
    fork_from = [step for step in steps if step['function_name'] == function_name][occurrence]
    handle = await DBOS.fork_workflow_async(workflow_id, fork_from['function_id'])
    assert await handle.get_result() == 'done'
    assert compactions == [('model_requested', 'first')] * 2
    pairs = [returns for returns in compact_returns if 'third' not in returns]
    assert pairs == [{'first': SCHEDULED, 'second': LIMIT_REACHED}] * 2
    assert [returns['third'] for returns in compact_returns if 'third' in returns] == [LIMIT_REACHED] * 2


def _three_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if returns := _returns(messages):
        compact_returns.append(returns)
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[_compact_call(call_id) for call_id in ('first', 'second', 'third')])


three_hold = _AnsweredAfterAnother()

three_agent = Agent(
    FunctionModel(_three_model),
    name='dbos_compaction_three',
    deps_type=type(None),
    capabilities=[
        provider.capability(),
        _Compactor(),
        three_hold,
        CompactOnRequest[None](max_per_run=2),
        DBOSDurability[None](),
    ],
)


@DBOS.workflow()
async def three_workflow() -> str:
    return (await three_agent.run('go')).output


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_dbos_parallel_compact_context_calls_of_one_response_count_once(dbos: DBOS) -> None:
    """Calls that share a compaction are all accepted while one is left to share, and merge in the model's order."""
    three_hold.other_answered.clear()
    compactions.clear()
    compact_returns.clear()
    provider.reset()
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await three_workflow() == 'done'
    steps = await dbos.list_workflow_steps_async(workflow_id)
    second_request = [step for step in steps if step['function_name'] == 'dbos_compaction_three__model.request'][1]
    handle = await DBOS.fork_workflow_async(workflow_id, second_request['function_id'])
    assert await handle.get_result() == 'done'
    assert compactions == [('model_requested', 'first\n\nsecond\n\nthird')] * 2
    assert compact_returns == [dict.fromkeys(('first', 'second', 'third'), SCHEDULED)] * 2


MANY_CALL_IDS = [f'call-{number:02}' for number in range(30)]


def _many_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if returns := _returns(messages):
        compact_returns.append(returns)
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(
        parts=[
            ToolCallPart('echo', {'label': 'x'}, tool_call_id='x'),
            *[_compact_call(call_id) for call_id in MANY_CALL_IDS],
        ]
    )


many_agent = Agent(
    FunctionModel(_many_model),
    name='dbos_compaction_many',
    deps_type=type(None),
    tools=[echo],
    capabilities=[provider.capability(), _Compactor(), CompactOnRequest[None](max_per_run=1), DBOSDurability[None]()],
)


@DBOS.workflow()
async def many_workflow() -> str:
    return (await many_agent.run('go')).output


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_dbos_many_compact_context_calls_of_one_response(dbos: DBOS) -> None:
    """The first of many `compact_context` calls is accepted and the rest are refused, live and on a fork.

    Not a VCR test: the calls come from a `FunctionModel`, and the fork replays from the DBOS system database.
    """
    compactions.clear()
    compact_returns.clear()
    provider.reset()
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await many_workflow() == 'done'
    steps = await dbos.list_workflow_steps_async(workflow_id)
    second_request = [step for step in steps if step['function_name'] == 'dbos_compaction_many__model.request'][1]
    handle = await DBOS.fork_workflow_async(workflow_id, second_request['function_id'])
    assert await handle.get_result() == 'done'
    assert compactions == [('model_requested', 'call-00')] * 2
    first, *rest = MANY_CALL_IDS
    expected = [(first, SCHEDULED), *[(call_id, LIMIT_REACHED) for call_id in rest]]
    assert [list(returns.items()) for returns in compact_returns] == [expected] * 2


def _concurrent_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if _returns(messages):
        return ModelResponse(parts=[TextPart('done')])
    calls = [_compact_call(f'call-{number}') for number in range(5)]
    # The run 'b' calls another tool first, so the same call ID is at another position than in the run 'a'.
    if 'b' in str(messages[0].parts[-1]):
        return ModelResponse(parts=[ToolCallPart('echo', {'label': 'x'}, tool_call_id='x'), *reversed(calls)])
    return ModelResponse(parts=calls)


concurrent_agent = Agent(
    FunctionModel(_concurrent_model),
    name='dbos_compaction_concurrent',
    deps_type=type(None),
    tools=[echo],
    capabilities=[provider.capability(), _Compactor(), CompactOnRequest[None](max_per_run=1), DBOSDurability[None]()],
)


@DBOS.workflow()
async def concurrent_workflow(prompt: str) -> list[tuple[str, str]]:
    result = await concurrent_agent.run(prompt)
    return list(_returns(result.all_messages()).items())


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_dbos_compact_context_calls_of_concurrent_runs(dbos: DBOS) -> None:
    """Each of two concurrent runs accepts the first `compact_context` call of its own response, live and on a fork.

    Not a VCR test: the calls come from a `FunctionModel`, and the forks replay from the DBOS system database.
    """
    compactions.clear()
    provider.reset()
    ids = {prompt: str(uuid.uuid4()) for prompt in ('a', 'b')}

    async def run(prompt: str) -> list[tuple[str, str]]:
        with SetWorkflowID(ids[prompt]):
            return await concurrent_workflow(prompt)

    async def fork(prompt: str) -> list[tuple[str, str]]:
        steps = await dbos.list_workflow_steps_async(ids[prompt])
        requests = [step for step in steps if step['function_name'] == 'dbos_compaction_concurrent__model.request']
        handle = await DBOS.fork_workflow_async(ids[prompt], requests[1]['function_id'])
        return await handle.get_result()

    live = await asyncio.gather(run('a'), run('b'))
    forked = await asyncio.gather(fork('a'), fork('b'))

    in_a = [(f'call-{number}', SCHEDULED if number == 0 else LIMIT_REACHED) for number in range(5)]
    in_b = [(f'call-{number}', SCHEDULED if number == 4 else LIMIT_REACHED) for number in reversed(range(5))]
    for results in (live, forked):
        assert [[tuple(item) for item in returns] for returns in results] == [in_a, in_b]
    assert sorted(compactions) == [('model_requested', 'call-0')] * 2 + [('model_requested', 'call-4')] * 2


@pytest.mark.parametrize('tool_call_id', ['c1', None])
async def test_compact_context_call_no_response_holds_still_requests_compaction(tool_call_id: str | None) -> None:
    """A call a unit left to the run requests compaction even when no response in the history holds it.

    Not a VCR test: the hook is called on its own, with a history that holds no response.
    A unit test rather than a run: a context with no call ID is only reachable by building it by hand.
    """
    requests = CompactionRequests()
    ctx = RunContext[None](
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        tool_call_id=tool_call_id,
        _compaction_requests=requests,
    ).with_capability_state()

    async def handler(args: ValidatedToolArgs) -> str:
        requests.defer('c1', 'the plan')
        return SCHEDULED

    await CompactOnRequest[None]().wrap_tool_execute(
        ctx,
        call=_compact_call('c1'),
        tool_def=ToolDefinition(name='compact_context', tool_kind=ToolKind('compaction', 'compact_context')),
        args={},
        handler=handler,
    )

    assert requests.requested == RequestedCompaction(reason='model_requested', focus='the plan')


class _AppendsAResponse(AbstractCapability[None]):
    """Appends a response with one call to the history while the call `second` runs."""

    async def wrap_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> object:
        if call.tool_call_id == 'second':
            ctx.messages.append(ModelResponse(parts=[ToolCallPart('echo', {'label': 'x'}, tool_call_id='appended')]))
        return await handler(args)


def _appended_response_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    # The run answers the appended call next, and compaction then keeps that exchange only.
    if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[_compact_call('first'), _compact_call('second')])


appended_response_agent = Agent(
    FunctionModel(_appended_response_model),
    name='dbos_compaction_appended_response',
    deps_type=type(None),
    capabilities=[
        provider.capability(),
        _Compactor(),
        CompactOnRequest[None](),
        _AppendsAResponse(),
        DBOSDurability[None](),
    ],
)


@DBOS.workflow()
async def appended_response_workflow() -> dict[str, str]:
    result = await appended_response_agent.run('go')
    return _returns(result.all_messages())


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_dbos_compact_context_call_with_a_response_appended_while_it_runs(dbos: DBOS) -> None:
    """A response a hook appends while `compact_context` calls run doesn't stop the run or change the order their
    requests merge in.

    Not a VCR test: the calls come from a `FunctionModel`, and they run in units of their own only under DBOS.
    """
    compactions.clear()
    provider.reset()

    assert await appended_response_workflow() == {'first': SCHEDULED, 'second': SCHEDULED}
    assert compactions == [('model_requested', 'first\n\nsecond')]


def _invalid_first_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returns = _returns(messages)
    if 'retried' in returns:
        compact_returns.append(returns)
        return ModelResponse(parts=[TextPart('done')])
    if returns:
        compact_returns.append(returns)
        return ModelResponse(parts=[_compact_call('retried')])
    return ModelResponse(
        parts=[
            _compact_call('first', focus=123),
            _compact_call('second'),
            ToolCallPart('echo', {'label': 'x'}, tool_call_id='x'),
        ]
    )


invalid_first_agent = Agent(
    FunctionModel(_invalid_first_model),
    name='dbos_compaction_invalid_first',
    deps_type=type(None),
    tools=[echo],
    capabilities=[provider.capability(), _Compactor(), CompactOnRequest[None](max_per_run=1), DBOSDurability[None]()],
)


@DBOS.workflow()
async def invalid_first_workflow() -> str:
    return (await invalid_first_agent.run('go')).output


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_dbos_compact_context_retried_after_invalid_arguments_gets_its_turn(dbos: DBOS) -> None:
    """A first call with invalid arguments keeps its place, and its retry is accepted."""
    compactions.clear()
    compact_returns.clear()
    provider.reset()
    with SetWorkflowID(str(uuid.uuid4())):
        assert await invalid_first_workflow() == 'done'
    assert compact_returns[0]['second'] == LIMIT_REACHED
    assert compact_returns[-1]['retried'] == SCHEDULED
    assert compactions == [('model_requested', 'retried')]


refused_agent = Agent(
    FunctionModel(_beside_model),
    name='dbos_compaction_refused',
    deps_type=type(None),
    tools=[echo],
    capabilities=[
        provider.capability(),
        _Compactor(),
        CompactOnRequest[None](min_tokens=10_000),
        DBOSDurability[None](),
    ],
)


@DBOS.workflow()
async def refused_workflow() -> str:
    return (await refused_agent.run('go')).output


async def test_dbos_concurrent_compact_context_refuses_a_small_history(dbos: DBOS) -> None:
    compactions.clear()
    compact_returns.clear()
    provider.reset()
    with SetWorkflowID(str(uuid.uuid4())):
        assert await refused_workflow() == 'done'
    assert compactions == []
    [returns] = compact_returns
    assert returns['first'].startswith('Not compacted: the history is about ')
    assert returns['first'].endswith(' tokens, below the minimum of 10000, so compacting would save little.')


def _lone_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returns = _returns(messages)
    # Compacting keeps only the latest response and its returns, so the next call's ID tells how far the run is.
    steps = (('third', None), ('second', 'third'), ('first', 'second'))
    next_id = next((following for call_id, following in steps if call_id in returns), 'first')
    compact_returns.append(returns)
    if next_id is None:
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[ToolCallPart('compact_context', {}, tool_call_id=next_id)])


lone_agent = Agent(
    FunctionModel(_lone_model),
    name='dbos_compaction_lone',
    deps_type=type(None),
    capabilities=[provider.capability(), _Compactor(), CompactOnRequest[None](max_per_run=2), DBOSDurability[None]()],
)


@DBOS.workflow()
async def lone_workflow() -> str:
    return (await lone_agent.run('go')).output


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_dbos_lone_compact_context_call_is_counted_once(dbos: DBOS) -> None:
    """A call that runs outside a unit is decided once, by `after_tool_execute`."""
    compactions.clear()
    compact_returns.clear()
    provider.reset()
    with SetWorkflowID(str(uuid.uuid4())):
        assert await lone_workflow() == 'done'
    assert len(compactions) == 2
    # A return stays in the history until a compaction drops it, so it's read by call ID.
    by_call = {call_id: content for returns in compact_returns for call_id, content in returns.items()}
    assert list(by_call.values()) == [
        SCHEDULED,
        SCHEDULED,
        'Not compacted: the limit of 2 compaction requests for this run has been reached.',
    ]


class _CancelsFirstCompaction(AbstractCapability[None]):
    @on_event(CompactionStartEvent)
    async def cancel_first(self, ctx: RunContext[None], event: CompactionStartEvent) -> None:
        if event.focus == 'first':
            event.cancel()


class _CompactsAfterSecondCall(AbstractCapability[None]):
    """Requests a compaction of its own before the model request that follows the call `second`."""

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        responses = [message for message in ctx.messages if isinstance(message, ModelResponse)]
        if responses and any(call.tool_call_id == 'second' for call in responses[-1].tool_calls):
            ctx.request_compaction(focus='unrelated')
        return request_context


def _cancelled_then_refused_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returns = _returns(messages)
    if 'third' in returns:
        return ModelResponse(parts=[TextPart('done')])
    call_id = 'third' if 'second' in returns else 'second' if 'first' in returns else 'first'
    parts = [_compact_call(call_id)]
    if call_id == 'second':
        parts.append(ToolCallPart('echo', {'label': 'x'}, tool_call_id='x'))
    return ModelResponse(parts=parts)


async def _cancelled_then_refused_stream(
    messages: list[ModelMessage], info: AgentInfo
) -> AsyncIterator[str | DeltaToolCalls]:
    # The event listener below makes the run stream its model requests.
    response = _cancelled_then_refused_model(messages, info)
    if not response.tool_calls:
        yield 'done'
        return
    yield {
        index: DeltaToolCall(name=call.tool_name, json_args=call.args_as_json_str(), tool_call_id=call.tool_call_id)
        for index, call in enumerate(response.tool_calls)
    }


class _SmallHistoryAtSecondCall(AbstractCapability[None]):
    """Reports a history below `min_tokens` when the call `second` is made."""

    async def after_model_request(
        self, ctx: RunContext[None], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        small = any(call.tool_call_id == 'second' for call in response.tool_calls)
        return replace(response, usage=RequestUsage(input_tokens=10 if small else 100_000))


cancelled_then_refused_agent = Agent(
    FunctionModel(_cancelled_then_refused_model, stream_function=_cancelled_then_refused_stream),
    name='dbos_compaction_cancelled_then_refused',
    deps_type=type(None),
    tools=[echo],
    capabilities=[
        provider.capability(),
        _Compactor(),
        _CancelsFirstCompaction(),
        _CompactsAfterSecondCall(),
        _SmallHistoryAtSecondCall(),
        CompactOnRequest[None](min_tokens=1000, max_per_run=1),
        DBOSDurability[None](),
    ],
)


@DBOS.workflow()
async def cancelled_then_refused_workflow() -> str:
    result = await cancelled_then_refused_agent.run('go')
    return _returns(result.all_messages())['third']


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_dbos_compact_context_after_a_cancelled_request_and_a_refusal_beside_a_call(dbos: DBOS) -> None:
    """The third call is refused, live and on a fork.

    The first call's compaction is cancelled. The second call, made beside another one, is refused in a workflow of
    its own, so the first request isn't settled there. A compaction from elsewhere before the third call is then
    counted for the first request. A live run and a fork give the third call the same answer.
    """
    compactions.clear()
    provider.reset()
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await cancelled_then_refused_workflow() == LIMIT_REACHED
    steps = await dbos.list_workflow_steps_async(workflow_id)
    last_request = [step for step in steps if step['function_name'].endswith('__model.request_stream')][-1]
    handle = await DBOS.fork_workflow_async(workflow_id, last_request['function_id'])
    assert await handle.get_result() == LIMIT_REACHED
    assert compactions == [('manual', 'unrelated')] * 2


@dataclass
class _SkipsFirstCall(AbstractCapability[None]):
    """Answers the call `first` itself, without running it."""

    async def wrap_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> object:
        if call.tool_call_id == 'first':
            return 'cached'
        return await handler(args)


def _skipped_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returns = _returns(messages)
    if returns:
        compact_returns.append(returns)
    if 'second' in returns:
        return ModelResponse(parts=[TextPart('done')])
    call_id = 'second' if returns else 'first'
    return ModelResponse(parts=[ToolCallPart('compact_context', {'focus': call_id}, tool_call_id=call_id)])


skipped_agent = Agent(
    FunctionModel(_skipped_model),
    name='dbos_compaction_skipped',
    deps_type=type(None),
    capabilities=[_Compactor(), CompactOnRequest[None](max_per_run=1), _SkipsFirstCall(), DBOSDurability[None]()],
)


@DBOS.workflow()
async def skipped_workflow() -> str:
    return (await skipped_agent.run('go')).output


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_dbos_compact_context_call_a_wrapper_answers_is_not_requested(dbos: DBOS) -> None:
    """Without a workspace, a call another capability answers without running it asks for nothing."""
    compactions.clear()
    compact_returns.clear()
    with SetWorkflowID(str(uuid.uuid4())):
        assert await skipped_workflow() == 'done'
    assert compactions == [('model_requested', 'second')]
    assert compact_returns[-1]['second'] == SCHEDULED


skipped_workspace_agent = Agent(
    FunctionModel(_skipped_model),
    name='dbos_compaction_skipped_workspace',
    deps_type=type(None),
    capabilities=[
        provider.capability(),
        _Compactor(),
        CompactOnRequest[None](),
        _SkipsFirstCall(),
        DBOSDurability[None](),
    ],
)


@DBOS.workflow()
async def skipped_workspace_workflow() -> str:
    return (await skipped_workspace_agent.run('go')).output


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_dbos_compact_context_call_a_wrapper_answers_is_not_requested_with_a_workspace(dbos: DBOS) -> None:
    """With a workspace too, a call another capability answers without running it asks for nothing."""
    compactions.clear()
    compact_returns.clear()
    provider.reset()
    with SetWorkflowID(str(uuid.uuid4())):
        assert await skipped_workspace_workflow() == 'done'
    assert compactions == [('model_requested', 'second')]
    assert compact_returns[0] == {'first': 'cached'}
    assert compact_returns[-1]['second'] == SCHEDULED


def _skipped_pair_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returns = _returns(messages)
    if returns:
        compact_returns.append(returns)
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[_compact_call('first'), _compact_call('second')])


skipped_pair_agent = Agent(
    FunctionModel(_skipped_pair_model),
    name='dbos_compaction_skipped_pair',
    deps_type=type(None),
    capabilities=[
        provider.capability(),
        _Compactor(),
        CompactOnRequest[None](),
        _SkipsFirstCall(),
        DBOSDurability[None](),
    ],
)


@DBOS.workflow()
async def skipped_pair_workflow() -> str:
    return (await skipped_pair_agent.run('go')).output


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_dbos_parallel_compact_context_call_a_wrapper_answers_is_not_requested(dbos: DBOS) -> None:
    compactions.clear()
    compact_returns.clear()
    provider.reset()
    with SetWorkflowID(str(uuid.uuid4())):
        assert await skipped_pair_workflow() == 'done'
    assert compactions == [('model_requested', 'second')]
    assert compact_returns == [{'first': 'cached', 'second': SCHEDULED}]


skipped_last_agent = Agent(
    FunctionModel(_skipped_pair_model),
    name='dbos_compaction_skipped_last',
    deps_type=type(None),
    capabilities=[
        provider.capability(),
        _Compactor(),
        CompactOnRequest[None](max_per_run=1),
        _SkipsFirstCall(),
        DBOSDurability[None](),
    ],
)


@DBOS.workflow()
async def skipped_last_workflow() -> str:
    return (await skipped_last_agent.run('go')).output


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_dbos_compact_context_call_an_inner_capability_answers_keeps_its_place(dbos: DBOS) -> None:
    """The answered call is still the first of its response, so the call after it is refused."""
    compactions.clear()
    compact_returns.clear()
    provider.reset()
    with SetWorkflowID(str(uuid.uuid4())):
        assert await skipped_last_workflow() == 'done'
    assert compactions == []
    assert compact_returns == [
        {
            'first': 'cached',
            'second': 'Not compacted: the limit of 1 compaction requests for this run has been reached.',
        }
    ]


@dataclass
class _RetriesFirstReturn(AbstractCapability[None]):
    """Asks for one retry of `compact_context`, after the hook of a capability listed after this one."""

    async def after_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: object,
    ) -> object:
        if call.tool_name == 'compact_context' and not _was_retried(ctx.messages):
            raise ModelRetry('again')
        return result


@dataclass
class _AnswersRetry(AbstractCapability[None]):
    """Answers the retried `compact_context` call itself, without running it."""

    async def wrap_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> object:
        if call.tool_name == 'compact_context' and _was_retried(ctx.messages):
            return 'cached'
        return await handler(args)


def _was_retried(messages: list[ModelMessage]) -> bool:
    return any(
        isinstance(part, ToolReturnPart) and part.outcome == 'retried' for message in messages for part in message.parts
    )


def _retried_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returns = [
        part
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'compact_context' and part.outcome != 'retried'
    ]
    if returns:
        compact_returns.append(_returns(messages))
        return ModelResponse(parts=[TextPart('done')])
    calls = [_compact_call('first')]
    # The retry runs alone or alongside another call, as the prompt says.
    if not _was_retried(messages) or 'beside' in str(messages[0].parts[-1]):
        calls.append(ToolCallPart('echo', {'label': 'x'}, tool_call_id='echo'))
    return ModelResponse(parts=calls)


retried_agent = Agent(
    FunctionModel(_retried_model),
    name='dbos_compaction_retried',
    deps_type=type(None),
    tools=[echo],
    capabilities=[
        provider.capability(),
        _Compactor(),
        _RetriesFirstReturn(),
        CompactOnRequest[None](),
        _AnswersRetry(),
        DBOSDurability[None](),
    ],
)


@DBOS.workflow()
async def retried_workflow(prompt: str) -> str:
    return (await retried_agent.run(prompt)).output


@pytest.mark.parametrize('prompt', ['alone', 'beside'])
async def test_dbos_compact_context_retry_an_inner_capability_answers_is_not_requested(dbos: DBOS, prompt: str) -> None:
    """The retried attempt asks for nothing, and neither does the retry under the same call ID."""
    compactions.clear()
    compact_returns.clear()
    provider.reset()
    with SetWorkflowID(str(uuid.uuid4())):
        assert await retried_workflow(prompt) == 'done'
    assert compactions == []
    assert compact_returns == [{'first': 'cached'}]


@dataclass
class _AnnotatesReturn(AbstractCapability[None]):
    """Wraps the `compact_context` return, recording the result it was given."""

    seen: list[object] = field(default_factory=list[object])

    async def after_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: object,
    ) -> object:
        if call.tool_name != 'compact_context':
            return result
        self.seen.append(result)
        return ToolReturn(return_value=f'annotated: {result}', metadata={'annotated': True})


annotator = _AnnotatesReturn()

annotated_agent = Agent(
    FunctionModel(_beside_model),
    name='dbos_compaction_annotated',
    deps_type=type(None),
    tools=[echo],
    capabilities=[
        provider.capability(),
        _Compactor(),
        annotator,
        CompactOnRequest[None](min_tokens=10_000),
        DBOSDurability[None](),
    ],
)


@DBOS.workflow()
async def annotated_workflow() -> list[tuple[str, object]]:
    result = await annotated_agent.run('go')
    return [
        (str(part.content), part.metadata)
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'compact_context'
    ]


async def test_dbos_concurrent_compact_context_refusal_reaches_an_earlier_hook(dbos: DBOS) -> None:
    annotator.seen.clear()
    provider.reset()
    with SetWorkflowID(str(uuid.uuid4())):
        [(content, metadata)] = await annotated_workflow()
    assert content.startswith('annotated: Not compacted: the history is about ')
    assert metadata == {'annotated': True}
    [seen] = annotator.seen
    assert str(seen).startswith('Not compacted: the history is about ')


@DBOS.step()
async def compact_step(ctx: RunContext[None], label: str) -> str:
    ctx.request_compaction()
    return 'requested'  # pragma: no cover


def _compacting_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(
        parts=[ToolCallPart('compact_step', {'label': label}, tool_call_id=label) for label in ('x', 'y')]
    )


step_tool_agent = Agent(
    FunctionModel(_compacting_model),
    name='dbos_compaction_step_tool',
    deps_type=type(None),
    tools=[compact_step],
    capabilities=[provider.capability(), DBOSDurability[None]()],
)


@DBOS.workflow()
async def step_tool_workflow() -> None:
    await step_tool_agent.run('go')


async def test_dbos_step_tool_in_a_concurrent_unit_refuses_a_compaction_request(dbos: DBOS) -> None:
    provider.reset()
    with SetWorkflowID(str(uuid.uuid4())):
        with pytest.raises(UserError, match='`request_compaction` is not supported inside a durable'):
            await step_tool_workflow()


# A workflow's arguments are recorded, and a `RunContext` can't be, so the tool hands its context over here.
tool_ctx: ContextVar[RunContext[None]] = ContextVar('tool_ctx')


@DBOS.workflow()
async def compact_in_own_workflow() -> None:
    tool_ctx.get().request_compaction()


async def compact_workflow(ctx: RunContext[None], label: str) -> str:
    tool_ctx.set(ctx)
    try:
        await compact_in_own_workflow()
    except UserError as e:
        return str(e)
    return 'requested'  # pragma: no cover


def _workflow_compacting_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(
        parts=[ToolCallPart('compact_workflow', {'label': label}, tool_call_id=label) for label in ('x', 'y')]
    )


workflow_tool_agent = Agent(
    FunctionModel(_workflow_compacting_model),
    name='dbos_compaction_workflow_tool',
    deps_type=type(None),
    tools=[compact_workflow],
    capabilities=[provider.capability(), _Compactor(), DBOSDurability[None]()],
)


@DBOS.workflow()
async def workflow_tool_workflow() -> list[ModelMessage]:
    return (await workflow_tool_agent.run('go')).all_messages()


async def test_dbos_workflow_started_by_a_tool_in_a_concurrent_unit_refuses_a_compaction_request(dbos: DBOS) -> None:
    """A request from a workflow the tool starts raises there, and nothing compacts.

    Not a VCR test: which DBOS workflow the request comes from only shows on a real DBOS runtime.
    """
    compactions.clear()
    provider.reset()
    with SetWorkflowID(str(uuid.uuid4())):
        messages = await workflow_tool_workflow()

    returns = [str(part.content) for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    refusal = compaction_request_not_supported_message('tool call workflow', 'workflow')
    assert (returns, compactions) == ([refusal, refusal], [])


def _nested_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        return ModelResponse(parts=[TextPart('done')])  # pragma: no cover
    # Alongside `echo`, so each call runs in a unit of its own.
    first = (
        gated_call('compaction', 'compact_context', {}, tool_call_id='first')
        if 'gate' in str(messages[0].parts[-1])
        else ToolCallPart('compact_in_step', {}, tool_call_id='first')
    )
    return ModelResponse(parts=[first, ToolCallPart('echo', {'label': 'x'}, tool_call_id='second')])


@DBOS.step()
async def compact_nested(ctx: RunContext[None]) -> str:
    """Call `compact_context` under the ID of the call running this."""
    assert ctx.tool_manager is not None and ctx.tool_call_id is not None
    return str(await ctx.tool_manager.handle_call(ToolCallPart('compact_context', {}, tool_call_id=ctx.tool_call_id)))


async def compact_in_step(ctx: RunContext[None]) -> str:
    return await compact_nested(ctx)


gated_compaction_agent = Agent(
    FunctionModel(_nested_model),
    name='dbos_compaction_gated',
    deps_type=type(None),
    tools=[echo],
    capabilities=[
        provider.capability(),
        _Compactor(),
        CompactOnRequest[None](id='compaction').with_authority('none'),
        DBOSDurability[None](),
    ],
)

nested_step_agent = Agent(
    FunctionModel(_nested_model),
    name='dbos_compaction_nested_step',
    deps_type=type(None),
    tools=[echo, compact_in_step],
    capabilities=[provider.capability(), _Compactor(), CompactOnRequest[None](), DBOSDurability[None]()],
)


@DBOS.workflow()
async def nested_compaction_workflow(how: str) -> None:
    agent = gated_compaction_agent if how == 'gate' else nested_step_agent
    await agent.run(how)


@pytest.mark.parametrize('how', ['gate', 'step'])
async def test_dbos_unit_refuses_a_compact_context_call_nested_under_the_calls_id(dbos: DBOS, how: str) -> None:
    """A `compact_context` call made by another call under its ID, through a gate tool or from a step, raises."""
    compactions.clear()
    provider.reset()
    with SetWorkflowID(str(uuid.uuid4())):
        with pytest.raises(UserError, match='`request_compaction` is not supported inside a durable'):
            await nested_compaction_workflow(how)
    assert compactions == []


@dataclass
class _RequestsBeforeTool(AbstractCapability[None]):
    async def before_tool_execute(
        self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        ctx.request_compaction(reason='model_requested', focus=call.tool_call_id)
        return args


def retry(label: str) -> str:
    raise ModelRetry('again')


retrying_requester_agent = _requester_agent('dbos_retrying_requester', _RequestsBeforeTool(), retry)


@DBOS.workflow()
async def retrying_requester_workflow() -> str:
    return (await retrying_requester_agent.run('go')).output


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_dbos_unit_keeps_the_compaction_request_of_a_call_that_asks_for_a_retry(dbos: DBOS) -> None:
    compactions.clear()
    provider.reset()
    with SetWorkflowID(str(uuid.uuid4())):
        assert await retrying_requester_workflow() == 'done'
    assert compactions == [('model_requested', 'x\n\ny')]
