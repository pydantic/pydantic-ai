"""Workspaces under `DBOSDurability`, against a real DBOS runtime (sqlite).

Not VCR tests: the behavior under test is where each workspace call runs (a DBOS step, or directly
inside one) and what a forked re-execution replays, which only the DBOS system database can show.
The shared scenarios live in `workspace_scenarios.py`; this module runs them in a DBOS workflow and
adds what only DBOS has.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine
from contextvars import Context
from dataclasses import dataclass
from typing import Any

import anyio
import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, RunContext, Tool, ToolOutput
from pydantic_ai.capabilities import (
    AbstractCapability,
    Capability,
    Hooks,
    SetToolMetadata,
    Toolset,
    ValidatedToolArgs,
    WrapToolExecuteHandler,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    CapabilitySource,
    ModelMessage,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness import BackgroundTools

from .._timeouts import READINESS_WAIT_TIMEOUT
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


# --- Lazy workspace creation (`ensure_workspace_on_start=False`) --------------------------------


async def _lazy_weather(city: str) -> str:
    return f'sunny:{city}'


async def _lazy_write_a(ctx: RunContext[None]) -> str:
    await ctx.workspace.write_text('a.txt', 'alpha')
    return await ctx.workspace.read_text('a.txt')


async def _lazy_write_b(ctx: RunContext[None]) -> str:
    await ctx.workspace.write_text('b.txt', 'beta')
    return await ctx.workspace.read_text('b.txt')


async def _lazy_write_c(ctx: RunContext[None]) -> str:
    await ctx.workspace.write_text('c.txt', 'gamma')
    return await ctx.workspace.read_text('c.txt')


async def _lazy_read_all(ctx: RunContext[None]) -> str:
    a = await ctx.workspace.read_text('a.txt')
    b = await ctx.workspace.read_text('b.txt')
    c = await ctx.workspace.read_text('c.txt')
    return f'{a}+{b}+{c}'


lazy_idle_agent = Agent(
    TestModel(custom_output_text='no tools'),
    name='dbos_lazy_idle',
    capabilities=[provider.capability(), DBOSDurability(ensure_workspace_on_start=False)],
)


@DBOS.workflow()
async def lazy_idle_workflow() -> tuple[str, str | None]:
    result = await lazy_idle_agent.run('just answer')
    return result.output, (result.workspace.ref.id if result.workspace.ref is not None else None)


def _lazy_non_ws_parallel_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    tool_returns = [part for msg in messages for part in msg.parts if isinstance(part, ToolReturnPart)]
    if not tool_returns:
        return ModelResponse(
            [
                ToolCallPart('_lazy_weather', {'city': 'NYC'}, tool_call_id='w-1'),
                ToolCallPart('_lazy_weather', {'city': 'LA'}, tool_call_id='w-2'),
            ]
        )
    return ModelResponse([TextPart(','.join(str(part.content) for part in tool_returns))])


lazy_non_ws_parallel_agent = Agent(
    FunctionModel(_lazy_non_ws_parallel_model),
    name='dbos_lazy_non_ws_parallel',
    tools=[_lazy_weather],
    capabilities=[provider.capability(), DBOSDurability(ensure_workspace_on_start=False)],
)


@DBOS.workflow()
async def lazy_non_ws_parallel_workflow() -> tuple[str, str | None]:
    result = await lazy_non_ws_parallel_agent.run('weather')
    return result.output, (result.workspace.ref.id if result.workspace.ref is not None else None)


class _ParallelPreRequestUnit(AbstractCapability[Any]):
    """Mimics a parallel input guardrail dispatching a concurrent unit before the first model request."""

    def durable_traits(self) -> Any:
        from pydantic_ai.capabilities import DurableTraits

        return DurableTraits(runs_concurrent_work=True)

    async def before_model_request(self, ctx: RunContext[Any], request_context: Any) -> Any:
        durability = DBOSDurability.from_run_context(ctx)
        assert durability is not None and durability.in_durable_context
        runner = await durability.dispatch_concurrent_unit(ctx, durability.next_concurrent_unit_key(ctx, 'guard'))
        assert runner is not None

        async def check() -> str:
            return 'ok'

        assert await runner(check) == 'ok'
        return request_context


lazy_pre_request_unit_agent = Agent(
    TestModel(custom_output_text='screened'),
    name='dbos_lazy_pre_request_unit',
    capabilities=[provider.capability(), _ParallelPreRequestUnit(), DBOSDurability(ensure_workspace_on_start=False)],
)


@DBOS.workflow()
async def lazy_pre_request_unit_workflow() -> tuple[str, str | None]:
    result = await lazy_pre_request_unit_agent.run('hello')
    return result.output, (result.workspace.ref.id if result.workspace.ref is not None else None)


def _lazy_parallel_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    tool_returns = [part for msg in messages for part in msg.parts if isinstance(part, ToolReturnPart)]
    if not tool_returns:
        # Turn 1 (workspace unensured): two workspace tools run sequentially in parent; first ensures once.
        return ModelResponse(
            [
                ToolCallPart('_lazy_write_a', {}, tool_call_id='call-a'),
                ToolCallPart('_lazy_write_b', {}, tool_call_id='call-b'),
            ]
        )
    if len(tool_returns) == 2:
        # Turn 2 (workspace now ensured): two tools dispatch as parallel concurrent units.
        return ModelResponse(
            [
                ToolCallPart('_lazy_write_c', {}, tool_call_id='call-c'),
                ToolCallPart('_lazy_weather', {'city': 'SF'}, tool_call_id='call-sf'),
            ]
        )
    if len(tool_returns) == 4:
        # Turn 3: follow-up workspace read in parent workflow (fork target).
        return ModelResponse([ToolCallPart('_lazy_read_all', {}, tool_call_id='call-read')])
    return ModelResponse([TextPart(str(tool_returns[-1].content))])


lazy_parallel_agent = Agent(
    FunctionModel(_lazy_parallel_model),
    name='dbos_lazy_parallel',
    tools=[_lazy_write_a, _lazy_write_b, _lazy_write_c, _lazy_weather, _lazy_read_all],
    capabilities=[provider.capability(), DBOSDurability(ensure_workspace_on_start=False)],
)


@DBOS.workflow()
async def lazy_parallel_workflow() -> str:
    result = await lazy_parallel_agent.run('parallel then read')
    return result.output


_toggle_eager = True
_toggle_eager_agent = Agent(
    TestModel(custom_output_text='toggled'),
    name='dbos_lazy_toggle',
    capabilities=[provider.capability(), DBOSDurability(ensure_workspace_on_start=True)],
)
_toggle_lazy_agent = Agent(
    TestModel(custom_output_text='toggled'),
    name='dbos_lazy_toggle',
    capabilities=[provider.capability(), DBOSDurability(ensure_workspace_on_start=False)],
)


@DBOS.workflow()
async def lazy_toggle_workflow() -> str:
    agent = _toggle_eager_agent if _toggle_eager else _toggle_lazy_agent
    return (await agent.run('go')).output


async def test_dbos_lazy_workspace_skips_ensure_when_unused(dbos: DBOS) -> None:
    """With `ensure_workspace_on_start=False`, a run that never touches the workspace creates nothing."""
    provider.reset()
    durability = DBOSDurability.from_agent(lazy_idle_agent)
    assert durability is not None
    assert durability.ensure_workspace_on_start is False

    workflow_id = f'lazy-idle-{uuid.uuid4()}'
    with SetWorkflowID(workflow_id):
        output, ref_id = await lazy_idle_workflow()
    assert output == 'no tools'
    assert ref_id is None
    assert provider.log == []
    assert provider.environments == {}
    steps = [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)]
    assert steps == ['DBOS.patch-pydantic_ai:concurrent_units', 'dbos_lazy_idle__model.request']


async def test_dbos_lazy_workspace_parallel_non_workspace_tools_and_pre_request_unit_create_nothing(
    dbos: DBOS,
) -> None:
    """Parallel tools that never touch the workspace and pre-request concurrent units create no workspace."""
    provider.reset()
    wf_tools = f'lazy-non-ws-{uuid.uuid4()}'
    with SetWorkflowID(wf_tools):
        output, ref_id = await lazy_non_ws_parallel_workflow()
    assert output == 'sunny:NYC,sunny:LA'
    assert ref_id is None
    assert provider.log == []
    assert provider.environments == {}

    wf_guard = f'lazy-guard-{uuid.uuid4()}'
    with SetWorkflowID(wf_guard):
        guard_output, guard_ref = await lazy_pre_request_unit_workflow()
    assert guard_output == 'screened'
    assert guard_ref is None
    assert provider.log == []
    assert provider.environments == {}


async def test_dbos_lazy_workspace_sequential_until_ensured_then_parallel_units_replay_on_fork(dbos: DBOS) -> None:
    """Turn 1 runs sequentially until workspace is ensured; Turn 2 dispatches parallel units; forking right after
    the parallel units (before Turn 3's `_lazy_read_all`) replays the single parent-ensured environment."""
    provider.reset()
    workflow_id = f'lazy-parallel-{uuid.uuid4()}'
    with SetWorkflowID(workflow_id):
        output = await lazy_parallel_workflow()
    assert output == 'alpha+beta+gamma'
    assert list(provider.environments) == ['env-1']
    assert provider.log == ['create:env-1']

    steps = await dbos.list_workflow_steps_async(workflow_id)
    step_names = [step['function_name'] for step in steps]
    # `ensure` runs in the parent workflow during Turn 1, before Turn 2's concurrent units.
    ensure_idx = step_names.index('dbos_lazy_parallel__capability__workspace.call')
    unit_indices = [i for i, name in enumerate(step_names) if name == 'dbos_lazy_parallel__concurrent_unit']
    assert len(unit_indices) == 2
    assert ensure_idx < unit_indices[0]

    # Fork right after the second concurrent unit (before Turn 3's model request and `_lazy_read_all`):
    # recovery replays the parent's `ensure` and Turn 2's units, then executes `_lazy_read_all` against `env-1`.
    fork_step = steps[unit_indices[-1] + 1]['function_id']
    handle = await DBOS.fork_workflow_async(workflow_id, fork_step)
    assert await handle.get_result() == 'alpha+beta+gamma'
    assert list(provider.environments) == ['env-1']


async def test_dbos_lazy_workspace_toggle_fails_loudly_on_replay_mismatch(dbos: DBOS) -> None:
    """Replaying a workflow recorded with `ensure_workspace_on_start=True` under `False` fails with step mismatch."""
    global _toggle_eager
    from dbos._error import DBOSUnexpectedStepError

    provider.reset()
    _toggle_eager = True
    workflow_id = f'lazy-toggle-{uuid.uuid4()}'
    with SetWorkflowID(workflow_id):
        assert await lazy_toggle_workflow() == 'toggled'
    steps = await dbos.list_workflow_steps_async(workflow_id)

    _toggle_eager = False
    try:
        handle = await DBOS.fork_workflow_async(workflow_id, len(steps))
        with pytest.raises(DBOSUnexpectedStepError):
            await handle.get_result()
    finally:
        _toggle_eager = True


def test_dbos_lazy_workspace_refuses_child_workflow_tools_without_registering_workflows() -> None:
    """`ensure_workspace_on_start=False` rejects DBOS child-workflow tools before registering any DBOS workflow."""
    from dbos._dbos import _get_or_create_dbos_registry  # pyright: ignore[reportPrivateUsage]

    registry = _get_or_create_dbos_registry()
    before = set(registry.workflow_info_map)

    with pytest.raises(UserError, match='ensure_workspace_on_start=False'):
        Agent(
            TestModel(),
            name='dbos_lazy_child_meta',
            tools=[Tool(left, metadata={'dbos': child_workflow})],
            capabilities=[provider.capability(), DBOSDurability(ensure_workspace_on_start=False)],
        )

    with pytest.raises(UserError, match='ensure_workspace_on_start=False'):
        Agent(
            TestModel(),
            name='dbos_lazy_child_set_meta',
            tools=[right],
            capabilities=[
                provider.capability(),
                SetToolMetadata(tools=['right'], dbos=child_workflow),
                DBOSDurability(ensure_workspace_on_start=False),
            ],
        )

    assert set(registry.workflow_info_map) == before

    # Without a workspace capability, child-workflow tools are allowed even when the flag is off.
    no_ws_agent = Agent(
        TestModel(),
        deps_type=type(None),
        name='dbos_lazy_no_ws_child',
        tools=[Tool(left, metadata={'dbos': child_workflow})],
        capabilities=[DBOSDurability[None](ensure_workspace_on_start=False)],
    )
    durability = DBOSDurability.from_agent(no_ws_agent)
    assert durability is not None
    assert durability.ensure_workspace_on_start is False


# Nested agents (both eager and lazy) running inside a parent's concurrent unit must ensure their own workspace.
_nested_eager_delegate = Agent(
    TestModel(custom_output_text='nested-eager'),
    name='dbos_nested_eager_delegate',
    capabilities=[provider.capability(), DBOSDurability(ensure_workspace_on_start=True)],
)


async def _nested_lazy_tool(ctx: RunContext[None]) -> str:
    await ctx.workspace.write_text('nested.txt', 'ok')
    return await ctx.workspace.read_text('nested.txt')


_nested_lazy_delegate = Agent(
    TestModel(call_tools=['_nested_lazy_tool']),
    name='dbos_nested_lazy_delegate',
    tools=[_nested_lazy_tool],
    capabilities=[provider.capability(), DBOSDurability(ensure_workspace_on_start=False)],
)


async def _run_nested_eager(ctx: RunContext[None]) -> str:
    res = await _nested_eager_delegate.run('inner eager')
    assert res.workspace.ref is not None
    return f'{res.output}:{res.workspace.ref.id}'


async def _run_nested_lazy(ctx: RunContext[None]) -> str:
    res = await _nested_lazy_delegate.run('inner lazy')
    assert res.workspace.ref is not None
    return f'{res.output}:{res.workspace.ref.id}'


_outer_with_nested_delegates = Agent(
    TestModel(call_tools=['_run_nested_eager', '_run_nested_lazy']),
    name='dbos_outer_with_nested_delegates',
    tools=[_run_nested_eager, _run_nested_lazy],
    capabilities=[provider.capability(), DBOSDurability(ensure_workspace_on_start=True)],
)


@DBOS.workflow()
async def _outer_nested_delegates_workflow() -> list[str]:
    result = await _outer_with_nested_delegates.run('run both delegates')
    return [str(p.content) for m in result.all_messages() for p in m.parts if isinstance(p, ToolReturnPart)]


async def test_dbos_nested_agents_in_concurrent_units_can_ensure_own_workspaces(dbos: DBOS) -> None:
    """Both eager and lazy nested agents running inside a parent's concurrent unit can ensure their own workspaces."""
    provider.reset()
    workflow_id = f'nested-delegates-{uuid.uuid4()}'
    with SetWorkflowID(workflow_id):
        outputs = await _outer_nested_delegates_workflow()
    assert len(outputs) == 2
    assert any(o.startswith('nested-eager:env-') for o in outputs)
    assert any('"_nested_lazy_tool":"ok"' in o and ':env-' in o for o in outputs)
    # Parent + eager delegate + lazy delegate each created their own workspace.
    assert len(provider.environments) == 3


class _TouchingPreRequestUnit(AbstractCapability[Any]):
    """A pre-request concurrent unit that wrongly attempts to touch the parent's unensured lazy workspace."""

    def durable_traits(self) -> Any:
        from pydantic_ai.capabilities import DurableTraits

        return DurableTraits(runs_concurrent_work=True)

    async def before_model_request(self, ctx: RunContext[Any], request_context: Any) -> Any:
        durability = DBOSDurability.from_run_context(ctx)
        assert durability is not None and durability.in_durable_context
        runner = await durability.dispatch_concurrent_unit(ctx, durability.next_concurrent_unit_key(ctx, 'bad'))
        assert runner is not None

        async def touch() -> str:
            return await ctx.workspace.working_dir()

        await runner(touch)


_lazy_touching_unit_agent = Agent(
    TestModel(custom_output_text='unreachable'),
    name='dbos_lazy_touching_unit',
    capabilities=[provider.capability(), _TouchingPreRequestUnit(), DBOSDurability(ensure_workspace_on_start=False)],
)


@DBOS.workflow()
async def _lazy_touching_unit_workflow() -> str:
    return (await _lazy_touching_unit_agent.run('hello')).output


async def test_dbos_lazy_workspace_parent_touched_in_concurrent_unit_raises_user_error(dbos: DBOS) -> None:
    """A concurrent unit trying to lazily ensure its *parent* run's unensured workspace raises `UserError`."""
    from pydantic_ai.durable_exec._base import BaseDurabilityCapability

    assert BaseDurabilityCapability._execution_container_id(DBOSDurability()) is None  # pyright: ignore[reportPrivateUsage]
    provider.reset()
    workflow_id = f'lazy-touch-unit-{uuid.uuid4()}'
    with SetWorkflowID(workflow_id), pytest.raises(UserError, match='parent run workspace'):
        await _lazy_touching_unit_workflow()
    assert provider.environments == {}
