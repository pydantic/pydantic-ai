"""Workspaces under `TemporalDurability`, against a real sandboxed worker.

Not VCR tests: the behavior under test is where each workspace call runs (an activity, or directly
inside one), which needs the Temporal server's history rather than a provider recording. The shared
scenarios live in `workspace_scenarios.py`; this module runs them in a Temporal workflow and adds what
only Temporal has. The fake provider's environments live in the worker process: the sandboxed workflow
re-imports the scenario module and can construct a backend, but only an activity can reach one.
"""

from __future__ import annotations

import json
import sys
import uuid
from dataclasses import dataclass
from datetime import timedelta
from importlib.machinery import ModuleSpec
from typing import Any

import anyio
import pytest

from pydantic_ai import Agent
from pydantic_ai._run_context import get_current_run_context
from pydantic_ai.capabilities import Capability
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.test import TestModel
from pydantic_ai.workspaces import (
    ReadOnlyWorkspace,
    Workspace,
    WorkspaceOutputLimitError,
    WorkspaceReadOnlyError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)

from ...workspace_fakes import InMemoryProvider
from ..workspace_scenarios import SCENARIOS, Check, ScenarioFailed, cases, scenario_agents

try:
    from temporalio import activity, workflow
    from temporalio.activity import _Definition as ActivityDefinition  # pyright: ignore[reportPrivateUsage]
    from temporalio.api.enums.v1 import EventType
    from temporalio.api.failure.v1 import Failure
    from temporalio.client import Client, WorkflowExecutionStatus, WorkflowFailureError, WorkflowHandle, WorkflowHistory
    from temporalio.common import RetryPolicy
    from temporalio.testing import ActivityEnvironment
    from temporalio.worker import Replayer, UnsandboxedWorkflowRunner, Worker
    from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner
    from temporalio.workflow import ActivityConfig

    from pydantic_ai.durable_exec._workspace import WorkspaceCall
    from pydantic_ai.durable_exec.prefect import PrefectDurability
    from pydantic_ai.durable_exec.temporal import (
        AgentPlugin,
        PydanticAIPayloadConverter,
        PydanticAIPlugin,
        TemporalDurability,
        _workflow_runner,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.durable_exec.temporal._run_context import TemporalRunContext
    from pydantic_ai.durable_exec.temporal._toolset import with_non_retryable_errors
    from pydantic_ai.durable_exec.temporal._transports import _WorkspaceCallWire

except ImportError:  # pragma: lax no cover
    pytest.skip('temporal not installed', allow_module_level=True)


# The 3.14 durable-exec CI leg takes this skip; every other leg falls through.
if sys.version_info >= (3, 14):  # pragma: lax no cover
    pytest.skip(
        'temporalio sandbox is incompatible with Python 3.14: '
        'sandbox module state accumulates across validation cycles causing import failures after ~22 workflows '
        '(remove when https://github.com/temporalio/sdk-python/issues/1326 closes)',
        allow_module_level=True,
    )

try:
    import logfire  # pyright: ignore[reportUnusedImport]  # noqa: F401
except ImportError:  # pragma: lax no cover
    pytest.skip('logfire not installed', allow_module_level=True)

try:
    import mcp  # pyright: ignore[reportUnusedImport]  # noqa: F401
except ImportError:  # pragma: lax no cover
    pytest.skip('mcp not installed', allow_module_level=True)

try:
    import openai  # pyright: ignore[reportUnusedImport]  # noqa: F401
except ImportError:  # pragma: lax no cover
    pytest.skip('openai not installed', allow_module_level=True)


with workflow.unsafe.imports_passed_through():
    from ..._inline_snapshot import snapshot

    # Loads `vcr`, which Temporal doesn't like without passing through the import
    from ._shared import (
        BASE_ACTIVITY_CONFIG,
        TASK_QUEUE,
        _workflow_failure_cause,  # pyright: ignore[reportPrivateUsage]
    )

pytestmark = [
    pytest.mark.filterwarnings('ignore::pydantic.PydanticDeprecatedSince20'),
    pytest.mark.xdist_group(name='temporal-workspace'),
]


@pytest.mark.parametrize('durability', [TemporalDurability, PrefectDurability])
def test_idless_capability_toolset_still_requires_an_id_without_a_workspace(
    durability: type[TemporalDurability] | type[PrefectDurability],
) -> None:
    with pytest.raises(UserError, match='unique `id`'):
        Agent(TestModel(), name='instructions_only', capabilities=[Capability(instructions='x'), durability()])


def test_temporal_runner_passes_installed_harness_through(monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic_ai.durable_exec import temporal

    runner = SandboxedWorkflowRunner()

    def installed(module: str) -> ModuleSpec | None:
        return ModuleSpec(module, loader=None) if module == 'pydantic_ai_harness' else None

    monkeypatch.setattr(temporal, 'find_spec', installed)
    configured = _workflow_runner(runner)
    assert isinstance(configured, SandboxedWorkflowRunner)
    assert 'pydantic_ai_harness' in configured.restrictions.passthrough_modules
    assert 'opentelemetry' in configured.restrictions.passthrough_modules

    def absent(module: str) -> ModuleSpec | None:
        return None

    monkeypatch.setattr(temporal, 'find_spec', absent)
    configured = _workflow_runner(runner)
    assert isinstance(configured, SandboxedWorkflowRunner)
    assert 'pydantic_ai_harness' not in configured.restrictions.passthrough_modules
    assert 'opentelemetry' not in configured.restrictions.passthrough_modules


def test_workspace_failures_do_not_retry_temporal_activities() -> None:
    policy = with_non_retryable_errors(RetryPolicy())
    assert {
        WorkspaceTimeoutError.__name__,
        WorkspaceOutputLimitError.__name__,
        WorkspaceReadOnlyError.__name__,
        WorkspaceUnavailableError.__name__,
    } <= set(policy.non_retryable_error_types or [])


# --- The shared scenarios, in a workflow ---------------------------------------------------------

provider = InMemoryProvider(in_unit=activity.in_activity)
agents = scenario_agents(lambda: TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG), prefix='', provider=provider)


@workflow.defn
class ScenarioWorkflow:
    @workflow.run
    async def run(self, name: str, arg: str) -> Any:
        info = workflow.info()
        return await SCENARIOS[name](agents, arg or None, f'{info.workflow_id}:{info.run_id}')


async def _execute(client: Client, name: str, arg: str | None = None) -> tuple[Any, WorkflowHistory]:
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ScenarioWorkflow],
        plugins=[AgentPlugin(agent) for agent in agents.all()],
    ):
        handle = await client.start_workflow(
            ScenarioWorkflow.run,
            args=[name, arg or ''],
            id=f'{name}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=30),
        )
        try:
            output = await handle.result()
        except WorkflowFailureError as error:
            cause = _workflow_failure_cause(error)
            raise ScenarioFailed(cause.type or '', cause.message) from error
        return output, await handle.fetch_history()


# `prepare_reads` checks an in-process engine; each Temporal activity rebuilds the backend from the ref.
@pytest.mark.parametrize('check', [case for case in cases() if case.id not in ('uncaught', 'prepare_reads')])
async def test_workspace_scenario(client: Client, check: Check) -> None:
    provider.reset()

    async def run(name: str, arg: str | None) -> Any:
        return (await _execute(client, name, arg))[0]

    await check(run, agents)


async def test_an_uncaught_builtin_workspace_error_fails_the_workflow_task(client: Client) -> None:
    """Like any exception in workflow code, it fails the task, which Temporal retries until a fix is deployed."""
    provider.reset()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ScenarioWorkflow],
        plugins=[AgentPlugin(agent) for agent in agents.all()],
    ):
        handle = await client.start_workflow(
            ScenarioWorkflow.run, args=['uncaught', ''], id=f'uncaught-{uuid.uuid4()}', task_queue=TASK_QUEUE
        )
        try:
            with anyio.fail_after(30):  # hang guard
                while not (failures := await _workflow_task_failures(handle)):
                    await anyio.sleep(0.1)
            assert 'missing.txt' in failures[0].message
            assert failures[0].application_failure_info.type == 'FileNotFoundError'
            assert (await handle.describe()).status == WorkflowExecutionStatus.RUNNING
        finally:
            await handle.terminate()


async def _workflow_task_failures(handle: WorkflowHandle[Any, Any]) -> list[Failure]:
    return [
        event.workflow_task_failed_event_attributes.failure
        async for event in handle.fetch_history_events()
        if event.event_type == EventType.EVENT_TYPE_WORKFLOW_TASK_FAILED
    ]


def _activity_names(history: WorkflowHistory) -> list[str]:
    return [
        event.activity_task_scheduled_event_attributes.activity_type.name
        for event in history.events
        if event.HasField('activity_task_scheduled_event_attributes')
    ]


async def test_workspace_calls_from_workflow_code_are_activities_and_replay_dispatches_nothing(client: Client) -> None:
    """Hooks and the result reach the workspace through activities; the tools' calls run inside theirs."""
    provider.reset()
    _, history = await _execute(client, 'fresh')
    assert _activity_names(history) == snapshot(
        [
            'agent__fresh__capability__workspace__call',
            'agent__fresh__capability__workspace__call',
            'agent__fresh__model_request',
            'agent__fresh__toolset__<agent>__call_tool',
            'agent__fresh__toolset__<agent>__call_tool',
            'agent__fresh__model_request',
            'agent__fresh__capability__workspace__call',
            'agent__fresh__capability__workspace__call',
        ]
    )
    log = list(provider.log)

    replay = await Replayer(workflows=[ScenarioWorkflow], plugins=[PydanticAIPlugin()]).replay_workflow(history)
    assert replay.replay_failure is None
    assert provider.log == log


async def test_workspace_runs_draw_their_run_id_without_the_stable_id_patch(client: Client) -> None:
    """Workspace agents drew a default `run_id` before every durable run did, so they draw without the patch.

    Their histories from before therefore replay unchanged, and new ones carry no marker for that patch.
    """
    provider.reset()
    (generated, _, engine_id), history = await _execute(client, 'run_id')
    assert generated.startswith(f'{engine_id.split(":")[1]}:')
    # The only marker is the workspace create token's, which the run's `ensure` drew.
    assert _patch_ids(history) == {'pydantic_ai:replay_stable_workspace_token'}

    replay = await Replayer(workflows=[ScenarioWorkflow], plugins=[PydanticAIPlugin()]).replay_workflow(history)
    assert replay.replay_failure is None


# --- The activity side on its own ---------------------------------------------------------------


async def test_activity_refuses_a_ref_no_worker_capability_recognizes() -> None:
    """An `ensure` activity for a ref the worker's capabilities cannot rebuild fails with an explanation."""
    agent = Agent(TestModel(), name='ctx', capabilities=[provider.capability(), TemporalDurability()])
    durability = TemporalDurability.from_agent(agent)
    assert durability is not None
    ensure = next(
        item
        for item in durability.temporal_activities
        if ActivityDefinition.must_from_callable(item).name == 'agent__ctx__capability__workspace__call'  # pyright: ignore[reportUnknownMemberType]
    )
    wire = _WorkspaceCallWire(
        call=WorkspaceCall(method='ensure'),
        ref=WorkspaceRef(provider='other', id='x'),
        serialized_run_context={'run_id': 'r', 'workspace_ref': {'provider': 'other', 'id': 'x'}},
    )

    with pytest.raises(UserError, match="No capability can supply the workspace 'x' from provider 'other'"):
        await ActivityEnvironment().run(ensure, wire, None)


async def test_a_workspace_backend_finds_the_runs_context_in_the_activity() -> None:
    """A backend method takes no `ctx`, so the workspace activity installs the run's rebuilt context as the current one."""
    seen: list[str | None] = []

    def in_activity_recording_context() -> bool:
        ctx = get_current_run_context()
        seen.append(None if ctx is None else ctx.run_id)
        return activity.in_activity()

    recording = InMemoryProvider(in_unit=in_activity_recording_context)
    recording.environments['seeded'] = {}
    agent = Agent(TestModel(), name='ctx', capabilities=[recording.capability(), TemporalDurability()])
    durability = TemporalDurability.from_agent(agent)
    assert durability is not None
    call = next(
        item
        for item in durability.temporal_activities
        if ActivityDefinition.must_from_callable(item).name == 'agent__ctx__capability__workspace__call'  # pyright: ignore[reportUnknownMemberType]
    )
    ref = WorkspaceRef(provider='fake', id='seeded')
    wire = _WorkspaceCallWire(
        call=WorkspaceCall(method='exists', path='note.txt'),
        ref=ref,
        serialized_run_context={'run_id': 'the-run', 'workspace_ref': {'provider': 'fake', 'id': 'seeded'}},
    )

    await ActivityEnvironment().run(call, wire, None)

    assert seen and set(seen) == {'the-run'}
    assert get_current_run_context() is None


def test_activity_run_context_rebuilds_the_workspace_from_the_serialized_ref() -> None:
    """The restore path on its own: a custom context that sets `workspace` wins, a missing capability explains."""
    agent = Agent(TestModel(), name='ctx', capabilities=[provider.capability(read_only=True), TemporalDurability()])
    durability = TemporalDurability.from_agent(agent)
    assert durability is not None
    serialized = {'run_id': 'r', 'workspace_ref': {'provider': 'fake', 'id': 'seeded'}}

    restored = durability.deserialize_operation_run_context(serialized, None)
    assert isinstance(restored.workspace, ReadOnlyWorkspace)
    assert restored.workspace.ref == WorkspaceRef(provider='fake', id='seeded')

    class OwnWorkspace(TemporalRunContext[Any]):
        @classmethod
        def deserialize_run_context(cls, ctx: dict[str, Any], deps: Any) -> OwnWorkspace:
            return cls(**{**ctx, 'workspace': Workspace(provider.backend(None))}, deps=deps)

    own = Agent(
        TestModel(),
        name='ctx',
        capabilities=[provider.capability(), TemporalDurability(run_context_type=OwnWorkspace)],
    )
    own_durability = TemporalDurability.from_agent(own)
    assert own_durability is not None
    own_ctx = own_durability.deserialize_operation_run_context(serialized, None)
    assert type(own_ctx.workspace) is Workspace and own_ctx.workspace.ref is None

    no_ref = durability.deserialize_operation_run_context({'run_id': 'r'}, None)
    assert no_ref.workspace.ref is None

    foreign = durability.deserialize_operation_run_context(
        {'run_id': 'r', 'workspace_ref': {'provider': 'other', 'id': 'x'}}, None
    )
    assert foreign.workspace.ref is None


# --- The replay-stable workspace create token ---------------------------------------------------

named_provider = InMemoryProvider('named', in_unit=activity.in_activity, named_creates=True)
token_agent = Agent(
    TestModel(),
    name='token',
    capabilities=[
        named_provider.capability(),
        TemporalDurability(
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60),
                retry_policy=RetryPolicy(maximum_attempts=2, initial_interval=timedelta(milliseconds=1)),
            )
        ),
    ],
)


@workflow.defn
class TokenWorkflow:
    @workflow.run
    async def run(self, run_id: str) -> str | None:
        ref = (await token_agent.run('go', run_id=run_id)).workspace.ref
        return ref.id if ref else None


async def _execute_token(client: Client, run_id: str) -> tuple[str | None, WorkflowHistory]:
    async with Worker(client, task_queue=TASK_QUEUE, workflows=[TokenWorkflow], plugins=[AgentPlugin(token_agent)]):
        handle = await client.start_workflow(
            TokenWorkflow.run,
            args=[run_id],
            id=f'token-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=30),
        )
        return await handle.result(), await handle.fetch_history()


def _patch_ids(history: WorkflowHistory) -> set[str]:
    """The IDs of the `workflow.patched()` markers recorded in `history`."""
    return {
        json.loads(event.marker_recorded_event_attributes.details['patch-data'].payloads[0].data)['id']
        for event in history.events
        if event.marker_recorded_event_attributes.marker_name == 'core_patch'
    }


async def test_a_retried_ensure_activity_finds_the_environment_the_failed_attempt_created(client: Client) -> None:
    """The token is in the activity's input, so the retry, which rebuilds the backend, names the environment alike."""
    named_provider.reset()
    named_provider.crash_after_create = RuntimeError('worker lost')
    created, history = await _execute_token(client, 'run-1')
    assert named_provider.log == [f'create:{created}', f'found:{created}']
    assert _patch_ids(history) == {'pydantic_ai:replay_stable_workspace_token'}

    replay = await Replayer(workflows=[TokenWorkflow], plugins=[PydanticAIPlugin()]).replay_workflow(history)
    assert replay.replay_failure is None


async def test_workflows_given_the_same_run_id_create_their_own_environments(client: Client) -> None:
    named_provider.reset()
    first, _ = await _execute_token(client, 'chosen')
    second, _ = await _execute_token(client, 'chosen')
    assert first != second
    assert len(named_provider.environments) == 2


two_run_ids: list[str] = []
"""The default `run_id` each `TwoRunsWorkflow` execution, replays included, gave its second run."""


@workflow.defn
class TwoRunsWorkflow:
    """A run whose `ensure` may draw a token, then a run whose default `run_id` draws from the same random sequence."""

    @workflow.run
    async def run(self) -> list[str | None]:
        first = (await token_agent.run('go', run_id='run-1')).workspace.ref
        second = await token_agent.run('go')
        two_run_ids.append(second.run_id)
        return [first.id if first else None, second.run_id]


@pytest.mark.parametrize('patched', [True, False], ids=['patched', 'recorded before the patch'])
async def test_a_history_replays_with_the_draws_it_was_recorded_with(
    client: Client, monkeypatch: pytest.MonkeyPatch, patched: bool
) -> None:
    """A history recorded before the patch replays without the token draw, so later draws keep their values.

    The second run's default `run_id` comes from `workflow.uuid4()` after the first run's gated draw: a replay
    that drew where the recording didn't would give it another ID. Faking `workflow.patched` off for the token
    patch stands in for the code before the upgrade; both runs use the unsandboxed runner, so the replay can
    report the IDs it computed.
    """
    named_provider.reset()
    two_run_ids.clear()
    with monkeypatch.context() as patch:
        if not patched:
            real_patched = workflow.patched

            def before_the_patch(patch_id: str) -> bool:
                return patch_id != 'pydantic_ai:replay_stable_workspace_token' and real_patched(patch_id)

            patch.setattr(workflow, 'patched', before_the_patch)
        async with Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=[TwoRunsWorkflow],
            plugins=[AgentPlugin(token_agent)],
            workflow_runner=UnsandboxedWorkflowRunner(),
        ):
            handle = await client.start_workflow(
                TwoRunsWorkflow.run,
                id=f'two-runs-{uuid.uuid4()}',
                task_queue=TASK_QUEUE,
                execution_timeout=timedelta(seconds=30),
            )
            created, run_id = await handle.result()
            history = await handle.fetch_history()
    assert _patch_ids(history) == ({'pydantic_ai:replay_stable_workspace_token'} if patched else set())
    # Without a token the environment is named as before.
    assert (created == 'env-1') is not patched

    two_run_ids.clear()
    replay = await Replayer(
        workflows=[TwoRunsWorkflow], plugins=[PydanticAIPlugin()], workflow_runner=UnsandboxedWorkflowRunner()
    ).replay_workflow(history)
    assert replay.replay_failure is None
    assert two_run_ids == [run_id]
    # The replay ran no activity, so it created nothing.
    assert len(named_provider.environments) == 2


def test_a_workspace_call_without_a_create_token_crosses_as_before() -> None:
    """The wire leaves `create_token` out when unset, so the input matches one recorded before the field existed."""

    @dataclass(kw_only=True)
    class WireBefore:
        call: WorkspaceCall
        ref: WorkspaceRef | None
        serialized_run_context: Any

    converter = PydanticAIPayloadConverter()
    fields: dict[str, Any] = {
        'call': WorkspaceCall(method='write_bytes', path='/remote/x', data=b'\x00\x01'),
        'ref': WorkspaceRef(provider='fake', id='env-1'),
        'serialized_run_context': {'run_id': 'r', 'loaded_capability_ids': {'a'}},
    }
    [payload] = converter.to_payloads([_WorkspaceCallWire(**fields)])
    assert 'create_token' not in json.loads(payload.data)
    [before] = converter.to_payloads([WireBefore(**fields)])
    assert payload.data == before.data

    # A payload recorded before the field existed still loads.
    [loaded] = converter.from_payloads([before], [_WorkspaceCallWire])
    assert loaded.create_token is None and loaded.call == fields['call'] and loaded.ref == fields['ref']

    [with_token] = converter.to_payloads([_WorkspaceCallWire(**fields, create_token='token')])
    assert json.loads(with_token.data)['create_token'] == 'token'
