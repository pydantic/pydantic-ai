"""The Temporal workflow that makes a case's calls, which D1 runs and the recorded history corpus replays.

`tests/harness/test_durable_temporal_replay.py` runs it on a dev server and replays what it recorded,
`tests/harness/record_durable_histories.py` records its histories into `tests/harness/durable_histories`, and
`tests/harness/test_durable_history_replay.py` replays those on the current code. A history replays only on a workflow
and agent that schedule what it recorded, so the names here are compatibility data: the workflow type `CaseWorkflow`,
the agent name `<case>_agent`, its `PROMPT`, and the case name the workflow is started with.

The workflow runs unsandboxed: the cases' stand-ins (in-process MCP servers, counting clients, temporary directories)
live in this process, and replaying is what checks determinism.
"""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.worker import UnsandboxedWorkflowRunner
from temporalio.workflow import ActivityConfig

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.durable_exec.temporal import TemporalDurability
from tests._timeouts import READINESS_WAIT_TIMEOUT

from ._contracts import CASES
from ._durable_cases import PROMPT, build_case, observe_run, streaming_one_call_per_response

TASK_QUEUE = 'capability-cases'

RUNNER = UnsandboxedWorkflowRunner()
"""The runner that workers and `Replayer`s run `CaseWorkflow` on; it holds no state, so one instance serves all."""

AGENTS: dict[str, Agent[None, str]] = {}
"""The agent that makes each case's calls, which `CaseWorkflow` runs by case name; whoever runs it registers them."""

HISTORY_CASES_DIRECTORY = Path('/tmp/pydantic-ai-durable-histories')
"""Where the corpus's cases are built, each in `<case>/`, when recorded and when replayed.

A workspace case's history records its directory as the workspace's ref, and a replay that builds the case elsewhere
supplies another workspace, so both build it at this fixed path. It's a Linux path, like the CI that replays them.
"""


@workflow.defn(failure_exception_types=[Exception])
class CaseWorkflow:
    """Runs the agent of the case it's given; failing on any exception, so a broken case fails fast."""

    @workflow.run
    async def run(self, name: str) -> str:
        return (await AGENTS[name].run(PROMPT)).output


@workflow.defn(name='CaseWorkflow')
class ReplayedCaseWorkflow:
    """`CaseWorkflow` for a `Replayer`, without its `failure_exception_types`.

    When the code raises where the replayed history goes on, a `Replayer` (temporalio 1.31) hangs on a workflow that
    lists `Exception` as a failure type, and reports the nondeterminism error on one that doesn't.
    """

    @workflow.run
    async def run(self, name: str) -> str:
        return (await AGENTS[name].run(PROMPT)).output


@workflow.defn(failure_exception_types=[Exception])
class ScenarioWorkflow:
    """Runs the agent of the scenario it's given, and returns what the run observed."""

    @workflow.run
    async def run(self, scenario: str) -> list[str]:
        return await observe_run(AGENTS[scenario])


@workflow.defn(name='ScenarioWorkflow')
class ReplayedScenarioWorkflow:
    """`ScenarioWorkflow` for a `Replayer`, without its `failure_exception_types`, for the reason `ReplayedCaseWorkflow`
    gives."""

    @workflow.run
    async def run(self, scenario: str) -> list[str]:
        return await observe_run(AGENTS[scenario])


def history_case_directory(name: str) -> Path:
    """An empty `HISTORY_CASES_DIRECTORY` directory to build the case of `name` in."""
    directory = HISTORY_CASES_DIRECTORY / name
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True)
    return directory


def temporal_durability() -> TemporalDurability[None]:
    """`TemporalDurability` configured for a single attempt so a failing activity fails fast."""
    return TemporalDurability[None](
        activity_config=ActivityConfig(
            start_to_close_timeout=timedelta(seconds=READINESS_WAIT_TIMEOUT),
            retry_policy=RetryPolicy(maximum_attempts=1),
        )
    )


def build_case_agent(
    name: str, capabilities: Sequence[AbstractCapability[None]], durability: TemporalDurability[None]
) -> Agent[None, str]:
    """Build the durable Temporal agent for `name` from pre-built `capabilities` and `durability`."""
    calls = CASES[name].calls
    assert calls is not None
    return Agent(
        streaming_one_call_per_response(calls.made, calls.model_profile),
        name=f'{name}_agent',
        deps_type=type(None),
        capabilities=[*capabilities, durability],
    )


def case_agent(name: str, directory: Path) -> Agent[None, str]:
    """The durable agent that makes the calls of the case of `name`, built in `directory`.

    Raises `UserError` when Temporal refuses the agent, as it does one with an id-less toolset.
    """
    return build_case_agent(name, build_case(name, directory), temporal_durability())
