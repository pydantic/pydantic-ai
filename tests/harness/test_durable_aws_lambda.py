"""`DurableEngineSuite` under AWS Lambda, `TestAWSLambda`: every capability case's calls and every scenario.

AWS Lambda's durable execution runs the handler's orchestrator code again on every re-invocation, and serves each
step whose checkpoint it recorded from the checkpoint instead of running its body, like DBOS. `AWSLambdaEngine` runs
each agent through `run_durable` on the in-process `FakeDurableContext`, with no AWS service: a run is an invocation,
and recovering it is the re-invocation, which replays the recorded checkpoints, all of them or only the first few of
them, so the steps after the cut run live. `pydantic_ai_harness.aws_lambda._conformance` declares the cells that aren't
`supported`. `tests/harness/test_durable_tool_io.py` runs the same suite under DBOS, and
`tests/harness/test_durable_prefect.py` under Prefect.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path

import anyio.to_thread
import pytest

from pydantic_ai import Agent
from pydantic_ai.durable_exec.conformance import EngineRun
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.repo_context import RepoContext
from tests.workspace_fakes import LoggedLocalWorkspace

from ..capability_cases import DURABLE_AWS_LAMBDA, engine_table
from ._durable_cases import BuiltInEngineSuite, suite_cases

pytest.importorskip('aws_durable_execution_sdk_python')

from pydantic_ai_harness.aws_lambda import AWSLambdaDurability, run_durable

from .aws_lambda.conftest import FakeDurableContext, Operation

# A sequential engine runs `BackgroundTools`' calls in the foreground, which it warns about; its cell says so.
pytestmark = pytest.mark.filterwarnings('ignore:`BackgroundTools` runs .* in the foreground:UserWarning')

_RAN_AGAIN = ' (ran again)'
"""What a recovered run's unit is suffixed with when its step's body ran instead of returning its recorded result."""


@dataclass
class AWSLambdaEngine:
    """AWS Lambda durable execution on the in-process fake: a run is an invocation, and recovery re-invokes it."""

    name: str = 'aws_lambda'
    journals: dict[str, list[Operation]] = field(default_factory=dict[str, list[Operation]])
    """The checkpoints each run recorded, by run id."""
    agent_names: dict[str, str] = field(default_factory=dict[str, str])
    """The name of the agent each run ran, which prefixes its step names."""
    agents: dict[str, tuple[Agent[None, str], str]] = field(default_factory=dict[str, tuple[Agent[None, str], str]])
    """The agent and prompt each run started with: the handler a re-invocation runs again."""

    def durability(self) -> AWSLambdaDurability[None]:
        return AWSLambdaDurability[None]()

    async def run(self, agent: Agent[None, str], prompt: str) -> EngineRun:
        assert agent.name is not None
        run_id = str(uuid.uuid4())
        self.agent_names[run_id] = agent.name
        return await self._invoke(run_id, agent, prompt, FakeDurableContext(), ran_again=False)

    async def recover(self, run: EngineRun, *, after: int | None = None) -> EngineRun:
        """Invoke the handler again with the recorded checkpoints, which it serves without running their steps.

        With `after=k`, only the checkpoints up to the `k`th recorded result are kept, as if the invocation had ended
        there, so the later steps run live.
        """
        journal = self.journals[run.id]
        if after is not None:
            succeeded = [index for index, operation in enumerate(journal) if operation.status == 'succeeded']
            journal = journal[: succeeded[after - 1] + 1 if after else 0]
        agent, prompt = self.agents[run.id]
        recovered = str(uuid.uuid4())
        self.agent_names[recovered] = self.agent_names[run.id]
        return await self._invoke(
            recovered, agent, prompt, FakeDurableContext(journal=list(journal)), ran_again=after is None
        )

    async def _invoke(
        self, run_id: str, agent: Agent[None, str], prompt: str, context: FakeDurableContext, *, ran_again: bool
    ) -> EngineRun:
        self.agents[run_id] = (agent, prompt)

        def handler() -> str | BaseException:
            try:
                return run_durable(lambda: agent.run(prompt), context=context).output
            # No case raises mid-run under this engine since `PydanticAIDocs` is supported (#15623).
            except Exception as error:  # pragma: lax no cover
                return error

        output = await anyio.to_thread.run_sync(handler)
        self.journals[run_id] = context.operations
        units, failed = self._units(run_id, context, ran_again=ran_again, replayed=context.journal)
        return EngineRun(run_id, output, units, failed=failed)

    def _units(
        self, run_id: str, context: FakeDurableContext, *, ran_again: bool, replayed: list[Operation]
    ) -> tuple[list[str], list[str]]:
        """The steps whose result the engine checkpointed, and the ones it checkpointed an error for.

        In a re-invocation that replays the whole record, a step whose body ran instead of returning its recorded
        result is suffixed `(ran again)`.
        """
        prefix = f'{self.agent_names[run_id]}__'
        recorded = {id(operation) for operation in replayed}

        def unit(operation: Operation) -> str:
            name = (operation.name or '').removeprefix(prefix)
            return name + (_RAN_AGAIN if ran_again and id(operation) not in recorded else '')

        units = [unit(operation) for operation in context.operations if operation.status == 'succeeded']
        failed = [unit(operation) for operation in context.operations if operation.status == 'failed']
        return units, failed


class TestAWSLambda(BuiltInEngineSuite):
    support = engine_table('aws_lambda').support
    recovery = engine_table('aws_lambda').recovery
    cases = suite_cases(DURABLE_AWS_LAMBDA)
    durable_steps = 'aws_lambda'
    background_in_foreground = True
    model_request_units = ('model.request', 'model.request_stream')

    @pytest.fixture(scope='class')
    @classmethod
    def engine(cls) -> AWSLambdaEngine:
        return AWSLambdaEngine()

    @pytest.fixture
    def can_fork_mid_run(self) -> bool:
        return True


async def test_repo_context_makes_its_calls_one_at_a_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """AWS Lambda can't scope concurrent steps, so a load makes the calls it made before it could make them together.

    Without `AGENTS.md`, asking ahead would also ask where it leads. Not a VCR test: it counts workspace calls.
    """
    (tmp_path / '.git').mkdir()
    (tmp_path / 'CLAUDE.md').write_text('Rules.', encoding='utf-8')
    workspace = LoggedLocalWorkspace(tmp_path)
    engine = AWSLambdaEngine()
    agent = Agent(
        TestModel(custom_output_text='done'),
        name='repo_agent',
        deps_type=type(None),
        capabilities=[workspace, RepoContext[None](), engine.durability()],
    )
    patched = AWSLambdaDurability._patched  # pyright: ignore[reportPrivateUsage]

    async def before_the_patch(self: AWSLambdaDurability[object], patch_id: str) -> bool:
        return patch_id != 'pydantic_ai_harness:repo_context_look_ahead' and await patched(self, patch_id)

    with monkeypatch.context() as before_upgrade:
        before_upgrade.setattr(AWSLambdaDurability, '_patched', before_the_patch)
        assert (await engine.run(agent, 'go')).output == 'done'
    before = list(workspace.calls)
    workspace.calls.clear()
    assert (await engine.run(agent, 'go')).output == 'done'
    assert workspace.calls == before
    assert ('realpath', 'AGENTS.md') not in before
