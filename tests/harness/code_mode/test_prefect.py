"""CodeMode limit refusal across Prefect flow retries and cached nested task results."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel

from pydantic_ai import Agent
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness import CodeMode
from tests.conftest import try_import
from tests.harness.code_mode import nested_tool_call_state

with try_import() as imports_successful:
    from prefect import flow
    from prefect.settings import PREFECT_LOCAL_STORAGE_PATH, temporary_settings

    from pydantic_ai.durable_exec.prefect import PrefectDurability

pytestmark = [
    pytest.mark.xdist_group(name='prefect'),
    pytest.mark.skipif(not imports_successful(), reason='prefect not installed'),
]


class TestCodeMode:
    @pytest.mark.parametrize(
        'code',
        [
            'await add(a=3, b=4)\nawait add(a=5, b=6)',
            'import asyncio\nawait asyncio.gather(add(a=3, b=4), add(a=5, b=6))',
        ],
        ids=['sequential', 'gather'],
    )
    async def test_tool_calls_limit_refuses_after_flow_retry(
        self, prefect_test_server: None, tmp_path: Path, code: str
    ) -> None:
        """Retry cached nested tool results without repeating side effects or losing the terminal refusal."""
        additions: list[tuple[int, int]] = []
        limit_errors: list[str] = []

        def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[ToolCallPart('run_code', {'code': code}, tool_call_id='limit')])

        async def add(a: int, b: int) -> int:
            """Add two numbers."""
            additions.append((a, b))
            return a + b

        agent = Agent(
            FunctionModel(model),
            name='code_mode_prefect_limit',
            tools=[add],
            capabilities=[CodeMode(), PrefectDurability()],
        )

        @flow(retries=1, retry_delay_seconds=0)
        async def run() -> None:
            try:
                await agent.run('Add twice', usage_limits=UsageLimits(tool_calls_limit=2))
            except UsageLimitExceeded as error:
                limit_errors.append(str(error))
                raise

        with (
            temporary_settings({PREFECT_LOCAL_STORAGE_PATH: tmp_path}),
            pytest.raises(UsageLimitExceeded, match=r'tool_calls_limit of 2 \(tool_calls=3\)'),
        ):
            await run()

        assert len(limit_errors) == 2
        assert limit_errors[0] == limit_errors[1]
        assert additions == [(3, 4)]

    async def test_code_mode_submits_final_output_in_a_flow(self, prefect_test_server: None, tmp_path: Path) -> None:
        """The code can submit the run's output under Prefect, with nested tools still running as tasks."""

        class Total(BaseModel):
            total: int

        def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            code = 'total = await add(a=40, b=2)\nfinal_result(total=total)'
            return ModelResponse(parts=[ToolCallPart('run_code', {'code': code}, tool_call_id='submit')])

        async def add(a: int, b: int) -> int:
            """Add two numbers."""
            return a + b

        agent = Agent(
            FunctionModel(model),
            name='code_mode_prefect_submit',
            output_type=Total,
            tools=[add],
            capabilities=[CodeMode(allow_final_output=True), PrefectDurability()],
        )

        @flow
        async def run() -> tuple[Total, int]:
            result = await agent.run('Add 40 and 2')
            return result.output, result.usage.requests

        with temporary_settings({PREFECT_LOCAL_STORAGE_PATH: tmp_path}):
            assert await run() == (Total(total=42), 1)

    @pytest.mark.parametrize('capability', list(nested_tool_call_state.CAPABILITIES))
    async def test_nested_tool_call_hooks_read_state(
        self, prefect_test_server: None, tmp_path: Path, capability: str
    ) -> None:
        """The hooks of the tool calls a `run_code` call makes read the run's capability state inside a Prefect flow.

        Each capability keeps `tool_access='refuse'` state, which a durable unit can't reach, so the hooks must run in
        the run's own code. Not a VCR test: `FunctionModel` scripts the one `run_code` call, so no model request is
        made.
        """
        spill_dir = tmp_path / 'spills'
        agent = Agent(
            FunctionModel(nested_tool_call_state.code_mode_model),
            name=f'code_mode_state_prefect_{capability}',
            deps_type=type(None),
            tools=[nested_tool_call_state.add],
            capabilities=[CodeMode(), nested_tool_call_state.CAPABILITIES[capability](spill_dir), PrefectDurability()],
        )

        @flow
        async def run() -> str:
            return (await agent.run('Add')).output

        nested_tool_call_state.additions.clear()
        with temporary_settings({PREFECT_LOCAL_STORAGE_PATH: tmp_path / 'prefect'}):
            output = await run()
        assert nested_tool_call_state.additions == nested_tool_call_state.EXPECTED_ADDITIONS[capability]
        if capability == 'tool_output_limits':
            # Both nested results were spilled, and `run_code` handed the model the second one's handle, which names
            # the nested call its spill came from.
            assert nested_tool_call_state.spilled(output, spill_dir) == (2, ['code__2.0'])
