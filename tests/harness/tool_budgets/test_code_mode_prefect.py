"""Hooks of a `CodeMode` nested tool call reading `tool_access='refuse'` state under `PrefectDurability`."""

from __future__ import annotations

from pathlib import Path

import pytest

from pydantic_ai import Agent
from pydantic_ai.models.function import FunctionModel
from pydantic_ai_harness import CodeMode
from tests.conftest import try_import

from ._code_mode_agent import CAPABILITIES, EXPECTED_ADDITIONS, add, additions, code_mode_model

with try_import() as imports_successful:
    from prefect import flow
    from prefect.settings import PREFECT_LOCAL_STORAGE_PATH, temporary_settings

    from pydantic_ai.durable_exec.prefect import PrefectDurability

pytestmark = [
    pytest.mark.xdist_group(name='prefect'),
    pytest.mark.skipif(not imports_successful(), reason='prefect not installed'),
]


@pytest.mark.parametrize('capability', list(CAPABILITIES))
async def test_nested_tool_call_hooks_read_state(prefect_test_server: None, tmp_path: Path, capability: str) -> None:
    """The hooks of the tool calls a `run_code` call makes read the run's capability state inside a Prefect flow.

    Each capability keeps `tool_access='refuse'` state, which a durable unit can't reach, so the hooks must run in
    the run's own code. Not a VCR test: `FunctionModel` scripts the one `run_code` call, so no model request is made.
    """
    agent = Agent(
        FunctionModel(code_mode_model),
        name=f'code_mode_state_prefect_{capability}',
        tools=[add],
        capabilities=[CodeMode(), CAPABILITIES[capability](), PrefectDurability()],
    )

    @flow
    async def run() -> str:
        return (await agent.run('Add')).output

    additions.clear()
    with temporary_settings({PREFECT_LOCAL_STORAGE_PATH: tmp_path}):
        await run()
    assert additions == EXPECTED_ADDITIONS[capability]
