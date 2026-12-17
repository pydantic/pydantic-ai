"""Hooks of a `CodeMode` nested tool call reading `tool_access='refuse'` state under `PrefectDurability`."""

from __future__ import annotations

from pathlib import Path

import pytest

from pydantic_ai import Agent
from pydantic_ai.models.function import FunctionModel
from pydantic_ai_harness import CodeMode
from tests.conftest import try_import

from .nested_tool_call_state import CAPABILITIES, EXPECTED_ADDITIONS, add, additions, code_mode_model, spilled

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
    spill_dir = tmp_path / 'spills'
    agent = Agent(
        FunctionModel(code_mode_model),
        name=f'code_mode_state_prefect_{capability}',
        deps_type=type(None),
        tools=[add],
        capabilities=[CodeMode(), CAPABILITIES[capability](spill_dir), PrefectDurability()],
    )

    @flow
    async def run() -> str:
        return (await agent.run('Add')).output

    additions.clear()
    with temporary_settings({PREFECT_LOCAL_STORAGE_PATH: tmp_path / 'prefect'}):
        output = await run()
    assert additions == EXPECTED_ADDITIONS[capability]
    if capability == 'tool_output_limits':
        # Both nested results were spilled, and `run_code` handed the model the second one's handle, which names the
        # nested call its spill came from.
        assert spilled(output, spill_dir) == (2, ['code__2.0'])
