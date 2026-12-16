"""Hooks of a `CodeMode` nested tool call reading `tool_access='refuse'` state under `DBOSDurability`."""

from __future__ import annotations

import uuid
from collections.abc import Generator
from pathlib import Path

import pytest

from pydantic_ai import Agent
from pydantic_ai.models.function import FunctionModel
from pydantic_ai_harness import CodeMode
from tests.conftest import try_import

from ._code_mode_agent import CAPABILITIES, EXPECTED_ADDITIONS, add, additions, code_mode_model

with try_import() as imports_successful:
    from dbos import DBOS, DBOSConfig, SetWorkflowID

    from pydantic_ai.durable_exec.dbos import DBOSDurability

pytestmark = [
    pytest.mark.xdist_group(name='harness-dbos'),
    pytest.mark.skipif(not imports_successful(), reason='dbos not installed'),
]


@pytest.fixture
def dbos(tmp_path: Path) -> Generator[DBOS, None, None]:
    config: DBOSConfig = {
        'name': 'code_mode_state_repro',
        'system_database_url': f'sqlite:///{tmp_path / "dbos.sqlite"}',
        'enable_otlp': False,
    }
    instance = DBOS(config=config)
    DBOS.launch()
    try:
        yield instance
    finally:
        DBOS.destroy()


@pytest.mark.parametrize('capability', list(CAPABILITIES))
def test_nested_tool_call_hooks_read_state(dbos: DBOS, capability: str) -> None:
    """The hooks of the tool calls a `run_code` call makes read the run's capability state inside a DBOS workflow.

    Each capability keeps `tool_access='refuse'` state, which a durable unit can't reach, so the hooks must run in
    the run's own code. Not a VCR test: `FunctionModel` scripts the one `run_code` call, so no model request is made.
    """
    agent = Agent(
        FunctionModel(code_mode_model),
        name=f'code_mode_state_dbos_{capability}',
        tools=[add],
        capabilities=[CodeMode(), CAPABILITIES[capability](), DBOSDurability()],
    )

    @DBOS.workflow(name=f'code_mode_state_dbos_{capability}')
    def workflow() -> str:
        return agent.run_sync('Add').output

    additions.clear()
    with SetWorkflowID(str(uuid.uuid4())):
        workflow()
    assert additions == EXPECTED_ADDITIONS[capability]
