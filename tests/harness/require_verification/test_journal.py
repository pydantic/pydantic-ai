"""`RequireVerification` under a journaling engine: a recovery rebuilds the ledger over the journaled tool results."""

from __future__ import annotations

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import Tool
from pydantic_ai_harness.file_system import WRITE_FILE_KIND
from pydantic_ai_harness.require_verification import RequireVerification
from tests.durable_exec.test_durable_unit_side_effects import JournalDurability

from ._editing_agent import attempts, editing_model


async def test_recovery_after_tool_units_redirects_the_same_way() -> None:
    journal: dict[tuple[str, int], object] = {}
    requests: list[int] = []
    tool_runs: list[str] = []
    crash = True
    # One instance for both attempts, as a worker's agent would hold: the recovery must not see the first attempt's
    # edit, result or redirect.
    require_verification = RequireVerification[None]()

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        answered = sum(isinstance(message, ModelResponse) for message in messages)
        requests.append(answered)
        if answered == 3 and crash:
            raise RuntimeError('worker crashed')
        return editing_model(messages, info)

    def write_file(path: str, content: str) -> str:
        """Write a file."""
        tool_runs.append('write_file')
        return f'Wrote {path}.'

    def run_command(command: str) -> str:
        """Run a shell command."""
        tool_runs.append('run_command')
        return '(no output)'

    def build() -> Agent[None, str]:
        return Agent(
            FunctionModel(model),
            name='require_verification_journal',
            deps_type=type(None),
            tools=[
                Tool(write_file, tool_kind=WRITE_FILE_KIND),
                Tool(run_command, metadata={'code_arg_language': 'shell', 'code_arg_name': 'command'}),
            ],
            capabilities=[require_verification, JournalDurability(journal)],
        )

    # The worker crashes on the request after the verification passed, once the edit, the redirect and the passing
    # result were all recorded.
    with pytest.raises(RuntimeError, match='worker crashed'):
        await build().run('Fix the bug')
    assert tool_runs == ['write_file', 'run_command']

    crash = False
    result = await build().run('Fix the bug')

    assert result.output == 'Verified.'
    assert attempts(result.all_messages()) == [1]
    # The recovery took both tool calls and the first three responses from the journal and rebuilt the ledger over
    # them: only the request that crashed was sent again, and the passing check let the run end.
    assert tool_runs == ['write_file', 'run_command']
    assert requests == [0, 1, 2, 3, 3]
