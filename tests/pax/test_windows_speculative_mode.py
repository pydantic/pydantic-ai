"""Pax's code mode on a real `WindowsWorkspace`, which the `test-windows-workspace` CI job runs.

How the mount and its guidance follow a `'windows'` workspace is checked everywhere, with a fake, in
`test_speculative_mode.py`. A function model writes the code and reads the guidance, so no provider is involved.
"""

import sys
from pathlib import Path

import pytest

pytest.importorskip('pydantic_monty')

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, WindowsWorkspace
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_pax.runtime.speculation import SpeculationCounters
from pydantic_ai_pax.runtime.speculative_mode import guidance, speculative_capabilities
from tests.pax.function_models import streamed

pytestmark = pytest.mark.skipif(sys.platform != 'win32', reason='`WindowsWorkspace` runs only on Windows')

SNIPPET = """\
from pathlib import Path

Path('/workspace/copy.txt').write_text(Path('/workspace/notes.txt').read_text())
Path('/workspace/copy.txt').read_text()
"""


async def test_pathlib_reaches_the_workspace(tmp_path: Path) -> None:
    (tmp_path / 'notes.txt').write_text('notes')
    calls = iter([ToolCallPart('run_code', {'code': SNIPPET})])
    messages_seen: list[ModelMessage] = []
    instructions: list[str | None] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        messages_seen[:] = messages
        instructions.append(info.instructions)
        return ModelResponse(parts=[next(calls, TextPart('done'))])

    file_system = FileSystem(read_only_patterns=[])
    sandbox = speculative_capabilities(SpeculationCounters(), (file_system,))
    capabilities: list[AbstractCapability[object]] = [WindowsWorkspace(tmp_path), file_system, *sandbox]
    await Agent(streamed(respond), capabilities=capabilities).run('go')

    returned = [part.content for message in messages_seen for part in message.parts if isinstance(part, ToolReturnPart)]
    assert returned == ['notes']
    assert (tmp_path / 'copy.txt').read_text() == 'notes'
    assert guidance('read-write', windows=True).strip() in (instructions[0] or '')
