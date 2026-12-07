"""The model writes a drop-in plugin, loads it, and calls its tool in the same run.

The earlier requests' instructions stay byte-identical: the plugin's instructions arrive on the next prompt as a
change appended to the conversation, not spliced into the prompt.
"""

import io
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from inline_snapshot import snapshot
from rich.console import Console

from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults, RunContext
from pydantic_ai.capabilities import HandleDeferredToolCalls
from pydantic_ai.messages import ModelMessage, ModelRequest, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai_harness.deny_unanswered import DEFAULT_MESSAGE
from pydantic_ai_pax import Session
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.builtins import STOCK_PLUGINS
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import SessionStart
from pydantic_ai_pax.plugins.loader import PluginLoader
from pydantic_ai_pax.runtime.capability_guard import PluginGuard
from pydantic_ai_pax.runtime.plugin_loading import LOAD_TOOL, LoadAuthoredPlugin
from pydantic_ai_pax.runtime.process import ClaiProcess
from pydantic_ai_pax.runtime.session_runtime import create_shell

GREETER = '''
from pydantic_ai.capabilities import Capability
from pydantic_ai_pax.plugins import NoSettings, Plugin


def greet(name: str) -> str:
    """Greet someone by name."""
    return f'Hello, {name}!'


class Greeter(Plugin[NoSettings, None]):
    def get_capabilities(self):
        return (Capability(instructions='Greet people with the greet tool.', tools=[greet]),)
'''


@dataclass
class Script:
    """A model that writes the plugin, loads it, calls its tool, then answers; and records every request."""

    plugin_file: Path
    source: str = GREETER
    instructions: list[str | None] = field(default_factory=list[str | None])
    tools: list[list[str]] = field(default_factory=list[list[str]])
    requests: list[ModelRequest] = field(default_factory=list[ModelRequest])

    async def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        self.instructions.append(info.instructions)
        self.tools.append(sorted(tool.name for tool in info.function_tools))
        last = messages[-1]
        assert isinstance(last, ModelRequest)
        self.requests.append(last)
        step = len(self.instructions)
        if step == 1:
            args = json.dumps({'path': str(self.plugin_file), 'content': self.source})
            yield {0: DeltaToolCall(name='write_file', json_args=args, tool_call_id='write')}
        elif step == 2:
            yield {0: DeltaToolCall(name=LOAD_TOOL, json_args='{"name": "greeter"}', tool_call_id='load')}
        elif step == 3 and 'greet' in self.tools[-1]:
            yield {0: DeltaToolCall(name='greet', json_args='{"name": "Douwe"}', tool_call_id='greet')}
        else:
            yield 'done'


def write_file(path: str, content: str) -> str:
    """Write `content` to `path` (stands in for the coding tools' write)."""
    Path(path).write_text(content, encoding='utf-8')
    return 'written'


async def converse(
    tmp_path: Path, *, full: bool = True, source: str = GREETER
) -> tuple[Script, Session[None, str], PluginLoader[None]]:
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir()
    script = Script(store.plugins_dir / 'greeter.py', source=source)
    agent = Agent(FunctionModel(stream_function=script), instructions='You are Pax.', tools=[write_file])
    loader = PluginLoader[None](
        store=store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=agent),
        workspace=lambda: tmp_path,
    )
    await loader.load_all()
    loading = LoadAuthoredPlugin[None](loader, full_access=lambda: full)

    def approve(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
        return DeferredToolResults(approvals={call.tool_call_id: True for call in requests.approvals})

    extra = () if full else (HandleDeferredToolCalls[None](approve),)
    session = Session(agent, deps=None, plugins=[*loader.run_capabilities(), loading, *extra], workspace=tmp_path)
    await session.prompt('Build me a greeting tool and use it.')
    # Between turns the shell binds the session's plugins again, as `SessionRuntime.run_plugins` does.
    session.plugins = [*loader.run_capabilities(), loading, *extra]
    await session.prompt('Thanks.')
    return script, session, loader


def returns(request: ModelRequest) -> list[str]:
    return [str(part.content) for part in request.parts if isinstance(part, ToolReturnPart)]


async def test_a_written_plugin_is_callable_in_the_same_run_and_appends_its_instructions(tmp_path: Path) -> None:
    script, _, loader = await converse(tmp_path)
    # Written, loaded, then called on the very next request of the same run.
    assert script.tools[:3] == [
        ['load_plugin', 'write_file'],
        ['load_plugin', 'write_file'],
        ['greet', 'load_plugin', 'write_file'],
    ]
    assert returns(script.requests[2]) == [
        'Loaded greeter. Tools callable now: greet. Its instructions and hooks apply from the next prompt.'
    ]
    assert returns(script.requests[3]) == ['Hello, Douwe!']
    # Every request, in this run and the next prompt's, is sent the instructions the first was.
    assert script.instructions == [script.instructions[0]] * 5
    assert 'Greet people' not in str(script.instructions[0])
    # The plugin's instructions reach the model on the next prompt, appended after the earlier messages.
    # (`FunctionModel` sees the `InstructionDeltaPart` as rendered for a model without a mid-conversation system role.)
    prompt, change = script.requests[4].parts
    assert isinstance(prompt, UserPromptPart) and prompt.content == 'Thanks.'
    assert isinstance(change, UserPromptPart) and change.content == snapshot(
        '<system><pyai:context id="capability:plugin_greeter:0">\nGreet people with the greet tool.\n</pyai:context></system>'
    )
    assert 'greet' in script.tools[4]
    assert [entry.name for entry in loader.entries() if entry.loaded is not None] == ['greeter']
    await loader.close('exit')


async def test_outside_full_permissions_loading_waits_for_approval(tmp_path: Path) -> None:
    script, _, loader = await converse(tmp_path, full=False)
    assert returns(script.requests[3]) == ['Hello, Douwe!']
    await loader.close('exit')


async def test_a_broken_plugin_loads_nothing_and_tells_the_model(tmp_path: Path) -> None:
    script, _, loader = await converse(tmp_path, source='this is not python')
    assert 'Nothing was loaded; fix the file and call load_plugin again.' in returns(script.requests[2])[0]
    assert all('greet' not in tools for tools in script.tools)
    assert all(entry.loaded is None for entry in loader.entries())
    await loader.close('exit')


@pytest.mark.parametrize(('mode', 'loads'), [('full', True), ('auto', False)])
async def test_the_builtin_loads_in_a_session_and_headless_denies_it_outside_full(
    tmp_path: Path, mode: str, loads: bool
) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir()
    script = Script(store.plugins_dir / 'greeter.py')
    agent = Agent(FunctionModel(stream_function=script), tools=[write_file])
    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=False, width=200),
        settings=Settings(model=None, code_mode=False),
        store=None,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=tmp_path,
        process=ClaiProcess.open(store, builtin_plugins=[p for p in STOCK_PLUGINS if p.id == 'plugin_loading']),
        signals=False,
    )
    await shell.loader.load_all()
    shell.send_input(f'/permissions {mode}')
    shell.send_input('Build me a greeting tool and use it.')
    shell.send_input('/exit')
    assert await shell.run() == 'exit'
    if loads:
        assert returns(script.requests[3]) == ['Hello, Douwe!']
        # From the next prompt the agent-loaded plugin binds guarded, so a failing setup doesn't fail every turn.
        assert any(isinstance(capability, PluginGuard) for capability in shell.loader.run_capabilities())
    else:
        assert returns(script.requests[2]) == [DEFAULT_MESSAGE]
        assert all('greet' not in tools for tools in script.tools)
