"""Optional IPython kernel backend for pax code mode (`run.code_mode_backend = 'ipython'`)."""

from __future__ import annotations

import importlib.util
import io
import os
import sys
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest
from pydantic import TypeAdapter
from rich.console import Console

from pydantic_ai import Agent, AgentRunResultEvent, RunContext, Tool
from pydantic_ai.capabilities import AbstractCapability, LocalWorkspace
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import LocalWorkspaceBackend, WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness.coder import Coder
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config import Settings, resolve_settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import TurnStart
from pydantic_ai_pax.runtime.sandbox_calls import SandboxCallFinishedEvent, SandboxCallStartedEvent
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.speculation import Speculation
from pydantic_ai_pax.ui.menus.set_menu import SettingsSource
from tests.conftest import try_import

with try_import() as ipython_imports_successful:
    from pydantic_ai_pax.runtime.ipython_mode import SessionIPythonKernel, ipython_capabilities

requires_ipython = pytest.mark.skipif(
    not (ipython_imports_successful() and importlib.util.find_spec('ipykernel') is not None),
    reason='jupyter-client or ipykernel not installed',
)


@pytest.fixture(scope='module', autouse=True)
def ipython_dir(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Isolate IPython history SQLite files from other workers and the user's home directory."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv('IPYTHONDIR', str(tmp_path_factory.mktemp('ipython')))
        yield


def _assert_process_gone(pid: int) -> None:
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


class _SandboxBackend(LocalWorkspaceBackend):
    """A workspace backend that reports a non-local sandbox provider."""

    @property
    def ref(self) -> WorkspaceRef:
        return WorkspaceRef(provider='e2b', id='sandbox-1')


class _SandboxWorkspacePlugin(AbstractCapability[object]):
    """A capability that supplies a non-local sandbox workspace."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def get_workspace(self, ctx: RunContext[object], *, ref: WorkspaceRef | None) -> WorkspaceBackend:
        return _SandboxBackend(self.root)


class _ScriptedRunner:
    """Scripts `run_code` calls per prompt and records returns, instructions, and visible tool names."""

    def __init__(self, calls_by_prompt: dict[str, list[str]]) -> None:
        self.calls_by_prompt = calls_by_prompt
        self.results: list[object] = []
        self.instructions: list[str] = []
        self.tool_names: list[list[str]] = []
        self.run_code_descriptions: list[str] = []
        self._active_prompt: str | None = None
        self._step = 0

    def respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        request = messages[-1]
        assert isinstance(request, ModelRequest)
        part = request.parts[-1]
        if isinstance(part, UserPromptPart):
            assert isinstance(part.content, str)
            self._active_prompt = part.content
            self._step = 0
            self.instructions.append(info.instructions or '')
            self.tool_names.append(sorted(tool.name for tool in info.function_tools))
            for tool in info.function_tools:
                if tool.name == 'run_code' and tool.description is not None:
                    self.run_code_descriptions.append(tool.description)
        elif isinstance(part, ToolReturnPart):
            self.results.append(part.content)
        assert self._active_prompt is not None
        codes = self.calls_by_prompt[self._active_prompt]
        if self._step < len(codes):
            code = codes[self._step]
            self._step += 1
            return ModelResponse(parts=[ToolCallPart('run_code', {'code': code})])
        return ModelResponse(parts=[TextPart('done')])

    async def stream(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        [part] = self.respond(messages, info).parts
        if isinstance(part, TextPart):
            yield part.content
        else:
            assert isinstance(part, ToolCallPart)
            yield {0: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str())}

    def model(self) -> FunctionModel:
        return FunctionModel(self.respond, stream_function=self.stream)


def _make_shell(
    workspace: Path,
    agent: Agent[None, str],
    *,
    code_mode: bool = True,
    backend: str = 'ipython',
    plugins: tuple[AbstractCapability[None], ...] = (),
) -> SessionRuntime[None, str]:
    settings = resolve_settings(
        {'model': None, 'run.code_mode': code_mode, 'run.code_mode_backend': backend},
    )
    return create_shell(
        agent,
        deps=None,
        plugins=plugins,
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=settings,
        store=SettingsStore(workspace / 'config.db'),
        project=ProjectSettings(),
        builtin_plugins=[],
        headless=True,
        workspace=workspace,
    )


class TestCodeModeBackendSetting:
    def test_default_backend_is_monty_and_settable(self, tmp_path: Path) -> None:
        assert Settings().code_mode_backend == 'monty'
        store = SettingsStore(tmp_path / 'config.db')
        context = CommandContext(settings=store.load(), store=store, apply_setting=lambda key, settings: None)
        assert context.set_setting(['run.code_mode_backend', 'ipython']) == 'Saved run.code_mode_backend. Applied.'
        assert context.settings.code_mode_backend == 'ipython'
        assert store.load().code_mode_backend == 'ipython'

        row = next(row for row in SettingsSource(context).rows() if row.key == 'run.code_mode_backend')
        assert row.choices == ('monty', 'ipython')
        assert row.default == 'monty'

    def test_invalid_backend_is_rejected(self, tmp_path: Path) -> None:
        store = SettingsStore(tmp_path / 'config.db')
        context = CommandContext(settings=store.load(), store=store, apply_setting=lambda key, settings: None)
        with pytest.raises(ValueError, match=r'monty.*ipython|ipython.*monty'):
            context.set_setting(['run.code_mode_backend', 'invalid'])

    def test_default_monty_path_unchanged(self, tmp_path: Path) -> None:
        store = SettingsStore(tmp_path / 'config.db')
        store.set('run.code_mode', True)
        context = CommandContext(settings=store.load(), store=store, apply_setting=lambda key, settings: None)
        bound = Speculation(context=context, console=Console(file=io.StringIO())).capabilities([])
        assert [type(cap).__name__ for cap in bound] == [
            'WorkspaceCodeMode',
            'EagerTiming',
            'SpeculativeExecution',
            'ShowSandboxCalls',
        ]

    def test_code_mode_off_binds_nothing_even_with_ipython_backend(self, tmp_path: Path) -> None:
        store = SettingsStore(tmp_path / 'config.db')
        store.set('run.code_mode', False)
        store.set('run.code_mode_backend', 'ipython')
        context = CommandContext(settings=store.load(), store=store, apply_setting=lambda key, settings: None)
        assert Speculation(context=context, console=Console(file=io.StringIO())).capabilities([]) == []

    def test_speculation_row_hidden_under_ipython_backend(self, tmp_path: Path) -> None:
        store = SettingsStore(tmp_path / 'config.db')
        store.set('run.speculative_code_mode', True)
        store.set('run.code_mode_backend', 'ipython')
        context = CommandContext(settings=store.load(), store=store, apply_setting=lambda key, settings: None)
        switch = Speculation(context=context, console=Console(file=io.StringIO()))
        assert switch.row() == ''

    def test_missing_ipython_extra_warns_with_install_hint_and_runs_natively(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = SettingsStore(tmp_path / 'config.db')
        store.set('run.code_mode', True)
        store.set('run.code_mode_backend', 'ipython')
        output = io.StringIO()
        context = CommandContext(settings=store.load(), store=store, apply_setting=lambda key, settings: None)
        switch = Speculation(context=context, console=Console(file=output, width=200))
        monkeypatch.setitem(sys.modules, 'pydantic_ai_pax.runtime.ipython_mode', None)
        assert switch.capabilities([]) == []
        rendered = output.getvalue()
        assert 'IPython' in rendered
        assert 'pydantic-ai-pax[ipython]' in rendered

    async def test_monty_command_refuses_ipython_backend(self, tmp_path: Path) -> None:
        script = _ScriptedRunner({})
        shell = _make_shell(tmp_path, Agent(script.model()), code_mode=True, backend='ipython')
        try:
            with pytest.raises(ValueError, match='IPython backend'):
                await shell.commands.execute_async('/monty x = 1')
        finally:
            await shell.close('exit')


@requires_ipython
class TestIPythonCodeModeBehavior:
    @pytest.mark.subprocess(
        reason='starts a real IPython kernel process to verify pax session persistence and shutdown'
    )
    async def test_session_keeps_kernel_state_across_calls_and_turns_and_shuts_down(self, tmp_path: Path) -> None:
        script = _ScriptedRunner(
            {
                'turn-1': ['import os\nx = 41\nos.getpid()', 'x + 1'],
                'turn-2': ['import os\n(x + 1, os.getpid(), os.getcwd())'],
            }
        )
        shell = _make_shell(tmp_path, Agent(script.model()), code_mode=True, backend='ipython')
        try:
            await shell.run_turn(TurnStart(text='turn-1'), headless=True)
            await shell.run_turn(TurnStart(text='turn-2'), headless=True)
            assert len(script.results) == 3
            pid = script.results[0]
            assert isinstance(pid, int)
            assert script.results[1] == 42
            assert script.results[2] == [42, pid, str(tmp_path.resolve())]
            assert 'without `await`' in script.instructions[0]
            assert 'not a sandbox' in script.instructions[0]
            assert 'persists across `run_code` calls and prompts' in script.instructions[0]
        finally:
            await shell.close('exit')
        _assert_process_gone(pid)

    @pytest.mark.subprocess(reason='starts a real IPython kernel process to verify /new shuts down the previous kernel')
    async def test_new_conversation_shuts_down_previous_kernel(self, tmp_path: Path) -> None:
        script = _ScriptedRunner(
            {
                'first': ['import os\nmarker = 99\nos.getpid()'],
                'second': ['import os\n("marker" in globals(), os.getpid())'],
            }
        )
        shell = _make_shell(tmp_path, Agent(script.model()), code_mode=True, backend='ipython')
        try:
            await shell.run_turn(TurnStart(text='first'), headless=True)
            first_pid = script.results[0]
            assert isinstance(first_pid, int)

            await shell.commands.execute_async('/new')
            _assert_process_gone(first_pid)

            await shell.run_turn(TurnStart(text='second'), headless=True)
            marker_present, second_pid = TypeAdapter(tuple[bool, int]).validate_python(script.results[1])
            assert marker_present is False
            assert second_pid != first_pid
        finally:
            await shell.close('exit')
        _assert_process_gone(second_pid)

    @pytest.mark.subprocess(reason='starts a real IPython kernel process to verify tool folding and nested call events')
    async def test_fold_rules_sync_tools_and_sandbox_call_display(self, tmp_path: Path) -> None:
        (tmp_path / 'note.txt').write_text('hello from ipython\n')

        def run_workflow(script: str) -> str:
            """A code-running tool that must stay native."""
            return script  # pragma: no cover

        script = _ScriptedRunner(
            {
                'read': [
                    'content = read_file(path="note.txt")\n'
                    'out = shell(command="echo folded-shell")\n'
                    '(content.strip(), out.strip())'
                ]
            }
        )
        coder = Coder[None](repo_context=False, sub_agents=False)
        shell = _make_shell(
            tmp_path,
            Agent(script.model(), tools=[Tool(run_workflow, metadata={'code_arg_name': 'script'})]),
            code_mode=True,
            backend='ipython',
            plugins=(coder,),
        )
        events: list[SandboxCallStartedEvent | SandboxCallFinishedEvent] = []
        try:
            shell.session.plugins = shell.run_plugins()
            async with shell.agent:
                caps = [*shell.session.plugins, LocalWorkspace(tmp_path)]
                async with shell.agent.run_stream_events(
                    'read',
                    conversation_id=shell.session.summary.id,
                    capabilities=caps,
                ) as stream:
                    async for event in stream:
                        if isinstance(event, AgentRunResultEvent):
                            continue
                        if isinstance(event, SandboxCallStartedEvent | SandboxCallFinishedEvent):
                            events.append(event)
        finally:
            await shell.close('exit')

        assert script.tool_names == [['edit_file', 'run_code', 'run_workflow', 'write_file']]
        assert 'def shell(' in script.run_code_descriptions[0]
        assert 'def read_file(' in script.run_code_descriptions[0]
        assert len(script.results) == 1
        content_out, shell_out = TypeAdapter(tuple[str, str]).validate_python(script.results[0])
        assert 'hello from ipython' in content_out
        assert 'folded-shell' in shell_out
        started_names = [e.call.tool_name for e in events if isinstance(e, SandboxCallStartedEvent)]
        finished_names = [e.result.tool_name for e in events if isinstance(e, SandboxCallFinishedEvent)]
        assert started_names == ['read_file', 'shell']
        assert finished_names == ['read_file', 'shell']

    async def test_remote_sandbox_workspace_refuses_ipython_backend(self, tmp_path: Path) -> None:
        script = _ScriptedRunner({'go': ['1 + 1']})
        shell = _make_shell(
            tmp_path,
            Agent(script.model()),
            code_mode=True,
            backend='ipython',
            plugins=(_SandboxWorkspacePlugin(tmp_path),),
        )
        try:
            ended = await shell.run_turn(TurnStart(text='go'), headless=True)
            assert ended.outcome == 'failed'
            assert isinstance(ended.error, UserError)
            assert 'local workspace' in str(ended.error)
            assert 'run.code_mode_backend monty' in str(ended.error)
        finally:
            await shell.close('exit')

    async def test_session_kernel_scoping_and_standalone_unconfigured_workspace(self, tmp_path: Path) -> None:
        active = 'conv-1'
        session_kernel = SessionIPythonKernel(session_id=lambda: active)
        own = RunContext[object](deps=None, model=TestModel(), usage=RunUsage(), conversation_id='conv-1')
        other = RunContext[object](deps=None, model=TestModel(), usage=RunUsage(), conversation_id='sub-agent')

        assert session_kernel.keeps(own) is True
        assert session_kernel.keeps(other) is False
        assert await session_kernel.kernel_for(other, cwd=str(tmp_path)) is None

        first = await session_kernel.kernel_for(own, cwd=str(tmp_path))
        assert first is not None
        assert await session_kernel.kernel_for(own, cwd=str(tmp_path)) is first
        # Changing workspace cwd or conversation replaces the unstarted kernel cleanly.
        moved = await session_kernel.kernel_for(own, cwd=str(tmp_path / 'other'))
        assert moved is not None and moved is not first
        await session_kernel.close()
        await session_kernel.close()  # Idempotent when no kernel is open.

        # Standalone `ipython_capabilities()` without a workspace uses per-run guidance and starts no kernel unless called.
        script = _ScriptedRunner({'no-code': []})
        agent: Agent[None, str] = Agent(script.model(), capabilities=ipython_capabilities())
        await agent.run('no-code')
        assert 'within this run' in script.instructions[0]
        assert script.tool_names == [['run_code']]
