"""Optional IPython kernel backend for pax code mode (`run.code_mode_backend = 'ipython'`)."""

from __future__ import annotations

import importlib.util
import io
import os
import sys
from collections.abc import AsyncIterator, Iterator, Sequence
from pathlib import Path

import pytest
from pydantic import TypeAdapter
from rich.console import Console

from pydantic_ai import Agent, AgentRunResultEvent, RunContext, Tool
from pydantic_ai.capabilities import AbstractCapability, DynamicCapability, Hooks, LocalWorkspace, PrefixTools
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
from pydantic_ai.workspaces import (
    LocalWorkspaceBackend,
    ReadOnlyWorkspace,
    UnavailableWorkspace,
    Workspace,
    WorkspaceBackend,
    WorkspaceRef,
)
from pydantic_ai_harness.bubblewrap_sandbox import BubblewrapWorkspace
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.guardrails import ToolGuardrail
from pydantic_ai_harness.permissions import PermissionRule, Permissions
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config import PluginSettings, Settings, resolve_settings
from pydantic_ai_pax.config.builtins import STOCK_PLUGINS
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import TurnStart
from pydantic_ai_pax.runtime.eager_timing import EagerTiming
from pydantic_ai_pax.runtime.sandbox_calls import SandboxCallFinishedEvent, SandboxCallStartedEvent
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.speculation import Speculation
from pydantic_ai_pax.runtime.speculative_mode import (
    ShowSandboxCalls,
    SpeculativeExecution,
    WorkspaceCodeMode,
    sandboxed_tool,
)
from pydantic_ai_pax.ui.menus.set_menu import SettingsSource
from tests.conftest import try_import

with try_import() as ipython_imports_successful:
    from pydantic_ai_harness.ipython_code_mode import IPythonCodeMode, IPythonKernel
    from pydantic_ai_pax.runtime.ipython_mode import (
        IPythonExecution,
        SessionIPythonKernel,
        WorkspaceIPythonCodeMode,
        ipython_capabilities,
    )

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


@pytest.fixture(scope='module')
async def shared_kernel() -> AsyncIterator[IPythonKernel]:
    """One IPython kernel shared by tests that do not check kernel process lifecycle."""
    async with IPythonKernel() as kernel:
        yield kernel


@pytest.fixture
async def use_shared_kernel(
    shared_kernel: IPythonKernel, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[IPythonKernel]:
    """Route `ipython_mode.IPythonKernel(...)` to the module-scoped kernel and reset its namespace per test."""

    async def reset_namespace() -> None:
        agent = Agent(
            _ScriptedRunner({'reset': ['%reset -f']}).model(),
            capabilities=[IPythonCodeMode(kernel=shared_kernel)],
        )
        await agent.run('reset')

    def reuse_kernel(**_kwargs: object) -> IPythonKernel:
        return shared_kernel

    monkeypatch.setattr(shared_kernel, 'shutdown', reset_namespace)
    monkeypatch.setattr('pydantic_ai_pax.runtime.ipython_mode.IPythonKernel', reuse_kernel)
    await reset_namespace()
    yield shared_kernel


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


class _BubblewrapWorkspacePlugin(AbstractCapability[object]):
    """A capability that wraps a local workspace in `BubblewrapWorkspace`."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def get_workspace(self, ctx: RunContext[object], *, ref: WorkspaceRef | None) -> Workspace:
        return BubblewrapWorkspace(Workspace(LocalWorkspaceBackend(self.root)))


class _ReadOnlyBubblewrapPlugin(AbstractCapability[object]):
    """A capability that wraps a read-only local workspace in `BubblewrapWorkspace`."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def get_workspace(self, ctx: RunContext[object], *, ref: WorkspaceRef | None) -> Workspace:
        return BubblewrapWorkspace(ReadOnlyWorkspace(Workspace(LocalWorkspaceBackend(self.root))))


class _UnavailableWorkspacePlugin(AbstractCapability[object]):
    """A capability that refuses workspace access with a reason."""

    def get_workspace(self, ctx: RunContext[object], *, ref: WorkspaceRef | None) -> WorkspaceBackend:
        return UnavailableWorkspace('No workspace for this run.')


def _guidance(messages: list[ModelMessage], info: AgentInfo) -> str:
    """The instructions, followed by the changes to them appended to the history, as the model sees them."""
    appended = [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str) and part.content.startswith('<system>')
    ]
    return '\n'.join([info.instructions or '', *appended])


class _ScriptedRunner:
    """Scripts tool calls per prompt and records returns, instructions with their appended changes, and visible tool names."""

    def __init__(self, calls_by_prompt: dict[str, list[str | tuple[str, dict[str, object]]]]) -> None:
        self.calls_by_prompt = calls_by_prompt
        self.results: list[object] = []
        self.instructions: list[str] = []
        self.step_instructions_by_prompt: dict[str, list[str]] = {}
        self.tool_names: list[list[str]] = []
        self.run_code_descriptions: list[str] = []
        self._active_prompt: str | None = None
        self._step = 0

    def respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        request = messages[-1]
        assert isinstance(request, ModelRequest)
        part = next(part for part in request.parts if isinstance(part, UserPromptPart | ToolReturnPart))
        guidance = _guidance(messages, info)
        if isinstance(part, UserPromptPart):
            assert isinstance(part.content, str)
            self._active_prompt = part.content
            self._step = 0
            self.instructions.append(guidance)
            self.tool_names.append(sorted(tool.name for tool in info.function_tools))
            for tool in info.function_tools:
                if tool.name == 'run_code' and tool.description is not None:
                    self.run_code_descriptions.append(tool.description)
        else:
            self.results.append(part.content)
        assert self._active_prompt is not None
        self.step_instructions_by_prompt.setdefault(self._active_prompt, []).append(guidance)
        calls = self.calls_by_prompt[self._active_prompt]
        if self._step < len(calls):
            item = calls[self._step]
            self._step += 1
            if isinstance(item, str):
                return ModelResponse(parts=[ToolCallPart('run_code', {'code': item})])
            tool_name, args = item
            return ModelResponse(parts=[ToolCallPart(tool_name, args)])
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
    permissions: str = 'full',
    plugins: tuple[AbstractCapability[None], ...] = (),
    builtin_plugins: Sequence[PluginSettings] = (),
) -> SessionRuntime[None, str]:
    settings = resolve_settings(
        {
            'model': None,
            'run.code_mode': code_mode,
            'run.code_mode_backend': backend,
            'run.permissions': permissions,
        },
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
        builtin_plugins=builtin_plugins,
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

        code_mode_row = next(row for row in SettingsSource(context).rows() if row.key == 'run.code_mode')
        assert 'sandboxed run_code' not in code_mode_row.description
        assert 'run.code_mode_backend' in code_mode_row.description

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
        assert len(bound) == 4
        assert isinstance(bound[0], WorkspaceCodeMode)
        assert isinstance(bound[1], EagerTiming)
        assert isinstance(bound[2], SpeculativeExecution)
        assert isinstance(bound[3], ShowSandboxCalls)

    @pytest.mark.parametrize('speculative', [False, True])
    def test_code_mode_off_binds_nothing_even_with_ipython_backend(self, tmp_path: Path, speculative: bool) -> None:
        store = SettingsStore(tmp_path / 'config.db')
        store.set('run.code_mode', False)
        store.set('run.speculative_code_mode', speculative)
        store.set('run.code_mode_backend', 'ipython')
        context = CommandContext(settings=store.load(), store=store, apply_setting=lambda key, settings: None)
        assert Speculation(context=context, console=Console(file=io.StringIO())).capabilities([]) == []

    def test_speculation_row_hidden_and_toggle_warns_under_ipython_backend(self, tmp_path: Path) -> None:
        store = SettingsStore(tmp_path / 'config.db')
        store.set('run.code_mode_backend', 'ipython')
        context = CommandContext(settings=store.load(), store=store, apply_setting=lambda key, settings: None)
        switch = Speculation(context=context, console=Console(file=io.StringIO()))
        notice = switch.toggle()
        assert 'only applies to the Monty backend' in notice
        assert 'ipython' in notice
        assert switch.enabled is True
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
        assert 'IPython code mode is unavailable:' in rendered
        assert 'ipython_mode' in rendered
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
    async def test_session_keeps_kernel_state_across_calls_and_turns(
        self, tmp_path: Path, use_shared_kernel: IPythonKernel
    ) -> None:
        script = _ScriptedRunner(
            {
                'turn-1': ['x = 41', 'x + 1'],
                'turn-2': ['x + 1'],
            }
        )
        shell = _make_shell(tmp_path, Agent(script.model()), code_mode=True, backend='ipython', permissions='full')
        try:
            await shell.run_turn(TurnStart(text='turn-1'), headless=True)
            await shell.run_turn(TurnStart(text='turn-2'), headless=True)
            assert script.results == [{}, 42, 42]
            assert 'without `await`' in script.instructions[0]
            assert 'not a sandbox' in script.instructions[0]
            assert 'persists across `run_code` calls and prompts' in script.instructions[0]
        finally:
            await shell.close('exit')

    async def test_resumed_session_with_prior_run_code_warns_model_kernel_was_restarted(
        self, tmp_path: Path, use_shared_kernel: IPythonKernel
    ) -> None:
        first_script = _ScriptedRunner({'turn-1': ['x = 41', 'x + 1']})
        first_shell = _make_shell(
            tmp_path, Agent(first_script.model()), code_mode=True, backend='ipython', permissions='full'
        )
        try:
            await first_shell.run_turn(TurnStart(text='turn-1'), headless=True)
            conversation_id = first_shell.session.summary.id
            assert first_script.results == [{}, 42]
            assert 'The kernel was restarted' not in first_script.instructions[0]
        finally:
            await first_shell.close('exit')

        resumed_script = _ScriptedRunner({'turn-2': ['y = 10\n("x" in globals(), y)'], 'turn-3': ['y + 1']})
        resumed_shell = _make_shell(
            tmp_path, Agent(resumed_script.model()), code_mode=True, backend='ipython', permissions='full'
        )
        try:
            await resumed_shell.sessions.start(resume=conversation_id)
            await resumed_shell.run_turn(TurnStart(text='turn-2'), headless=True)
            await resumed_shell.run_turn(TurnStart(text='turn-3'), headless=True)
            assert resumed_script.results == [[False, 10], 11]
            notice = (
                'The kernel was restarted; names defined by earlier `run_code` calls in this conversation '
                'are gone, so re-run what you need.'
            )
            assert notice in resumed_script.instructions[0]
            assert notice in resumed_script.instructions[1]
            assert resumed_script.instructions[0] == resumed_script.instructions[1]
        finally:
            await resumed_shell.close('exit')

    async def test_fork_after_run_code_warns_model_kernel_was_restarted(
        self, tmp_path: Path, use_shared_kernel: IPythonKernel
    ) -> None:
        notice = (
            'The kernel was restarted; names defined by earlier `run_code` calls in this conversation '
            'are gone, so re-run what you need.'
        )
        script = _ScriptedRunner(
            {
                'parent': ['x = 41'],
                'child': ['y = 10', 'y + 1'],
                'fork-1': ['a = 1', 'a + 1'],
                'fork-2': ['b = 2'],
            }
        )
        shell = _make_shell(tmp_path, Agent(script.model()), code_mode=True, backend='ipython', permissions='full')
        try:
            await shell.run_turn(TurnStart(text='parent'), headless=True)
            assert all(notice not in inst for inst in script.step_instructions_by_prompt['parent'])

            await shell.commands.execute_async('/fork child')
            await shell.forks.records[0].task
            assert shell.forks.records[0].status == 'done'
            child_steps = script.step_instructions_by_prompt['child']
            assert len(child_steps) == 3
            assert all('within this run' in inst and notice in inst for inst in child_steps)
            assert len(set(child_steps)) == 1

            # A fork with no prior `run_code` stays un-warned across steps in turn 1, then warns on turn 2.
            fresh_fork = await shell.fork_session(None, [])
            await fresh_fork.prompt('fork-1')
            fork1_steps = script.step_instructions_by_prompt['fork-1']
            assert len(fork1_steps) == 3
            assert all('within this run' in inst and notice not in inst for inst in fork1_steps)
            assert len(set(fork1_steps)) == 1

            await fresh_fork.prompt('fork-2')
            fork2_steps = script.step_instructions_by_prompt['fork-2']
            assert len(fork2_steps) == 2
            assert all('within this run' in inst and notice in inst for inst in fork2_steps)
            assert len(set(fork2_steps)) == 1
        finally:
            await shell.close('exit')

    @pytest.mark.moves_cache_prefix(reason='compacting history rewrites earlier messages while the kernel stays live')
    async def test_compacting_history_while_kernel_is_live_does_not_claim_restart(
        self, tmp_path: Path, use_shared_kernel: IPythonKernel
    ) -> None:
        # Seed prior conversation turns with no `run_code` calls before the kernel runs its first cell.
        prior_messages: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart('earlier 1')]),
            ModelResponse(parts=[TextPart('reply 1')]),
            ModelRequest(parts=[UserPromptPart('earlier 2')]),
            ModelResponse(parts=[TextPart('reply 2')]),
        ]
        script = _ScriptedRunner({'define': ['x = 41'], 'read': ['x + 1']})
        shell = _make_shell(tmp_path, Agent(script.model()), code_mode=True, backend='ipython', permissions='full')
        try:
            await shell.session.commit_messages(prior_messages)
            await shell.run_turn(TurnStart(text='define'), headless=True)
            assert script.results == [{}]
            assert 'The kernel was restarted' not in script.instructions[0]

            # Compact away the earlier non-`run_code` turns so the live kernel's `run_code` turn shifts to index 0.
            await shell.session.commit_messages(
                [
                    ModelRequest(parts=[UserPromptPart('summary of earlier turns')]),
                    *shell.session.messages[len(prior_messages) :],
                ]
            )
            await shell.run_turn(TurnStart(text='read'), headless=True)
            assert script.results == [{}, 42]
            assert 'The kernel was restarted' not in script.instructions[1]
            assert script.instructions[0] == script.instructions[1]
        finally:
            await shell.close('exit')

    async def test_fold_rules_sync_tools_and_sandbox_call_display(
        self, tmp_path: Path, use_shared_kernel: IPythonKernel
    ) -> None:
        (tmp_path / 'note.txt').write_text('hello from ipython\n')

        def run_workflow(script: str) -> str:
            """A code-running tool that must stay native."""
            return script  # pragma: no cover

        script = _ScriptedRunner(
            {
                'read': [
                    'content = read_file(path="note.txt")\n'
                    'out = shell(command="echo folded-shell")\n'
                    '(content.strip(), out.strip())',
                    ('write_file', {'path': 'written.txt', 'content': 'native write'}),
                ]
            }
        )
        coder = Coder[None](repo_context=False, sub_agents=False)
        shell = _make_shell(
            tmp_path,
            Agent(script.model(), tools=[Tool(run_workflow, metadata={'code_arg_name': 'script'})]),
            code_mode=True,
            backend='ipython',
            permissions='full',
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
        assert len(script.results) == 2
        content_out, shell_out = TypeAdapter(tuple[str, str]).validate_python(script.results[0])
        assert 'hello from ipython' in content_out
        assert 'folded-shell' in shell_out
        assert (tmp_path / 'written.txt').read_text() == 'native write'
        started_names = [e.call.tool_name for e in events if isinstance(e, SandboxCallStartedEvent)]
        finished_names = [e.result.tool_name for e in events if isinstance(e, SandboxCallFinishedEvent)]
        assert started_names == ['read_file', 'shell']
        assert finished_names == ['read_file', 'shell']

    @pytest.mark.parametrize('permissions', ['auto', 'read-only'])
    async def test_non_full_permissions_refuse_ipython_backend(self, tmp_path: Path, permissions: str) -> None:
        script = _ScriptedRunner({'go': ['1 + 1']})
        shell = _make_shell(
            tmp_path,
            Agent(script.model()),
            code_mode=True,
            backend='ipython',
            permissions=permissions,
        )
        try:
            ended = await shell.run_turn(TurnStart(text='go'), headless=True)
            assert ended.outcome == 'failed'
            assert isinstance(ended.error, UserError)
            assert '/permissions full' in str(ended.error)
            assert permissions in str(ended.error)
        finally:
            await shell.close('exit')

    async def test_plugin_permissions_refuse_ipython_backend_even_under_full_setting(self, tmp_path: Path) -> None:
        script = _ScriptedRunner({'go': ['1 + 1']})
        shell = _make_shell(
            tmp_path,
            Agent(script.model()),
            code_mode=True,
            backend='ipython',
            permissions='full',
            plugins=(Permissions[None]('read-only'),),
        )
        try:
            ended = await shell.run_turn(TurnStart(text='go'), headless=True)
            assert ended.outcome == 'failed'
            assert isinstance(ended.error, UserError)
            assert '/permissions full' in str(ended.error)
            assert 'read-only' in str(ended.error)
        finally:
            await shell.close('exit')

    async def test_managed_rules_refuse_ipython_backend_under_full_permissions(self, tmp_path: Path) -> None:
        """A cell runs on the host unchecked, so it could get past a managed deny: the backend is refused."""
        script = _ScriptedRunner({'go': ['1 + 1']})
        shell = _make_shell(
            tmp_path,
            Agent(script.model()),
            code_mode=True,
            backend='ipython',
            permissions='full',
            plugins=(Permissions[None]('full', managed_rules=[PermissionRule('deny', command='rm')]),),
        )
        try:
            ended = await shell.run_turn(TurnStart(text='go'), headless=True)
            assert ended.outcome == 'failed'
            assert isinstance(ended.error, UserError)
            assert 'managed permission rules' in str(ended.error)
        finally:
            await shell.close('exit')

    async def test_a_managed_layer_added_to_the_run_refuses_ipython(self) -> None:
        """Like the layer a `SubAgents` delegate inherits for its run, one the granted capabilities didn't list."""
        agent = Agent(
            _ScriptedRunner({'go': ['1 + 1']}).model(),
            deps_type=type(None),
            capabilities=ipython_capabilities([Permissions[None]('full')]),
        )
        managed = Permissions[None]('full', managed_rules=[PermissionRule('deny', command='rm')])
        for layer in (managed, PrefixTools[None](wrapped=managed, prefix='x')):
            with pytest.raises(UserError, match='managed permission rules'):
                await agent.run('go', capabilities=[layer])
        with pytest.raises(UserError, match='current mode: `auto`'):
            await agent.run('go', capabilities=[Permissions[None]('full', max_mode='auto')])

    async def test_plan_mode_denies_ipython_cell_under_full_permissions(self, tmp_path: Path) -> None:
        script = _ScriptedRunner({'go': ['1 + 1']})
        shell = _make_shell(tmp_path, Agent(script.model()), code_mode=True, backend='ipython', permissions='full')
        try:
            await shell.commands.execute_async('/plan on')
            await shell.run_turn(TurnStart(text='go'), headless=True)
            assert len(script.results) == 1
            assert 'plan mode' in str(script.results[0]).lower()
            go_steps = script.step_instructions_by_prompt['go']
            assert len(go_steps) == 2
            assert all('The kernel was restarted' not in inst for inst in go_steps)
            assert go_steps[0] == go_steps[1]
        finally:
            await shell.close('exit')

    async def test_invalid_args_run_code_does_not_claim_restart(
        self, tmp_path: Path, use_shared_kernel: IPythonKernel
    ) -> None:
        script = _ScriptedRunner(
            {
                'turn-1': [('run_code', {'wrong': 1}), 'x = 41', 'x + 1'],
                'turn-2': ['x + 1'],
                'fork-bad': [('run_code', {'wrong': 1}), 'y = 7\ny'],
            }
        )
        shell = _make_shell(tmp_path, Agent(script.model()), code_mode=True, backend='ipython', permissions='full')
        try:
            await shell.run_turn(TurnStart(text='turn-1'), headless=True)
            await shell.run_turn(TurnStart(text='turn-2'), headless=True)
            assert script.results[1:] == [{}, 42, 42]
            turn1_steps = script.step_instructions_by_prompt['turn-1']
            turn2_steps = script.step_instructions_by_prompt['turn-2']
            assert len(turn1_steps) == 4
            assert all('The kernel was restarted' not in inst for inst in [*turn1_steps, *turn2_steps])
            assert len(set([*turn1_steps, *turn2_steps])) == 1

            # Per-run path (fresh fork) also ignores a validation-failed `run_code` call in the same run.
            fresh_fork = await shell.fork_session(None, [])
            await fresh_fork.prompt('fork-bad')
            assert script.results[-1] == 7
            fork_steps = script.step_instructions_by_prompt['fork-bad']
            assert len(fork_steps) == 3
            assert all('within this run' in inst and 'The kernel was restarted' not in inst for inst in fork_steps)
            assert len(set(fork_steps)) == 1
        finally:
            await shell.close('exit')

    async def test_mid_turn_permission_downgrade_blocks_next_run_code_call(
        self, tmp_path: Path, use_shared_kernel: IPythonKernel
    ) -> None:
        script = _ScriptedRunner({'go': ['x = 41\nx', 'x = 99\nx']})
        shell = _make_shell(tmp_path, Agent(script.model()), code_mode=True, backend='ipython', permissions='full')

        def downgrade_after_first(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            response = script.respond(messages, info)
            if len(script.results) == 1:
                shell.context.set_setting(['run.permissions', 'auto'])
            return response

        async def stream_downgrade(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[DeltaToolCalls | str]:
            [part] = downgrade_after_first(messages, info).parts
            assert isinstance(part, ToolCallPart)
            yield {0: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str())}

        shell.agent = Agent(FunctionModel(downgrade_after_first, stream_function=stream_downgrade))
        shell.session.agent = shell.agent
        try:
            ended = await shell.run_turn(TurnStart(text='go'), headless=True)
            assert script.results == [41]
            assert ended.outcome == 'failed'
            assert isinstance(ended.error, UserError)
            assert '/permissions full' in str(ended.error)
            assert 'auto' in str(ended.error)
        finally:
            await shell.close('exit')

    async def test_remote_sandbox_workspace_refuses_ipython_backend(self, tmp_path: Path) -> None:
        script = _ScriptedRunner({'go': ['1 + 1']})
        shell = _make_shell(
            tmp_path,
            Agent(script.model()),
            code_mode=True,
            backend='ipython',
            permissions='full',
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

    async def test_bubblewrapped_workspace_refuses_ipython_backend(self, tmp_path: Path) -> None:
        script = _ScriptedRunner({'go': ['1 + 1']})
        shell = _make_shell(
            tmp_path,
            Agent(script.model()),
            code_mode=True,
            backend='ipython',
            permissions='full',
            plugins=(_BubblewrapWorkspacePlugin(tmp_path),),
        )
        try:
            ended = await shell.run_turn(TurnStart(text='go'), headless=True)
            assert ended.outcome == 'failed'
            assert isinstance(ended.error, UserError)
            assert 'bubblewrap' in str(ended.error)
            assert 'run.code_mode_backend monty' in str(ended.error)
        finally:
            await shell.close('exit')

    async def test_read_only_workspace_refuses_ipython_backend(self, tmp_path: Path) -> None:
        script = _ScriptedRunner({'go': ['1 + 1']})
        shell = _make_shell(
            tmp_path,
            Agent(script.model()),
            code_mode=True,
            backend='ipython',
            permissions='full',
            plugins=(LocalWorkspace(tmp_path, read_only=True),),
        )
        try:
            ended = await shell.run_turn(TurnStart(text='go'), headless=True)
            assert ended.outcome == 'failed'
            assert isinstance(ended.error, UserError)
            assert 'read-only workspace' in str(ended.error)
            assert 'run.code_mode_backend monty' in str(ended.error)
        finally:
            await shell.close('exit')

    async def test_a_read_only_bubblewrapped_workspace_is_refused_as_read_only_first(self, tmp_path: Path) -> None:
        """Pax refuses a workspace for the same reason, in the same order, as the harness's own check (#19749)."""
        script = _ScriptedRunner({'go': ['1 + 1']})
        shell = _make_shell(
            tmp_path,
            Agent(script.model()),
            code_mode=True,
            backend='ipython',
            permissions='full',
            plugins=(_ReadOnlyBubblewrapPlugin(tmp_path),),
        )
        try:
            ended = await shell.run_turn(TurnStart(text='go'), headless=True)
            assert ended.outcome == 'failed'
            assert isinstance(ended.error, UserError)
            assert 'read-only workspace' in str(ended.error)
            assert 'bubblewrap' not in str(ended.error)
        finally:
            await shell.close('exit')

    async def test_a_workspace_the_harness_refuses_starts_no_kernel(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An explicit `UnavailableWorkspace` is refused before any kernel is created for the run (#19749)."""

        def no_kernel(**kwargs: object) -> IPythonKernel:  # pragma: no cover -- called only if the refusal regresses
            raise AssertionError('a kernel was created for a refused workspace')

        monkeypatch.setattr('pydantic_ai_pax.runtime.ipython_mode.IPythonKernel', no_kernel)
        script = _ScriptedRunner({'go': ['1 + 1']})
        shell = _make_shell(
            tmp_path,
            Agent(script.model()),
            code_mode=True,
            backend='ipython',
            permissions='full',
            plugins=(_UnavailableWorkspacePlugin(),),
        )
        try:
            ended = await shell.run_turn(TurnStart(text='go'), headless=True)
            assert ended.outcome == 'failed'
            assert isinstance(ended.error, UserError)
            assert 'No workspace for this run.' in str(ended.error)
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

        # Standalone `ipython_capabilities()` with no hidden/dynamic capabilities runs with per-run guidance
        # and excludes Monty-only capabilities (`EagerTiming` / `SpeculativeExecution`).
        standalone_bundle = ipython_capabilities([Permissions[None]('full')])
        assert len(standalone_bundle) == 3
        assert isinstance(standalone_bundle[0], WorkspaceIPythonCodeMode)
        assert isinstance(standalone_bundle[1], IPythonExecution)
        assert isinstance(standalone_bundle[2], ShowSandboxCalls)
        assert standalone_bundle[0] == WorkspaceIPythonCodeMode(
            tools=sandboxed_tool, permissions=(Permissions[None]('full'),)
        )
        assert standalone_bundle[0].refusal is None

        script = _ScriptedRunner({'no-code': []})
        agent = Agent(script.model(), deps_type=type(None), capabilities=standalone_bundle)
        await agent.run('no-code')
        assert 'within this run' in script.instructions[0]
        assert script.tool_names == [['run_code']]

    async def test_hidden_dynamic_and_guarded_capabilities_refuse_ipython_backend(self, tmp_path: Path) -> None:
        def dynamic_permissions(ctx: RunContext[None]) -> Permissions[None]:
            return Permissions[None]('read-only')  # pragma: no cover

        for granted in (
            None,
            [dynamic_permissions],
            [DynamicCapability(dynamic_permissions)],
        ):
            bundle = ipython_capabilities(granted)
            assert isinstance(bundle[0], WorkspaceIPythonCodeMode)
            assert bundle[0].refusal is not None
            agent = Agent(_ScriptedRunner({'go': ['1 + 1']}).model(), deps_type=type(None), capabilities=bundle)
            with pytest.raises(UserError, match='hidden or dynamic capabilities'):
                await agent.run('go')

        for guarded in (
            ToolGuardrail[None](tools=('shell',), hidden=('shell',)),
            Hooks[None](),
        ):
            shell = _make_shell(
                tmp_path,
                Agent(_ScriptedRunner({'go': ['1 + 1']}).model()),
                code_mode=True,
                backend='ipython',
                permissions='full',
                plugins=(guarded,),
            )
            try:
                ended = await shell.run_turn(TurnStart(text='go'), headless=True)
                assert ended.outcome == 'failed'
                assert isinstance(ended.error, UserError)
                assert 'guardrails, judges, or hooks' in str(ended.error)
                assert 'run.code_mode_backend monty' in str(ended.error)
            finally:
                await shell.close('exit')

        # A guardrail on an unrelated tool does not block IPython code mode.
        unrelated = ToolGuardrail[None](tools=('other_tool',), hidden=('other_tool',))
        script = _ScriptedRunner({'no-code': []})
        agent = Agent(
            script.model(),
            deps_type=type(None),
            capabilities=ipython_capabilities([unrelated]),
        )
        await agent.run('no-code')
        assert script.tool_names == [['run_code']]

    async def test_stock_plugins_allow_ipython_backend(self, tmp_path: Path) -> None:
        """Pax's default plugins hide no permissions or tool guards, so stock Pax can use the IPython backend.

        No model request is made: the refusal is decided from the capabilities before any, so no cassette applies.
        """
        shell = _make_shell(tmp_path, Agent(TestModel()), builtin_plugins=STOCK_PLUGINS)
        try:
            await shell.loader.load_all()
            refusals = [cap.refusal for cap in shell.run_plugins() if isinstance(cap, WorkspaceIPythonCodeMode)]
            assert refusals == [None]
        finally:
            await shell.close('exit')


@requires_ipython
@pytest.mark.subprocess(
    reason='launches dedicated ipykernel subprocesses to verify kernel process PID, workspace cwd, env, and shutdown'
)
class TestIPythonKernelLifecycle:
    async def test_session_kernel_process_cwd_persistence_and_shutdown(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv('OPENAI_API_KEY', 'sk-test-secret')
        monkeypatch.setenv('PAX_IPYTHON_ENV_KEEP', 'kept-value')
        script = _ScriptedRunner(
            {
                'first': [
                    'import os\nmarker = 99\n'
                    '(os.getpid(), os.getcwd(), os.environ.get("OPENAI_API_KEY"), os.environ.get("PAX_IPYTHON_ENV_KEEP"))'
                ],
                'first-followup': [
                    'import os\n(marker, os.getpid())',
                    (
                        'run_code',
                        {
                            'code': (
                                'import os\n'
                                '("marker" in globals(), os.getpid(), '
                                'os.environ.get("OPENAI_API_KEY"), os.environ.get("PAX_IPYTHON_ENV_KEEP"))'
                            ),
                            'restart': True,
                        },
                    ),
                ],
                'second': ['import os\n("marker" in globals(), os.getpid())'],
            }
        )
        shell = _make_shell(tmp_path, Agent(script.model()), code_mode=True, backend='ipython', permissions='full')
        try:
            await shell.run_turn(TurnStart(text='first'), headless=True)
            first_pid, first_cwd, first_key, first_kept = TypeAdapter(
                tuple[int, str, str | None, str | None]
            ).validate_python(script.results[0])
            assert first_cwd == str(tmp_path.resolve())
            assert first_key is None
            assert first_kept == 'kept-value'

            await shell.run_turn(TurnStart(text='first-followup'), headless=True)
            assert script.results[1] == [99, first_pid]
            after_restart_marker, restarted_pid, restarted_key, restarted_kept = TypeAdapter(
                tuple[bool, int, str | None, str | None]
            ).validate_python(script.results[2])
            assert after_restart_marker is False
            assert restarted_pid != first_pid
            assert restarted_key is None
            assert restarted_kept == 'kept-value'
            _assert_process_gone(first_pid)

            await shell.commands.execute_async('/new')
            _assert_process_gone(restarted_pid)

            await shell.run_turn(TurnStart(text='second'), headless=True)
            marker_present, second_pid = TypeAdapter(tuple[bool, int]).validate_python(script.results[3])
            assert marker_present is False
            assert second_pid != restarted_pid
        finally:
            await shell.close('exit')
        _assert_process_gone(second_pid)

    async def test_subagent_or_fork_per_run_kernel_uses_workspace_cwd_and_shuts_down(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv('OPENAI_API_KEY', 'sk-test-secret')
        monkeypatch.setenv('PAX_IPYTHON_ENV_KEEP', 'kept-value')
        process_dir = tmp_path / 'process-cwd'
        workspace = tmp_path / 'session-workspace'
        process_dir.mkdir()
        workspace.mkdir()
        (workspace / 'input.txt').write_text('from-workspace')
        monkeypatch.chdir(process_dir)

        script = _ScriptedRunner(
            {
                'child': [
                    'import os\n'
                    'text = open("input.txt").read()\n'
                    'open("output.txt", "w").write(text + ":ok")\n'
                    '(text, os.getpid(), os.getcwd(), os.environ.get("OPENAI_API_KEY"), os.environ.get("PAX_IPYTHON_ENV_KEEP"))'
                ]
            }
        )
        shell = _make_shell(workspace, Agent(script.model()), code_mode=True, backend='ipython', permissions='full')
        try:
            shell.session.plugins = shell.run_plugins()
            async with shell.agent:
                caps = [*shell.session.plugins, LocalWorkspace(workspace)]
                # Different conversation_id models a delegated sub-agent or background fork.
                await shell.agent.run('child', conversation_id='subagent-or-fork', capabilities=caps)
            text, child_pid, child_cwd, child_key, child_kept = TypeAdapter(
                tuple[str, int, str, str | None, str | None]
            ).validate_python(script.results[0])
            assert text == 'from-workspace'
            assert child_cwd == str(workspace.resolve())
            assert child_key is None
            assert child_kept == 'kept-value'
            assert (workspace / 'output.txt').read_text() == 'from-workspace:ok'
            assert not (process_dir / 'output.txt').exists()
            assert 'within this run' in script.instructions[0]
            # The per-run kernel must be shut down as soon as the sub-agent/fork run ends, before session close.
            _assert_process_gone(child_pid)
        finally:
            await shell.close('exit')


@requires_ipython
@pytest.mark.parametrize('setting', [('run.code_mode_backend', 'monty'), ('run.code_mode', 'false')])
async def test_leaving_ipython_code_mode_shuts_its_kernel_down_by_the_next_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: tuple[str, str]
) -> None:
    """Not a VCR test: it checks when the local kernel is shut down, which no model request shows."""
    shell = _make_shell(tmp_path, Agent(TestModel(call_tools=[])), code_mode=True, backend='ipython')
    try:
        shell.run_plugins()
        kernel = shell.speculation._ipython_kernel  # pyright: ignore[reportPrivateUsage]
        assert kernel is not None
        closed: list[bool] = []

        async def close() -> None:
            closed.append(True)

        monkeypatch.setattr(kernel, 'close', close)
        shell.context.set_setting(list(setting))
        assert closed == []
        assert shell.speculation._ipython_kernel is kernel  # pyright: ignore[reportPrivateUsage]
        await shell.run_turn(TurnStart(text='hello'), headless=True)
        assert closed == [True]
    finally:
        await shell.close('exit')
