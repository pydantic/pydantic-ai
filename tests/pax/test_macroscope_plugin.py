"""The `macroscope` built-in: off by default, deferred harness `Macroscope` with `/review` once enabled.

Not VCR tests: no model request is recorded, because `FunctionModel`/`TestModel` drive each run and the
`macroscope` CLI is a local fake shell script, so there is no provider exchange to cassette.
"""

import io
import os
import shlex
import shutil
import sys
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path

import pytest
from pydantic import JsonValue
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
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
from pydantic_ai_harness.deny_unanswered import DEFAULT_MESSAGE, DenyUnanswered
from pydantic_ai_harness.macroscope import Macroscope
from pydantic_ai_harness.permissions import PermissionDecision, PermissionMode, PermissionRequest
from pydantic_ai_harness.plan_mode import PlanMode
from pydantic_ai_pax import DEFAULT_PLUGINS
from pydantic_ai_pax.builtin_plugins.macroscope import DESCRIPTION, REVIEW_PROMPT, MacroscopePlugin
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import PERMISSIONS_SETTING, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import PluginHost, SessionStart, load_plugin
from pydantic_ai_pax.plugins.loader import PluginLoader
from pydantic_ai_pax.runtime.permissions import TOOL_UNANSWERED, approval_handler, session_permissions, unattended_only
from pydantic_ai_pax.runtime.session_runtime import create_shell
from tests.function_model_prefix import TOOLS_CHANGE_MID_RUN

BUILTIN = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'macroscope')

ISSUE_LINE = (
    'issue_event={"issue_id":"i1","sequence":1,"path":"app.py","line":12,'
    '"severity":"medium","category":"REVIEW_TYPE_CORRECTNESS","body":"missing null check"}'
)

posix_only = pytest.mark.skipif(sys.platform == 'win32', reason='Macroscope launcher and fake CLI use POSIX sh')


def _loader(tmp_path: Path, commands: Commands | None = None) -> tuple[PluginLoader[None], Commands]:
    registry = commands if commands is not None else Commands()
    store = SettingsStore(tmp_path / 'config.db')
    return (
        PluginLoader(
            store=store,
            console=Console(file=io.StringIO()),
            commands=registry,
            session_start=lambda: SessionStart(agent=Agent(TestModel())),
            builtin=(BUILTIN,),
        ),
        registry,
    )


def _streamed(respond: Callable[[list[ModelMessage], AgentInfo], ModelResponse]) -> FunctionModel:
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        for index, part in enumerate(respond(messages, info).parts):
            if isinstance(part, TextPart):
                yield part.content
            else:
                assert isinstance(part, ToolCallPart)
                yield {index: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str())}

    return FunctionModel(respond, stream_function=stream)


def _fake_macroscope(directory: Path, lines: Sequence[str], *, exit_code: int = 0) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    script = directory / 'macroscope'
    body = [
        '#!/bin/sh',
        'printf \'%s\\n\' "$@" > "$0.args"',
        *[f"printf '%s\\n' {shlex.quote(line)} >&2" for line in lines],
        f'exit {exit_code}',
    ]
    script.write_text('\n'.join(body) + '\n', encoding='utf-8')
    script.chmod(0o755)
    return script


def _path_without_macroscope(directory: Path) -> str:
    """A `PATH` directory holding only `sh` and `env`, so `macroscope` is absent regardless of the host."""
    directory.mkdir(parents=True, exist_ok=True)
    for tool in ('sh', 'env'):
        resolved = shutil.which(tool)
        assert resolved is not None
        (directory / tool).symlink_to(resolved)
    return str(directory)


def _tool_returns(messages: list[ModelMessage]) -> list[ToolReturnPart]:
    return [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]


async def test_disabled_by_default_it_adds_nothing_and_no_review_command(tmp_path: Path) -> None:
    assert not BUILTIN.enabled
    plugins, commands = _loader(tmp_path)
    try:
        await plugins.load_all()
        assert [(entry.name, entry.state) for entry in plugins.entries()] == [('macroscope', 'disabled')]
        assert plugins.capabilities() == []
        assert 'review' not in commands

        def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.function_tools == []
            assert 'Macroscope' not in (info.instructions or '')
            return ModelResponse(parts=[TextPart('no review')])

        agent = Agent(FunctionModel(answer), deps_type=type(None), capabilities=plugins.capabilities())
        assert (await agent.run('Check my branch')).output == 'no review'
    finally:
        await plugins.close('exit')


async def test_enabling_exposes_deferred_macroscope_and_review_command(tmp_path: Path) -> None:
    plugins, commands = _loader(tmp_path)
    try:
        await plugins.load_all()
        await plugins.enable('macroscope')
        capability, *_guard = plugins.capabilities()
        assert isinstance(capability, Macroscope)
        assert capability.defer_loading is True
        assert capability.id == 'macroscope'
        assert capability.description == DESCRIPTION
        assert 'review' in commands

        await plugins.disable('macroscope')
        assert plugins.capabilities() == []
        assert 'review' not in commands
    finally:
        await plugins.close('exit')


async def test_review_command_submits_prompt_and_preserves_raw_note() -> None:
    submitted: list[str] = []
    host = PluginHost[None](
        name='macroscope',
        console=Console(file=io.StringIO()),
        settings={},
        submit_prompt=submitted.append,
    )
    loaded = load_plugin(MacroscopePlugin, host)

    assert await loaded.commands.execute_async('/review') == ''
    assert await loaded.commands.execute_async('/review origin/main "check auth"') == ''
    assert submitted == [
        REVIEW_PROMPT,
        f'{REVIEW_PROMPT}\n\nBase ref or focus: origin/main "check auth"',
    ]


@posix_only
@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_missing_cli_surfaces_user_error_at_tool_time_not_on_load(tmp_path: Path) -> None:
    empty_path = _path_without_macroscope(tmp_path / 'empty_bin')
    plugins, _commands = _loader(tmp_path)
    try:
        await plugins.load_all()
        await plugins.enable('macroscope')

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            returns = _tool_returns(messages)
            if not returns:
                return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'macroscope'})])
            return ModelResponse(parts=[ToolCallPart('run_macroscope_review', {})])

        async def approve(_request: PermissionRequest) -> PermissionDecision:
            return PermissionDecision(approved=True)

        agent = Agent(
            FunctionModel(respond),
            deps_type=type(None),
            capabilities=[
                LocalWorkspace(tmp_path, env={'PATH': empty_path}),
                *plugins.capabilities(),
                approval_handler(approve),
            ],
        )
        with pytest.raises(UserError, match='macroscope'):
            await agent.run('Run a review')
    finally:
        await plugins.close('exit')


@posix_only
@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_unsigned_in_cli_surfaces_user_error_at_tool_time(tmp_path: Path) -> None:
    bin_dir = tmp_path / 'bin'
    _fake_macroscope(bin_dir, ['error: not signed in'], exit_code=1)
    env_path = f'{bin_dir}{os.pathsep}{os.environ.get("PATH", "")}'
    plugins, _commands = _loader(tmp_path)
    try:
        await plugins.load_all()
        await plugins.enable('macroscope')

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            returns = _tool_returns(messages)
            if not returns:
                return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'macroscope'})])
            return ModelResponse(parts=[ToolCallPart('run_macroscope_review', {})])

        async def approve(_request: PermissionRequest) -> PermissionDecision:
            return PermissionDecision(approved=True)

        agent = Agent(
            FunctionModel(respond),
            deps_type=type(None),
            capabilities=[
                LocalWorkspace(tmp_path, env={'PATH': env_path}),
                *plugins.capabilities(),
                approval_handler(approve),
            ],
        )
        with pytest.raises(UserError, match='sign in'):
            await agent.run('Run a review')
    finally:
        await plugins.close('exit')


@posix_only
@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_review_command_end_to_end_in_shell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = (tmp_path / 'repo').resolve()
    repo.mkdir()
    bin_dir = tmp_path / 'bin'
    script = _fake_macroscope(bin_dir, ['review_id=rev-2', ISSUE_LINE, 'issue_status=completed'])
    monkeypatch.setenv('PATH', f'{bin_dir}{os.pathsep}{os.environ.get("PATH", "")}')
    store = SettingsStore(tmp_path / 'config.db')
    store.set(PERMISSIONS_SETTING, 'full')

    seen_prompts: list[str] = []
    review_returns: list[object] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        last = messages[-1]
        assert isinstance(last, ModelRequest)
        returns = _tool_returns(messages)
        if not returns:
            assert f'\n- macroscope: {DESCRIPTION}\n' in (info.instructions or '')
            prompt = next(
                part.content
                for part in last.parts
                if isinstance(part, UserPromptPart) and isinstance(part.content, str)
            )
            seen_prompts.append(prompt)
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'macroscope'})])
        if returns[0].tool_name == 'load_capability':
            assert 'run_macroscope_review' in {tool.name for tool in info.function_tools}
            return ModelResponse(parts=[ToolCallPart('run_macroscope_review', {'base': 'main'})])
        review_returns.append(returns[0].content)
        return ModelResponse(parts=[TextPart('Fixed the confirmed finding.')])

    shell = create_shell(
        Agent(_streamed(respond), deps_type=type(None)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=None, code_mode=False, permissions='full'),
        store=store,
        builtin_plugins=[BUILTIN.model_copy(update={'enabled': True})],
        project=ProjectSettings(),
        workspace=repo,
        headless=True,
    )
    try:
        await shell.loader.load_all()
        shell.send_input('/review main')
        shell.send_input('/exit')
        await shell.run()
        assert seen_prompts == [f'{REVIEW_PROMPT}\n\nBase ref or focus: main']
        assert len(review_returns) == 1
        assert 'missing null check' in str(review_returns[0])
        assert Path(f'{script}.args').read_text(encoding='utf-8').split() == ['codereview', '--raw', '--base', 'main']
    finally:
        await shell.close('exit')


def _host_with_mode(mode: PermissionMode | None) -> PluginHost[None]:
    def read_setting(key: str) -> JsonValue:
        if key == PERMISSIONS_SETTING and mode is not None:
            return mode
        raise KeyError(key)

    return PluginHost[None](
        name='macroscope',
        console=Console(file=io.StringIO()),
        settings={},
        setting=read_setting,
        submit_prompt=lambda _prompt: None,
    )


def _review_once(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if 'run_macroscope_review' not in {tool.name for tool in info.function_tools}:
        return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'macroscope'})])
    if not any(
        isinstance(part, ToolReturnPart) and part.tool_name == 'run_macroscope_review' for part in messages[-1].parts
    ):
        return ModelResponse(parts=[ToolCallPart('run_macroscope_review', {})])
    return ModelResponse(parts=[TextPart('done')])


@posix_only
@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
@pytest.mark.parametrize(('mode', 'allowed'), [('full', True), ('auto', False), ('read-only', False), (None, False)])
async def test_review_tool_held_outside_full(tmp_path: Path, mode: PermissionMode | None, allowed: bool) -> None:
    bin_dir = tmp_path / 'bin'
    script = _fake_macroscope(bin_dir, ['review_id=rev-held', ISSUE_LINE, 'issue_status=completed'])
    env_path = f'{bin_dir}{os.pathsep}{os.environ.get("PATH", "")}'
    loaded = load_plugin(MacroscopePlugin, _host_with_mode(mode))
    result = await Agent(
        FunctionModel(_review_once),
        deps_type=type(None),
        capabilities=[LocalWorkspace(tmp_path, env={'PATH': env_path}), *loaded.capabilities, DenyUnanswered[None]()],
    ).run('run a review')
    assert result.output == 'done'
    [returned] = [
        part
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'run_macroscope_review'
    ]
    if allowed:
        assert returned.outcome == 'success'
        assert 'missing null check' in str(returned.content)
    else:
        assert returned.outcome == 'denied'
        assert returned.content == DEFAULT_MESSAGE
        assert not Path(f'{script}.args').exists()


@posix_only
@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_approval_handler_prompts_for_review_in_auto(tmp_path: Path) -> None:
    bin_dir = tmp_path / 'bin'
    script = _fake_macroscope(bin_dir, ['review_id=rev-auto', ISSUE_LINE, 'issue_status=completed'])
    env_path = f'{bin_dir}{os.pathsep}{os.environ.get("PATH", "")}'
    loaded = load_plugin(MacroscopePlugin, _host_with_mode('auto'))
    seen: list[PermissionRequest] = []

    async def approver(request: PermissionRequest) -> PermissionDecision:
        seen.append(request)
        return PermissionDecision(approved=True)

    handler = approval_handler(approver)
    perms = unattended_only(session_permissions(lambda: 'auto'), (handler,))
    result = await Agent(
        FunctionModel(_review_once),
        deps_type=type(None),
        capabilities=[LocalWorkspace(tmp_path, env={'PATH': env_path}), *loaded.capabilities, *perms, handler],
    ).run('run a review')
    assert result.output == 'done'
    assert len(seen) == 1
    assert 'run_macroscope_review' in seen[0].subject
    assert seen[0].reason == 'Uploads the current branch diff to Macroscope for review.'
    assert Path(f'{script}.args').exists()


@posix_only
@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_review_tool_held_while_plan_mode_on(tmp_path: Path) -> None:
    bin_dir = tmp_path / 'bin'
    script = _fake_macroscope(bin_dir, ['review_id=rev-plan', ISSUE_LINE, 'issue_status=completed'])
    env_path = f'{bin_dir}{os.pathsep}{os.environ.get("PATH", "")}'
    loaded = load_plugin(MacroscopePlugin, _host_with_mode('full'))
    result = await Agent(
        FunctionModel(_review_once),
        deps_type=type(None),
        capabilities=[
            LocalWorkspace(tmp_path, env={'PATH': env_path}),
            *loaded.capabilities,
            PlanMode[None](planning=False),
            *session_permissions(lambda: 'full'),
        ],
    ).run('run a review')
    assert result.output == 'done'
    [returned] = [
        part
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'run_macroscope_review'
    ]
    assert returned.outcome == 'denied'
    assert returned.content == TOOL_UNANSWERED
    assert not Path(f'{script}.args').exists()
