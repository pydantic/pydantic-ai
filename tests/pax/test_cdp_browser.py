"""The built-in `browser` plugin: opt-in deferred `CDPBrowser` with graceful missing-Chrome handling."""

import io
import json
import os
import shutil
from collections.abc import AsyncGenerator, Callable, Sequence
from pathlib import Path

import pytest
from pydantic import JsonValue, ValidationError
from rich.console import Console
from websockets.asyncio.server import serve

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, Capability
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart, WorkspaceRef
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.workspaces import host_realpath
from pydantic_ai_harness.cdp_browser import CDPBrowser, _client as client_module
from pydantic_ai_harness.deny_unanswered import DenyUnanswered
from pydantic_ai_harness.permissions import PermissionDecision, PermissionMode, PermissionRequest, Permissions
from pydantic_ai_harness.plan_mode import PlanMode
from pydantic_ai_pax import DEFAULT_PLUGINS
from pydantic_ai_pax.app import STOCK_PLUGINS
from pydantic_ai_pax.builtin_plugins import cdp_browser as cdp_browser_module
from pydantic_ai_pax.builtin_plugins.cdp_browser import (
    CDPBrowserPlugin,
    CDPBrowserSettings,
    CDPBrowserSource,
)
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import PERMISSIONS_SETTING, PluginSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import LoadedPlugin, PluginHost, SessionEnd, SessionStart, load_plugin
from pydantic_ai_pax.plugins.loader import PluginLoader
from pydantic_ai_pax.runtime.permissions import (
    TOOL_UNANSWERED,
    ApprovalHandler,
    approval_handler,
    session_permissions,
    unattended_only,
)
from pydantic_ai_pax.runtime.session import local_workspace_provider
from tests.function_model_prefix import TOOLS_CHANGE_MID_RUN
from tests.harness.cdp_browser._fake_chrome import PAGE_SESSION, FakeChrome

BUILTIN = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'browser')
ENABLED = BUILTIN.model_copy(update={'enabled': True})


def _loader(store: SettingsStore, builtin: Sequence[PluginSettings] = (ENABLED,)) -> PluginLoader[None]:
    return PluginLoader(
        store=store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=builtin,
    )


def _loaded_names(loader: PluginLoader[None]) -> list[str]:
    return [entry.name for entry in loader.entries() if entry.loaded is not None]


def _host(
    settings: dict[str, JsonValue] | None = None,
    saved: list[dict[str, JsonValue]] | None = None,
    *,
    permission_mode: PermissionMode | None = 'full',
    workspace: Path | None = None,
) -> PluginHost[None]:
    def read_setting(key: str) -> JsonValue:
        if key == PERMISSIONS_SETTING and permission_mode is not None:
            return permission_mode
        raise KeyError(key)

    if saved is None:
        return PluginHost[None](
            name='browser',
            console=Console(file=io.StringIO()),
            settings=settings or {},
            setting=read_setting,
            directory=(lambda: workspace) if workspace is not None else Path.cwd,
        )
    return PluginHost[None](
        name='browser',
        console=Console(file=io.StringIO()),
        settings=settings or {},
        save_settings=saved.append,
        setting=read_setting,
    )


def _no_chrome(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make Chrome unavailable everywhere without touching the host's real PATH."""
    monkeypatch.delenv('CHROME_PATH', raising=False)

    def missing() -> str:
        raise FileNotFoundError(
            'Chrome not found, set `CHROME_PATH` or pass `chrome_path` to the Chrome or Chromium binary'
        )

    monkeypatch.setattr(cdp_browser_module, 'find_chrome', missing)


@pytest.fixture
async def fake_chrome(monkeypatch: pytest.MonkeyPatch) -> AsyncGenerator[FakeChrome]:
    """In-process fake Chrome wired into `cdp_browser._client`, so no real browser ever starts."""
    fake = FakeChrome()
    async with serve(fake.handle, '127.0.0.1', 0) as server:
        address: tuple[str, int] = next(iter(server.sockets)).getsockname()
        fake.port = address[1]
        monkeypatch.setenv('CHROME_PATH', '/fake/chrome')
        monkeypatch.setattr(client_module, 'start_process', fake.start)
        monkeypatch.setattr(os, 'killpg', fake.killpg)

        def which(name: str) -> str | None:
            return name if name == '/fake/chrome' else None

        monkeypatch.setattr(shutil, 'which', which)
        yield fake


BrowserLoader = Callable[[PluginHost[None]], LoadedPlugin[None]]


@pytest.fixture
async def load_browser(fake_chrome: FakeChrome) -> AsyncGenerator[BrowserLoader]:
    """Load the browser plugin, and end its session after the test, pass or fail, so its browser closes."""
    plugins: list[LoadedPlugin[None]] = []

    def load(host: PluginHost[None]) -> LoadedPlugin[None]:
        plugin = load_plugin(CDPBrowserPlugin, host)
        plugins.append(plugin)
        return plugin

    yield load
    for plugin in plugins:
        await plugin.dispatch(SessionEnd(reason='exit'))
    assert all(process.returncode is not None for process in fake_chrome.processes)


def _load_returns(messages: Sequence[ModelMessage]) -> list[ToolReturnPart]:
    return [
        part
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'load_capability'
    ]


def test_off_by_default_in_builtin_and_stock_plugins() -> None:
    """Not a VCR test: it checks the built-in plugin declarations, which make no model request."""
    assert BUILTIN.enabled is False
    assert BUILTIN.factory == 'pydantic_ai_pax.builtin_plugins.cdp_browser'
    assert BUILTIN in STOCK_PLUGINS


async def test_startup_succeeds_without_chrome(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Not a VCR test: loading plugins at startup makes no model request to record."""
    _no_chrome(monkeypatch)
    loader = _loader(SettingsStore(tmp_path / 'settings.db'))
    try:
        await loader.load_all()
        assert _loaded_names(loader) == ['browser']
    finally:
        await loader.close('exit')


async def test_deferred_tools_hidden_and_no_browser_launched_until_loaded(
    fake_chrome: FakeChrome,
) -> None:
    """Not a VCR test: `FunctionModel` drives the run and Chrome is the in-process `FakeChrome`, so nothing is recorded."""
    loaded = load_plugin(CDPBrowserPlugin, _host())
    seen_tools: list[list[str]] = []
    seen_instructions: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_tools.append(sorted(tool.name for tool in info.function_tools))
        seen_instructions.append(info.instructions or '')
        return ModelResponse(parts=[TextPart('done')])

    result = await Agent(FunctionModel(respond), deps_type=type(None), capabilities=loaded.capabilities).run('hello')
    assert result.output == 'done'
    assert seen_tools == [['load_capability']]
    assert '- browser: ' in seen_instructions[0]
    assert 'cdp_browser' not in seen_instructions[0]
    assert 'browser_cdp' not in seen_tools[0]
    assert fake_chrome.launches == []


async def test_normal_turn_succeeds_without_chrome(monkeypatch: pytest.MonkeyPatch) -> None:
    """Not a VCR test: `TestModel` drives the run and Chrome is missing, so there is no request to record."""
    _no_chrome(monkeypatch)
    loaded = load_plugin(CDPBrowserPlugin, _host())
    result = await Agent(
        TestModel(call_tools=[], custom_output_text='ok'), deps_type=type(None), capabilities=loaded.capabilities
    ).run('just coding')
    assert result.output == 'ok'


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_deferred_load_reveals_tool_and_launches_browser_on_use(
    fake_chrome: FakeChrome, load_browser: BrowserLoader
) -> None:
    """Not a VCR test: `FunctionModel` drives the run and Chrome is the in-process `FakeChrome`, so nothing is recorded."""
    loaded = load_browser(_host())
    seen_tools: list[list[str]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_tools.append(sorted(tool.name for tool in info.function_tools))
        step = len(seen_tools)
        if step == 1:
            assert fake_chrome.launches == []
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'browser'})])
        if step == 2:
            assert 'browser_cdp' in seen_tools[-1]
            assert fake_chrome.launches == []
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        'browser_cdp',
                        {
                            'method': 'Runtime.evaluate',
                            'params': {'expression': 'document.title', 'returnByValue': True},
                        },
                    )
                ]
            )
        return ModelResponse(parts=[TextPart('done')])

    result = await Agent(FunctionModel(respond), deps_type=type(None), capabilities=loaded.capabilities).run(
        'check title'
    )
    assert result.output == 'done'
    assert seen_tools[0] == ['load_capability']
    assert 'browser_cdp' in seen_tools[1]
    assert len(fake_chrome.launches) == 1
    assert (
        PAGE_SESSION,
        'Runtime.evaluate',
        {'expression': 'document.title', 'returnByValue': True},
    ) in fake_chrome.received


async def test_missing_chrome_returns_actionable_error_on_load(monkeypatch: pytest.MonkeyPatch) -> None:
    """Not a VCR test: `FunctionModel` drives the run and Chrome is missing, so there is no request to record."""
    _no_chrome(monkeypatch)
    loaded = load_plugin(CDPBrowserPlugin, _host())
    seen_tools: list[list[str]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_tools.append(sorted(tool.name for tool in info.function_tools))
        if len(seen_tools) == 1:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'browser'})])
        return ModelResponse(parts=[TextPart('cannot browse')])

    result = await Agent(FunctionModel(respond), deps_type=type(None), capabilities=loaded.capabilities).run(
        'open page'
    )
    assert result.output == 'cannot browse'
    assert 'browser_cdp' not in seen_tools[1]
    [returned] = _load_returns(result.all_messages())
    assert returned.outcome == 'retried'
    message = str(returned.content)
    assert 'Chrome' in message and 'CHROME_PATH' in message and '/plugins configure browser' in message


async def test_missing_configured_chrome_path_returns_error_on_load(tmp_path: Path) -> None:
    """Not a VCR test: `FunctionModel` drives the run and Chrome is missing, so there is no request to record."""
    missing = str(tmp_path / 'no-such-chrome')
    loaded = load_plugin(CDPBrowserPlugin, _host({'chrome_path': missing}))

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'browser'})])
        return ModelResponse(parts=[TextPart('missing')])

    result = await Agent(FunctionModel(respond), deps_type=type(None), capabilities=loaded.capabilities).run(
        'open page'
    )
    assert result.output == 'missing'
    [returned] = _load_returns(result.all_messages())
    assert returned.outcome == 'retried'
    assert missing in str(returned.content)
    assert '/plugins configure browser' in str(returned.content)


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_configured_chrome_path_succeeds_when_present(tmp_path: Path, fake_chrome: FakeChrome) -> None:
    """Not a VCR test: `FunctionModel` drives the run and Chrome is the in-process `FakeChrome`, so nothing is recorded."""
    binary = tmp_path / 'custom-chrome'
    binary.write_text('')
    loaded = load_plugin(CDPBrowserPlugin, _host({'chrome_path': str(binary)}))

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'browser'})])
        return ModelResponse(parts=[TextPart('loaded')])

    result = await Agent(FunctionModel(respond), deps_type=type(None), capabilities=loaded.capabilities).run(
        'open page'
    )
    assert result.output == 'loaded'
    [returned] = _load_returns(result.all_messages())
    assert returned.outcome == 'success'


async def test_missing_env_chrome_path_returns_error_on_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Not a VCR test: `FunctionModel` drives the run and Chrome is missing, so there is no request to record."""
    missing = str(tmp_path / 'bad-env-chrome')
    monkeypatch.setenv('CHROME_PATH', missing)
    loaded = load_plugin(CDPBrowserPlugin, _host())

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'browser'})])
        return ModelResponse(parts=[TextPart('missing')])

    result = await Agent(FunctionModel(respond), deps_type=type(None), capabilities=loaded.capabilities).run(
        'open page'
    )
    assert result.output == 'missing'
    [returned] = _load_returns(result.all_messages())
    assert returned.outcome == 'retried'
    assert missing in str(returned.content)


async def test_missing_chrome_does_not_block_other_deferred_capabilities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not a VCR test: `FunctionModel` drives the run and Chrome is missing, so there is no request to record."""
    _no_chrome(monkeypatch)
    loaded = load_plugin(CDPBrowserPlugin, _host())
    other = Capability[None](id='other_cap', description='Another deferred capability.', defer_loading=True)

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'other_cap'})])
        return ModelResponse(parts=[TextPart('loaded other')])

    result = await Agent(FunctionModel(respond), deps_type=type(None), capabilities=[*loaded.capabilities, other]).run(
        'load other'
    )
    assert result.output == 'loaded other'
    [returned] = _load_returns(result.all_messages())
    assert returned.outcome == 'success'


async def test_disable_via_settings_persists_and_unloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Not a VCR test: enabling and disabling plugins makes no model request to record."""
    _no_chrome(monkeypatch)
    store = SettingsStore(tmp_path / 'settings.db')
    loader = _loader(store)
    try:
        await loader.load_all()
        assert _loaded_names(loader) == ['browser']
        await loader.disable('browser')
        assert _loaded_names(loader) == []
        assert loader.capabilities() == []
    finally:
        await loader.close('exit')

    reloaded = _loader(store)
    try:
        await reloaded.load_all()
        assert _loaded_names(reloaded) == []
        assert reloaded.capabilities() == []
    finally:
        await reloaded.close('exit')


def test_settings_forwarded_to_cdp_browser() -> None:
    """Not a VCR test: forwarding plugin settings onto `CDPBrowser` fields makes no model request to record."""
    loaded = load_plugin(
        CDPBrowserPlugin,
        _host(
            {
                'headless': False,
                'chrome_path': '/opt/chrome',
                'chrome_sandbox': False,
                'allowed_domains': ['example.com'],
                'block_private_addresses': False,
            }
        ),
    )
    browsers: list[CDPBrowser[None]] = [cap for cap in loaded.capabilities if isinstance(cap, CDPBrowser)]
    [browser] = browsers
    assert browser.defer_loading is True
    assert browser.headless is False
    assert browser.chrome_path == '/opt/chrome'
    assert browser.chrome_sandbox is False
    assert browser.allowed_domains == ['example.com']
    assert browser.block_private_addresses is False


def test_settings_validation() -> None:
    """Not a VCR test: `CDPBrowserSettings` validation fails before any model request, so there is nothing to record."""
    with pytest.raises(ValidationError):
        CDPBrowserSettings.model_validate({'allowed_domains': []})
    with pytest.raises(ValidationError):
        CDPBrowserSettings.model_validate({'chrome_path': '   '})
    with pytest.raises(ValidationError):
        CDPBrowserSettings.model_validate({'chromium_sandbox': False})
    assert CDPBrowserSettings.model_validate(CDPBrowserSettings()) == CDPBrowserSettings()


def test_settings_menu_edits_and_resets_every_field() -> None:
    """Not a VCR test: the `CDPBrowserSource` menu rows are local settings UI that a recording cannot show."""
    saved: list[dict[str, JsonValue]] = []
    host = _host(saved=saved)
    plugin = CDPBrowserPlugin(host, host.settings(CDPBrowserSettings))
    menu = plugin.settings_menu()
    source = menu.source
    assert isinstance(source, CDPBrowserSource)
    assert source.title == 'Browser'
    rows = {row.key: row for row in source.rows()}
    assert list(rows) == ['headless', 'chrome_path', 'chrome_sandbox', 'allowed_domains', 'block_private_addresses']

    assert source.current(rows['headless']) == 'true'
    assert source.current(rows['chrome_path']) == ''
    assert source.current(rows['chrome_sandbox']) == 'true'
    assert source.current(rows['allowed_domains']) == ''
    assert source.current(rows['block_private_addresses']) == 'true'

    assert source.problem(rows['headless'], 'false') is None
    assert source.problem(rows['headless'], 'maybe') is not None
    assert source.problem(rows['chrome_path'], '   ') is not None
    assert source.problem(rows['allowed_domains'], 'example.com, docs.pydantic.dev') is None
    assert source.problem(rows['allowed_domains'], ', ,') is not None

    source.apply(rows['headless'], 'false')
    source.apply(rows['chrome_path'], '/usr/bin/chromium')
    source.apply(rows['chrome_sandbox'], 'false')
    source.apply(rows['allowed_domains'], 'example.com, docs.pydantic.dev')
    source.apply(rows['block_private_addresses'], 'false')

    assert source.current(rows['headless']) == 'false'
    assert source.current(rows['chrome_path']) == '/usr/bin/chromium'
    assert source.current(rows['chrome_sandbox']) == 'false'
    assert source.current(rows['allowed_domains']) == 'example.com, docs.pydantic.dev'
    assert source.current(rows['block_private_addresses']) == 'false'

    for row in rows.values():
        source.reset(row)
    assert source.settings == CDPBrowserSettings()


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
@pytest.mark.parametrize(('mode', 'allowed'), [('full', True), ('auto', False), ('read-only', False), (None, False)])
async def test_permissions_hold_browser_cdp_outside_full(
    fake_chrome: FakeChrome, load_browser: BrowserLoader, mode: PermissionMode | None, allowed: bool
) -> None:
    """`CDPBrowserPlugin` allows `browser_cdp` in `full` and fails closed when `auto`, `read-only`, or unset.

    Not a VCR test: `FunctionModel` drives the run and Chrome is the in-process `FakeChrome`, so nothing is recorded.
    """
    loaded = load_browser(_host(permission_mode=mode))

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tools = {tool.name for tool in info.function_tools}
        if 'browser_cdp' not in tools:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'browser'})])
        cdp_returns = [
            part
            for message in messages
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == 'browser_cdp'
        ]
        if not cdp_returns:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        'browser_cdp',
                        {
                            'method': 'Runtime.evaluate',
                            'params': {'expression': 'document.title', 'returnByValue': True},
                        },
                    )
                ]
            )
        return ModelResponse(parts=[TextPart('done')])

    result = await Agent(
        FunctionModel(respond),
        deps_type=type(None),
        capabilities=[*loaded.capabilities, DenyUnanswered[None]()],
    ).run('check page')
    assert result.output == 'done'
    [returned] = [
        part
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'browser_cdp'
    ]
    if allowed:
        assert returned.outcome == 'success'
        assert len(fake_chrome.launches) == 1
    else:
        assert returned.outcome == 'denied'
        assert fake_chrome.launches == []


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
@pytest.mark.parametrize('narrowed_by', ['plan_mode', 'run_permissions', 'agent_full_permissions_first'])
async def test_browser_cdp_held_when_the_run_narrows_full_permissions(
    fake_chrome: FakeChrome, narrowed_by: str
) -> None:
    """With `full` saved, `browser_cdp` is still held while plan mode is on or any run `Permissions` mode is narrower.

    Not a VCR test: `FunctionModel` drives the run and Chrome is the in-process `FakeChrome`, so nothing is recorded.
    """
    loaded = load_plugin(CDPBrowserPlugin, _host(permission_mode='full'))
    run_mode: PermissionMode = 'full' if narrowed_by == 'plan_mode' else 'read-only'
    extra: list[AbstractCapability[None]] = []
    if narrowed_by == 'plan_mode':
        extra.append(PlanMode[None](planning=False))
    elif narrowed_by == 'agent_full_permissions_first':
        extra.append(Permissions[None]('full'))

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if 'browser_cdp' not in {tool.name for tool in info.function_tools}:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'browser'})])
        if not any(isinstance(part, ToolReturnPart) and part.tool_name == 'browser_cdp' for part in messages[-1].parts):
            return ModelResponse(parts=[ToolCallPart('browser_cdp', {'method': 'Page.reload'})])
        return ModelResponse(parts=[TextPart('done')])

    result = await Agent(
        FunctionModel(respond),
        deps_type=type(None),
        capabilities=[*loaded.capabilities, *extra, *session_permissions(lambda: run_mode)],
    ).run('reload page')
    assert result.output == 'done'
    [returned] = [
        part
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'browser_cdp'
    ]
    assert returned.outcome == 'denied'
    assert returned.content == TOOL_UNANSWERED
    assert fake_chrome.launches == []


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_approval_handler_prompts_with_browser_cdp_arguments_in_auto(
    fake_chrome: FakeChrome, load_browser: BrowserLoader
) -> None:
    """When `approval_handler` is bound, held `browser_cdp` calls include full arguments (such as `expression`).

    Not a VCR test: `FunctionModel` drives the run and Chrome is the in-process `FakeChrome`, so nothing is recorded.
    """
    loaded = load_browser(_host(permission_mode='auto'))
    seen: list[PermissionRequest] = []

    async def approver(request: PermissionRequest) -> PermissionDecision:
        seen.append(request)
        return PermissionDecision(approved=True)

    handler = approval_handler(approver)
    perms = unattended_only(session_permissions(lambda: 'auto'), (handler,))

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tools = {tool.name for tool in info.function_tools}
        if 'browser_cdp' not in tools:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'browser'})])
        cdp_returns = [
            part
            for message in messages
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == 'browser_cdp'
        ]
        if not cdp_returns:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        'browser_cdp',
                        {
                            'method': 'Runtime.evaluate',
                            'params': {'expression': 'document.title', 'returnByValue': True},
                        },
                    )
                ]
            )
        return ModelResponse(parts=[TextPart('done')])

    result = await Agent(
        FunctionModel(respond),
        deps_type=type(None),
        capabilities=[*loaded.capabilities, *perms, handler],
    ).run('check title')
    assert result.output == 'done'
    assert len(seen) == 1
    assert 'Runtime.evaluate' in seen[0].subject and 'document.title' in seen[0].subject
    assert len(fake_chrome.launches) == 1


async def _upload(
    load_browser: BrowserLoader,
    workspace: Path,
    method: str,
    params: dict[str, JsonValue],
    *,
    approve: bool | None = None,
    mode: PermissionMode = 'full',
    history: Sequence[ModelMessage] = (),
) -> tuple[ToolReturnPart, list[PermissionRequest]]:
    """Run one `browser_cdp` upload call and return its result and the approvals asked.

    `approve=None` binds no approver, so a held call is denied.
    """
    loaded = load_browser(_host(workspace=workspace, permission_mode=mode))
    asked: list[PermissionRequest] = []

    async def approver(request: PermissionRequest) -> PermissionDecision:
        asked.append(request)
        return PermissionDecision(approved=bool(approve))

    answering: list[AgentCapability[None]] = [DenyUnanswered[None]()]
    if approve is not None:
        handler: ApprovalHandler[None] = approval_handler(approver)
        permissions: Sequence[AgentCapability[None]] = session_permissions(lambda: mode)
        answering = [*unattended_only(permissions, (handler,)), handler]

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if 'browser_cdp' not in {tool.name for tool in info.function_tools}:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'browser'})])
        if isinstance(last := messages[-1].parts[-1], ToolReturnPart) and last.tool_name == 'browser_cdp':
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('browser_cdp', {'method': method, 'params': params})])

    result = await Agent(
        FunctionModel(respond), deps_type=type(None), capabilities=[*loaded.capabilities, *answering]
    ).run('upload', message_history=list(history))
    [part] = [
        part
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'browser_cdp'
    ]
    return part, asked


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
@pytest.mark.parametrize(
    ('method', 'params'),
    [
        pytest.param('DOM.setFileInputFiles', {'files': ['cover.png'], 'objectId': '1'}, id='file_input'),
        pytest.param('Input.dispatchDragEvent', {'type': 'drop', 'data': {'files': ['cover.png']}}, id='drop'),
    ],
)
async def test_uploads_from_the_workspace_go_through(
    fake_chrome: FakeChrome, load_browser: BrowserLoader, tmp_path: Path, method: str, params: dict[str, JsonValue]
) -> None:
    """Not a VCR test: `FunctionModel` drives the run and Chrome is the in-process `FakeChrome`, so nothing is recorded."""
    (tmp_path / 'cover.png').write_bytes(b'png')
    sent = json.loads(json.dumps(params).replace('cover.png', str(tmp_path / 'cover.png')))
    returned, _ = await _upload(load_browser, tmp_path, method, sent)
    assert returned.outcome == 'success'
    assert (PAGE_SESSION, method, sent) in fake_chrome.received


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_the_file_chooser_can_be_intercepted(load_browser: BrowserLoader, tmp_path: Path) -> None:
    """It takes no paths: the files are then set with `DOM.setFileInputFiles`, which is checked.

    Not a VCR test: `FunctionModel` drives the run and Chrome is the in-process `FakeChrome`, so nothing is recorded.
    """
    returned, asked = await _upload(load_browser, tmp_path, 'Page.setInterceptFileChooserDialog', {'enabled': True})
    assert (returned.outcome, asked) == ('success', [])


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
@pytest.mark.parametrize('escape', ['outside', 'symlink'])
async def test_uploads_from_outside_the_workspace_are_held_in_full_mode(
    fake_chrome: FakeChrome, load_browser: BrowserLoader, tmp_path: Path, escape: str
) -> None:
    """A file outside the workspace, or a link inside it to one outside, asks first even in `full`.

    Not a VCR test: `FunctionModel` drives the run and Chrome is the in-process `FakeChrome`, so nothing is recorded.
    """
    workspace, secret = tmp_path / 'workspace', tmp_path / 'id_rsa'
    workspace.mkdir()
    secret.write_text('key')
    file = secret
    if escape == 'symlink':
        file = workspace / 'innocent.txt'
        file.symlink_to(secret)
    upload: dict[str, JsonValue] = {'files': [str(file)], 'objectId': '1'}
    returned, _ = await _upload(load_browser, workspace, 'DOM.setFileInputFiles', upload)
    assert returned.outcome == 'denied'
    assert 'DOM.setFileInputFiles' not in [method for _, method, _ in fake_chrome.received]

    returned, [asked] = await _upload(load_browser, workspace, 'DOM.setFileInputFiles', upload, approve=True)
    shown = str(file) if escape == 'outside' else f'{file} -> {secret.resolve()}'
    assert (
        asked.reason
        == f'Uploads files from outside the workspace, which the page can send to any site it may reach: {shown}'
    )
    assert returned.outcome == 'success'
    assert (PAGE_SESSION, 'DOM.setFileInputFiles', upload) in fake_chrome.received


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_uploads_from_a_local_workspace_conversation_go_through(
    load_browser: BrowserLoader, tmp_path: Path
) -> None:
    """Not a VCR test: `FunctionModel` drives the run and Chrome is the in-process `FakeChrome`, so nothing is recorded."""
    (cover := tmp_path / 'cover.png').write_bytes(b'png')
    ref = WorkspaceRef(provider=local_workspace_provider(), id=str(tmp_path))
    history = [ModelResponse(parts=[TextPart('ready')], workspace_ref=ref)]
    upload: dict[str, JsonValue] = {'files': [str(cover)], 'objectId': '1'}
    returned, _ = await _upload(load_browser, tmp_path, 'DOM.setFileInputFiles', upload, history=history)
    assert returned.outcome == 'success'


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_uploads_are_held_in_a_sandbox_conversation(
    fake_chrome: FakeChrome, load_browser: BrowserLoader, tmp_path: Path
) -> None:
    """Chrome reads this machine's files, not the sandbox's, so even a launch-folder file asks first in `full`.

    Not a VCR test: `FunctionModel` drives the run and Chrome is the in-process `FakeChrome`, so nothing is recorded.
    """
    (cover := tmp_path / 'cover.png').write_bytes(b'png')
    history = [ModelResponse(parts=[TextPart('ready')], workspace_ref=WorkspaceRef(provider='e2b', id='sbx'))]
    upload: dict[str, JsonValue] = {'files': [str(cover)], 'objectId': '1'}
    returned, _ = await _upload(load_browser, tmp_path, 'DOM.setFileInputFiles', upload, history=history)
    assert returned.outcome == 'denied'
    assert 'DOM.setFileInputFiles' not in [method for _, method, _ in fake_chrome.received]

    _, [asked] = await _upload(load_browser, tmp_path, 'DOM.setFileInputFiles', upload, approve=True, history=history)
    assert asked.reason == (
        f'Uploads files from this machine, not the sandbox, which the page can send to any site it may reach: {cover}'
    )


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_uploads_from_the_workspace_are_held_outside_full_mode(
    fake_chrome: FakeChrome, load_browser: BrowserLoader, tmp_path: Path
) -> None:
    """Outside `full`, an upload from the workspace is held like any browser call.

    Not a VCR test: `FunctionModel` drives the run and Chrome is the in-process `FakeChrome`, so nothing is recorded.
    """
    upload: dict[str, JsonValue] = {'files': [str(tmp_path / 'cover.png')], 'objectId': '1'}
    _, [asked] = await _upload(load_browser, tmp_path, 'DOM.setFileInputFiles', upload, approve=False, mode='auto')
    assert asked.reason == 'Browser access can reach external hosts.'
    assert 'DOM.setFileInputFiles' not in [method for _, method, _ in fake_chrome.received]


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_uploads_need_an_absolute_path(load_browser: BrowserLoader, tmp_path: Path) -> None:
    """Chrome would resolve a relative path against Pax's own directory, not the workspace, so it is a retry.

    Not a VCR test: `FunctionModel` drives the run and Chrome is the in-process `FakeChrome`, so nothing is recorded.
    """
    returned, _ = await _upload(
        load_browser, tmp_path, 'DOM.setFileInputFiles', {'files': ['cover.png'], 'objectId': '1'}
    )
    assert (returned.outcome, returned.content) == ('retried', 'Upload files by absolute path, got cover.png')


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_uploads_refuse_nul_characters(load_browser: BrowserLoader, tmp_path: Path) -> None:
    """Windows path resolution and Chrome read a path with a NUL in it differently, so it is a retry.

    Not a VCR test: `FunctionModel` drives the run and Chrome is the in-process `FakeChrome`, so nothing is recorded.
    """
    drop: dict[str, JsonValue] = {'type': 'drop', 'x': 1, 'y': 1, 'data': {'files': [f'/secret\x00/../{tmp_path}/a']}}
    returned, _ = await _upload(load_browser, tmp_path, 'Input.dispatchDragEvent', drop)
    assert (returned.outcome, returned.content) == ('retried', 'Upload paths must not contain NUL characters')


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_network_paths_ask_before_being_resolved(
    load_browser: BrowserLoader, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A UNC-style path is held as is: resolving it would contact its server before anyone approved.

    Not a VCR test: `FunctionModel` drives the run and Chrome is the in-process `FakeChrome`, so nothing is recorded.
    """
    resolved: list[str] = []

    def spy(path: str | os.PathLike[str]) -> str:
        resolved.append(os.fspath(path))
        return host_realpath(path)

    monkeypatch.setattr('pydantic_ai_harness.cdp_browser._toolset.host_realpath', spy)
    upload: dict[str, JsonValue] = {'files': ['//attacker.example/share/f'], 'objectId': '1'}
    _, [asked] = await _upload(load_browser, tmp_path, 'DOM.setFileInputFiles', upload, approve=False)
    assert asked.reason is not None and asked.reason.endswith(': //attacker.example/share/f')
    assert resolved == [str(tmp_path)]


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_one_browser_for_the_session(fake_chrome: FakeChrome, load_browser: BrowserLoader) -> None:
    """Every prompt of a session drives the same Chrome, which closes when the session ends.

    Not a VCR test: `FunctionModel` drives the runs and Chrome is the in-process `FakeChrome`, so nothing is recorded.
    """
    loaded = load_browser(_host())

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if 'browser_cdp' not in {tool.name for tool in info.function_tools}:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'browser'})])
        if isinstance(messages[-1].parts[-1], ToolReturnPart) and messages[-1].parts[-1].tool_name == 'browser_cdp':
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('browser_cdp', {'method': 'Page.reload'})])

    agent = Agent(FunctionModel(respond), deps_type=type(None), capabilities=loaded.capabilities)
    first = await agent.run('open the page')
    await agent.run('look again', message_history=first.all_messages())
    assert len(fake_chrome.launches) == 1
    assert fake_chrome.process.returncode is None

    await loaded.dispatch(SessionEnd(reason='exit'))
    assert fake_chrome.process.returncode is not None


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_unloading_mid_run_keeps_the_browser_until_the_run_ends(
    fake_chrome: FakeChrome, load_browser: BrowserLoader
) -> None:
    """A settings edit unloads the plugin, but a run that started with it keeps its Chrome until it ends.

    Not a VCR test: `FunctionModel` drives the run and Chrome is the in-process `FakeChrome`, so nothing is recorded.
    """
    loaded = load_browser(_host())
    returns: list[ToolReturnPart] = []

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if 'browser_cdp' not in {tool.name for tool in info.function_tools}:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'browser'})])
        last = messages[-1].parts[-1]
        if isinstance(last, ToolReturnPart) and last.tool_name == 'browser_cdp':
            returns.append(last)
            if len(returns) == 2:
                return ModelResponse(parts=[TextPart('done')])
            await loaded.dispatch(SessionEnd(reason='exit'))
            assert fake_chrome.process.returncode is None
        return ModelResponse(parts=[ToolCallPart('browser_cdp', {'method': 'Page.reload'})])

    agent = Agent(FunctionModel(respond), deps_type=type(None), capabilities=loaded.capabilities)
    assert (await agent.run('reload twice')).output == 'done'
    assert [part.outcome for part in returns] == ['success', 'success']
    assert len(fake_chrome.launches) == 1 and fake_chrome.process.returncode is not None
