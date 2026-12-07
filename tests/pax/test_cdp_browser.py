"""The built-in `cdp_browser` plugin: deferred `CDPBrowser` enabled by default with graceful missing-Chrome handling."""

import io
import os
import shutil
from collections.abc import AsyncGenerator, Sequence
from pathlib import Path

import pytest
from pydantic import JsonValue, ValidationError
from rich.console import Console
from websockets.asyncio.server import serve

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, Capability
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.cdp_browser import CDPBrowser, _client as client_module
from pydantic_ai_harness.deny_unanswered import DenyUnanswered
from pydantic_ai_harness.permissions import PermissionDecision, PermissionMode, PermissionRequest, Permissions
from pydantic_ai_harness.plan_mode import PlanMode
from pydantic_ai_pax import DEFAULT_PLUGINS
from pydantic_ai_pax.app import STOCK_PLUGINS
from pydantic_ai_pax.builtin_plugins import cdp_browser as cdp_browser_module
from pydantic_ai_pax.builtin_plugins.cdp_browser import CDPBrowserPlugin, CDPBrowserSettings, CDPBrowserSource
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import PERMISSIONS_SETTING, PluginSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models.decision_model import DECISION_MODEL
from pydantic_ai_pax.plugins import PluginHost, SessionStart
from pydantic_ai_pax.plugins.loader import PluginLoader
from pydantic_ai_pax.runtime.capability_guard import PluginGuard
from pydantic_ai_pax.runtime.permissions import TOOL_UNANSWERED, approval_handler, session_permissions, unattended_only
from tests.function_model_prefix import TOOLS_CHANGE_MID_RUN
from tests.harness.cdp_browser._fake_chrome import PAGE_SESSION, FakeChrome
from tests.pax.decision_models import NAME as DECISION_MODEL_NAME, StubDecisionModel, load_prepared

BUILTIN = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'cdp_browser')


def _loader(store: SettingsStore, builtin: Sequence[PluginSettings] = (BUILTIN,)) -> PluginLoader[None]:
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
    driver: Model | None = None,
) -> PluginHost[None]:
    def read_setting(key: str) -> JsonValue:
        if key == PERMISSIONS_SETTING and permission_mode is not None:
            return permission_mode
        if key == DECISION_MODEL and driver is not None:
            return DECISION_MODEL_NAME
        raise KeyError(key)

    async def resolve(model: str) -> Model | str:
        assert driver is not None and model == DECISION_MODEL_NAME
        return driver

    return PluginHost[None](
        name='cdp_browser',
        console=Console(file=io.StringIO()),
        settings=settings or {},
        save_settings=(lambda _settings: None) if saved is None else saved.append,
        setting=read_setting,
        resolve_model=resolve,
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


def _load_returns(messages: Sequence[ModelMessage]) -> list[ToolReturnPart]:
    return [
        part
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'load_capability'
    ]


def test_default_enabled_in_builtin_and_stock_plugins() -> None:
    """Not a VCR test: it checks the built-in plugin declarations, which make no model request."""
    assert BUILTIN.enabled is True
    assert BUILTIN.factory == 'pydantic_ai_pax.builtin_plugins.cdp_browser'
    assert BUILTIN in STOCK_PLUGINS


async def test_startup_succeeds_without_chrome(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Not a VCR test: loading plugins at startup makes no model request to record."""
    _no_chrome(monkeypatch)
    loader = _loader(SettingsStore(tmp_path / 'settings.db'))
    try:
        await loader.load_all()
        assert _loaded_names(loader) == ['cdp_browser']
    finally:
        await loader.close('exit')


async def test_deferred_tools_hidden_and_no_browser_launched_until_loaded(
    fake_chrome: FakeChrome,
) -> None:
    """Not a VCR test: `FunctionModel` drives the run and Chrome is the in-process `FakeChrome`, so nothing is recorded."""
    loaded = await load_prepared(CDPBrowserPlugin, _host())
    seen_tools: list[list[str]] = []
    seen_instructions: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_tools.append(sorted(tool.name for tool in info.function_tools))
        seen_instructions.append(info.instructions or '')
        return ModelResponse(parts=[TextPart('done')])

    result = await Agent(FunctionModel(respond), deps_type=type(None), capabilities=loaded.capabilities).run('hello')
    assert result.output == 'done'
    assert seen_tools == [['load_capability']]
    assert 'cdp_browser' in seen_instructions[0]
    assert 'browser_cdp' not in seen_tools[0]
    assert fake_chrome.launches == []


async def test_normal_turn_succeeds_without_chrome(monkeypatch: pytest.MonkeyPatch) -> None:
    """Not a VCR test: `TestModel` drives the run and Chrome is missing, so there is no request to record."""
    _no_chrome(monkeypatch)
    loaded = await load_prepared(CDPBrowserPlugin, _host())
    result = await Agent(
        TestModel(call_tools=[], custom_output_text='ok'), deps_type=type(None), capabilities=loaded.capabilities
    ).run('just coding')
    assert result.output == 'ok'


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_deferred_load_reveals_tool_and_launches_browser_on_use(fake_chrome: FakeChrome) -> None:
    """Not a VCR test: `FunctionModel` drives the run and Chrome is the in-process `FakeChrome`, so nothing is recorded."""
    loaded = await load_prepared(CDPBrowserPlugin, _host())
    seen_tools: list[list[str]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_tools.append(sorted(tool.name for tool in info.function_tools))
        step = len(seen_tools)
        if step == 1:
            assert fake_chrome.launches == []
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'cdp_browser'})])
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
    loaded = await load_prepared(CDPBrowserPlugin, _host())
    seen_tools: list[list[str]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_tools.append(sorted(tool.name for tool in info.function_tools))
        if len(seen_tools) == 1:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'cdp_browser'})])
        return ModelResponse(parts=[TextPart('cannot browse')])

    result = await Agent(FunctionModel(respond), deps_type=type(None), capabilities=loaded.capabilities).run(
        'open page'
    )
    assert result.output == 'cannot browse'
    assert 'browser_cdp' not in seen_tools[1]
    [returned] = _load_returns(result.all_messages())
    assert returned.outcome == 'retried'
    message = str(returned.content)
    assert 'Chrome' in message and 'CHROME_PATH' in message and '/plugins configure cdp_browser' in message


async def test_missing_configured_chrome_path_returns_error_on_load(tmp_path: Path) -> None:
    """Not a VCR test: `FunctionModel` drives the run and Chrome is missing, so there is no request to record."""
    missing = str(tmp_path / 'no-such-chrome')
    loaded = await load_prepared(CDPBrowserPlugin, _host({'chrome_path': missing}))

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'cdp_browser'})])
        return ModelResponse(parts=[TextPart('missing')])

    result = await Agent(FunctionModel(respond), deps_type=type(None), capabilities=loaded.capabilities).run(
        'open page'
    )
    assert result.output == 'missing'
    [returned] = _load_returns(result.all_messages())
    assert returned.outcome == 'retried'
    assert missing in str(returned.content)
    assert '/plugins configure cdp_browser' in str(returned.content)


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_configured_chrome_path_succeeds_when_present(tmp_path: Path, fake_chrome: FakeChrome) -> None:
    """Not a VCR test: `FunctionModel` drives the run and Chrome is the in-process `FakeChrome`, so nothing is recorded."""
    binary = tmp_path / 'custom-chrome'
    binary.write_text('')
    loaded = await load_prepared(CDPBrowserPlugin, _host({'chrome_path': str(binary)}))

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'cdp_browser'})])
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
    loaded = await load_prepared(CDPBrowserPlugin, _host())

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'cdp_browser'})])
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
    loaded = await load_prepared(CDPBrowserPlugin, _host())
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
        assert _loaded_names(loader) == ['cdp_browser']
        await loader.disable('cdp_browser')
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


async def test_settings_forwarded_to_cdp_browser(tmp_path: Path) -> None:
    """Not a VCR test: forwarding plugin settings onto `CDPBrowser` fields makes no model request to record."""
    loaded = await load_prepared(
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
    assert browser.user_data_dir is None
    assert (browser.allow_headless_override, browser.allow_keep_open) == (False, False)
    assert browser.driver is None
    assert browser.description is not None and 'browser_drive' not in browser.description
    assert list(browser.get_toolset().tools) == ['browser_cdp']

    loaded = await load_prepared(
        CDPBrowserPlugin,
        _host({'user_data_dir': '/srv/chrome-profile', 'headless_override': True, 'keep_open': True}),
    )
    browsers = [cap for cap in loaded.capabilities if isinstance(cap, CDPBrowser)]
    [browser] = browsers
    assert browser.user_data_dir == Path('/srv/chrome-profile')
    assert (browser.allow_headless_override, browser.allow_keep_open) == (True, True)

    loaded = await load_prepared(CDPBrowserPlugin, _host({'user_data_dir': 'chrome'}))
    browsers = [cap for cap in loaded.capabilities if isinstance(cap, CDPBrowser)]
    [browser] = browsers
    assert browser.user_data_dir == tmp_path / 'state' / 'pydantic-ai-pax' / 'chrome', 'kept out of the workspace'

    with pytest.raises(ValidationError, match='needs a profile directory'):
        CDPBrowserSettings(keep_open=True)


async def test_decision_model_adds_browser_drive_only_when_drive_is_on() -> None:
    """Not a VCR test: the plugin only hands `run.decision_model`'s model to `CDPBrowser`, sending no request."""
    stub = StubDecisionModel()
    loaded = await load_prepared(CDPBrowserPlugin, _host(driver=stub))
    browsers: list[CDPBrowser[None]] = [cap for cap in loaded.capabilities if isinstance(cap, CDPBrowser)]
    [browser] = browsers
    assert browser.driver is None and list(browser.get_toolset().tools) == ['browser_cdp']

    host = _host({'drive': True})
    output = io.StringIO()
    host.console = Console(file=output)
    loaded = await load_prepared(CDPBrowserPlugin, host)
    browsers = [cap for cap in loaded.capabilities if isinstance(cap, CDPBrowser)]
    [browser] = browsers
    assert browser.driver is None
    assert 'Browser driver is off: set run.decision_model with /model decision.' in output.getvalue()

    loaded = await load_prepared(CDPBrowserPlugin, _host({'drive': True}, driver=stub))
    browsers = [cap for cap in loaded.capabilities if isinstance(cap, CDPBrowser)]
    [browser] = browsers
    assert browser.driver is stub
    assert browser.description is not None and '`browser_drive`' in browser.description
    assert list(browser.get_toolset().tools) == ['browser_cdp', 'browser_drive']


async def test_a_decision_model_that_cannot_be_built_leaves_browser_cdp() -> None:
    """Not a VCR test: the model fails while it is built, before any request."""
    output = io.StringIO()

    async def unresolvable(model: str) -> str:
        raise UserError(f'No endpoint for {model}.')

    host = PluginHost[None](
        name='cdp_browser',
        console=Console(file=output),
        settings={'drive': True},
        setting={'run.decision_model': DECISION_MODEL_NAME}.__getitem__,
        resolve_model=unresolvable,
    )
    loaded = await load_prepared(CDPBrowserPlugin, host)
    browsers: list[CDPBrowser[None]] = [cap for cap in loaded.capabilities if isinstance(cap, CDPBrowser)]
    [browser] = browsers
    assert browser.driver is None and list(browser.get_toolset().tools) == ['browser_cdp']
    assert 'Browser driver is off: No endpoint for system-one:nimble.' in output.getvalue()


def test_settings_validation() -> None:
    """Not a VCR test: `CDPBrowserSettings` validation fails before any model request, so there is nothing to record."""
    with pytest.raises(ValidationError):
        CDPBrowserSettings.model_validate({'allowed_domains': []})
    with pytest.raises(ValidationError):
        CDPBrowserSettings.model_validate({'chrome_path': '   '})


def test_settings_menu_edits_and_resets_every_field() -> None:
    """Not a VCR test: the `CDPBrowserSource` menu rows are local settings UI that a recording cannot show."""
    saved: list[dict[str, JsonValue]] = []
    host = _host(saved=saved)
    plugin = CDPBrowserPlugin(host, host.settings(CDPBrowserSettings))
    menu = plugin.settings_menu()
    source = menu.source
    assert isinstance(source, CDPBrowserSource)
    rows = {row.key: row for row in source.rows()}
    assert list(rows) == [
        'headless',
        'chrome_path',
        'chrome_sandbox',
        'user_data_dir',
        'drive',
        'headless_override',
        'keep_open',
        'allowed_domains',
        'block_private_addresses',
    ]

    assert source.current(rows['headless']) == 'true'
    assert source.current(rows['chrome_path']) == ''
    assert source.current(rows['chrome_sandbox']) == 'true'
    assert source.current(rows['user_data_dir']) == ''
    assert source.current(rows['drive']) == source.current(rows['keep_open']) == 'false'
    assert source.current(rows['headless_override']) == 'false'
    assert source.current(rows['allowed_domains']) == ''
    assert source.current(rows['block_private_addresses']) == 'true'

    assert source.problem(rows['headless'], 'false') is None
    assert source.problem(rows['headless'], 'maybe') is not None
    assert source.problem(rows['chrome_path'], '   ') is not None
    assert source.problem(rows['user_data_dir'], '   ') is not None
    assert source.problem(rows['allowed_domains'], 'example.com, docs.pydantic.dev') is None
    assert source.problem(rows['allowed_domains'], ', ,') is not None

    source.apply(rows['headless'], 'false')
    source.apply(rows['chrome_path'], '/usr/bin/chromium')
    source.apply(rows['chrome_sandbox'], 'false')
    source.apply(rows['user_data_dir'], '/srv/chrome-profile')
    for key in ('drive', 'headless_override', 'keep_open'):
        source.apply(rows[key], 'true')
    source.apply(rows['allowed_domains'], 'example.com, docs.pydantic.dev')
    source.apply(rows['block_private_addresses'], 'false')

    assert source.current(rows['headless']) == 'false'
    assert source.current(rows['chrome_path']) == '/usr/bin/chromium'
    assert source.current(rows['chrome_sandbox']) == 'false'
    assert source.current(rows['user_data_dir']) == '/srv/chrome-profile'
    assert source.settings.drive and source.settings.headless_override and source.settings.keep_open
    assert source.current(rows['allowed_domains']) == 'example.com, docs.pydantic.dev'
    assert source.current(rows['block_private_addresses']) == 'false'

    assert 'needs a profile directory' in source.reset(rows['user_data_dir'])
    assert source.current(rows['user_data_dir']) == '/srv/chrome-profile'
    source.reset(rows['keep_open'])
    for row in rows.values():
        source.reset(row)
    assert source.settings == CDPBrowserSettings()
    assert 'needs a profile directory' in source.apply(rows['keep_open'], 'true')
    assert source.settings == CDPBrowserSettings()


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
@pytest.mark.parametrize(('mode', 'allowed'), [('full', True), ('auto', False), ('read-only', False), (None, False)])
async def test_permissions_hold_browser_cdp_outside_full(
    fake_chrome: FakeChrome, mode: PermissionMode | None, allowed: bool
) -> None:
    """`CDPBrowserPlugin` allows `browser_cdp` in `full` and fails closed when `auto`, `read-only`, or unset.

    Not a VCR test: `FunctionModel` drives the run and Chrome is the in-process `FakeChrome`, so nothing is recorded.
    """
    loaded = await load_prepared(CDPBrowserPlugin, _host(permission_mode=mode))

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tools = {tool.name for tool in info.function_tools}
        if 'browser_cdp' not in tools:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'cdp_browser'})])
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
@pytest.mark.parametrize(
    'narrowed_by', ['plan_mode', 'run_permissions', 'agent_full_permissions_first', 'plugin_permissions']
)
async def test_browser_cdp_held_when_the_run_narrows_full_permissions(
    fake_chrome: FakeChrome, narrowed_by: str
) -> None:
    """With `full` saved, `browser_cdp` is still held while plan mode is on or any run `Permissions` mode is narrower.

    Not a VCR test: `FunctionModel` drives the run and Chrome is the in-process `FakeChrome`, so nothing is recorded.
    """
    loaded = await load_prepared(CDPBrowserPlugin, _host(permission_mode='full'))
    run_mode: PermissionMode = 'full' if narrowed_by in ('plan_mode', 'plugin_permissions') else 'read-only'
    extra: list[AbstractCapability[None]] = []
    if narrowed_by == 'plan_mode':
        extra.append(PlanMode[None](planning=False))
    elif narrowed_by == 'agent_full_permissions_first':
        extra.append(Permissions[None]('full'))
    elif narrowed_by == 'plugin_permissions':
        extra.append(PluginGuard[None](Permissions[None]('read-only'), plugin='policy'))

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if 'browser_cdp' not in {tool.name for tool in info.function_tools}:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'cdp_browser'})])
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
async def test_approval_handler_prompts_with_browser_cdp_arguments_in_auto(fake_chrome: FakeChrome) -> None:
    """When `approval_handler` is bound, held `browser_cdp` calls include full arguments (such as `expression`).

    Not a VCR test: `FunctionModel` drives the run and Chrome is the in-process `FakeChrome`, so nothing is recorded.
    """
    loaded = await load_prepared(CDPBrowserPlugin, _host(permission_mode='auto'))
    seen: list[PermissionRequest] = []

    async def approver(request: PermissionRequest) -> PermissionDecision:
        seen.append(request)
        return PermissionDecision(approved=True)

    handler = approval_handler(approver)
    perms = unattended_only(session_permissions(lambda: 'auto'), (handler,))

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tools = {tool.name for tool in info.function_tools}
        if 'browser_cdp' not in tools:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'cdp_browser'})])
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


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
@pytest.mark.parametrize(
    ('mode', 'plan', 'outcome'),
    [('full', False, 'success'), ('auto', False, 'held'), ('read-only', False, 'refused'), ('full', True, 'refused')],
)
async def test_browser_drive_runs_in_full_held_in_auto_and_refused_when_planning(
    fake_chrome: FakeChrome, mode: PermissionMode, plan: bool, outcome: str
) -> None:
    """`browser_drive` drives the page in `full`, is held in `auto`, and is refused in read-only and plan mode.

    Not a VCR test: `FunctionModel`s drive the run and the page, against the in-process `FakeChrome`.
    """
    driver = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('The title is Example.')]))
    loaded = await load_prepared(CDPBrowserPlugin, _host({'drive': True}, permission_mode=mode, driver=driver))

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if 'browser_drive' not in {tool.name for tool in info.function_tools}:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'cdp_browser'})])
        if not any(
            isinstance(part, ToolReturnPart) and part.tool_name == 'browser_drive' for part in messages[-1].parts
        ):
            return ModelResponse(parts=[ToolCallPart('browser_drive', {'goal': 'read the title'})])
        return ModelResponse(parts=[TextPart('done')])

    extra: list[AbstractCapability[None]] = [PlanMode[None](planning=False)] if plan else []
    result = await Agent(
        FunctionModel(respond),
        deps_type=type(None),
        capabilities=[*loaded.capabilities, *extra, *session_permissions(lambda: mode), DenyUnanswered[None]()],
    ).run('read the page title')
    assert result.output == 'done'
    [returned] = [
        part
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'browser_drive'
    ]
    assert returned.outcome == ('success' if outcome == 'success' else 'denied')
    assert (returned.content == TOOL_UNANSWERED) == (outcome == 'held')
    assert ('off in plan and read-only modes' in str(returned.content)) == (outcome == 'refused')
    assert len(fake_chrome.launches) == (outcome == 'success')
