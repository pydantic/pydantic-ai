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
from pydantic_ai.capabilities import Capability
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.cdp_browser import CDPBrowser, _client as client_module
from pydantic_ai_harness.permissions import PermissionDecision, PermissionMode, PermissionRequest
from pydantic_ai_pax import DEFAULT_PLUGINS
from pydantic_ai_pax.app import STOCK_PLUGINS
from pydantic_ai_pax.builtin_plugins import cdp_browser as cdp_browser_module
from pydantic_ai_pax.builtin_plugins.cdp_browser import CDPBrowserPlugin, CDPBrowserSettings, CDPBrowserSource
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import PERMISSIONS_SETTING, PluginSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import LoadedPlugin, PluginHost, SessionStart
from pydantic_ai_pax.plugins.loader import PluginLoader
from pydantic_ai_pax.runtime.permissions import approval_handler, session_permissions, unattended_only
from tests.function_model_prefix import TOOLS_CHANGE_MID_RUN
from tests.harness.cdp_browser._fake_chrome import PAGE_SESSION, FakeChrome
from tests.pax.decision_models import NAME as DECISION_MODEL_NAME, StubDecisionModel, decision_host, load_prepared

BUILTIN = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'cdp_browser')


def _loader(store: SettingsStore, builtin: Sequence[PluginSettings] = (BUILTIN,)) -> PluginLoader[None]:
    return PluginLoader(
        store=store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel()), settings=store.load()),
        builtin=builtin,
    )


def _loaded_names(loader: PluginLoader[None]) -> list[str]:
    return [entry.name for entry in loader.entries() if entry.loaded is not None]


def _host(
    settings: dict[str, JsonValue] | None = None,
    saved: list[dict[str, JsonValue]] | None = None,
    *,
    permission_mode: PermissionMode | None = 'full',
) -> PluginHost[None]:
    def read_setting(key: str) -> JsonValue:
        if key == PERMISSIONS_SETTING and permission_mode is not None:
            return permission_mode
        raise KeyError(key)

    if saved is None:
        return PluginHost[None](
            name='cdp_browser',
            console=Console(file=io.StringIO()),
            settings=settings or {},
            setting=read_setting,
        )
    return PluginHost[None](
        name='cdp_browser',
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


def _load_returns(messages: Sequence[ModelMessage]) -> list[ToolReturnPart]:
    return [
        part
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'load_capability'
    ]


def test_default_enabled_in_builtin_and_stock_plugins() -> None:
    assert BUILTIN.enabled is True
    assert BUILTIN.factory == 'pydantic_ai_pax.builtin_plugins.cdp_browser'
    assert BUILTIN in STOCK_PLUGINS


async def test_startup_succeeds_without_chrome(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _no_chrome(monkeypatch)
    loader = _loader(SettingsStore(tmp_path / 'settings.db'))
    try:
        await loader.load_all()
        assert _loaded_names(loader) == ['cdp_browser']
    finally:
        await loader.close('exit')


async def _load(host: PluginHost[None]) -> LoadedPlugin[None]:
    return await load_prepared(CDPBrowserPlugin, host)


async def test_deferred_tools_hidden_and_no_browser_launched_until_loaded(
    fake_chrome: FakeChrome,
) -> None:
    loaded = await _load(_host())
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
    _no_chrome(monkeypatch)
    loaded = await _load(_host())
    result = await Agent(
        TestModel(call_tools=[], custom_output_text='ok'), deps_type=type(None), capabilities=loaded.capabilities
    ).run('just coding')
    assert result.output == 'ok'


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_deferred_load_reveals_tool_and_launches_browser_on_use(fake_chrome: FakeChrome) -> None:
    loaded = await _load(_host())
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
    _no_chrome(monkeypatch)
    loaded = await _load(_host())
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
    missing = str(tmp_path / 'no-such-chrome')
    loaded = await _load(_host({'chrome_path': missing}))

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
    binary = tmp_path / 'custom-chrome'
    binary.write_text('')
    loaded = await _load(_host({'chrome_path': str(binary)}))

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
    missing = str(tmp_path / 'bad-env-chrome')
    monkeypatch.setenv('CHROME_PATH', missing)
    loaded = await _load(_host())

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
    _no_chrome(monkeypatch)
    loaded = await _load(_host())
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


async def test_settings_forwarded_to_cdp_browser() -> None:
    loaded = await _load(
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
    assert browser.user_data_dir is not None and str(browser.user_data_dir).endswith('chrome-profile')
    assert browser.allowed_domains == ['example.com']
    assert browser.block_private_addresses is False
    assert browser.driver is None


async def test_custom_user_data_dir_forwarded_to_cdp_browser() -> None:
    loaded = await _load(_host({'user_data_dir': '/tmp/my-chrome-profile'}))
    browsers: list[CDPBrowser[None]] = [cap for cap in loaded.capabilities if isinstance(cap, CDPBrowser)]
    [browser] = browsers
    assert browser.user_data_dir == '/tmp/my-chrome-profile'


async def test_decision_model_enables_browser_driver() -> None:
    stub = StubDecisionModel()
    host = decision_host('cdp_browser', decision_model=DECISION_MODEL_NAME, judge=stub)
    loaded = await load_prepared(CDPBrowserPlugin, host)
    browsers: list[CDPBrowser[None]] = [cap for cap in loaded.capabilities if isinstance(cap, CDPBrowser)]
    [browser] = browsers
    assert browser.defer_loading is True
    assert browser.driver is stub
    assert browser.description is not None and '`drive`' in browser.description
    assert 'drive' in browser.get_toolset().tools


async def test_broken_decision_model_keeps_raw_browser_cdp() -> None:
    buf = io.StringIO()

    async def fail_resolve(model: str) -> str:
        raise UserError(f'Missing key for {model}')

    host = PluginHost[None](
        name='cdp_browser',
        console=Console(file=buf),
        settings={},
        setting=lambda key: {'run.decision_model': DECISION_MODEL_NAME}[key],
        resolve_model=fail_resolve,
    )
    loaded = await load_prepared(CDPBrowserPlugin, host)
    browsers: list[CDPBrowser[None]] = [cap for cap in loaded.capabilities if isinstance(cap, CDPBrowser)]
    [browser] = browsers
    assert browser.driver is None
    assert list(browser.get_toolset().tools) == ['browser_cdp']
    assert 'Browser driver is off:' in buf.getvalue()


def test_settings_validation() -> None:
    with pytest.raises(ValidationError):
        CDPBrowserSettings.model_validate({'allowed_domains': []})
    with pytest.raises(ValidationError):
        CDPBrowserSettings.model_validate({'chrome_path': '   '})


def test_settings_menu_edits_and_resets_every_field() -> None:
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
        'download_chrome',
        'download_cloakbrowser',
        'cloakbrowser',
        'chrome_sandbox',
        'user_data_dir',
        'allowed_domains',
        'block_private_addresses',
    ]

    assert source.current(rows['headless']) == 'true'
    assert source.current(rows['chrome_path']) == ''
    assert source.current(rows['chrome_sandbox']) == 'true'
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
    source.apply(rows['cloakbrowser'], 'true')
    source.apply(rows['chrome_sandbox'], 'false')
    source.apply(rows['user_data_dir'], '/tmp/pax-chrome')
    source.apply(rows['allowed_domains'], 'example.com, docs.pydantic.dev')
    source.apply(rows['block_private_addresses'], 'false')

    assert source.current(rows['headless']) == 'false'
    assert source.current(rows['chrome_path']) == '/usr/bin/chromium'
    assert source.current(rows['cloakbrowser']) == 'true'
    assert source.current(rows['chrome_sandbox']) == 'false'
    assert source.current(rows['user_data_dir']) == '/tmp/pax-chrome'
    assert source.current(rows['allowed_domains']) == 'example.com, docs.pydantic.dev'
    assert source.current(rows['block_private_addresses']) == 'false'

    for row in rows.values():
        if row.key in ('download_chrome', 'download_cloakbrowser'):
            # Action rows have no stored field; reset is a safe no-op.
            assert source.reset(row) == 'Nothing to reset.'
            continue
        source.reset(row)
    assert source.settings == CDPBrowserSettings()


async def test_download_chrome_for_testing_extracts_binary(tmp_path: Path) -> None:
    import io as _io
    import zipfile

    import httpx

    from pydantic_ai_pax.builtin_plugins.chrome_download import (
        _binary_relative_path,  # pyright: ignore[reportPrivateUsage]
        chrome_for_testing_platform,
        download_chrome_for_testing,
    )

    plat = chrome_for_testing_platform()
    rel_bin = _binary_relative_path(plat)
    buf = _io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        info = zipfile.ZipInfo(rel_bin.as_posix())
        info.external_attr = 0o100755 << 16
        zf.writestr(info, b'#!/bin/sh\necho ok\n')
    zip_bytes = buf.getvalue()

    manifest = {
        'channels': {
            'Stable': {
                'version': '135.0.0.0',
                'downloads': {'chrome': [{'platform': plat, 'url': 'https://dl.example/chrome.zip'}]},
            }
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith('.json'):
            return httpx.Response(200, json=manifest)
        return httpx.Response(200, content=zip_bytes)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        binary = await download_chrome_for_testing(tmp_path, client=client, manifest_url='https://dl.example/m.json')

    assert binary == tmp_path / '135.0.0.0' / rel_bin
    assert binary.is_file()
    assert binary.read_bytes() == b'#!/bin/sh\necho ok\n'


async def test_download_cloakbrowser_extracts_binary_and_enables_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io as _io
    import tarfile

    import httpx

    from pydantic_ai_pax.builtin_plugins import chrome_download
    from pydantic_ai_pax.builtin_plugins.chrome_download import (
        _CLOAK_BUILDS,  # pyright: ignore[reportPrivateUsage]
        download_cloakbrowser,
    )

    monkeypatch.setattr(chrome_download, 'cloakbrowser_platform', lambda: 'linux-x64')
    plat = 'linux-x64'
    version, archive_name, rel_bin = _CLOAK_BUILDS[plat]
    assert archive_name.endswith('.tar.gz')
    buf = _io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tf:
        payload = b'#!/bin/sh\necho cloak\n'
        info = tarfile.TarInfo(name=rel_bin)
        info.size = len(payload)
        info.mode = 0o755
        tf.addfile(info, _io.BytesIO(payload))
    tar_bytes = buf.getvalue()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=tar_bytes)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        binary = await download_cloakbrowser(tmp_path, client=client, releases_base='https://dl.example')

    assert binary == tmp_path / version / rel_bin
    assert binary.is_file()
    assert binary.read_bytes() == b'#!/bin/sh\necho cloak\n'

    loaded = await _load(_host({'chrome_path': str(binary), 'cloakbrowser': True}))
    browsers: list[CDPBrowser[None]] = [cap for cap in loaded.capabilities if isinstance(cap, CDPBrowser)]
    [browser] = browsers
    assert any(arg.startswith('--fingerprint=') for arg in browser.extra_args)


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
@pytest.mark.parametrize(('mode', 'allowed'), [('full', True), ('auto', False), ('read-only', False), (None, False)])
async def test_permissions_hold_browser_cdp_outside_full(
    fake_chrome: FakeChrome, mode: PermissionMode | None, allowed: bool
) -> None:
    """`CDPBrowserPlugin` allows `browser_cdp` in `full` and fails closed when `auto`, `read-only`, or unset."""
    loaded = await _load(_host(permission_mode=mode))
    effective: PermissionMode = mode or 'read-only'
    perms = session_permissions(lambda: effective)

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
        capabilities=[*loaded.capabilities, *perms],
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
async def test_approval_handler_prompts_with_browser_cdp_arguments_in_auto(fake_chrome: FakeChrome) -> None:
    """When `approval_handler` is bound, held `browser_cdp` calls include full arguments (such as `expression`)."""
    loaded = await _load(_host(permission_mode='auto'))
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
