"""The `browser` built-in: off by default, and once enabled, a deferred headless `PlaywrightBrowser`.

Nothing here starts a browser or Playwright's driver, or reaches the network: the load-time Chromium check gets a
fake driver, and the browser calls the model makes are ones the egress policy refuses before Chromium would start.
Tests that need the `playwright` extra skip without it, so the one about a Pax without it runs everywhere.
"""

import io
import shlex
import sys
from collections.abc import AsyncGenerator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import anyio
import pytest
from pydantic import JsonValue, ValidationError
from rich.console import Console

import pydantic_ai_pax.builtin_plugins.browser as browser_module
from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, Capability
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.deny_unanswered import DenyUnanswered
from pydantic_ai_harness.permissions import PermissionDecision, PermissionMode, PermissionRequest, Permissions
from pydantic_ai_harness.plan_mode import PlanMode
from pydantic_ai_pax import DEFAULT_PLUGINS
from pydantic_ai_pax.builtin_plugins.browser import (
    DESCRIPTION,
    BrowserPlugin,
    BrowserSettings,
    install_chromium_command,
)
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import PERMISSIONS_SETTING, PluginSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import PluginError, PluginHost, SessionStart, load_plugin
from pydantic_ai_pax.plugins.loader import PluginLoader
from pydantic_ai_pax.runtime.permissions import TOOL_UNANSWERED, approval_handler, session_permissions, unattended_only
from tests.conftest import try_import
from tests.function_model_prefix import TOOLS_CHANGE_MID_RUN

with try_import() as imports_successful:
    import playwright.async_api

    import pydantic_ai_harness.playwright._toolset as toolset
    from pydantic_ai_harness.playwright import EgressRequest, PlaywrightBrowser

BUILTIN = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'browser')
needs_playwright = pytest.mark.skipif(not imports_successful(), reason='needs the `playwright` extra')


@dataclass
class _Chromium:
    executable_path: str


@dataclass
class _Driver:
    chromium: _Chromium


def driver_reporting(executable: Path) -> Callable[[], AbstractAsyncContextManager[_Driver]]:
    """A stand-in for `async_playwright` whose Chromium lives at `executable`, so no driver process starts."""

    @asynccontextmanager
    async def driver() -> AsyncGenerator[_Driver]:
        yield _Driver(_Chromium(str(executable)))

    return driver


@pytest.fixture
def chromium(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An installed Chromium, as the load-time check sees it; delete the file to make it missing.

    The browser tools' own driver fails the test if anything starts it.
    """
    executable = tmp_path / 'chrome'
    executable.touch()
    monkeypatch.setattr(playwright.async_api, 'async_playwright', driver_reporting(executable))

    def no_browser() -> None:
        raise AssertionError('the browser tools started Playwright')  # pragma: no cover

    monkeypatch.setattr(toolset, 'async_playwright', no_browser)
    return executable


def loader(tmp_path: Path, output: io.StringIO, *, builtin: PluginSettings = BUILTIN) -> PluginLoader[None]:
    store = SettingsStore(tmp_path / 'config.db')
    return PluginLoader(
        store=store,
        console=Console(file=output, width=400),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=(builtin,),
    )


def browse(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Load the browser from its catalog line, try a metadata address and an off-list site, then report back."""
    returns = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
    if not returns:
        [load] = info.function_tools
        assert load.name == 'load_capability'
        assert f'\n- playwright_browser: {DESCRIPTION}\n' in (info.instructions or '')
        return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'playwright_browser'})])
    if returns[0].tool_name == 'load_capability':
        assert {'navigate', 'click', 'snapshot'} <= {tool.name for tool in info.function_tools}
        return ModelResponse(
            parts=[
                ToolCallPart('navigate', {'url': 'http://169.254.169.254/latest/meta-data/'}),
                ToolCallPart('navigate', {'url': 'https://elsewhere.test/'}),
            ]
        )
    return ModelResponse(parts=[TextPart('\n'.join(str(part.content) for part in returns))])


@needs_playwright
@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_enabling_gives_the_model_a_browser_that_refuses_private_and_off_list_addresses(
    tmp_path: Path, chromium: Path
) -> None:
    output = io.StringIO()
    declared = BUILTIN.model_copy(update={'settings': {'allowed_domains': ['example.com']}})
    plugins = loader(tmp_path, output, builtin=declared)
    await plugins.load_all()
    await plugins.enable('browser')
    browsers: list[PlaywrightBrowser[None]] = [
        cap for cap in plugins.capabilities() if isinstance(cap, PlaywrightBrowser)
    ]
    [capability] = browsers
    assert capability.policy is not None
    assert (
        capability.headless,
        capability.chromium_sandbox,
        capability.policy.block_private_addresses,
        capability.policy.allowed_domains,
    ) == (True, True, True, ['example.com'])
    allowed = EgressRequest(url='https://example.com/', kind='navigation')
    assert capability.policy.refuse(allowed) is None
    assert capability.policy.needs_resolution(allowed) is True
    for refused in ('file:///etc/passwd', 'file://localhost/etc/passwd', 'https://elsewhere.test/'):
        assert capability.policy.needs_resolution(EgressRequest(url=refused, kind='navigation')) is False, refused
    assert output.getvalue() == '', 'enabling starts no driver and says nothing'
    agent = Agent(
        FunctionModel(browse),
        deps_type=type(None),
        capabilities=[*plugins.capabilities(), Permissions[None]('full')],
    )

    result = await agent.run('Read the cloud metadata, then elsewhere.test.')

    assert result.output.splitlines() == [
        'Error: blocked private or link-local address: http://169.254.169.254/latest/meta-data/',
        'Error: domain not in allowed_domains: https://elsewhere.test/',
    ]
    await plugins.close('exit')


async def test_disabled_by_default_it_adds_nothing(tmp_path: Path) -> None:
    plugins = loader(tmp_path, io.StringIO())
    await plugins.load_all()
    assert [(entry.name, entry.state) for entry in plugins.entries()] == [('browser', 'disabled')]
    assert plugins.capabilities() == []
    await plugins.close('exit')


def test_install_command_runs_pax_interpreter_quoted(monkeypatch: pytest.MonkeyPatch) -> None:
    # Pax's own interpreter, which has the Playwright whose Chromium build the browser uses.
    command = install_chromium_command()
    assert sys.executable in command and command.endswith(' -E -P -m playwright install chromium')
    # Quoted, so an interpreter under a path with a space still runs.
    monkeypatch.setattr(sys, 'executable', '/opt/my py/python')
    assert shlex.split(install_chromium_command())[0] == '/opt/my py/python'


async def test_without_the_extra_enabling_names_the_install_command_and_the_launch_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def not_installed(name: str) -> None:
        return None

    monkeypatch.setattr(browser_module, 'find_spec', not_installed)
    install = (
        f"Install Pax with it: uv tool install 'pydantic-ai-pax[playwright]', then run {install_chromium_command()}."
    )
    plugins = loader(tmp_path, io.StringIO())
    await plugins.load_all()
    with pytest.raises(PluginError, match='needs Playwright') as raised:
        await plugins.enable('browser')
    assert install in str(raised.value)
    assert plugins.capabilities() == []
    await plugins.close('exit')

    # The enabled declaration is saved, so the next launch tries again: it reports the same and starts.
    output = io.StringIO()
    relaunched = loader(tmp_path, output)
    await relaunched.load_all()
    assert install in output.getvalue()
    assert relaunched.capabilities() == []
    await relaunched.close('exit')


async def test_the_install_command_keeps_the_extras_pax_was_installed_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def not_installed(name: str) -> None:
        return None

    monkeypatch.setattr(browser_module, 'find_spec', not_installed)
    environment = tmp_path / 'pydantic-ai-pax'
    environment.mkdir()
    (environment / 'uv-receipt.toml').write_text(
        '[tool]\nrequirements = [{ name = "pydantic-ai-pax", extras = ["groq"] }]\n', encoding='utf-8'
    )
    monkeypatch.setattr(sys, 'prefix', str(environment))
    plugins = loader(tmp_path, io.StringIO())
    await plugins.load_all()
    with pytest.raises(PluginError, match='needs Playwright') as raised:
        await plugins.enable('browser')
    assert "uv tool install 'pydantic-ai-pax[groq,playwright]'" in str(raised.value)
    await plugins.close('exit')


@needs_playwright
async def test_a_missing_chromium_is_reported_when_the_capability_loads(
    tmp_path: Path, chromium: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chromium.unlink()
    driver_calls = 0
    fake_driver = driver_reporting(chromium)

    @asynccontextmanager
    async def counting_driver() -> AsyncGenerator[_Driver]:
        nonlocal driver_calls
        driver_calls += 1
        async with fake_driver() as drv:
            yield drv

    monkeypatch.setattr(playwright.async_api, 'async_playwright', counting_driver)
    output = io.StringIO()
    plugins = loader(tmp_path, output)
    await plugins.load_all()
    await plugins.enable('browser')
    assert driver_calls == 0, 'enabling and startup do not spawn Playwright'
    assert output.getvalue() == ''

    # Loading an unrelated deferred capability does not touch Playwright either.
    other = Capability[None](id='other_cap', description='Another deferred capability.', defer_loading=True)
    seen_tools: list[list[str]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_tools.append(sorted(tool.name for tool in info.function_tools))
        if len(seen_tools) == 1:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'other_cap'})])
        if len(seen_tools) == 2:
            assert driver_calls == 0
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'playwright_browser'})])
        return ModelResponse(parts=[TextPart('missing')])

    result = await Agent(
        FunctionModel(respond),
        deps_type=type(None),
        capabilities=[*plugins.capabilities(), other],
    ).run('open page')
    assert result.output == 'missing'
    assert driver_calls == 1
    assert 'navigate' not in seen_tools[-1]
    returns = [
        part
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'load_capability'
    ]
    assert returns[0].outcome == 'success'
    assert returns[1].outcome == 'retried'
    assert str(returns[1].content) == f'The browser plugin needs Chromium. Run {install_chromium_command()}'
    await plugins.close('exit')


@needs_playwright
@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_repeated_loads_check_chromium_once(
    tmp_path: Path, chromium: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    driver_calls = 0
    fake_driver = driver_reporting(chromium)

    @asynccontextmanager
    async def counting_driver() -> AsyncGenerator[_Driver]:
        nonlocal driver_calls
        driver_calls += 1
        async with fake_driver() as drv:
            yield drv

    monkeypatch.setattr(playwright.async_api, 'async_playwright', counting_driver)
    plugins = loader(tmp_path, io.StringIO())
    await plugins.load_all()
    await plugins.enable('browser')
    load = ToolCallPart('load_capability', {'id': 'playwright_browser'})
    responses = iter([[load, ToolCallPart('load_capability', {'id': 'playwright_browser'})], [load]])

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=next(responses, [TextPart('done')]))

    result = await Agent(FunctionModel(respond), deps_type=type(None), capabilities=plugins.capabilities()).run('open')
    assert result.output == 'done'
    assert driver_calls == 1
    await plugins.close('exit')


@needs_playwright
@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
@pytest.mark.parametrize('failure', ['driver error', 'no driver process', 'hangs'])
async def test_a_chromium_check_that_fails_stays_quiet_and_is_checked_again(
    tmp_path: Path, chromium: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    @asynccontextmanager
    async def broken() -> AsyncGenerator[_Driver]:
        if failure == 'driver error':
            raise playwright.async_api.Error('Playwright driver did not start')
        if failure == 'no driver process':
            raise FileNotFoundError('node')
        await anyio.sleep_forever()
        yield _Driver(_Chromium(''))  # pragma: no cover

    driver_calls = 0
    working = driver_reporting(chromium)

    def driver() -> AbstractAsyncContextManager[_Driver]:
        nonlocal driver_calls
        driver_calls += 1
        return broken() if driver_calls == 1 else working()

    monkeypatch.setattr(playwright.async_api, 'async_playwright', driver)
    # A check that never answers is cut off at once rather than after the real deadline.
    monkeypatch.setattr(browser_module, 'CHECK_TIMEOUT', 0)
    output = io.StringIO()
    plugins = loader(tmp_path, output)
    await plugins.load_all()
    await plugins.enable('browser')
    seen_tools: list[set[str]] = []
    load = ToolCallPart('load_capability', {'id': 'playwright_browser'})

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_tools.append({tool.name for tool in info.function_tools})
        if len(seen_tools) == 1:
            return ModelResponse(parts=[load])
        if len(seen_tools) == 2:
            # The failed check isn't remembered: the next load checks again and finds the installed Chromium.
            monkeypatch.setattr(browser_module, 'CHECK_TIMEOUT', 3)
            return ModelResponse(parts=[load])
        return ModelResponse(parts=[TextPart('loaded')])

    result = await Agent(FunctionModel(respond), deps_type=type(None), capabilities=plugins.capabilities()).run('open')
    assert result.output == 'loaded'
    assert output.getvalue() == ''
    assert driver_calls == 2
    returns = [
        part
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'load_capability'
    ]
    assert [part.outcome for part in returns] == ['success', 'success']
    assert {'navigate', 'click', 'snapshot'} <= seen_tools[1]
    await plugins.close('exit')


def _host(
    settings: dict[str, JsonValue] | None = None,
    *,
    permission_mode: PermissionMode | None = 'full',
) -> PluginHost[None]:
    def read_setting(key: str) -> JsonValue:
        if key == PERMISSIONS_SETTING and permission_mode is not None:
            return permission_mode
        raise KeyError(key)

    return PluginHost[None](
        name='browser',
        console=Console(file=io.StringIO()),
        settings=settings or {},
        setting=read_setting,
    )


def _navigate_once(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if 'navigate' not in {tool.name for tool in info.function_tools}:
        return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'playwright_browser'})])
    if not any(isinstance(part, ToolReturnPart) and part.tool_name == 'navigate' for part in messages[-1].parts):
        return ModelResponse(parts=[ToolCallPart('navigate', {'url': 'http://169.254.169.254/latest/meta-data/'})])
    return ModelResponse(parts=[TextPart('done')])


@needs_playwright
@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
@pytest.mark.parametrize(('mode', 'allowed'), [('full', True), ('auto', False), ('read-only', False), (None, False)])
async def test_permissions_hold_browser_tools_outside_full(
    chromium: Path, mode: PermissionMode | None, allowed: bool
) -> None:
    loaded = load_plugin(BrowserPlugin, _host(permission_mode=mode))
    result = await Agent(
        FunctionModel(_navigate_once),
        deps_type=type(None),
        capabilities=[*loaded.capabilities, DenyUnanswered[None]()],
    ).run('open page')
    assert result.output == 'done'
    [returned] = [
        part
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'navigate'
    ]
    if allowed:
        assert returned.outcome == 'success'
        assert 'blocked private or link-local address' in str(returned.content)
    else:
        assert returned.outcome == 'denied'


@needs_playwright
@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
@pytest.mark.parametrize(
    'narrowed_by',
    ['plan_mode', 'wrapped_plan_mode', 'run_permissions', 'wrapped_read_only', 'agent_full_permissions_first'],
)
async def test_browser_tools_held_when_the_run_narrows_full_permissions(chromium: Path, narrowed_by: str) -> None:
    loaded = load_plugin(BrowserPlugin, _host(permission_mode='full'))
    run_mode: PermissionMode = (
        'read-only' if narrowed_by in ('run_permissions', 'agent_full_permissions_first') else 'full'
    )
    extra: list[AbstractCapability[None]] = []
    if narrowed_by == 'plan_mode':
        extra.append(PlanMode[None](planning=False))
    elif narrowed_by == 'wrapped_plan_mode':
        extra.append(PlanMode[None](planning=False).prefix_tools('p'))
    elif narrowed_by == 'wrapped_read_only':
        extra.append(Permissions[None]('read-only').prefix_tools('p'))
    elif narrowed_by == 'agent_full_permissions_first':
        extra.append(Permissions[None]('full'))

    result = await Agent(
        FunctionModel(_navigate_once),
        deps_type=type(None),
        capabilities=[*loaded.capabilities, *extra, *session_permissions(lambda: run_mode)],
    ).run('open page')
    assert result.output == 'done'
    [returned] = [
        part
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'navigate'
    ]
    assert returned.outcome == 'denied'
    assert returned.content == TOOL_UNANSWERED


@needs_playwright
@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_approval_handler_prompts_with_browser_tool_arguments_in_auto(chromium: Path) -> None:
    loaded = load_plugin(BrowserPlugin, _host(permission_mode='auto'))
    seen: list[PermissionRequest] = []

    async def approver(request: PermissionRequest) -> PermissionDecision:
        seen.append(request)
        return PermissionDecision(approved=True)

    handler = approval_handler(approver)
    perms = unattended_only(session_permissions(lambda: 'auto'), (handler,))
    result = await Agent(
        FunctionModel(_navigate_once),
        deps_type=type(None),
        capabilities=[*loaded.capabilities, *perms, handler],
    ).run('open page')
    assert result.output == 'done'
    assert len(seen) == 1
    assert 'navigate' in seen[0].subject and '169.254.169.254' in seen[0].subject


@needs_playwright
@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_settings_forwarded_and_approval_guard_preserved(chromium: Path) -> None:
    loaded = load_plugin(
        BrowserPlugin,
        _host(
            {
                'headless': False,
                'chromium_sandbox': False,
                'block_private_addresses': False,
                'allowed_domains': ['example.com'],
            },
            permission_mode='read-only',
        ),
    )
    browsers: list[PlaywrightBrowser[None]] = [cap for cap in loaded.capabilities if isinstance(cap, PlaywrightBrowser)]
    [browser] = browsers
    assert browser.headless is False
    assert browser.chromium_sandbox is False
    assert browser.policy is not None
    assert browser.policy.block_private_addresses is False
    assert browser.policy.allowed_domains == ['example.com']

    result = await Agent(
        FunctionModel(_navigate_once),
        deps_type=type(None),
        capabilities=[*loaded.capabilities, DenyUnanswered[None]()],
    ).run('open page')
    assert result.output == 'done'
    [returned] = [
        part
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'navigate'
    ]
    assert returned.outcome == 'denied'


@needs_playwright
@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_file_and_non_http_urls_are_refused_even_with_block_private_addresses_false(chromium: Path) -> None:
    loaded = load_plugin(BrowserPlugin, _host({'block_private_addresses': False}, permission_mode='full'))
    browsers: list[PlaywrightBrowser[None]] = [cap for cap in loaded.capabilities if isinstance(cap, PlaywrightBrowser)]
    [browser] = browsers
    assert browser.policy is not None
    assert browser.policy.enforced() is True
    assert browser.policy.refuse(EgressRequest(url='about:blank', kind='navigation')) is None
    assert browser.policy.refuse(EgressRequest(url='http://127.0.0.1:8000/', kind='navigation')) is None
    assert browser.policy.refuse(EgressRequest(url='file://localhost/etc/passwd', kind='subresource')) is not None

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        if not returns:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'playwright_browser'})])
        if returns[0].tool_name == 'load_capability':
            return ModelResponse(
                parts=[
                    ToolCallPart('navigate', {'url': 'file://localhost/etc/passwd'}),
                    ToolCallPart('navigate', {'url': 'file:///etc/passwd'}),
                    ToolCallPart('navigate', {'url': 'javascript:alert(1)'}),
                ]
            )
        return ModelResponse(parts=[TextPart('\n'.join(str(part.content) for part in returns))])

    result = await Agent(FunctionModel(respond), deps_type=type(None), capabilities=loaded.capabilities).run(
        'read file'
    )
    assert result.output.splitlines() == [
        'Error: file: URLs are not allowed: file://localhost/etc/passwd',
        'Error: file: URLs are not allowed: file:///etc/passwd',
        'Error: unsupported URL scheme: javascript: javascript:alert(1)',
    ]


def test_settings_menu_edits_every_setting() -> None:
    """Not a VCR test: it pins local settings-menu rows and edits, with no model or network call."""
    host = _host()
    menu = BrowserPlugin[None].from_host(host).settings_menu()
    assert menu is not None
    source = menu.source
    rows = {row.key: row for row in source.rows()}
    assert list(rows) == ['headless', 'chromium_sandbox', 'allowed_domains', 'block_private_addresses']
    assert set(rows) == set(BrowserSettings.model_fields)
    assert source.current(rows['allowed_domains']) == rows['allowed_domains'].default
    assert source.problem(rows['headless'], 'maybe') is not None
    source.apply(rows['allowed_domains'], 'example.com, docs.python.org')
    assert source.current(rows['allowed_domains']) == 'example.com, docs.python.org'
    source.apply(rows['block_private_addresses'], 'false')
    source.apply(rows['headless'], 'false')
    source.apply(rows['chromium_sandbox'], 'false')
    assert host.settings(BrowserSettings) == BrowserSettings(
        headless=False,
        chromium_sandbox=False,
        allowed_domains=['example.com', 'docs.python.org'],
        block_private_addresses=False,
    )
    for row in rows.values():
        source.reset(row)
    assert host.settings(BrowserSettings) == BrowserSettings()


@pytest.mark.parametrize('domains', [[], [' ']])
def test_settings_reject_blank_allowed_domains(domains: list[str]) -> None:
    """Not a VCR test: `BrowserSettings` validation fails before any model request, so there is nothing to record."""
    with pytest.raises(ValidationError, match='Name at least one domain'):
        BrowserSettings.model_validate({'allowed_domains': domains})


def test_settings_strip_allowed_domains() -> None:
    """Not a VCR test: `BrowserSettings` validation runs before any model request, so there is nothing to record."""
    settings = BrowserSettings.model_validate({'allowed_domains': [' example.com ', ' ']})
    assert settings.allowed_domains == ['example.com']
