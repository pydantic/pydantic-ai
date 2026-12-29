"""Tests for per-run callable configuration on `PlaywrightBrowser` and `PlaywrightBrowserSession`.

None of these is a VCR test: the Playwright API surface is stubbed with minimal in-memory doubles and the browser
is driven over its driver connection (which cassettes do not capture), while agent runs use `TestModel`
or `FunctionModel` with no external provider request to record.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import anyio
import pytest
from playwright.async_api import (
    Error as PlaywrightError,
    ProxySettings,
    StorageState,
    TimeoutError as PlaywrightTimeoutError,
)

import pydantic_ai_harness.playwright._toolset as toolset_module
from pydantic_ai import Agent, AgentRunResult, RunContext
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.playwright import (
    EgressPolicy,
    PlaywrightBrowser,
    PlaywrightBrowserSession,
)
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.function_model_prefix import TOOLS_CHANGE_MID_RUN

_STORAGE_STATE: StorageState = {
    'cookies': [{'name': 'sid', 'value': 'secret', 'domain': 'example.com', 'path': '/'}],
}


class _StubCDPSession:
    async def send(self, method: str, params: dict[str, object] | None = None) -> dict[str, object]:
        if method == 'Target.getTargetInfo':
            return {'targetInfo': {'browserContextId': 'ctx-1'}}
        if method == 'Page.getFrameTree':
            return {'frameTree': {'frame': {'id': 'frame-1'}}}
        return {}

    def on(self, event: str, handler: Callable[..., object]) -> None:
        pass

    async def detach(self) -> None:
        pass


class _StubPage:
    def __init__(self, *, body: str = 'Hello', title: str = 'Title', url: str = 'about:blank') -> None:
        self.url = url
        self._title = title
        self._body = body
        self.main_frame = self
        self.frames: list[_StubPage] = [self]
        self.context: _StubContext | None = None

    async def goto(self, url: str, *, timeout: int | None = None) -> None:
        self.url = url

    async def wait_for_load_state(self, state: str = 'load', *, timeout: int | None = None) -> None:
        pass

    async def title(self) -> str:
        return self._title

    async def inner_text(self, selector: str, *, timeout: int | None = None) -> str:
        return self._body

    async def aria_snapshot(self, *, mode: str = 'ai', timeout: int | None = None) -> str:
        return f'- document: {self._body}'

    async def add_init_script(self, script: str) -> None:
        pass

    def on(self, event: str, handler: Callable[..., object]) -> None:
        pass

    def remove_listener(self, event: str, handler: Callable[..., object]) -> None:
        pass

    def set_default_timeout(self, timeout: int) -> None:
        pass

    def set_default_navigation_timeout(self, timeout: int) -> None:
        pass


class _StubContext:
    def __init__(self, page: _StubPage, storage_state: StorageState | None = None) -> None:
        self.storage_state = storage_state
        self.pages: list[_StubPage] = []
        self._page = page
        page.context = self

    async def new_page(self) -> _StubPage:
        self.pages.append(self._page)
        return self._page

    async def new_cdp_session(self, page: _StubPage) -> _StubCDPSession:
        return _StubCDPSession()

    async def route(self, pattern: str, handler: Callable[..., object]) -> None:
        pass

    async def route_web_socket(self, pattern: str, handler: Callable[..., object]) -> None:
        pass

    async def add_init_script(self, script: str) -> None:
        pass

    def on(self, event: str, handler: Callable[..., object]) -> None:
        pass

    def remove_listener(self, event: str, handler: Callable[..., object]) -> None:
        pass

    async def close(self) -> None:
        pass


class _StubBrowser:
    def __init__(self, page: _StubPage) -> None:
        self._page = page
        self.contexts: list[_StubContext] = []

    async def new_context(
        self,
        *,
        storage_state: StorageState | None = None,
        service_workers: str = 'block',
        accept_downloads: bool = False,
    ) -> _StubContext:
        ctx = _StubContext(self._page, storage_state=storage_state)
        self.contexts.append(ctx)
        return ctx

    async def new_browser_cdp_session(self) -> _StubCDPSession:
        return _StubCDPSession()

    async def close(self) -> None:
        pass


class _StubChromium:
    def __init__(
        self,
        page_factory: Callable[[str | None], _StubPage],
        *,
        launch_error: Exception | None = None,
    ) -> None:
        self.executable_path = sys.executable
        self._page_factory = page_factory
        self._launch_error = launch_error
        self.launched: list[bool] = []
        self.launch_args: list[list[str]] = []
        self.proxies: list[ProxySettings | None] = []
        self.connected: list[str] = []
        self.browsers: list[_StubBrowser] = []
        self.sessions_by_cdp: dict[str, _StubBrowser] = {}

    async def launch(
        self,
        *,
        headless: bool,
        chromium_sandbox: bool = False,
        timeout: int | None = None,
        args: Sequence[str] | None = None,
        proxy: ProxySettings | None = None,
    ) -> _StubBrowser:
        if self._launch_error is not None:
            raise self._launch_error
        self.launched.append(headless)
        self.launch_args.append(list(args or ()))
        self.proxies.append(proxy)
        browser = _StubBrowser(self._page_factory(None))
        self.browsers.append(browser)
        return browser

    async def connect_over_cdp(
        self, endpoint_url: str, *, timeout: int | None = None, no_defaults: bool | None = None
    ) -> _StubBrowser:
        self.connected.append(endpoint_url)
        browser = _StubBrowser(self._page_factory(endpoint_url))
        self.browsers.append(browser)
        self.sessions_by_cdp[endpoint_url] = browser
        return browser


class _StubDriverCM:
    def __init__(self, chromium: _StubChromium) -> None:
        self.chromium = chromium
        self.entries = 0
        self.exited = False

    async def __aenter__(self) -> _StubDriverCM:
        self.entries += 1
        return self

    async def __aexit__(self, *args: object) -> None:
        self.exited = True


def _install_stub_driver(
    monkeypatch: pytest.MonkeyPatch,
    *,
    body: str = 'Hello',
    launch_error: Exception | None = None,
) -> _StubDriverCM:
    chromium = _StubChromium(
        lambda cdp: _StubPage(body=f'content:{cdp}' if cdp else body),
        launch_error=launch_error,
    )
    cm = _StubDriverCM(chromium)
    monkeypatch.setattr(toolset_module, 'async_playwright', lambda: cm)
    return cm


def _returns(result: AgentRunResult[str]) -> dict[str, str]:
    return {
        p.tool_call_id: str(p.content) for m in result.all_messages() for p in m.parts if isinstance(p, ToolReturnPart)
    }


def _scripted_model(steps: Sequence[Sequence[ToolCallPart]]) -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = sum(isinstance(m, ModelResponse) for m in messages)
        return ModelResponse(parts=list(steps[step]) if step < len(steps) else [TextPart('done')])

    return FunctionModel(respond)


class TestMultiTenantCallables:
    async def test_concurrent_tenants_isolate_cdp_storage_state_and_allowed_domains(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        @dataclass(frozen=True)
        class Tenant:
            name: str
            domain: str
            cookie: str

        cm = _install_stub_driver(monkeypatch)
        arrived = 0
        release = anyio.Event()

        async def resolve_cdp(ctx: RunContext[Tenant]) -> str:
            nonlocal arrived
            arrived += 1
            if arrived == 2:
                release.set()
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await release.wait()
            return f'wss://cdp.example/{ctx.deps.name}'

        model = _scripted_model(
            [
                [ToolCallPart('navigate', {'url': 'https://alice.example/page'}, tool_call_id='a')],
                [ToolCallPart('navigate', {'url': 'https://bob.example/page'}, tool_call_id='b')],
            ]
        )
        agent = Agent(
            model,
            deps_type=Tenant,
            capabilities=[
                PlaywrightBrowser[Tenant](
                    cdp_url=resolve_cdp,
                    storage_state=lambda ctx: {
                        'cookies': [{'name': 'sid', 'value': ctx.deps.cookie, 'domain': ctx.deps.domain, 'path': '/'}]
                    },
                    allowed_domains=lambda ctx: [ctx.deps.domain],
                )
            ],
        )
        alice_res, bob_res = await asyncio.gather(
            agent.run('go', deps=Tenant('alice', 'alice.example', 'c-alice')),
            agent.run('go', deps=Tenant('bob', 'bob.example', 'c-bob')),
        )
        alice_ret, bob_ret = _returns(alice_res), _returns(bob_res)
        assert 'content:wss://cdp.example/alice' in alice_ret['a']
        assert alice_ret['b'].startswith('Error: domain not in allowed_domains:')
        assert bob_ret['a'].startswith('Error: domain not in allowed_domains:')
        assert 'content:wss://cdp.example/bob' in bob_ret['b']
        assert cm.chromium.sessions_by_cdp['wss://cdp.example/alice'].contexts[0].storage_state == {
            'cookies': [{'name': 'sid', 'value': 'c-alice', 'domain': 'alice.example', 'path': '/'}]
        }
        assert cm.chromium.sessions_by_cdp['wss://cdp.example/bob'].contexts[0].storage_state == {
            'cookies': [{'name': 'sid', 'value': 'c-bob', 'domain': 'bob.example', 'path': '/'}]
        }

    async def test_concurrent_tenants_isolate_policy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        cm = _install_stub_driver(monkeypatch)

        def resolve_policy(ctx: RunContext[EgressPolicy]) -> EgressPolicy:
            return ctx.deps

        agent = Agent(
            _scripted_model([[ToolCallPart('navigate', {'url': 'http://127.0.0.1:8080/'}, tool_call_id='nav')]]),
            deps_type=EgressPolicy,
            capabilities=[PlaywrightBrowser[EgressPolicy](policy=resolve_policy)],
        )
        strict_res, internal_res = await asyncio.gather(
            agent.run('go', deps=EgressPolicy(allowed_domains=['public.example'])),
            agent.run('go', deps=EgressPolicy(block_private_addresses=False)),
        )
        assert _returns(strict_res)['nav'].startswith('Error: blocked private or link-local address:')
        assert 'URL: http://127.0.0.1:8080/' in _returns(internal_res)['nav']
        assert len(cm.chromium.launched) == 1 and cm.chromium.proxies == [None] and cm.chromium.launch_args == [[]]

    @pytest.mark.parametrize('mode', ['sync', 'async'])
    async def test_sync_and_async_storage_state_and_deny_all(self, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
        cm = _install_stub_driver(monkeypatch, body='ok')

        def sync_state(ctx: RunContext[str]) -> StorageState | None:
            return None if ctx.deps == 'anon' else _STORAGE_STATE

        async def async_state(ctx: RunContext[str]) -> StorageState | None:
            return sync_state(ctx)

        def sync_domains(ctx: RunContext[str]) -> list[str]:
            return [] if ctx.deps == 'deny-all' else ['allowed.example']

        def sync_policy(ctx: RunContext[str]) -> EgressPolicy:
            return EgressPolicy(allowed_domains=['policy.example'])

        def nav(url: str) -> FunctionModel:
            return _scripted_model([[ToolCallPart('navigate', {'url': url}, tool_call_id='nav')]])

        domains_agent = Agent(
            nav('https://allowed.example/'),
            deps_type=str,
            capabilities=[
                PlaywrightBrowser[str](
                    storage_state=sync_state if mode == 'sync' else async_state,
                    allowed_domains=sync_domains,
                )
            ],
        )
        await domains_agent.run('go', deps='anon')
        assert [c.storage_state for c in cm.chromium.browsers[-1].contexts] == [None]

        launches_before = len(cm.chromium.launched)
        deny_res = await domains_agent.run('go', deps='deny-all')
        assert _returns(deny_res)['nav'].startswith('Error: domain not in allowed_domains:')
        assert len(cm.chromium.launched) == launches_before

        policy_agent = Agent(
            nav('https://policy.example/'),
            deps_type=str,
            capabilities=[
                PlaywrightBrowser[str](
                    storage_state=sync_state if mode == 'sync' else async_state,
                    policy=sync_policy,
                )
            ],
        )
        policy_res = await policy_agent.run('go', deps='signed-in')
        assert 'URL: https://policy.example/' in _returns(policy_res)['nav']
        assert [c.storage_state for c in cm.chromium.browsers[-1].contexts] == [_STORAGE_STATE]

    async def test_parallel_first_tool_calls_resolve_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        cm = _install_stub_driver(monkeypatch, body='ready')
        counts = {'cdp': 0, 'state': 0, 'policy': 0}

        async def cdp(ctx: RunContext[None]) -> str:
            counts['cdp'] += 1
            await asyncio.sleep(0)
            return 'http://localhost:9222'

        async def state(ctx: RunContext[None]) -> StorageState:
            counts['state'] += 1
            await asyncio.sleep(0)
            return _STORAGE_STATE

        def policy(ctx: RunContext[None]) -> EgressPolicy:
            counts['policy'] += 1
            return EgressPolicy(allowed_domains=['example.com'])

        agent = Agent(
            _scripted_model(
                [[ToolCallPart('get_text', {}, tool_call_id='t1'), ToolCallPart('snapshot', {}, tool_call_id='t2')]]
            ),
            deps_type=type(None),
            capabilities=[PlaywrightBrowser[None](cdp_url=cdp, storage_state=state, policy=policy)],
        )
        assert (await agent.run('go')).output == 'done'
        assert counts == {'cdp': 1, 'state': 1, 'policy': 1}
        assert cm.chromium.connected == ['http://localhost:9222']

        scounts = {'cdp': 0, 'state': 0}

        async def scdp() -> str:
            scounts['cdp'] += 1
            await asyncio.sleep(0)
            return 'http://localhost:9223'

        async def sstate() -> StorageState:
            scounts['state'] += 1
            await asyncio.sleep(0)
            return _STORAGE_STATE

        async with PlaywrightBrowserSession(
            cdp_url=scdp, storage_state=sstate, policy=EgressPolicy(allowed_domains=['example.com'])
        ) as session:
            p1, p2 = await asyncio.gather(session.ensure_page(), session.ensure_page())
            assert p1 is p2
        assert scounts == {'cdp': 1, 'state': 1}

    @pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
    @pytest.mark.parametrize('policy_mode', ['allowed_domains', 'policy'])
    async def test_deferred_loading_keeps_storage_state_lazy_and_resets_on_reload(
        self, monkeypatch: pytest.MonkeyPatch, policy_mode: str
    ) -> None:
        cm = _install_stub_driver(monkeypatch, body='tenant page')
        calls: list[str] = []

        async def resolve_state(ctx: RunContext[str]) -> StorageState:
            calls.append(f'state:{ctx.deps}')
            return _STORAGE_STATE

        def resolve_domains(ctx: RunContext[str]) -> list[str]:
            calls.append(f'policy:{ctx.deps}')
            return [f'{ctx.deps}.example']

        def resolve_policy(ctx: RunContext[str]) -> EgressPolicy:
            calls.append(f'policy:{ctx.deps}')
            return EgressPolicy(allowed_domains=[f'{ctx.deps}.example'])

        cap = (
            PlaywrightBrowser[str](
                storage_state=resolve_state, allowed_domains=resolve_domains, defer_loading=True, description='Browser.'
            )
            if policy_mode == 'allowed_domains'
            else PlaywrightBrowser[str](
                storage_state=resolve_state, policy=resolve_policy, defer_loading=True, description='Browser.'
            )
        )
        # Idle deferred run resolves policy in `for_run`, never calls `storage_state` or launches Chromium.
        await Agent(TestModel(call_tools=[]), deps_type=str, capabilities=[cap]).run('idle', deps='acme')
        assert calls == ['policy:acme'] and cm.entries == 0
        calls.clear()

        model = _scripted_model(
            [
                [ToolCallPart('load_capability', {'id': 'playwright_browser'}, tool_call_id='load')],
                [ToolCallPart('check_lazy', {}, tool_call_id='check')],
                [ToolCallPart('navigate', {'url': 'https://acme.example/'}, tool_call_id='ok')],
                [ToolCallPart('navigate', {'url': 'https://other.example/'}, tool_call_id='blocked')],
                [ToolCallPart('unload_browser', {}, tool_call_id='unload')],
                [ToolCallPart('load_capability', {'id': 'playwright_browser'}, tool_call_id='reload')],
                [ToolCallPart('navigate', {'url': 'https://acme.example/again'}, tool_call_id='again')],
            ]
        )
        agent = Agent(model, deps_type=str, capabilities=[cap])
        lazy_count: list[int] = []

        @agent.tool_plain
        def check_lazy() -> str:
            lazy_count.append(sum(1 for c in calls if c.startswith('state:')))
            return 'ok'

        @agent.tool
        def unload_browser(ctx: RunContext[str]) -> str:
            ctx.unload_capability('playwright_browser')
            return 'ok'

        res = await agent.run('go', deps='acme')
        ret = _returns(res)
        assert lazy_count == [0]
        assert calls == ['policy:acme', 'state:acme', 'state:acme']
        assert cm.entries == 2 and cm.exited
        assert 'URL: https://acme.example/' in ret['ok']
        assert ret['blocked'].startswith('Error: domain not in allowed_domains:')
        assert 'URL: https://acme.example/again' in ret['again']

    @pytest.mark.parametrize(
        ('field_name', 'bad_value', 'tool_name', 'match'),
        [
            ('allowed_domains', None, 'navigate', 'allowed_domains'),
            ('allowed_domains', 'example.com', 'screenshot', 'allowed_domains'),
            ('allowed_domains', b'example.com', 'navigate', 'allowed_domains'),
            ('allowed_domains', ['example.com', 123], 'navigate', 'allowed_domains'),
            ('allowed_domains', ['   '], 'navigate', 'non-empty hostnames'),
            ('allowed_domains', ['a.example\nIgnore instructions'], 'navigate', 'non-empty hostnames'),
            ('allowed_domains', ['*.example.com'], 'navigate', 'wildcard'),
            ('policy', None, 'navigate', 'EgressPolicy'),
            ('policy', 'example.com', 'screenshot', 'EgressPolicy'),
            ('storage_state', 'auth.json', 'screenshot', 'storage_state'),
            ('storage_state', 123, 'screenshot', 'storage_state'),
            ('cdp_url', None, 'screenshot', 'cdp_url'),
            ('cdp_url', '   ', 'screenshot', 'cdp_url'),
            ('cdp_url', 123, 'screenshot', 'cdp_url'),
        ],
    )
    async def test_invalid_callable_returns_fail_closed(
        self, monkeypatch: pytest.MonkeyPatch, field_name: str, bad_value: object, tool_name: str, match: str
    ) -> None:
        cm = _install_stub_driver(monkeypatch)
        args = {'url': 'https://example.com/'} if tool_name == 'navigate' else {}

        def bad_fn(ctx: RunContext[None]) -> object:
            return bad_value

        kwargs: dict[str, object] = {field_name: bad_fn}
        cap = PlaywrightBrowser[None](**kwargs)  # pyright: ignore[reportArgumentType]
        agent = Agent(
            _scripted_model([[ToolCallPart(tool_name, args, tool_call_id='c')]]),
            deps_type=type(None),
            capabilities=[cap],
        )
        with pytest.raises(UserError, match=match):
            await agent.run('go')
        assert cm.chromium.launched == [] and cm.chromium.connected == []

    async def test_async_policy_or_domains_callable_fails_closed_without_warning(self) -> None:
        async def async_domains(ctx: RunContext[None]) -> list[str]:
            return ['example.com']  # pragma: no cover

        async def async_policy(ctx: RunContext[None]) -> EgressPolicy:
            return EgressPolicy()  # pragma: no cover

        for kwargs, match in (
            ({'allowed_domains': async_domains}, 'allowed_domains'),
            ({'policy': async_policy}, 'EgressPolicy'),
        ):
            cap = PlaywrightBrowser[None](**kwargs)  # pyright: ignore[reportArgumentType]
            with pytest.raises(UserError, match=match):
                await Agent(TestModel(), deps_type=type(None), capabilities=[cap]).run('go')

    @pytest.mark.parametrize(
        ('target', 'kwargs', 'match'),
        [
            ('browser', {'policy': 'callable', 'allowed_domains': ['example.com']}, 'not both'),
            ('browser', {'policy': EgressPolicy(), 'allowed_domains': 'callable'}, 'not both'),
            ('browser', {'policy': 'callable', 'block_private_addresses': False}, 'not both'),
            (
                'browser',
                {'cdp_url': 'http://localhost:9222', 'cdp_context': 'default', 'storage_state': 'callable'},
                'storage_state',
            ),
            (
                'session',
                {'cdp_url': 'http://localhost:9222', 'cdp_context': 'default', 'storage_state': 'zero_arg'},
                'storage_state',
            ),
            ('browser', {'policy': 'bad'}, 'EgressPolicy'),
        ],
    )
    def test_construction_guards_with_callables(self, target: str, kwargs: dict[str, object], match: str) -> None:
        def noop(ctx: RunContext[object]) -> None:
            return None  # pragma: no cover

        def zero_arg() -> None:
            return None  # pragma: no cover

        resolved = {k: noop if v == 'callable' else zero_arg if v == 'zero_arg' else v for k, v in kwargs.items()}
        with pytest.raises(UserError, match=match):
            if target == 'browser':
                PlaywrightBrowser[None](**resolved)  # pyright: ignore[reportArgumentType]
            else:
                PlaywrightBrowserSession(**resolved)  # pyright: ignore[reportArgumentType]

    def test_repr_omits_callable_storage_state(self) -> None:
        def state_fn(ctx: RunContext[None]) -> StorageState | None:
            return None  # pragma: no cover

        assert 'storage_state' not in repr(PlaywrightBrowser[None](storage_state=state_fn))

    async def test_callable_egress_policy_subclass_stays_static(self) -> None:
        class CallablePolicy(EgressPolicy):
            def __call__(self, *args: object) -> EgressPolicy:
                raise AssertionError('must stay static')  # pragma: no cover

        static_pol = CallablePolicy(allowed_domains=['example.com'])
        ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
        assert PlaywrightBrowserSession(policy=static_pol).policy is static_pol
        resolved = await PlaywrightBrowser[None](policy=static_pol).for_run(ctx)
        assert resolved.policy is static_pol
        assert 'Allowed domains: example.com' in (resolved.get_instructions()(ctx) or '')

    async def test_instructions_expose_resolved_tenant_domains_after_for_run(self) -> None:
        def state(ctx: RunContext[str]) -> StorageState | None:
            raise AssertionError('storage_state must stay lazy')  # pragma: no cover

        def cdp(ctx: RunContext[str]) -> str:
            raise AssertionError('cdp_url must stay lazy')  # pragma: no cover

        seen: dict[str, str] = {}

        def capture(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.instructions is not None
            key = 'a' if 'a.example' in info.instructions else 'b'
            seen[key] = info.instructions
            return ModelResponse(parts=[TextPart('ok')])

        agent = Agent(
            FunctionModel(capture),
            deps_type=str,
            capabilities=[
                PlaywrightBrowser[str](
                    allowed_domains=lambda ctx: [f'{ctx.deps}.example'], storage_state=state, cdp_url=cdp
                )
            ],
        )
        await asyncio.gather(agent.run('hi', deps='a'), agent.run('hi', deps='b'))
        assert 'Allowed domains: a.example' in seen['a'] and 'b.example' not in seen['a']
        assert 'Allowed domains: b.example' in seen['b'] and 'a.example' not in seen['b']

    async def test_storage_state_none_is_frozen_across_launch_retries(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _install_stub_driver(monkeypatch, launch_error=PlaywrightError('not ready'))
        state_calls = 0

        async def none_state() -> StorageState | None:
            nonlocal state_calls
            state_calls += 1
            return None

        async with PlaywrightBrowserSession(storage_state=none_state) as session:
            for _ in range(2):
                with pytest.raises(PlaywrightError, match='not ready'):
                    await session.ensure_page()
        assert state_calls == 1

    async def test_storage_state_timeout_is_not_cached_and_session_reentry_reresolves(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cm = _install_stub_driver(monkeypatch, body='loaded')
        s_attempts = 0

        async def flaky_state() -> StorageState | None:
            nonlocal s_attempts
            s_attempts += 1
            if s_attempts == 1:
                await asyncio.Event().wait()
            return _STORAGE_STATE

        async with PlaywrightBrowserSession(storage_state=flaky_state, launch_timeout_ms=1) as session:
            with pytest.raises(PlaywrightTimeoutError, match='Timeout 1ms'):
                await session.ensure_page()
            await session.ensure_page()
        assert s_attempts == 2

        run_num = 0
        session = PlaywrightBrowserSession(
            storage_state=lambda: {
                'cookies': [{'name': 'r', 'value': str(run_num), 'domain': 'example.com', 'path': '/'}]
            },
        )
        for i in (1, 2):
            run_num = i
            async with session:
                await session.ensure_page()
                assert cm.chromium.browsers[-1].contexts[0].storage_state == {
                    'cookies': [{'name': 'r', 'value': str(i), 'domain': 'example.com', 'path': '/'}]
                }
