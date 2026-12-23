"""Tests for per-run callable configuration on `PlaywrightBrowser` and `PlaywrightBrowserSession`."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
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
    EgressRequest,
    PlaywrightBrowser,
    PlaywrightBrowserSession,
    PlaywrightBrowserToolset,
)
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.function_model_prefix import TOOLS_CHANGE_MID_RUN
from tests.harness.playwright.test_playwright import (
    _STORAGE_STATE,  # pyright: ignore[reportPrivateUsage]
    _ctx,  # pyright: ignore[reportPrivateUsage]
    _FakeChromium,  # pyright: ignore[reportPrivateUsage]
    _FakeDriver,  # pyright: ignore[reportPrivateUsage]
    _FakeDriverCM,  # pyright: ignore[reportPrivateUsage]
    _FakePage,  # pyright: ignore[reportPrivateUsage]
    _FakePlaywrightBrowser,  # pyright: ignore[reportPrivateUsage]
    _install_fake_driver,  # pyright: ignore[reportPrivateUsage]
    _recording_tracer,  # pyright: ignore[reportPrivateUsage]
)


class TestMultiTenantCallables:
    async def test_concurrent_tenants_isolate_cdp_url_storage_state_and_allowed_domains(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        @dataclass(frozen=True)
        class Tenant:
            name: str
            domain: str
            cookie: str

        class _PerRunChromium(_FakeChromium):
            def __init__(self) -> None:
                super().__init__(_FakePage())
                self.sessions: dict[str, tuple[_FakePlaywrightBrowser, _FakePage]] = {}

            async def connect_over_cdp(
                self, endpoint_url: str, *, timeout: int | None = None, no_defaults: bool | None = None
            ) -> _FakePlaywrightBrowser:
                self.connected.append(endpoint_url)
                page = _FakePage(title=f'Home {endpoint_url}', body=f'content:{endpoint_url}')
                browser = _FakePlaywrightBrowser(page)
                self.sessions[endpoint_url] = (browser, page)
                self.browsers.append(browser)
                return browser

        chromium = _PerRunChromium()
        cm = _FakeDriverCM(_FakeDriver(chromium))
        monkeypatch.setattr(toolset_module, 'async_playwright', lambda: cm)

        def make_barrier() -> Callable[[], Awaitable[None]]:
            arrived = 0
            release = anyio.Event()

            async def wait() -> None:
                nonlocal arrived
                arrived += 1
                if arrived == 2:
                    release.set()
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await release.wait()

            return wait

        cdp_barrier, state_barrier, domain_barrier = make_barrier(), make_barrier(), make_barrier()
        calls: dict[str, list[str]] = {'cdp_url': [], 'storage_state': [], 'allowed_domains': []}

        async def resolve_cdp(ctx: RunContext[Tenant]) -> str:
            calls['cdp_url'].append(ctx.deps.name)
            await cdp_barrier()
            return f'wss://cdp.example/{ctx.deps.name}'

        async def resolve_state(ctx: RunContext[Tenant]) -> StorageState:
            calls['storage_state'].append(ctx.deps.name)
            await state_barrier()
            return {'cookies': [{'name': 'sid', 'value': ctx.deps.cookie, 'domain': ctx.deps.domain, 'path': '/'}]}

        async def resolve_domains(ctx: RunContext[Tenant]) -> list[str]:
            calls['allowed_domains'].append(ctx.deps.name)
            await domain_barrier()
            return [ctx.deps.domain]

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            step = sum(isinstance(message, ModelResponse) for message in messages)
            if step == 0:
                return ModelResponse(
                    parts=[ToolCallPart('navigate', {'url': 'https://alice.example/page'}, tool_call_id='nav_alice')]
                )
            if step == 1:
                return ModelResponse(
                    parts=[ToolCallPart('navigate', {'url': 'https://bob.example/page'}, tool_call_id='nav_bob')]
                )
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            FunctionModel(respond),
            deps_type=Tenant,
            capabilities=[
                PlaywrightBrowser[Tenant](
                    cdp_url=resolve_cdp,
                    storage_state=resolve_state,
                    allowed_domains=resolve_domains,
                )
            ],
        )

        alice = Tenant('alice', 'alice.example', 'alice-cookie')
        bob = Tenant('bob', 'bob.example', 'bob-cookie')
        alice_result, bob_result = await asyncio.gather(
            agent.run('browse', deps=alice),
            agent.run('browse', deps=bob),
        )

        def returns_by_id(result: AgentRunResult[str]) -> dict[str, str]:
            return {
                part.tool_call_id: str(part.content)
                for message in result.all_messages()
                for part in message.parts
                if isinstance(part, ToolReturnPart)
            }

        alice_returns = returns_by_id(alice_result)
        bob_returns = returns_by_id(bob_result)

        assert 'content:wss://cdp.example/alice' in alice_returns['nav_alice']
        assert alice_returns['nav_bob'].startswith('Error: domain not in allowed_domains:')
        assert bob_returns['nav_alice'].startswith('Error: domain not in allowed_domains:')
        assert 'content:wss://cdp.example/bob' in bob_returns['nav_bob']

        alice_browser, _ = chromium.sessions['wss://cdp.example/alice']
        bob_browser, _ = chromium.sessions['wss://cdp.example/bob']
        assert [c.storage_state for c in alice_browser.contexts] == [
            {'cookies': [{'name': 'sid', 'value': 'alice-cookie', 'domain': 'alice.example', 'path': '/'}]}
        ]
        assert [c.storage_state for c in bob_browser.contexts] == [
            {'cookies': [{'name': 'sid', 'value': 'bob-cookie', 'domain': 'bob.example', 'path': '/'}]}
        ]
        assert sorted(calls['cdp_url']) == ['alice', 'bob']
        assert sorted(calls['storage_state']) == ['alice', 'bob']
        assert sorted(calls['allowed_domains']) == ['alice', 'bob']

    async def test_concurrent_tenants_isolate_policy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        @dataclass(frozen=True)
        class Tenant:
            name: str
            policy: EgressPolicy

        class _PerRunChromium(_FakeChromium):
            def __init__(self) -> None:
                super().__init__(_FakePage())

            async def launch(
                self,
                *,
                headless: bool,
                chromium_sandbox: bool = False,
                timeout: int | None = None,
                args: Sequence[str] | None = None,
                proxy: ProxySettings | None = None,
            ) -> _FakePlaywrightBrowser:
                self.launched.append(headless)
                self.launch_args.append(list(args or ()))
                self.proxies.append(proxy)
                browser = _FakePlaywrightBrowser(_FakePage(body='ok'))
                self.browsers.append(browser)
                return browser

        chromium = _PerRunChromium()
        cm = _FakeDriverCM(_FakeDriver(chromium))
        monkeypatch.setattr(toolset_module, 'async_playwright', lambda: cm)

        arrived = 0
        release = anyio.Event()
        calls: list[str] = []

        async def resolve_policy(ctx: RunContext[Tenant]) -> EgressPolicy:
            nonlocal arrived
            calls.append(ctx.deps.name)
            arrived += 1
            if arrived == 2:
                release.set()
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await release.wait()
            return ctx.deps.policy

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            step = sum(isinstance(message, ModelResponse) for message in messages)
            if step == 0:
                return ModelResponse(
                    parts=[ToolCallPart('navigate', {'url': 'http://127.0.0.1:8080/internal'}, tool_call_id='nav')]
                )
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            FunctionModel(respond),
            deps_type=Tenant,
            capabilities=[PlaywrightBrowser[Tenant](policy=resolve_policy)],
        )

        strict_tenant = Tenant('strict', EgressPolicy(allowed_domains=['public.example']))
        internal_tenant = Tenant('internal', EgressPolicy(block_private_addresses=False))
        strict_res, internal_res = await asyncio.gather(
            agent.run('browse', deps=strict_tenant),
            agent.run('browse', deps=internal_tenant),
        )

        strict_return = next(
            str(part.content)
            for message in strict_res.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        )
        internal_return = next(
            str(part.content)
            for message in internal_res.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        )

        assert strict_return.startswith('Error: blocked private or link-local address:')
        assert 'URL: http://127.0.0.1:8080/internal' in internal_return
        assert sorted(calls) == ['internal', 'strict']
        # Only the internal tenant launched a browser, and its resolved policy had `block_private_addresses=False`.
        assert len(chromium.launched) == 1
        assert chromium.proxies == [None]
        assert chromium.launch_args == [[]]

    async def test_parallel_first_tool_calls_resolve_callables_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        cm = _install_fake_driver(monkeypatch, _FakePage(body='ready'))
        counts = {'cdp_url': 0, 'storage_state': 0, 'policy': 0}

        async def resolve_cdp(ctx: RunContext[None]) -> str:
            counts['cdp_url'] += 1
            await asyncio.sleep(0)
            return 'http://localhost:9222'

        async def resolve_state(ctx: RunContext[None]) -> StorageState:
            counts['storage_state'] += 1
            await asyncio.sleep(0)
            return _STORAGE_STATE

        async def resolve_policy(ctx: RunContext[None]) -> EgressPolicy:
            counts['policy'] += 1
            await asyncio.sleep(0)
            return EgressPolicy(allowed_domains=['example.com'])

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            step = sum(isinstance(message, ModelResponse) for message in messages)
            if step == 0:
                return ModelResponse(
                    parts=[
                        ToolCallPart('get_text', {}, tool_call_id='t1'),
                        ToolCallPart('snapshot', {}, tool_call_id='t2'),
                    ]
                )
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            FunctionModel(respond),
            deps_type=type(None),
            capabilities=[
                PlaywrightBrowser[None](
                    cdp_url=resolve_cdp,
                    storage_state=resolve_state,
                    policy=resolve_policy,
                )
            ],
        )
        result = await agent.run('read in parallel')
        assert result.output == 'done'
        assert counts == {'cdp_url': 1, 'storage_state': 1, 'policy': 1}
        assert cm.driver.chromium.connected == ['http://localhost:9222']

        # Also verify direct concurrent `ensure_page()` + `decide()` on a session resolves every callable once.
        session_counts = {'cdp_url': 0, 'storage_state': 0, 'policy': 0}

        async def session_cdp() -> str:
            session_counts['cdp_url'] += 1
            await asyncio.sleep(0)
            return 'http://localhost:9223'

        async def session_state() -> StorageState:
            session_counts['storage_state'] += 1
            await asyncio.sleep(0)
            return _STORAGE_STATE

        async def session_policy() -> EgressPolicy:
            session_counts['policy'] += 1
            await asyncio.sleep(0)
            return EgressPolicy(allowed_domains=['example.com'])

        async with PlaywrightBrowserSession(
            cdp_url=session_cdp, storage_state=session_state, policy=session_policy
        ) as session:
            p1, p2, d1, d2 = await asyncio.gather(
                session.ensure_page(),
                session.ensure_page(),
                session.decide(EgressRequest(url='https://example.com/', kind='navigation')),
                session.decide(EgressRequest(url='https://other.test/', kind='navigation')),
            )
            assert p1 is p2
            assert d1 is None
            assert d2 == 'domain not in allowed_domains'
        assert session_counts == {'cdp_url': 1, 'storage_state': 1, 'policy': 1}

    @pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
    @pytest.mark.parametrize('policy_mode', ['allowed_domains', 'policy'])
    async def test_deferred_loading_resolves_callables_and_resets_on_reload(
        self, monkeypatch: pytest.MonkeyPatch, policy_mode: str
    ) -> None:
        cm = _install_fake_driver(monkeypatch, _FakePage(body='tenant page'))
        state_calls: list[str] = []
        policy_calls: list[str] = []

        async def resolve_state(ctx: RunContext[str]) -> StorageState:
            state_calls.append(ctx.deps)
            return {'cookies': [{'name': 't', 'value': ctx.deps, 'domain': 'allowed.example', 'path': '/'}]}

        async def resolve_domains(ctx: RunContext[str]) -> list[str]:
            policy_calls.append(ctx.deps)
            return [f'{ctx.deps}.example']

        async def resolve_policy(ctx: RunContext[str]) -> EgressPolicy:
            policy_calls.append(ctx.deps)
            return EgressPolicy(allowed_domains=[f'{ctx.deps}.example'])

        calls = [
            ToolCallPart('load_capability', {'id': 'playwright_browser'}, tool_call_id='load'),
            ToolCallPart('check_not_called', {}, tool_call_id='check_lazy'),
            ToolCallPart('navigate', {'url': 'https://acme.example/'}, tool_call_id='nav_ok'),
            ToolCallPart('navigate', {'url': 'https://other.example/'}, tool_call_id='nav_blocked'),
            ToolCallPart('unload_browser', {}, tool_call_id='unload'),
            ToolCallPart('load_capability', {'id': 'playwright_browser'}, tool_call_id='reload'),
            ToolCallPart('navigate', {'url': 'https://acme.example/again'}, tool_call_id='nav_reload'),
        ]

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            step = sum(isinstance(message, ModelResponse) for message in messages)
            return ModelResponse(parts=[calls[step] if step < len(calls) else TextPart('done')])

        capability = (
            PlaywrightBrowser[str](
                storage_state=resolve_state,
                allowed_domains=resolve_domains,
                defer_loading=True,
                description='A browser.',
            )
            if policy_mode == 'allowed_domains'
            else PlaywrightBrowser[str](
                storage_state=resolve_state,
                policy=resolve_policy,
                defer_loading=True,
                description='A browser.',
            )
        )
        agent = Agent(FunctionModel(respond), deps_type=str, capabilities=[capability])
        lazy_snapshot: list[tuple[int, int]] = []

        @agent.tool_plain
        def check_not_called() -> str:
            lazy_snapshot.append((len(state_calls), len(policy_calls)))
            return 'checked'

        @agent.tool
        def unload_browser(ctx: RunContext[str]) -> str:
            ctx.unload_capability('playwright_browser')
            return 'unloaded'

        result = await agent.run('go', deps='acme')
        assert result.output == 'done'
        # Neither `for_run` nor `on_activate` (`load_capability`) invokes the callables.
        assert lazy_snapshot == [(0, 0)]
        # Resolved once for the initial activation, then once again after unload + reload.
        assert state_calls == ['acme', 'acme']
        assert policy_calls == ['acme', 'acme']
        assert cm.entries == 2 and cm.exited
        returns = {
            part.tool_call_id: str(part.content)
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        }
        assert 'URL: https://acme.example/' in returns['nav_ok']
        assert returns['nav_blocked'].startswith('Error: domain not in allowed_domains:')
        assert 'URL: https://acme.example/again' in returns['nav_reload']

    @pytest.mark.parametrize('mode', ['sync', 'async'])
    async def test_sync_and_async_callables_for_storage_state_allowed_domains_and_policy(
        self, monkeypatch: pytest.MonkeyPatch, mode: str
    ) -> None:
        cm = _install_fake_driver(monkeypatch, _FakePage(body='ok'))

        def sync_state(ctx: RunContext[str]) -> StorageState | None:
            return None if ctx.deps == 'anon' else _STORAGE_STATE

        async def async_state(ctx: RunContext[str]) -> StorageState | None:
            return sync_state(ctx)

        def sync_domains(ctx: RunContext[str]) -> list[str]:
            return [] if ctx.deps == 'deny-all' else ['allowed.example']

        async def async_domains(ctx: RunContext[str]) -> list[str]:
            return sync_domains(ctx)

        def sync_policy(ctx: RunContext[str]) -> EgressPolicy:
            return EgressPolicy(allowed_domains=['policy.example'])

        async def async_policy(ctx: RunContext[str]) -> EgressPolicy:
            return sync_policy(ctx)

        def nav_model(url: str) -> FunctionModel:
            def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                step = sum(isinstance(message, ModelResponse) for message in messages)
                if step == 0:
                    return ModelResponse(parts=[ToolCallPart('navigate', {'url': url}, tool_call_id='nav')])
                return ModelResponse(parts=[TextPart('done')])

            return FunctionModel(respond)

        domains_agent = Agent(
            nav_model('https://allowed.example/'),
            deps_type=str,
            capabilities=[
                PlaywrightBrowser[str](
                    storage_state=sync_state if mode == 'sync' else async_state,
                    allowed_domains=sync_domains if mode == 'sync' else async_domains,
                )
            ],
        )
        # Returning `None` from `storage_state` is valid (no cookies loaded).
        await domains_agent.run('go', deps='anon')
        assert cm.driver.chromium.browser is not None
        assert [c.storage_state for c in cm.driver.chromium.browser.contexts] == [None]

        # Returning `[]` from `allowed_domains` is valid and denies every domain without launching a browser.
        launches_before = len(cm.driver.chromium.launched)
        deny_result = await domains_agent.run('go', deps='deny-all')
        deny_return = next(
            str(part.content)
            for message in deny_result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        )
        assert deny_return.startswith('Error: domain not in allowed_domains:')
        assert len(cm.driver.chromium.launched) == launches_before

        # `policy` callable works for both sync and async.
        policy_agent = Agent(
            nav_model('https://policy.example/'),
            deps_type=str,
            capabilities=[
                PlaywrightBrowser[str](
                    storage_state=sync_state if mode == 'sync' else async_state,
                    policy=sync_policy if mode == 'sync' else async_policy,
                )
            ],
        )
        policy_result = await policy_agent.run('go', deps='signed-in')
        policy_return = next(
            str(part.content)
            for message in policy_result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        )
        assert 'URL: https://policy.example/' in policy_return
        assert cm.driver.chromium.browser is not None
        assert [c.storage_state for c in cm.driver.chromium.browser.contexts] == [_STORAGE_STATE]

    async def test_lazy_callables_not_invoked_without_browser_calls(self, monkeypatch: pytest.MonkeyPatch) -> None:
        cm = _install_fake_driver(monkeypatch, _FakePage())
        invoked: list[str] = []

        def fail_if_called(name: str) -> Callable[[RunContext[None]], object]:
            def _fn(ctx: RunContext[None]) -> object:  # pragma: no cover
                invoked.append(name)
                return None

            return _fn

        for capability in (
            PlaywrightBrowser[None](
                cdp_url=fail_if_called('cdp_url'),  # pyright: ignore[reportArgumentType]
                storage_state=fail_if_called('storage_state'),  # pyright: ignore[reportArgumentType]
                allowed_domains=fail_if_called('allowed_domains'),  # pyright: ignore[reportArgumentType]
            ),
            PlaywrightBrowser[None](
                storage_state=fail_if_called('storage_state'),  # pyright: ignore[reportArgumentType]
                policy=fail_if_called('policy'),  # pyright: ignore[reportArgumentType]
            ),
        ):
            agent = Agent(TestModel(call_tools=[]), deps_type=type(None), capabilities=[capability])
            await agent.run('no browser needed')

        assert invoked == []
        assert cm.entries == 0

    @pytest.mark.parametrize('tool_name', ['navigate', 'screenshot'])
    @pytest.mark.parametrize(
        'bad_value',
        [None, 'example.com', b'example.com', 123, ['example.com', 123], ['*.example.com']],
    )
    async def test_allowed_domains_callable_fails_closed_without_launching_browser(
        self, monkeypatch: pytest.MonkeyPatch, tool_name: str, bad_value: object
    ) -> None:
        cm = _install_fake_driver(monkeypatch, _FakePage())

        def bad_domains(ctx: RunContext[None]) -> object:
            return bad_value

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            args = {'url': 'https://example.com/'} if tool_name == 'navigate' else {}
            return ModelResponse(parts=[ToolCallPart(tool_name, args, tool_call_id='call')])

        agent = Agent(
            FunctionModel(respond),
            deps_type=type(None),
            capabilities=[
                PlaywrightBrowser[None](allowed_domains=bad_domains)  # pyright: ignore[reportArgumentType]
            ],
        )
        with pytest.raises(UserError):
            await agent.run('browse')
        assert cm.entries == 0
        assert cm.driver.chromium.launched == []

    @pytest.mark.parametrize('tool_name', ['navigate', 'screenshot'])
    @pytest.mark.parametrize('bad_value', [None, 'example.com', ['example.com'], 42])
    async def test_policy_callable_fails_closed_without_launching_browser(
        self, monkeypatch: pytest.MonkeyPatch, tool_name: str, bad_value: object
    ) -> None:
        cm = _install_fake_driver(monkeypatch, _FakePage())

        async def bad_policy(ctx: RunContext[None]) -> object:
            return bad_value

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            args = {'url': 'https://example.com/'} if tool_name == 'navigate' else {}
            return ModelResponse(parts=[ToolCallPart(tool_name, args, tool_call_id='call')])

        agent = Agent(
            FunctionModel(respond),
            deps_type=type(None),
            capabilities=[
                PlaywrightBrowser[None](policy=bad_policy)  # pyright: ignore[reportArgumentType]
            ],
        )
        with pytest.raises(UserError, match='EgressPolicy'):
            await agent.run('browse')
        assert cm.entries == 0
        assert cm.driver.chromium.launched == []

    @pytest.mark.parametrize('bad_value', ['auth.json', ['cookie'], 123])
    async def test_storage_state_callable_invalid_return_fails_closed_without_launching_browser(
        self, monkeypatch: pytest.MonkeyPatch, bad_value: object
    ) -> None:
        cm = _install_fake_driver(monkeypatch, _FakePage())

        def bad_state(ctx: RunContext[None]) -> object:
            return bad_value

        agent = Agent(
            TestModel(call_tools=['screenshot']),
            deps_type=type(None),
            capabilities=[
                PlaywrightBrowser[None](storage_state=bad_state)  # pyright: ignore[reportArgumentType]
            ],
        )
        with pytest.raises(UserError, match='storage_state'):
            await agent.run('browse')
        assert cm.entries == 0
        assert cm.driver.chromium.launched == []

    @pytest.mark.parametrize('bad_value', [None, '', '   ', 123])
    async def test_cdp_url_callable_invalid_return_fails_closed_without_connecting(
        self, monkeypatch: pytest.MonkeyPatch, bad_value: object
    ) -> None:
        cm = _install_fake_driver(monkeypatch, _FakePage())

        def bad_cdp(ctx: RunContext[None]) -> object:
            return bad_value

        agent = Agent(
            TestModel(call_tools=['screenshot']),
            deps_type=type(None),
            capabilities=[
                PlaywrightBrowser[None](cdp_url=bad_cdp)  # pyright: ignore[reportArgumentType]
            ],
        )
        with pytest.raises(UserError, match='cdp_url'):
            await agent.run('browse')
        assert cm.exited
        assert cm.driver.chromium.connected == []

    def test_mutual_exclusion_with_callables_at_construction(self) -> None:
        def policy_fn(ctx: RunContext[None]) -> EgressPolicy:
            return EgressPolicy()  # pragma: no cover

        def domains_fn(ctx: RunContext[None]) -> list[str]:
            return ['example.com']  # pragma: no cover

        def state_fn(ctx: RunContext[None]) -> StorageState | None:
            return None  # pragma: no cover

        with pytest.raises(UserError, match='not both'):
            PlaywrightBrowser[None](policy=policy_fn, allowed_domains=['example.com'])
        with pytest.raises(UserError, match='not both'):
            PlaywrightBrowser[None](policy=policy_fn, allowed_domains=domains_fn)
        with pytest.raises(UserError, match='not both'):
            PlaywrightBrowser[None](policy=EgressPolicy(), allowed_domains=domains_fn)
        with pytest.raises(UserError, match='not both'):
            PlaywrightBrowser[None](policy=policy_fn, block_private_addresses=False)
        with pytest.raises(UserError, match='storage_state'):
            PlaywrightBrowser[None](cdp_url='http://localhost:9222', cdp_context='default', storage_state=state_fn)
        with pytest.raises(UserError, match='storage_state'):
            PlaywrightBrowserSession(cdp_url='http://localhost:9222', cdp_context='default', storage_state=lambda: None)
        with pytest.raises(UserError, match='EgressPolicy'):
            PlaywrightBrowser[None](policy='not-a-policy')  # pyright: ignore[reportArgumentType]
        with pytest.raises(UserError, match='EgressPolicy'):
            PlaywrightBrowserSession(policy='not-a-policy')  # pyright: ignore[reportArgumentType]

    def test_callable_egress_policy_subclass_is_treated_as_static_policy(self) -> None:
        called = False

        class CallablePolicy(EgressPolicy):
            def __call__(self, *args: object) -> EgressPolicy:
                nonlocal called
                called = True  # pragma: no cover
                return EgressPolicy()  # pragma: no cover

        policy = CallablePolicy(allowed_domains=['example.com'])
        assert callable(policy)
        browser = PlaywrightBrowser[None](policy=policy)
        assert browser._session.policy is policy  # pyright: ignore[reportPrivateUsage]
        text = browser.get_instructions()(_ctx())
        assert text is not None and 'Allowed domains: example.com' in text
        assert not called

    def test_get_instructions_is_cache_stable_and_never_invokes_callables(self) -> None:
        invoked: list[str] = []

        def domains_fn(ctx: RunContext[str]) -> list[str]:
            invoked.append(f'domains:{ctx.deps}')  # pragma: no cover
            return [f'{ctx.deps}.example']  # pragma: no cover

        def policy_fn(ctx: RunContext[str]) -> EgressPolicy:
            invoked.append(f'policy:{ctx.deps}')  # pragma: no cover
            return EgressPolicy(allowed_domains=[f'{ctx.deps}.example'])  # pragma: no cover

        def state_fn(ctx: RunContext[str]) -> StorageState | None:
            invoked.append(f'state:{ctx.deps}')  # pragma: no cover
            return None  # pragma: no cover

        def cdp_fn(ctx: RunContext[str]) -> str:
            invoked.append(f'cdp:{ctx.deps}')  # pragma: no cover
            return 'http://localhost:9222'  # pragma: no cover

        ctx_alice = RunContext(deps='alice', model=TestModel(), usage=RunUsage())
        ctx_bob = RunContext(deps='bob', model=TestModel(), usage=RunUsage())

        for capability in (
            PlaywrightBrowser[str](allowed_domains=domains_fn, storage_state=state_fn, cdp_url=cdp_fn),
            PlaywrightBrowser[str](policy=policy_fn, storage_state=state_fn, cdp_url=cdp_fn),
        ):
            instructions = capability.get_instructions()
            alice_text = instructions(ctx_alice)
            bob_text = instructions(ctx_bob)
            assert alice_text is not None and bob_text is not None and alice_text == bob_text
            assert 'Allowed domains: restricted by an application-defined network policy' in alice_text
            assert 'alice' not in alice_text and 'bob' not in bob_text

        # Static policy with callable `storage_state` / `cdp_url` keeps static `describe()` wording.
        static_policy_browser = PlaywrightBrowser[str](
            allowed_domains=['example.com'], storage_state=state_fn, cdp_url=cdp_fn
        )
        static_text = static_policy_browser.get_instructions()(ctx_alice)
        assert static_text is not None
        assert (
            'Allowed domains: example.com (and their subdomains) (private/internal addresses blocked).' in static_text
        )
        assert invoked == []

    async def test_storage_state_none_is_frozen_and_failures_are_not_cached(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cm = _install_fake_driver(monkeypatch, _FakePage(), launch_error=PlaywrightError('not ready'))
        state_calls = 0

        async def resolve_state() -> StorageState | None:
            nonlocal state_calls
            state_calls += 1
            return None

        async with PlaywrightBrowserSession(storage_state=resolve_state) as session:
            with pytest.raises(PlaywrightError, match='not ready'):
                await session.ensure_page()
            with pytest.raises(PlaywrightError, match='not ready'):
                await session.ensure_page()
        assert state_calls == 1
        assert cm.exited

        # A timeout during `storage_state` resolution is NOT cached, so the next call retries.
        _install_fake_driver(monkeypatch, _FakePage())
        attempts = 0

        async def flaky_state() -> StorageState | None:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                await asyncio.Event().wait()
            return _STORAGE_STATE

        async with PlaywrightBrowserSession(storage_state=flaky_state, launch_timeout_ms=1) as session:
            with pytest.raises(PlaywrightTimeoutError, match='Timeout 1ms'):
                await session.ensure_page()
            await session.ensure_page()
        assert attempts == 2

    async def test_policy_callable_timeout_in_navigate_returns_bounded_error_and_retries(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cm = _install_fake_driver(monkeypatch, _FakePage(body='loaded'))
        attempts = 0

        async def flaky_policy() -> EgressPolicy:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                await asyncio.Event().wait()
            return EgressPolicy(allowed_domains=['example.com'])

        async with PlaywrightBrowserSession(policy=flaky_policy, launch_timeout_ms=1) as session:
            toolset = PlaywrightBrowserToolset[None](session=session, navigation_timeout_ms=1)
            first = await toolset.navigate('https://example.com/')
            assert isinstance(first, str) and 'timed out' in first
            assert cm.entries == 0
            second = await toolset.navigate('https://example.com/')
            assert isinstance(second, str) and 'URL: https://example.com/' in second
        assert attempts == 2

    async def test_session_reentry_reresolves_dynamic_policy_and_storage_state(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cm = _install_fake_driver(monkeypatch, _FakePage())
        policy_calls = 0
        state_calls = 0

        def next_policy() -> EgressPolicy:
            nonlocal policy_calls
            policy_calls += 1
            return EgressPolicy(allowed_domains=[f'run{policy_calls}.example'])

        def next_state() -> StorageState:
            nonlocal state_calls
            state_calls += 1
            return {'cookies': [{'name': 'run', 'value': str(state_calls), 'domain': 'example.com', 'path': '/'}]}

        session = PlaywrightBrowserSession(policy=next_policy, storage_state=next_state)
        with pytest.raises(RuntimeError, match='not been resolved yet'):
            _ = session.policy

        async with session:
            await session.ensure_page()
            assert session.policy.allowed_domains == ['run1.example']
        async with session:
            await session.ensure_page()
            assert session.policy.allowed_domains == ['run2.example']

        assert (policy_calls, state_calls) == (2, 2)
        assert [c.storage_state for b in cm.driver.chromium.browsers for c in b.contexts] == [
            {'cookies': [{'name': 'run', 'value': '1', 'domain': 'example.com', 'path': '/'}]},
            {'cookies': [{'name': 'run', 'value': '2', 'domain': 'example.com', 'path': '/'}]},
        ]

    def test_repr_omits_callable_storage_state(self) -> None:
        def state_fn(ctx: RunContext[None]) -> StorageState | None:
            return None  # pragma: no cover

        assert 'storage_state' not in repr(PlaywrightBrowser[None](storage_state=state_fn))

    async def test_ensure_page_resolves_callable_policy_for_prepopulated_page(self) -> None:
        resolved_calls = 0

        def make_policy() -> EgressPolicy:
            nonlocal resolved_calls
            resolved_calls += 1
            return EgressPolicy(allowed_domains=['example.com'])

        session = PlaywrightBrowserSession(policy=make_policy)
        fake_page = _FakePage()
        session.page = fake_page
        page = await session.ensure_page()
        assert page is fake_page
        assert resolved_calls == 1
        assert session.policy.allowed_domains == ['example.com']

    async def test_session_policy_attribute_remains_assignable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Assigning `session.policy = ...` keeps working and overrides any callable policy across re-entry."""
        _install_fake_driver(monkeypatch, _FakePage())
        calls = 0

        def should_not_be_called() -> EgressPolicy:  # pragma: no cover
            nonlocal calls
            calls += 1
            return EgressPolicy(allowed_domains=['dynamic.example'])

        session = PlaywrightBrowserSession(policy=should_not_be_called)
        replacement = EgressPolicy(allowed_domains=['static.example'])
        session.policy = replacement
        assert session.policy is replacement
        async with session:
            await session.ensure_page()
            assert session.policy is replacement
        assert calls == 0

    async def test_navigate_records_error_span_when_policy_resolver_raises(self) -> None:
        """A policy resolver failure in `navigate` emits a `browser navigate` error span just like other tools."""
        tracer, exporter = _recording_tracer()

        def bad_policy() -> EgressPolicy:
            return None  # type: ignore[return-value]

        session = PlaywrightBrowserSession(policy=bad_policy)
        session.tracer = tracer
        toolset = PlaywrightBrowserToolset[None](session=session)

        with pytest.raises(UserError, match='`policy` callable must return an `EgressPolicy`'):
            await toolset.navigate('https://example.com/')

        (span,) = exporter.get_finished_spans()
        assert span.name == 'browser navigate'
        assert span.attributes is not None
        assert span.attributes['browser.action'] == 'navigate'
        assert span.attributes['browser.outcome'] == 'error'
        assert 'url.full' not in span.attributes
