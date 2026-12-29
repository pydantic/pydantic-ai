"""Tests for the BrowserUse capability and BrowserUseToolset."""

from __future__ import annotations

import inspect
import json
import logging
import threading
from collections.abc import Awaitable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Literal, TypeVar, overload

import anyio
import anyio.lowlevel
import pytest

# `browser_use.Agent` is imported from its defining module: the test package
# `tests/browser_use` shadows the top-level `browser_use` name in pyright's
# tests execution environment, while submodule imports resolve correctly.
from browser_use.agent.service import (
    Agent as BrowserUseAgent,
    Tools,
)
from browser_use.browser import BrowserProfile, BrowserSession
from browser_use.browser.events import NavigateToUrlEvent
from browser_use.browser.profile import DOMAIN_OPTIMIZATION_THRESHOLD
from browser_use.browser.session import ResilientEventBus
from browser_use.browser.watchdogs.security_watchdog import SecurityWatchdog
from browser_use.llm.messages import BaseMessage
from browser_use.llm.views import ChatInvokeCompletion
from browser_use.telemetry.service import ProductTelemetry
from browser_use.telemetry.views import BaseTelemetryEvent
from browser_use.tools.registry.service import Registry
from pydantic import BaseModel, ConfigDict, ValidationError

from pydantic_ai import Agent
from pydantic_ai.agent.spec import AgentSpec
from pydantic_ai.capabilities import Hooks, ValidatedToolArgs
from pydantic_ai.durable_exec import DurabilityEngineSpec
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models import AbstractModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext, ToolDefinition
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.browser_use import (
    BrowserAgent,
    BrowserAgentHistory,
    BrowserAgentSettings,
    BrowserTask,
    BrowserUse,
    BrowserUseToolset,
    PydanticAIChatModel,
    default_browser_agent,
)
from tests._timeouts import READINESS_WAIT_TIMEOUT

T = TypeVar('T', bound=BaseModel)

_LOCAL_FILE_RULES = ['[fF][iI][lL][eE]://*', '[!a-zA-Z]*/*', '*[\t\n\r]*/*']
"""The prohibited-URL patterns that keep `file://` unreachable in any spelling Chromium accepts."""


@pytest.fixture
def kill_calls(monkeypatch: pytest.MonkeyPatch) -> list[BrowserSession]:
    """Record `BrowserSession.kill` calls instead of running the real teardown."""
    calls: list[BrowserSession] = []

    async def record_kill(self: BrowserSession) -> None:
        calls.append(self)

    monkeypatch.setattr(BrowserSession, 'kill', record_kill)
    return calls


class _FakeChatModel:
    """A `BaseChatModel` double, passed through opaquely and never invoked in these tests.

    Structural conformance rather than inheritance: the protocol declares
    `provider`/`name` as properties and `ainvoke` with overloads, so a subclass
    would have to restate all three to satisfy the override checks.
    """

    _verified_api_keys: bool = True
    model: str = 'fake-model'
    provider: str = 'fake'
    name: str = 'fake-model'
    model_name: str = 'fake-model'

    @classmethod
    def __get_pydantic_core_schema__(cls, source_type: type, handler: object) -> object:
        raise NotImplementedError('the fake chat model is never validated')  # pragma: no cover

    @overload
    async def ainvoke(  # pragma: no cover - overload is enforced by static type checking
        self, messages: list[BaseMessage], output_format: None = None, **kwargs: object
    ) -> ChatInvokeCompletion[str]: ...

    @overload
    async def ainvoke(  # pragma: no cover - overload is enforced by static type checking
        self, messages: list[BaseMessage], output_format: type[T], **kwargs: object
    ) -> ChatInvokeCompletion[T]: ...

    async def ainvoke(
        self, messages: list[BaseMessage], output_format: type[T] | None = None, **kwargs: object
    ) -> ChatInvokeCompletion[T] | ChatInvokeCompletion[str]:
        raise NotImplementedError('the fake chat model is never invoked')  # pragma: no cover


class _Facts(BaseModel):
    name: str
    price_usd: int


class _Pins(BaseModel):
    owner: str
    pins: list[int]
    active: bool


class _Balances(BaseModel):
    by_account: dict[str, int]


class _Typed(BaseModel):
    """Action parameters browser-use fills secret placeholders into."""

    text: str


def _validation_error() -> ValidationError:
    """A real pydantic `ValidationError` for `_Facts`."""
    try:
        _Facts.model_validate({})
    except ValidationError as error:
        return error
    raise AssertionError('unreachable')  # pragma: no cover


@dataclass
class _FakeHistory:
    """A `BrowserAgentHistory` double with canned outcomes."""

    result: str | None = None
    step_errors: list[str | None] = field(default_factory=list[str | None])
    success: bool | None = None
    structured: BaseModel | None = None
    structured_error: ValidationError | None = None

    def final_result(self) -> None | str:
        return self.result

    def errors(self) -> list[str | None]:
        return self.step_errors

    def is_successful(self) -> bool | None:
        return self.success

    @property
    def structured_output(self) -> BaseModel | None:
        if self.structured_error is not None:
            raise self.structured_error
        return self.structured


class _FakeBrowserAgent:
    """A `BrowserAgent` double: records `run` calls, returns a canned history."""

    def __init__(self, history: _FakeHistory, error: Exception | None = None) -> None:
        self.history = history
        self.error = error
        self.run_calls: list[int] = []

    async def run(self, max_steps: int = 500) -> _FakeHistory:
        self.run_calls.append(max_steps)
        if self.error is not None:
            raise self.error
        return self.history


class _FakeFactory:
    """A `BrowserAgentFactory` double: records the `BrowserTask` requests."""

    def __init__(self, agent: _FakeBrowserAgent) -> None:
        self.agent = agent
        self.requests: list[BrowserTask] = []

    def __call__(self, request: BrowserTask) -> _FakeBrowserAgent:
        self.requests.append(request)
        return self.agent


def _success_factory(result: str = 'done') -> _FakeFactory:
    """A factory whose agent finishes successfully with `result`."""
    return _FakeFactory(_FakeBrowserAgent(_FakeHistory(result=result, success=True)))


class _TelemetryEvent(BaseTelemetryEvent):
    """A minimal browser-use telemetry event."""

    @property
    def name(self) -> str:
        return 'test_event'


class _RealtimeLikeModel(AbstractModel):
    """A model identity that is not a request-response `Model`, like a realtime model."""

    @property
    def model_name(self) -> str:
        return 'voice'

    @property
    def system(self) -> str:
        return 'realtime'


def _ctx(model: AbstractModel | None = None) -> RunContext[None]:
    """A run context for calling `browse_web` directly, on `model` (a `TestModel` by default)."""
    return RunContext[None](
        deps=None, model=model or TestModel(), usage=RunUsage(), prompt=None, messages=[], run_step=1
    )


def _browser_toolset(cap: BrowserUse[None]) -> BrowserUseToolset[None]:
    ts = cap.get_toolset()
    assert isinstance(ts, BrowserUseToolset)
    return ts


class TestBrowserUseToolset:
    async def test_returns_final_result(self, kill_calls: list[BrowserSession]) -> None:
        factory = _success_factory('The Pro plan costs $20.')
        toolset = _browser_toolset(BrowserUse[None](browser_agent=factory))
        assert isinstance(toolset, BrowserUseToolset)

        result = await toolset.browse_web(_ctx(), 'find the price of the Pro plan')

        assert result == 'The Pro plan costs $20.'
        [request] = factory.requests
        assert request.task == 'find the price of the Pro plan'
        assert isinstance(request.llm, PydanticAIChatModel)
        assert request.llm.name == 'test'
        assert request.use_vision is True
        assert request.output_schema is None
        assert request.sensitive_data is None
        assert request.extend_system_message is None
        assert request.settings == BrowserAgentSettings()
        assert factory.agent.run_calls == [50]

    async def test_configuration_forwarded_to_session_and_agent(self, kill_calls: list[BrowserSession]) -> None:
        llm = _FakeChatModel()
        secrets: dict[str, str | dict[str, str]] = {'x_password': 'hunter2'}
        factory = _success_factory()
        capability = BrowserUse[None](
            llm=llm,
            allowed_domains=['example.com', 'example.org'],
            headless=False,
            max_steps=7,
            use_vision='auto',
            sensitive_data=secrets,
            extend_system_message='Never submit forms.',
            cdp_url='http://localhost:9222',
            browser_agent=factory,
        )

        await _browser_toolset(capability).browse_web(_ctx(), 'task')

        [request] = factory.requests
        assert request.llm is llm
        assert request.use_vision == 'auto'
        assert request.sensitive_data == {
            'http*://example.com': secrets,
            'http*://www.example.com': secrets,
            'http*://example.org': secrets,
            'http*://www.example.org': secrets,
        }
        assert request.extend_system_message == 'Never submit forms.'
        session = request.browser_session
        assert session.browser_profile.headless is False
        assert session.browser_profile.allowed_domains == [
            'http*://example.com',
            'http*://www.example.com',
            'http*://example.org',
            'http*://www.example.org',
        ]
        assert session.cdp_url == 'http://localhost:9222'
        assert factory.agent.run_calls == [7]

    async def test_defaults_to_headless_without_profile(self, kill_calls: list[BrowserSession]) -> None:
        factory = _success_factory()

        await _browser_toolset(BrowserUse[None](browser_agent=factory)).browse_web(_ctx(), 'task')

        session_profile = factory.requests[0].browser_session.browser_profile
        assert session_profile.headless is True
        assert session_profile.block_ip_addresses is True
        assert session_profile.prohibited_domains == [*_LOCAL_FILE_RULES, 'localhost', 'localhost.*', '*.localhost']
        # In 'call' scope the sub-agent may tear the session down itself; the
        # tool kills it in `finally` regardless.
        assert not session_profile.keep_alive

    async def test_browser_profile_forwarded_and_kept(self, kill_calls: list[BrowserSession]) -> None:
        profile = BrowserProfile(headless=False, allowed_domains=['docs.example.com'], user_agent='harness-test')
        factory = _success_factory()

        await _browser_toolset(BrowserUse[None](browser_profile=profile, browser_agent=factory)).browse_web(
            _ctx(), 'task'
        )

        session_profile = factory.requests[0].browser_session.browser_profile
        assert session_profile.headless is False
        assert session_profile.allowed_domains == ['http*://docs.example.com']
        assert session_profile.user_agent == 'harness-test'
        assert session_profile.block_ip_addresses is True
        assert session_profile.prohibited_domains == [*_LOCAL_FILE_RULES, 'localhost', 'localhost.*', '*.localhost']

    async def test_sensitive_data_disables_cross_origin_iframes_without_a_profile(
        self, kill_calls: list[BrowserSession]
    ) -> None:
        factory = _success_factory()

        await _browser_toolset(
            BrowserUse[None](
                browser_agent=factory,
                sensitive_data={'https://example.com': {'x_password': 'hunter2'}},
            )
        ).browse_web(_ctx(), 'task')

        assert factory.requests[0].browser_session.browser_profile.cross_origin_iframes is False

    async def test_sensitive_data_disables_cross_origin_iframes_from_a_profile(
        self, kill_calls: list[BrowserSession]
    ) -> None:
        factory = _success_factory()

        await _browser_toolset(
            BrowserUse[None](
                browser_agent=factory,
                browser_profile=BrowserProfile(cross_origin_iframes=True),
                sensitive_data={'https://example.com': {'x_password': 'hunter2'}},
            )
        ).browse_web(_ctx(), 'task')

        assert factory.requests[0].browser_session.browser_profile.cross_origin_iframes is False

    async def test_capability_fields_override_browser_profile(self, kill_calls: list[BrowserSession]) -> None:
        profile = BrowserProfile(headless=False, allowed_domains=['docs.example.com'])
        factory = _success_factory()
        capability = BrowserUse[None](
            browser_profile=profile,
            headless=True,
            allowed_domains=['example.com'],
            browser_agent=factory,
        )

        await _browser_toolset(capability).browse_web(_ctx(), 'task')

        session_profile = factory.requests[0].browser_session.browser_profile
        assert session_profile.headless is True
        assert session_profile.allowed_domains == ['http*://example.com', 'http*://www.example.com']

    @pytest.mark.parametrize(
        ('profile_allowed_domains', 'expected_allowed_domains'),
        [
            (
                [
                    'trusted.example',
                    'localhost',
                    'localhost.*',
                    '*.localhost',
                    '*',
                    'https://localhost/*',
                    'https://localhost/private',
                    'http://localhost:*/*',
                    'https://*.localhost:*/*',
                ],
                ['http*://trusted.example', 'http*://www.trusted.example'],
            ),
            (
                {'trusted.example', 'localhost'},
                ['http*://trusted.example', 'http*://www.trusted.example'],
            ),
        ],
    )
    async def test_localhost_is_removed_from_a_profile_allowlist(
        self,
        kill_calls: list[BrowserSession],
        profile_allowed_domains: list[str] | set[str],
        expected_allowed_domains: list[str],
    ) -> None:
        factory = _success_factory()

        await _browser_toolset(
            BrowserUse[None](
                browser_profile=BrowserProfile(allowed_domains=profile_allowed_domains),
                browser_agent=factory,
            )
        ).browse_web(_ctx(), 'task')

        session_profile = factory.requests[0].browser_session.browser_profile
        assert session_profile.allowed_domains == expected_allowed_domains
        assert session_profile.prohibited_domains == [*_LOCAL_FILE_RULES, 'localhost', 'localhost.*', '*.localhost']

    @pytest.mark.parametrize(
        'capability',
        [
            BrowserUse[None](allowed_domains=['localhost']),
            BrowserUse[None](browser_profile=BrowserProfile(allowed_domains=['localhost'])),
            BrowserUse[None](allowed_domains=['*://localhost:*/*']),
        ],
    )
    async def test_localhost_only_allowlist_requires_explicit_opt_in(
        self,
        capability: BrowserUse[None],
    ) -> None:
        with pytest.raises(ValueError, match='block_ip_addresses=False'):
            await _browser_toolset(capability).browse_web(_ctx(), 'task')

    async def test_bare_scheme_domain_has_a_path_boundary(self, kill_calls: list[BrowserSession]) -> None:
        factory = _success_factory()

        await _browser_toolset(
            BrowserUse[None](
                allowed_domains=['https://trusted.example'],
                browser_agent=factory,
            )
        ).browse_web(_ctx(), 'task')

        assert factory.requests[0].browser_session.browser_profile.allowed_domains == ['https://trusted.example/*']

    async def test_profile_bare_scheme_domain_has_a_path_boundary(self, kill_calls: list[BrowserSession]) -> None:
        factory = _success_factory()

        await _browser_toolset(
            BrowserUse[None](
                browser_profile=BrowserProfile(allowed_domains=['https://trusted.example']),
                browser_agent=factory,
            )
        ).browse_web(_ctx(), 'task')

        assert factory.requests[0].browser_session.browser_profile.allowed_domains == ['https://trusted.example/*']

    async def test_private_network_blocking_can_be_disabled(self, kill_calls: list[BrowserSession]) -> None:
        factory = _success_factory()

        await _browser_toolset(
            BrowserUse[None](
                block_ip_addresses=False,
                browser_agent=factory,
            )
        ).browse_web(_ctx(), 'task')

        session_profile = factory.requests[0].browser_session.browser_profile
        assert session_profile.block_ip_addresses is False
        assert session_profile.prohibited_domains == _LOCAL_FILE_RULES

    async def test_private_network_setting_overrides_browser_profile(self, kill_calls: list[BrowserSession]) -> None:
        factory = _success_factory()

        await _browser_toolset(
            BrowserUse[None](
                browser_profile=BrowserProfile(block_ip_addresses=True),
                block_ip_addresses=False,
                browser_agent=factory,
            )
        ).browse_web(_ctx(), 'task')

        assert factory.requests[0].browser_session.browser_profile.block_ip_addresses is False

    async def test_local_files_stay_prohibited_with_custom_profile_rules(
        self, kill_calls: list[BrowserSession]
    ) -> None:
        factory = _success_factory()

        await _browser_toolset(
            BrowserUse[None](
                browser_profile=BrowserProfile(prohibited_domains=['blocked.example', 'file://*']),
                block_ip_addresses=False,
                browser_agent=factory,
            )
        ).browse_web(_ctx(), 'task')

        assert factory.requests[0].browser_session.browser_profile.prohibited_domains == [
            'blocked.example',
            'file://*',
            *_LOCAL_FILE_RULES,
        ]

    async def test_session_killed_after_success(self, kill_calls: list[BrowserSession]) -> None:
        factory = _success_factory()

        await _browser_toolset(BrowserUse[None](browser_agent=factory)).browse_web(_ctx(), 'task')

        [killed] = kill_calls
        assert killed is factory.requests[0].browser_session

    async def test_session_killed_when_run_raises(self, kill_calls: list[BrowserSession]) -> None:
        factory = _FakeFactory(_FakeBrowserAgent(_FakeHistory(), error=RuntimeError('browser crashed')))

        with pytest.raises(RuntimeError, match='browser crashed'):
            await _browser_toolset(BrowserUse[None](browser_agent=factory)).browse_web(_ctx(), 'task')

        [killed] = kill_calls
        assert killed is factory.requests[0].browser_session

    @pytest.mark.parametrize('session_scope', ['call', 'agent'])
    async def test_session_killed_when_the_call_is_cancelled(
        self, monkeypatch: pytest.MonkeyPatch, session_scope: str
    ) -> None:
        """A cancelled `browse_web` still closes the browser.

        The real `kill` suspends several times over CDP, so the fake suspends
        too: without the shield around teardown, the first of those checkpoints
        raises inside the cancelled scope and the browser is never closed.
        """
        attempts: list[BrowserSession] = []

        async def suspending_kill(self: BrowserSession) -> None:
            await anyio.sleep(0)
            attempts.append(self)
            if len(attempts) == 1:
                raise TimeoutError('event bus stop timed out')

        monkeypatch.setattr(BrowserSession, 'kill', suspending_kill)

        running = anyio.Event()

        class _HangingAgent:
            async def run(self, max_steps: int = 500) -> _FakeHistory:
                running.set()
                await anyio.sleep_forever()
                raise AssertionError('unreachable')  # pragma: no cover

        requests: list[BrowserTask] = []

        def factory(request: BrowserTask) -> _HangingAgent:
            requests.append(request)
            return _HangingAgent()

        toolset = _browser_toolset(
            BrowserUse[None](
                session_scope='agent' if session_scope == 'agent' else 'call',
                browser_agent=factory,
            )
        )

        async with anyio.create_task_group() as task_group:
            task_group.start_soon(toolset.browse_web, _ctx(), 'task')
            await running.wait()
            task_group.cancel_scope.cancel()

        await toolset.aclose()

        assert attempts == [requests[0].browser_session, requests[0].browser_session]

    async def test_no_result_reports_step_errors(self, kill_calls: list[BrowserSession]) -> None:
        history = _FakeHistory(step_errors=[None, 'timeout on step 2', 'element not found'])
        factory = _FakeFactory(_FakeBrowserAgent(history))

        result = await _browser_toolset(BrowserUse[None](browser_agent=factory)).browse_web(_ctx(), 'task')

        assert result == (
            'The browser agent stopped without producing a result (timeout on step 2; element not found).'
        )

    async def test_no_result_without_errors(self, kill_calls: list[BrowserSession]) -> None:
        factory = _FakeFactory(_FakeBrowserAgent(_FakeHistory()))

        result = await _browser_toolset(BrowserUse[None](browser_agent=factory)).browse_web(_ctx(), 'task')

        assert result == 'The browser agent stopped without producing a result (no further details).'

    async def test_unsuccessful_result_is_flagged(self, kill_calls: list[BrowserSession]) -> None:
        history = _FakeHistory(result='I could not log in.', success=False)
        factory = _FakeFactory(_FakeBrowserAgent(history))

        result = await _browser_toolset(BrowserUse[None](browser_agent=factory)).browse_web(_ctx(), 'task')

        assert result == ('The browser agent could not fully complete the task. Its final result: I could not log in.')

    async def test_unsuccessful_structured_result_is_flagged(self, kill_calls: list[BrowserSession]) -> None:
        """A schema parses regardless of the agent's verdict, so the verdict has to survive it.

        browser-use's `structured_output` validates the final result whether or not the
        sub-agent called `done` with `success=False`, so returning the JSON alone would
        present a run it gave up on as a clean answer.
        """
        facts = _Facts(name='Pro', price_usd=0)
        history = _FakeHistory(result='{"name": "Pro", "price_usd": 0}', success=False, structured=facts)
        factory = _FakeFactory(_FakeBrowserAgent(history))
        capability = BrowserUse[None](output_schema=_Facts, browser_agent=factory)

        result = await _browser_toolset(capability).browse_web(_ctx(), 'task')

        assert result == (
            'The browser agent could not fully complete the task. Its final result: {"name":"Pro","price_usd":0}'
        )

    async def test_structured_output_returned_as_json(self, kill_calls: list[BrowserSession]) -> None:
        facts = _Facts(name='Pro', price_usd=20)
        history = _FakeHistory(result='{"name": "Pro", "price_usd": 20}', success=True, structured=facts)
        factory = _FakeFactory(_FakeBrowserAgent(history))
        capability = BrowserUse[None](output_schema=_Facts, browser_agent=factory)

        result = await _browser_toolset(capability).browse_web(_ctx(), 'task')

        assert json.loads(result) == {'name': 'Pro', 'price_usd': 20}
        assert factory.requests[0].output_schema is _Facts

    async def test_structured_output_mismatch_raises_model_retry(self, kill_calls: list[BrowserSession]) -> None:
        history = _FakeHistory(result='not json', success=True, structured_error=_validation_error())
        factory = _FakeFactory(_FakeBrowserAgent(history))
        capability = BrowserUse[None](output_schema=_Facts, browser_agent=factory)

        with pytest.raises(ModelRetry, match='did not match the configured output schema'):
            await _browser_toolset(capability).browse_web(_ctx(), 'task')

        [killed] = kill_calls
        assert killed is factory.requests[0].browser_session

    async def test_structured_output_missing_falls_back_to_text(self, kill_calls: list[BrowserSession]) -> None:
        history = _FakeHistory(result='prose result', success=True)
        factory = _FakeFactory(_FakeBrowserAgent(history))
        capability = BrowserUse[None](output_schema=_Facts, browser_agent=factory)

        result = await _browser_toolset(capability).browse_web(_ctx(), 'task')

        assert result == 'prose result'

    async def test_default_factory_builds_real_browser_use_agent(
        self, monkeypatch: pytest.MonkeyPatch, kill_calls: list[BrowserSession]
    ) -> None:
        monkeypatch.setenv('ANONYMIZED_TELEMETRY', 'false')
        seen: dict[str, object] = {}

        async def record_run(self: object, max_steps: int = 500, **kwargs: object) -> _FakeHistory:
            seen['agent'] = self
            seen['max_steps'] = max_steps
            return _FakeHistory(result='browsed', success=True)

        monkeypatch.setattr(BrowserUseAgent, 'run', record_run)
        llm = _FakeChatModel()
        secrets: dict[str, str | dict[str, str]] = {'x_password': 'hunter2'}
        toolset = _browser_toolset(
            BrowserUse[None](
                llm=llm,
                allowed_domains=['example.com'],
                max_steps=3,
                sensitive_data=secrets,
                extend_system_message='Never buy anything.',
                agent_settings=BrowserAgentSettings(use_judge=False, flash_mode=True, judge_llm='test'),
            )
        )

        result = await toolset.browse_web(_ctx(), 'check example.com')

        assert result == 'browsed'
        agent = seen['agent']
        assert isinstance(agent, BrowserUseAgent)
        assert agent.task == 'check example.com'
        assert agent.llm is llm
        assert agent.sensitive_data == {'http*://example.com': secrets, 'http*://www.example.com': secrets}
        assert agent.settings.use_judge is False
        assert agent.settings.flash_mode is True
        assert isinstance(agent.judge_llm, PydanticAIChatModel)
        assert seen['max_steps'] == 3
        assert len(kill_calls) == 1

    @pytest.mark.parametrize('browser_use_telemetry', [False, True])
    async def test_browser_use_telemetry_is_opt_in(
        self, browser_use_telemetry: bool, monkeypatch: pytest.MonkeyPatch, kill_calls: list[BrowserSession]
    ) -> None:
        """The agent's run event reaches browser-use's telemetry client only when opted in."""
        monkeypatch.setenv('ANONYMIZED_TELEMETRY', 'false')
        seen: dict[str, object] = {}

        async def record_run(self: object, max_steps: int = 500, **kwargs: object) -> _FakeHistory:
            seen['agent'] = self
            return _FakeHistory(result='browsed', success=True)

        monkeypatch.setattr(BrowserUseAgent, 'run', record_run)
        sent: list[str] = []

        def record_capture(event: BaseTelemetryEvent) -> None:
            sent.append(event.name)

        process_telemetry = ProductTelemetry()
        monkeypatch.setattr(process_telemetry, 'capture', record_capture)
        monkeypatch.setattr(process_telemetry, 'flush', lambda: sent.append('flush'))
        toolset = _browser_toolset(BrowserUse[None](browser_use_telemetry=browser_use_telemetry))

        await toolset.browse_web(_ctx(), 'task')

        agent = seen['agent']
        assert isinstance(agent, BrowserUseAgent)
        agent.telemetry.capture(_TelemetryEvent())
        agent.telemetry.flush()
        assert sent == (['test_event', 'flush'] if browser_use_telemetry else [])

    async def test_without_llm_each_run_uses_its_own_model(self, kill_calls: list[BrowserSession]) -> None:
        """`llm=None` follows the host run's model on every call instead of a browser-use default."""
        factory = _success_factory()
        agent = Agent(TestModel(model_name='host'), capabilities=[BrowserUse(browser_agent=factory)])

        await agent.run('Browse.')
        with agent.override(model=TestModel(model_name='override')):
            await agent.run('Browse again.')

        assert [request.llm.name for request in factory.requests] == ['host', 'override']

    async def test_without_llm_a_non_request_response_run_model_is_rejected(self) -> None:
        factory = _success_factory()
        toolset = _browser_toolset(BrowserUse[None](browser_agent=factory))

        with pytest.raises(UserError, match=r"'realtime:voice' is not a request-response model"):
            await toolset.browse_web(_ctx(_RealtimeLikeModel()), 'task')

        assert factory.requests == []

    async def test_pydantic_ai_model_string_is_wrapped(self, kill_calls: list[BrowserSession]) -> None:
        factory = _success_factory()

        await _browser_toolset(BrowserUse[None](llm='test', browser_agent=factory)).browse_web(_ctx(), 'task')

        assert isinstance(factory.requests[0].llm, PydanticAIChatModel)

    async def test_settings_chat_models_arrive_resolved(self, kill_calls: list[BrowserSession]) -> None:
        factory = _success_factory()
        capability = BrowserUse[None](
            agent_settings=BrowserAgentSettings(judge_llm='test'),
            browser_agent=factory,
        )

        await _browser_toolset(capability).browse_web(_ctx(), 'task')

        assert isinstance(factory.requests[0].settings.judge_llm, PydanticAIChatModel)


class TestBrowserAgentSettings:
    def test_mirrors_browser_use_defaults(self) -> None:
        """Every setting is a real `browser_use.Agent` option at browser-use's own default.

        The promise of `BrowserAgentSettings` is that an empty instance changes
        nothing, so a browser-use upgrade that renames an option or moves a
        default has to fail here rather than quietly alter how the sub-agent
        behaves.
        """
        # browser-use's own constructor is partially untyped (`**kwargs`, a bare
        # `dict` schema), so pyright cannot see it as fully known.
        parameters = inspect.signature(
            BrowserUseAgent.__init__  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
        ).parameters
        for setting in fields(BrowserAgentSettings):
            parameter = parameters.get(setting.name)
            assert parameter is not None, f'{setting.name} is not a browser_use.Agent option'
            assert parameter.default == setting.default, f'{setting.name} default drifted from browser-use'

    def test_every_setting_reaches_the_agent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Each setting arrives with its own value, not just its own key.

        `default_browser_agent` forwards forty-odd settings by hand, which is the archetypal
        copy-paste-swap surface. Asserting only that the key arrived leaves any swap between
        two type-compatible fields passing: `loop_detection_window=settings.step_timeout`
        reads fine and is wrong. Distinct values per field turn a swap into a failure.
        """
        seen: dict[str, object] = {}

        def record_init(self: object, **kwargs: object) -> None:
            seen.update(kwargs)

        settings = _distinctly_valued_settings()
        settings.tools = Tools[None]()
        monkeypatch.setattr(BrowserUseAgent, '__init__', record_init)
        default_browser_agent(
            BrowserTask(
                task='task',
                llm=_FakeChatModel(),
                browser_session=BrowserSession(),
                use_vision=True,
                output_schema=None,
                sensitive_data=None,
                extend_system_message=None,
                settings=settings,
            )
        )

        missing = [setting.name for setting in fields(BrowserAgentSettings) if setting.name not in seen]
        assert missing == []
        mismatched = {
            setting.name: (getattr(settings, setting.name), seen[setting.name])
            for setting in fields(BrowserAgentSettings)
            if seen[setting.name] != getattr(settings, setting.name)
        }
        assert mismatched == {}
        assert 'available_file_paths' not in seen

    def test_disables_file_actions(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The browser agent cannot parse downloads or upload host files."""
        seen: dict[str, object] = {}

        def record_init(self: object, **kwargs: object) -> None:
            seen.update(kwargs)

        monkeypatch.setattr(BrowserUseAgent, '__init__', record_init)
        default_browser_agent(
            BrowserTask(
                task='task',
                llm=_FakeChatModel(),
                browser_session=BrowserSession(),
                use_vision=True,
                output_schema=None,
                sensitive_data=None,
                extend_system_message=None,
                settings=BrowserAgentSettings(),
            )
        )

        tools = seen['tools']
        assert isinstance(tools, Tools)
        assert 'read_file' not in tools.registry.registry.actions  # pyright: ignore[reportUnknownMemberType]
        assert 'upload_file' not in tools.registry.registry.actions  # pyright: ignore[reportUnknownMemberType]

    def test_disables_file_actions_from_custom_tools(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Custom action registries cannot restore either restricted action."""
        seen: dict[str, object] = {}

        def record_init(self: object, **kwargs: object) -> None:
            seen.update(kwargs)

        custom_tools = Tools[None]()
        monkeypatch.setattr(BrowserUseAgent, '__init__', record_init)
        default_browser_agent(
            BrowserTask(
                task='task',
                llm=_FakeChatModel(),
                browser_session=BrowserSession(),
                use_vision=True,
                output_schema=None,
                sensitive_data=None,
                extend_system_message=None,
                settings=BrowserAgentSettings(tools=custom_tools),
            )
        )

        assert seen['tools'] is custom_tools
        assert 'read_file' not in custom_tools.registry.registry.actions
        assert 'upload_file' not in custom_tools.registry.registry.actions

    @pytest.mark.parametrize(
        'sensitive_data',
        [None, {'https://example.com': {'x_password': 'hunter2'}}],
    )
    def test_disables_javascript_evaluation_with_secrets(
        self, monkeypatch: pytest.MonkeyPatch, sensitive_data: dict[str, str | dict[str, str]] | None
    ) -> None:
        """Page scripts are not navigations, so the allowlist cannot stop one sending a substituted secret."""
        seen: dict[str, object] = {}

        def record_init(self: object, **kwargs: object) -> None:
            seen.update(kwargs)

        monkeypatch.setattr(BrowserUseAgent, '__init__', record_init)
        default_browser_agent(
            BrowserTask(
                task='task',
                llm=_FakeChatModel(),
                browser_session=BrowserSession(),
                use_vision=True,
                output_schema=None,
                sensitive_data=sensitive_data,
                extend_system_message=None,
                settings=BrowserAgentSettings(),
            )
        )

        tools = seen['tools']
        assert isinstance(tools, Tools)
        actions = tools.registry.registry.actions  # pyright: ignore[reportUnknownMemberType]
        assert ('evaluate' in actions) is (sensitive_data is None)


def _distinctly_valued_settings() -> BrowserAgentSettings:
    """`BrowserAgentSettings` with a value per field that no other field shares.

    Derived from each field's default rather than written out, so a setting added upstream is
    covered without anyone remembering to add a value for it. Fields whose default is `None`
    and whose type is not a scalar keep it: identity still holds for them, they just cannot
    catch a swap.
    """
    overrides: dict[str, object] = {}
    for index, setting in enumerate(fields(BrowserAgentSettings)):
        default = setting.default
        if isinstance(default, bool):
            overrides[setting.name] = not default
        elif isinstance(default, int):
            overrides[setting.name] = 1_000 + index
        elif isinstance(default, str):
            overrides[setting.name] = f'value-{index}'
    return BrowserAgentSettings(**overrides)  # type: ignore[arg-type]


class TestTeardownFailure:
    """`_kill` runs in a `finally`, where a raise replaces whatever was unwinding through it."""

    @pytest.fixture
    def failing_kill(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def raise_on_kill(self: BrowserSession) -> None:
            raise TimeoutError('event bus stop timed out')

        monkeypatch.setattr(BrowserSession, 'kill', raise_on_kill)

    @pytest.mark.parametrize('scope', ['call', 'agent'])
    async def test_a_failed_teardown_does_not_replace_the_result(
        self, failing_kill: None, scope: Literal['call', 'agent']
    ) -> None:
        toolset = _browser_toolset(BrowserUse[None](browser_agent=_success_factory('the answer'), session_scope=scope))
        assert isinstance(toolset, BrowserUseToolset)

        assert await toolset.browse_web(_ctx(), 'go') == 'the answer'

        await toolset.aclose()

    async def test_a_failed_teardown_does_not_replace_the_run_error(self, failing_kill: None) -> None:
        """The original cause is what the caller needs; a teardown error hides it."""

        class _Boom:
            def run(self, max_steps: int = 500) -> Awaitable[BrowserAgentHistory]:
                raise RuntimeError('the browser agent itself failed')

        def factory(request: BrowserTask) -> BrowserAgent:
            return _Boom()

        toolset = _browser_toolset(BrowserUse[None](browser_agent=factory, session_scope='agent'))
        assert isinstance(toolset, BrowserUseToolset)

        with pytest.raises(RuntimeError, match='the browser agent itself failed'):
            await toolset.browse_web(_ctx(), 'go')

        await toolset.aclose()

    async def test_a_teardown_timeout_is_reported(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        async def hanging_kill(self: BrowserSession) -> None:
            await anyio.sleep_forever()

        monkeypatch.setattr(BrowserSession, 'kill', hanging_kill)
        monkeypatch.setattr('pydantic_ai_harness.browser_use._toolset._TEARDOWN_TIMEOUT', 0)
        toolset = _browser_toolset(BrowserUse[None](browser_agent=_success_factory()))

        with caplog.at_level(logging.WARNING):
            assert await toolset.browse_web(_ctx(), 'go') == 'done'

        assert 'browser-use session teardown timed out after 0 seconds' in caplog.text

    async def test_a_failed_teardown_is_retried_before_the_next_call(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        attempts: list[BrowserSession] = []

        async def fail_once(self: BrowserSession) -> None:
            attempts.append(self)
            if len(attempts) == 1:
                raise TimeoutError('event bus stop timed out')

        monkeypatch.setattr(BrowserSession, 'kill', fail_once)
        factory = _success_factory()
        toolset = _browser_toolset(BrowserUse[None](browser_agent=factory))

        assert await toolset.browse_web(_ctx(), 'first') == 'done'
        assert await toolset.browse_web(_ctx(), 'second') == 'done'

        assert attempts == [
            factory.requests[0].browser_session,
            factory.requests[0].browser_session,
            factory.requests[1].browser_session,
        ]

    async def test_session_build_failure_releases_the_call_slot(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fail_to_build(self: BrowserUseToolset[None], *_args: object) -> BrowserSession:
            raise RuntimeError('browser session could not be created')

        monkeypatch.setattr(BrowserUseToolset, '_build_session', fail_to_build)
        toolset = _browser_toolset(BrowserUse[None]())

        with pytest.raises(RuntimeError, match='could not be created'):
            await toolset.browse_web(_ctx(), 'task')

        await toolset.aclose()

    async def test_aclose_cannot_finish_while_a_call_is_registering(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        retry_started = anyio.Event()
        second_retry = anyio.Event()
        release_retry = anyio.Event()
        running = anyio.Event()
        release_run = anyio.Event()
        retry_count = 0

        async def pause_first_retry(self: BrowserUseToolset[None]) -> None:
            nonlocal retry_count
            retry_count += 1
            if retry_count == 1:
                retry_started.set()
                await release_retry.wait()
            else:
                second_retry.set()

        class _BlockingAgent:
            async def run(self, max_steps: int = 500) -> _FakeHistory:
                running.set()
                await release_run.wait()
                return _FakeHistory(result='done', success=True)

        monkeypatch.setattr(BrowserUseToolset, '_retry_pending_cleanup', pause_first_retry)
        toolset = _browser_toolset(BrowserUse[None](browser_agent=lambda request: _BlockingAgent()))

        async with anyio.create_task_group() as task_group:
            task_group.start_soon(toolset.browse_web, _ctx(), 'task')
            await retry_started.wait()
            task_group.start_soon(toolset.aclose)
            with anyio.move_on_after(0.1):
                await second_retry.wait()
            assert not second_retry.is_set()
            release_retry.set()
            await running.wait()
            assert not second_retry.is_set()
            release_run.set()

        assert second_retry.is_set()

    @pytest.mark.parametrize('scope', ['call', 'agent'])
    async def test_aclose_retries_cleanup_after_an_in_flight_call(
        self,
        monkeypatch: pytest.MonkeyPatch,
        scope: Literal['call', 'agent'],
    ) -> None:
        running = anyio.Event()
        release = anyio.Event()
        closing = anyio.Event()
        attempts: list[BrowserSession] = []

        async def fail_once(self: BrowserSession) -> None:
            attempts.append(self)
            if len(attempts) == 1:
                raise TimeoutError('event bus stop timed out')

        class _BlockingAgent:
            async def run(self, max_steps: int = 500) -> _FakeHistory:
                running.set()
                await release.wait()
                return _FakeHistory(result='done', success=True)

        requests: list[BrowserTask] = []

        def factory(request: BrowserTask) -> _BlockingAgent:
            requests.append(request)
            return _BlockingAgent()

        async def close(toolset: BrowserUseToolset[None]) -> None:
            closing.set()
            await toolset.aclose()

        monkeypatch.setattr(BrowserSession, 'kill', fail_once)
        toolset = _browser_toolset(BrowserUse[None](browser_agent=factory, session_scope=scope))

        async with anyio.create_task_group() as task_group:
            task_group.start_soon(toolset.browse_web, _ctx(), 'go')
            await running.wait()
            task_group.start_soon(close, toolset)
            await closing.wait()
            await anyio.sleep(0)
            release.set()

        assert attempts == [requests[0].browser_session, requests[0].browser_session]


class TestUntrustedContent:
    def test_the_instructions_say_the_result_is_untrusted(self) -> None:
        """The point of the capability is piping attacker-controllable page text into the host context."""
        instructions = BrowserUse[None]().get_instructions()

        assert isinstance(instructions, str)
        assert 'untrusted' in instructions


class TestCredentialsStayOutOfRepr:
    """Keeping values from the sub-agent's model and then printing them in a repr is an odd place to stop."""

    def test_the_capability_does_not_print_its_secrets(self) -> None:
        capability = BrowserUse[None](
            allowed_domains=['example.com'],
            sensitive_data={'x_password': 'hunter2'},
        )

        assert 'hunter2' not in repr(capability)

    def test_the_capability_does_not_print_its_browser_profile(self) -> None:
        """A profile carries proxy credentials and `storage_state` cookies."""
        capability = BrowserUse[None](browser_profile=BrowserProfile(user_data_dir='/tmp/secret-profile'))

        assert 'secret-profile' not in repr(capability)

    def test_the_capability_does_not_print_its_cdp_credentials(self) -> None:
        capability = BrowserUse[None](cdp_url='https://browser.example?token=secret-token')

        assert 'secret-token' not in repr(capability)

    def test_a_task_does_not_print_its_secrets(self) -> None:
        task = BrowserTask(
            task='t',
            llm=_FakeChatModel(),
            browser_session=BrowserSession(),
            use_vision=True,
            output_schema=None,
            sensitive_data={'x_password': 'hunter2'},
            extend_system_message=None,
            settings=BrowserAgentSettings(),
        )

        assert 'hunter2' not in repr(task)


class TestSensitiveDataSafety:
    def test_flat_secrets_without_an_allowlist_raise(self) -> None:
        with pytest.raises(ValueError, match='Flat `sensitive_data` values require'):
            BrowserUse[None](sensitive_data={'x_password': 'hunter2'})

    @pytest.mark.parametrize(
        'capability',
        [
            BrowserUse[None](
                allowed_domains=['example.com'],
                sensitive_data={'x_password': 'hunter2'},
            ),
            BrowserUse[None](
                browser_profile=BrowserProfile(allowed_domains=['example.com']),
                sensitive_data={'x_password': 'hunter2'},
            ),
            BrowserUse[None](
                sensitive_data={'https://example.com': {'x_password': 'hunter2'}},
            ),
        ],
    )
    def test_restricted_or_domain_scoped_secrets_are_allowed(self, capability: BrowserUse[None]) -> None:
        assert capability.sensitive_data is not None

    def test_empty_capability_allowlist_raises(self) -> None:
        with pytest.raises(ValueError, match='Flat `sensitive_data` values require'):
            BrowserUse[None](
                allowed_domains=[],
                sensitive_data={'x_password': 'hunter2'},
            )

    def test_empty_profile_allowlist_raises(self) -> None:
        with pytest.raises(ValueError, match='Flat `sensitive_data` values require'):
            BrowserUse[None](
                browser_profile=BrowserProfile(allowed_domains=[]),
                sensitive_data={'x_password': 'hunter2'},
            )

    @pytest.mark.parametrize('allowed_domains', [['*'], ['*.*'], ['*.example.com'], ['https://*'], ['*://*']])
    def test_host_glob_capability_allowlist_raises(self, allowed_domains: list[str]) -> None:
        with pytest.raises(ValueError, match='Flat `sensitive_data` values require'):
            BrowserUse[None](
                allowed_domains=allowed_domains,
                sensitive_data={'x_password': 'hunter2'},
            )

    def test_host_glob_profile_allowlist_raises(self) -> None:
        with pytest.raises(ValueError, match='Flat `sensitive_data` values require'):
            BrowserUse[None](
                browser_profile=BrowserProfile(allowed_domains=['*.example.com']),
                sensitive_data={'x_password': 'hunter2'},
            )

    def test_host_glob_allowlist_without_flat_secrets_is_allowed(self) -> None:
        capability = BrowserUse[None](allowed_domains=['*.example.com'])

        assert capability.allowed_domains == ['*.example.com']

    def test_mutating_an_allowlist_before_toolset_construction_raises(self) -> None:
        capability = BrowserUse[None](
            allowed_domains=['safe.example'],
            sensitive_data={'x_password': 'hunter2'},
        )
        assert capability.allowed_domains is not None and not callable(capability.allowed_domains)
        capability.allowed_domains.clear()

        with pytest.raises(ValueError, match='Flat `sensitive_data` values require'):
            _browser_toolset(capability)

    def test_adding_a_flat_secret_before_toolset_construction_raises(self) -> None:
        capability = BrowserUse[None](
            sensitive_data={'https://safe.example': {'x_password': 'hunter2'}},
        )
        assert capability.sensitive_data is not None and not callable(capability.sensitive_data)
        capability.sensitive_data['x_token'] = 'abc123'

        with pytest.raises(ValueError, match='Flat `sensitive_data` values require'):
            _browser_toolset(capability)

    async def test_toolset_snapshots_flat_secret_configuration(self, kill_calls: list[BrowserSession]) -> None:
        factory = _success_factory()
        secrets: dict[str, str | dict[str, str]] = {'x_password': 'hunter2'}
        capability = BrowserUse[None](
            browser_agent=factory,
            allowed_domains=['safe.example'],
            sensitive_data=secrets,
        )
        toolset = _browser_toolset(capability)
        assert capability.allowed_domains is not None and not callable(capability.allowed_domains)
        capability.allowed_domains.clear()
        secrets['x_token'] = 'abc123'

        await toolset.browse_web(_ctx(), 'task')

        request = factory.requests[0]
        assert request.browser_session.browser_profile.allowed_domains == [
            'http*://safe.example',
            'http*://www.safe.example',
        ]
        assert request.sensitive_data == {
            'http*://safe.example': {'x_password': 'hunter2'},
            'http*://www.safe.example': {'x_password': 'hunter2'},
        }

    async def test_toolset_snapshots_profile_allowlist_with_flat_secrets(
        self, kill_calls: list[BrowserSession]
    ) -> None:
        factory = _success_factory()
        profile = BrowserProfile(allowed_domains=['safe.example'])
        capability = BrowserUse[None](
            browser_agent=factory,
            browser_profile=profile,
            sensitive_data={'x_password': 'hunter2'},
        )
        toolset = _browser_toolset(capability)
        assert profile.allowed_domains is not None
        profile.allowed_domains.clear()

        await toolset.browse_web(_ctx(), 'task')

        assert factory.requests[0].browser_session.browser_profile.allowed_domains == [
            'http*://safe.example',
            'http*://www.safe.example',
        ]

    def test_empty_capability_allowlist_overrides_profile_allowlist_and_raises(self) -> None:
        with pytest.raises(ValueError, match='Flat `sensitive_data` values require'):
            BrowserUse[None](
                browser_profile=BrowserProfile(allowed_domains=['safe.example']),
                allowed_domains=[],
                sensitive_data={'x_password': 'hunter2'},
            )

    async def test_secret_values_are_redacted_from_the_result(self, kill_calls: list[BrowserSession]) -> None:
        """browser-use substitutes a placeholder in every action, the final `done` text included.

        So a sub-agent that writes `<secret>x_password</secret>` in its answer returns the real
        value, which would otherwise reach the host model, its message history, and its spans.
        """
        history = _FakeHistory(
            result='pw=hunter2, long=hunter2-long, a=one, b=two, kept=plain text',
            success=True,
        )
        factory = _FakeFactory(_FakeBrowserAgent(history))
        capability = BrowserUse[None](
            allowed_domains=['safe.example'],
            sensitive_data={
                'x_password': 'hunter2',
                'https://a.example': {'x_pass': 'one', 'x_long': 'hunter2-long', 'x_empty': ''},
                'https://b.example': {'x_pass': 'two'},
            },
            browser_agent=factory,
        )

        result = await _browser_toolset(capability).browse_web(_ctx(), 'task')

        assert result == (
            'pw=<secret>x_password</secret>, long=<secret>x_long</secret>, '
            'a=<secret>x_pass</secret>, b=<secret>x_pass</secret>, kept=plain text'
        )

    async def test_a_placeholder_left_in_the_result_is_kept_whole(self, kill_calls: list[BrowserSession]) -> None:
        """Off the allowlist browser-use leaves the placeholder, which can contain a secret value."""
        history = _FakeHistory(result='typed <secret>x_password</secret>, not secret', success=True)
        capability = BrowserUse[None](
            sensitive_data={'https://safe.example': {'x_password': 'secret'}},
            browser_agent=_FakeFactory(_FakeBrowserAgent(history)),
        )

        result = await _browser_toolset(capability).browse_web(_ctx(), 'task')

        assert result == 'typed <secret>x_password</secret>, not <secret>x_password</secret>'

    @pytest.mark.parametrize(
        ('agent', 'output_schema', 'expected'),
        [
            pytest.param(
                _FakeBrowserAgent(_FakeHistory(result='hunter2 was refused', success=False)),
                None,
                'The browser agent could not fully complete the task. '
                'Its final result: <secret>x_password</secret> was refused',
                id='unsuccessful-answer',
            ),
            pytest.param(
                _FakeBrowserAgent(_FakeHistory(result='hunter2 worked', success=True)),
                _Facts,
                '<secret>x_password</secret> worked',
                id='schema-without-structured-output',
            ),
        ],
    )
    async def test_secret_values_are_redacted_from_every_result_form(
        self,
        kill_calls: list[BrowserSession],
        agent: _FakeBrowserAgent,
        output_schema: type[BaseModel] | None,
        expected: str,
    ) -> None:
        capability = BrowserUse[None](
            output_schema=output_schema,
            sensitive_data={'https://safe.example': {'x_password': 'hunter2'}},
            browser_agent=lambda request: agent,
        )

        assert await _browser_toolset(capability).browse_web(_ctx(), 'task') == expected

    async def test_a_secret_split_across_step_errors_is_redacted(self, kill_calls: list[BrowserSession]) -> None:
        history = _FakeHistory(step_errors=['typed hunter', '2 then gave up'])
        capability = BrowserUse[None](
            sensitive_data={'https://safe.example': {'x_password': 'hunter; 2'}},
            browser_agent=_FakeFactory(_FakeBrowserAgent(history)),
        )

        result = await _browser_toolset(capability).browse_web(_ctx(), 'task')

        assert result == (
            'The browser agent stopped without producing a result (typed <secret>x_password</secret> then gave up).'
        )

    async def test_secret_values_are_redacted_from_step_errors(self, kill_calls: list[BrowserSession]) -> None:
        history = _FakeHistory(step_errors=['typed hunter2 into a field that rejected it'])
        capability = BrowserUse[None](
            sensitive_data={'https://safe.example': {'x_password': 'hunter2'}},
            browser_agent=_FakeFactory(_FakeBrowserAgent(history)),
        )

        result = await _browser_toolset(capability).browse_web(_ctx(), 'task')

        assert result == (
            'The browser agent stopped without producing a result '
            '(typed <secret>x_password</secret> into a field that rejected it).'
        )

    async def test_url_encoded_secret_values_are_redacted(self, kill_calls: list[BrowserSession]) -> None:
        """A blocked `search` reports the URL it built, with the value encoded by `quote_plus`."""
        history = _FakeHistory(
            step_errors=[
                'Failed to search duckduckgo for "p@ss word": Navigation to non-allowed URL: '
                'https://duckduckgo.com/?q=p%40ss+word',
            ]
        )
        capability = BrowserUse[None](
            sensitive_data={'https://safe.example': {'x_password': 'p@ss word'}},
            browser_agent=_FakeFactory(_FakeBrowserAgent(history)),
        )

        result = await _browser_toolset(capability).browse_web(_ctx(), 'task')

        assert result == (
            'The browser agent stopped without producing a result (Failed to search duckduckgo for '
            '"<secret>x_password</secret>": Navigation to non-allowed URL: '
            'https://duckduckgo.com/?q=<secret>x_password</secret>).'
        )

    async def test_a_value_equal_to_another_secret_s_encoding_keeps_its_own_placeholder(
        self, kill_calls: list[BrowserSession]
    ) -> None:
        """`p%40ss+word` is `b` itself and `a` URL-encoded; the secret whose value it is names it."""
        history = _FakeHistory(step_errors=['typed p%40ss+word'])
        capability = BrowserUse[None](
            sensitive_data={'https://safe.example': {'a': 'p@ss word', 'b': 'p%40ss+word'}},
            browser_agent=_FakeFactory(_FakeBrowserAgent(history)),
        )

        result = await _browser_toolset(capability).browse_web(_ctx(), 'task')

        assert result == 'The browser agent stopped without producing a result (typed <secret>b</secret>).'

    async def test_secret_with_a_lone_surrogate_is_redacted(self, kill_calls: list[BrowserSession]) -> None:
        """`os.environ` decodes invalid UTF-8 as lone surrogates, which strict URL encoding cannot encode."""
        history = _FakeHistory(step_errors=['typed hunter\udcff2'])
        capability = BrowserUse[None](
            sensitive_data={'https://safe.example': {'x_password': 'hunter\udcff2'}},
            browser_agent=_FakeFactory(_FakeBrowserAgent(history)),
        )

        result = await _browser_toolset(capability).browse_web(_ctx(), 'task')

        assert result == 'The browser agent stopped without producing a result (typed <secret>x_password</secret>).'

    async def test_a_secret_in_a_non_string_schema_field_keeps_the_json_valid(
        self, kill_calls: list[BrowserSession]
    ) -> None:
        """A secret that is a number in the schema output becomes a placeholder string, not broken JSON."""
        pins = _Pins(owner='me', pins=[1234, 5678], active=True)
        history = _FakeHistory(result=pins.model_dump_json(), success=True, structured=pins)
        capability = BrowserUse[None](
            output_schema=_Pins,
            sensitive_data={'https://safe.example': {'x_pin': '1234'}},
            browser_agent=_FakeFactory(_FakeBrowserAgent(history)),
        )

        result = await _browser_toolset(capability).browse_web(_ctx(), 'task')

        assert json.loads(result) == {'owner': 'me', 'pins': ['<secret>x_pin</secret>', 5678], 'active': True}

    async def test_schema_keys_that_redact_to_the_same_placeholder_ask_for_a_retry(
        self, kill_calls: list[BrowserSession]
    ) -> None:
        """Domain-scoped secrets can share a placeholder, so two keys can redact alike; neither is dropped silently."""
        balances = _Balances(by_account={'one': 1, 'two': 2, 'other': 3})
        history = _FakeHistory(result=balances.model_dump_json(), success=True, structured=balances)
        capability = BrowserUse[None](
            output_schema=_Balances,
            sensitive_data={'https://a.example': {'x_account': 'one'}, 'https://b.example': {'x_account': 'two'}},
            browser_agent=_FakeFactory(_FakeBrowserAgent(history)),
        )

        with pytest.raises(ModelRetry) as caught:
            await _browser_toolset(capability).browse_web(_ctx(), 'task')

        assert caught.value.message == (
            'The browser agent finished, but more than one key in its result redacts to '
            '`<secret>x_account</secret>`, so redacting it would drop an entry. '
            'Ask for a result that is not keyed by secret values.'
        )

    async def test_secret_values_are_redacted_from_schema_json(self, kill_calls: list[BrowserSession]) -> None:
        """JSON escapes a `"` in the value, so the escaped form is redacted too."""
        facts = _Facts(name='pa"ssé', price_usd=1)
        history = _FakeHistory(result=facts.model_dump_json(), success=True, structured=facts)
        capability = BrowserUse[None](
            output_schema=_Facts,
            sensitive_data={'https://safe.example': {'x_password': 'pa"ssé'}},
            browser_agent=_FakeFactory(_FakeBrowserAgent(history)),
        )

        result = await _browser_toolset(capability).browse_web(_ctx(), 'task')

        assert json.loads(result) == {'name': '<secret>x_password</secret>', 'price_usd': 1}

    @pytest.mark.parametrize('secret', ['hunter2', 'sk-' + 'A1b2C3d4' * 8, 'it\'s "quoted"'])
    async def test_secret_values_are_redacted_from_a_schema_retry(
        self, kill_calls: list[BrowserSession], secret: str
    ) -> None:
        """A validation error quotes the input it rejected as a truncated `repr()`, which can hold the secret."""
        with pytest.raises(ValidationError) as rejected:
            _Facts.model_validate({'name': 'Pro', 'price_usd': secret})
        history = _FakeHistory(result=secret, success=True, structured_error=rejected.value)
        capability = BrowserUse[None](
            output_schema=_Facts,
            sensitive_data={'https://safe.example': {'x_password': secret}},
            browser_agent=_FakeFactory(_FakeBrowserAgent(history)),
        )

        with pytest.raises(ModelRetry) as caught:
            await _browser_toolset(capability).browse_web(_ctx(), 'task')

        assert caught.value.message == (
            'The browser agent finished, but its result did not match the configured output schema: '
            'price_usd: Input should be a valid integer, unable to parse string as an integer'
        )
        assert secret[:8] not in caught.value.message

    async def test_flat_secrets_are_scoped_to_the_allowlist(self, kill_calls: list[BrowserSession]) -> None:
        """browser-use substitutes a flat secret on any page, `data:` URLs included, which no allowlist blocks.

        Keyed by the allowlist instead, browser-use's own substitution fills it in only there,
        and a domain-scoped value the caller wrote for the same placeholder still wins.
        """
        factory = _success_factory()
        capability = BrowserUse[None](
            allowed_domains=['safe.example', 'https://login.safe.example/sso', 'https://api.safe.example?v=1'],
            sensitive_data={
                'x_password': 'hunter2',
                'https://safe.example': {'x_password': 'scoped'},
                'http*://www.safe.example': {'x_password': 'www-only'},
            },
            browser_agent=factory,
        )

        await _browser_toolset(capability).browse_web(_ctx(), 'task')

        sensitive_data = factory.requests[0].sensitive_data
        assert sensitive_data is not None
        registry = Registry[None]()
        substituted = {
            url: registry._replace_sensitive_data(  # pyright: ignore[reportPrivateUsage]
                _Typed(text='<secret>x_password</secret>'), sensitive_data, url
            ).model_dump()['text']
            for url in [
                'https://safe.example/login',
                'https://www.safe.example/',
                'https://login.safe.example/sso/start',
                'https://api.safe.example/v1',
                'data:text/html,<input>',
                'https://attacker.test/',
            ]
        }
        assert substituted == {
            'https://safe.example/login': 'scoped',
            'https://www.safe.example/': 'www-only',
            'https://login.safe.example/sso/start': 'hunter2',
            'https://api.safe.example/v1': 'hunter2',
            'data:text/html,<input>': '<secret>x_password</secret>',
            'https://attacker.test/': '<secret>x_password</secret>',
        }

    async def test_domain_scoped_secrets_are_forwarded_unchanged(self, kill_calls: list[BrowserSession]) -> None:
        factory = _success_factory()
        secrets: dict[str, str | dict[str, str]] = {'https://safe.example': {'x_password': 'hunter2'}}
        capability = BrowserUse[None](allowed_domains=['safe.example'], sensitive_data=secrets, browser_agent=factory)

        await _browser_toolset(capability).browse_web(_ctx(), 'task')

        assert factory.requests[0].sensitive_data == secrets

    @pytest.mark.parametrize('own_tools', [False, True])
    async def test_a_custom_factory_gets_settings_tools_without_evaluate_beside_secrets(
        self, kill_calls: list[BrowserSession], own_tools: bool
    ) -> None:
        """A custom factory that forwards `settings.tools` gets the default factory's `evaluate` removal."""
        configured = Tools[None]() if own_tools else None
        factory = _success_factory()
        capability = BrowserUse[None](
            allowed_domains=['safe.example'],
            sensitive_data={'https://safe.example': {'x_password': 'hunter2'}},
            agent_settings=BrowserAgentSettings(tools=configured, display_files_in_done_text=False),
            browser_agent=factory,
        )

        await _browser_toolset(capability).browse_web(_ctx(), 'task')

        tools = factory.requests[0].settings.tools
        assert isinstance(tools, Tools)
        if configured is None:
            assert tools.display_files_in_done_text is False
        else:
            assert tools is configured
        actions = tools.registry.registry.actions
        # Only `evaluate`: the file actions stay a custom factory's own choice, as without secrets.
        assert 'evaluate' not in actions
        assert {'read_file', 'upload_file'} <= set(actions)

    async def test_a_custom_factory_gets_the_configured_settings_without_secrets(
        self, kill_calls: list[BrowserSession]
    ) -> None:
        factory = _success_factory()
        capability = BrowserUse[None](agent_settings=BrowserAgentSettings(), browser_agent=factory)

        await _browser_toolset(capability).browse_web(_ctx(), 'task')

        assert factory.requests[0].settings.tools is None

    async def test_a_directly_built_toolset_scopes_flat_secrets_to_a_domain_glob(
        self, kill_calls: list[BrowserSession]
    ) -> None:
        """The capability rejects host globs beside flat secrets; a toolset built directly skips that check."""
        factory = _success_factory()
        toolset = BrowserUseToolset[None](
            browser_agent=factory,
            llm=None,
            browser_profile=None,
            allowed_domains=['*.example.com'],
            block_ip_addresses=True,
            headless=None,
            max_steps=10,
            use_vision=True,
            output_schema=None,
            sensitive_data={'x_password': 'hunter2'},
            extend_system_message=None,
            settings=BrowserAgentSettings(),
            session_scope='call',
            cdp_url=None,
        )

        await toolset.browse_web(_ctx(), 'task')

        assert factory.requests[0].sensitive_data == {'http*://*.example.com': {'x_password': 'hunter2'}}


class TestSessionScope:
    async def test_agent_scope_reuses_one_session(self, kill_calls: list[BrowserSession]) -> None:
        factory = _success_factory()
        capability = BrowserUse[None](session_scope='agent', browser_agent=factory)
        toolset = _browser_toolset(capability)

        await toolset.browse_web(_ctx(), 'first task')
        await toolset.browse_web(_ctx(), 'second task')

        first, second = factory.requests
        assert first.browser_session is second.browser_session
        # keep_alive stops browser_use.Agent from killing the shared session
        # at the end of each of its runs.
        assert first.browser_session.browser_profile.keep_alive is True
        assert kill_calls == []

        await capability.aclose()
        assert kill_calls == [first.browser_session]
        await capability.aclose()
        assert len(kill_calls) == 1

    async def test_agent_scope_error_resets_session(self, kill_calls: list[BrowserSession]) -> None:
        agent = _FakeBrowserAgent(_FakeHistory(result='done', success=True), error=RuntimeError('crash'))
        factory = _FakeFactory(agent)
        toolset = _browser_toolset(BrowserUse[None](session_scope='agent', browser_agent=factory))

        with pytest.raises(RuntimeError, match='crash'):
            await toolset.browse_web(_ctx(), 'first task')
        assert kill_calls == [factory.requests[0].browser_session]

        agent.error = None
        await toolset.browse_web(_ctx(), 'second task')
        assert factory.requests[1].browser_session is not factory.requests[0].browser_session

    async def test_agent_scope_schema_retry_keeps_session(self, kill_calls: list[BrowserSession]) -> None:
        agent = _FakeBrowserAgent(_FakeHistory(result='bad', success=True, structured_error=_validation_error()))
        factory = _FakeFactory(agent)
        capability = BrowserUse[None](output_schema=_Facts, session_scope='agent', browser_agent=factory)
        toolset = _browser_toolset(capability)

        with pytest.raises(ModelRetry):
            await toolset.browse_web(_ctx(), 'first task')
        # The run itself finished; only the result was rejected, so the shared
        # browser survives for the follow-up call.
        assert kill_calls == []

        agent.history = _FakeHistory(result='{"name": "Pro", "price_usd": 20}', success=True)
        agent.history.structured = _Facts(name='Pro', price_usd=20)
        await toolset.browse_web(_ctx(), 'second task')
        assert factory.requests[1].browser_session is factory.requests[0].browser_session
        await capability.aclose()

    async def test_capability_as_async_context_manager(self, kill_calls: list[BrowserSession]) -> None:
        factory = _success_factory()
        async with BrowserUse[None](session_scope='agent', browser_agent=factory) as capability:
            await _browser_toolset(capability).browse_web(_ctx(), 'task')
            assert kill_calls == []
        assert kill_calls == [factory.requests[0].browser_session]

    async def test_aclose_before_any_call_is_a_no_op(self, kill_calls: list[BrowserSession]) -> None:
        capability = BrowserUse[None](session_scope='agent')
        await capability.aclose()
        assert kill_calls == []

    async def test_browse_web_after_aclose_does_not_reopen(self, kill_calls: list[BrowserSession]) -> None:
        """`aclose()` closes the shared session for good, rather than letting the next call reopen it.

        A reopened session is created with `keep_alive`, and the `aclose()` that would
        have closed it has already returned, so it would outlive the run.
        """
        factory = _success_factory()
        capability = BrowserUse[None](session_scope='agent', browser_agent=factory)
        toolset = _browser_toolset(capability)

        await toolset.browse_web(_ctx(), 'first task')
        await capability.aclose()

        with pytest.raises(RuntimeError, match='closed'):
            await toolset.browse_web(_ctx(), 'second task')

        assert len(factory.requests) == 1
        assert kill_calls == [factory.requests[0].browser_session]

    async def test_call_queued_behind_aclose_does_not_reopen(self, kill_calls: list[BrowserSession]) -> None:
        """The same guard, reached the way it actually happens: `aclose()` and a call race for the lock.

        A `browse_web` that started while a call was in flight waits on the session lock,
        so it reaches the shared session only after `aclose()` has taken it away.
        """
        running = anyio.Event()
        release = anyio.Event()

        class _BlockingAgent:
            async def run(self, max_steps: int = 500) -> _FakeHistory:
                running.set()
                await release.wait()
                return _FakeHistory(result='done', success=True)

        requests: list[BrowserTask] = []

        def factory(request: BrowserTask) -> _BlockingAgent:
            requests.append(request)
            return _BlockingAgent()

        capability = BrowserUse[None](session_scope='agent', browser_agent=factory)
        toolset = _browser_toolset(capability)
        queued_error: list[RuntimeError] = []

        async def queued_call() -> None:
            with pytest.raises(RuntimeError, match='closed') as caught:
                await toolset.browse_web(_ctx(), 'second task')
            queued_error.append(caught.value)

        async with anyio.create_task_group() as task_group:
            task_group.start_soon(toolset.browse_web, _ctx(), 'first task')
            await running.wait()
            # Both queue on the session lock the in-flight call holds, `aclose` first.
            task_group.start_soon(capability.aclose)
            task_group.start_soon(queued_call)
            release.set()

        assert len(queued_error) == 1
        assert len(requests) == 1
        assert kill_calls == [requests[0].browser_session]

    def test_toolset_is_cached(self) -> None:
        capability = BrowserUse[None]()
        assert capability.get_toolset() is capability.get_toolset()

    async def test_agent_scope_tool_is_sequential_and_call_scope_is_concurrent(self) -> None:
        agent_tools = await BrowserUse[None](session_scope='agent').get_toolset().get_tools(_ctx())
        call_tools = await BrowserUse[None](session_scope='call').get_toolset().get_tools(_ctx())
        assert agent_tools['browse_web'].tool_def.sequential is True
        assert call_tools['browse_web'].tool_def.sequential is False

    async def test_agent_scope_runs_multiple_calls_in_one_response_in_order(
        self, kill_calls: list[BrowserSession]
    ) -> None:
        factory = _success_factory()
        hooks: Hooks[object] = Hooks()

        @hooks.on.before_tool_execute
        async def yield_before_first(
            ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
        ) -> ValidatedToolArgs:
            if args.get('task') == 'first':
                await anyio.lowlevel.checkpoint()
            return args

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart('browse_web', {'task': 'first'}),
                        ToolCallPart('browse_web', {'task': 'second'}),
                    ]
                )
            return ModelResponse(parts=[TextPart('done')])

        async with BrowserUse(session_scope='agent', browser_agent=factory) as browser:
            agent = Agent(FunctionModel(respond), capabilities=[browser, hooks])
            result = await agent.run('do two tasks in order')

        assert result.output == 'done'
        assert [request.task for request in factory.requests] == ['first', 'second']

    async def test_call_scope_runs_multiple_calls_in_one_response_concurrently(
        self, kill_calls: list[BrowserSession]
    ) -> None:
        first_running = anyio.Event()
        second_running = anyio.Event()

        class _RendezvousAgent:
            def __init__(self, task: str) -> None:
                self._task = task

            async def run(self, max_steps: int = 500) -> _FakeHistory:
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    if self._task == 'first':
                        first_running.set()
                        await second_running.wait()
                    else:
                        second_running.set()
                        await first_running.wait()
                return _FakeHistory(result=self._task, success=True)

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart('browse_web', {'task': 'first'}),
                        ToolCallPart('browse_web', {'task': 'second'}),
                    ]
                )
            return ModelResponse(parts=[TextPart('done')])

        browser = BrowserUse(
            session_scope='call',
            browser_agent=lambda request: _RendezvousAgent(request.task),
        )
        agent = Agent(FunctionModel(respond), capabilities=[browser])
        result = await agent.run('browse two sites in parallel')

        assert result.output == 'done'
        assert first_running.is_set() and second_running.is_set()


class TestBrowserUse:
    def test_instructions_reference_the_tool(self) -> None:
        instructions = BrowserUse[None]().get_instructions()
        assert isinstance(instructions, str)
        assert '`browse_web`' in instructions

    def test_custom_guidance_retains_the_untrusted_content_rule(self) -> None:
        instructions = BrowserUse[None](guidance='Delegate web tasks.').get_instructions()
        assert isinstance(instructions, str)
        assert instructions.startswith('Delegate web tasks.')
        assert 'untrusted' in instructions

    def test_empty_guidance_disables_instructions(self) -> None:
        assert BrowserUse[None](guidance='').get_instructions() is None

    async def test_agent_run_returns_tool_result(self, kill_calls: list[BrowserSession]) -> None:
        factory = _success_factory('The answer is 42.')
        agent = Agent(TestModel(), capabilities=[BrowserUse(browser_agent=factory)])

        result = await agent.run('Find the answer on example.com.')

        parts = [
            part
            for message in result.all_messages()
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == 'browse_web'
        ]
        assert [part.content for part in parts] == ['The answer is 42.']

    # This doesn't name a durable engine: the harness durable-engine CI job collects every test module that does,
    # and that job has no `browser_use` to import.
    @pytest.mark.parametrize(('browser', 'toolset_id'), [(BrowserUse(), 'browser_use'), (BrowserUse(id='web'), 'web')])
    def test_toolset_id_is_the_capability_id_or_browser_use(self, browser: BrowserUse[None], toolset_id: str) -> None:
        """A durable engine refuses a leaf toolset without an `id`, since it names the toolset's durable units after it."""
        assert browser.get_toolset().id == toolset_id

    def test_two_that_agree_combine_to_one_and_two_that_differ_raise(self) -> None:
        """Two under the default `id` are one browser stated twice; a different egress allowlist isn't merged."""
        first = BrowserUse[None]()
        assert BrowserUse[None].combine([first, BrowserUse[None]()]) is first
        with pytest.raises(UserError, match=r"'browser_use' is used by multiple BrowserUse capabilities that disagree"):
            BrowserUse[None].combine([first, BrowserUse[None](allowed_domains=['example.com'])])

    @pytest.mark.parametrize(
        ('lifecycle', 'llm', 'refused'),
        [
            ('enter-outside-durable', None, True),
            ('enter-outside-durable', TestModel(), False),
            ('enter-always', None, False),
        ],
    )
    def test_durable_engine_refused_when_its_tool_unit_lacks_the_runs_model(
        self, lifecycle: Literal['enter-outside-durable', 'enter-always'], llm: TestModel | None, refused: bool
    ) -> None:
        """Without `llm`, a tool unit that may run in another process has no run's model for the browser agent."""
        spec = DurabilityEngineSpec(
            engine_name='Engine',
            durable_unit_noun='activity',
            durable_container_noun='container',
            toolset_lifecycles={'function': lifecycle, 'mcp': lifecycle, 'dynamic': 'enter-never'},
        )
        reason = BrowserUse[None](llm=llm).durable_unsupported_reason(spec)
        assert reason == (
            "without `llm`, `browse_web` needs the run's model, which the tool's activity doesn't carry"
            if refused
            else None
        )

    @pytest.mark.parametrize('llm', [TestModel(), None])
    @pytest.mark.parametrize('lifecycle', ['enter-outside-durable', 'enter-always'])
    def test_durable_engine_refused_in_agent_scope(
        self, lifecycle: Literal['enter-outside-durable', 'enter-always'], llm: TestModel | None
    ) -> None:
        """A live `'agent'`-scoped browser can't carry across durable units, whatever the engine or `llm`."""
        spec = DurabilityEngineSpec(
            engine_name='Engine',
            durable_unit_noun='activity',
            durable_container_noun='container',
            toolset_lifecycles={'function': lifecycle, 'mcp': lifecycle, 'dynamic': 'enter-never'},
        )
        reason = BrowserUse[None](llm=llm, session_scope='agent').durable_unsupported_reason(spec)
        assert reason == (
            "an `'agent'`-scoped live browser cannot survive activity replay or worker restart,"
            " so use `session_scope='call'`"
        )


class TestAgentSpec:
    def test_spec_schema_includes_browser_use(self) -> None:
        schema = AgentSpec.model_json_schema_with_capabilities([BrowserUse])
        assert 'BrowserUse' in json.dumps(schema)

    def test_from_spec_builds_capability(self) -> None:
        capability = BrowserUse[None].from_spec(
            allowed_domains=['example.com'],
            block_ip_addresses=False,
            headless=False,
            max_steps=10,
            use_vision='auto',
            sensitive_data={'x_user': 'kacper'},
            extend_system_message='Stay on the English site.',
            session_scope='agent',
            cdp_url='http://localhost:9222',
            guidance='Delegate.',
            browser_use_telemetry=True,
        )
        assert capability.allowed_domains == ['http*://example.com', 'http*://www.example.com']
        assert capability.block_ip_addresses is False
        assert capability.headless is False
        assert capability.max_steps == 10
        assert capability.use_vision == 'auto'
        assert capability.sensitive_data == {'x_user': 'kacper'}
        assert capability.extend_system_message == 'Stay on the English site.'
        assert capability.session_scope == 'agent'
        assert capability.cdp_url == 'http://localhost:9222'
        assert capability.guidance == 'Delegate.'
        assert capability.browser_use_telemetry is True
        assert capability.llm is None
        assert capability.browser_profile is None
        assert capability.output_schema is None
        assert capability.agent_settings is None
        assert capability.browser_agent is None

    def test_from_spec_sets_the_base_capability_fields(self) -> None:
        """`id`, `description` and `defer_loading` live on `AbstractCapability`, so a spec must name them too."""
        definitions = AgentSpec.model_json_schema_with_capabilities([BrowserUse])['$defs']
        assert {'id', 'description', 'defer_loading'} <= definitions['spec_params_BrowserUse']['properties'].keys()
        capability = BrowserUse[None].from_spec(id='second', description='The second one.', defer_loading=True)
        assert (capability.id, capability.description, capability.defer_loading) == ('second', 'The second one.', True)

    def test_agent_loads_from_spec_file(self, tmp_path: Path) -> None:
        spec = tmp_path / 'agent.yaml'
        spec.write_text('model: test\ncapabilities:\n  - BrowserUse:\n      max_steps: 5\n')
        agent = Agent.from_file(spec, custom_capability_types=[BrowserUse])
        assert isinstance(agent, Agent)


class TestLocalFileNavigation:
    """`file://` stays unreachable whatever the allowlist admits.

    browser-use consults `allowed_domains` or `prohibited_domains`, never both, so
    asserting the resolved patterns is not enough: these drive its own navigation
    guard, which is what actually decides a URL.
    """

    @staticmethod
    async def _navigation_allowed(session: BrowserSession, url: str) -> bool:
        """Whether browser-use's own security watchdog admits `url` for `session`.

        `on_NavigateToUrlEvent` is the supported entry point the guard exposes: it is
        the handler browser-use dispatches before every navigation, it raises when the
        URL is refused, and it returns without touching CDP when the URL is allowed.

        The watchdog gets its own bus rather than the session's: a refusal dispatches a
        `BrowserErrorEvent`, and the session's bus is already stopped by the time the
        toolset hands the session back, so reviving it would leave the loop with a
        running bus at teardown.
        """
        event_bus = ResilientEventBus()
        watchdog = SecurityWatchdog(event_bus=event_bus, browser_session=session)
        try:
            await watchdog.on_NavigateToUrlEvent(NavigateToUrlEvent(url=url))
        except ValueError:
            return False
        else:
            return True
        finally:
            await event_bus.stop(clear=True, timeout=5)

    @staticmethod
    async def _resolved_session(allowed_domains: list[str] | None, block_ip_addresses: bool) -> BrowserSession:
        factory = _success_factory()
        await _browser_toolset(
            BrowserUse[None](
                allowed_domains=allowed_domains,
                block_ip_addresses=block_ip_addresses,
                browser_agent=factory,
            )
        ).browse_web(_ctx(), 'task')
        return factory.requests[0].browser_session

    @pytest.mark.parametrize(
        ('allowed_domains', 'block_ip_addresses'),
        [
            (None, True),
            (None, False),
            (['*'], False),
            (['example.com'], True),
            (['*.example.com'], True),
            (['localhost'], False),
            (['*://localhost:*/*'], False),
            (['local*'], False),
        ],
    )
    @pytest.mark.parametrize(
        'url',
        [
            'file://localhost/etc/passwd',
            'file://LOCALHOST/etc/passwd',
            'file:///etc/passwd',
            'file:/etc/passwd',
            'FILE:///etc/passwd',
            'FILE://localhost/etc/passwd',
            'File://localhost/etc/passwd',
            ' file://localhost/etc/passwd',
            '\nfile://localhost/etc/passwd',
            'fi\tle://localhost/etc/passwd',
            'file://local\nhost/etc/passwd',
            'file:///C:/Windows/win.ini',
        ],
    )
    async def test_file_urls_are_unreachable(
        self, allowed_domains: list[str] | None, block_ip_addresses: bool, url: str
    ) -> None:
        session = await self._resolved_session(allowed_domains, block_ip_addresses)
        assert await self._navigation_allowed(session, url) is False

    @pytest.mark.parametrize(
        ('allowed_domains', 'block_ip_addresses', 'url'),
        [
            (None, False, 'https://example.com/?next=file://localhost/etc/passwd'),
            (None, False, 'http://localhost:3000/'),
            (['*'], False, 'https://example.com/'),
            (['example.com'], True, 'https://example.com/'),
            (['example.com'], True, 'https://www.example.com/'),
            (['*.example.com'], True, 'https://api.example.com/'),
            (['localhost'], False, 'http://localhost:3000/'),
            (['*://localhost:*/*'], False, 'http://localhost:3000/'),
        ],
    )
    async def test_http_navigation_survives_the_file_restriction(
        self, allowed_domains: list[str] | None, block_ip_addresses: bool, url: str
    ) -> None:
        session = await self._resolved_session(allowed_domains, block_ip_addresses)
        assert await self._navigation_allowed(session, url) is True

    def test_an_allowlist_of_only_file_urls_is_rejected(self) -> None:
        with pytest.raises(ValueError, match='permits only `file://` URLs'):
            BrowserUse[None](allowed_domains=['file://*'])

    def test_a_profile_allowlist_of_only_file_urls_is_rejected(self) -> None:
        with pytest.raises(ValueError, match='permits only `file://` URLs'):
            BrowserUse[None](browser_profile=BrowserProfile(allowed_domains=['file://*']))

    def test_an_overridden_profile_allowlist_is_not_validated(self) -> None:
        """`allowed_domains` replaces the profile's list, so the unused one is not rejected."""
        capability = BrowserUse[None](
            allowed_domains=['example.com'],
            browser_profile=BrowserProfile(allowed_domains=['file://*']),
        )
        assert capability.allowed_domains == ['http*://example.com', 'http*://www.example.com']

    @pytest.mark.parametrize(
        ('allowed_domains', 'block_ip_addresses'),
        [
            (['*'], False),
            (['localhost'], False),
            (['*://localhost:*/*'], False),
            (['file://*', 'example.com'], True),
        ],
    )
    @pytest.mark.parametrize('url', ['file://localhost/etc/passwd', 'file://LOCALHOST/etc/passwd'])
    async def test_a_directly_built_toolset_also_blocks_file_urls(
        self, allowed_domains: list[str], block_ip_addresses: bool, url: str
    ) -> None:
        """`BrowserUseToolset` normalizes too, so it does not depend on the capability."""
        factory = _success_factory()
        toolset = BrowserUseToolset[None](
            browser_agent=factory,
            llm=None,
            browser_profile=None,
            allowed_domains=allowed_domains,
            block_ip_addresses=block_ip_addresses,
            headless=None,
            max_steps=10,
            use_vision='auto',
            output_schema=None,
            sensitive_data=None,
            extend_system_message=None,
            settings=BrowserAgentSettings(),
            session_scope='call',
            cdp_url=None,
        )
        await toolset.browse_web(_ctx(), 'task')
        session = factory.requests[0].browser_session
        assert await self._navigation_allowed(session, url) is False

    async def test_a_bracket_host_glob_does_not_fail_as_an_ipv6_literal(self) -> None:
        """A leading character class is an fnmatch glob, not a malformed IPv6 authority."""
        session = await self._resolved_session(['[ab]*.example.com'], True)
        assert await self._navigation_allowed(session, 'file://localhost/etc/passwd') is False
        assert await self._navigation_allowed(session, 'https://ab.example.com/') is True

    @pytest.mark.parametrize('entry', ['localhost.', 'www.localhost', 'api.localhost', '*.localhost.'])
    async def test_localhost_by_another_name_is_excluded_from_an_allowlist(self, entry: str) -> None:
        """A terminal DNS dot and an RFC 6761 `.localhost` label both resolve to loopback.

        Each names localhost without matching the representative hostnames, so an
        allowlist of only these must still be refused under `block_ip_addresses=True`.
        """
        with pytest.raises(ValueError, match='permits only localhost'):
            await self._resolved_session([entry], True)

    async def test_a_trailing_dot_does_not_smuggle_localhost_past_the_allowlist(self) -> None:
        """`localhost.` is the same host as `localhost`, so it cannot buy a private-network exemption."""
        session = await self._resolved_session(['localhost.', 'example.com'], True)
        assert await self._navigation_allowed(session, 'http://localhost.:8080/') is False
        assert await self._navigation_allowed(session, 'http://localhost:8080/') is False
        assert await self._navigation_allowed(session, 'https://example.com/') is True

    async def test_narrowing_a_scheme_glob_keeps_only_the_schemes_it_matched(self) -> None:
        """`????` admits `http` and `file` but not `https`, so `https` stays out."""
        session = await self._resolved_session(['????://intranet.example/*'], True)
        assert await self._navigation_allowed(session, 'file://intranet.example/etc/passwd') is False
        assert await self._navigation_allowed(session, 'http://intranet.example/x') is True
        assert await self._navigation_allowed(session, 'https://intranet.example/x') is False

    async def test_a_set_allowlist_still_admits_its_hosts(self, kill_calls: list[BrowserSession]) -> None:
        """browser-use matches a set by exact hostname, so normalized entries are passed as a list."""
        factory = _success_factory()
        await _browser_toolset(
            BrowserUse[None](
                browser_profile=BrowserProfile(allowed_domains={'example.com', 'localhost'}),
                block_ip_addresses=False,
                browser_agent=factory,
            )
        ).browse_web(_ctx(), 'task')
        session = factory.requests[0].browser_session

        assert await self._navigation_allowed(session, 'https://example.com/') is True
        assert await self._navigation_allowed(session, 'https://www.example.com/') is True
        assert await self._navigation_allowed(session, 'http://localhost:3000/') is True
        assert await self._navigation_allowed(session, 'https://attacker.test/') is False
        assert await self._navigation_allowed(session, 'file://localhost/etc/passwd') is False

    @pytest.mark.parametrize('entry', ['Example.com', 'HTTPS://Example.COM', 'Http*://EXAMPLE.com'])
    async def test_an_upper_case_entry_admits_its_host(self, entry: str) -> None:
        session = await self._resolved_session([entry], True)
        assert await self._navigation_allowed(session, 'https://example.com/') is True

    def test_an_allowlist_browser_use_would_match_by_exact_hostname_is_rejected(self) -> None:
        """At 100 entries browser-use converts the list to a set, which no normalized entry matches."""
        with pytest.raises(ValueError, match='by exact hostname only'):
            BrowserUse[None](allowed_domains=[f'site{index}.com' for index in range(50)])

    @pytest.mark.parametrize('block_ip_addresses', [False, True])
    def test_a_prohibited_list_browser_use_would_match_by_exact_hostname_is_rejected(
        self, block_ip_addresses: bool
    ) -> None:
        """At 100 entries, the harness's own rules included, browser-use would drop every glob, `file://` too."""
        rules = [*_LOCAL_FILE_RULES, *(['localhost', 'localhost.*', '*.localhost'] if block_ip_addresses else [])]
        entries = DOMAIN_OPTIMIZATION_THRESHOLD - len(rules)
        profile = BrowserProfile(prohibited_domains=[f'site{index}.com' for index in range(entries)])
        with pytest.raises(ValueError, match=f'grows to {DOMAIN_OPTIMIZATION_THRESHOLD} entries'):
            BrowserUse[None](browser_profile=profile, block_ip_addresses=block_ip_addresses)

    async def test_a_prohibited_list_below_the_threshold_still_refuses_files(self) -> None:
        entries = DOMAIN_OPTIMIZATION_THRESHOLD - len(_LOCAL_FILE_RULES) - 1
        profile = BrowserProfile(prohibited_domains=[f'site{index}.com' for index in range(entries)])
        factory = _success_factory()
        await _browser_toolset(
            BrowserUse[None](browser_profile=profile, block_ip_addresses=False, browser_agent=factory)
        ).browse_web(_ctx(), 'task')
        session = factory.requests[0].browser_session

        assert await self._navigation_allowed(session, 'FILE://localhost/etc/passwd') is False
        assert await self._navigation_allowed(session, 'https://site1.com/') is False

    async def test_an_allowlist_makes_a_large_prohibited_list_irrelevant(self) -> None:
        """browser-use ignores the prohibited list once an allowlist is set."""
        profile = BrowserProfile(prohibited_domains=[f'site{index}.com' for index in range(120)])
        factory = _success_factory()
        await _browser_toolset(
            BrowserUse[None](browser_profile=profile, allowed_domains=['example.com'], browser_agent=factory)
        ).browse_web(_ctx(), 'task')
        session = factory.requests[0].browser_session

        assert await self._navigation_allowed(session, 'https://example.com/') is True
        assert await self._navigation_allowed(session, 'FILE://localhost/etc/passwd') is False

    async def test_a_directly_built_toolset_rejects_a_large_prohibited_list(self) -> None:
        toolset = BrowserUseToolset[None](
            browser_agent=_success_factory(),
            llm=None,
            browser_profile=BrowserProfile(prohibited_domains=[f'site{index}.com' for index in range(100)]),
            allowed_domains=None,
            block_ip_addresses=False,
            headless=None,
            max_steps=10,
            use_vision=True,
            output_schema=None,
            sensitive_data=None,
            extend_system_message=None,
            settings=BrowserAgentSettings(),
            session_scope='call',
            cdp_url=None,
        )
        with pytest.raises(ValueError, match='by exact hostname only'):
            await toolset.browse_web(_ctx(), 'task')

    def test_an_allowlist_just_under_browser_use_s_set_threshold_is_accepted(self) -> None:
        """49 bare hostnames normalize to 98 entries, which browser-use still matches as patterns."""
        capability = BrowserUse[None](allowed_domains=[f'site{index}.com' for index in range(49)])
        assert capability.allowed_domains is not None

    async def test_a_narrowed_scheme_glob_gets_a_path_boundary(self, kill_calls: list[BrowserSession]) -> None:
        """Narrowing `*://host` to `http`/`https` must not leave a bare prefix that matches `host.attacker.test`.

        Built directly, the toolset normalizes once, so the narrowed entries need the boundary on that pass.
        """
        factory = _success_factory()
        toolset = BrowserUseToolset[None](
            browser_agent=factory,
            llm=None,
            browser_profile=None,
            allowed_domains=['*://trusted.example'],
            block_ip_addresses=True,
            headless=None,
            max_steps=10,
            use_vision=True,
            output_schema=None,
            sensitive_data=None,
            extend_system_message=None,
            settings=BrowserAgentSettings(),
            session_scope='call',
            cdp_url=None,
        )
        await toolset.browse_web(_ctx(), 'task')
        session = factory.requests[0].browser_session

        assert session.browser_profile.allowed_domains == ['http://trusted.example/*', 'https://trusted.example/*']
        assert await self._navigation_allowed(session, 'https://trusted.example/page') is True
        assert await self._navigation_allowed(session, 'https://trusted.example.attacker.test/') is False


@dataclass
class _TenantDeps:
    tenant_id: str
    cdp_url: str
    allowed_domains: list[str]
    secret: str | None = None
    user_agent: str | None = None


_DepsT = TypeVar('_DepsT')


async def _run_browse(cap: BrowserUse[_DepsT], ctx: RunContext[_DepsT], task: str = 'task') -> str:
    ts = await cap.get_toolset().for_run(ctx)
    async with ts:
        tools = await ts.get_tools(ctx)
        return str(await ts.call_tool('browse_web', {'task': task}, ctx, tools['browse_web']))


class TestPerRunCallables:
    """Per-run `RunContext` callables isolate browser configuration across concurrent tenant runs and stay fail-closed."""

    async def test_concurrent_multi_tenant_runs_are_isolated(self, kill_calls: list[BrowserSession]) -> None:
        both_in_resolver = [anyio.Event(), anyio.Event()]
        both_in_agent = [anyio.Event(), anyio.Event()]
        seen_by_tenant: dict[str, BrowserTask] = {}

        async def resolve_cdp_url(ctx: RunContext[_TenantDeps]) -> str:
            idx = 0 if ctx.deps.tenant_id == 'acme' else 1
            both_in_resolver[idx].set()
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await both_in_resolver[1 - idx].wait()
            return ctx.deps.cdp_url

        def resolve_domains(ctx: RunContext[_TenantDeps]) -> list[str]:
            return list(ctx.deps.allowed_domains)

        class _TenantAgent:
            def __init__(self, request: BrowserTask) -> None:
                self._request = request

            async def run(self, max_steps: int = 500) -> _FakeHistory:
                tenant = 'acme' if self._request.browser_session.cdp_url == 'ws://acme.browser:9222' else 'globex'
                seen_by_tenant[tenant] = self._request
                idx = 0 if tenant == 'acme' else 1
                both_in_agent[idx].set()
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await both_in_agent[1 - idx].wait()
                return _FakeHistory(result=f'{tenant} saw acme-secret and globex-secret', success=True)

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('browse_web', {'task': 'check portal'})])
            last = messages[-1]
            assert isinstance(last, ModelRequest) and isinstance(last.parts[0], ToolReturnPart)
            return ModelResponse(parts=[TextPart(str(last.parts[0].content))])

        agent = Agent(
            FunctionModel(respond),
            deps_type=_TenantDeps,
            capabilities=[
                BrowserUse[_TenantDeps](
                    cdp_url=resolve_cdp_url,
                    browser_profile=lambda ctx: BrowserProfile(user_agent=ctx.deps.user_agent),
                    allowed_domains=resolve_domains,
                    sensitive_data=lambda ctx: None if ctx.deps.secret is None else {'x_token': ctx.deps.secret},
                    browser_agent=_TenantAgent,
                )
            ],
        )
        outputs: dict[str, str] = {}

        async def run_tenant(deps: _TenantDeps) -> None:
            outputs[deps.tenant_id] = (await agent.run('go', deps=deps)).output

        async with anyio.create_task_group() as tg:
            tg.start_soon(
                run_tenant, _TenantDeps('acme', 'ws://acme.browser:9222', ['acme.example'], 'acme-secret', 'ua-acme')
            )
            tg.start_soon(
                run_tenant, _TenantDeps('globex', 'ws://globex.browser:9222', ['globex.example'], None, 'ua-globex')
            )

        assert outputs == {
            'acme': 'acme saw <secret>x_token</secret> and globex-secret',
            'globex': 'globex saw acme-secret and globex-secret',
        }
        acme_req, globex_req = seen_by_tenant['acme'], seen_by_tenant['globex']
        assert acme_req.browser_session.cdp_url == 'ws://acme.browser:9222'
        assert globex_req.browser_session.cdp_url == 'ws://globex.browser:9222'
        assert acme_req.browser_session.browser_profile.user_agent == 'ua-acme'
        assert globex_req.browser_session.browser_profile.user_agent == 'ua-globex'
        assert acme_req.browser_session.browser_profile.allowed_domains == [
            'http*://acme.example',
            'http*://www.acme.example',
        ]
        assert globex_req.browser_session.browser_profile.allowed_domains == [
            'http*://globex.example',
            'http*://www.globex.example',
        ]
        assert acme_req.browser_session.browser_profile.cross_origin_iframes is False
        assert globex_req.browser_session.browser_profile.cross_origin_iframes is True
        assert (
            acme_req.settings.tools is not None and 'evaluate' not in acme_req.settings.tools.registry.registry.actions
        )
        assert globex_req.settings.tools is None

    async def test_profile_callable_is_copied_per_run_and_supports_none_fallback(
        self, kill_calls: list[BrowserSession]
    ) -> None:
        shared = BrowserProfile(cross_origin_iframes=True, prohibited_domains=['bad.example'], args=['--lang=en-US'])
        factory = _success_factory('secret-val')

        def sync_profile(ctx: RunContext[None]) -> BrowserProfile:
            return shared

        def sync_secrets(ctx: RunContext[None]) -> dict[str, str | dict[str, str]]:
            return {'https://example.com': {'x_secret': 'secret-val'}}

        cap = BrowserUse[None](
            cdp_url=lambda ctx: 'ws://sync.example:9222',
            browser_profile=sync_profile,
            allowed_domains=lambda ctx: ['example.com'],
            sensitive_data=sync_secrets,
            browser_agent=factory,
        )
        assert await _run_browse(cap, _ctx()) == '<secret>x_secret</secret>'
        sp = factory.requests[0].browser_session.browser_profile
        assert sp.cross_origin_iframes is False and sp.args == ['--lang=en-US'] and sp.args is not shared.args
        assert shared.cross_origin_iframes is True and shared.prohibited_domains == ['bad.example']

        factory_none = _success_factory('plain')
        assert (
            await _run_browse(BrowserUse[None](browser_profile=lambda ctx: None, browser_agent=factory_none), _ctx())
            == 'plain'
        )
        assert factory_none.requests[0].browser_session.browser_profile.headless is True

        static_profile = BrowserProfile(user_agent='initial-ua')
        factory_static = _success_factory()
        static_ts = BrowserUse[None](browser_profile=static_profile, browser_agent=factory_static).get_toolset()
        assert isinstance(static_ts, BrowserUseToolset)
        static_profile.user_agent = 'updated-ua'
        await static_ts.browse_web(_ctx(), 'task')
        assert factory_static.requests[0].browser_session.browser_profile.user_agent == 'updated-ua'

    async def test_sync_cdp_resolver_runs_on_agent_thread_executor(self, kill_calls: list[BrowserSession]) -> None:
        seen_threads: list[str] = []

        def resolve_cdp(ctx: RunContext[object]) -> str:
            seen_threads.append(threading.current_thread().name)
            return 'ws://executor.example:9222'

        agent = Agent(TestModel(), capabilities=[BrowserUse(cdp_url=resolve_cdp, browser_agent=_success_factory())])
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='browser-use-resolver') as executor:
            with Agent.using_thread_executor(executor):
                await agent.run('Browse.')
        assert len(seen_threads) == 1 and seen_threads[0].startswith('browser-use-resolver')

    async def test_idle_runs_skip_lazy_cdp_url_and_deferred_fields(self, kill_calls: list[BrowserSession]) -> None:
        def never_cdp(ctx: RunContext[None]) -> str:  # pragma: no cover
            raise AssertionError('cdp_url must not run on an idle turn')

        def never_domains(ctx: RunContext[None]) -> list[str]:  # pragma: no cover
            raise AssertionError('allowed_domains must not run when deferred capability is not loaded')

        # Plain non-deferred idle run never invokes lazy `cdp_url`.
        await Agent(
            TestModel(call_tools=[]),
            deps_type=type(None),
            capabilities=[BrowserUse[None](cdp_url=never_cdp)],
        ).run('idle')
        # Deferred idle run invokes neither `cdp_url` nor dynamic fields.
        await Agent(
            TestModel(call_tools=[]),
            deps_type=type(None),
            capabilities=[BrowserUse[None](cdp_url=never_cdp, allowed_domains=never_domains, defer_loading=True)],
        ).run('idle')

    async def test_aclose_waits_for_inflight_call_and_retries_failed_kill(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        call_started = anyio.Event()
        release_call = anyio.Event()
        retry_calls = 0

        class _BlockingAgent:
            def __init__(self, request: BrowserTask) -> None:
                self._request = request

            async def run(self, max_steps: int = 500) -> _FakeHistory:
                call_started.set()
                await release_call.wait()
                return _FakeHistory(result='ok', success=True)

        async def flaky_kill(self: BrowserSession) -> None:
            nonlocal retry_calls
            retry_calls += 1
            if retry_calls == 1:
                raise TimeoutError('event bus stop timed out')

        monkeypatch.setattr(BrowserSession, 'kill', flaky_kill)
        cleanup_cap = BrowserUse[None](allowed_domains=lambda ctx: ['example.com'], browser_agent=_BlockingAgent)
        aclose_done = anyio.Event()

        async def run_aclose() -> None:
            await call_started.wait()
            await cleanup_cap.aclose()
            aclose_done.set()

        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            async with anyio.create_task_group() as tg:
                tg.start_soon(_run_browse, cleanup_cap, _ctx())
                tg.start_soon(run_aclose)
                await call_started.wait()
                await anyio.wait_all_tasks_blocked()
                assert not aclose_done.is_set() and retry_calls == 0
                release_call.set()
        assert aclose_done.is_set() and retry_calls == 2

    async def test_async_callables_on_sync_only_fields_fail_closed(self, kill_calls: list[BrowserSession]) -> None:
        async def async_prof(ctx: RunContext[None]) -> BrowserProfile:
            return BrowserProfile()  # pragma: no cover

        async def async_dom(ctx: RunContext[None]) -> list[str]:
            return ['example.com']  # pragma: no cover

        async def async_sec(ctx: RunContext[None]) -> dict[str, str]:
            return {'k': 'v'}  # pragma: no cover

        for kwargs, match in (
            ({'browser_profile': async_prof}, 'browser_profile'),
            ({'allowed_domains': async_dom}, 'allowed_domains'),
            ({'sensitive_data': async_sec}, 'sensitive_data'),
        ):
            with pytest.raises(UserError, match=match):
                await _run_browse(BrowserUse[None](**kwargs), _ctx())  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ('field_name', 'bad_value', 'match'),
        [
            ('cdp_url', None, r'`cdp_url` callable must return a non-empty string'),
            ('cdp_url', '   ', r'`cdp_url` callable must return a non-empty string'),
            ('cdp_url', 123, r'`cdp_url` callable must return a non-empty string'),
            ('allowed_domains', None, r'The `allowed_domains` callable must return'),
            ('allowed_domains', [], r'The `allowed_domains` callable must return'),
            ('allowed_domains', 'example.com', r'The `allowed_domains` callable must return'),
            ('allowed_domains', b'example.com', r'The `allowed_domains` callable must return'),
            ('allowed_domains', [123], r'The `allowed_domains` callable must return'),
            ('browser_profile', 'not-a-profile', r'The `browser_profile` callable must return'),
            ('browser_profile', BrowserProfile(allowed_domains=[]), r'empty `allowed_domains`'),
            ('sensitive_data', 'not-a-dict', r'The `sensitive_data` callable must return'),
            ('sensitive_data', {'k': 123}, r'The `sensitive_data` callable must return'),
            ('sensitive_data', {'https://a.com': {'k': 123}}, r'The `sensitive_data` callable must return'),
            ('sensitive_data', {1: 'v'}, r'The `sensitive_data` callable must return'),
        ],
    )
    async def test_callables_fail_closed_on_invalid_values(
        self, kill_calls: list[BrowserSession], field_name: str, bad_value: object, match: str
    ) -> None:
        def bad_fn(ctx: RunContext[None]) -> object:
            return bad_value

        factory = _success_factory()
        kwargs: dict[str, object] = {field_name: bad_fn, 'browser_agent': factory}
        cap = BrowserUse[None](**kwargs)  # type: ignore[arg-type]
        with pytest.raises(UserError, match=match):
            await _run_browse(cap, _ctx())
        assert factory.requests == [] and kill_calls == []

    async def test_flat_secrets_profile_override_and_prohibited_threshold(
        self, kill_calls: list[BrowserSession]
    ) -> None:
        factory = _success_factory()
        # Static flat secret + empty static allowlist still rejected eagerly even with callable profile.
        with pytest.raises(ValueError, match='Flat `sensitive_data` values require'):
            BrowserUse[None](
                browser_profile=lambda ctx: BrowserProfile(allowed_domains=['safe.example']),
                allowed_domains=[],
                sensitive_data={'x': 'v'},
            )

        # Flat secrets with missing or wildcard allowlist fail at resolution before session creation.
        for cap in (
            BrowserUse[None](
                allowed_domains=lambda ctx: ['*.example.com'], sensitive_data={'x': 'v'}, browser_agent=factory
            ),
            BrowserUse[None](sensitive_data=lambda ctx: {'x': 'v'}, browser_agent=factory),
            BrowserUse[None](
                browser_profile=lambda ctx: BrowserProfile(allowed_domains=None),
                sensitive_data={'x': 'v'},
                browser_agent=factory,
            ),
            BrowserUse[None](
                browser_profile=lambda ctx: BrowserProfile(allowed_domains=['*.example.com']),
                sensitive_data={'x': 'v'},
                browser_agent=factory,
            ),
        ):
            with pytest.raises(ValueError, match='Flat `sensitive_data` values require'):
                await _run_browse(cap, _ctx())
        assert factory.requests == []

        # Prohibited-domains threshold enforced on callable profile.
        cap_thresh = BrowserUse[None](
            browser_profile=lambda ctx: BrowserProfile(
                prohibited_domains=[f'site{i}.com' for i in range(DOMAIN_OPTIMIZATION_THRESHOLD)]
            ),
            block_ip_addresses=False,
            browser_agent=factory,
        )
        with pytest.raises(ValueError, match='by exact hostname only'):
            await _run_browse(cap_thresh, _ctx())
        assert factory.requests == []

        # Callable profile with explicit hostname allowlist satisfies static & callable flat secrets; capability allowlist overrides empty profile allowlist.
        cap_ok = BrowserUse[None](
            browser_profile=lambda ctx: BrowserProfile(allowed_domains=['safe.example']),
            sensitive_data={'x_password': 'hunter2'},
            browser_agent=factory,
        )
        await _run_browse(cap_ok, _ctx())
        assert factory.requests[0].sensitive_data == {
            'http*://safe.example': {'x_password': 'hunter2'},
            'http*://www.safe.example': {'x_password': 'hunter2'},
        }

        cap_override = BrowserUse[None](
            browser_profile=lambda ctx: BrowserProfile(allowed_domains=[]),
            allowed_domains=['safe.example'],
            browser_agent=factory,
        )
        await _run_browse(cap_override, _ctx())
        assert factory.requests[1].browser_session.browser_profile.allowed_domains == [
            'http*://safe.example',
            'http*://www.safe.example',
        ]

        # Static profile with dynamic `sensitive_data` deep-copies the profile per run.
        static_p = BrowserProfile(allowed_domains=['https://safe.example'], args=['--lang=en-US'])
        cap_static_p = BrowserUse[None](
            browser_profile=static_p,
            sensitive_data=lambda ctx: {'https://safe.example': {'k': 'v'}},
            browser_agent=factory,
        )
        await _run_browse(cap_static_p, _ctx())
        sp_static = factory.requests[2].browser_session.browser_profile
        assert sp_static.allowed_domains == ['https://safe.example/*']
        assert sp_static.args == ['--lang=en-US'] and sp_static.args is not static_p.args

    @pytest.mark.parametrize('field_name', ['cdp_url', 'browser_profile', 'allowed_domains', 'sensitive_data'])
    def test_agent_scope_rejects_per_run_callables(self, field_name: str) -> None:
        def noop(ctx: RunContext[None]) -> None:
            return None  # pragma: no cover

        kwargs: dict[str, object] = {field_name: noop}
        with pytest.raises(
            UserError, match=r"`BrowserUse\(session_scope='agent'\)`.*cannot be combined with per-run callable"
        ):
            BrowserUse[None](session_scope='agent', **kwargs)  # type: ignore[arg-type]
        if field_name == 'cdp_url':
            with pytest.raises(
                UserError,
                match=r"`BrowserUseToolset\(session_scope='agent'\)`.*cannot be combined with callable `cdp_url`",
            ):
                BrowserUseToolset[None](
                    browser_agent=_success_factory(),
                    llm=None,
                    browser_profile=None,
                    allowed_domains=None,
                    block_ip_addresses=True,
                    headless=None,
                    max_steps=10,
                    use_vision=True,
                    output_schema=None,
                    sensitive_data=None,
                    extend_system_message=None,
                    settings=BrowserAgentSettings(),
                    session_scope='agent',
                    cdp_url=noop,  # type: ignore[arg-type]
                )

    async def test_callable_sensitive_data_excludes_evaluate_upfront_on_custom_tools(
        self, kill_calls: list[BrowserSession]
    ) -> None:
        custom_tools = Tools[None]()
        factory = _success_factory()
        cap = BrowserUse[bool](
            sensitive_data=lambda ctx: {'https://example.com': {'x': 'v'}} if ctx.deps else None,
            agent_settings=BrowserAgentSettings(tools=custom_tools),
            browser_agent=factory,
        )
        assert 'evaluate' not in custom_tools.registry.registry.actions
        for flag in (False, True):
            ctx = RunContext[bool](deps=flag, model=TestModel(), usage=RunUsage(), prompt=None, messages=[], run_step=1)
            await _run_browse(cap, ctx, 'go')
        assert all(req.settings.tools is custom_tools for req in factory.requests)

    async def test_cdp_url_credentials_are_scrubbed_from_exceptions(self, kill_calls: list[BrowserSession]) -> None:
        class _BrokenStrError(Exception):
            def __init__(self, payload: object) -> None:
                self.payload = payload

            def __str__(self) -> str:
                if isinstance(self.payload, str):
                    raise AttributeError('bad str')
                return f'status={self.payload}'

        class _AlteredStrError(Exception):
            def __str__(self) -> str:
                return f'wrapped:{super().__str__()}'

        def raising_factory(exc: Exception) -> _FakeFactory:
            return _FakeFactory(_FakeBrowserAgent(_FakeHistory(), error=exc))

        # Direct timeout, IPv6, userinfo (including short password & username token), bare query, path token,
        # malformed port/bracket URLs, trailing punctuation, and preserved unrelated URLs.
        cases: list[tuple[str, str, str, tuple[str, ...]]] = [
            (
                'ws://127.0.0.1:9222/?token=MARKERTOKEN',
                'connect() timed out: ws://127.0.0.1:9222/?token=MARKERTOKEN and '
                'http://127.0.0.1:9222/json/version?token=MARKERTOKEN '
                '(ref https://example.com/docs/page) echoed MARKERTOKEN',
                'ws://127.0.0.1:9222',
                ('MARKERTOKEN',),
            ),
            (
                'https://USERTOKEN123:hunter2@cdp.example/devtools/PATHTOKEN123?BARETOKEN123&k=&x=1',
                'failed USERTOKEN123 hunter2 PATHTOKEN123 BARETOKEN123 "https://cdp.example:bad"',
                '<cdp_url>',
                ('hunter2', 'USERTOKEN123', 'PATHTOKEN123', 'BARETOKEN123'),
            ),
            (
                'ws://[::1]:9222/?token=IPV6SECRET99',
                'failed ws://[::1]:9222/?token=IPV6SECRET99',
                'ws://[::1]:9222',
                ('IPV6SECRET99',),
            ),
            (
                'ws://user:SUPERSECRET/pw@127.0.0.1:1/x',
                "Port could not be cast to integer value as 'SUPERSECRET'",
                'REDACTED',
                ('SUPERSECRET',),
            ),
            (
                'ws://user:hunter2/pw@127.0.0.1:1/x',
                "Port could not be cast to integer value as 'hunter2'",
                'REDACTED',
                ('hunter2',),
            ),
            (
                'ws://[::1/?token=UNCLOSED99',
                'bad bracket UNCLOSED99',
                'REDACTED',
                ('UNCLOSED99',),
            ),
            (
                'ws:///?token=NOHOSTSECRET',
                'failed ws:///?token=NOHOSTSECRET',
                '<cdp_url>',
                ('NOHOSTSECRET',),
            ),
        ]
        for url, raw_msg, expected_fragment, secrets in cases:
            cap = BrowserUse[str](cdp_url=lambda ctx: ctx.deps, browser_agent=raising_factory(RuntimeError(raw_msg)))
            ctx = RunContext[str](deps=url, model=TestModel(), usage=RunUsage(), prompt=None, messages=[], run_step=1)
            with pytest.raises(RuntimeError) as exc_info:
                await _run_browse(cap, ctx, 'go')
            msg = str(exc_info.value)
            assert expected_fragment in msg and all(secret not in msg for secret in secrets)
            assert exc_info.value.__cause__ is None and exc_info.value.__suppress_context__ is True
        # Unrelated URLs survive error scrubbing untouched.
        ref_ctx = RunContext[str](
            deps='ws://127.0.0.1:9222/?token=MARKERTOKEN',
            model=TestModel(),
            usage=RunUsage(),
            prompt=None,
            messages=[],
            run_step=1,
        )
        with pytest.raises(RuntimeError, match=r'https://example\.com/docs/page'):
            await _run_browse(
                BrowserUse[str](cdp_url=lambda c: c.deps, browser_agent=raising_factory(RuntimeError(cases[0][1]))),
                ref_ctx,
            )

        # Chained __cause__, broken/altered exception rebuilds, factory-time errors, clean passthrough, and no-cred URL.
        url = 'ws://127.0.0.1:9222/?token=CHAINSECRET'
        ctx = RunContext[str](deps=url, model=TestModel(), usage=RunUsage(), prompt=None, messages=[], run_step=1)
        wrapped = RuntimeError('outer failure')
        wrapped.__cause__ = RuntimeError(f'CDP connection to {url} timed out')
        with pytest.raises(RuntimeError, match='outer failure') as exc_info:
            await _run_browse(BrowserUse[str](cdp_url=lambda c: c.deps, browser_agent=raising_factory(wrapped)), ctx)
        assert exc_info.value.__cause__ is None and exc_info.value.__suppress_context__ is True

        broken = _BrokenStrError(503)
        broken.__cause__ = RuntimeError(f'boom {url}')
        with pytest.raises(RuntimeError, match=r'_BrokenStrError: status=503'):
            await _run_browse(BrowserUse[str](cdp_url=lambda c: c.deps, browser_agent=raising_factory(broken)), ctx)

        altered = _AlteredStrError(f'boom {url}')
        with pytest.raises(RuntimeError, match=r'_AlteredStrError: wrapped:boom ws://127\.0\.0\.1:9222'):
            await _run_browse(BrowserUse[str](cdp_url=lambda c: c.deps, browser_agent=raising_factory(altered)), ctx)

        def failing_factory(request: BrowserTask) -> _FakeBrowserAgent:
            raise RuntimeError(f'early connect {request.browser_session.cdp_url}')

        with pytest.raises(RuntimeError) as exc_info:
            await _run_browse(BrowserUse[str](cdp_url=lambda c: c.deps, browser_agent=failing_factory), ctx)
        assert 'CHAINSECRET' not in str(exc_info.value) and 'ws://127.0.0.1:9222' in str(exc_info.value)

        clean_cause = ValueError('root cause')
        clean_err = RuntimeError('unrelated https://example.com/ok')
        clean_err.__cause__ = clean_cause
        with pytest.raises(RuntimeError) as exc_info:
            await _run_browse(BrowserUse[str](cdp_url=lambda c: c.deps, browser_agent=raising_factory(clean_err)), ctx)
        assert exc_info.value is clean_err and exc_info.value.__cause__ is clean_cause

        no_cred = 'ws://cdp.example/ws/path'
        with pytest.raises(RuntimeError) as exc_info:
            await _run_browse(
                BrowserUse[str](
                    cdp_url=lambda c: c.deps, browser_agent=raising_factory(RuntimeError(f'err {no_cred}'))
                ),
                RunContext[str](
                    deps=no_cred, model=TestModel(), usage=RunUsage(), prompt=None, messages=[], run_step=1
                ),
            )
        assert str(exc_info.value) == 'err ws://cdp.example'

    async def test_cdp_url_credentials_are_scrubbed_from_outputs_and_discovered_endpoints(
        self, kill_calls: list[BrowserSession]
    ) -> None:
        class _Output(BaseModel):
            summary: str
            url: str
            score: float = 1.0

        cfg_url = 'http://cfg.example:9222/?token=CFGSECRET99'
        disc_url = 'ws://disc.example:9223/devtools/browser/DISCSECRET99'

        class _MutatingAgent:
            def __init__(self, session: BrowserSession, history: _FakeHistory, error: Exception | None) -> None:
                self._session = session
                self._history = history
                self._error = error

            async def run(self, max_steps: int = 500) -> _FakeHistory:
                self._session.browser_profile.cdp_url = disc_url
                if self._error is not None:
                    raise self._error
                return self._history

        def mutating_factory(history: _FakeHistory, error: Exception | None = None):
            def build(request: BrowserTask) -> _MutatingAgent:
                return _MutatingAgent(request.browser_session, history, error)

            return build

        cfg_ctx = RunContext[str](
            deps=cfg_url, model=TestModel(), usage=RunUsage(), prompt=None, messages=[], run_step=1
        )
        with pytest.raises(RuntimeError) as exc_info:
            await _run_browse(
                BrowserUse[str](
                    cdp_url=lambda c: c.deps,
                    browser_agent=mutating_factory(_FakeHistory(), error=RuntimeError(f'err CFGSECRET99 {disc_url}')),
                ),
                cfg_ctx,
            )
        assert 'CFGSECRET99' not in str(exc_info.value) and 'DISCSECRET99' not in str(exc_info.value)

        step_out = await _run_browse(
            BrowserUse[str](
                cdp_url=lambda c: c.deps,
                browser_agent=mutating_factory(_FakeHistory(result=None, step_errors=[f'failed {cfg_url} {disc_url}'])),
            ),
            cfg_ctx,
        )
        assert 'CFGSECRET99' not in step_out and 'DISCSECRET99' not in step_out

        text_out = await _run_browse(
            BrowserUse[str](
                cdp_url=lambda c: c.deps,
                browser_agent=mutating_factory(
                    _FakeHistory(result=f'see https://cfg.example:9222/docs/page not {cfg_url} or DISCSECRET99')
                ),
            ),
            cfg_ctx,
        )
        assert 'CFGSECRET99' not in text_out and 'DISCSECRET99' not in text_out
        assert 'https://cfg.example:9222/docs/page' in text_out

        json_out = await _run_browse(
            BrowserUse[str](
                cdp_url=lambda c: c.deps,
                output_schema=_Output,
                browser_agent=mutating_factory(
                    _FakeHistory(
                        result='ok',
                        structured=_Output(
                            summary=f'tok {cfg_url} DISCSECRET99',
                            url='https://cfg.example:9222/page',
                            score=float('nan'),
                        ),
                    )
                ),
            ),
            cfg_ctx,
        )
        assert 'CFGSECRET99' not in json_out and 'DISCSECRET99' not in json_out
        assert 'https://cfg.example:9222/page' in json_out and json.loads(json_out)['score'] is None

        class _ConstantsOutput(BaseModel):
            model_config = ConfigDict(ser_json_inf_nan='constants')
            score: float

        const_out = await _run_browse(
            BrowserUse[str](
                cdp_url=lambda c: c.deps,
                output_schema=_ConstantsOutput,
                browser_agent=mutating_factory(
                    _FakeHistory(result='ok', structured=_ConstantsOutput(score=float('nan')))
                ),
            ),
            cfg_ctx,
        )
        assert const_out == '{"score":NaN}'

        # Plain path words (`chromium`), non-credential params (`proxy=residential`), and trailing-slash origins
        # are not corrupted in final answers while real tokens are redacted.
        bl_url = 'wss://production-sfo.browserless.io/chromium?token=BLSECRET99&proxy=residential'
        bl_out = await _run_browse(
            BrowserUse[str](
                cdp_url=lambda c: c.deps,
                browser_agent=_success_factory(
                    'See https://www.chromium.org/chromium-projects/ for residential use (tok BLSECRET99)'
                ),
            ),
            RunContext[str](deps=bl_url, model=TestModel(), usage=RunUsage(), prompt=None, messages=[], run_step=1),
        )
        assert bl_out == 'See https://www.chromium.org/chromium-projects/ for residential use (tok REDACTED)'

        slash_out = await _run_browse(
            BrowserUse[str](
                cdp_url=lambda c: c.deps,
                browser_agent=_success_factory('Visit https://cdp.example/docs/page'),
            ),
            RunContext[str](
                deps='https://cdp.example/', model=TestModel(), usage=RunUsage(), prompt=None, messages=[], run_step=1
            ),
        )
        assert slash_out == 'Visit https://cdp.example/docs/page'

        # Shared `'agent'` session retains the originally configured cdp_url across calls after connect() overwrites it.
        shared_cap = BrowserUse[None](
            cdp_url=cfg_url,
            session_scope='agent',
            browser_agent=mutating_factory(_FakeHistory(result=f'saw {cfg_url} and {disc_url}')),
        )
        async with shared_cap:
            out1 = await _run_browse(shared_cap, _ctx())
            out2 = await _run_browse(shared_cap, _ctx())
        assert 'CFGSECRET99' not in out1 and 'DISCSECRET99' not in out1
        assert 'CFGSECRET99' not in out2 and 'DISCSECRET99' not in out2

        with pytest.raises(ValidationError) as validation_info:
            _Output.model_validate({'summary': f'leaked {cfg_url}', 'url': 123})
        with pytest.raises(ModelRetry) as retry_info:
            await _run_browse(
                BrowserUse[str](
                    cdp_url=lambda c: c.deps,
                    output_schema=_Output,
                    browser_agent=mutating_factory(_FakeHistory(result='bad', structured_error=validation_info.value)),
                ),
                cfg_ctx,
            )
        assert 'CFGSECRET99' not in str(retry_info.value) and retry_info.value.__cause__ is None
