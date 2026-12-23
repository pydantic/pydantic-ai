"""Tests for the `CDPBrowser` capability.

Chrome is faked throughout: `FakeChrome` answers the DevTools Protocol over a real in-process websocket, and a fake
process stands in for the browser `launch_chrome` starts, so no Chrome binary runs. What a real Chrome does with
these commands is checked by the hand-run `scripts/cdp_browser_smoke.py`.

None of these is a VCR test: `CDPBrowser` drives Chrome over a websocket rather than a model provider's HTTP API, so
there is no provider request for a cassette to record. The agents run on `FunctionModel`, which scripts the tool calls.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import socket
import sys
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import anyio
import pytest
from inline_snapshot import snapshot
from pydantic import JsonValue

from pydantic_ai import Agent, AgentRunResult, RunContext, RunUsage
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.capabilities.abstract import CapabilityOrdering
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness import CDPBrowser, _browser_egress as egress_module, _browser_proxy as proxy_module
from pydantic_ai_harness.cdp_browser import (
    DEFAULT_ALLOWED_CDP_METHODS,
    FILE_UPLOAD_CDP_METHODS,
    CDPBrowserToolset,
    EgressPolicy,
    EgressRequest,
    OutsideUpload,
    _client as client_module,
    _toolset as toolset_module,
    uploads_outside,
)
from tests._ports import reserve_loopback_port
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.conftest import no_leaked_tasks
from tests.function_model_prefix import TOOLS_CHANGE_MID_RUN
from tests.harness._legacy_durable_wrappers import (
    LEGACY_DURABLE_WRAPPERS,
    LEGACY_WRAPPER_NOUNS,
    LegacyDurableWrapper,
    wrap_in_legacy_durable_agent,
)
from tests.harness._socks_client import (
    PUBLIC_ADDRESS,
    EchoServer,
    dial_public_on_loopback,
    ipv4,
    ipv6,
    name,
    rebind_after_first_lookup,
    serve_echo,
    socks_connect,
    socks_handshake,
)

from ._fake_chrome import PAGE_SESSION, FakeChrome, FakeProcess, is_object_dict, pause_expression


def calls_then_reply(*calls: dict[str, object]) -> FunctionModel:
    """A model that makes each `browser_cdp` call in turn, then replies."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = len(tool_returns(messages))
        if step < len(calls):
            return ModelResponse(parts=[ToolCallPart('browser_cdp', calls[step])])
        return ModelResponse(parts=[TextPart('done')])

    return FunctionModel(respond)


def tool_returns(messages: list[ModelMessage]) -> list[object]:
    return [part.content for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]


def evaluate(expression: str, **extra: object) -> dict[str, object]:
    return {'method': 'Runtime.evaluate', 'params': {'expression': expression, 'returnByValue': True}, **extra}


def profile_of(chrome: FakeChrome) -> Path:
    return Path(next(arg for arg in chrome.launches[-1] if arg.startswith('--user-data-dir=')).split('=', 1)[1])


def commands(chrome: FakeChrome, session_id: str | None) -> list[str]:
    return [method for session, method, _ in chrome.received if session == session_id]


def claimed_profile(path: Path) -> Path:
    """A profile directory an earlier `CDPBrowser` run created, which a run may fill in before launching on it."""
    path.mkdir(mode=0o700, parents=True)
    (path / 'pydantic-ai-cdp-browser.json').write_text('{}')
    return path


@asynccontextmanager
async def launched(capability: CDPBrowser[object]) -> AsyncGenerator[None]:
    """A run that has launched Chrome on the capability's profile and is still going."""
    async with capability:
        await Agent(calls_then_reply(), capabilities=[capability]).run('first')
        yield


class WaitedCondition(anyio.Condition):
    """A profile lock that tells when a run blocks on it: a launching run on its peers, or a run on a closing launch."""

    def __init__(self) -> None:
        super().__init__()
        self.waited = anyio.Event()

    async def wait(self) -> None:
        self.waited.set()  # the waiter of this event resumes only once the wait below blocks
        await super().wait()


def watched_profile_lock(monkeypatch: pytest.MonkeyPatch, profile: Path) -> WaitedCondition:
    lock = WaitedCondition()
    monkeypatch.setitem(client_module.PROFILE_LOCKS, profile.resolve(), lock)
    return lock


class TestCDPBrowser:
    async def test_each_run_gets_its_own_browser(self, chrome: FakeChrome):
        agent = Agent(
            calls_then_reply(
                {
                    'method': 'Page.navigate',
                    'params': {'url': 'https://example.com'},
                    'wait_for_event': 'Page.loadEventFired',
                },
                evaluate('document.title'),
            ),
            capabilities=[CDPBrowser()],
        )
        result = await agent.run('title?')
        assert tool_returns(result.all_messages()) == snapshot(
            [
                {'result': {'frameId': 'PAGE-TARGET'}, 'event': {'timestamp': 1.0}},
                {'result': {'type': 'string', 'value': 'Example Domain'}},
            ]
        )
        assert chrome.verdicts == [('https://example.com', 'continue')]
        assert not profile_of(chrome).exists()
        await agent.run('again')
        assert len(chrome.launches) == 2
        assert chrome.launches[0][:2] == ['/fake/chrome', '--headless=new'] and '--no-sandbox' not in chrome.launches[0]
        assert commands(chrome, None) == snapshot(
            [
                'Browser.setDownloadBehavior',
                'Target.setAutoAttach',
                'Browser.close',
                'Browser.setDownloadBehavior',
                'Target.setAutoAttach',
                'Browser.close',
            ]
        )
        assert commands(chrome, PAGE_SESSION)[:7] == snapshot(
            [
                'Fetch.enable',
                'Page.enable',
                'Page.addScriptToEvaluateOnNewDocument',
                'Target.setAutoAttach',
                'Runtime.runIfWaitingForDebugger',
                'Page.navigate',
                'Fetch.continueRequest',
            ]
        )
        assert [params for _, method, params in chrome.received if method == 'Browser.setDownloadBehavior'] == [
            {'behavior': 'deny'}
        ] * 2
        # Chrome exited when it was asked to, so there was no process group left to kill.
        assert chrome.killed_groups == []
        # Only a kept profile has stored service workers to skip, which takes the `Network` domain.
        assert not [method for _, method, _ in chrome.received if method.startswith('Network.')]

    async def test_launch_options_reach_chrome(self, chrome: FakeChrome):
        capability = CDPBrowser(headless=False, chrome_sandbox=False, chrome_path='/opt/chrome/chrome')
        await Agent(calls_then_reply(), capabilities=[capability]).run('hi')
        args = chrome.launches[0]
        assert args[0] == '/opt/chrome/chrome'
        assert '--no-sandbox' in args and '--headless=new' not in args

    async def test_chrome_launches_with_the_guard_flags(self, chrome: FakeChrome):
        await Agent(calls_then_reply(), capabilities=[CDPBrowser()]).run('hi')
        assert [arg for arg in chrome.launches[0] if arg.startswith('--disable-features=')] == [
            '--disable-features=FedCm,Reporting,NetworkErrorLogging,WebPayments'
        ]
        assert '--disable-extensions' not in chrome.launches[0]

    async def test_chrome_launches_with_the_guard_preferences(self, chrome: FakeChrome):
        await Agent(calls_then_reply(), capabilities=[CDPBrowser()]).run('hi')
        assert chrome.preferences == [{'net': {'network_prediction_options': 2}}]

    async def test_devtools_skips_a_proxy_from_the_environment(
        self, chrome: FakeChrome, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv('http_proxy', f'http://127.0.0.1:{reserve_loopback_port()}')
        for variable in ('no_proxy', 'NO_PROXY'):
            monkeypatch.delenv(variable, raising=False)
        result = await Agent(calls_then_reply(evaluate('document.title')), capabilities=[CDPBrowser()]).run('hi')
        assert tool_returns(result.all_messages()) == [{'result': {'type': 'string', 'value': 'Example Domain'}}]

    async def test_disallowed_commands_and_urls_are_refused(self, chrome: FakeChrome):
        agent = Agent(
            calls_then_reply(
                {'method': 'Browser.close'},
                {'method': 'Page.navigate', 'params': {'url': 'file:///etc/passwd'}},
                # a success between refusals, so they stay under the three retries allowed in a row
                evaluate('document.title'),
                {'method': 'Page.navigate', 'params': {'url': 'http://169.254.169.254/latest/meta-data/'}},
                {'method': 'Page.navigate', 'params': {'url': 'https://elsewhere.org/'}},
                evaluate('document.title'),
                {'method': 'Page.navigate', 'params': {'url': 'https://[example.com/'}},
            ),
            capabilities=[CDPBrowser(allowed_domains=['example.com'])],
        )
        result = await agent.run('go')
        refusals = tool_returns(result.all_messages())
        assert str(refusals[0]).startswith('Browser.close is not allowed, allowed commands: DOM.describeNode, ')
        assert refusals[1:] == snapshot(
            [
                "Only http and https URLs can be opened, got 'file:///etc/passwd'",
                {'result': {'type': 'string', 'value': 'Example Domain'}},
                "'http://169.254.169.254/latest/meta-data/' is refused by the egress policy: blocked private or link-local address",
                "'https://elsewhere.org/' is refused by the egress policy: domain not in allowed_domains",
                {'result': {'type': 'string', 'value': 'Example Domain'}},
                "'https://[example.com/' is not a valid URL",
            ]
        )
        assert 'Page.navigate' not in commands(chrome, PAGE_SESSION)

    async def test_a_kept_profile_skips_service_workers_and_hides_network_events(
        self, chrome: FakeChrome, tmp_path: Path
    ):
        navigate = {'method': 'Page.navigate', 'params': {'url': 'https://example.com'}}
        agent = Agent(
            calls_then_reply(
                {**navigate, 'wait_for_event': 'Network.requestWillBeSentExtraInfo'},
                {**navigate, 'wait_for_event': 'Page.loadEventFired'},
            ),
            capabilities=[CDPBrowser(user_data_dir=tmp_path / 'profile')],
        )
        result = await agent.run('go')
        assert tool_returns(result.all_messages()) == [
            'Network.requestWillBeSentExtraInfo is not allowed: wait only for events of DOM, Input, Page, Runtime',
            {'result': {'frameId': 'PAGE-TARGET'}, 'event': {'timestamp': 1.0}},
        ]
        sent = [method for _, method, _ in chrome.received]
        assert sent.index('Network.enable') < sent.index('Network.setBypassServiceWorker')
        assert sent.count('Page.navigate') == 1

    async def test_allowed_methods_can_be_narrowed(self, chrome: FakeChrome):
        agent = Agent(
            calls_then_reply({'method': 'Input.insertText', 'params': {'text': 'hi'}}),
            capabilities=[CDPBrowser(allowed_methods=['Runtime.evaluate'])],
        )
        result = await agent.run('go')
        assert tool_returns(result.all_messages()) == [
            'Input.insertText is not allowed, allowed commands: Runtime.evaluate'
        ]

    async def test_instructions_describe_the_tool_and_its_reach(self, chrome: FakeChrome):
        seen: list[str | None] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.append(info.instructions)
            assert [t.name for t in info.function_tools] == ['browser_cdp']
            return ModelResponse(parts=[TextPart('ok')])

        await Agent(FunctionModel(respond), capabilities=[CDPBrowser(allowed_domains=['example.com'])]).run('hi')
        assert seen[0] is not None and 'Chrome DevTools Protocol' in seen[0]
        assert seen[0].splitlines()[-1] == snapshot(
            "Hosts that top-level navigation and page scripts' data requests (`fetch`, XHR, EventSource, `sendBeacon`, "
            'WebSocket) may reach: example.com (and their subdomains) (private/internal addresses blocked). '
            "A refused URL or request returns the policy's refusal or fails with `net::ERR_BLOCKED_BY_CLIENT` or "
            '`net::ERR_SOCKS_CONNECTION_FAILED`; a refused WebSocket fails to connect.'
        )

    async def test_instructions_name_a_non_default_reach(self, chrome: FakeChrome):
        """A policy that bounds other kinds of request is described by the policy, not by the default sentence."""
        seen: list[str | None] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.append(info.instructions)
            return ModelResponse(parts=[TextPart('ok')])

        policy = EgressPolicy(allowed_domains=['example.com'], allowlist_reach=frozenset({'subresource'}))
        await Agent(FunctionModel(respond), capabilities=[CDPBrowser(policy=policy)]).run('hi')
        assert seen[0] is not None
        assert seen[0].splitlines()[-1] == snapshot(
            'Hosts the browser may reach: example.com (and their subdomains) (allowlist bounds subresource) '
            '(private/internal addresses blocked). '
            "A refused URL or request returns the policy's refusal or fails with `net::ERR_BLOCKED_BY_CLIENT` or "
            '`net::ERR_SOCKS_CONNECTION_FAILED`; a refused WebSocket fails to connect.'
        )

    async def test_every_target_is_guarded(self, chrome: FakeChrome):
        """Requests from the page, its frames, a popup and workers all wait for the egress policy's verdict.

        A dedicated worker has no `Fetch` domain, so its requests are paused on its page's session; any other target
        whose requests cannot be paused is never resumed.
        """
        chrome.child_targets = [
            {'sessionId': 'iframe-session', 'targetId': 'IFRAME-TARGET', 'type': 'iframe'},
            {'sessionId': 'popup-session', 'targetId': 'POPUP-TARGET', 'type': 'page'},
            {'sessionId': 'worker-session', 'targetId': 'WORKER-TARGET', 'type': 'worker'},
            {'sessionId': 'shared-session', 'targetId': 'SHARED-TARGET', 'type': 'shared_worker'},
            # stands in for any target type Chrome offers no `Fetch` domain on
            {'sessionId': 'worklet-session', 'targetId': 'WORKLET-TARGET', 'type': 'auction_worklet'},
        ]
        chrome.error_targets = {'auction_worklet'}
        requests = [
            pause_expression('https://example.com/'),
            pause_expression('https://other.org/'),
            pause_expression('https://other.org/frame', frame_id='CHILD-FRAME'),
            pause_expression('https://cdn.other.org/logo.png', resource_type='Image'),
            pause_expression('https://other.org/api', resource_type='Fetch'),
            pause_expression(
                'http://10.0.0.1/', resource_type='Document', frame_id='IFRAME-TARGET', session_id='iframe-session'
            ),
            pause_expression('https://other.org/', frame_id='POPUP-TARGET', session_id='popup-session'),
            pause_expression('https://other.org/frame', session_id='unknown-session'),
            pause_expression(
                'http://10.0.0.2/', resource_type='Fetch', frame_id='SHARED-TARGET', session_id='shared-session'
            ),
        ]
        agent = Agent(
            calls_then_reply(*(evaluate(request) for request in requests)),
            capabilities=[CDPBrowser(allowed_domains=['example.com'])],
        )
        await agent.run('go')
        assert chrome.verdicts == snapshot(
            [
                ('https://example.com/', 'continue'),
                ('https://other.org/', 'fail'),
                ('https://other.org/frame', 'continue'),
                ('https://cdn.other.org/logo.png', 'continue'),
                ('https://other.org/api', 'fail'),
                ('http://10.0.0.1/', 'fail'),
                ('https://other.org/', 'fail'),
                ('https://other.org/frame', 'continue'),
                ('http://10.0.0.2/', 'fail'),
            ]
        )
        assert commands(chrome, 'iframe-session') == snapshot(
            [
                'Fetch.enable',
                'Page.enable',
                'Page.addScriptToEvaluateOnNewDocument',
                'Target.setAutoAttach',
                'Runtime.runIfWaitingForDebugger',
                'Fetch.failRequest',
            ]
        )
        assert commands(chrome, 'worker-session') == ['Target.setAutoAttach', 'Runtime.runIfWaitingForDebugger']
        assert commands(chrome, 'shared-session') == snapshot(
            ['Fetch.enable', 'Target.setAutoAttach', 'Runtime.runIfWaitingForDebugger', 'Fetch.failRequest']
        )
        assert commands(chrome, 'worklet-session') == ['Fetch.enable']
        assert {params['errorReason'] for _, method, params in chrome.received if method == 'Fetch.failRequest'} == {
            'BlockedByClient'
        }

    async def test_a_redirect_is_guarded_hop_by_hop(self, chrome: FakeChrome):
        """Chrome pauses each redirect hop as a request of its own, so a hop to a refused host fails the navigation."""
        chrome.redirects = {'https://example.com/out': 'http://10.0.0.1/'}
        result = await Agent(
            calls_then_reply({'method': 'Page.navigate', 'params': {'url': 'https://example.com/out'}}),
            capabilities=[CDPBrowser()],
        ).run('go')
        assert tool_returns(result.all_messages()) == snapshot(
            [{'frameId': 'PAGE-TARGET', 'errorText': 'net::ERR_BLOCKED_BY_CLIENT'}]
        )
        assert chrome.verdicts == [('https://example.com/out', 'continue'), ('http://10.0.0.1/', 'fail')]

    async def test_a_target_chrome_never_answers_stays_paused(
        self, chrome: FakeChrome, monkeypatch: pytest.MonkeyPatch
    ):
        """The guard never resumes a target it could not guard, and the run still ends with the handler stopped."""
        chrome.child_targets = [{'sessionId': 'frame-session', 'targetId': 'FRAME-TARGET', 'type': 'iframe'}]
        chrome.unanswered_targets = {'iframe'}
        # Chrome ignoring close keeps the connection open, so the waiting handler is still running at teardown.
        chrome.ignore_close = True
        monkeypatch.setattr(client_module, 'SHUTDOWN_GRACE_SECONDS', 0.01)
        result = await Agent(calls_then_reply(evaluate('document.title')), capabilities=[CDPBrowser()]).run('go')
        assert tool_returns(result.all_messages()) == [{'result': {'type': 'string', 'value': 'Example Domain'}}]
        assert commands(chrome, 'frame-session') == ['Fetch.enable']
        assert chrome.killed_groups == [chrome.process.pid]
        assert not profile_of(chrome).exists()

    async def test_a_cancelled_run_still_closes_chrome(self, chrome: FakeChrome):
        """Teardown is shielded, so cancelling a run mid-command still closes Chrome and removes its profile."""
        agent = Agent(calls_then_reply(evaluate('hang')), capabilities=[CDPBrowser()])
        with no_leaked_tasks(), anyio.CancelScope() as scope:
            async with anyio.create_task_group() as tg:
                tg.start_soon(agent.run, 'go')
                await chrome.hanging.wait()
                scope.cancel()
        assert scope.cancelled_caught
        assert chrome.process.returncode == 0
        assert commands(chrome, None)[-1] == 'Browser.close'
        assert not profile_of(chrome).exists()

    async def test_instructions_follow_the_policy(self, chrome: FakeChrome):
        """A host added to the allowlist after construction is both allowed and named to the model."""
        seen: list[str | None] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.append(info.instructions)
            return ModelResponse(parts=[TextPart('ok')])

        domains = ['example.com']
        browser = CDPBrowser(allowed_domains=domains)
        domains.append('other.org')
        await Agent(FunctionModel(respond), capabilities=[browser]).run('hi')
        assert seen[0] is not None
        assert seen[0].splitlines()[-1] == snapshot(
            "Hosts that top-level navigation and page scripts' data requests (`fetch`, XHR, EventSource, `sendBeacon`, "
            'WebSocket) may reach: example.com, other.org (and their subdomains) (private/internal addresses blocked). '
            "A refused URL or request returns the policy's refusal or fails with `net::ERR_BLOCKED_BY_CLIENT` or "
            '`net::ERR_SOCKS_CONNECTION_FAILED`; a refused WebSocket fails to connect.'
        )

    async def test_malformed_messages_are_ignored(self, chrome: FakeChrome):
        """Messages no real Chrome sends are skipped rather than failing the run."""
        chrome.browser_events = [
            ['not', 'an', 'object'],
            {'neither': 'an id nor a method'},
            {'id': 987654, 'result': {}},
            {'method': 'Target.attachedToTarget', 'params': {'targetInfo': {'type': 'page'}}},
            {'method': 'Fetch.requestPaused', 'params': {'requestId': 'r', 'request': {'url': 'https://x.org'}}},
            {'method': 'Fetch.requestPaused', 'params': {'request': {}}, 'sessionId': PAGE_SESSION},
            {'method': 'Fetch.requestPaused', 'params': {'requestId': 'r', 'request': 'x'}, 'sessionId': PAGE_SESSION},
            {'method': 'Page.javascriptDialogOpening', 'params': {'type': 'alert'}},
            {'method': 'Page.loadEventFired', 'params': ['not', 'an', 'object'], 'sessionId': PAGE_SESSION},
        ]
        chrome.bare_replies = {'DOM.getDocument'}
        result = await Agent(
            calls_then_reply({'method': 'DOM.getDocument'}, evaluate('document.title')), capabilities=[CDPBrowser()]
        ).run('go')
        assert tool_returns(result.all_messages()) == [{}, {'result': {'type': 'string', 'value': 'Example Domain'}}]
        assert chrome.verdicts == []

    async def test_dialogs_are_dismissed(self, chrome: FakeChrome):
        """A dialog would block the page until it is answered; a `beforeunload` one is accepted so navigation proceeds."""
        result = await Agent(
            calls_then_reply(
                evaluate(json.dumps({'dialog': 'alert'})), evaluate(json.dumps({'dialog': 'beforeunload'}))
            ),
            capabilities=[CDPBrowser()],
        ).run('go')
        assert tool_returns(result.all_messages()) == snapshot(
            [{'result': {'type': 'boolean', 'value': False}}, {'result': {'type': 'boolean', 'value': True}}]
        )

    async def test_a_command_that_never_answers_times_out(self, chrome: FakeChrome):
        """The tool owns its deadline, so a hung page script is a retry and the tab is stopped and answers again."""
        result = await Agent(
            calls_then_reply(evaluate('hang', timeout=0.05), evaluate('document.title')), capabilities=[CDPBrowser()]
        ).run('go')
        assert tool_returns(result.all_messages()) == snapshot(
            [
                'Runtime.evaluate did not answer within 0.05s, so the page script was stopped; try a simpler command or a longer timeout',
                {'result': {'type': 'string', 'value': 'Example Domain'}},
            ]
        )
        assert 'Runtime.terminateExecution' in commands(chrome, PAGE_SESSION)

    async def test_a_timeout_must_be_positive(self, chrome: FakeChrome):
        """A deadline of zero would stop a page script that was never stuck."""
        result = await Agent(
            calls_then_reply(evaluate('document.title', timeout=0), evaluate('document.title')),
            capabilities=[CDPBrowser()],
        ).run('go')
        assert tool_returns(result.all_messages()) == snapshot(
            [
                [{'type': 'greater_than', 'loc': ['timeout'], 'msg': 'Input should be greater than 0', 'input': 0}],
                {'result': {'type': 'string', 'value': 'Example Domain'}},
            ]
        )
        assert commands(chrome, PAGE_SESSION).count('Runtime.evaluate') == 1
        assert 'Runtime.terminateExecution' not in commands(chrome, PAGE_SESSION)

    async def test_an_event_that_never_arrives_times_out(self, chrome: FakeChrome):
        """An abandoned waiter is dropped by the next event, or failed with the connection when none comes."""
        navigate: dict[str, object] = {'method': 'Page.navigate', 'params': {'url': 'https://example.com'}}
        stopped: dict[str, object] = {**navigate, 'wait_for_event': 'Page.frameStoppedLoading', 'timeout': 0.05}
        result = await Agent(
            calls_then_reply(stopped, {**navigate, 'wait_for_event': 'Page.loadEventFired'}, stopped),
            capabilities=[CDPBrowser()],
        ).run('go')
        timed_out = "Timed out after 0.05s waiting for 'Page.frameStoppedLoading'; the command returned {'frameId': 'PAGE-TARGET'}"
        assert tool_returns(result.all_messages()) == [
            timed_out,
            {'result': {'frameId': 'PAGE-TARGET'}, 'event': {'timestamp': 1.0}},
            timed_out,
        ]

    async def test_protocol_errors_are_retries(self, chrome: FakeChrome):
        chrome.errors = {'DOM.querySelector': 'Could not find node with given id'}
        result = await Agent(
            calls_then_reply({'method': 'DOM.querySelector', 'params': {'nodeId': 0, 'selector': 'x'}}),
            capabilities=[CDPBrowser()],
        ).run('go')
        assert tool_returns(result.all_messages()) == ['DOM.querySelector failed: Could not find node with given id']

    async def test_screenshots_are_image_content(self, chrome: FakeChrome):
        result = await Agent(
            calls_then_reply(
                {'method': 'Page.captureScreenshot'},
                {'method': 'Page.captureScreenshot', 'params': {'format': 'jpeg', 'quality': 50}},
            ),
            capabilities=[CDPBrowser()],
        ).run('go')
        assert tool_returns(result.all_messages()) == snapshot(
            ['Screenshot attached (image/png, 15 bytes).', 'Screenshot attached (image/jpeg, 15 bytes).']
        )
        images = [
            item
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, UserPromptPart)
            for item in part.content
            if isinstance(item, BinaryContent)
        ]
        assert [(image.data, image.media_type) for image in images] == [
            (chrome.screenshot, 'image/png'),
            (chrome.screenshot, 'image/jpeg'),
        ]

    @pytest.mark.parametrize(
        ('extra_bytes', 'expected'),
        [
            pytest.param(0, 'Screenshot attached (image/png, 5000000 bytes).', id='at-the-limit'),
            pytest.param(
                1,
                'Error: screenshot is 5000001 bytes, over the 5000000 byte image limit; '
                "capture a smaller `clip`, or pass `format: 'jpeg'` with a lower `quality`.",
                id='refused-after-decoding',
            ),
            pytest.param(
                3,
                'Error: screenshot is over the 5000000 byte image limit; '
                "capture a smaller `clip`, or pass `format: 'jpeg'` with a lower `quality`.",
                id='refused-before-decoding',
            ),
        ],
    )
    async def test_screenshot_size_limit(self, chrome: FakeChrome, extra_bytes: int, expected: str):
        """One byte over the limit still has base64 no longer than the limit's, so only the decoded size refuses it."""
        chrome.screenshot = bytes(toolset_module.MAX_SCREENSHOT_BYTES + extra_bytes)
        result = await Agent(calls_then_reply({'method': 'Page.captureScreenshot'}), capabilities=[CDPBrowser()]).run(
            'go'
        )
        assert tool_returns(result.all_messages()) == [expected]

    async def test_a_lost_connection_ends_the_run(self, chrome: FakeChrome, monkeypatch: pytest.MonkeyPatch):
        """A crashed Chrome is not something the model can retry; teardown still kills it."""
        monkeypatch.setattr(client_module, 'SHUTDOWN_GRACE_SECONDS', 0.01)
        with pytest.raises(ConnectionError, match='Chrome DevTools connection closed'):
            await Agent(calls_then_reply(evaluate('disconnect')), capabilities=[CDPBrowser()]).run('go')
        assert chrome.killed_groups == [chrome.process.pid]
        assert not profile_of(chrome).exists()

    async def test_the_toolset_must_be_entered(self):
        with pytest.raises(RuntimeError, match='must be entered'):
            await CDPBrowserToolset[None]().browser_cdp('Runtime.evaluate')

    async def test_nested_entry_shares_one_browser(self, chrome: FakeChrome):
        toolset = CDPBrowserToolset[None]()
        async with toolset:
            async with toolset:
                assert await toolset.browser_cdp('Runtime.evaluate', {'expression': '1'}) == {
                    'result': {'type': 'string', 'value': 'Example Domain'}
                }
            assert commands(chrome, None).count('Browser.close') == 0
        assert len(chrome.launches) == 1 and commands(chrome, None).count('Browser.close') == 1

    async def test_agent_scope_shares_one_browser_across_runs(self, chrome: FakeChrome):
        browser = CDPBrowser(session_scope='agent')
        agent = Agent(calls_then_reply(evaluate('document.title')), capabilities=[browser])
        async with browser:
            await agent.run('go')
            await agent.run('again')
            assert len(chrome.launches) == 1 and 'Browser.close' not in commands(chrome, None)
        assert commands(chrome, None).count('Browser.close') == 1 and not profile_of(chrome).exists()
        with pytest.raises(RuntimeError, match='is closed'):
            await Agent(calls_then_reply(evaluate('document.title')), capabilities=[browser]).run('after closing')
        assert len(chrome.launches) == 1

    async def test_agent_scope_starts_one_browser_for_concurrent_runs(self, chrome: FakeChrome):
        async with CDPBrowser(session_scope='agent') as browser:
            agent = Agent(TestModel(call_tools=[]), capabilities=[browser])
            async with anyio.create_task_group() as tg:
                tg.start_soon(agent.run, 'one')
                tg.start_soon(agent.run, 'two')
            assert len(chrome.launches) == 1
        assert chrome.process.returncode is not None

    async def test_aclose_during_a_run_closes_chrome_when_it_ends(self, chrome: FakeChrome):
        toolset = CDPBrowserToolset[None](session_scope='agent')
        async with toolset:
            await toolset.aclose()
            await toolset.aclose()
            assert 'Browser.close' not in commands(chrome, None)
            assert await toolset.browser_cdp('Runtime.evaluate', {'expression': '1'}) == {
                'result': {'type': 'string', 'value': 'Example Domain'}
            }
        assert commands(chrome, None).count('Browser.close') == 1
        with pytest.raises(RuntimeError, match='is closed'):
            async with toolset:
                pass  # pragma: no cover
        assert len(chrome.launches) == 1

    async def test_a_closed_run_scoped_toolset_starts_no_chrome(self, chrome: FakeChrome):
        toolset = CDPBrowserToolset[None]()
        await toolset.aclose()
        with pytest.raises(RuntimeError, match='is closed'):
            await Agent(calls_then_reply(evaluate('document.title')), deps_type=type(None), toolsets=[toolset]).run(
                'after closing'
            )
        assert chrome.launches == []

    async def test_aclose_before_a_browser_starts_still_closes(self, chrome: FakeChrome):
        async with CDPBrowser[None]():
            pass
        async with CDPBrowser(session_scope='agent') as browser:
            pass
        with pytest.raises(RuntimeError, match='is closed'):
            await Agent(calls_then_reply(evaluate('document.title')), capabilities=[browser]).run('after closing')
        assert chrome.launches == []

    async def test_agent_scope_runs_commands_one_at_a_time(self, chrome: FakeChrome):
        async with CDPBrowserToolset[None](session_scope='agent') as toolset, anyio.create_task_group() as tg:

            async def hung_call() -> None:
                with pytest.raises(ModelRetry):
                    await toolset.browser_cdp('Runtime.evaluate', {'expression': 'hang'}, timeout=0.05)

            tg.start_soon(hung_call)
            await chrome.hanging.wait()
            tg.start_soon(partial(toolset.browser_cdp, 'Runtime.evaluate', {'expression': 'document.title'}))
        sent = commands(chrome, PAGE_SESSION)
        assert sent.index('Runtime.terminateExecution') < len(sent) - 1 - sent[::-1].index('Runtime.evaluate')

    @pytest.mark.parametrize(
        'kept_profile, lost', [(False, 'page, history and sign-ins are'), (True, 'page and history are')]
    )
    async def test_agent_scope_replaces_a_browser_that_exited(
        self, chrome: FakeChrome, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kept_profile: bool, lost: str
    ):
        """A lost connection kills Chrome at once, and the next call launches another instead of failing every call."""
        monkeypatch.setattr(client_module, 'SHUTDOWN_GRACE_SECONDS', 0.01)
        profile = tmp_path / 'profile' if kept_profile else None
        async with CDPBrowser(session_scope='agent', user_data_dir=profile) as browser:
            with pytest.raises(ConnectionError):
                await Agent(calls_then_reply(evaluate('disconnect')), capabilities=[browser]).run('go')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await chrome.processes[0].wait()
            assert chrome.killed_groups == [chrome.processes[0].pid]
            if profile is not None:
                # The killed Chrome's port file stays behind, but its port no longer answers.
                (profile / 'DevToolsActivePort').write_text(f'{reserve_loopback_port()}\n/devtools/browser/gone\n')
            title = evaluate('document.title')
            result = await Agent(calls_then_reply(title, title), capabilities=[browser]).run('again')
            assert tool_returns(result.all_messages()) == [
                f'Chrome exited and was relaunched: the previous {lost} gone, so navigate again',
                {'result': {'type': 'string', 'value': 'Example Domain'}},
            ]
            assert len(chrome.launches) == 2
        # The reaped first Chrome's PID is never signalled again: another process may hold it by then.
        assert chrome.signalled_groups == [chrome.processes[0].pid, chrome.processes[1].pid]

    async def test_run_scope_does_not_replace_a_browser_that_exited(
        self, chrome: FakeChrome, monkeypatch: pytest.MonkeyPatch
    ):
        """Within one run, a Chrome that exited keeps failing rather than coming back blank."""
        monkeypatch.setattr(client_module, 'SHUTDOWN_GRACE_SECONDS', 0.01)
        async with CDPBrowserToolset[None]() as toolset:
            with pytest.raises(ConnectionError):
                await toolset.browser_cdp('Runtime.evaluate', {'expression': 'disconnect'})
            with pytest.raises(ConnectionError, match='Chrome DevTools connection closed'):
                await toolset.browser_cdp('Runtime.evaluate', {'expression': 'document.title'})
        assert len(chrome.launches) == 1

    @pytest.mark.parametrize(
        ('allowed_domains', 'block_private_addresses'),
        [
            pytest.param(['example.com'], True, id='allowed_domains'),
            pytest.param(None, False, id='block_private_addresses'),
        ],
    )
    def test_policy_excludes_the_shorthands(self, allowed_domains: list[str] | None, block_private_addresses: bool):
        with pytest.raises(UserError, match='Pass either policy or the allowed_domains/block_private_addresses'):
            CDPBrowser(
                policy=EgressPolicy(),
                allowed_domains=allowed_domains,
                block_private_addresses=block_private_addresses,
            )

    async def test_a_policy_decides_alone(self, chrome: FakeChrome):
        policy = EgressPolicy(blocked_domains=['ads.example.com'], block_private_addresses=False)
        agent = Agent(
            calls_then_reply(
                evaluate(pause_expression('http://127.0.0.1:8000/', resource_type='Fetch')),
                evaluate(pause_expression('https://ads.example.com/pixel.gif', resource_type='Image')),
            ),
            capabilities=[CDPBrowser(policy=policy)],
        )
        await agent.run('go')
        assert chrome.verdicts == [
            ('http://127.0.0.1:8000/', 'continue'),
            ('https://ads.example.com/pixel.gif', 'fail'),
        ]

    def test_from_spec(self):
        capability = CDPBrowser[None].from_spec(
            chrome_sandbox=False,
            allowed_methods=['Runtime.evaluate'],
            allowed_domains=['example.com'],
            session_scope='agent',
        )
        assert (
            capability.chrome_sandbox,
            capability.allowed_methods,
            capability.allowed_domains,
            capability.session_scope,
        ) == (False, ('Runtime.evaluate',), ['example.com'], 'agent')
        assert CDPBrowser[None].from_spec().allowed_methods == DEFAULT_ALLOWED_CDP_METHODS

    def test_methods_given_as_a_list_compare_equal(self):
        """The same commands as a list and as a tuple are one configuration, so `combine` keeps one browser."""
        assert CDPBrowser(allowed_methods=list(DEFAULT_ALLOWED_CDP_METHODS)) == CDPBrowser()


class TestCDPBrowserLaunch:
    async def test_chrome_that_exits_at_startup(self, chrome: FakeChrome):
        chrome.write_port, chrome.exit_on_start = False, True
        with pytest.raises(RuntimeError, match='Chrome exited with code 21 before opening its DevTools port'):
            await Agent(calls_then_reply(), capabilities=[CDPBrowser()]).run('hi')
        assert not profile_of(chrome).exists()

    async def test_chrome_that_never_opens_its_port(self, chrome: FakeChrome, monkeypatch: pytest.MonkeyPatch):
        chrome.write_port = False
        monkeypatch.setattr(client_module, 'STARTUP_TIMEOUT_SECONDS', 0.05)
        with pytest.raises(RuntimeError, match=r'Chrome did not open its DevTools port within 0\.05s'):
            await Agent(calls_then_reply(), capabilities=[CDPBrowser()]).run('hi')
        assert chrome.killed_groups == [chrome.process.pid]

    async def test_chrome_that_never_attaches_its_tab(self, chrome: FakeChrome, monkeypatch: pytest.MonkeyPatch):
        chrome.attach_page = False
        monkeypatch.setattr(toolset_module, 'SETUP_TIMEOUT_SECONDS', 0.05)
        with pytest.raises(RuntimeError, match=r'Chrome did not attach its first tab within 0\.05s'):
            await Agent(calls_then_reply(), capabilities=[CDPBrowser()]).run('hi')
        assert commands(chrome, None)[-1] == 'Browser.close'

    async def test_chrome_that_ignores_close_is_killed(self, chrome: FakeChrome, monkeypatch: pytest.MonkeyPatch):
        chrome.ignore_close = True
        monkeypatch.setattr(client_module, 'SHUTDOWN_GRACE_SECONDS', 0.01)
        await Agent(calls_then_reply(), capabilities=[CDPBrowser()]).run('hi')
        assert chrome.killed_groups == [chrome.process.pid]

    async def test_windows_kills_the_process_instead_of_its_group(
        self, chrome: FakeChrome, monkeypatch: pytest.MonkeyPatch
    ):
        chrome.ignore_close = True
        monkeypatch.setattr(client_module, 'SHUTDOWN_GRACE_SECONDS', 0.01)
        monkeypatch.setattr(sys, 'platform', 'win32')
        await Agent(calls_then_reply(), capabilities=[CDPBrowser()]).run('hi')
        assert chrome.process.returncode == -9
        assert chrome.killed_groups == []

    async def test_a_connection_lost_before_the_first_tab_fails_at_once(
        self, chrome: FakeChrome, monkeypatch: pytest.MonkeyPatch
    ):
        """The wait for the first tab ends with the connection, instead of running out its setup timeout."""
        monkeypatch.setattr(client_module, 'SHUTDOWN_GRACE_SECONDS', 0.01)
        chrome.close_after_auto_attach = True
        with pytest.raises(ConnectionError, match='Chrome DevTools connection closed'):
            await Agent(calls_then_reply(), capabilities=[CDPBrowser()]).run('hi')
        assert not profile_of(chrome).exists()

    async def test_profile_removal_is_retried(self, chrome: FakeChrome, monkeypatch: pytest.MonkeyPatch):
        """A child process still writing to the profile makes the first removal leave files behind."""
        rmtree = shutil.rmtree
        calls: list[object] = []

        def flaky_rmtree(path: Path, ignore_errors: bool = False) -> None:
            calls.append(path)
            if len(calls) > 1:
                rmtree(path, ignore_errors=ignore_errors)

        monkeypatch.setattr(shutil, 'rmtree', flaky_rmtree)
        await Agent(calls_then_reply(), capabilities=[CDPBrowser()]).run('hi')
        assert len(calls) == 2 and not profile_of(chrome).exists()

    async def test_a_profile_that_cannot_be_removed_is_left(self, chrome: FakeChrome, monkeypatch: pytest.MonkeyPatch):
        """Teardown gives up rather than failing a run that already finished."""
        rmtree = shutil.rmtree

        def keep(path: Path, ignore_errors: bool = False) -> None:
            pass

        monkeypatch.setattr(shutil, 'rmtree', keep)
        monkeypatch.setattr(client_module, 'PROFILE_REMOVAL_ATTEMPTS', 2)
        await Agent(calls_then_reply(), capabilities=[CDPBrowser()]).run('hi')
        profile = profile_of(chrome)
        assert profile.exists()
        rmtree(profile)

    @pytest.mark.parametrize(
        ('platform', 'found', 'expected'),
        [
            ('linux', {'chromium'}, 'chromium'),
            ('darwin', set[str](), None),
            ('win32', set[str](), 'windows'),
        ],
    )
    async def test_chrome_is_found(
        self,
        chrome: FakeChrome,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        platform: str,
        found: set[str],
        expected: str | None,
    ):
        windows_chrome = tmp_path / r'programs\Google\Chrome\Application\chrome.exe'
        windows_chrome.touch()
        monkeypatch.delenv('CHROME_PATH', raising=False)
        monkeypatch.setenv('PROGRAMFILES', str(tmp_path / 'programs'))
        monkeypatch.delenv('PROGRAMFILES(X86)', raising=False)
        monkeypatch.delenv('LOCALAPPDATA', raising=False)
        monkeypatch.setattr(sys, 'platform', platform)

        def which(name: str) -> str | None:
            return f'/usr/bin/{name}' if name in found else None

        monkeypatch.setattr(shutil, 'which', which)
        agent = Agent(calls_then_reply(), capabilities=[CDPBrowser()])
        if expected is None:
            # the macOS candidate is an absolute path, so a Chrome installed on the host would be found
            def not_a_file(self: Path) -> bool:
                return False

            monkeypatch.setattr(Path, 'is_file', not_a_file)
            with pytest.raises(FileNotFoundError, match='Chrome not found, set `CHROME_PATH`'):
                await agent.run('hi')
            return
        await agent.run('hi')
        launched = chrome.launches[0][0]
        assert launched == (str(windows_chrome) if expected == 'windows' else '/usr/bin/chromium')

    async def test_a_bare_name_in_the_working_directory_is_not_chrome(
        self, chrome: FakeChrome, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        (tmp_path / 'chromium').touch()
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv('CHROME_PATH', raising=False)
        monkeypatch.setattr(sys, 'platform', 'linux')

        def nowhere(name: str) -> None:
            return None

        monkeypatch.setattr(shutil, 'which', nowhere)
        with pytest.raises(FileNotFoundError, match='Chrome not found'):
            await Agent(calls_then_reply(), capabilities=[CDPBrowser()]).run('hi')

    async def test_chrome_path_from_the_environment(self, chrome: FakeChrome, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv('CHROME_PATH', '/env/chrome')
        await Agent(calls_then_reply(), capabilities=[CDPBrowser()]).run('hi')
        assert chrome.launches[0][0] == '/env/chrome'


def proxy_server(chrome: FakeChrome) -> str:
    return next(arg for arg in chrome.launches[-1] if arg.startswith('--proxy-server='))


def proxy_port(chrome: FakeChrome) -> int:
    """The port of the proxy Chrome sends WebSockets to, its `socks` entry."""
    return int(proxy_server(chrome).rsplit(':', 1)[1])


def http_proxy_port(chrome: FakeChrome) -> int:
    """The port of the proxy Chrome sends `http` and `https` to."""
    return int(proxy_server(chrome).split(';')[0].rsplit(':', 1)[1])


def small_receive_buffer() -> socket.socket:
    """A socket whose peer runs out of room as soon as its owner stops reading."""
    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    sock.setblocking(False)
    return sock


def stalling_listener() -> socket.socket:
    listener = small_receive_buffer()
    listener.bind(('127.0.0.1', 0))
    listener.listen()
    return listener


class AllowsEverything(EgressPolicy):
    """A policy override, whose hosts are still resolved so the proxy has addresses to connect to."""

    def refuse(self, request: EgressRequest) -> str | None:
        return None


@pytest.fixture
async def echo_server() -> AsyncIterator[EchoServer]:
    async with serve_echo() as server:
        yield server


def private_address(monkeypatch: pytest.MonkeyPatch) -> None:
    """Answer every lookup with loopback."""

    async def loopback(host: str) -> tuple[str, ...]:
        return ('127.0.0.1',)

    monkeypatch.setattr(egress_module, 'getaddrinfo', loopback)


async def guard_verdict(toolset: CDPBrowserToolset[None], url: str, resource_type: str = 'Document') -> object:
    """Have the fake page request `url`, and return what the egress guard answered."""
    expression = pause_expression(url, resource_type=resource_type)
    result = await toolset.browser_cdp('Runtime.evaluate', {'expression': expression, 'returnByValue': True})
    assert is_object_dict(result)
    value = result['result']
    assert is_object_dict(value)
    return value['value']


async def socks_reply(port: int, destination: bytes) -> bytes:
    """The proxy's answer to a CONNECT, with the connection closed again."""
    _, writer, reply = await socks_connect(port, destination)
    writer.close()
    await writer.wait_closed()
    return reply[:2]


class TestConnectionGuard:
    """With the private-address block on, Chrome sends `http` and `https` to a proxy that checks what it dials."""

    @pytest.mark.parametrize('block_private_addresses', [True, False], ids=['block', 'no-block'])
    async def test_chrome_is_launched_with_its_connections_on_the_proxies(
        self, chrome: FakeChrome, block_private_addresses: bool
    ):
        async with CDPBrowserToolset[None](policy=EgressPolicy(block_private_addresses=block_private_addresses)):
            socket = f'socks5://127.0.0.1:{proxy_port(chrome)}'
            http = f'socks5://127.0.0.1:{http_proxy_port(chrome)}' if block_private_addresses else 'direct://'
            assert http != socket
            assert [arg for arg in chrome.launches[-1] if 'proxy' in arg] == [
                f'--proxy-server=http={http};https={http};socks={socket}',
                '--proxy-bypass-list=<-loopback>',
            ]

    @pytest.mark.parametrize(
        ('address', 'host'),
        [
            pytest.param(ipv4, '127.0.0.1', id='ipv4'),
            pytest.param(ipv6, '::1', id='ipv6'),
            pytest.param(name, 'private.example', id='name-resolving-to-a-private-address'),
        ],
    )
    async def test_a_private_destination_is_refused_at_dial_time(
        self,
        chrome: FakeChrome,
        echo_server: EchoServer,
        monkeypatch: pytest.MonkeyPatch,
        address: Callable[[str, int], bytes],
        host: str,
    ):
        private_address(monkeypatch)
        async with CDPBrowserToolset[None]():
            reply = await socks_reply(http_proxy_port(chrome), address(host, echo_server.port))
        assert reply == b'\x05\x02'
        assert echo_server.connections == []

    @pytest.mark.parametrize(
        ('ttl', 'reply', 'dialed'),
        [
            pytest.param(30.0, b'\x05\x00', [PUBLIC_ADDRESS], id='within-the-cache'),
            pytest.param(0.0, b'\x05\x02', [], id='looked-up-again'),
        ],
    )
    async def test_a_name_that_rebinds_reaches_only_an_address_the_policy_checked(
        self,
        chrome: FakeChrome,
        echo_server: EchoServer,
        monkeypatch: pytest.MonkeyPatch,
        ttl: float,
        reply: bytes,
        dialed: list[str],
    ):
        """The guard's lookup answers with a public address and every later one with loopback, as a rebinding name can.

        While the guard's answer is cached, the proxy dials the address the guard checked. Once it has expired, the
        proxy looks the name up again and refuses the private answer it gets.
        """
        rebind_after_first_lookup(monkeypatch)
        monkeypatch.setattr(egress_module, 'RESOLUTION_TTL_SECONDS', ttl)
        connections = dial_public_on_loopback(monkeypatch)
        async with CDPBrowserToolset[None]() as toolset:
            verdict = await guard_verdict(toolset, f'http://rebind.example:{echo_server.port}/', 'Fetch')
            got = await socks_reply(http_proxy_port(chrome), name('rebind.example', echo_server.port))
        assert (verdict, got, connections) == ('continue', reply, dialed)

    async def test_a_passive_subresource_of_an_allowlisted_page_still_loads(
        self, chrome: FakeChrome, echo_server: EchoServer, monkeypatch: pytest.MonkeyPatch
    ):
        """The allowlist leaves an image on another host alone, and the proxy applies no domain rule to its connection.

        A `fetch` to that host is refused by the guard, and a WebSocket to it by the socket proxy, which applies the
        whole policy.
        """
        connections = dial_public_on_loopback(monkeypatch)
        image = f'http://cdn.other.test:{echo_server.port}/logo.png'
        async with CDPBrowserToolset[None](policy=EgressPolicy(allowed_domains=['allowed.test'])) as toolset:
            verdicts = [await guard_verdict(toolset, image, 'Image'), await guard_verdict(toolset, image, 'Fetch')]
            reader, writer, reply = await socks_connect(
                http_proxy_port(chrome), name('cdn.other.test', echo_server.port)
            )
            writer.write(b'ping')
            await writer.drain()
            assert await reader.readexactly(4) == b'ping'
            writer.close()
            await writer.wait_closed()
            socket_reply = await socks_reply(proxy_port(chrome), name('cdn.other.test', echo_server.port))
        assert verdicts == ['continue', 'fail']
        assert (reply[:2], socket_reply) == (b'\x05\x00', b'\x05\x02')
        assert connections == [PUBLIC_ADDRESS]

    async def test_an_override_that_admits_a_private_address_reaches_it_only_over_a_websocket(
        self, chrome: FakeChrome, echo_server: EchoServer, monkeypatch: pytest.MonkeyPatch
    ):
        """The address block on `http` and `https` connections reads no override; the socket proxy asks the policy."""
        private_address(monkeypatch)
        async with CDPBrowserToolset[None](policy=AllowsEverything()) as toolset:
            verdict = await guard_verdict(toolset, f'http://intranet.example:{echo_server.port}/')
            http_reply = await socks_reply(http_proxy_port(chrome), name('intranet.example', echo_server.port))
            socket_reply = await socks_reply(proxy_port(chrome), name('intranet.example', echo_server.port))
        assert (verdict, http_reply, socket_reply) == ('continue', b'\x05\x02', b'\x05\x00')

    async def test_a_kind_resolved_kinds_leaves_out_is_still_checked_at_dial_time(
        self, chrome: FakeChrome, echo_server: EchoServer, monkeypatch: pytest.MonkeyPatch
    ):
        """The guard lets an image through without a lookup, and the proxy still resolves the name it dials."""
        private_address(monkeypatch)
        policy = EgressPolicy(resolved_kinds=frozenset({'navigation', 'subframe', 'data'}))
        async with CDPBrowserToolset[None](policy=policy) as toolset:
            verdict = await guard_verdict(toolset, f'http://private.example:{echo_server.port}/logo.png', 'Image')
            reply = await socks_reply(http_proxy_port(chrome), name('private.example', echo_server.port))
        assert (verdict, reply) == ('continue', b'\x05\x02')
        assert echo_server.connections == []


class TestWebSocketGuard:
    """Chrome sends every WebSocket to the proxy; these tests speak to it directly, as Chrome does."""

    async def test_an_allowed_socket_is_relayed(self, chrome: FakeChrome, echo_server: EchoServer):
        async with CDPBrowserToolset[None](policy=EgressPolicy(block_private_addresses=False)):
            reader, writer, reply = await socks_connect(proxy_port(chrome), ipv4('127.0.0.1', echo_server.port))
            assert reply[:2] == b'\x05\x00'
            writer.write(b'ping')
            await writer.drain()
            assert await reader.readexactly(4) == b'ping'
            writer.close()
            await writer.wait_closed()

    @pytest.mark.parametrize(
        ('address', 'host'),
        [
            pytest.param(ipv4, '127.0.0.1', id='ipv4'),
            pytest.param(ipv6, '::1', id='ipv6'),
            pytest.param(name, 'private.example', id='name-resolving-to-a-private-address'),
            pytest.param(name, 'a/b', id='name-that-does-not-parse-back'),
        ],
    )
    async def test_a_refused_socket_never_connects(
        self,
        chrome: FakeChrome,
        echo_server: EchoServer,
        monkeypatch: pytest.MonkeyPatch,
        address: Callable[[str, int], bytes],
        host: str,
    ):
        async def private_address(host: str) -> tuple[str, ...]:
            return ('127.0.0.1',)

        monkeypatch.setattr(egress_module, 'getaddrinfo', private_address)
        async with CDPBrowserToolset[None]():
            _, writer, reply = await socks_connect(proxy_port(chrome), address(host, echo_server.port))
            writer.close()
            await writer.wait_closed()
        assert reply[:2] == b'\x05\x02'
        assert echo_server.connections == []

    async def test_a_kind_resolved_kinds_leaves_out_is_still_resolved_for_a_websocket(
        self, chrome: FakeChrome, echo_server: EchoServer, monkeypatch: pytest.MonkeyPatch
    ):
        """The socket proxy resolves the name it dials, whether or not `resolved_kinds` holds `data`."""
        private_address(monkeypatch)
        real_open_connection = asyncio.open_connection

        async def resolve_on_dial(host: str, port: int) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
            return await real_open_connection('127.0.0.1' if host == 'private.example' else host, port)

        monkeypatch.setattr(asyncio, 'open_connection', resolve_on_dial)
        policy = EgressPolicy(resolved_kinds=frozenset({'navigation', 'subframe', 'subresource'}))
        async with CDPBrowserToolset[None](policy=policy):
            reply = await socks_reply(proxy_port(chrome), name('private.example', echo_server.port))
        assert reply == b'\x05\x02'
        assert echo_server.connections == []

    @pytest.mark.parametrize(
        'kinds', [egress_module.DEFAULT_RESOLVED_KINDS, frozenset({'navigation'})], ids=['default', 'no-data']
    )
    async def test_a_name_the_domain_lists_refuse_is_not_looked_up(
        self,
        chrome: FakeChrome,
        echo_server: EchoServer,
        monkeypatch: pytest.MonkeyPatch,
        kinds: frozenset[egress_module.RequestKind],
    ):
        async def no_lookup(host: str) -> tuple[str, ...]:  # pragma: no cover
            raise AssertionError(host)

        monkeypatch.setattr(egress_module, 'getaddrinfo', no_lookup)
        policy = EgressPolicy(blocked_domains=['evil.example'], resolved_kinds=kinds)
        async with CDPBrowserToolset[None](policy=policy):
            reply = await socks_reply(proxy_port(chrome), name('evil.example', echo_server.port))
        assert (reply, echo_server.connections) == (b'\x05\x02', [])

    async def test_a_name_connects_to_the_addresses_the_policy_checked(
        self, chrome: FakeChrome, echo_server: EchoServer, monkeypatch: pytest.MonkeyPatch
    ):
        """The first address has nothing listening, so the relay moves on to the next one."""

        async def two_addresses(host: str) -> tuple[str, ...]:
            return ('127.0.0.2', '127.0.0.1')

        monkeypatch.setattr(egress_module, 'getaddrinfo', two_addresses)
        async with CDPBrowserToolset[None](policy=AllowsEverything()):
            reader, writer, reply = await socks_connect(proxy_port(chrome), name('pinned.example', echo_server.port))
            assert reply[:2] == b'\x05\x00'
            writer.write(b'ping')
            await writer.drain()
            assert await reader.readexactly(4) == b'ping'
            writer.close()
            await writer.wait_closed()

    async def test_a_name_that_does_not_resolve_is_refused(
        self, chrome: FakeChrome, echo_server: EchoServer, monkeypatch: pytest.MonkeyPatch
    ):
        async def no_answer(host: str) -> tuple[str, ...]:
            raise OSError('no such host')

        monkeypatch.setattr(egress_module, 'getaddrinfo', no_answer)
        async with CDPBrowserToolset[None](policy=AllowsEverything()):
            _, writer, reply = await socks_connect(proxy_port(chrome), name('gone.example', echo_server.port))
            writer.close()
            await writer.wait_closed()
        assert reply[:2] == b'\x05\x02'

    @pytest.mark.parametrize(
        ('greeting', 'command', 'destination'),
        [
            pytest.param(b'\x04\x01\x00', 1, None, id='not-socks5'),
            pytest.param(b'\x05\x01\x02', 1, None, id='no-unauthenticated-method'),
            pytest.param(b'\x05\x01\x00', 2, None, id='not-connect'),
            pytest.param(b'\x05\x01\x00', 1, b'\x09', id='unknown-address-type'),
            pytest.param(b'\x05\x01\x00', 1, b'\x03\x02\xff\xff\x00\x50', id='name-not-ascii'),
        ],
    )
    async def test_a_malformed_request_is_closed_unrelayed(
        self, chrome: FakeChrome, echo_server: EchoServer, greeting: bytes, command: int, destination: bytes | None
    ):
        async with CDPBrowserToolset[None](policy=EgressPolicy(block_private_addresses=False)):
            _, writer, reply = await socks_connect(
                proxy_port(chrome),
                destination or ipv4('127.0.0.1', echo_server.port),
                greeting=greeting,
                command=command,
            )
            writer.close()
            await writer.wait_closed()
        assert reply == b''
        assert echo_server.connections == []

    async def test_a_destination_that_refuses_closes_the_socket(self, chrome: FakeChrome):
        async with CDPBrowserToolset[None](policy=EgressPolicy(block_private_addresses=False)):
            _, writer, reply = await socks_connect(proxy_port(chrome), ipv4('127.0.0.1', reserve_loopback_port()))
            writer.close()
            await writer.wait_closed()
        assert reply == b''

    async def test_a_host_holding_a_nul_is_refused_before_the_policy_and_the_lookup(
        self, chrome: FakeChrome, echo_server: EchoServer, monkeypatch: pytest.MonkeyPatch
    ):
        class NeverAsked(EgressPolicy):
            def refuse(self, request: EgressRequest) -> str | None:  # pragma: no cover
                raise AssertionError(request.url)

        async def no_lookup(host: str) -> tuple[str, ...]:  # pragma: no cover
            raise AssertionError(host)

        monkeypatch.setattr(egress_module, 'getaddrinfo', no_lookup)
        async with CDPBrowserToolset[None](policy=NeverAsked(allowed_domains=['allowed.test'])):
            destination = name('192.0.2.1\0.allowed.test', echo_server.port)
            _, writer, reply = await socks_connect(proxy_port(chrome), destination)
            writer.close()
            await writer.wait_closed()
        assert reply[:2] == b'\x05\x02'
        assert echo_server.connections == []

    async def test_a_peer_that_stops_reading_cannot_hold_a_socket_open(
        self, chrome: FakeChrome, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(proxy_module, 'CLOSE_GRACE_SECONDS', 0)
        stalled: set[asyncio.StreamWriter] = set()
        both_sides_stalled = anyio.Event()
        real_drain = asyncio.StreamWriter.drain

        async def noting_drain(self: asyncio.StreamWriter) -> None:
            if self.transport.get_write_buffer_size() > self.transport.get_write_buffer_limits()[1]:
                stalled.add(self)
                if len(stalled) == 2:
                    both_sides_stalled.set()
            await real_drain(self)

        monkeypatch.setattr(asyncio.StreamWriter, 'drain', noting_drain)
        unread = bytes(4 * 1024 * 1024)
        peers: list[asyncio.StreamWriter] = []

        def stop_reading(_: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            peers.append(writer)
            writer.write(unread)

        server = await asyncio.start_server(stop_reading, sock=stalling_listener())
        async with CDPBrowserToolset[None](policy=EgressPolicy(block_private_addresses=False)):
            client = small_receive_buffer()
            await asyncio.get_running_loop().sock_connect(client, ('127.0.0.1', proxy_port(chrome)))
            reader, writer = await asyncio.open_connection(sock=client)
            destination = ipv4('127.0.0.1', server.sockets[0].getsockname()[1])
            assert (await socks_handshake(reader, writer, destination))[:2] == b'\x05\x00'
            writer.write(unread)
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await both_sides_stalled.wait()
        assert [held.transport.get_write_buffer_size() for held in stalled] == [0, 0]
        for held in (writer, *peers):
            held.transport.abort()
        server.close()
        await server.wait_closed()

    async def test_a_closing_socket_still_delivers_what_it_holds(
        self, chrome: FakeChrome, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(proxy_module, 'CLOSE_GRACE_SECONDS', READINESS_WAIT_TIMEOUT)
        unsent_at_close = anyio.Event()
        real_close = asyncio.StreamWriter.close

        def noting_close(self: asyncio.StreamWriter) -> None:
            if self.transport.get_write_buffer_size():
                unsent_at_close.set()
            real_close(self)

        monkeypatch.setattr(asyncio.StreamWriter, 'close', noting_close)
        real_open_connection = asyncio.open_connection

        async def small_send_buffer(host: str, port: int) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
            reader, writer = await real_open_connection(host, port)
            writer.get_extra_info('socket').setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
            return reader, writer

        monkeypatch.setattr(asyncio, 'open_connection', small_send_buffer)
        payload = bytes(60_000)
        received = bytearray()
        delivered = anyio.Event()

        async def read_after_close(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            await unsent_at_close.wait()
            received.extend(await reader.read())
            writer.close()
            delivered.set()

        # A `StreamReader` keeps reading its socket until it holds twice its `limit`, whether or not its owner reads.
        # At the default it could take in the whole payload, leaving the proxy nothing unsent when it closes.
        server = await asyncio.start_server(read_after_close, sock=stalling_listener(), limit=1)
        async with CDPBrowserToolset[None](policy=EgressPolicy(block_private_addresses=False)):
            destination = ipv4('127.0.0.1', server.sockets[0].getsockname()[1])
            _, writer, reply = await socks_connect(proxy_port(chrome), destination)
            assert reply[:2] == b'\x05\x00'
            writer.write(payload)
            writer.write_eof()
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await delivered.wait()
            writer.close()
            await writer.wait_closed()
        assert len(received) == len(payload)
        server.close()
        await server.wait_closed()

    async def test_a_connection_landing_as_the_run_ends_gets_no_relay(
        self, chrome: FakeChrome, echo_server: EchoServer, monkeypatch: pytest.MonkeyPatch
    ):
        callbacks: list[Callable[[asyncio.StreamReader, asyncio.StreamWriter], None]] = []
        real_start_server = asyncio.start_server

        async def noting_start_server(
            callback: Callable[[asyncio.StreamReader, asyncio.StreamWriter], None], host: str, port: int
        ) -> asyncio.Server:
            callbacks.append(callback)
            return await real_start_server(callback, host, port)

        monkeypatch.setattr(asyncio, 'start_server', noting_start_server)
        async with CDPBrowserToolset[None]():
            pass
        reader, writer = await asyncio.open_connection('127.0.0.1', echo_server.port)
        with no_leaked_tasks():
            callbacks[-1](reader, writer)
        assert writer.is_closing()
        await writer.wait_closed()

    async def test_a_relay_cancelled_before_its_first_step_closes_its_connection(
        self, chrome: FakeChrome, echo_server: EchoServer, monkeypatch: pytest.MonkeyPatch
    ):
        callbacks: list[Callable[[asyncio.StreamReader, asyncio.StreamWriter], None]] = []
        real_start_server = asyncio.start_server

        async def noting_start_server(
            callback: Callable[[asyncio.StreamReader, asyncio.StreamWriter], None], host: str, port: int
        ) -> asyncio.Server:
            callbacks.append(callback)
            return await real_start_server(callback, host, port)

        monkeypatch.setattr(asyncio, 'start_server', noting_start_server)
        async with CDPBrowserToolset[None]():
            reader, writer = await asyncio.open_connection('127.0.0.1', echo_server.port)
            running = asyncio.all_tasks()
            callbacks[-1](reader, writer)
            [relay] = asyncio.all_tasks() - running
            relay.cancel()
            with pytest.raises(asyncio.CancelledError):
                await relay
            closed_by_the_proxy = writer.is_closing()
            writer.transport.abort()
        await writer.wait_closed()
        assert closed_by_the_proxy

    async def test_the_end_of_the_run_closes_open_sockets(self, chrome: FakeChrome, echo_server: EchoServer):
        with no_leaked_tasks():
            async with CDPBrowserToolset[None](policy=EgressPolicy(block_private_addresses=False)):
                reader, writer, reply = await socks_connect(proxy_port(chrome), ipv4('127.0.0.1', echo_server.port))
                assert reply[:2] == b'\x05\x00'
            assert await reader.read() == b''
            writer.close()
            await writer.wait_closed()


class TestDurabilityRejection:
    def test_accepts_innermost_non_durability_capability(self):
        class _Innermost(AbstractCapability[object]):
            def get_ordering(self) -> CapabilityOrdering:
                return CapabilityOrdering(position='innermost')

        Agent(TestModel(), capabilities=[CDPBrowser(), _Innermost()])

    @pytest.mark.parametrize('wrapper', LEGACY_DURABLE_WRAPPERS)
    def test_rejects_legacy_durable_wrapper_at_construction(self, wrapper: LegacyDurableWrapper):
        agent = Agent(TestModel(), name='cdp_legacy', capabilities=[CDPBrowser()])
        engine, unit, container = LEGACY_WRAPPER_NOUNS[wrapper]
        with pytest.raises(
            UserError,
            match=(
                f'`CDPBrowser` does not support durable execution with {engine}, so the deprecated `{wrapper}` cannot '
                f'wrap an agent that uses it: a live Chrome cannot survive {unit} replay or worker restart. Use it on '
                f'an agent that runs outside the {container}.'
            ),
        ):
            wrap_in_legacy_durable_agent(wrapper, agent)


class TestDeferredLoading:
    async def test_deferred_capability_does_not_launch_chrome_until_used(self, chrome: FakeChrome):
        seen_tools: list[list[str]] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen_tools.append(sorted(tool.name for tool in info.function_tools))
            return ModelResponse(parts=[TextPart('done')])

        result = await Agent(FunctionModel(respond), capabilities=[CDPBrowser(defer_loading=True)]).run('hi')
        assert result.output == 'done'
        assert seen_tools == [['load_capability']]
        assert chrome.launches == []

    @pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
    async def test_deferred_capability_launches_chrome_on_first_tool_call_and_cleans_up(self, chrome: FakeChrome):
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            tools = sorted(tool.name for tool in info.function_tools)
            if 'browser_cdp' not in tools:
                assert chrome.launches == []
                return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'cdp_browser'})])
            if not any(
                isinstance(part, ToolReturnPart) and part.tool_name == 'browser_cdp'
                for message in messages
                for part in message.parts
            ):
                assert chrome.launches == []
                return ModelResponse(
                    parts=[
                        ToolCallPart('browser_cdp', evaluate('document.title')),
                        ToolCallPart('browser_cdp', evaluate('document.title')),
                    ]
                )
            return ModelResponse(parts=[TextPart('done')])

        result = await Agent(FunctionModel(respond), capabilities=[CDPBrowser(defer_loading=True)]).run('title?')
        assert result.output == 'done'
        assert len(chrome.launches) == 1
        assert not profile_of(chrome).exists()

    @pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
    async def test_lazy_toolset_launch_failure_returns_model_retry(self, monkeypatch: pytest.MonkeyPatch):
        def missing() -> str:
            raise FileNotFoundError('Chrome not found, set `CHROME_PATH`')

        monkeypatch.setattr(client_module, 'find_chrome', missing)

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            tools = sorted(tool.name for tool in info.function_tools)
            if 'browser_cdp' not in tools:
                return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'cdp_browser'})])
            cdp_returns = [
                part
                for message in messages
                for part in message.parts
                if isinstance(part, ToolReturnPart) and part.tool_name == 'browser_cdp'
            ]
            if not cdp_returns:
                return ModelResponse(parts=[ToolCallPart('browser_cdp', evaluate('document.title'))])
            return ModelResponse(parts=[TextPart('failed gracefully')])

        result = await Agent(FunctionModel(respond), capabilities=[CDPBrowser(defer_loading=True)]).run('title?')
        assert result.output == 'failed gracefully'
        cdp_returns = [
            part
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == 'browser_cdp'
        ]
        assert len(cdp_returns) == 1
        assert cdp_returns[0].outcome == 'retried'
        assert 'Chrome not found' in str(cdp_returns[0].content)

    async def test_lazy_toolset_must_be_entered_before_tool_call(self):
        """Calling `browser_cdp` on an un-entered lazy toolset raises `RuntimeError`.

        Unit test rather than a VCR test: `Agent.run` always enters its toolsets, so this guard can only be
        exercised by calling the toolset directly without an agent run (and no model API is involved).
        """
        toolset = CDPBrowser[None](defer_loading=True).get_toolset()
        with pytest.raises(RuntimeError, match='must be entered'):
            await toolset.browser_cdp('Runtime.evaluate', {'expression': '1'})


class TestCDPBrowserProfile:
    async def test_a_profile_directory_is_kept_and_extra_args_reach_chrome(self, chrome: FakeChrome, tmp_path: Path):
        profile = claimed_profile(tmp_path / 'profile')
        (profile / 'Cookies').write_text('kept')
        # A port file a crashed Chrome left behind is removed, so it is not read as this launch's port.
        (profile / 'DevToolsActivePort').write_text(f'{reserve_loopback_port()}\n/devtools/browser/gone\n')
        capability = CDPBrowser(user_data_dir=profile, extra_args=['--window-size=1280,900'])
        result = await Agent(calls_then_reply(evaluate('document.title')), capabilities=[capability]).run('hi')
        assert tool_returns(result.all_messages()) == [{'result': {'type': 'string', 'value': 'Example Domain'}}]
        assert chrome.port_file_at_launch == [False]
        args = chrome.launches[0]
        assert f'--user-data-dir={profile}' in args and {'--disable-extensions', '--disable-quic'} <= set(args)
        assert args.index('--window-size=1280,900') > args.index(
            '--disable-features=FedCm,Reporting,NetworkErrorLogging,WebPayments'
        )
        assert (profile / 'Cookies').read_text() == 'kept'
        assert 'Browser.close' in commands(chrome, None)

    @pytest.mark.skipif(sys.platform == 'win32', reason='Chrome locks a profile with a file there, not a link')
    async def test_a_profile_a_running_chrome_holds_is_left_unchanged(self, chrome: FakeChrome, tmp_path: Path):
        """A Chrome that wrote no `DevToolsActivePort`, such as one a person started, keeps its files."""
        profile = claimed_profile(tmp_path / 'profile')
        (profile / 'Default' / 'Service Worker').mkdir(parents=True)
        (profile / 'SingletonLock').symlink_to(f'{socket.gethostname()}-{os.getpid()}')
        with pytest.raises(RuntimeError, match=rf'A Chrome \(PID {os.getpid()}\) is running on'):
            await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('hi')
        assert (profile / 'Default' / 'Service Worker').is_dir() and chrome.launches == []

    @pytest.mark.skipif(sys.platform == 'win32', reason='Chrome locks a profile with a file there, not a link')
    # 4194305 is above Linux's and macOS's highest PID, so no process has it.
    @pytest.mark.parametrize('target', ['elsewhere-1', 'not-a-pid', f'{socket.gethostname()}-4194305'])
    async def test_a_stale_profile_lock_is_ignored(self, chrome: FakeChrome, tmp_path: Path, target: str):
        profile = claimed_profile(tmp_path / 'profile')
        (profile / 'SingletonLock').symlink_to(target)
        await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('hi')
        assert len(chrome.launches) == 1

    async def test_a_windows_profile_lock_no_chrome_holds_is_removed(
        self, chrome: FakeChrome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(sys, 'platform', 'win32')
        profile = claimed_profile(tmp_path / 'profile')
        (profile / 'lockfile').touch()
        await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('hi')
        assert len(chrome.launches) == 1 and not (profile / 'lockfile').exists()

    async def test_a_windows_profile_a_running_chrome_holds_is_left_unchanged(
        self, chrome: FakeChrome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Chrome holds `lockfile` open without delete sharing, so removing it fails while Chrome runs."""

        def held(self: Path, missing_ok: bool = False) -> None:
            raise PermissionError(self)

        monkeypatch.setattr(sys, 'platform', 'win32')
        monkeypatch.setattr(Path, 'unlink', held)
        profile = claimed_profile(tmp_path / 'profile')
        (profile / 'Default' / 'Service Worker').mkdir(parents=True)
        (profile / 'lockfile').touch()
        with pytest.raises(RuntimeError, match='A Chrome is running on'):
            await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('hi')
        assert (profile / 'Default' / 'Service Worker').is_dir() and chrome.launches == []

    async def test_a_launch_resets_the_site_state_the_profile_holds(self, chrome: FakeChrome, tmp_path: Path):
        profile = claimed_profile(tmp_path / 'profile')
        kept = {'browser': {'theme': 'dark'}}
        reset: dict[str, object] = {
            'profile': {'content_settings': {'exceptions': {'geolocation': {}}}, 'default_content_setting_values': {}},
            'protocol_handler': {'allowed_origin_protocol_pairs': {'https://a.example': {'zoommtg': True}}},
            'session': {'restore_on_startup': 1},
        }
        preferences = {
            'Default': json.dumps({**kept, **reset}),
            'Profile 1': json.dumps(kept),
            'Profile 2': '[]',
        }
        for sub_profile, text in preferences.items():
            (profile / sub_profile).mkdir(parents=True)
            (profile / sub_profile / 'Preferences').write_text(text)
        (profile / 'Default' / 'Service Worker' / 'Database').mkdir(parents=True)
        (profile / 'Default' / 'Reporting and NEL').write_text('reports')
        (profile / 'Default' / 'Reporting and NEL-journal').symlink_to(tmp_path / 'elsewhere')
        (profile / 'Default' / 'Network').mkdir()
        (profile / 'Default' / 'Network' / 'Reporting and NEL').write_text('reports')
        (profile / 'Default' / 'Network Action Predictor').write_text('preconnects')
        (profile / 'Default' / 'Conversions').write_text('attribution reports')
        (profile / 'Default' / 'Conversions-journal').write_text('attribution reports')
        (profile / 'Default' / 'Device Bound Sessions').write_text('sessions')
        (profile / 'Default' / 'Network' / 'Device Bound Sessions-journal').write_text('sessions')
        (profile / 'Default' / 'Cookies').write_text('kept')
        (profile / 'Default' / 'Sessions').mkdir()
        (profile / 'Default' / 'Secure Preferences').write_text(json.dumps(reset))
        await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('hi')
        assert json.loads((profile / 'Default' / 'Preferences').read_text()) == {
            **kept,
            'profile': {'content_settings': {}},
            'protocol_handler': {},
            'net': {'network_prediction_options': 2},
        }
        assert sorted(path.name for path in (profile / 'Default').iterdir()) == [
            'Cookies',
            'Network',
            'Preferences',
            'Secure Preferences',
            'Sessions',
        ]
        assert not any((profile / 'Default' / 'Network').iterdir())
        assert json.loads((profile / 'Default' / 'Secure Preferences').read_text()) == {
            'profile': {'content_settings': {}},
            'protocol_handler': {},
        }
        for sub_profile in ('Profile 1', 'Profile 2'):
            assert (profile / sub_profile / 'Preferences').read_text() == preferences[sub_profile]

    async def test_a_profile_whose_preferences_cannot_be_read_is_refused(self, chrome: FakeChrome, tmp_path: Path):
        profile = claimed_profile(tmp_path / 'profile')
        (profile / 'Default').mkdir()
        (profile / 'Default' / 'Preferences').write_text('{')
        with pytest.raises(RuntimeError, match='Preferences is not valid JSON'):
            await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('hi')
        assert chrome.launches == []

    async def test_a_profile_outside_home_is_refused_where_modes_cannot_be_checked(
        self, chrome: FakeChrome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Windows has no POSIX modes, but a home folder is private to its user by default."""
        monkeypatch.delattr(os, 'getuid')
        monkeypatch.setenv('HOME', str(tmp_path / 'home'))
        with pytest.raises(RuntimeError, match='outside your home folder'):
            await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=tmp_path / 'shared')]).run('hi')
        await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir='~/profile')]).run('hi')
        assert len(chrome.launches) == 1

    async def test_a_profile_cdp_browser_did_not_create_is_refused(self, chrome: FakeChrome, tmp_path: Path):
        """Such as a person's own Chrome profile, whose site settings a launch would reset."""
        profile = tmp_path / 'profile'
        (profile / 'Default').mkdir(mode=0o700, parents=True)
        with pytest.raises(RuntimeError, match='is not empty and `CDPBrowser` did not create it'):
            await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('hi')
        assert [path.name for path in profile.iterdir()] == ['Default'] and chrome.launches == []

    async def test_a_linked_sub_profile_is_refused(self, chrome: FakeChrome, tmp_path: Path):
        """Chrome would load it, but its permissions are another profile's, so they cannot be cleared."""
        (tmp_path / 'elsewhere').mkdir()
        (tmp_path / 'elsewhere' / 'Preferences').write_text('{}')
        claimed_profile(tmp_path / 'profile')
        (tmp_path / 'profile' / 'Default').symlink_to(tmp_path / 'elsewhere')
        with pytest.raises(RuntimeError, match=r'Default in .* is a link'):
            await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=tmp_path / 'profile')]).run('hi')
        (tmp_path / 'profile' / 'Default').unlink()
        (tmp_path / 'profile' / 'Default').mkdir()
        (tmp_path / 'profile' / 'Default' / 'Preferences').write_text('{}')
        (tmp_path / 'elsewhere' / 'Reporting and NEL').write_text('reports')
        (tmp_path / 'profile' / 'Default' / 'Network').symlink_to(tmp_path / 'elsewhere')
        with pytest.raises(RuntimeError, match=r'Default.Network in .* is a link'):
            await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=tmp_path / 'profile')]).run('hi')
        assert (tmp_path / 'elsewhere' / 'Reporting and NEL').exists() and chrome.launches == []

    async def test_a_missing_profile_directory_is_created_for_its_owner_only(self, chrome: FakeChrome, tmp_path: Path):
        profile = tmp_path / 'new' / 'profile'
        await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=str(profile))]).run('hi')
        assert profile.is_dir() and profile.stat().st_mode & 0o077 == 0
        assert chrome.launches[0][1:3] == ['--headless=new', f'--user-data-dir={profile}']

    async def test_missing_parents_are_created_for_their_owner_only(self, chrome: FakeChrome, tmp_path: Path):
        """Under a group-writable umask, parents created for the profile would otherwise fail `check_private`."""
        umask = os.umask(0o002)
        try:
            await Agent(
                calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=tmp_path / 'a' / 'b' / 'profile')]
            ).run('hi')
        finally:
            os.umask(umask)
        assert all((tmp_path / path).stat().st_mode & 0o077 == 0 for path in ('a', 'a/b', 'a/b/profile'))

    async def test_a_port_file_naming_no_valid_port_is_ignored(self, chrome: FakeChrome, tmp_path: Path):
        profile = claimed_profile(tmp_path / 'profile')
        (profile / 'DevToolsActivePort').write_text('99999\n/devtools/browser/gone\n')
        await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('hi')
        assert len(chrome.launches) == 1

    async def test_a_linked_profile_is_used_by_its_target(self, chrome: FakeChrome, tmp_path: Path):
        """Chrome is launched on the link's target, the directory the run checked."""
        (tmp_path / 'real').mkdir(mode=0o700)
        (tmp_path / 'link').symlink_to(tmp_path / 'real')
        await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=tmp_path / 'link')]).run('hi')
        assert f'--user-data-dir={tmp_path / "real"}' in chrome.launches[0]

    async def test_a_profile_under_home_is_expanded(
        self, chrome: FakeChrome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv('HOME', str(tmp_path))
        await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir='~/profile')]).run('hi')
        assert f'--user-data-dir={tmp_path / "profile"}' in chrome.launches[0]
        assert (tmp_path / 'profile').is_dir()

    async def test_a_run_opens_its_own_tab_in_the_chrome_already_on_its_profile(
        self, chrome: FakeChrome, tmp_path: Path
    ):
        """A run connects to the Chrome another run launched on its profile, which stays open until this run ends."""
        profile = tmp_path / 'shared'
        second_attached = anyio.Event()
        results: list[AgentRunResult[str]] = []

        async def first(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            await second_attached.wait()
            return ModelResponse(parts=[TextPart('first')])

        async def second(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if tool_returns(messages):
                return ModelResponse(parts=[TextPart('second')])
            second_attached.set()
            # The first run has ended and waits for this one before it closes Chrome.
            await anyio.wait_all_tasks_blocked()
            assert 'Browser.close' not in commands(chrome, None)
            # Chrome attached this run's tab to the first run too, which guards it and answers what it pauses.
            assert commands(chrome, 'session-TAB-2').count('Fetch.enable') == 2
            navigation = {'resourceType': 'Document', 'frameId': 'TAB-2', 'sessionId': 'session-TAB-2'}
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                allowed = await chrome.pause({**navigation, 'url': 'https://example.com/'}, chrome.connections[0])
                refused = await chrome.pause({**navigation, 'url': 'http://10.0.0.1/'}, chrome.connections[0])
            assert (allowed, refused) == ('continue', 'fail')
            return ModelResponse(parts=[ToolCallPart('browser_cdp', evaluate('document.title'))])

        async def run_second() -> None:
            results.append(
                await Agent(FunctionModel(second), capabilities=[CDPBrowser(user_data_dir=profile)]).run('b')
            )

        async with anyio.create_task_group() as tg:
            tg.start_soon(Agent(FunctionModel(first), capabilities=[CDPBrowser(user_data_dir=profile)]).run, 'a')
            await anyio.wait_all_tasks_blocked()
            tg.start_soon(run_second)
        assert tool_returns(results[0].all_messages()) == [{'result': {'type': 'string', 'value': 'Example Domain'}}]
        assert len(chrome.launches) == 1
        assert commands(chrome, None) == snapshot(
            [
                'SystemInfo.getProcessInfo',
                'Browser.setDownloadBehavior',
                'Target.createTarget',
                'Target.setAutoAttach',
                'Target.createTarget',
                'Target.setAutoAttach',
                'Target.closeTarget',
                'Target.closeTarget',
                'Browser.close',
            ]
        )
        # The other run's tabs are guarded too, but the command went to this run's tab.
        assert 'Runtime.evaluate' not in commands(chrome, PAGE_SESSION)
        assert 'Runtime.evaluate' not in commands(chrome, 'session-TAB-1')
        assert 'Runtime.evaluate' in commands(chrome, 'session-TAB-2')

    async def test_a_cancelled_launching_run_closes_chrome_without_waiting(
        self, chrome: FakeChrome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Its peer then leaves the launch it counted in, so a Chrome launched since closes without waiting for it."""
        profile = tmp_path / 'shared'
        lock = watched_profile_lock(monkeypatch, profile)
        started, peer_attached, release = anyio.Event(), anyio.Event(), anyio.Event()
        cancelled = anyio.Event()

        async def held(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            peer_attached.set()
            await release.wait()
            return ModelResponse(parts=[TextPart('done')])

        async def launch(scope: anyio.CancelScope) -> None:
            with scope:
                async with launched(CDPBrowser(user_data_dir=profile, session_scope='agent')):
                    started.set()
                    await peer_attached.wait()
            cancelled.set()

        scope = anyio.CancelScope()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            async with anyio.create_task_group() as tg:
                tg.start_soon(launch, scope)
                await started.wait()
                tg.start_soon(Agent(FunctionModel(held), capabilities=[CDPBrowser(user_data_dir=profile)]).run, 'b')
                await lock.waited.wait()
                assert 'Browser.close' not in commands(chrome, None)
                scope.cancel()
                await cancelled.wait()
                assert 'Browser.close' in commands(chrome, None)
                async with launched(CDPBrowser(user_data_dir=profile, session_scope='agent')):
                    release.set()
        assert len(chrome.launches) == 2

    async def test_a_run_starting_while_its_launch_closes_launches_its_own_chrome(
        self, chrome: FakeChrome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """A closing launch takes no new peers, so the launching run waits only for the ones it had."""
        profile = tmp_path / 'shared'
        lock = watched_profile_lock(monkeypatch, profile)
        started, peer_attached, release = anyio.Event(), anyio.Event(), anyio.Event()

        async def held(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            peer_attached.set()
            await release.wait()
            return ModelResponse(parts=[TextPart('done')])

        async def launch() -> None:
            async with launched(CDPBrowser(user_data_dir=profile, session_scope='agent')):
                started.set()
                await peer_attached.wait()

        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            async with anyio.create_task_group() as tg:
                tg.start_soon(launch)
                await started.wait()
                tg.start_soon(Agent(FunctionModel(held), capabilities=[CDPBrowser(user_data_dir=profile)]).run, 'b')
                await lock.waited.wait()
                lock.waited = anyio.Event()  # the launching run is blocked already, so the late run sets the next one
                tg.start_soon(Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run, 'c')
                await lock.waited.wait()
                assert len(chrome.launches) == 1 and 'Browser.close' not in commands(chrome, None)
                release.set()
        assert len(chrome.launches) == 2

    async def test_a_launching_run_stops_waiting_once_its_chrome_is_gone(
        self, chrome: FakeChrome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Its peers cannot use a Chrome that has exited, so its close returns without them."""
        profile = tmp_path / 'shared'
        lock = watched_profile_lock(monkeypatch, profile)
        started, peer_attached, release = anyio.Event(), anyio.Event(), anyio.Event()
        closed = anyio.Event()

        async def held(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            peer_attached.set()
            await release.wait()
            return ModelResponse(parts=[TextPart('done')])

        async def launch() -> None:
            async with launched(CDPBrowser(user_data_dir=profile, session_scope='agent')):
                started.set()
                await peer_attached.wait()
            closed.set()

        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            async with anyio.create_task_group() as tg:
                tg.start_soon(launch)
                await started.wait()
                tg.start_soon(Agent(FunctionModel(held), capabilities=[CDPBrowser(user_data_dir=profile)]).run, 'b')
                await lock.waited.wait()
                assert not closed.is_set()
                await chrome.connections[0].close()
                try:
                    await closed.wait()
                finally:
                    release.set()

    async def test_a_launching_run_closes_chrome_under_a_peer_that_waits_on_it(
        self, chrome: FakeChrome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """A peer closed only after the launcher, as by nested `async with`, cannot hold the launcher's close forever."""
        monkeypatch.setattr(client_module, 'PEER_WAIT_SECONDS', 0.01)
        profile = tmp_path / 'shared'
        peer = CDPBrowser(user_data_dir=profile, session_scope='agent')
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            async with peer:
                async with launched(CDPBrowser(user_data_dir=profile, session_scope='agent')):
                    await Agent(calls_then_reply(), capabilities=[peer]).run('peer')
                assert 'Browser.close' in commands(chrome, None)
        assert len(chrome.launches) == 1

    async def test_agent_scoped_sessions_on_one_profile_share_its_chrome(self, chrome: FakeChrome, tmp_path: Path):
        """A second `'agent'`-scoped session on a kept profile opens a tab in the running Chrome, not a second Chrome."""
        profile = tmp_path / 'shared'
        title = evaluate('document.title')
        async with CDPBrowser(user_data_dir=profile, session_scope='agent') as first:
            await Agent(calls_then_reply(title), capabilities=[first]).run('first')
            async with CDPBrowser(user_data_dir=profile, session_scope='agent') as second:
                result = await Agent(calls_then_reply(title), capabilities=[second]).run('second')
                assert tool_returns(result.all_messages()) == [
                    {'result': {'type': 'string', 'value': 'Example Domain'}}
                ]
                assert 'Runtime.evaluate' in commands(chrome, 'session-TAB-2')
            assert len(chrome.launches) == 1 and 'Browser.close' not in commands(chrome, None)
            assert [params for _, method, params in chrome.received if method == 'Target.closeTarget'] == [
                {'targetId': 'TAB-2'}
            ]
        assert commands(chrome, None).count('Browser.close') == 1

    async def test_a_chrome_started_with_other_settings_is_not_adopted(self, chrome: FakeChrome, tmp_path: Path):
        """Its WebSocket proxy enforces the launching run's egress settings, so a run with others refuses it."""
        profile = tmp_path / 'shared'
        async with launched(CDPBrowser(user_data_dir=profile, allowed_domains=['example.com'], session_scope='agent')):
            with pytest.raises(
                RuntimeError, match='A Chrome that `CDPBrowser` did not start with these settings is running'
            ):
                await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('hi')
            assert len(chrome.launches) == 1

    @pytest.mark.parametrize('owner_file', ['{}', 'not json', '[]', '{"devtools": "ws://elsewhere"}'])
    async def test_a_chrome_cdp_browser_did_not_launch_is_not_adopted(
        self, chrome: FakeChrome, tmp_path: Path, owner_file: str
    ):
        profile = claimed_profile(tmp_path / 'shared')
        (profile / 'DevToolsActivePort').write_text(f'{chrome.port}\n/devtools/browser/fake\n')
        (profile / 'pydantic-ai-cdp-browser.json').write_text(owner_file)
        with pytest.raises(RuntimeError, match='did not start with these settings'):
            await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('hi')
        assert chrome.launches == []

    @pytest.mark.parametrize(
        'port_file',
        [
            '9222\n',
            'not-a-port\n/devtools/browser/x\n',
            '9222\n@evil.example/devtools/browser/x\n',
            'closed',
        ],
    )
    async def test_a_port_file_without_a_chrome_behind_it_launches_one(
        self, chrome: FakeChrome, tmp_path: Path, port_file: str
    ):
        profile = claimed_profile(tmp_path / 'profile')
        if port_file == 'closed':
            port_file = f'{reserve_loopback_port()}\n/devtools/browser/gone\n'
        (profile / 'DevToolsActivePort').write_text(port_file)
        await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('hi')
        assert len(chrome.launches) == 1 and 'Browser.close' in commands(chrome, None)

    async def test_a_port_file_another_server_answers_launches_one(self, chrome: FakeChrome, tmp_path: Path):
        """A stale port file whose port another server took, answering the handshake with a 404, gets a new Chrome."""
        profile = claimed_profile(tmp_path / 'profile')

        async def answer(stream: anyio.abc.SocketStream) -> None:
            async with stream:
                await stream.receive()
                await stream.send(b'HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n')

        async with await anyio.create_tcp_listener(local_host='127.0.0.1') as listener:
            port = listener.extra(anyio.abc.SocketAttribute.local_port)
            (profile / 'DevToolsActivePort').write_text(f'{port}\n/devtools/browser/gone\n')
            async with anyio.create_task_group() as tg:
                tg.start_soon(listener.serve, answer)
                await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('hi')
                tg.cancel_scope.cancel()
        assert len(chrome.launches) == 1

    async def test_a_tab_chrome_does_not_open_fails_the_run(self, chrome: FakeChrome, tmp_path: Path):
        profile = tmp_path / 'shared'
        async with launched(CDPBrowser(user_data_dir=profile, session_scope='agent')):
            chrome.bare_replies = {'Target.createTarget'}
            with pytest.raises(RuntimeError, match=r'Chrome did not open a tab: Target\.createTarget returned \{\}'):
                await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('hi')

    async def test_a_tab_is_closed_when_setup_fails_after_opening_it(self, chrome: FakeChrome, tmp_path: Path):
        profile = tmp_path / 'shared'
        async with launched(CDPBrowser(user_data_dir=profile, session_scope='agent')):
            chrome.received.clear()
            chrome.errors = {'Target.setAutoAttach': 'no'}
            with pytest.raises(client_module.CDPError, match='no'):
                await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('hi')
            assert [params for _, method, params in chrome.received if method == 'Target.closeTarget'] == [
                {'targetId': 'TAB-2'}
            ]

    async def test_runs_on_one_profile_find_or_launch_chrome_one_at_a_time(
        self, chrome: FakeChrome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """The second run waits while the first launches, then opens a tab in its Chrome rather than launching one."""
        profile = tmp_path / 'shared'
        launching, second_attached = anyio.Event(), anyio.Event()
        release = anyio.Event()
        start = chrome.start

        async def gated_start(args: list[str]) -> FakeProcess:
            launching.set()
            await release.wait()
            return await start(args)

        monkeypatch.setattr(client_module, 'start_process', gated_start)

        async def first(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            await second_attached.wait()
            return ModelResponse(parts=[TextPart('first')])

        async def second(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            second_attached.set()
            return ModelResponse(parts=[TextPart('second')])

        async with anyio.create_task_group() as tg:
            tg.start_soon(Agent(FunctionModel(first), capabilities=[CDPBrowser(user_data_dir=profile)]).run, 'a')
            await launching.wait()
            tg.start_soon(Agent(FunctionModel(second), capabilities=[CDPBrowser(user_data_dir=profile)]).run, 'b')
            # Without the profile lock, the second run would find no port file yet and launch a Chrome of its own.
            await anyio.wait_all_tasks_blocked()
            release.set()
        assert len(chrome.launches) == 1
        assert commands(chrome, None).count('Target.createTarget') == 2

    async def test_a_run_does_not_attach_to_a_chrome_launched_with_other_flags(
        self, chrome: FakeChrome, tmp_path: Path
    ):
        profile = tmp_path / 'shared'
        async with launched(
            CDPBrowser(user_data_dir=profile, extra_args=['--disable-web-security'], session_scope='agent')
        ):
            with pytest.raises(RuntimeError, match='did not start with these settings'):
                await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('hi')

    async def test_a_sandboxed_run_does_not_attach_to_an_unsandboxed_chrome(self, chrome: FakeChrome, tmp_path: Path):
        profile = tmp_path / 'shared'
        async with launched(CDPBrowser(user_data_dir=profile, chrome_sandbox=False, session_scope='agent')):
            with pytest.raises(RuntimeError, match='did not start with these settings'):
                await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('hi')

    async def test_closing_the_tab_gives_up_on_a_chrome_that_stops_answering(
        self, chrome: FakeChrome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(client_module, 'SHUTDOWN_GRACE_SECONDS', 0.05)
        monkeypatch.setattr(toolset_module, 'SHUTDOWN_GRACE_SECONDS', 0.05)
        chrome.unanswered_methods = {'Target.closeTarget'}
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=tmp_path / 'profile')]).run('hi')
        assert 'Target.closeTarget' in commands(chrome, None)

    async def test_a_policy_subclass_shares_chrome_only_with_the_same_policy(self, chrome: FakeChrome, tmp_path: Path):
        """A subclass can refuse on state the policy's fields don't show, so an equal-looking one is not trusted."""

        class Custom(EgressPolicy):
            pass

        profile = tmp_path / 'shared'
        policy = Custom()
        async with launched(CDPBrowser(user_data_dir=profile, policy=policy, session_scope='agent')):
            await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile, policy=policy)]).run('b')
            assert len(chrome.launches) == 1
            with pytest.raises(RuntimeError, match='did not start with these settings'):
                capability = CDPBrowser(user_data_dir=profile, policy=Custom())
                await Agent(calls_then_reply(), capabilities=[capability]).run('c')

    async def test_popups_of_the_run_are_closed_with_its_tab(self, chrome: FakeChrome, tmp_path: Path):
        """A popup outlives its opener's connection, so the run closes the pages its tab opened."""

        def popup(target_id: str, opener: str) -> dict[str, object]:
            info = {'targetId': target_id, 'type': 'page', 'openerId': opener}
            params = {'sessionId': f'popup-{target_id}', 'targetInfo': info, 'waitingForDebugger': True}
            return {'method': 'Target.attachedToTarget', 'params': params}

        chrome.browser_events = [popup('POPUP', 'TAB-1'), popup('NESTED', 'POPUP'), popup('OTHER', 'PAGE-TARGET')]
        await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=tmp_path / 'profile')]).run('hi')
        closed = [params['targetId'] for _, method, params in chrome.received if method == 'Target.closeTarget']
        assert closed == ['TAB-1', 'NESTED', 'POPUP']

    async def test_a_profile_others_can_write_is_refused(self, chrome: FakeChrome, tmp_path: Path):
        """Its port file decides which Chrome a run sends commands to, so another user must not be able to plant one."""
        profile = tmp_path / 'shared'
        profile.mkdir()
        profile.chmod(0o777)
        with pytest.raises(RuntimeError, match='owned by another user or writable by others'):
            await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('hi')
        assert chrome.launches == []

    async def test_a_profile_another_user_owns_is_refused(
        self, chrome: FakeChrome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        profile = tmp_path / 'shared'
        profile.mkdir(mode=0o700)
        monkeypatch.setattr(os, 'getuid', lambda: profile.stat().st_uid + 1)
        with pytest.raises(RuntimeError, match='owned by another user or writable by others'):
            await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('hi')

    async def test_a_profile_under_a_directory_others_can_change_is_refused(self, chrome: FakeChrome, tmp_path: Path):
        """Another user who can rename entries above the profile could swap it for their own."""
        shared = tmp_path / 'shared'
        shared.mkdir()
        shared.chmod(0o777)
        (shared / 'profile').mkdir(mode=0o700)
        with pytest.raises(RuntimeError, match='can be changed by another user'):
            await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=shared / 'profile')]).run('hi')
        shared.chmod(0o1777)
        await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=shared / 'profile')]).run('hi')

    async def test_a_launch_handed_over_to_another_chrome_is_refused(self, chrome: FakeChrome, tmp_path: Path):
        """The port file is then the other Chrome's, so this launch's settings must not be recorded for it."""
        chrome.browser_pid = 4321
        with pytest.raises(RuntimeError, match='Another Chrome took over the profile'):
            await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=tmp_path / 'profile')]).run('hi')
        assert (tmp_path / 'profile' / 'pydantic-ai-cdp-browser.json').read_text() == '{}'
        # The other Chrome is left running: only the process this launch started is stopped.
        assert 'Browser.close' not in commands(chrome, None)

    async def test_a_profile_under_a_directory_another_user_owns_is_refused(
        self, chrome: FakeChrome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """A directory's owner can rename entries in it whatever its mode, so it could swap the profile."""
        profile = tmp_path / 'profile'
        profile.mkdir(mode=0o700)
        uid = profile.stat().st_uid
        real_stat = Path.stat

        def stat_as_other_owner(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
            info = real_stat(path, follow_symlinks=follow_symlinks)
            if path == tmp_path:
                return os.stat_result((info.st_mode, info.st_ino, info.st_dev, info.st_nlink, uid + 1, *info[5:]))
            return info

        monkeypatch.setattr(Path, 'stat', stat_as_other_owner)
        with pytest.raises(RuntimeError, match='can be changed by another user'):
            await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('hi')

    async def test_a_new_profile_under_a_directory_others_can_change_is_refused(
        self, chrome: FakeChrome, tmp_path: Path
    ):
        shared = tmp_path / 'shared'
        shared.mkdir()
        shared.chmod(0o777)
        with pytest.raises(RuntimeError, match='can be changed by another user'):
            await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=shared / 'new')]).run('hi')
        assert chrome.launches == []

    @pytest.mark.parametrize('reused_by_another_user', [False, True])
    async def test_a_chrome_whose_launching_process_ended_is_not_adopted(
        self, chrome: FakeChrome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reused_by_another_user: bool
    ):
        """Its WebSocket proxy and download denial ended with that process, so attaching would run without them."""
        profile = tmp_path / 'shared'
        chrome.ignore_close = True
        monkeypatch.setattr(client_module, 'SHUTDOWN_GRACE_SECONDS', 0.05)
        # Above Linux's largest process id, so no process has it.
        monkeypatch.setattr(os, 'getpid', lambda: 2**22 + 1)
        await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('first')
        monkeypatch.undo()
        if reused_by_another_user:
            # The launcher's id now belongs to another user's process, which `os.kill` may not signal.
            def probe(pid: int, sig: int) -> None:
                raise PermissionError

            monkeypatch.setattr(os, 'kill', probe)
        with pytest.raises(
            RuntimeError, match=r'Chrome \(PID \d+\) on .* was started by a `CDPBrowser` run that has ended'
        ):
            await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('hi')

    async def test_a_chrome_whose_launching_run_in_this_process_ended_is_not_adopted(
        self, chrome: FakeChrome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        profile = tmp_path / 'shared'
        chrome.ignore_close = True
        monkeypatch.setattr(client_module, 'SHUTDOWN_GRACE_SECONDS', 0.05)
        await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('first')
        with pytest.raises(RuntimeError, match='was started by a `CDPBrowser` run that has ended'):
            await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('hi')

    @pytest.mark.skipif(sys.platform == 'win32', reason='`os.kill` cannot probe a process there')
    async def test_a_run_attaches_to_a_chrome_another_running_process_launched(
        self, chrome: FakeChrome, tmp_path: Path
    ):
        """That process keeps its Chrome, so the run closes only its own tab."""
        launching, profile = tmp_path / 'launching', claimed_profile(tmp_path / 'shared')
        async with launched(CDPBrowser(user_data_dir=launching, session_scope='agent')):
            shutil.copy(launching / 'DevToolsActivePort', profile)
            record = json.loads((launching / 'pydantic-ai-cdp-browser.json').read_text())
            record['launcher'] = os.getppid()
            (profile / 'pydantic-ai-cdp-browser.json').write_text(json.dumps(record))
            chrome.received.clear()
            await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('hi')
            assert commands(chrome, None) == snapshot(
                ['Target.createTarget', 'Target.setAutoAttach', 'Target.closeTarget']
            )

    async def test_the_launch_record_replaces_a_link_instead_of_writing_through_it(
        self, chrome: FakeChrome, tmp_path: Path
    ):
        profile = tmp_path / 'profile'
        profile.mkdir()
        outside = tmp_path / 'outside.txt'
        outside.write_text('untouched')
        (profile / 'pydantic-ai-cdp-browser.json').symlink_to(outside)
        await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('hi')
        assert outside.read_text() == 'untouched'
        record = profile / 'pydantic-ai-cdp-browser.json'
        assert not record.is_symlink()
        saved = json.loads(record.read_text())
        assert sorted(saved) == ['devtools', 'launcher', 'owner'] and saved['launcher'] == os.getpid()

    async def test_the_launch_record_keeps_a_digest_of_extra_args(self, chrome: FakeChrome, tmp_path: Path):
        """A flag's value can be a secret, so the record, which outlives the run, does not hold the flags."""
        profile = tmp_path / 'profile'
        capability = CDPBrowser(user_data_dir=profile, extra_args=['--oauth2-client-secret=hunter2'])
        await Agent(calls_then_reply(), capabilities=[capability]).run('hi')
        record = (profile / 'pydantic-ai-cdp-browser.json').read_text()
        assert 'hunter2' not in record
        digest = hashlib.sha256(json.dumps(['--oauth2-client-secret=hunter2']).encode()).hexdigest()
        assert json.loads(json.loads(record)['owner'])['extra_args'] == digest

    def test_extra_args_cannot_replace_what_cdp_browser_sets(self):
        with pytest.raises(UserError, match=r'`extra_args` cannot set --disable-features, --proxy-server'):
            CDPBrowser(extra_args=['--proxy-server=socks5://x', '--disable-features=Translate', '--lang=en'])
        with pytest.raises(UserError, match=r'`extra_args` cannot set --incognito, --no-sandbox'):
            CDPBrowser(extra_args=['--incognito', '--No-Sandbox '])
        with pytest.raises(UserError, match=r'item 1 is not one') as error:
            CDPBrowser(extra_args=['--lang=en', 'https://internal.example/?token=secret'])
        assert 'secret' not in str(error.value)
        with pytest.raises(UserError, match=r'item 0, 2 is not one'):
            CDPBrowser(extra_args=['--', '--lang=en', '--=x', '--window-size=1280,900'])
        with pytest.raises(UserError, match=r'`extra_args` cannot set --disable-seccomp-filter-sandbox'):
            CDPBrowser(extra_args=['--disable-seccomp-filter-sandbox'])
        with pytest.raises(UserError, match=r'`extra_args` cannot set --disable-extensions-except, --load-extension'):
            CDPBrowser(extra_args=['--load-extension=/x', '--disable-extensions-except=/x'])
        with pytest.raises(UserError, match=r'`extra_args` cannot set --disk-cache-dir'):
            CDPBrowser(extra_args=['--disk-cache-dir=/tmp/shared'])
        with pytest.raises(UserError, match=r'`extra_args` cannot set --single-process'):
            CDPBrowser(extra_args=['--single-process'])
        with pytest.raises(UserError, match=r'`extra_args` cannot set --profile-directory'):
            CDPBrowser(extra_args=['--profile-directory=Work'])
        with pytest.raises(UserError, match=r'`extra_args` cannot set --enable-quic, --origin-to-force-quic-on'):
            CDPBrowser(extra_args=['--enable-quic', '--origin-to-force-quic-on=example.com:443'])

    async def test_a_headless_run_does_not_attach_to_a_headed_chrome(self, chrome: FakeChrome, tmp_path: Path):
        profile = tmp_path / 'shared'
        async with launched(CDPBrowser(user_data_dir=profile, headless=False, session_scope='agent')):
            with pytest.raises(RuntimeError, match='did not start with these settings'):
                await Agent(calls_then_reply(), capabilities=[CDPBrowser(user_data_dir=profile)]).run('hi')

    def test_from_spec_takes_a_profile_and_extra_args(self):
        capability = CDPBrowser[None].from_spec(user_data_dir='~/profile', extra_args=['--lang=en'])
        assert (capability.user_data_dir, capability.extra_args) == (Path('~/profile'), ('--lang=en',))
        assert CDPBrowser(user_data_dir='~/p') == CDPBrowser(user_data_dir=Path('~/p'))
        assert CDPBrowser[None].from_spec().extra_args == ()
        assert CDPBrowser(extra_args=['--lang=en']) == CDPBrowser(extra_args=('--lang=en',))


@pytest.mark.parametrize(
    ('method', 'params', 'outside'),
    [
        pytest.param('Runtime.evaluate', {'files': ['/x']}, False, id='not_an_upload'),
        pytest.param('DOM.setFileInputFiles', None, False, id='no_params'),
        pytest.param('DOM.setFileInputFiles', {'files': '/x'}, False, id='files_not_a_list'),
        pytest.param('Input.dispatchDragEvent', {'data': None}, False, id='no_drag_data'),
        pytest.param('Input.dispatchDragEvent', None, False, id='no_drag_params'),
        pytest.param('Input.dispatchDragEvent', {'data': {'files': ['/x']}}, True, id='drop'),
        pytest.param('Page.setInterceptFileChooserDialog', {'files': ['/x']}, False, id='chooser'),
    ],
)
async def test_uploads_outside_params(tmp_path: Path, method: str, params: JsonValue, outside: bool):
    secret = str(tmp_path / 'x')
    params = json.loads(json.dumps(params).replace('"/x"', json.dumps(secret)))
    if method == 'Input.dispatchDragEvent' and isinstance(params, dict) and isinstance(params['data'], dict):
        # Code Mode can pass a non-string key, which `json.dumps` sends as a string.
        params['data'] = {**params['data'], 0: None}  # pyright: ignore[reportArgumentType]
    result = await uploads_outside(method, params, root=tmp_path / 'root')
    assert [u.written for u in result] == ([secret] if outside else [])


async def test_uploads_outside(tmp_path: Path):
    root, secret = tmp_path / 'root', tmp_path / 'secret'
    root.mkdir()
    secret.write_text('key')
    (root / 'cover.png').write_text('png')
    (root / 'link').symlink_to(secret)
    network = ['//server/share/a', '\\\\server\\share\\a', '/\\server\\share\\a', '\\/server/share/a']
    files = [str(root / 'cover.png'), str(root / 'link'), str(secret), *network]
    outside = await uploads_outside('DOM.setFileInputFiles', {'files': files}, root=root)
    assert outside == [
        *(OutsideUpload(file, None) for file in network),
        OutsideUpload(str(root / 'link'), secret.resolve()),
        OutsideUpload(str(secret), secret.resolve()),
    ]
    assert await uploads_outside('DOM.setFileInputFiles', {'files': files[:2]}, root=None) == [
        OutsideUpload(str(root / 'cover.png'), (root / 'cover.png').resolve()),
        OutsideUpload(str(root / 'link'), secret.resolve()),
    ]
    # Code Mode passes a tuple, which Chrome receives as a JSON array.
    assert await uploads_outside('DOM.setFileInputFiles', {'files': (str(secret),)}, root=root) == [
        OutsideUpload(str(secret), secret.resolve())
    ]
    # Params `json.dumps` can't send never reach Chrome.
    assert await uploads_outside('DOM.setFileInputFiles', {'files': [str(secret)], 'x': object()}, root=root) == []
    assert await uploads_outside('Runtime.evaluate', {'files': [str(secret)]}, root=root) == []
    with pytest.raises(ModelRetry, match='by absolute path'):
        await uploads_outside('DOM.setFileInputFiles', {'files': ['a.png']}, root=root)
    with pytest.raises(ModelRetry, match='NUL'):
        await uploads_outside('DOM.setFileInputFiles', {'files': [f'{secret}\x00/../{root}/cover.png']}, root=root)


def test_default_allowed_methods_are_pinned():
    """Changing the default authority boundary needs a deliberate snapshot change; documented exclusions stay out."""
    assert DEFAULT_ALLOWED_CDP_METHODS == snapshot(
        (
            'Page.navigate',
            'Page.reload',
            'Page.getNavigationHistory',
            'Page.navigateToHistoryEntry',
            'Page.getFrameTree',
            'Page.getLayoutMetrics',
            'Page.captureScreenshot',
            'Runtime.evaluate',
            'Runtime.callFunctionOn',
            'Runtime.getProperties',
            'Runtime.releaseObject',
            'DOM.getDocument',
            'DOM.querySelector',
            'DOM.querySelectorAll',
            'DOM.describeNode',
            'DOM.resolveNode',
            'DOM.getOuterHTML',
            'DOM.getBoxModel',
            'DOM.getContentQuads',
            'DOM.scrollIntoViewIfNeeded',
            'DOM.focus',
            'Input.dispatchMouseEvent',
            'Input.dispatchKeyEvent',
            'Input.insertText',
        )
    )
    excluded_domains = {'Browser', 'Target', 'Fetch', 'Network'}
    assert [
        m for m in DEFAULT_ALLOWED_CDP_METHODS if m.split('.')[0] in excluded_domains or m in FILE_UPLOAD_CDP_METHODS
    ] == []


@dataclass(frozen=True)
class _TenantDeps:
    tenant_id: str
    profile: Path
    domains: list[str]
    policy: EgressPolicy | None = None


class _CallablePolicy(EgressPolicy):
    """An `EgressPolicy` subclass that also implements `__call__`, so `isinstance` must win over `callable`."""

    def __call__(self, ctx: object) -> EgressPolicy:  # pragma: no cover
        raise AssertionError('Should be treated as an EgressPolicy instance, not a resolver callable')


class TestMultiTenantCallables:
    async def test_concurrent_tenants_on_one_agent_stay_isolated(self, chrome: FakeChrome, tmp_path: Path):
        """Two concurrent runs on one shared agent resolve `user_data_dir` and `allowed_domains` without leaking."""
        dir_arrived = 0
        dir_barrier = anyio.Event()
        domains_arrived = 0
        domains_barrier = anyio.Event()

        async def resolve_dir(ctx: RunContext[_TenantDeps]) -> Path:
            nonlocal dir_arrived
            dir_arrived += 1
            if dir_arrived == 2:
                dir_barrier.set()
            await dir_barrier.wait()
            return ctx.deps.profile

        async def resolve_domains(ctx: RunContext[_TenantDeps]) -> list[str]:
            nonlocal domains_arrived
            domains_arrived += 1
            if domains_arrived == 2:
                domains_barrier.set()
            await domains_barrier.wait()
            return ctx.deps.domains

        seen_instructions: dict[str, str] = {}

        def make_model() -> FunctionModel:
            def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                first = messages[0]
                assert isinstance(first, ModelRequest)
                first_part = first.parts[0]
                assert isinstance(first_part, UserPromptPart)
                prompt = str(first_part.content)
                assert info.instructions is not None
                seen_instructions[prompt] = info.instructions
                calls = (
                    {'method': 'Page.navigate', 'params': {'url': f'https://{prompt}.example/'}},
                    {
                        'method': 'Page.navigate',
                        'params': {'url': f'https://{"b" if prompt == "a" else "a"}.example/'},
                    },
                )
                step = len(tool_returns(messages))
                if step < len(calls):
                    return ModelResponse(parts=[ToolCallPart('browser_cdp', calls[step])])
                return ModelResponse(parts=[TextPart(prompt)])

            return FunctionModel(respond)

        agent = Agent(
            make_model(),
            deps_type=_TenantDeps,
            capabilities=[CDPBrowser(user_data_dir=resolve_dir, allowed_domains=resolve_domains)],
        )
        deps_a = _TenantDeps(tenant_id='a', profile=tmp_path / 'tenant-a', domains=['a.example'])
        deps_b = _TenantDeps(tenant_id='b', profile=tmp_path / 'tenant-b', domains=['b.example'])
        results: dict[str, AgentRunResult[str]] = {}

        async def run_tenant(name: str, deps: _TenantDeps) -> None:
            results[name] = await agent.run(name, deps=deps)

        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            async with anyio.create_task_group() as tg:
                tg.start_soon(run_tenant, 'a', deps_a)
                tg.start_soon(run_tenant, 'b', deps_b)

        assert tool_returns(results['a'].all_messages()) == [
            {'frameId': 'PAGE-TARGET'},
            "'https://b.example/' is refused by the egress policy: domain not in allowed_domains",
        ]
        assert tool_returns(results['b'].all_messages()) == [
            {'frameId': 'PAGE-TARGET'},
            "'https://a.example/' is refused by the egress policy: domain not in allowed_domains",
        ]
        launched_dirs = {
            next(arg for arg in launch if arg.startswith('--user-data-dir=')).split('=', 1)[1]
            for launch in chrome.launches
        }
        assert launched_dirs == {str(deps_a.profile), str(deps_b.profile)}
        assert 'a.example' in seen_instructions['a'] and 'b.example' not in seen_instructions['a']
        assert 'b.example' in seen_instructions['b'] and 'a.example' not in seen_instructions['b']

    async def test_concurrent_tenants_with_policy_callable(self, chrome: FakeChrome, tmp_path: Path):
        arrived = 0
        barrier = anyio.Event()

        async def resolve_policy(ctx: RunContext[_TenantDeps]) -> EgressPolicy:
            nonlocal arrived
            arrived += 1
            if arrived == 2:
                barrier.set()
            await barrier.wait()
            assert ctx.deps.policy is not None
            return ctx.deps.policy

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            first = messages[0]
            assert isinstance(first, ModelRequest)
            first_part = first.parts[0]
            assert isinstance(first_part, UserPromptPart)
            prompt = str(first_part.content)
            calls = (
                {'method': 'Page.navigate', 'params': {'url': f'https://{prompt}.example/'}},
                {'method': 'Page.navigate', 'params': {'url': f'https://secret.{prompt}.example/'}},
            )
            step = len(tool_returns(messages))
            if step < len(calls):
                return ModelResponse(parts=[ToolCallPart('browser_cdp', calls[step])])
            return ModelResponse(parts=[TextPart(prompt)])

        agent = Agent(
            FunctionModel(respond),
            deps_type=_TenantDeps,
            capabilities=[CDPBrowser(policy=resolve_policy)],
        )
        deps_a = _TenantDeps(
            tenant_id='a',
            profile=tmp_path / 'a',
            domains=[],
            policy=EgressPolicy(allowed_domains=['a.example'], blocked_domains=['secret.a.example']),
        )
        deps_b = _TenantDeps(
            tenant_id='b',
            profile=tmp_path / 'b',
            domains=[],
            policy=EgressPolicy(allowed_domains=['b.example']),
        )
        results: dict[str, AgentRunResult[str]] = {}

        async def run_tenant(name: str, deps: _TenantDeps) -> None:
            results[name] = await agent.run(name, deps=deps)

        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            async with anyio.create_task_group() as tg:
                tg.start_soon(run_tenant, 'a', deps_a)
                tg.start_soon(run_tenant, 'b', deps_b)

        assert tool_returns(results['a'].all_messages()) == [
            {'frameId': 'PAGE-TARGET'},
            "'https://secret.a.example/' is refused by the egress policy: domain in blocked_domains",
        ]
        assert tool_returns(results['b'].all_messages()) == [
            {'frameId': 'PAGE-TARGET'},
            {'frameId': 'PAGE-TARGET'},
        ]

    async def test_sync_and_async_callables(self, chrome: FakeChrome, tmp_path: Path):
        sync_profile = tmp_path / 'sync-profile'
        async_profile = tmp_path / 'async-profile'

        # Sync user_data_dir (returning str -> Path) + sync allowed_domains returning [] (deny all)
        agent_deny_all = Agent(
            calls_then_reply({'method': 'Page.navigate', 'params': {'url': 'https://example.com/'}}),
            deps_type=_TenantDeps,
            capabilities=[
                CDPBrowser(
                    user_data_dir=lambda ctx: str(ctx.deps.profile),
                    allowed_domains=lambda ctx: ctx.deps.domains,
                )
            ],
        )
        res_deny = await agent_deny_all.run('go', deps=_TenantDeps(tenant_id='t', profile=sync_profile, domains=[]))
        assert tool_returns(res_deny.all_messages()) == [
            "'https://example.com/' is refused by the egress policy: domain not in allowed_domains"
        ]
        assert f'--user-data-dir={sync_profile}' in chrome.launches[-1]

        # Sync policy callable
        agent_sync_policy = Agent(
            calls_then_reply({'method': 'Page.navigate', 'params': {'url': 'https://allowed.example/'}}),
            deps_type=_TenantDeps,
            capabilities=[CDPBrowser(policy=lambda ctx: EgressPolicy(allowed_domains=ctx.deps.domains))],
        )
        res_sync_policy = await agent_sync_policy.run(
            'go', deps=_TenantDeps(tenant_id='t', profile=sync_profile, domains=['allowed.example'])
        )
        assert tool_returns(res_sync_policy.all_messages()) == [{'frameId': 'PAGE-TARGET'}]

        # Async user_data_dir (returning Path) + async allowed_domains with block_private_addresses=False
        async def async_dir(ctx: RunContext[_TenantDeps]) -> Path:
            return ctx.deps.profile

        async def async_domains(ctx: RunContext[_TenantDeps]) -> list[str]:
            return ctx.deps.domains

        agent_async = Agent(
            calls_then_reply({'method': 'Page.navigate', 'params': {'url': 'http://127.0.0.1:8000/'}}),
            deps_type=_TenantDeps,
            capabilities=[
                CDPBrowser(
                    user_data_dir=async_dir,
                    allowed_domains=async_domains,
                    block_private_addresses=False,
                )
            ],
        )
        res_async = await agent_async.run(
            'go', deps=_TenantDeps(tenant_id='t', profile=async_profile, domains=['127.0.0.1'])
        )
        assert tool_returns(res_async.all_messages()) == [{'frameId': 'PAGE-TARGET'}]
        assert f'--user-data-dir={async_profile}' in chrome.launches[-1]

    @pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
    async def test_parallel_calls_in_one_run_resolve_callables_once(self, chrome: FakeChrome, tmp_path: Path):
        dir_calls = 0
        policy_calls = 0
        entered_resolver = anyio.Event()
        release_resolver = anyio.Event()

        async def resolve_dir(ctx: RunContext[_TenantDeps]) -> Path:
            nonlocal dir_calls
            dir_calls += 1
            entered_resolver.set()
            await release_resolver.wait()
            return ctx.deps.profile

        async def resolve_policy(ctx: RunContext[_TenantDeps]) -> EgressPolicy:
            nonlocal policy_calls
            policy_calls += 1
            return EgressPolicy(allowed_domains=ctx.deps.domains)

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            tools = sorted(tool.name for tool in info.function_tools)
            if 'browser_cdp' not in tools:
                return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'cdp_browser'})])
            if not any(
                isinstance(part, ToolReturnPart) and part.tool_name == 'browser_cdp'
                for message in messages
                for part in message.parts
            ):
                return ModelResponse(
                    parts=[
                        ToolCallPart('browser_cdp', evaluate('document.title')),
                        ToolCallPart('browser_cdp', evaluate('document.title')),
                    ]
                )
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            FunctionModel(respond),
            deps_type=_TenantDeps,
            capabilities=[CDPBrowser(user_data_dir=resolve_dir, policy=resolve_policy, defer_loading=True)],
        )
        deps = _TenantDeps(tenant_id='t', profile=tmp_path / 'parallel', domains=['example.com'])

        async def unblocker() -> None:
            await entered_resolver.wait()
            await anyio.wait_all_tasks_blocked()
            release_resolver.set()

        result: AgentRunResult[str] | None = None
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            async with anyio.create_task_group() as tg:
                tg.start_soon(unblocker)
                result = await agent.run('go', deps=deps)

        assert result is not None and result.output == 'done'
        assert (dir_calls, policy_calls, len(chrome.launches)) == (1, 1, 1)

    @pytest.mark.parametrize(
        ('field_name', 'bad_value', 'match'),
        [
            pytest.param(
                'user_data_dir',
                None,
                r'`user_data_dir` callable must return a str or Path, got None',
                id='user_data_dir-none',
            ),
            pytest.param(
                'user_data_dir',
                '',
                r'`user_data_dir` callable must return a non-empty str or Path, got an empty string',
                id='user_data_dir-empty',
            ),
            pytest.param(
                'user_data_dir',
                '   ',
                r'`user_data_dir` callable must return a non-empty str or Path, got an empty string',
                id='user_data_dir-whitespace',
            ),
            pytest.param(
                'user_data_dir',
                '.',
                r'`user_data_dir` callable must return a non-empty str or Path, got current directory',
                id='user_data_dir-dot-str',
            ),
            pytest.param(
                'user_data_dir',
                Path(''),
                r'`user_data_dir` callable must return a non-empty str or Path, got an empty Path',
                id='user_data_dir-empty-path',
            ),
            pytest.param(
                'user_data_dir',
                Path('.'),
                r'`user_data_dir` callable must return a non-empty str or Path, got an empty Path',
                id='user_data_dir-dot-path',
            ),
            pytest.param(
                'user_data_dir',
                123,
                r'`user_data_dir` callable must return a str or Path, got int',
                id='user_data_dir-int',
            ),
            pytest.param(
                'allowed_domains',
                None,
                r'`allowed_domains` callable must return a list of domain strings, got None',
                id='allowed_domains-none',
            ),
            pytest.param(
                'allowed_domains',
                'example.com',
                r'`allowed_domains` callable must return a list of domain strings, got str',
                id='allowed_domains-bare-str',
            ),
            pytest.param(
                'allowed_domains',
                b'example.com',
                r'`allowed_domains` callable must return a list of domain strings, got bytes',
                id='allowed_domains-bytes',
            ),
            pytest.param(
                'allowed_domains',
                ['example.com', 123],
                r'`allowed_domains` callable must return a list of domain strings, got element of type int',
                id='allowed_domains-bad-element',
            ),
            pytest.param(
                'policy',
                None,
                r'`policy` callable must return an EgressPolicy, got None',
                id='policy-none',
            ),
            pytest.param(
                'policy',
                'example.com',
                r'`policy` callable must return an EgressPolicy, got str',
                id='policy-non-policy',
            ),
        ],
    )
    @pytest.mark.parametrize('defer_loading', [False, True], ids=['eager', 'deferred'])
    @pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
    async def test_fail_closed_invalid_callable_returns_never_launch_chrome(
        self,
        chrome: FakeChrome,
        field_name: str,
        bad_value: object,
        match: str,
        defer_loading: bool,
    ):
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            tools = sorted(tool.name for tool in info.function_tools)
            if 'browser_cdp' not in tools:
                return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'cdp_browser'})])
            return ModelResponse(parts=[ToolCallPart('browser_cdp', evaluate('document.title'))])

        def bad_resolver(ctx: RunContext[None]) -> object:
            return bad_value

        kwargs: dict[str, object] = {field_name: bad_resolver}
        capability = CDPBrowser[None](defer_loading=defer_loading, **kwargs)  # pyright: ignore[reportArgumentType]
        with pytest.raises(UserError, match=match):
            await Agent(FunctionModel(respond), deps_type=type(None), capabilities=[capability]).run('go')
        assert chrome.launches == []

    async def test_partial_resolution_failure_never_caches_or_launches_chrome(self, chrome: FakeChrome, tmp_path: Path):
        attempts = 0

        def flaky_policy(ctx: RunContext[None]) -> EgressPolicy:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return None  # pyright: ignore[reportReturnType]
            return EgressPolicy(allowed_domains=['example.com'])

        def get_dir(ctx: RunContext[None]) -> Path:
            return tmp_path / 'p'

        toolset = CDPBrowser[None](
            user_data_dir=get_dir,
            policy=flaky_policy,
            defer_loading=True,
        ).get_toolset()
        run_toolset = await toolset.for_run(RunContext(deps=None, model=TestModel(), usage=RunUsage()))
        async with run_toolset:
            with pytest.raises(UserError, match=r'`policy` callable must return an EgressPolicy, got None'):
                await run_toolset.browser_cdp('Runtime.evaluate', {'expression': '1'})
            assert chrome.launches == []
            assert not run_toolset._resolved  # pyright: ignore[reportPrivateUsage]
            result = await run_toolset.browser_cdp('Runtime.evaluate', {'expression': 'document.title'})
            assert result == {'result': {'type': 'string', 'value': 'Example Domain'}}
        assert attempts == 2 and len(chrome.launches) == 1

    @pytest.mark.parametrize('field_name', ['user_data_dir', 'allowed_domains', 'policy'])
    def test_agent_scope_rejects_per_run_callables(self, field_name: str):
        def resolver(ctx: RunContext[None]) -> object:
            return None  # pragma: no cover

        kwargs: dict[str, object] = {field_name: resolver}
        with pytest.raises(UserError, match=r"session_scope='agent' shares one Chrome across runs"):
            CDPBrowser[None](session_scope='agent', **kwargs)  # pyright: ignore[reportArgumentType]

    def test_toolset_agent_scope_rejects_per_run_callables(self):
        def get_dir(ctx: RunContext[None]) -> str:
            return '/tmp/p'  # pragma: no cover

        def get_policy(ctx: RunContext[None]) -> EgressPolicy:
            return EgressPolicy()  # pragma: no cover

        with pytest.raises(UserError, match=r'user_data_dir or policy') as dir_exc:
            CDPBrowserToolset[None](session_scope='agent', user_data_dir=get_dir)
        assert 'allowed_domains' not in str(dir_exc.value)
        with pytest.raises(UserError, match=r'user_data_dir or policy') as policy_exc:
            CDPBrowserToolset[None](session_scope='agent', policy=get_policy)
        assert 'allowed_domains' not in str(policy_exc.value)

    @pytest.mark.parametrize(
        'case',
        [
            'callable-policy-and-static-domains',
            'callable-policy-and-callable-domains',
            'callable-policy-and-block-private-false',
            'static-policy-and-callable-domains',
        ],
    )
    def test_policy_and_shorthands_mutual_exclusion_with_callables(self, case: str):
        def get_policy(ctx: RunContext[None]) -> EgressPolicy:
            return EgressPolicy()  # pragma: no cover

        def get_domains(ctx: RunContext[None]) -> list[str]:
            return ['example.com']  # pragma: no cover

        with pytest.raises(UserError, match='Pass either policy or the allowed_domains/block_private_addresses'):
            if case == 'callable-policy-and-static-domains':
                CDPBrowser[None](policy=get_policy, allowed_domains=['example.com'])
            elif case == 'callable-policy-and-callable-domains':
                CDPBrowser[None](policy=get_policy, allowed_domains=get_domains)
            elif case == 'callable-policy-and-block-private-false':
                CDPBrowser[None](policy=get_policy, block_private_addresses=False)
            else:
                CDPBrowser[None](policy=EgressPolicy(), allowed_domains=get_domains)

    async def test_callable_egress_policy_subclass_is_treated_as_static_policy(self, chrome: FakeChrome):
        """`isinstance(val, EgressPolicy)` is checked before `callable(val)`."""
        policy = _CallablePolicy(allowed_domains=['example.com'])
        async with CDPBrowser(policy=policy, session_scope='agent') as browser:
            result = await Agent(
                calls_then_reply({'method': 'Page.navigate', 'params': {'url': 'https://elsewhere.org/'}}),
                capabilities=[browser],
            ).run('go')
        assert tool_returns(result.all_messages()) == [
            "'https://elsewhere.org/' is refused by the egress policy: domain not in allowed_domains"
        ]

    def test_combine_handles_per_run_callables(self):
        def get_dir(ctx: RunContext[None]) -> str:
            return '/tmp/p'  # pragma: no cover

        def other_dir(ctx: RunContext[None]) -> str:
            return '/tmp/q'  # pragma: no cover

        same = CDPBrowser[None].combine(
            [CDPBrowser[None](user_data_dir=get_dir), CDPBrowser[None](user_data_dir=get_dir)]
        )
        assert isinstance(same, CDPBrowser) and same.user_data_dir is get_dir
        with pytest.raises(UserError, match=r"disagree on 'user_data_dir'"):
            CDPBrowser[None].combine(
                [CDPBrowser[None](user_data_dir=get_dir), CDPBrowser[None](user_data_dir=other_dir)]
            )

    @pytest.mark.parametrize('defer_loading', [False, True], ids=['eager', 'deferred'])
    @pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
    async def test_event_domains_enforced_when_user_data_dir_resolved_via_callable(
        self, chrome: FakeChrome, tmp_path: Path, defer_loading: bool
    ):
        navigate = {'method': 'Page.navigate', 'params': {'url': 'https://example.com'}}
        steps = [
            {**navigate, 'wait_for_event': 'Network.requestWillBeSentExtraInfo'},
            {**navigate, 'wait_for_event': 'Page.loadEventFired'},
        ]

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            tools = sorted(tool.name for tool in info.function_tools)
            if 'browser_cdp' not in tools:
                return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'cdp_browser'})])
            cdp_returns = [
                part.content
                for message in messages
                for part in message.parts
                if isinstance(part, ToolReturnPart) and part.tool_name == 'browser_cdp'
            ]
            if len(cdp_returns) < len(steps):
                return ModelResponse(parts=[ToolCallPart('browser_cdp', steps[len(cdp_returns)])])
            return ModelResponse(parts=[TextPart('done')])

        def get_dir(ctx: RunContext[None]) -> Path:
            return tmp_path / 'profile'

        agent = Agent(
            FunctionModel(respond),
            deps_type=type(None),
            capabilities=[CDPBrowser[None](user_data_dir=get_dir, defer_loading=defer_loading)],
        )
        result = await agent.run('go')
        cdp_returns = [
            part.content
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == 'browser_cdp'
        ]
        assert cdp_returns == [
            'Network.requestWillBeSentExtraInfo is not allowed: wait only for events of DOM, Input, Page, Runtime',
            {'result': {'frameId': 'PAGE-TARGET'}, 'event': {'timestamp': 1.0}},
        ]
        sent = [method for _, method, _ in chrome.received]
        assert sent.index('Network.enable') < sent.index('Network.setBypassServiceWorker')
        assert sent.count('Page.navigate') == 1

    @pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
    async def test_defer_loading_does_not_invoke_callables_until_first_browser_tool_call(
        self, chrome: FakeChrome, tmp_path: Path
    ):
        dir_calls = 0
        domains_calls = 0

        def get_dir(ctx: RunContext[None]) -> Path:
            nonlocal dir_calls
            dir_calls += 1
            return tmp_path / 'deferred-profile'

        def get_domains(ctx: RunContext[None]) -> list[str]:
            nonlocal domains_calls
            domains_calls += 1
            return ['example.com']

        browser = CDPBrowser[None](user_data_dir=get_dir, allowed_domains=get_domains, defer_loading=True)

        # Run 1: never loads capability -> callables never called, Chrome never launched.
        await Agent(TestModel(call_tools=[]), deps_type=type(None), capabilities=[browser]).run('no browser')
        assert (dir_calls, domains_calls, len(chrome.launches)) == (0, 0, 0)

        # Run 2: loads capability -> still not called until first browser_cdp call!
        seen_context_parts: list[list[str]] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            tools = sorted(tool.name for tool in info.function_tools)
            if 'browser_cdp' not in tools:
                assert (dir_calls, domains_calls, len(chrome.launches)) == (0, 0, 0)
                return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'cdp_browser'})])
            seen_context_parts.append(
                [
                    part.content
                    for message in messages
                    if isinstance(message, ModelRequest)
                    for part in message.parts
                    if isinstance(part, UserPromptPart) and isinstance(part.content, str)
                ]
            )
            cdp_returns = [
                part
                for message in messages
                for part in message.parts
                if isinstance(part, ToolReturnPart) and part.tool_name == 'browser_cdp'
            ]
            if not cdp_returns:
                # After load_capability, BEFORE the first browser_cdp call: callables still NOT invoked!
                assert (dir_calls, domains_calls, len(chrome.launches)) == (0, 0, 0)
                return ModelResponse(parts=[ToolCallPart('browser_cdp', evaluate('document.title'))])
            return ModelResponse(parts=[TextPart('done')])

        result = await Agent(FunctionModel(respond), deps_type=type(None), capabilities=[browser]).run('use browser')
        assert result.output == 'done'
        assert (dir_calls, domains_calls, len(chrome.launches)) == (1, 1, 1)
        # Keep the generic notice across the deferred run so resolving on the first browser call does not bust the prompt cache.
        assert any('determined by the per-run egress policy' in text for text in seen_context_parts[0])
        assert any('determined by the per-run egress policy' in text for text in seen_context_parts[1])

    @pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
    async def test_defer_loading_browser_drive_resolves_callables_before_navigation_check(self, chrome: FakeChrome):
        domains_calls = 0

        def get_domains(ctx: RunContext[None]) -> list[str]:
            nonlocal domains_calls
            domains_calls += 1
            return ['allowed.example']

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            tools = sorted(tool.name for tool in info.function_tools)
            if 'browser_drive' not in tools:
                return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'cdp_browser'})])
            drive_returns = [
                part
                for message in messages
                for part in message.parts
                if isinstance(part, ToolReturnPart) and part.tool_name == 'browser_drive'
            ]
            if not drive_returns:
                assert domains_calls == 0
                return ModelResponse(
                    parts=[ToolCallPart('browser_drive', {'goal': 'read', 'url': 'https://blocked.example/'})]
                )
            return ModelResponse(parts=[TextPart('refused')])

        result = await Agent(
            FunctionModel(respond),
            deps_type=type(None),
            capabilities=[CDPBrowser[None](driver='test', allowed_domains=get_domains, defer_loading=True)],
        ).run('go')
        assert result.output == 'refused'
        assert domains_calls == 1
        assert chrome.launches == []
        drive_returns = [
            part.content
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == 'browser_drive'
        ]
        assert drive_returns == [
            "'https://blocked.example/' is refused by the egress policy: domain not in allowed_domains"
        ]

    async def test_direct_toolset_guards_for_unresolved_callables(self, chrome: FakeChrome, tmp_path: Path):
        called = False

        def get_policy(ctx: RunContext[None]) -> EgressPolicy:  # pragma: no cover
            nonlocal called
            called = True
            return EgressPolicy()

        def get_dir(ctx: RunContext[None]) -> Path:  # pragma: no cover
            nonlocal called
            called = True
            return Path('/tmp/unused')

        toolset = CDPBrowserToolset[None](policy=get_policy, user_data_dir=get_dir)
        # Before resolution, policy defaults to fail-closed deny-all and user_data_dir is None.
        assert toolset.policy.allowed_domains == []
        assert toolset.user_data_dir is None
        with pytest.raises(RuntimeError, match='must be entered'):
            await toolset.browser_cdp('Runtime.evaluate', {'expression': '1'})
        assert not called
        # Entering an unresolved prototype (as `async with agent:` does) succeeds without starting Chrome;
        # calling a browser tool directly on the prototype without `for_run(ctx)` still raises.
        async with toolset:
            with pytest.raises(RuntimeError, match=r'requires `for_run\(ctx\)`'):
                await toolset.browser_cdp('Runtime.evaluate', {'expression': '1'})
        assert not called

        # Both attributes remain plain assignable attributes for backwards compatibility and override resolvers.
        replacement_policy = EgressPolicy(allowed_domains=['static.example'])
        replacement_dir = tmp_path / 'static-profile'
        toolset.policy = replacement_policy
        toolset.user_data_dir = replacement_dir
        assert toolset.policy is replacement_policy
        assert toolset.user_data_dir == replacement_dir
        async with toolset:
            assert toolset.policy is replacement_policy
            assert toolset.user_data_dir == replacement_dir
        assert not called

    async def test_async_with_agent_works_with_per_run_callables(self, chrome: FakeChrome, tmp_path: Path):
        """Entering `async with agent:` leaves the unresolved prototype unstarted and launches per-run Chrome on run()."""
        dir_calls = 0

        def get_dir(ctx: RunContext[str]) -> Path:
            nonlocal dir_calls
            dir_calls += 1
            return tmp_path / ctx.deps

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if not tool_returns(messages):
                return ModelResponse(parts=[ToolCallPart('browser_cdp', evaluate('document.title'))])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            FunctionModel(respond),
            deps_type=str,
            capabilities=[
                CDPBrowser(
                    user_data_dir=get_dir,
                    allowed_domains=lambda ctx: [f'{ctx.deps}.example'],
                )
            ],
        )
        async with agent:
            assert dir_calls == 0
            assert chrome.launches == []
            result = await agent.run('go', deps='tenant-a')

        assert result.output == 'done'
        assert dir_calls == 1
        assert len(chrome.launches) == 1
        assert f'--user-data-dir={tmp_path / "tenant-a"}' in chrome.launches[0]
