"""`PlaywrightBrowser`'s egress policy against a real Chromium and loopback servers.

Skipped where no Chromium is installed: the behavior under test is which requests Chromium sends,
which the doubles in `test_playwright.py` cannot show. `.test` names resolve to loopback inside
Chromium, and the suite's resolver stub answers them with a public address, so they stand for
public sites while `127.0.0.1` is what the policy refuses.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from collections.abc import AsyncGenerator, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import get_args
from urllib.parse import parse_qs, quote, urlsplit

import pytest
from playwright.sync_api import sync_playwright

import pydantic_ai_harness.playwright._toolset as toolset_module
from pydantic_ai_harness.playwright import (
    EgressPolicy,
    EgressRequest,
    PlaywrightBrowserSession,
    PlaywrightBrowserToolset,
    RequestKind,
)


def _chromium_installed() -> bool:
    with sync_playwright() as driver:
        return os.path.exists(driver.chromium.executable_path)


pytestmark = pytest.mark.skipif(not _chromium_installed(), reason='Chromium is not installed')


@dataclass
class _Server:
    port: int = 0
    requests: list[str] = field(default_factory=list[str])


@pytest.fixture
def server() -> Iterator[_Server]:
    """One listener, reached as `origin.test` (permitted) and as `127.0.0.1` (refused)."""
    state = _Server()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_POST(self) -> None:
            self.do_GET()

        def do_GET(self) -> None:
            url = urlsplit(self.path)
            query = {key: values[0] for key, values in parse_qs(url.query).items()}
            state.requests.append(f'{self.command} {url.path}')
            if url.path == '/forward':
                self.send_response(int(query['status']))
                self.send_header('Location', query['to'])
                self.end_headers()
                return
            self.send_response(200)
            if 'rules' in query:
                self.send_header('Speculation-Rules', f'"/rules?json={quote(query["rules"], safe="")}"')
            if url.path == '/rules':
                self.send_header('Content-Type', 'application/speculationrules+json')
                self.end_headers()
                self.wfile.write(query['json'].encode())
                return
            self.send_header('Content-Type', 'text/javascript' if url.path.endswith('.js') else 'text/html')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(query.get('body', 'LOOPBACK-CONTENT').encode())

    httpd = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    state.port = httpd.server_port
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield state
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


_POLICIES = {
    'default': EgressPolicy(),
    'allowlist': EgressPolicy(
        allowed_domains=['origin.test'],
        block_private_addresses=False,
        allowlist_reach=frozenset(get_args(RequestKind)),
    ),
    'blocklist': EgressPolicy(blocked_domains=['127.0.0.1'], block_private_addresses=False),
}


@pytest.fixture(params=list(_POLICIES))
def policy(request: pytest.FixtureRequest) -> EgressPolicy:
    return _POLICIES[request.param]


@asynccontextmanager
async def _browser(
    policy: EgressPolicy, monkeypatch: pytest.MonkeyPatch
) -> AsyncGenerator[PlaywrightBrowserToolset[None]]:
    launch_args = toolset_module._ENFORCED_POLICY_LAUNCH_ARGS  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(
        toolset_module,
        '_ENFORCED_POLICY_LAUNCH_ARGS',
        (*launch_args, '--host-resolver-rules=MAP *.test 127.0.0.1'),
    )
    async with PlaywrightBrowserSession(policy=policy, chromium_sandbox=False) as session:
        yield PlaywrightBrowserToolset[None](session=session)


def _urls(server: _Server, status: int) -> tuple[str, str]:
    """The permitted origin, and a URL on it that forwards to the refused address."""
    origin = f'http://origin.test:{server.port}'
    to = quote(f'http://127.0.0.1:{server.port}/refused', safe='')
    return origin, f'{origin}/forward?status={status}&to={to}'


@pytest.mark.parametrize('status', [301, 302, 307, 308])
async def test_navigate_applies_policy_to_each_url(
    status: int, policy: EgressPolicy, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, forward = _urls(server, status)
    async with _browser(policy, monkeypatch) as toolset:
        result = await toolset.navigate(forward)

    assert 'LOOPBACK-CONTENT' not in str(result)
    assert server.requests == ['GET /forward']


@pytest.mark.parametrize(
    'script',
    [
        pytest.param("fetch(target, {method: 'POST', body: 'x'})", id='fetch'),
        pytest.param('new Image().src = target', id='image'),
        pytest.param(
            "document.body.append(Object.assign(document.createElement('iframe'), {src: target}))", id='frame'
        ),
        pytest.param('window.open(target)', id='new-tab'),
        pytest.param("new Worker('/s.js?body=' + encodeURIComponent(`fetch(${JSON.stringify(target)})`))", id='script'),
    ],
)
async def test_page_requests_apply_policy_to_each_url(
    script: str, policy: EgressPolicy, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin, forward = _urls(server, 307)
    async with _browser(policy, monkeypatch) as toolset:
        await toolset.navigate(origin)
        await toolset.execute_js(f'(() => {{ const target = {json.dumps(forward)}; {script}; }})()')
        # real-wait: Chromium gives no signal that it will not send a request
        await asyncio.sleep(1)

    assert [request for request in server.requests if request.endswith('/forward')]
    assert [request for request in server.requests if request.endswith('/refused')] == []


@pytest.mark.parametrize(
    ('script', 'loaded'),
    [
        pytest.param("new Worker('/s.js?body=' + code)", 1, id='direct'),
        pytest.param(
            "new Worker('/s.js?body=' + encodeURIComponent(`new Worker('/s.js?body=${code}')`))", 2, id='second-level'
        ),
        pytest.param("new SharedWorker('/s.js?body=' + code)", 0, id='cross-tab'),
    ],
)
async def test_page_scripts_open_no_refused_socket(
    script: str, loaded: int, policy: EgressPolicy, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin, _ = _urls(server, 307)
    code = f"new WebSocket('ws://127.0.0.1:{server.port}/refused')"
    async with _browser(policy, monkeypatch) as toolset:
        await toolset.navigate(origin)
        # `encodeURIComponent` leaves single quotes, which would end the outer script's string.
        encode = f'encodeURIComponent({json.dumps(code)}).replaceAll("\'", "%27")'
        await toolset.execute_js(f'(() => {{ const code = {encode}; {script}; }})()')
        # real-wait: Chromium gives no signal that it will not send a request
        await asyncio.sleep(1)

    assert server.requests.count('GET /s.js') == loaded
    assert 'GET /refused' not in server.requests


_RULES = {'source': 'list', 'eagerness': 'immediate'}


@pytest.mark.parametrize('action', [pytest.param('prefetch', id='fetched'), pytest.param('prerender', id='rendered')])
@pytest.mark.parametrize('placement', ['markup', 'script', pytest.param('shadow', id='component'), 'header'])
async def test_page_content_loads_no_refused_url(
    action: str, placement: str, policy: EgressPolicy, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin, _ = _urls(server, 307)
    rules = json.dumps({action: [{**_RULES, 'urls': [f'http://127.0.0.1:{server.port}/refused']}]})
    add = (
        f"const s = document.createElement('script'); s.type = 'speculationrules'; s.textContent = {json.dumps(rules)};"
    )
    page = {
        'markup': f'<script type="speculationrules">{rules}</script>',
        'script': f'<body><script>{add} document.body.append(s)</script>',
        'shadow': f"<body><div id=h></div><script>{add} h.attachShadow({{mode: 'closed'}}).append(s)</script>",
        'header': 'x',
    }[placement]
    url = f'{origin}/page?body={quote(page, safe="")}'
    if placement == 'header':
        url += f'&rules={quote(rules, safe="")}'
    async with _browser(policy, monkeypatch) as toolset:
        await toolset.navigate(url)
        # real-wait: Chromium gives no signal that it will not send a request
        await asyncio.sleep(1.5)

    assert 'GET /refused' not in server.requests


@pytest.mark.parametrize('tool', ['get_text', 'snapshot', 'screenshot'])
async def test_read_tools_recheck_the_page_url(
    tool: str, policy: EgressPolicy, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin, _ = _urls(server, 307)
    async with _browser(policy, monkeypatch) as toolset:
        await toolset.navigate(origin)
        await toolset.execute_js(f"setTimeout(() => location.href = 'http://127.0.0.1:{server.port}/refused', 300)")
        # real-wait: Chromium gives no signal that it will not send a request
        await asyncio.sleep(1)
        read = {'get_text': toolset.get_text, 'snapshot': toolset.snapshot, 'screenshot': toolset.screenshot}[tool]
        result = await read()

    assert 'LOOPBACK-CONTENT' not in str(result)
    assert str(result).startswith('Error:')


class _RefusesLoopback(EgressPolicy):
    def refuse(self, request: EgressRequest) -> str | None:
        return 'refused by this policy' if '127.0.0.1' in request.url else None


@pytest.mark.parametrize(
    'script',
    [
        pytest.param('fetch(`http://${target}`)', id='fetch'),
        pytest.param(
            "document.body.append(Object.assign(document.createElement('iframe'), {src: `http://${target}`}))",
            id='frame',
        ),
        pytest.param('new WebSocket(`ws://${target}`)', id='socket'),
    ],
)
async def test_refuse_override_is_guarded(script: str, server: _Server, monkeypatch: pytest.MonkeyPatch) -> None:
    # `localhost` resolves without the test's launch switch, and the override permits it.
    origin = f'http://localhost:{server.port}/page'
    target = f'127.0.0.1:{server.port}/refused'
    async with _browser(_RefusesLoopback(block_private_addresses=False), monkeypatch) as toolset:
        await toolset.navigate(origin)
        await toolset.execute_js(f'(() => {{ const target = {json.dumps(target)}; {script}; }})()')
        # real-wait: Chromium gives no signal that it will not send a request
        await asyncio.sleep(1)
        recorded = await toolset.network_requests(errors_only=True)

    assert recorded.count('refused by this policy') == 1
    assert 'GET /page' in server.requests
    assert 'GET /refused' not in server.requests
