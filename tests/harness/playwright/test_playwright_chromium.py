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
import sys
import tempfile
import threading
from collections.abc import AsyncGenerator, Callable, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import get_args
from urllib.parse import parse_qs, quote, urlsplit

import pytest
from playwright.async_api import Browser, BrowserType, Error, async_playwright

import pydantic_ai_harness.playwright._toolset as toolset_module
from pydantic_ai_harness.playwright import (
    CdpContextMode,
    EgressPolicy,
    EgressRequest,
    PlaywrightBrowserSession,
    PlaywrightBrowserToolset,
    RequestKind,
)
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.harness._socks_client import PUBLIC_ADDRESS, dial_public_on_loopback

_installed: dict[str, bool] = {}


@pytest.fixture(autouse=True)
async def require_chromium() -> None:
    # Asked when a test runs, once per process, so collecting this module starts no driver.
    if not _installed:
        async with async_playwright() as driver:
            _installed['chromium'] = os.path.exists(driver.chromium.executable_path)
    if not _installed['chromium']:  # pragma: no cover
        pytest.skip('Chromium is not installed')


_RULES = {'source': 'list', 'eagerness': 'immediate'}


def _rules(action: str, url: str) -> str:
    return json.dumps({action: [{**_RULES, 'urls': [url]}]})


# The `Speculation-Rules` header each page path sends, and the file each header names.
_RULE_HEADERS = {f'/with-{action}-header': f'"/{action}-rules"' for action in ('prefetch', 'prerender')}
_RULE_FILES: dict[str, Callable[[int], str]] = {
    f'/{action}-rules': lambda port, action=action: _rules(action, f'http://127.0.0.1:{port}/refused')
    for action in ('prefetch', 'prerender')
}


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
                self.send_header('Location', query.get('to', f'http://127.0.0.1:{state.port}/refused'))
                self.end_headers()
                return
            self.send_response(200)
            if url.path == '/reporting':
                self.send_header('Reporting-Endpoints', f'default="http://127.0.0.1:{state.port}/refused"')
                self.send_header('NEL', '{"report_to": "default", "max_age": 60, "failure_fraction": 1.0}')
                self.send_header('Content-Security-Policy', "img-src 'none'; report-to default")
            if url.path in _RULE_HEADERS:
                self.send_header('Speculation-Rules', _RULE_HEADERS[url.path])
            if url.path in _RULE_FILES:
                self.send_header('Content-Type', 'application/speculationrules+json')
                self.end_headers()
                self.wfile.write(_RULE_FILES[url.path](state.port).encode())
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
    policy: EgressPolicy, monkeypatch: pytest.MonkeyPatch, *, headless: bool = True
) -> AsyncGenerator[PlaywrightBrowserToolset[None]]:
    # `.test` names need a resolver rule inside Chromium, and the session takes no launch arguments,
    # so the rule joins the switches it launches with.
    launch_args = toolset_module._ENFORCED_POLICY_ARGS  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(
        toolset_module,
        '_ENFORCED_POLICY_ARGS',
        (*launch_args, '--host-resolver-rules=MAP *.test 127.0.0.1'),
    )
    # Under the default policy Chromium sends `.test` names to the launch proxy, which skips that rule and dials what
    # the `no_real_dns` stub answers. The proxy's policy check keeps the stub's public address, and only the dial
    # goes to loopback, as the rule does for the other policies.
    dialed = dial_public_on_loopback(monkeypatch)
    async with PlaywrightBrowserSession(policy=policy, headless=headless, chromium_sandbox=False) as session:
        yield PlaywrightBrowserToolset[None](session=session)
    # Chromium took the launch proxy: only the address block launches one, and only the stub's address is dialed.
    if policy.block_private_addresses:
        assert dialed and set(dialed) == {PUBLIC_ADDRESS}


def _urls(server: _Server, status: int) -> tuple[str, str]:
    """The permitted origin, and a URL on it that forwards to the refused address."""
    origin = f'http://origin.test:{server.port}'
    return origin, f'{origin}/forward?status={status}'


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


def _declarative(rules: str, mode: str = 'open') -> str:
    """A host element whose shadow root the HTML parser fills with `rules`."""
    return f'<div><template shadowrootmode="{mode}"><script type="speculationrules">{rules}</script></template></div>'


@pytest.mark.parametrize('action', [pytest.param('prefetch', id='fetched'), pytest.param('prerender', id='rendered')])
@pytest.mark.parametrize(
    'placement',
    [
        'markup',
        'script',
        'delayed',
        'own-matches',
        'proto-matches',
        'nodelist-length',
        pytest.param('shadow', id='component'),
        'declarative',
        'nested-declarative',
        'header',
    ],
)
async def test_page_content_loads_no_refused_url(
    action: str, placement: str, policy: EgressPolicy, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin, _ = _urls(server, 307)
    rules = _rules(action, f'http://127.0.0.1:{server.port}/refused')
    add = (
        f"const s = document.createElement('script'); s.type = 'speculationrules'; s.textContent = {json.dumps(rules)};"
    )
    page = {
        'markup': f'<script type="speculationrules">{rules}</script>',
        'script': f'<body><script>{add} document.body.append(s)</script>',
        'delayed': (
            "<body><script>const s = document.createElement('script'); document.body.append(s); "
            f"setTimeout(() => {{ s.type = 'speculationrules'; s.textContent = {json.dumps(rules)}; }}, 50);</script>"
        ),
        'own-matches': f'<body><script>{add} s.matches = () => false; document.body.append(s)</script>',
        'proto-matches': f'<body><script>Element.prototype.matches = () => false; {add} document.body.append(s)</script>',
        'nodelist-length': (
            "<body><script>Object.defineProperty(NodeList.prototype, 'length', { get: () => 0 }); "
            f'{add} document.body.append(s)</script>'
        ),
        'shadow': f"<body><div id=h></div><script>{add} h.attachShadow({{mode: 'closed'}}).append(s)</script>",
        'declarative': _declarative(rules),
        'nested-declarative': (
            f'<section><div><template shadowrootmode="open">{_declarative(rules)}</template></div></section>'
        ),
        'header': 'x',
    }[placement]
    path = f'with-{action}-header' if placement == 'header' else 'page'
    url = f'{origin}/{path}?body={quote(page, safe="")}'
    async with _browser(policy, monkeypatch) as toolset:
        await toolset.navigate(url)
        # real-wait: Chromium gives no signal that it will not send a request
        await asyncio.sleep(1.5)

    assert 'GET /refused' not in server.requests


async def test_page_script_walks_deeply_nested_shadow_roots(server: _Server, monkeypatch: pytest.MonkeyPatch) -> None:
    origin, _ = _urls(server, 307)
    rules = _rules('prefetch', f'http://127.0.0.1:{server.port}/refused')
    # A chain of hosts, each in the open shadow root of the next, added in one step beside a rule in the light DOM.
    # The deepest root holds an inert rules script, which only a walk that reaches it removes.
    # `setHTMLUnsafe` parses each root: a chain built with `attachShadow` loads far more slowly.
    # 6000 levels: a walk that recurses per root ran out of stack in 30 of 30 loads here, and in none of 10 at 5000.
    page = (
        "<body><script>const start = document.createElement('div'); "
        "start.setHTMLUnsafe('<script type=speculationrules>{}<\\/script>'); "
        'const inner = start.firstChild; let chain = inner; for (let i = 0; i < 6000; i++) { '
        "const wrapper = document.createElement('section'); "
        "wrapper.setHTMLUnsafe('<div><template shadowrootmode=open></template></div>'); "
        'const host = wrapper.firstChild; host.shadowRoot.append(chain); chain = host; } '
        "const s = document.createElement('script'); s.type = 'speculationrules'; "
        f"s.textContent = {json.dumps(rules)}; chain.style.display = 'none'; document.body.append(chain, s); "
        "document.title = 'built'</script>"
    )
    async with _browser(_POLICIES['allowlist'], monkeypatch) as toolset:
        await toolset.navigate(f'{origin}/page?body={quote(page, safe="")}')
        built = await toolset.execute_js('`${document.title} ${inner.isConnected}`')
        # real-wait: Chromium gives no signal that it will not send a request
        await asyncio.sleep(1.5)

    assert 'built false' in str(built)
    assert 'GET /refused' not in server.requests


@pytest.mark.parametrize('action', [pytest.param('prefetch', id='fetched'), pytest.param('prerender', id='rendered')])
@pytest.mark.parametrize('prediction_off', [pytest.param(True, id='prediction-off'), pytest.param(False, id='control')])
async def test_a_browser_with_a_window_sends_no_speculative_request(
    prediction_off: bool, action: str, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not prediction_off:
        preferences = toolset_module._ENFORCED_POLICY_PREFERENCES  # pyright: ignore[reportPrivateUsage]
        monkeypatch.setattr(
            toolset_module,
            '_ENFORCED_POLICY_PREFERENCES',
            {key: value for key, value in preferences.items() if key != 'net'},
        )
    # A display that draws no windows.
    launch_args = toolset_module._ENFORCED_POLICY_ARGS  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(toolset_module, '_ENFORCED_POLICY_ARGS', (*launch_args, '--ozone-platform=headless'))
    origin, _ = _urls(server, 307)
    rules = _rules(action, f'http://127.0.0.1:{server.port}/refused')
    # The page observer cannot see a closed root.
    page = _declarative(rules, 'closed')
    async with _browser(_POLICIES['allowlist'], monkeypatch, headless=False) as toolset:
        await toolset.navigate(f'{origin}/page?body={quote(page, safe="")}')
        # real-wait: Chromium gives no signal that it will not send a request
        await asyncio.sleep(1.5)

    assert [request for request in server.requests if request.startswith('GET /page')]
    assert ('GET /refused' not in server.requests) is prediction_off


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


async def _drain_stream(stream: asyncio.StreamReader) -> None:
    while await stream.read(65_536):
        pass


@asynccontextmanager
async def _shared_browser(*switches: str) -> AsyncGenerator[tuple[str, Browser]]:
    """A Chromium the session reaches over `cdp_url`, and a second client of it."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        async with async_playwright() as driver:
            process = await asyncio.create_subprocess_exec(
                driver.chromium.executable_path,
                '--headless=new',
                '--no-sandbox',
                '--remote-debugging-port=0',
                f'--user-data-dir={profile}',
                *switches,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            assert process.stderr is not None
            drain: asyncio.Task[None] | None = None
            try:
                # Chromium names the port it took once it is listening.
                line = b''
                while b'DevTools listening on' not in line:
                    line = await asyncio.wait_for(process.stderr.readline(), READINESS_WAIT_TIMEOUT)
                    assert line, 'Chromium exited before it was listening'
                endpoint = line.split()[-1].decode()
                # Keep draining stderr while Chromium runs so >64 KiB of log output cannot fill the pipe and deadlock it.
                drain = asyncio.create_task(_drain_stream(process.stderr))
                yield endpoint, await driver.chromium.connect_over_cdp(endpoint)
            finally:
                if process.returncode is None:
                    process.terminate()
                await process.wait()
                if drain is not None:
                    drain.cancel()
                    await asyncio.gather(drain, return_exceptions=True)


async def test_another_contexts_document_is_passed_on_unchanged(server: _Server) -> None:
    async with _shared_browser() as (endpoint, browser):
        async with PlaywrightBrowserSession(cdp_url=endpoint) as session:
            await PlaywrightBrowserToolset[None](session=session).navigate('about:blank')
            other = await (await browser.new_context()).new_page()
            await other.goto(f'http://localhost:{server.port}/with-prefetch-header')
            # real-wait: Chromium gives no signal when it has finished loading the named URLs
            await asyncio.sleep(1.5)

    assert 'GET /prefetch-rules' in server.requests
    assert 'GET /refused' in server.requests


async def test_another_context_is_left_alone_while_the_session_starts(server: _Server) -> None:
    failures: list[str] = []
    async with _shared_browser() as (endpoint, browser):
        other = await (await browser.new_context()).new_page()
        starting = True

        async def keep_navigating() -> None:
            while starting:
                try:
                    await other.goto(f'http://127.0.0.1:{server.port}/theirs', timeout=2000)
                except Error as exc:  # pragma: no cover
                    failures.append(str(exc))

        navigating = asyncio.create_task(keep_navigating())
        async with PlaywrightBrowserSession(cdp_url=endpoint) as session:
            toolset = PlaywrightBrowserToolset[None](session=session)
            await toolset.navigate('about:blank')
            recorded = await toolset.network_requests(errors_only=True)
            starting = False
            await navigating

    assert failures == []
    assert 'theirs' not in recorded


async def test_a_launched_browser_queues_no_report(server: _Server, monkeypatch: pytest.MonkeyPatch) -> None:
    origin, _ = _urls(server, 307)
    launched: list[Browser] = []
    launch = BrowserType.launch

    async def recording(self: BrowserType, **kwargs: object) -> Browser:
        launched.append(browser := await launch(self, **kwargs))  # pyright: ignore[reportArgumentType]
        return browser

    monkeypatch.setattr(BrowserType, 'launch', recording)
    # Chromium keeps the Reporting API to secure contexts.
    launch_args = toolset_module._ENFORCED_POLICY_ARGS  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(
        toolset_module,
        '_ENFORCED_POLICY_ARGS',
        (*launch_args, f'--unsafely-treat-insecure-origin-as-secure={origin}'),
    )
    reports: list[object] = []

    def added(event: object) -> None:
        reports.append(event)

    async with _browser(_POLICIES['allowlist'], monkeypatch) as toolset:
        await toolset.navigate(f'{origin}/reporting?body={quote("<img src=/blocked.png>")}')
        (page,) = [page for context in launched[0].contexts for page in context.pages if page.url.startswith(origin)]
        cdp = await page.context.new_cdp_session(page)
        cdp.on('Network.reportingApiReportAdded', added)
        await cdp.send('Network.enable')  # pyright: ignore[reportUnknownMemberType]
        # Enabling replays every report already queued.
        await cdp.send('Network.enableReportingApi', {'enable': True})  # pyright: ignore[reportUnknownMemberType]

    assert reports == []


@pytest.mark.skipif(sys.platform != 'linux', reason='Chromium finds the desktop app launcher on `PATH` only on Linux')
@pytest.mark.parametrize(
    ('script', 'headless'),
    [
        pytest.param("location.href = 'mailto:a@b.test'", False, id='location'),
        pytest.param("location.href = 'mailto:a@b.test'", True, id='headless'),
        pytest.param("open('mailto:a@b.test')", False, id='popup'),
        pytest.param(
            "document.body.append(Object.assign(document.createElement('iframe'), {src: 'mailto:a@b.test'}))",
            False,
            id='frame',
        ),
        pytest.param("location.href = '/forward?status=302&to=mailto:a@b.test'", False, id='redirect'),
        pytest.param(
            """location.href = '/page?body=<meta http-equiv=refresh content="0;url=mailto:a@b.test">'""",
            False,
            id='refresh',
        ),
    ],
)
async def test_a_page_opens_no_desktop_app(
    script: str, headless: bool, server: _Server, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    opened = tmp_path / 'opened'
    # Stands in for every launcher Chromium runs, so nothing opens on the machine running the test.
    for name in ('xdg-email', 'xdg-open', 'xdg-settings', 'xdg-mime'):
        (tmp_path / name).write_text(f'#!/bin/sh\ncase "$1" in mailto:*) echo "$1" >> {opened};; esac\n')
        (tmp_path / name).chmod(0o755)
    monkeypatch.setenv('PATH', f'{tmp_path}{os.pathsep}{os.environ["PATH"]}')
    # A display that draws no windows.
    launch_args = toolset_module._ENFORCED_POLICY_ARGS  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(toolset_module, '_ENFORCED_POLICY_ARGS', (*launch_args, '--ozone-platform=headless'))
    origin, _ = _urls(server, 302)
    async with _browser(_POLICIES['allowlist'], monkeypatch, headless=headless) as toolset:
        await toolset.navigate(origin)
        await toolset.execute_js(f'setTimeout(() => {{ {script} }}); 0')
        # real-wait: Chromium gives no signal that it will not open an app
        await asyncio.sleep(1)
        # The browser is still usable.
        assert 'LOOPBACK-CONTENT' in str(await toolset.navigate(origin))

    assert not opened.exists()


@pytest.mark.parametrize('attached', [False, True], ids=['launched', 'attached'])
async def test_the_first_page_applies_policy_to_each_url(
    attached: bool, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, forward = _urls(server, 307)
    # `no-cors`, so the initial blank page follows the URL on without a CORS header on the way.
    script = f'fetch({json.dumps(forward)}, {{mode: "no-cors"}}).then(() => "sent").catch(() => "failed")'
    policy = _POLICIES['blocklist']
    if attached:
        async with _shared_browser('--host-resolver-rules=MAP *.test 127.0.0.1') as (endpoint, _):
            async with PlaywrightBrowserSession(policy=policy, cdp_url=endpoint) as session:
                await PlaywrightBrowserToolset[None](session=session).execute_js(script)
    else:
        async with _browser(policy, monkeypatch) as toolset:
            await toolset.execute_js(script)

    assert server.requests == ['GET /forward']


class _NoFetch(EgressPolicy):
    def refuse(self, request: EgressRequest) -> str | None:
        return 'no fetch' if request.url.endswith('/refused') and request.resource_type == 'fetch' else None


async def test_a_rule_for_fetch_applies_to_each_url(server: _Server, monkeypatch: pytest.MonkeyPatch) -> None:
    origin, forward = _urls(server, 307)
    async with _browser(_NoFetch(block_private_addresses=False), monkeypatch) as toolset:
        await toolset.navigate(origin)
        await toolset.execute_js(f'fetch({json.dumps(forward)}).then(() => "sent").catch(() => "failed")')

    assert 'GET /forward' in server.requests
    assert 'GET /refused' not in server.requests


@pytest.mark.parametrize('cdp_context', ['new', 'default'])
async def test_a_frame_inside_an_embedded_frame_is_checked(cdp_context: CdpContextMode, server: _Server) -> None:
    inner = "<body><script>fetch('/forward?status=307')</script>"
    add = f"const f = document.createElement('iframe'); f.src = '/inner?body={quote(inner, safe='')}';"
    middle = f'<body><script>{add} document.body.append(f)</script>'
    other = f'http://other.test:{server.port}/middle?body={quote(middle, safe="")}'
    page = f'<iframe src="{other}"></iframe>'
    async with _shared_browser('--site-per-process', '--host-resolver-rules=MAP *.test 127.0.0.1') as (endpoint, _):
        async with PlaywrightBrowserSession(cdp_url=endpoint, cdp_context=cdp_context) as session:
            await PlaywrightBrowserToolset[None](session=session).navigate(
                f'http://origin.test:{server.port}/page?body={quote(page, safe="")}'
            )
            # real-wait: Chromium gives no signal that it will not send a request
            await asyncio.sleep(1.5)

    assert 'GET /forward' in server.requests
    assert 'GET /refused' not in server.requests
