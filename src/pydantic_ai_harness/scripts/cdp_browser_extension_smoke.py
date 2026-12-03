"""Hand-run smoke test for `CDPBrowser(extension=True)`: the extension, its relay and the installer.

Not collected by pytest and not wired into CI: it launches a real browser. Branded Chrome ignores
`--load-extension` (since Chrome 137), so it needs Chrome for Testing:

    npx @puppeteer/browsers install chrome@stable --path /tmp/cft
    CHROME_FOR_TESTING='/tmp/cft/chrome/.../Google Chrome for Testing' \
        uv run python src/pydantic_ai_harness/scripts/cdp_browser_extension_smoke.py

It installs the relay into a temporary state directory and a throwaway profile, so nothing is registered with the
browsers on the machine, loads the extension from `browser-extension/` in the checkout, and checks through scripted agent runs:

- the installer's wrapper starts the relay, and the extension connects to it,
- a navigation and a `Runtime.evaluate` on a real page, and a screenshot,
- the request guard in targets of their own: a cross-site iframe and a dedicated worker fail to reach a host the
  policy refuses, and reach it when nothing refuses it,
- a tab or popup window the page opens is under the guard once the extension has attached to it,
- a page script cannot navigate the tab to a host outside `allowed_domains`,
- a tab the page opens is closed when the run ends,
- what the guard does not reach through the extension is printed rather than asserted: a shared worker, and the
  first request of a tab the page opens, which the extension attaches to only once it exists,
- the run's tab is closed at the end.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import tempfile
from pathlib import Path

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.cdp_browser import CDPBrowser, EgressPolicy
from pydantic_ai_harness.cdp_browser.__main__ import main as cli

_SECRET = 'cdp-extension-smoke-secret'
Call = tuple[str, dict[str, object]]
Route = tuple[str, bytes]


def _evaluate(expression: str) -> Call:
    # `userGesture` lets `window.open` past the popup blocker.
    params = {'expression': expression, 'returnByValue': True, 'awaitPromise': True, 'userGesture': True}
    return ('browser_cdp', {'method': 'Runtime.evaluate', 'params': params})


def _navigate(url: str) -> Call:
    return ('browser_cdp', {'method': 'Page.navigate', 'params': {'url': url}, 'wait_for_event': 'Page.loadEventFired'})


async def _run_tools(browser: CDPBrowser[object], calls: list[Call]) -> list[str]:
    """Drive a fixed sequence of tool calls through one agent run, and return each result or retry prompt as text."""
    results: list[str] = []
    index = 0

    async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal index
        for part in messages[-1].parts:
            if isinstance(part, ToolReturnPart):
                results.append(f'RETRY: {part.content}' if part.outcome == 'retried' else str(part.content))
        if index < len(calls):
            name, args = calls[index]
            index += 1
            return ModelResponse(parts=[ToolCallPart(tool_name=name, args=args)])
        return ModelResponse(parts=[TextPart('done')])

    await Agent(FunctionModel(model), capabilities=[browser]).run('smoke')
    return results


async def _serve(routes: dict[str, Route]) -> tuple[asyncio.Server, int, list[str]]:
    """Serve `routes` over HTTP on loopback, and return the server, its port and the paths requested."""
    hits: list[str] = []

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        request_line = (await reader.readline()).decode()
        while (await reader.readline()) not in (b'\r\n', b''):
            pass
        if ' ' in request_line:
            path = request_line.split(' ')[1]
            hits.append(path)
            content_type, body = routes.get(path, ('text/plain', b'not found'))
            writer.write(
                f'HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nAccess-Control-Allow-Origin: *\r\n'
                f'Content-Length: {len(body)}\r\nConnection: close\r\n\r\n'.encode()
                + body
            )
            await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, '127.0.0.1', 0)
    return server, server.sockets[0].getsockname()[1], hits


def _targets_page(secret_url: str, child_url: str) -> bytes:
    fetch = f"fetch('{secret_url}').then(r => r.text(), e => 'refused: ' + e.message)"
    worker = f'{fetch}.then(t => postMessage(t));'
    shared = f'onconnect = c => {fetch}.then(t => c.ports[0].postMessage(t));'
    return f"""<title>targets</title>
<script>
window.results = {{}};
addEventListener('message', e => {{ if (e.data && e.data.from) window.results[e.data.from] = e.data.text; }});
const w = new Worker(URL.createObjectURL(new Blob([{worker!r}], {{type: 'text/javascript'}})));
w.onmessage = e => {{ window.results.worker = e.data; }};
const s = new SharedWorker(URL.createObjectURL(new Blob([{shared!r}], {{type: 'text/javascript'}})));
s.port.onmessage = e => {{ window.results.shared = e.data; }};
</script>
<iframe src="{child_url}"></iframe>""".encode()


def _child_page(secret_url: str) -> bytes:
    return f"""<script>
fetch('{secret_url}').then(r => r.text(), e => 'refused: ' + e.message)
  .then(t => parent.postMessage({{from: 'iframe', text: t}}, '*'));
</script>""".encode()


async def _check(state: Path) -> None:
    secret_server, secret_port, secret_hits = await _serve({'/': ('text/html', _SECRET.encode())})
    # Chrome resolves every `.localhost` name to loopback itself, which gives three sites on one address.
    secret_url = f'http://secret.localhost:{secret_port}/'
    child_server, child_port, child_hits = await _serve(
        {'/child': ('text/html', _child_page(secret_url)), '/beat': ('text/plain', b'beat')}
    )
    page_html = _targets_page(secret_url, f'http://child.localhost:{child_port}/child')
    late = f"<script>setTimeout(() => fetch('{secret_url}').catch(() => 0), 700)</script>".encode()
    beat_url = f'http://child.localhost:{child_port}/beat'
    beating = f"<script>setInterval(() => fetch('{beat_url}').catch(() => 0), 200)</script>".encode()
    page_server, page_port, _ = await _serve(
        {
            '/': ('text/html', page_html),
            '/late': ('text/html', late),
            '/beating': ('text/html', beating),
            '/plain': ('text/html', b'<title>plain</title>'),
        }
    )
    page_url = f'http://127.0.0.1:{page_port}/'
    plain_url = f'{page_url}plain'
    wait = 'new Promise(r => setTimeout(r, 2000)).then(() => JSON.stringify(window.results))'
    popup = f"window.open('{secret_url}'); new Promise(r => setTimeout(r, 1500)).then(() => 'opened')"
    screenshot: Call = ('browser_cdp', {'method': 'Page.captureScreenshot'})
    try:
        policy = EgressPolicy(blocked_domains=['secret.localhost'], block_private_addresses=False)
        results = await _run_tools(
            CDPBrowser[object](extension=True, policy=policy), [_navigate(page_url), _evaluate(wait), screenshot]
        )
        observed = results[1]
        assert child_hits, 'the iframe never loaded, so it proves nothing'
        assert '"iframe":"refused: Failed to fetch"' in observed, observed
        assert '"worker":"refused: Failed to fetch"' in observed, observed
        assert 'Screenshot attached' in results[2], results[2]
        print('navigation, evaluate and screenshot ok; cross-site iframe and dedicated worker blocked ok')
        print(f'shared worker (not asserted): {"blocked" if not secret_hits else "REACHED the refused host"}')

        secret_hits.clear()
        await _run_tools(CDPBrowser[object](extension=True, policy=policy), [_navigate(plain_url), _evaluate(popup)])
        print(f'first request of a tab the page opens (not asserted): {"blocked" if not secret_hits else "REACHED"}')

        secret_hits.clear()
        opened = "window.open('/late'); new Promise(r => setTimeout(r, 2500)).then(() => 'opened')"
        await _run_tools(CDPBrowser[object](extension=True, policy=policy), [_navigate(plain_url), _evaluate(opened)])
        assert not secret_hits, 'a tab the page opened reached the refused host after the extension attached to it'
        print('later requests of a tab the page opens blocked ok')

        secret_hits.clear()
        allowlist = EgressPolicy(allowed_domains=['page.localhost'], block_private_addresses=False)
        leave = f"location.href = '{secret_url}'; new Promise(r => setTimeout(r, 1500)).then(() => 'left')"
        allowed_url = f'http://page.localhost:{page_port}/plain'
        await _run_tools(
            CDPBrowser[object](extension=True, policy=allowlist), [_navigate(allowed_url), _evaluate(leave)]
        )
        assert not secret_hits, 'a script navigated the tab to a host outside the allowlist'
        print('top-level navigation by a page script to a host outside the allowlist blocked ok')

        secret_hits.clear()
        window = "window.open('/late', '', 'popup,width=300,height=300'); new Promise(r => setTimeout(r, 2500)).then(() => 1)"
        await _run_tools(CDPBrowser[object](extension=True, policy=policy), [_navigate(plain_url), _evaluate(window)])
        assert not secret_hits, 'a popup window the page opened reached the refused host after it was attached'
        print('later requests of a popup window the page opens blocked ok')

        opens = "window.open('/beating'); new Promise(r => setTimeout(r, 1500)).then(() => 'opened')"
        child_hits.clear()
        await _run_tools(
            CDPBrowser[object](extension=True, block_private_addresses=False), [_navigate(plain_url), _evaluate(opens)]
        )
        assert '/beat' in child_hits, 'the tab the page opened never made a request, so it proves nothing'
        await asyncio.sleep(0.5)
        child_hits.clear()
        await asyncio.sleep(1)
        assert not child_hits, 'a tab the page opened was left open, and making requests, after the run ended'
        print('a tab the page opens is closed when the run ends ok')

        open_results = await _run_tools(
            CDPBrowser[object](extension=True, block_private_addresses=False), [_navigate(page_url), _evaluate(wait)]
        )
        assert open_results[-1].count(_SECRET) == 3, f'control failed: {open_results}'
        print('control: the same iframe and workers reach the server when nothing refuses it')
    finally:
        # Not `wait_closed()`: it waits for connections the browser opened ahead of need and still holds.
        for server in (secret_server, child_server, page_server):
            server.close()
    print((state / 'browser-agent' / 'cdp-relay.log').read_text())


async def main() -> None:
    """Install into a temporary directory, start the browser with the extension, and run the checks."""
    chrome = os.environ['CHROME_FOR_TESTING']
    with tempfile.TemporaryDirectory(prefix='cdp-extension-smoke-') as tmp:
        state, profile = Path(tmp) / 'state', Path(tmp) / 'profile'
        os.environ['XDG_STATE_HOME'] = str(state)
        assert cli(['install-relay', '--browser-dir', str(profile)]) == 0
        extension = Path(__file__).parents[3] / 'browser-extension'
        args = [
            chrome,
            '--headless=new',
            # Without this, Chrome on macOS asks for the login keychain password.
            '--use-mock-keychain',
            f'--user-data-dir={profile}',
            f'--load-extension={extension}',
            'about:blank',
        ]
        browser = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            hosts = state / 'browser-agent' / 'hosts'
            for _ in range(100):
                if hosts.is_dir() and any(hosts.glob('*.json')):
                    break
                await asyncio.sleep(0.1)
            else:
                raise AssertionError('the extension never connected to the relay')
            print('relay installed, started by the browser, and the extension connected ok')
            await _check(state)
        finally:
            browser.terminate()
            browser.wait()
        assert cli(['uninstall-relay', '--browser-dir', str(profile)]) == 0
        assert not (profile / 'NativeMessagingHosts' / 'dev.pydantic.browser_cdp.json').exists()
    print('all extension smoke checks passed')


if __name__ == '__main__':
    asyncio.run(main())
