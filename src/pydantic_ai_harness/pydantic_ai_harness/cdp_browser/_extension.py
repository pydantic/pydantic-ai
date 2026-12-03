"""The Pydantic AI Browser Control extension: installing it and its relay, and connecting to the relay.

The extension, in the `extension` directory next to this module, serves the tabs of the browser it is loaded in
over CDP. It can only reach a program that a manifest outside the browser names, so `install` copies the relay
(`_cdp_relay.py`, the extension's native messaging host) and the extension to the state directory, writes a wrapper
that runs the relay with a Python outside any virtual environment, and points each browser's manifest at the
wrapper: a file in its `NativeMessagingHosts` directory on macOS and Linux, a registry key on Windows. No admin
rights are needed.

External-service assumptions (Chrome's extension platform), which the test suite's fake browser cannot show.
Re-check them against a real browser, as `scripts/cdp_browser_extension_smoke.py` does, before changing the
extension or the relay.

- An unpacked extension's id is derived from the `key` in its manifest, so it is the same on every machine.
- A native messaging host is started with a minimal `PATH` and the calling extension's origin as its argument.
  Source: <https://developer.chrome.com/docs/extensions/develop/concepts/native-messaging>.
- `chrome.debugger.sendCommand` takes the `sessionId` of a child target since Chrome 125, and
  `chrome.debugger.onEvent` names the child session an event came from. Source:
  <https://developer.chrome.com/docs/extensions/reference/api/debugger>.
- `Target.setAutoAttach` on a tab's `chrome.debugger` session attaches to the tab's frames and workers, not to tabs
  it opens.
- `chrome.debugger.getTargets` names a tab's page target by the id that is also its main frame's id in `Fetch`
  events, which is how the egress guard tells a top-level navigation from a frame's.
- A tab or popup window a page opens has the opening tab as its `openerTabId`.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from pydantic_ai_harness._typeguards import is_str_keyed_dict
from pydantic_ai_harness.cdp_browser._cdp_relay import state_dir
from pydantic_ai_harness.cdp_browser._client import CONNECT_TIMEOUT_SECONDS, MAX_MESSAGE_SIZE, CDPClient

HOST = 'dev.pydantic.browser_cdp'
"""The native messaging host name, which the extension's `service-worker.js` connects to."""

INSTALL_COMMAND = 'python -m pydantic_ai_harness.cdp_browser install-extension'

EXTENSION_SOURCE = Path(__file__).parent / 'extension'
RELAY_SOURCE = Path(__file__).parent / '_cdp_relay.py'

MAC_BROWSERS = {
    'Chrome': 'Google/Chrome',
    'Chrome Beta': 'Google/Chrome Beta',
    'Chrome Canary': 'Google/Chrome Canary',
    'Chrome for Testing': 'Google/Chrome for Testing',
    'Chromium': 'Chromium',
    'Edge': 'Microsoft Edge',
    'Brave': 'BraveSoftware/Brave-Browser',
    'Arc': 'Arc/User Data',
    'Vivaldi': 'Vivaldi',
}
"""Each browser's user data directory under `~/Library/Application Support`."""

LINUX_BROWSERS = {
    'Chrome': 'google-chrome',
    'Chrome Beta': 'google-chrome-beta',
    'Chrome Dev': 'google-chrome-unstable',
    'Chromium': 'chromium',
    'Edge': 'microsoft-edge',
    'Brave': 'BraveSoftware/Brave-Browser',
    'Vivaldi': 'vivaldi',
}
"""Each browser's user data directory under `~/.config`."""

WINDOWS_BROWSERS = {
    'Chrome': r'Software\Google\Chrome',
    'Chromium': r'Software\Chromium',
    'Edge': r'Software\Microsoft\Edge',
    'Brave': r'Software\BraveSoftware\Brave-Browser',
    'Vivaldi': r'Software\Vivaldi',
}
"""Each browser's registry key under `HKEY_CURRENT_USER`; Windows browsers read these rather than a directory."""


class ExtensionError(RuntimeError):
    """The relay could not be installed, or no running relay could be reached."""


@asynccontextmanager
async def attach_extension() -> AsyncGenerator[CDPClient]:
    """Connect to the relay of a running browser that has the extension loaded, and disconnect on exit.

    A relay whose browser crashed can leave its address file behind, so each is tried, newest first.
    """
    for url in await anyio.to_thread.run_sync(relay_urls):
        try:
            with anyio.fail_after(CONNECT_TIMEOUT_SECONDS):
                ws = await connect(url, max_size=MAX_MESSAGE_SIZE)
        except (OSError, TimeoutError, WebSocketException):
            continue
        async with ws:
            client = CDPClient(ws)
            async with client.run():
                yield client
        return
    raise ExtensionError(
        'The Pydantic AI Browser Control extension is not running. '
        f'Run `{INSTALL_COMMAND}`, load the extension, and keep the browser open.'
    )


def relay_urls() -> list[str]:
    """The websocket endpoints the running relays wrote to the state directory, newest first.

    Each holds the relay's token, so none belongs in a log or an error message.
    """
    relays: list[tuple[float, str]] = []
    for path in (state_dir() / 'hosts').glob('*.json'):
        try:
            relay: object = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not is_str_keyed_dict(relay):
            continue
        port, token, started = relay.get('port'), relay.get('token'), relay.get('started')
        if isinstance(port, int) and isinstance(token, str) and isinstance(started, int | float):
            relays.append((started, f'ws://127.0.0.1:{port}/{token}'))
    return [url for _, url in sorted(relays, reverse=True)]


def install(browser_dirs: Sequence[Path] = (), python: str | None = None) -> tuple[Path, list[str]]:
    """Install the relay and the extension, and register the relay with the browsers.

    `browser_dirs` are browser user data directories to register with, instead of the browsers found: for a
    browser this does not know, or one started with `--user-data-dir`. `python` runs the relay, instead of the
    one `find_python` picks.

    Returns the directory to load the extension from, and the browsers the relay was registered with.
    """
    if sys.platform == 'win32' and browser_dirs:  # pragma: no cover
        raise ExtensionError('--browser-dir is not available on Windows, where browsers read the registry.')
    if python is None:
        python = find_python()
    elif (found := shutil.which(python)) or os.sep in python:
        # The browser starts the wrapper from another directory, with a minimal `PATH`.
        python = str(Path(found or python).absolute())
    directory = state_dir()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    shutil.copy(RELAY_SOURCE, directory / 'cdp_relay.py')
    extension = directory / 'extension'
    shutil.rmtree(extension, ignore_errors=True)
    shutil.copytree(EXTENSION_SOURCE, extension)
    wrapper = write_wrapper(directory, python)
    try:
        checked = subprocess.run([str(wrapper), '--check'], check=False).returncode
    except OSError:
        checked = 1
    if checked != 0:
        raise ExtensionError(f'{python} could not run the relay. Choose a Python 3.11 or later with --python.')

    manifest = {
        'name': HOST,
        'description': 'Pydantic AI Browser Control CDP relay',
        'path': str(wrapper),
        'type': 'stdio',
        'allowed_origins': [f'chrome-extension://{extension_id()}/'],
    }
    manifest_path = directory / f'{HOST}.json'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    if sys.platform == 'win32':  # pragma: no cover
        return extension, register_windows(manifest_path)
    targets = {str(d): d for d in browser_dirs} if browser_dirs else found_browsers()
    for data_dir in targets.values():
        hosts = data_dir / 'NativeMessagingHosts'
        hosts.mkdir(parents=True, exist_ok=True)
        shutil.copy(manifest_path, hosts / manifest_path.name)
    if not targets:
        raise ExtensionError('No Chromium browser found. Pass its user data directory with --browser-dir.')
    return extension, list(targets)


def uninstall(browser_dirs: Sequence[Path] = ()) -> None:
    """Remove what `install` wrote. The extension itself is removed in the browser, at `chrome://extensions`."""
    if sys.platform == 'win32' and not browser_dirs:  # pragma: no cover
        unregister_windows()
    else:
        for data_dir in browser_dirs or found_browsers().values():
            (data_dir / 'NativeMessagingHosts' / f'{HOST}.json').unlink(missing_ok=True)
    directory = state_dir()
    for name in ('cdp_relay.py', 'cdp-relay.sh', 'cdp-relay.bat', f'{HOST}.json'):
        (directory / name).unlink(missing_ok=True)
    shutil.rmtree(directory / 'extension', ignore_errors=True)


def extension_id() -> str:
    """The id browsers give the extension, derived from the public key in its manifest."""
    key = json.loads((EXTENSION_SOURCE / 'manifest.json').read_text())['key']
    digest = hashlib.sha256(base64.b64decode(key)).hexdigest()[:32]
    return ''.join(chr(ord('a') + int(c, 16)) for c in digest)


def found_browsers() -> dict[str, Path]:
    """The user data directories of the browsers installed, on macOS and Linux."""
    if sys.platform == 'darwin':
        root, browsers = Path.home() / 'Library/Application Support', MAC_BROWSERS
    else:
        root, browsers = Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config'), LINUX_BROWSERS
    return {name: root / path for name, path in browsers.items() if (root / path).is_dir()}


def find_python() -> str:
    """A Python for the relay, outside any virtual environment, which could be deleted.

    With uv installed, the newest it finds that has a GIL, as a free-threaded build uses more memory; otherwise
    the interpreter behind the one running this.
    """
    if uv := os.environ.get('UV') or shutil.which('uv'):
        command = [uv, 'python', 'find', '--no-project', '>=3.11+gil']
        found = subprocess.run(command, check=False, capture_output=True, text=True)
        if found.returncode == 0:
            return found.stdout.strip()
    return sys._base_executable  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]


def write_wrapper(directory: Path, python: str) -> Path:
    """Write the script browsers start: it runs the relay with `python`, by absolute path."""
    relay = directory / 'cdp_relay.py'
    # -S skips site-packages, which the relay does not use.
    if sys.platform == 'win32':  # pragma: no cover
        wrapper = directory / 'cdp-relay.bat'
        wrapper.write_text(f'@echo off\r\n"{python}" -S "{relay}" %*\r\n')
    else:
        wrapper = directory / 'cdp-relay.sh'
        command = f'exec {shlex.quote(python)} -S {shlex.quote(str(relay))} "$@"'
        wrapper.write_text(f'#!/bin/sh\n# written by `{INSTALL_COMMAND}`\n{command}\n')
        wrapper.chmod(0o755)
    return wrapper


def register_windows(manifest_path: Path) -> list[str]:  # pragma: no cover
    """Point each browser's registry key at the manifest."""
    assert sys.platform == 'win32'
    import winreg

    for key in WINDOWS_BROWSERS.values():
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, rf'{key}\NativeMessagingHosts\{HOST}') as k:
            winreg.SetValue(k, '', winreg.REG_SZ, str(manifest_path))
    return list(WINDOWS_BROWSERS)


def unregister_windows() -> None:  # pragma: no cover
    """Delete the registry keys `register_windows` wrote."""
    assert sys.platform == 'win32'
    import winreg

    for key in WINDOWS_BROWSERS.values():
        try:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, rf'{key}\NativeMessagingHosts\{HOST}')
        except FileNotFoundError:
            pass
