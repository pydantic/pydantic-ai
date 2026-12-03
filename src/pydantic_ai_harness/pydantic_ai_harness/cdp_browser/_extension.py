"""The Pydantic AI Browser Control extension: installing its relay, and connecting to the relay.

The extension, in `browser-extension/` at the root of the repository and installed from the Chrome Web Store,
serves the tabs of the browser it is loaded in over CDP. It can only reach a program that a manifest outside the
browser names, so `install` copies the relay (`_cdp_relay.py`, the extension's native messaging host) to the state
directory, writes a wrapper that runs the relay with a Python outside any virtual environment, and points each browser's manifest at the
wrapper: a file in its `NativeMessagingHosts` directory on macOS and Linux, a registry key on Windows. No admin
rights are needed.

External-service assumptions (Chrome's extension platform), which the test suite's fake browser cannot show.
Re-check them against a real browser, as `scripts/cdp_browser_extension_smoke.py` does, before changing the
extension or the relay.

- An extension's id is derived from the `key` in its manifest, so it is the same loaded unpacked as installed
  from the store. `EXTENSION_ID` is that id.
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

EXTENSION_ID = 'jmdancchibndblndoaimmgfdgodpjood'
"""The id browsers give the extension, derived from the public key in its manifest."""

INSTALL_COMMAND = 'python -m pydantic_ai_harness.cdp_browser install-relay'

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
        f'Install it in the browser, run `{INSTALL_COMMAND}`, and keep the browser open.'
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


def install(browser_dirs: Sequence[Path] = (), python: str | None = None) -> list[str]:
    """Install the relay, and register it with the browsers.

    `browser_dirs` are browser user data directories to register with, instead of the browsers found: for a
    browser this does not know, or one started with `--user-data-dir`. `python` runs the relay, instead of the
    one `find_python` picks.

    Returns what it wrote: the relay's files, then each browser's manifest, or its registry key on Windows.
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
    relay = directory / 'cdp_relay.py'
    shutil.copy(RELAY_SOURCE, relay)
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
        'allowed_origins': [f'chrome-extension://{EXTENSION_ID}/'],
    }
    manifest_path = directory / f'{HOST}.json'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    written = [str(relay), str(wrapper), str(manifest_path)]
    if sys.platform == 'win32':  # pragma: no cover
        return written + register_windows(manifest_path)
    data_dirs = list(browser_dirs or found_browsers().values())
    if not data_dirs:
        raise ExtensionError('No Chromium browser found. Pass its user data directory with --browser-dir.')
    for data_dir in data_dirs:
        hosts = data_dir / 'NativeMessagingHosts'
        hosts.mkdir(parents=True, exist_ok=True)
        shutil.copy(manifest_path, hosts / manifest_path.name)
        written.append(str(hosts / manifest_path.name))
    return written


def uninstall(browser_dirs: Sequence[Path] = ()) -> list[str]:
    """Remove what `install` wrote, and return what was there to remove."""
    removed: list[str] = []
    paths = [state_dir() / name for name in ('cdp_relay.py', 'cdp-relay.sh', 'cdp-relay.bat', f'{HOST}.json')]
    if sys.platform == 'win32' and not browser_dirs:  # pragma: no cover
        removed += unregister_windows()
    else:
        data_dirs = browser_dirs or found_browsers().values()
        paths += [data_dir / 'NativeMessagingHosts' / f'{HOST}.json' for data_dir in data_dirs]
    for path in paths:
        if path.exists():
            path.unlink()
            removed.append(str(path))
    return removed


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

    keys = [rf'{key}\NativeMessagingHosts\{HOST}' for key in WINDOWS_BROWSERS.values()]
    for key in keys:
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, key) as k:
            winreg.SetValue(k, '', winreg.REG_SZ, str(manifest_path))
    return [rf'HKEY_CURRENT_USER\{key}' for key in keys]


def unregister_windows() -> list[str]:  # pragma: no cover
    """Delete the registry keys `register_windows` wrote, and return the ones that were there."""
    assert sys.platform == 'win32'
    import winreg

    removed: list[str] = []
    for browser in WINDOWS_BROWSERS.values():
        key = rf'{browser}\NativeMessagingHosts\{HOST}'
        try:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, key)
        except FileNotFoundError:
            continue
        removed.append(rf'HKEY_CURRENT_USER\{key}')
    return removed
