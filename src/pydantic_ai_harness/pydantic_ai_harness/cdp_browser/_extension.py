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

import asyncio
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

import anyio
from websockets.asyncio.client import ClientConnection, connect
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
    'chrome': 'Google/Chrome',
    'chrome-beta': 'Google/Chrome Beta',
    'chrome-canary': 'Google/Chrome Canary',
    'chrome-for-testing': 'Google/Chrome for Testing',
    'chromium': 'Chromium',
    'edge': 'Microsoft Edge',
    'brave': 'BraveSoftware/Brave-Browser',
    'arc': 'Arc/User Data',
    'vivaldi': 'Vivaldi',
}
"""Each browser's user data directory under `~/Library/Application Support`."""

LINUX_BROWSERS = {
    'chrome': 'google-chrome',
    'chrome-beta': 'google-chrome-beta',
    'chrome-dev': 'google-chrome-unstable',
    'chromium': 'chromium',
    'edge': 'microsoft-edge',
    'brave': 'BraveSoftware/Brave-Browser',
    'vivaldi': 'vivaldi',
}
"""Each browser's user data directory under `~/.config`."""

WINDOWS_BROWSERS = {
    'chrome': r'Software\Google\Chrome',
    'chromium': r'Software\Chromium',
    'edge': r'Software\Microsoft\Edge',
    'brave': r'Software\BraveSoftware\Brave-Browser',
    'vivaldi': r'Software\Vivaldi',
}
"""Each browser's registry key under `HKEY_CURRENT_USER`; Windows browsers read these rather than a directory."""

BROWSER_NAMES = sorted({*MAC_BROWSERS, *LINUX_BROWSERS, *WINDOWS_BROWSERS})
"""The names `--browser` takes; each platform knows some of them."""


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
                ws = await connect_directly(url)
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


async def connect_directly(url: str) -> ClientConnection:
    """Connect to a relay over a socket opened here, so no proxy is used.

    `websockets` 15 and later send a connection through a proxy the environment or the system configures, and the
    relay's address holds its token. Given a socket, every supported version uses it as it is.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setblocking(False)
    try:
        await asyncio.get_running_loop().sock_connect(sock, ('127.0.0.1', urlsplit(url).port))
        return await connect(url, sock=sock, max_size=MAX_MESSAGE_SIZE)
    except BaseException:
        sock.close()
        raise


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


def install(browser_dirs: Sequence[Path] = (), python: str | None = None, browsers: Sequence[str] = ()) -> list[str]:
    """Install the relay, and register it with the browsers.

    Without `browsers` or `browser_dirs` the relay is registered with every browser found. `browsers` names the
    ones to register with instead, from `BROWSER_NAMES`. `browser_dirs` are browser user data directories to
    register with: for a browser this does not know, or one started with `--user-data-dir`. `python` runs the
    relay, instead of the one `find_python` picks.

    Returns what it wrote: the relay's files, then each browser's manifest, or its registry key on Windows.
    """
    if sys.platform == 'win32' and browser_dirs:  # pragma: no cover
        raise ExtensionError('--browser-dir is not available on Windows, where browsers read the registry.')
    # On Windows browsers are found in the registry, by `register_windows`.
    data_dirs = [] if sys.platform == 'win32' else data_directories(browsers, browser_dirs)
    if python is None:
        python = find_python()
    elif (found := shutil.which(python)) or os.sep in python:
        # The browser starts the wrapper from another directory, with a minimal `PATH`.
        python = str(Path(found or python).absolute())
    directory = state_dir()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    relay = directory / 'cdp_relay.py'
    shutil.copy(RELAY_SOURCE, relay)
    # Checked under another name first, so a Python that cannot run the relay does not replace a wrapper that works.
    staged = write_wrapper(directory, python)
    wrapper = staged.with_name(staged.name.replace('.new', ''))
    try:
        checked = subprocess.run([str(staged), '--check'], check=False).returncode
    except OSError:
        checked = 1
    if checked != 0:
        staged.unlink()
        raise ExtensionError(f'{python} could not run the relay. Choose a Python 3.11 or later with --python.')
    staged.replace(wrapper)

    manifest = {
        'name': HOST,
        'description': 'Pydantic AI Browser Control CDP relay',
        'path': str(wrapper),
        'type': 'stdio',
        'allowed_origins': [f'chrome-extension://{EXTENSION_ID}/'],
    }
    content = json.dumps(manifest, indent=2) + '\n'
    written = [str(relay), str(wrapper)]
    if sys.platform == 'win32':  # pragma: no cover
        # The registry names a file, so on Windows the manifest is in the state directory.
        manifest_path = directory / f'{HOST}.json'
        manifest_path.write_text(content)
        return [*written, str(manifest_path), *register_windows(manifest_path, browsers)]
    for data_dir in data_dirs:
        hosts = data_dir / 'NativeMessagingHosts'
        hosts.mkdir(parents=True, exist_ok=True)
        (hosts / f'{HOST}.json').write_text(content)
        written.append(str(hosts / f'{HOST}.json'))
    return written


def uninstall(browser_dirs: Sequence[Path] = (), browsers: Sequence[str] = ()) -> list[str]:
    """Remove what `install` wrote, and return what was there to remove.

    With `browsers` or `browser_dirs`, only those browsers' registrations are removed, and the relay is kept for
    the others.
    """
    removed: list[str] = []
    paths: list[Path] = []
    if not browsers and not browser_dirs:
        paths += [state_dir() / name for name in ('cdp_relay.py', 'cdp-relay.sh', 'cdp-relay.bat', f'{HOST}.json')]
    if sys.platform == 'win32':  # pragma: no cover
        removed += unregister_windows(browsers)
    else:
        data_dirs = data_directories(browsers, browser_dirs, found_only=False)
        paths += [data_dir / 'NativeMessagingHosts' / f'{HOST}.json' for data_dir in data_dirs]
    for path in paths:
        if path.exists():
            path.unlink()
            removed.append(str(path))
    return removed


def data_directories(browsers: Sequence[str], browser_dirs: Sequence[Path], found_only: bool = True) -> list[Path]:
    """The browser user data directories to register with, on macOS and Linux.

    The ones named by `browsers` and `browser_dirs`, or without either, those of the browsers installed. With
    `found_only`, none at all is an error.
    """
    known = known_browsers()
    if unknown := [name for name in browsers if name not in known]:
        raise ExtensionError(f'{", ".join(unknown)} is not known on this platform. Known: {", ".join(known)}.')
    if browsers or browser_dirs:
        return [*(known[name] for name in browsers), *browser_dirs]
    found = [path for path in known.values() if path.is_dir()]
    if found_only and not found:
        raise ExtensionError('No Chromium browser found. Name one with --browser, or its directory with --browser-dir.')
    return found


def known_browsers() -> dict[str, Path]:
    """Each browser's user data directory on this platform, by its `--browser` name. Empty on Windows."""
    if sys.platform == 'darwin':
        root, browsers = Path.home() / 'Library/Application Support', MAC_BROWSERS
    elif sys.platform == 'win32':  # pragma: no cover
        return {}
    else:
        root, browsers = Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config'), LINUX_BROWSERS
    return {name: root / path for name, path in browsers.items()}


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
    """Write the script browsers start, as `cdp-relay.new.*`: it runs the relay with `python`, by absolute path."""
    relay = directory / 'cdp_relay.py'
    # -S skips site-packages, which the relay does not use.
    if sys.platform == 'win32':  # pragma: no cover
        wrapper = directory / 'cdp-relay.new.bat'
        wrapper.write_text(f'@echo off\r\n"{python}" -S "{relay}" %*\r\n')
    else:
        wrapper = directory / 'cdp-relay.new.sh'
        command = f'exec {shlex.quote(python)} -S {shlex.quote(str(relay))} "$@"'
        wrapper.write_text(f'#!/bin/sh\n# written by `{INSTALL_COMMAND}`\n{command}\n')
        wrapper.chmod(0o755)
    return wrapper


def windows_keys(browsers: Sequence[str]) -> list[str]:  # pragma: no cover
    """The registry keys of the browsers named, or of every browser."""
    if unknown := [name for name in browsers if name not in WINDOWS_BROWSERS]:
        raise ExtensionError(f'{", ".join(unknown)} is not known on Windows. Known: {", ".join(WINDOWS_BROWSERS)}.')
    return [rf'{WINDOWS_BROWSERS[name]}\NativeMessagingHosts\{HOST}' for name in browsers or WINDOWS_BROWSERS]


def register_windows(manifest_path: Path, browsers: Sequence[str]) -> list[str]:  # pragma: no cover
    """Point each browser's registry key at the manifest."""
    assert sys.platform == 'win32'
    import winreg

    keys = windows_keys(browsers)
    for key in keys:
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, key) as k:
            winreg.SetValue(k, '', winreg.REG_SZ, str(manifest_path))
    return [rf'HKEY_CURRENT_USER\{key}' for key in keys]


def unregister_windows(browsers: Sequence[str]) -> list[str]:  # pragma: no cover
    """Delete the registry keys `register_windows` wrote, and return the ones that were there."""
    assert sys.platform == 'win32'
    import winreg

    removed: list[str] = []
    for key in windows_keys(browsers):
        try:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, key)
        except FileNotFoundError:
            continue
        removed.append(rf'HKEY_CURRENT_USER\{key}')
    return removed
