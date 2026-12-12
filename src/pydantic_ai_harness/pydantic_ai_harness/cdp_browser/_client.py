"""A minimal Chrome DevTools Protocol client, and a Chrome launcher, used by `CDPBrowser`.

External-service assumptions (Chrome or Chromium, and the DevTools Protocol). The test suite drives an in-process
fake of the protocol, so these are what it cannot show. Re-check them against a real browser with
`scripts/cdp_browser_smoke.py` before changing launch, interception, dialog or teardown handling.

- `--remote-debugging-port=0` makes Chrome pick a free port and write it, with the browser target's path, as the
  first two lines of `DevToolsActivePort` in the profile directory, which stays while that Chrome runs. A second
  Chrome started on the same profile hands its arguments to the first and exits with code 21.
- Chrome reads the settings in `Default/Preferences` of a profile directory at startup. `chrome-headless-shell`
  does not.
- `Target.setAutoAttach` with `flatten: true` on the browser connection attaches to every top-level target (tabs,
  popups, service and shared workers), and on a page or worker session to its children (out-of-process iframes,
  dedicated workers). `waitForDebuggerOnStart` holds each new target until `Runtime.runIfWaitingForDebugger`.
  Source: <https://chromedevtools.github.io/devtools-protocol/tot/Target/#method-setAutoAttach>.
- `Fetch.enable` on a target pauses each request the target makes in a `Fetch.requestPaused` event until
  `Fetch.continueRequest` or `Fetch.failRequest` answers it. Source:
  <https://chromedevtools.github.io/devtools-protocol/tot/Fetch/>.
- A shared worker target has a `Fetch` domain, and its requests are paused on its own session.
- A dedicated worker target has no `Fetch` domain (`Fetch.enable` answers "'Fetch.enable' wasn't found"); its
  requests are paused on the session of the page that started it.
- A page target's main frame id is its target id.
- Chrome's child processes (renderer, GPU, utility) join its process group, and can still be writing to the profile
  after the browser process exits.

A kept profile (`user_data_dir`) relies on more, checked on Chrome for Testing 159:

- On Linux and macOS, a running Chrome keeps `SingletonLock` in its profile directory, a link to `<hostname>-<pid>`.
- On Windows, a running Chrome holds `lockfile` in its profile directory open without delete sharing.
- `SystemInfo.getProcessInfo` lists one `type: 'browser'` entry, whose `id` is the browser process's PID.
- A sub-profile's `Preferences`, and on macOS and Windows its `Secure Preferences`, hold the `SITE_STATE` keys:
  site permissions in `profile.content_settings.exceptions`, their defaults in
  `profile.default_content_setting_values`, external-app approvals in
  `protocol_handler.allowed_origin_protocol_pairs`, and startup pages in `session`. Source:
  <https://chromium.googlesource.com/chromium/src/+/main/chrome/common/pref_names.h>.
- The `STARTUP_STATE` names are the sub-profile's stores for service workers (with their Background Fetch jobs),
  the download service, Reporting and NEL and device-bound sessions (both also under `Network/`), and the network
  action predictor.
- `Network.setBypassServiceWorker` takes effect only while the target's `Network` domain is enabled, and
  `Network.disable` lifts it; with it, a navigation a stored service worker would preload is paused by `Fetch`.
- `--disable-extensions` keeps an installed extension's proxy setting from replacing `--proxy-server`.
- `--disable-quic` keeps Chrome from opening an HTTP/3 connection to an `Alt-Svc` host saved in
  `Network Persistent State`.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import os
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

import anyio
from anyio.abc import Process

from pydantic_ai_harness._typeguards import is_object_list, is_str_keyed_dict

try:
    from websockets.asyncio.client import ClientConnection, connect
    from websockets.exceptions import ConnectionClosed, InvalidHandshake
except ImportError as _import_error:
    raise ImportError(
        'websockets is required for CDPBrowser. Install it with: pip install "pydantic-ai-harness[cdp-browser]"'
    ) from _import_error

MAX_MESSAGE_SIZE = 64 * 1024 * 1024
"""Largest CDP message accepted, in bytes; a full-page screenshot arrives base64-encoded in one message."""

STARTUP_TIMEOUT_SECONDS = 15.0
"""How long Chrome gets to open its DevTools port."""

SHUTDOWN_GRACE_SECONDS = 5.0
"""How long Chrome gets to exit after `Browser.close`, before its process group is killed."""

PEER_WAIT_SECONDS = 30.0
"""How long a launching run waits for the runs attached to its Chrome, which may be waiting on it, before closing it."""

PROFILE_REMOVAL_ATTEMPTS = 20
"""How many times the profile directory removal is tried while Chrome's last child processes exit."""

DEVTOOLS_PORT = re.compile(r'[0-9]{1,5}')
DEVTOOLS_PATH = re.compile(r'/devtools/browser/[0-9A-Za-z-]+')
"""The two lines Chrome writes to `DevToolsActivePort`; anything else is not trusted as a DevTools address."""

PROCESS_NOTIFIED = 21
"""Chrome's exit code when it hands its launch to a Chrome already running on the profile."""

PROFILE_IN_USE = (
    'A Chrome window is already open on this profile, such as one a run left open with keep_open: close that window '
    'and try again.'
)

OWNER_FILE = 'pydantic-ai-cdp-browser.json'
"""Written to a kept profile at launch: the Chrome's DevTools address, and who launched it with which settings."""

SITE_STATE = (
    ('profile', 'content_settings', 'exceptions'),
    ('profile', 'default_content_setting_values'),
    ('protocol_handler', 'allowed_origin_protocol_pairs'),
    ('session',),
)
"""Preferences reset at each launch on a kept profile: site permissions and their defaults, remembered approvals to open
desktop apps, and the pages to open at startup."""

STARTUP_STATE = (
    'Service Worker',
    'Download Service',
    'Reporting and NEL',
    'Network/Reporting and NEL',
    'Network Action Predictor',
    'Conversions',
    'Device Bound Sessions',
    'Network/Device Bound Sessions',
)
"""Sub-profile files removed at each launch on a kept profile, since Chrome would send their requests outside the egress
guard: stored service workers and their Background Fetch jobs, pending downloads, reports and attribution reports,
learned preconnects, and device-bound session refreshes. A best-effort reset of the stores known to send requests, not a
complete list."""

PROFILE_LOCKS: dict[Path, anyio.Condition] = {}
"""One lock per kept profile, held while a run finds, launches or closes its Chrome."""


@dataclass
class ProfileLaunch:
    """A Chrome this process launched on a kept profile, how many runs are attached to it, and whether it is closing."""

    peers: int = 0
    closing: bool = False


PROFILE_LAUNCHES: dict[Path, ProfileLaunch] = {}
"""The Chrome this process launched on each kept profile and has not closed."""

CLOSED_ERRORS = (ConnectionError, ConnectionClosed)
"""What a command raises when the DevTools connection is gone."""

EventHandler = Callable[[str | None, dict[str, object]], Awaitable[None]]
"""Called with an event's session id (`None` for the browser connection) and its params."""


class CDPError(RuntimeError):
    """Chrome answered a command with a protocol error, such as an unknown method or invalid params."""


@asynccontextmanager
async def launch_chrome(
    *,
    extra_args: Sequence[str] = (),
    preferences: Mapping[str, object],
    headless: bool = True,
    chrome_path: str | None = None,
    sandbox: bool = True,
    user_data_dir: Path | None = None,
    reopen_at: Callable[[], str | None] = lambda: None,
) -> AsyncGenerator[CDPClient]:
    """Start Chrome and yield a `CDPClient` connected to it.

    Without `user_data_dir`, Chrome gets a throwaway profile that is removed on exit. With one, Chrome uses and keeps
    that directory, so cookies, logins and storage carry over to the next launch; a `DevToolsActivePort` left there by
    a Chrome that did not exit cleanly is removed first, so the port read is this launch's, and its `SITE_STATE` and
    `STARTUP_STATE` are reset.

    Downloads are denied, since they would write to the host filesystem. If the DevTools connection is lost, Chrome is
    killed at once, since its requests would no longer pass the egress guard. On exit Chrome is asked to close, then its
    whole process group is killed, and only then is a throwaway profile removed: removing it while a child process is
    still writing fails with "Directory not empty". When `reopen_at()` returns a URL on exit, a plain Chrome window,
    with no DevTools port and so out of any run's reach, then opens it on the kept profile, for a person to use.
    """
    # The search stats candidate paths, so it runs off the event loop.
    executable = chrome_path or await anyio.to_thread.run_sync(find_chrome)
    if user_data_dir is None:
        profile = Path(await anyio.to_thread.run_sync(partial(tempfile.mkdtemp, prefix='pydantic-ai-chrome-')))
    else:
        profile = user_data_dir
        await anyio.to_thread.run_sync(check_unlocked, profile)
        with suppress(FileNotFoundError):
            await anyio.Path(profile / 'DevToolsActivePort').unlink()
        await anyio.to_thread.run_sync(reset_site_state, profile)
    sandbox_args = [] if sandbox else ['--no-sandbox']
    profile_args = [f'--user-data-dir={profile}', '--no-first-run', '--no-default-browser-check']
    try:
        await anyio.to_thread.run_sync(apply_preferences, profile, preferences)
        headless_args = ['--headless=new'] if headless else []
        process = await start_process(
            [
                executable,
                *sandbox_args,
                *headless_args,
                *profile_args,
                '--remote-debugging-port=0',
                *extra_args,
                'about:blank',
            ]
        )
        watchdog: asyncio.Task[None] | None = None
        try:
            ws_url = await read_devtools_url(profile, process)
            async with connect_devtools(ws_url) as ws:
                client = CDPClient(ws)
                async with client.run():
                    if user_data_dir is not None:
                        # Before the `try`, so a refused port is never sent `Browser.close`: it is another Chrome's.
                        await check_own_browser(client, process)
                    watchdog = asyncio.create_task(kill_when_lost(client, process), name='cdp-watchdog')
                    try:
                        await client.send('Browser.setDownloadBehavior', {'behavior': 'deny'})
                        yield client
                    finally:
                        watchdog.cancel()
                        with anyio.CancelScope(shield=True):
                            await asyncio.gather(watchdog, return_exceptions=True)
                        await close_browser(client, process)
        finally:
            # A watchdog that finished killed and reaped Chrome, whose PID another process may hold by now.
            if watchdog is None or watchdog.cancelled() or watchdog.exception() is not None:
                await kill_process_group(process)
        if user_data_dir is not None and (url := reopen_at()) is not None:
            # So the window opens only `url`, not a session or startup pages the profile saved.
            await anyio.to_thread.run_sync(reset_site_state, profile)
            # Always sandboxed: `sandbox=False` is for the agent's Chrome where the sandbox cannot start, not for a
            # browser a person keeps using.
            await start_window([executable, *profile_args, url], profile)
    finally:
        if user_data_dir is None:
            await remove_profile(profile)


@asynccontextmanager
async def connect_or_launch_chrome(
    *,
    extra_args: Sequence[str] = (),
    preferences: Mapping[str, object],
    headless: bool = True,
    chrome_path: str | None = None,
    sandbox: bool = True,
    user_data_dir: str | Path | None = None,
    owner: str = '',
    reopen_at: Callable[[], str | None] = lambda: None,
) -> AsyncGenerator[tuple[CDPClient, bool]]:
    """Connect to the Chrome already running on `user_data_dir`, or launch one as `launch_chrome` does.

    Chrome hands a second process on a profile it is using over to itself, so a run sharing a profile with a running
    Chrome connects to it instead. Yields `(client, attached)`: when `attached` is `True` the Chrome is another run's
    and is left running on exit, so the caller opens its own tab and closes only that. The launch options
    (`extra_args`, `headless`, `chrome_path`, `sandbox`) then have no effect: that Chrome was started with its own.

    A launch on `user_data_dir` records `owner` with the Chrome's DevTools address in `OWNER_FILE`, and a run connects
    only to a Chrome recorded with the same `owner`, so it never adopts a Chrome started with other settings, or by
    someone else. Finding and launching hold a lock per profile, so concurrent runs in one process don't both launch.
    """
    if user_data_dir is None:
        async with launch_chrome(
            extra_args=extra_args, preferences=preferences, headless=headless, chrome_path=chrome_path, sandbox=sandbox
        ) as client:
            yield client, False
        return
    # Created first, so a profile this run creates is checked too, and resolved once, so every check and read is on
    # the directory that was checked, even if a link to it is changed.
    profile = Path(user_data_dir).expanduser()
    await anyio.to_thread.run_sync(make_private_dirs, profile)
    profile = Path(await anyio.Path(profile).resolve())
    stack = AsyncExitStack()
    lock = PROFILE_LOCKS.setdefault(profile, anyio.Condition())
    async with lock:
        # A closing launch takes no new peers, so it waits only for those it had: wait for it to close, then launch.
        while (closing := PROFILE_LAUNCHES.get(profile)) is not None and closing.closing:
            await lock.wait()
        try:
            client, attached = await _attach_or_launch(
                stack,
                profile,
                owner,
                partial(
                    launch_chrome,
                    extra_args=extra_args,
                    preferences=preferences,
                    headless=headless,
                    chrome_path=chrome_path,
                    sandbox=sandbox,
                    user_data_dir=profile,
                    reopen_at=reopen_at,
                ),
            )
        except BaseException:
            await stack.aclose()
            raise
        # A run attached to a Chrome this process launched is that launch's peer, and keeps the launch it counts in.
        launch = PROFILE_LAUNCHES.get(profile) if attached else None
        if launch is not None:
            launch.peers += 1
        elif not attached:
            launch = PROFILE_LAUNCHES[profile] = ProfileLaunch()
    try:
        yield client, attached
    finally:
        # Shielded, so a cancelled run still closes what it holds.
        with anyio.CancelScope(shield=True):
            await lock.acquire()
        try:
            if attached and launch is not None:
                launch.peers -= 1
                lock.notify_all()
            elif launch is not None:
                # The launching run keeps Chrome, and the egress guard its caller holds, until its peers leave. Not
                # shielded: a cancelled launching run closes Chrome under them rather than hang.
                launch.closing = True
                await _wait_for_peers(lock, launch, client)
        finally:
            try:
                if not attached and PROFILE_LAUNCHES.get(profile) is launch:
                    del PROFILE_LAUNCHES[profile]
                await stack.aclose()
            finally:
                lock.notify_all()
                lock.release()


async def _wait_for_peers(lock: anyio.Condition, launch: ProfileLaunch, client: CDPClient) -> None:
    """Wait, holding `lock`, until `launch` has no peers, its Chrome is gone, or `PEER_WAIT_SECONDS` have passed."""

    async def notify_when_closed() -> None:
        await client.wait_closed()
        async with lock:
            lock.notify_all()

    # Bounded, since a peer's end may itself wait on the launching run, as with nested `'agent'` capabilities.
    with anyio.move_on_after(PEER_WAIT_SECONDS):
        async with anyio.create_task_group() as tg:
            tg.start_soon(notify_when_closed)
            while launch.peers > 0 and not client.closed:
                await lock.wait()
            tg.cancel_scope.cancel()


async def _attach_or_launch(
    stack: AsyncExitStack,
    profile: Path,
    owner: str,
    launch: Callable[[], AbstractAsyncContextManager[CDPClient]],
) -> tuple[CDPClient, bool]:
    await anyio.to_thread.run_sync(check_private, profile)
    await anyio.to_thread.run_sync(claim_profile, profile)
    if (ws_url := await existing_devtools_url(profile)) is not None:
        attach = AsyncExitStack()
        try:
            client = await attach.enter_async_context(attach_chrome(ws_url))
        except (OSError, InvalidHandshake, *CLOSED_ERRORS):
            # The port file outlived its Chrome, and its port may be another server's now: launch a new Chrome.
            await attach.aclose()
        else:
            stack.push_async_exit(attach)
            record = await _launch_record(profile, ws_url)
            if record is not None and not _launcher_alive(record, profile):
                pids = ', '.join(map(str, await browser_pids(client)))
                raise RuntimeError(
                    f'Chrome (PID {pids}) on {profile} was started by a `CDPBrowser` run that has ended (on Windows, '
                    'by any run in another process), and is not used without the egress controls that run held: '
                    'stop it, or use another `user_data_dir`.'
                )
            if record is None or record.get('owner') != owner:
                raise RuntimeError(
                    f'A Chrome that `CDPBrowser` did not start with these settings is running on {profile}: '
                    'close it, or use another `user_data_dir`.'
                )
            return client, True
    client = await stack.enter_async_context(launch())
    record = json.dumps({'devtools': await existing_devtools_url(profile), 'owner': owner, 'launcher': os.getpid()})
    await anyio.to_thread.run_sync(write_replacing, profile / OWNER_FILE, record)
    return client, False


def process_alive(pid: int) -> bool:
    """Whether a process with this id is running."""
    if sys.platform == 'win32':  # pragma: no cover
        # `os.kill` ends the process on Windows rather than probing it, so no other process counts as running there.
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        # Another user's process holds a reused id: the launcher ran as us, since `check_private` passed.
        return False
    return True


def check_unlocked(profile: Path) -> None:
    """Refuse a profile a running Chrome holds, whose files a launch would otherwise reset under it.

    Chrome's `SingletonLock` links to `<hostname>-<pid>`; one left by a Chrome that crashed is ignored, as Chrome does.
    On Windows, a `lockfile` that can't be removed is held by a running Chrome.
    """
    if sys.platform == 'win32':
        try:
            (profile / 'lockfile').unlink(missing_ok=True)
        except PermissionError:
            raise RuntimeError(f'A Chrome is running on {profile}: close it, or use another `user_data_dir`.') from None
        return
    try:
        host, _, pid = os.readlink(profile / 'SingletonLock').rpartition('-')
    except OSError:
        return
    if host == socket.gethostname() and pid.isdigit() and process_alive(int(pid)):
        raise RuntimeError(f'A Chrome (PID {pid}) is running on {profile}: close it, or use another `user_data_dir`.')


def make_private_dirs(path: Path) -> None:
    """Create `path` and its missing parents owner-only, whatever the umask, so `check_private` accepts them."""
    missing: list[Path] = []
    while not path.exists():
        missing.append(path)
        path = path.parent
    for directory in reversed(missing):
        with suppress(FileExistsError):
            directory.mkdir(mode=0o700)


def check_private(profile: Path) -> None:
    """Refuse a profile another user could replace, since its `DevToolsActivePort` decides what runs attach to.

    The profile must be the user's and writable by no one else, and each directory above it owned by the user or root
    and writable by no one else unless sticky, as `/tmp` is, so no other user can swap the profile for their own.
    """
    getuid = getattr(os, 'getuid', None)
    # Windows has no POSIX owner or mode bits to check, but a home folder is private to its user by default.
    if getuid is None:
        if not profile.resolve().is_relative_to(Path.home().resolve()):
            raise RuntimeError(
                f'{profile} is outside your home folder, which on Windows is the only place `CDPBrowser` can rely on '
                'being private to you: use a `user_data_dir` under it.'
            )
        return
    uid = getuid()
    info = profile.stat()
    if info.st_uid != uid or info.st_mode & 0o022:
        raise RuntimeError(
            f'{profile} is owned by another user or writable by others, so `CDPBrowser` does not use a Chrome found '
            'there: make it private to you, or use another `user_data_dir`.'
        )
    for parent in profile.resolve().parents:
        info = parent.stat()
        if info.st_uid not in (uid, 0) or (info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX):
            raise RuntimeError(
                f'{parent}, above {profile}, can be changed by another user, so `CDPBrowser` does not use a Chrome found '
                'there: use a `user_data_dir` under a directory only you can change.'
            )


def claim_profile(profile: Path) -> None:
    """Mark an empty profile directory as `CDPBrowser`'s, and refuse one that holds a profile it did not create.

    Each launch resets a kept profile's site settings and removes its service workers, so it must never be a person's
    own Chrome profile.
    """
    if (profile / OWNER_FILE).exists():
        return
    if any(profile.iterdir()):
        raise RuntimeError(
            f'{profile} is not empty and `CDPBrowser` did not create it: `CDPBrowser` resets the site settings of the '
            'profile it keeps, so give it a new or empty `user_data_dir`.'
        )
    write_replacing(profile / OWNER_FILE, '{}')


async def check_own_browser(client: CDPClient, process: Process) -> None:
    """Refuse a DevTools port that is not the launched Chrome's.

    A Chrome started on a profile another Chrome already holds hands over to it and exits, so the port file can be that
    other Chrome's, which this launch's settings must not be recorded for.
    """
    if await browser_pids(client) != [process.pid]:
        raise RuntimeError('Another Chrome took over the profile while this one started: try again.')


async def browser_pids(client: CDPClient) -> list[object]:
    """The process ids Chrome reports for its browser process."""
    processes = (await client.send('SystemInfo.getProcessInfo')).get('processInfo')
    return [
        entry.get('id')
        for entry in (processes if is_object_list(processes) else [])
        if is_str_keyed_dict(entry) and entry.get('type') == 'browser'
    ]


def reset_site_state(profile: Path) -> None:
    """Reset each sub-profile's `SITE_STATE` and remove its `STARTUP_STATE`, keeping cookies, sign-ins and storage.

    Both preference files are reset, since on macOS and Windows Chrome keeps protected settings, such as the startup
    pages, in `Secure Preferences`. A linked sub-profile is refused: Chrome would load it, but it is another profile's,
    not this one's to change.
    """
    for sub_profile in {path.parent for path in profile.glob('*/*Preferences')}:
        prefs_files = [sub_profile / name for name in ('Preferences', 'Secure Preferences')]
        for path in (sub_profile, *prefs_files):
            refuse_link(path, profile)
        for state in [state for name in STARTUP_STATE for state in sub_profile.glob(f'{name}*')]:
            refuse_link(state.parent, profile)
            remove(state)
        for path in prefs_files:
            reset_prefs(path)


def remove(path: Path) -> None:
    """Remove a file, link or directory tree."""
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def read_prefs(path: Path) -> object:
    """A preferences file's JSON, or `{}` when there is no file."""
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return {}
    except ValueError:
        raise RuntimeError(
            f'{path} is not valid JSON, so `CDPBrowser` cannot update its settings: remove it, or use another '
            '`user_data_dir`.'
        ) from None


def apply_preferences(profile: Path, preferences: Mapping[str, object]) -> None:
    """Merge `preferences` into `Default/Preferences`, keeping the settings a kept profile already has."""
    default = profile / 'Default'
    refuse_link(default, profile)
    default.mkdir(exist_ok=True)
    path = default / 'Preferences'
    write_replacing(path, json.dumps(merge_json(read_prefs(path), preferences)))


def merge_json(base: object, update: Mapping[str, object]) -> dict[str, object]:
    """`base` with `update` merged in, key by key through nested objects."""
    merged = dict(base) if is_str_keyed_dict(base) else {}
    for key, value in update.items():
        merged[key] = merge_json(merged.get(key), value) if is_str_keyed_dict(value) else value
    return merged


def reset_prefs(path: Path) -> None:
    """Drop `SITE_STATE` from a preferences file, if there is one."""
    prefs = read_prefs(path)
    dropped = [dict_at(prefs, *keys[:-1]).pop(keys[-1], None) for keys in SITE_STATE]
    if any(value is not None for value in dropped):
        write_replacing(path, json.dumps(prefs))


def refuse_link(path: Path, profile: Path) -> None:
    """Refuse a link inside `profile`, which could make the reset change files outside it."""
    if path.is_symlink():
        raise RuntimeError(
            f'{path.relative_to(profile)} in {profile} is a link, so `CDPBrowser` cannot reset its site state: '
            'replace it with a directory, or use another `user_data_dir`.'
        )


def dict_at(value: object, *keys: str) -> dict[str, object]:
    """The dict at `keys` in nested JSON, or an empty one when there is none."""
    for key in keys:
        value = value.get(key) if is_str_keyed_dict(value) else None
    return value if is_str_keyed_dict(value) else {}


def write_replacing(path: Path, text: str) -> None:
    """Write `text` to a new file next to `path` and move it into place, so a link planted at `path` is replaced."""
    with tempfile.NamedTemporaryFile(
        'w', encoding='utf-8', dir=path.parent, prefix=f'.{path.name}.', delete=False
    ) as file:
        file.write(text)
    os.replace(file.name, path)


async def _launch_record(profile: Path, ws_url: str) -> dict[str, object] | None:
    """The record a launch on `profile` wrote for the Chrome at `ws_url`, or `None` if its launch wrote none."""
    try:
        record = json.loads(await anyio.Path(profile / OWNER_FILE).read_text())
    except (OSError, ValueError):
        return None
    return record if is_str_keyed_dict(record) and record.get('devtools') == ws_url else None


def _launcher_alive(record: Mapping[str, object], profile: Path) -> bool:
    """Whether a recorded Chrome's launching run still runs: its egress proxies and download denial live there."""
    launcher = record.get('launcher')
    if launcher == os.getpid():
        return profile in PROFILE_LAUNCHES
    return isinstance(launcher, int) and process_alive(launcher)


async def existing_devtools_url(profile: Path) -> str | None:
    """The browser websocket URL a running Chrome wrote to `profile`'s `DevToolsActivePort`, or `None` without one."""
    try:
        return devtools_url((await anyio.Path(profile / 'DevToolsActivePort').read_text()).splitlines())
    except OSError:
        return None


def devtools_url(lines: Sequence[str]) -> str | None:
    """The loopback websocket URL `DevToolsActivePort`'s port and browser path name, or `None` if they are malformed.

    Both are checked, so a file someone else wrote cannot point the connection away from 127.0.0.1.
    """
    if len(lines) < 2 or not DEVTOOLS_PORT.fullmatch(lines[0]) or not DEVTOOLS_PATH.fullmatch(lines[1]):
        return None
    if not 0 < int(lines[0]) < 65536:
        return None
    return f'ws://127.0.0.1:{lines[0]}{lines[1]}'


@asynccontextmanager
async def connect_devtools(ws_url: str) -> AsyncGenerator[ClientConnection]:
    """Open the DevTools websocket on a direct socket, so a proxy from the environment never sees it."""
    sock = socket.socket()
    try:
        sock.setblocking(False)
        await asyncio.get_running_loop().sock_connect(sock, ('127.0.0.1', urlsplit(ws_url).port))
    except BaseException:
        sock.close()
        raise
    async with connect(ws_url, sock=sock, max_size=MAX_MESSAGE_SIZE) as ws:
        yield ws


@asynccontextmanager
async def attach_chrome(ws_url: str) -> AsyncGenerator[CDPClient]:
    """Connect to a running Chrome and leave it running on exit.

    The download denial is left to the launching connection: Chrome resets it to its default when the connection that
    set it closes, so an attaching run that set it again would lift it for every other run on leaving.
    """
    async with connect_devtools(ws_url) as ws:
        client = CDPClient(ws)
        async with client.run():
            yield client


def find_chrome() -> str:
    """Locate a Chrome or Chromium binary: `CHROME_PATH` if set, otherwise the usual install locations."""
    if path := os.environ.get('CHROME_PATH'):
        return path
    if sys.platform == 'darwin':
        candidates = ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome']
    elif sys.platform == 'win32':
        roots = [os.environ.get(var) for var in ('PROGRAMFILES', 'PROGRAMFILES(X86)', 'LOCALAPPDATA')]
        candidates = [rf'{root}\Google\Chrome\Application\chrome.exe' for root in roots if root]
    else:
        candidates = ['google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser']
    for candidate in candidates:
        # A bare name is only looked up on `PATH`, never in the working directory.
        if found := shutil.which(candidate) or (
            Path(candidate).is_absolute() and Path(candidate).is_file() and candidate
        ):
            return found
    raise FileNotFoundError(
        'Chrome not found, set `CHROME_PATH` or pass `chrome_path` to the Chrome or Chromium binary'
    )


# The suite replaces this with a fake process; `scripts/cdp_browser_smoke.py` runs it against a real Chrome.
async def start_process(args: list[str]) -> Process:  # pragma: no cover
    """Start Chrome as the leader of a new process group, so teardown can reach every process it starts."""
    return await anyio.open_process(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


# The suite replaces this with a fake.
async def start_window(args: list[str], profile: Path) -> None:  # pragma: no cover
    """Start a Chrome that outlives this process, in its own session, and wait until it holds `profile`."""
    process = await anyio.to_thread.run_sync(
        partial(
            subprocess.Popen,
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    )
    # Chrome's `SingletonLock` link names the host and process holding the profile; Windows has none to read.
    claimed = f'-{process.pid}'
    with anyio.move_on_after(STARTUP_TIMEOUT_SECONDS):
        while sys.platform != 'win32' and process.poll() is None:
            with suppress(OSError):
                if os.readlink(profile / 'SingletonLock').endswith(claimed):
                    return
            await anyio.sleep(0.05)


async def read_devtools_url(profile: Path, process: Process) -> str:
    """Wait for Chrome to write `DevToolsActivePort`, and return its browser websocket URL."""
    port_file = anyio.Path(profile / 'DevToolsActivePort')
    try:
        with anyio.fail_after(STARTUP_TIMEOUT_SECONDS):
            while True:
                if await port_file.exists() and (url := devtools_url((await port_file.read_text()).splitlines())):
                    return url
                if process.returncode == PROCESS_NOTIFIED:
                    raise RuntimeError(PROFILE_IN_USE)
                if process.returncode is not None:
                    raise RuntimeError(f'Chrome exited with code {process.returncode} before opening its DevTools port')
                await anyio.sleep(0.05)
    except TimeoutError:
        raise RuntimeError(f'Chrome did not open its DevTools port within {STARTUP_TIMEOUT_SECONDS:g}s') from None


async def kill_when_lost(client: CDPClient, process: Process) -> None:
    """Kill Chrome once its DevTools connection closes: Chrome resumes paused requests when the debugger detaches."""
    await client.wait_closed()
    await kill_process_group(process)


async def close_browser(client: CDPClient, process: Process) -> None:
    """Ask Chrome to close, and give it `SHUTDOWN_GRACE_SECONDS` to exit, whatever cancellation is under way."""
    with anyio.CancelScope(shield=True), anyio.move_on_after(SHUTDOWN_GRACE_SECONDS):
        # The connection closes as Chrome exits, so the command's answer may never arrive.
        with suppress(CDPError, *CLOSED_ERRORS):
            await client.send('Browser.close')
        await process.wait()


async def kill_process_group(process: Process) -> None:
    """Kill Chrome and every process it started, and reap Chrome itself.

    The group is killed even after Chrome exited on its own, since its children can outlive it. Windows has no
    process groups, so there Chrome alone is killed.
    """
    with anyio.CancelScope(shield=True):
        # An exited Chrome, or an empty group, has nothing left to signal.
        with suppress(ProcessLookupError):
            if sys.platform == 'win32':
                process.kill()
            else:
                os.killpg(process.pid, signal.SIGKILL)
        await process.wait()


async def remove_profile(profile: Path) -> None:
    """Remove the profile directory off the event loop, retrying while Chrome's last child processes exit."""
    with anyio.CancelScope(shield=True):
        for _ in range(PROFILE_REMOVAL_ATTEMPTS):
            await anyio.to_thread.run_sync(partial(shutil.rmtree, profile, ignore_errors=True))
            if not await anyio.Path(profile).exists():
                return
            await anyio.sleep(0.1)


class CDPClient:
    """A CDP connection: numbered requests matched to responses, events fanned out to waiters and handlers.

    One websocket carries the browser target and every attached target, distinguished by `sessionId`.
    """

    def __init__(self, ws: ClientConnection) -> None:
        self._ws = ws
        self._ids = itertools.count(1)
        self._pending: dict[int, asyncio.Future[dict[str, object]]] = {}
        self._event_waiters: list[tuple[str | None, str, asyncio.Future[dict[str, object]]]] = []
        self._handlers: dict[str, EventHandler] = {}
        self._handler_tasks: set[asyncio.Task[None]] = set()
        self._session_futures: list[asyncio.Future[CDPSession]] = []
        self._reader: asyncio.Task[None] | None = None

    @property
    def closed(self) -> bool:
        """Whether the connection is gone, as when Chrome exited or its window was closed."""
        return self._reader is not None and self._reader.done()

    async def wait_closed(self) -> None:
        """Wait until the connection is gone; call it inside `run()`."""
        assert self._reader is not None
        await asyncio.wait({self._reader})

    @asynccontextmanager
    async def run(self) -> AsyncGenerator[None]:
        """Read messages in the background for the lifetime of the block, and stop every handler at its end."""
        reader = self._reader = asyncio.create_task(self._read_loop(), name='cdp-read-loop')
        try:
            yield
        finally:
            reader.cancel()
            for task in self._handler_tasks:
                task.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(reader, *self._handler_tasks, return_exceptions=True)

    def session_future(self) -> asyncio.Future[CDPSession]:
        """Return a future for a session the caller resolves, failed like every waiter if the connection closes first."""
        future: asyncio.Future[CDPSession] = asyncio.get_running_loop().create_future()
        self._session_futures.append(future)
        return future

    def on(self, method: str, handler: EventHandler) -> None:
        """Call `handler` for every `method` event, each in its own task so it can send commands of its own."""
        self._handlers[method] = handler

    async def send(
        self, method: str, params: dict[str, object] | None = None, session_id: str | None = None
    ) -> dict[str, object]:
        """Send one CDP command and return its `result`, raising `CDPError` on a protocol error.

        Cancelling the call, for example by a deadline around it, stops the wait and forgets the command: a late
        answer is dropped.
        """
        message_id = next(self._ids)
        message: dict[str, object] = {'id': message_id, 'method': method, 'params': params or {}}
        if session_id is not None:
            message['sessionId'] = session_id
        future = self._pending[message_id] = asyncio.get_running_loop().create_future()
        try:
            await self._ws.send(json.dumps(message))
            response = await future
        finally:
            self._pending.pop(message_id, None)
        if is_str_keyed_dict(error := response.get('error')):
            raise CDPError(f'{method} failed: {error.get("message")}')
        result = response.get('result')
        return result if is_str_keyed_dict(result) else {}

    def wait_for_event(self, method: str, session_id: str | None = None) -> asyncio.Future[dict[str, object]]:
        """Return a future for the next `method` event; create it *before* the command that triggers it.

        Cancel the future to stop waiting.
        """
        future: asyncio.Future[dict[str, object]] = asyncio.get_running_loop().create_future()
        self._event_waiters.append((session_id, method, future))
        return future

    async def _read_loop(self) -> None:
        try:
            async for raw in self._ws:
                message: object = json.loads(raw)
                if not is_str_keyed_dict(message):
                    continue
                message_id = message.get('id')
                if isinstance(message_id, int):
                    if (future := self._pending.get(message_id)) is not None and not future.done():
                        future.set_result(message)
                elif isinstance(method := message.get('method'), str):
                    self._dispatch_event(method, message)
        finally:
            self._fail_waiters()

    def _fail_waiters(self) -> None:
        """Fail every outstanding request and event waiter once the connection is gone, so none hangs."""
        error = ConnectionError('Chrome DevTools connection closed')
        waiters: list[asyncio.Future[dict[str, object]] | asyncio.Future[CDPSession]] = [
            *self._pending.values(),
            *(future for _, _, future in self._event_waiters),
            *self._session_futures,
        ]
        self._event_waiters.clear()
        for future in waiters:
            if not future.done():
                future.set_exception(error)

    def _dispatch_event(self, method: str, message: dict[str, object]) -> None:
        session_id = message.get('sessionId')
        session_id = session_id if isinstance(session_id, str) else None
        params = message.get('params')
        params = params if is_str_keyed_dict(params) else {}
        remaining: list[tuple[str | None, str, asyncio.Future[dict[str, object]]]] = []
        for waiter in self._event_waiters:
            waiter_session, waiter_method, future = waiter
            if future.done():
                continue
            if waiter_method == method and waiter_session == session_id:
                future.set_result(params)
            else:
                remaining.append(waiter)
        self._event_waiters = remaining
        if (handler := self._handlers.get(method)) is not None:
            task = asyncio.create_task(self._run_handler(handler, session_id, params), name=f'cdp-handler-{method}')
            self._handler_tasks.add(task)
            task.add_done_callback(self._handler_tasks.discard)

    async def _run_handler(self, handler: EventHandler, session_id: str | None, params: dict[str, object]) -> None:
        # A target can go away while its handler is still answering for it; that is not a failure of the run.
        with suppress(CDPError, *CLOSED_ERRORS):
            await handler(session_id, params)


@dataclass
class CDPSession:
    """A `CDPClient` bound to one attached target."""

    client: CDPClient
    session_id: str

    async def send(self, method: str, params: dict[str, object] | None = None) -> dict[str, object]:
        return await self.client.send(method, params, self.session_id)

    def wait_for_event(self, method: str) -> asyncio.Future[dict[str, object]]:
        return self.client.wait_for_event(method, self.session_id)

    async def stop_script(self, timeout: float) -> None:
        """Stop the page's running script, such as `while (true) {}`, so the tab answers the next command."""
        with anyio.move_on_after(timeout), suppress(CDPError):
            await self.send('Runtime.terminateExecution')
