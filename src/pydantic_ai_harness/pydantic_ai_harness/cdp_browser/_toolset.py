"""The `browser_cdp` tool, and the per-run Chrome behind it."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import ntpath
import os
from collections.abc import Sequence
from contextlib import AsyncExitStack, nullcontext, suppress
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Annotated, Literal, Self
from urllib.parse import urlparse

import anyio
import anyio.lowlevel
from pydantic import Field

from pydantic_ai import RunContext
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.messages import BinaryContent, ToolReturn
from pydantic_ai.tools import AgentDepsT, ToolDefinition
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.workspaces import host_realpath
from pydantic_ai_harness._browser_egress import (
    DEFAULT_ALLOWLIST_REACH,
    EgressPolicy,
    EgressRequest,
    refusal_reason,
    request_kind,
)
from pydantic_ai_harness._browser_proxy import PRIVATE_ADDRESS_BLOCK, socks_proxy
from pydantic_ai_harness._typeguards import is_object_list, is_str_keyed_dict
from pydantic_ai_harness._windows_drive import LOCAL_DRIVE
from pydantic_ai_harness.cdp_browser._client import (
    CLOSED_ERRORS,
    SHUTDOWN_GRACE_SECONDS,
    CDPClient,
    CDPError,
    CDPSession,
    connect_or_launch_chrome,
)
from pydantic_ai_harness.cdp_browser._driver import PageDriver
from pydantic_ai_harness.cdp_browser._driver_config import MAX_STEPS, MIN_STEPS, CDPDriver
from pydantic_ai_harness.cdp_browser._overlay import DRIVER_OVERLAY_DELAY, OverlaySession

DEFAULT_ALLOWED_CDP_METHODS: tuple[str, ...] = (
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
"""The CDP commands the model may send by default: reading and interacting with the page.

Anything else is refused, including `Browser.*` and `Target.*` (which reach beyond the tab), `Fetch.*` and
`Network.*` (which could lift the egress guard), and `FILE_UPLOAD_CDP_METHODS`.
"""

FILE_UPLOAD_CDP_METHODS: tuple[str, ...] = (
    'DOM.setFileInputFiles',
    'Page.setInterceptFileChooserDialog',
    'Input.dispatchDragEvent',
)
"""The CDP commands for file uploads: setting a file input, intercepting the chooser so one can be set, dropping files.

Left out of `DEFAULT_ALLOWED_CDP_METHODS`, since a page can send an uploaded file to any host it may reach. Add them
to `allowed_methods` to allow uploads, and check each call with `uploads_outside` before it runs, such as in a
`before_tool_execute` hook.
"""


def _upload_paths(method: str, params: object) -> list[str]:
    """The host files a `browser_cdp` call uploads: a file input's `files`, or the `data.files` of a drag event."""
    try:  # Check what Chrome receives: `CDPClient.send` sends `json.dumps` of the params, tuples and int keys included.
        params = json.loads(json.dumps(params))
    except (TypeError, ValueError):  # `send` can't send it either.
        return []
    if method == 'DOM.setFileInputFiles':
        holder = params
    elif method == 'Input.dispatchDragEvent':
        holder = params.get('data') if is_str_keyed_dict(params) else None
    else:
        return []
    files = holder.get('files') if is_str_keyed_dict(holder) else None
    return [str(file) for file in files] if is_object_list(files) else []


@dataclass(frozen=True)
class OutsideUpload:
    """A file a `browser_cdp` call uploads from outside the allowed root."""

    written: str
    """The path as the model wrote it."""
    resolved: Path | None
    """The file Chrome would read, symlinks followed; `None` for a network path, which is never resolved.

    For a local path behind a Windows symlink to a network share, the share path joined with the rest of the path, which
    is not resolved further.
    """


def _on_share(path: str) -> bool:
    """Whether `host_realpath` stopped at a Windows link to a network share, or to a device path that may reach one."""
    return path.startswith('\\\\') and not LOCAL_DRIVE.fullmatch(ntpath.splitdrive(path)[0])


async def uploads_outside(method: str, params: object, *, root: Path | None) -> list[OutsideUpload]:
    """The files a `browser_cdp` call uploads from outside `root`, or every file it uploads when `root` is `None`.

    Symlinks are followed. A network path (UNC, like `//server/share`) counts as outside without being resolved, since
    resolving it would contact its server. So does a local path behind a Windows symlink to a network share, which is
    followed no further than the share.

    Raises:
        ModelRetry: A path is relative, which Chrome resolves against its host process's directory, or holds a NUL,
            which path resolution and Chrome read differently.
    """
    if not (files := _upload_paths(method, params)):
        return []
    if any('\x00' in file for file in files):
        raise ModelRetry('Upload paths must not contain NUL characters')
    # Either separator, as Windows reads `/\server`, and on every OS, so no host resolves one.
    network: list[str] = []
    local: list[str] = []
    for file in files:
        (network if file[:2].replace('/', '\\') == '\\\\' else local).append(file)
    if relative := [file for file in local if not Path(file).is_absolute()]:
        raise ModelRetry(f'Upload files by absolute path, got {", ".join(relative)}')
    workspace = None if root is None else Path(await anyio.to_thread.run_sync(host_realpath, root))
    outside = [OutsideUpload(file, None) for file in network]
    for file in local:
        leads_to = await anyio.to_thread.run_sync(host_realpath, file)
        resolved = Path(leads_to)
        if workspace is None or _on_share(leads_to) or not resolved.is_relative_to(workspace):
            outside.append(OutsideUpload(file, resolved))
    return outside


DEFAULT_TIMEOUT_SECONDS = 30.0
"""How long one `browser_cdp` call waits for its command and its awaited event, unless the model passes `timeout`."""

SETUP_TIMEOUT_SECONDS = 10.0
"""How long Chrome gets to attach its first tab once it is running."""

GUARD_ARGS = ('--disable-features=FedCm,Reporting,NetworkErrorLogging,WebPayments',)
"""Chrome flags `CDPBrowser` always launches with, so Chrome matches the egress policy.

Chrome keeps only the last `--disable-features` it is given, so every feature goes in this one.
"""

GUARD_PREFERENCES: dict[str, object] = {'net': {'network_prediction_options': 2}}
"""Profile preferences `CDPBrowser` always launches with, so Chrome matches the egress policy.

`chrome-headless-shell` does not read them.
"""


def proxy_args(socket_port: int, http_port: int | None) -> list[str]:
    """The Chrome flags that send WebSockets to the proxy on `socket_port`, and `http` and `https` to `http_port`.

    No rule names `ws` or `wss`, so Chrome sends them to the `socks` entry. With no `http_port`, `http` and `https` go
    direct. `<-loopback>` removes Chrome's implicit exemption for loopback and link-local hosts, and Chrome has no
    fallback to a direct connection, so a connection a proxy does not relay fails. `scripts/cdp_browser_smoke.py`
    checks this on a real Chrome.
    """
    http = 'direct://' if http_port is None else f'socks5://127.0.0.1:{http_port}'
    return [
        f'--proxy-server=http={http};https={http};socks=socks5://127.0.0.1:{socket_port}',
        '--proxy-bypass-list=<-loopback>',
    ]


KEPT_PROFILE_ARGS = ('--disable-extensions', '--disable-quic')
"""Chrome flags added on a kept profile: an extension installed there could set a proxy that wins over `--proxy-server`,
and a saved `Alt-Svc` host could be reached over QUIC with no request for the egress guard to check."""

RESERVED_FLAGS = frozenset(
    {
        '--user-data-dir',
        '--disk-cache-dir',
        '--remote-debugging-port',
        '--remote-debugging-pipe',
        '--remote-debugging-address',
        '--proxy-server',
        '--proxy-pac-url',
        '--proxy-auto-detect',
        '--proxy-bypass-list',
        '--no-proxy-server',
        '--host-resolver-rules',
        '--disable-features',
        '--enable-features',
        '--headless',
        '--no-sandbox',
        '--single-process',
        '--disable-seccomp-filter-sandbox',
        '--disable-extensions',
        '--disable-extensions-except',
        '--load-extension',
        '--disable-quic',
        '--enable-quic',
        '--origin-to-force-quic-on',
        # These open pages before the egress guard is attached, or move the run off the profile it was given.
        '--app',
        '--incognito',
        '--guest',
        '--profile-directory',
        '--restore-last-session',
    }
)
"""Flags `extra_args` may not pass: `CDPBrowser` sets them, and a later one would replace the egress guard's set-up."""


def check_keep_open(allow_keep_open: bool, user_data_dir: str | Path | None) -> None:
    """Refuse `allow_keep_open` without `user_data_dir`, the profile the window is opened on."""
    if allow_keep_open and user_data_dir is None:
        raise UserError(
            'allow_keep_open reopens the page in a window on the profile, for a later run to keep what the user '
            'does there: set user_data_dir.'
        )


def check_extra_args(extra_args: Sequence[str]) -> tuple[str, ...]:
    """Refuse a flag in `RESERVED_FLAGS` and anything that is not a flag, and return the flags as a tuple."""
    names = [arg.strip().split('=', 1)[0] for arg in extra_args]
    if positional := [index for index, name in enumerate(names) if not name.startswith('--') or name == '--']:
        # Chrome opens a bare argument as a URL at startup, before the egress guard is attached, and a bare `--` ends
        # its switches, so it opens the items after one too. The values are not repeated, since one can be a secret
        # meant as a flag's `=value`.
        raise UserError(
            f'`extra_args` takes only `--flag` or `--flag=value` items; '
            f'item {", ".join(map(str, positional))} is not one.'
        )
    # Chrome trims its arguments, and on Windows lowercases switch names, before reading them.
    if reserved := sorted({name.lower() for name in names} & RESERVED_FLAGS):
        raise UserError(
            f'`extra_args` cannot set {", ".join(reserved)}: `CDPBrowser` sets these itself, from its own options and its '
            'egress guard.'
        )
    return tuple(extra_args)


MAX_SCREENSHOT_BYTES = 5_000_000
"""Largest screenshot returned as image content, the strictest per-image limit among mainstream model providers.

A larger one becomes an error string instead of a `BinaryContent` that would fail the next model request.
"""

AUTO_ATTACH: dict[str, object] = {'autoAttach': True, 'waitForDebuggerOnStart': True, 'flatten': True}
"""Attach to every new target, held until its requests are guarded, on the one websocket."""

FETCH_EVERY_REQUEST: dict[str, object] = {'patterns': [{'urlPattern': '*', 'requestStage': 'Request'}]}

PAGE_TARGET_TYPES = frozenset({'page', 'iframe'})
"""Target types that load documents, so they get the dialog handler and the service-worker block."""

BLOCK_SERVICE_WORKER_REGISTRATION = (
    'if (self.ServiceWorkerContainer) ServiceWorkerContainer.prototype.register = async () => {'
    " console.warn('Service Worker registration blocked by CDPBrowser'); };"
)
"""Keeps pages from registering service workers, whose traffic would come from a target of their own.

The same script Playwright installs for `new_context(service_workers='block')`.
"""

INSTRUCTIONS = """\
You control a Chrome tab by sending Chrome DevTools Protocol commands with the `browser_cdp` tool.

Pages are big: extract only what you need with `Runtime.evaluate` (with `returnByValue: true`) rather than
returning the whole HTML. Prefer one JavaScript expression that returns structured data, e.g.
`JSON.stringify([...document.querySelectorAll('table tr')].map(...))`. Some pages render content after load,
so if what you need is missing, wait briefly and evaluate again.

`Page.captureScreenshot` returns the image itself. Page dialogs (`alert`, `confirm`, `prompt`) are dismissed.
{reach}: {hosts}. A refused URL or request returns the policy's refusal or fails with `net::ERR_BLOCKED_BY_CLIENT` or `net::ERR_SOCKS_CONNECTION_FAILED`; a refused WebSocket fails to connect.\
"""

DRIVE_INSTRUCTIONS = """

The `browser_drive` tool takes a goal (and an optional starting `url`) and clicks, types, selects and scrolls on the
page step by step until the goal is reached, then reports the steps and the page text. Use `browser_drive` for
interactive browsing, and `browser_cdp` for exact JavaScript extraction, screenshots, or fine-grained control.\
"""


WINDOW_INSTRUCTIONS = """

Pass `headless=False` to a browser tool to show the browser in a window, for a person to watch, and `headless=True` to
hide it again; switching restarts the browser on a blank page.\
"""

KEEP_OPEN_INSTRUCTIONS = """

Pass `keep_open=True` to a browser tool to open the tab's site in a browser window for the user when this run ends,
for example to sign in. No run can control that window, and the next run needs the user to close it first.\
"""


DEFAULT_REACH = (
    "Hosts that top-level navigation and page scripts' data requests (`fetch`, XHR, EventSource, `sendBeacon`, "
    'WebSocket) may reach'
)
"""What the allowlist bounds under `DEFAULT_ALLOWLIST_REACH`; any other reach is named by `EgressPolicy.describe()`."""


@dataclass(frozen=True)
class AttachedTarget:
    """What the egress guard needs to know about a target it attached to."""

    target_id: str
    type: str


def egress_owner(policy: EgressPolicy) -> str:
    """The egress settings a Chrome on a kept profile is launched under, recorded so only a run with the same attaches.

    A Chrome's egress proxies are the launching run's, so a run with other egress settings must not share it. A
    subclass can refuse on state these fields don't show, so its Chrome is shared only with the same policy object in
    the same process.
    """
    return json.dumps(
        {
            'class': f'{type(policy).__module__}.{type(policy).__qualname__}',
            'instance': None if type(policy) is EgressPolicy else f'{os.getpid()}:{id(policy)}',
            **{
                field.name: frozenset(value) if is_object_list(value := getattr(policy, field.name)) else value
                for field in fields(EgressPolicy)
            },
        },
        sort_keys=True,
        default=sorted,
    )


def screenshot_return(result: dict[str, object], params: dict[str, object]) -> ToolReturn[str] | str:
    """Return a `Page.captureScreenshot` result as an image, so a vision model sees the page instead of base64."""
    data = str(result.get('data', ''))
    hint = "capture a smaller `clip`, or pass `format: 'jpeg'` with a lower `quality`."
    # The longest base64 an image within the limit encodes to, so this refuses no valid image.
    if len(data) > 4 * ((MAX_SCREENSHOT_BYTES + 2) // 3):
        return f'Error: screenshot is over the {MAX_SCREENSHOT_BYTES} byte image limit; {hint}'
    image = base64.b64decode(data)
    if len(image) > MAX_SCREENSHOT_BYTES:
        return f'Error: screenshot is {len(image)} bytes, over the {MAX_SCREENSHOT_BYTES} byte image limit; {hint}'
    image_format = params.get('format')
    media_type = f'image/{image_format}' if image_format in ('jpeg', 'webp') else 'image/png'
    return ToolReturn(
        return_value=f'Screenshot attached ({media_type}, {len(image)} bytes).',
        content=[BinaryContent(data=image, media_type=media_type)],
    )


class CDPBrowserToolset(FunctionToolset[AgentDepsT]):
    """A toolset with `browser_cdp`, which sends CDP commands to a Chrome tab, and `browser_drive` when `driver` is set.

    In `'run'` scope each run gets its own Chrome, launched when the run starts (or, for a deferred `CDPBrowser`, on
    the first tool call) and closed when it ends. In `'agent'` scope every run shares one Chrome, one command at a
    time, until `aclose()`, which closes the toolset for good once its runs end. The profile is a throwaway one unless
    `user_data_dir` names one, and a toolset whose `user_data_dir` a running Chrome already uses opens a tab of its own
    in that Chrome instead. Every request any of its targets makes is paused until `policy` allows or refuses it.
    """

    def __init__(
        self,
        *,
        headless: bool = True,
        allow_headless_override: bool = False,
        allow_keep_open: bool = False,
        chrome_path: str | None = None,
        chrome_sandbox: bool = True,
        user_data_dir: str | Path | None = None,
        extra_args: Sequence[str] = (),
        allowed_methods: Sequence[str] = DEFAULT_ALLOWED_CDP_METHODS,
        policy: EgressPolicy | None = None,
        overlay: bool = False,
        driver: CDPDriver | None = None,
        session_scope: Literal['run', 'agent'] = 'run',
        id: str | None = None,
    ):
        self.policy = policy if policy is not None else EgressPolicy()
        # CDP mistakes are common and cheap to correct, so allow a few in a row
        super().__init__(id=id, instructions=self._describe_tool, max_retries=3)
        self.headless = headless
        self.allow_headless_override = allow_headless_override
        check_keep_open(allow_keep_open, user_data_dir)
        self.allow_keep_open = allow_keep_open
        self.chrome_path = chrome_path
        self.chrome_sandbox = chrome_sandbox
        self.user_data_dir = user_data_dir
        self.extra_args = check_extra_args(extra_args)
        self.allowed_methods = frozenset(allowed_methods)
        # A kept profile's pages have `Network` enabled (see `_attached`), whose events carry request headers, cookies
        # included, so the model then waits only for events of the domains it may send commands to.
        self._event_domains = (
            None if user_data_dir is None else frozenset(method.split('.', 1)[0] for method in self.allowed_methods)
        )
        self._lazy = False
        self.overlay = overlay
        self.driver = driver
        self.session_scope: Literal['run', 'agent'] = session_scope
        self.add_function(self.browser_cdp, takes_ctx=False, name='browser_cdp', prepare=self._offered_arguments)
        if driver is not None:
            self.add_function(self.browser_drive, takes_ctx=True, name='browser_drive', prepare=self._offered_arguments)
        self._exit_stack: AsyncExitStack | None = None
        self._entered = 0
        self._client: CDPClient | None = None
        self._tab: CDPSession | None = None
        self._first_page: asyncio.Future[CDPSession] | None = None
        self._own_target_id: str | None = None
        """The tab this run opened, closed when the run ends; `None` on Chrome's first tab, closed with Chrome."""
        self._popups: set[str] = set()
        """Pages this run's tab, or a popup of it, opened."""
        self._targets: dict[str, AttachedTarget] = {}
        self._start_lock = anyio.Lock()
        self._tab_lock = anyio.Lock()
        self._active_driver: PageDriver | None = None
        self._running_headless = headless
        """Whether the running Chrome is headless, which `headless=` on a tool call can change from `headless`."""
        self._keep_open = False
        """Set by `keep_open=True` on a tool call: reopen this toolset's site in a plain window when it closes."""
        self._reopen_url: str | None = None
        """The URL the closing Chrome hands to a plain window, while `_close` hands it off."""
        self._in_shared_chrome = False
        """Whether the running Chrome is another toolset's, which this one cannot restart."""
        self._closed = False

    def _describe_tool(self) -> str:
        """The tool's instructions, read from the policy on each request so they name the hosts the guard allows."""
        default = self.policy.allowlist_reach == DEFAULT_ALLOWLIST_REACH
        reach = DEFAULT_REACH if default else 'Hosts the browser may reach'
        instructions = INSTRUCTIONS.format(reach=reach, hosts=self.policy.describe())
        if self.driver is not None:
            instructions += DRIVE_INSTRUCTIONS
        if self.allow_headless_override:
            instructions += WINDOW_INSTRUCTIONS
        if self.allow_keep_open:
            instructions += KEEP_OPEN_INSTRUCTIONS
        return instructions

    async def _offered_arguments(self, ctx: RunContext[AgentDepsT], tool_def: ToolDefinition) -> ToolDefinition:
        """Leave `headless` and `keep_open` out of a tool's schema unless the capability allows them."""
        hidden = {
            name
            for name, allowed in (('headless', self.allow_headless_override), ('keep_open', self.allow_keep_open))
            if not allowed
        }
        if not hidden:
            return tool_def
        schema = tool_def.parameters_json_schema
        properties = schema['properties']
        assert is_str_keyed_dict(properties)
        kept = {name: value for name, value in properties.items() if name not in hidden}
        return replace(tool_def, parameters_json_schema={**schema, 'properties': kept})

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> CDPBrowserToolset[AgentDepsT]:
        """Give each run a fresh toolset, so concurrent runs never share a browser, except in `'agent'` scope."""
        if self._closed:
            raise RuntimeError('`CDPBrowserToolset` is closed: `aclose()` was called, so it starts no other Chrome')
        if self.session_scope == 'agent':
            return self
        toolset = CDPBrowserToolset[AgentDepsT](
            headless=self.headless,
            allow_headless_override=self.allow_headless_override,
            allow_keep_open=self.allow_keep_open,
            chrome_path=self.chrome_path,
            chrome_sandbox=self.chrome_sandbox,
            user_data_dir=self.user_data_dir,
            extra_args=self.extra_args,
            allowed_methods=tuple(self.allowed_methods),
            policy=self.policy,
            overlay=self.overlay,
            driver=self.driver,
            id=self.id,
        )
        toolset._lazy = self._lazy
        return toolset

    async def _start(self, headless: bool) -> None:
        stack = AsyncExitStack()
        try:
            socket_port = await stack.enter_async_context(socks_proxy(self.policy))
            http_port = (
                await stack.enter_async_context(socks_proxy(PRIVATE_ADDRESS_BLOCK))
                if self.policy.block_private_addresses
                else None
            )
            self._client, attached = await stack.enter_async_context(
                connect_or_launch_chrome(
                    extra_args=[
                        *proxy_args(socket_port, http_port),
                        *GUARD_ARGS,
                        *(KEPT_PROFILE_ARGS if self.user_data_dir is not None else ()),
                        *self.extra_args,
                    ],
                    preferences=GUARD_PREFERENCES,
                    headless=headless,
                    chrome_path=self.chrome_path,
                    sandbox=self.chrome_sandbox,
                    user_data_dir=self.user_data_dir,
                    # A run attaches only to a Chrome in the mode it would launch, so a headless run never gets a
                    # window, and the desktop clipboard with it, from a Chrome another run left open.
                    owner=json.dumps(
                        {
                            'egress': egress_owner(self.policy),
                            'sandbox': self.chrome_sandbox,
                            'headless': headless,
                            # A flag such as `--disable-web-security` weakens the browser for every run in it. Only a
                            # digest is kept, since a flag's value can be a secret.
                            'extra_args': hashlib.sha256(json.dumps(self.extra_args).encode()).hexdigest(),
                        }
                    ),
                    reopen_at=lambda: self._reopen_url,
                )
            )
            self._running_headless, self._in_shared_chrome = headless, attached
            # On a kept profile, Chrome can also open tabs the profile saved, so the run takes a tab of its own.
            tab = await self._open_tab(self._client, new_tab=attached or self.user_data_dir is not None)
            if self.overlay and not headless:
                tab = OverlaySession(tab)
                stack.push_async_callback(tab.aclose)
                await tab.install()
            self._tab = tab
        except BaseException:
            # A tab opened in another run's Chrome outlives this run's connection, so it is closed explicitly.
            await self._close_own_tab()
            await stack.aclose()
            raise
        self._exit_stack = stack

    def _open(self) -> bool:
        return self._tab is not None and self._client is not None and not self._client.closed

    async def _ensure_tab(self, headless: bool | None, keep_open: bool) -> CDPSession:
        tab = await self._start_in_mode(headless)
        if keep_open:
            if self._in_shared_chrome:
                raise ModelRetry(
                    'This run uses a browser another run started, so it cannot keep it open: '
                    'leave `keep_open` out of the call.'
                )
            self._keep_open = True
        return tab

    async def _start_in_mode(self, headless: bool | None) -> CDPSession:
        wanted = self._running_headless if headless is None else headless
        if self._open() and wanted == self._running_headless:
            assert self._tab is not None
            return self._tab
        if self._entered == 0:
            raise RuntimeError('`CDPBrowserToolset` must be entered (by an agent run) before its tool is called')
        async with self._start_lock:
            await self._reopen(wanted)
            assert self._tab is not None
            return self._tab

    async def _reopen(self, wanted: bool) -> None:
        """Start Chrome in the `wanted` mode unless it is already open in it; call under `_start_lock`."""
        if self._open() and wanted != self._running_headless:
            if self._in_shared_chrome:
                raise ModelRetry(
                    'This run uses a browser another run started, so it cannot switch `headless`: '
                    'leave `headless` out of the call.'
                )
            await self._close(hand_off=False)
        if not self._open():
            exited = self._exit_stack is not None
            if exited and self.session_scope == 'run':
                raise ConnectionError('Chrome DevTools connection closed')
            # In `'agent'` scope a Chrome that exited is replaced rather than left failing every later run.
            await self._close(hand_off=False)
            try:
                await self._start(wanted)
            except (OSError, RuntimeError) as e:
                raise ModelRetry(f'Could not start Chrome: {e}') from None
            if exited:
                gone = 'page and history are' if self.user_data_dir is not None else 'page, history and sign-ins are'
                raise ModelRetry(f'Chrome exited and was relaunched: the previous {gone} gone, so navigate again')

    async def __aenter__(self) -> Self:
        # Under the lock, so concurrent runs of an `'agent'`-scoped toolset start one Chrome.
        async with self._start_lock:
            if self._closed:
                raise RuntimeError('`CDPBrowserToolset` is closed: `aclose()` was called, so it starts no other Chrome')
            if self._entered == 0 and not self._lazy and self._exit_stack is None:
                await self._start(self.headless)
            self._entered += 1
        return self

    async def __aexit__(self, *args: object) -> bool | None:
        self._entered -= 1
        if self._entered == 0 and (self.session_scope == 'run' or self._closed):
            # Only a run that ends normally hands off: a failed or cancelled one just closes.
            await self._finish(hand_off=args[0] is None)
        return None

    async def aclose(self) -> None:
        """Close the toolset for good: a later run raises instead of starting Chrome.

        Runs already in progress keep the browser, and the last of them to end closes it.
        """
        async with self._start_lock:
            self._closed = True
            if self._entered == 0:
                await self._finish(hand_off=True)

    async def _finish(self, *, hand_off: bool) -> None:
        try:
            await self._close(hand_off=hand_off and self._keep_open)
        finally:
            self._keep_open = False

    async def _close(self, *, hand_off: bool) -> None:
        """Close this toolset's tab and the Chrome it launched; with `hand_off`, reopen the tab's site in a plain window."""
        if self._exit_stack is None:
            return
        stack, self._exit_stack = self._exit_stack, None
        try:
            if hand_off and not self._in_shared_chrome:
                # `aclose()` passes no exception, so a cancelled run is told apart here.
                await anyio.lowlevel.checkpoint_if_cancelled()
                self._reopen_url = await self._own_url()
        finally:
            await self._close_own_tab()
            self._tab = None
            try:
                # Its events are still handled while it closes: a launching run waits there for the runs attached to
                # its Chrome, whose requests and new targets its sessions pause too.
                await stack.aclose()
            finally:
                self._client = None
                self._targets.clear()
                self._reopen_url = None

    async def _own_url(self) -> str:
        """The origin of the page this toolset's tab shows, if the egress policy allows it.

        Only the origin, since the URL goes on a command line other local users can read.
        """
        # A kept profile always gets a tab of its own, and `keep_open` needs one.
        assert self._client is not None and self._own_target_id is not None
        url = None
        with anyio.CancelScope(shield=True), anyio.move_on_after(SHUTDOWN_GRACE_SECONDS):
            with suppress(CDPError, *CLOSED_ERRORS):
                info = (await self._client.send('Target.getTargetInfo', {'targetId': self._own_target_id})).get(
                    'targetInfo'
                )
                url = info.get('url') if is_str_keyed_dict(info) else None
        if isinstance(url, str):
            parsed = urlparse(url)
            origin = f'{parsed.scheme}://{parsed.netloc}/'
            if await self._navigation_refusal(origin) is None:
                return origin
        return 'about:blank'

    async def _close_own_tab(self) -> None:
        """Close the tab this toolset opened, and the popups it led to, since they can outlive its connection."""
        client, target_id, self._own_target_id = self._client, self._own_target_id, None
        popups, self._popups = self._popups, set()
        if client is None or client.closed or target_id is None:
            return
        # Bounded as Chrome's own shutdown is, so a Chrome that stops answering cannot hold up the end of the run.
        with anyio.CancelScope(shield=True), anyio.move_on_after(SHUTDOWN_GRACE_SECONDS):
            for closing in (target_id, *sorted(popups)):
                with suppress(CDPError, *CLOSED_ERRORS):
                    await client.send('Target.closeTarget', {'targetId': closing})

    async def _open_tab(self, client: CDPClient, *, new_tab: bool = False) -> CDPSession:
        """Guard every target Chrome has or opens, and return the session of this toolset's tab.

        Without `new_tab`, that is the tab Chrome started with. With it, it is a new `about:blank` tab, so toolsets
        sharing a Chrome do not drive each other's pages, and a tab a kept profile restored is not taken for this one's.
        """
        self._first_page = client.session_future()
        client.on('Target.attachedToTarget', self._attached)
        client.on('Fetch.requestPaused', self._request_paused)
        client.on('Page.javascriptDialogOpening', self._dialog_opening)
        try:
            with anyio.fail_after(SETUP_TIMEOUT_SECONDS):
                if new_tab:
                    created = await client.send('Target.createTarget', {'url': 'about:blank'})
                    target_id = created.get('targetId')
                    if not isinstance(target_id, str):
                        raise RuntimeError(f'Chrome did not open a tab: Target.createTarget returned {created!r}')
                    self._own_target_id = target_id
                # Auto-attach also attaches every target that already exists, the new tab included.
                await client.send('Target.setAutoAttach', AUTO_ATTACH)
                return await self._first_page
        except TimeoutError:
            raise RuntimeError(f'Chrome did not attach its first tab within {SETUP_TIMEOUT_SECONDS:g}s') from None

    async def _attached(self, _parent_session_id: str | None, params: dict[str, object]) -> None:
        """Pause a new target's requests for the egress guard, then let it run.

        A dedicated worker has no `Fetch` domain of its own: its requests are paused on the session of the page that
        started it. Any other target whose requests cannot be paused is never resumed, so it makes none: the guard
        fails closed.
        """
        session_id = params.get('sessionId')
        info = params.get('targetInfo')
        if self._client is None or not isinstance(session_id, str) or not is_str_keyed_dict(info):
            return
        target = AttachedTarget(target_id=str(info.get('targetId')), type=str(info.get('type')))
        self._targets[session_id] = target
        session = CDPSession(self._client, session_id)
        if target.type != 'worker':
            await session.send('Fetch.enable', FETCH_EVERY_REQUEST)
        if target.type in PAGE_TARGET_TYPES:
            await session.send('Page.enable')
            await session.send('Page.addScriptToEvaluateOnNewDocument', {'source': BLOCK_SERVICE_WORKER_REGISTRATION})
        if target.type in PAGE_TARGET_TYPES and self.user_data_dir is not None:
            # A service worker a kept profile stored can preload navigations, which `Fetch` never pauses. The bypass
            # only takes effect with the `Network` domain enabled.
            await session.send('Network.enable')
            await session.send('Network.setBypassServiceWorker', {'bypass': True})
        await session.send('Target.setAutoAttach', AUTO_ATTACH)
        await session.send('Runtime.runIfWaitingForDebugger')
        opener = info.get('openerId')
        if target.type == 'page' and self._own_target_id is not None and opener in {self._own_target_id, *self._popups}:
            self._popups.add(target.target_id)
        ours = self._own_target_id is None or target.target_id == self._own_target_id
        if target.type == 'page' and ours and self._first_page is not None and not self._first_page.done():
            self._first_page.set_result(session)

    async def _request_paused(self, session_id: str | None, params: dict[str, object]) -> None:
        """Let a paused request through, or fail it, as the egress policy decides."""
        request_id = params.get('requestId')
        request = params.get('request')
        if self._client is None or session_id is None or not isinstance(request_id, str):
            return
        if not is_str_keyed_dict(request):
            return
        resource_type = str(params.get('resourceType', 'other')).lower()
        target = self._targets.get(session_id)
        top_level = target is not None and target.type == 'page' and params.get('frameId') == target.target_id
        egress = EgressRequest(
            url=str(request.get('url')),
            kind=request_kind(resource_type, is_navigation=resource_type == 'document', top_level=top_level),
            resource_type=resource_type,
            method=str(request.get('method', 'GET')),
            top_level=top_level,
        )
        session = CDPSession(self._client, session_id)
        if await refusal_reason(self.policy, egress) is None:
            await session.send('Fetch.continueRequest', {'requestId': request_id})
        else:
            await session.send('Fetch.failRequest', {'requestId': request_id, 'errorReason': 'BlockedByClient'})

    async def _dialog_opening(self, session_id: str | None, params: dict[str, object]) -> None:
        """Dismiss a dialog, which would otherwise block the page until something answers it.

        A `beforeunload` prompt is accepted instead, so the navigation that raised it goes through. While
        `browser_drive` is running on the tab, its driver answers instead.
        """
        if self._client is None or session_id is None:
            return
        if self._active_driver is not None and session_id == self._active_driver.tab.session_id:
            await self._active_driver.handle_dialog(session_id, params)
            return
        accept = params.get('type') == 'beforeunload'
        await self._client.send('Page.handleJavaScriptDialog', {'accept': accept}, session_id)

    async def browser_cdp(
        self,
        method: str,
        params: dict[str, object] | None = None,
        wait_for_event: str | None = None,
        timeout: Annotated[float, Field(gt=0)] = DEFAULT_TIMEOUT_SECONDS,
        headless: bool | None = None,
        keep_open: bool = False,
    ) -> object:
        r"""Send one Chrome DevTools Protocol command to the open tab and return its result.

        Only commands for reading and interacting with the page are allowed, and `Page.navigate` only
        opens `http://` and `https://` URLs.

        Examples:
            `browser_cdp(method='Page.navigate', params={'url': url}, wait_for_event='Page.loadEventFired')`
            `browser_cdp(method='Runtime.evaluate', params={'expression': 'document.title', 'returnByValue': True})`
            `browser_cdp(method='Input.dispatchMouseEvent', params={'type': 'mousePressed', 'x': 10, 'y': 20,
            'button': 'left', 'clickCount': 1})`
            `browser_cdp(method='Input.dispatchKeyEvent', params={'type': 'keyDown', 'key': 'Enter', 'text': '\r'})`

        Args:
            method: A CDP command, e.g. `'Runtime.evaluate'`.
            params: The command's parameters.
            wait_for_event: A CDP event, e.g. `'Page.loadEventFired'`, to wait for after sending the command.
                The return value is then `{'result': <command result>, 'event': <event params>}`.
            timeout: Seconds to wait for the command and, when given, `wait_for_event`.
            headless: `False` to show the browser in a window, `True` to hide it; switching restarts the browser.
            keep_open: Leave the browser open when this run ends, so the user can use it.
        """
        params = params or {}
        if method not in self.allowed_methods:
            raise ModelRetry(f'{method} is not allowed, allowed commands: {", ".join(sorted(self.allowed_methods))}')
        if (
            self._event_domains is not None
            and wait_for_event is not None
            and wait_for_event.split('.', 1)[0] not in self._event_domains
        ):
            raise ModelRetry(
                f'{wait_for_event} is not allowed: wait only for events of {", ".join(sorted(self._event_domains))}'
            )
        if method == 'Page.navigate':
            await self._check_navigation(str(params.get('url')))
        self._check_window(headless, keep_open)
        # `browser_drive` needs the tab to itself, a `headless` switch restarts Chrome under every call using it, and
        # runs sharing an `'agent'` tab must not interleave commands, so only without any do concurrent calls go through.
        exclusive = self.driver is not None or self.allow_headless_override or self.session_scope == 'agent'
        async with self._tab_lock if exclusive else nullcontext():
            tab = await self._ensure_tab(headless, keep_open)
            result, event_params = await self._send(tab, method, params, wait_for_event, timeout)
        if method == 'Page.captureScreenshot':
            return screenshot_return(result, params)
        return result if wait_for_event is None else {'result': result, 'event': event_params}

    async def _send(
        self, tab: CDPSession, method: str, params: dict[str, object], wait_for_event: str | None, timeout: float
    ) -> tuple[dict[str, object], dict[str, object] | None]:
        """Send one command, and wait for `wait_for_event` when given, turning failures into `ModelRetry`."""
        event = tab.wait_for_event(wait_for_event) if wait_for_event is not None else None
        result: dict[str, object] | None = None
        event_params: dict[str, object] | None = None
        try:
            with anyio.fail_after(timeout):
                result = await tab.send(method, params)
                if event is not None:
                    event_params = await event
        except TimeoutError:
            if result is None:
                await tab.stop_script(SETUP_TIMEOUT_SECONDS)
                raise ModelRetry(
                    f'{method} did not answer within {timeout:g}s, so the page script was stopped; '
                    'try a simpler command or a longer timeout'
                ) from None
            raise ModelRetry(
                f'Timed out after {timeout:g}s waiting for {wait_for_event!r}; the command returned {result!r}'
            ) from None
        except CDPError as e:
            raise ModelRetry(str(e)) from None
        finally:
            if event is not None:
                event.cancel()
        return result, event_params

    async def browser_drive(
        self,
        ctx: RunContext[AgentDepsT],
        goal: str,
        url: str | None = None,
        max_steps: Annotated[int | None, Field(ge=MIN_STEPS, le=MAX_STEPS)] = None,
        headless: bool | None = None,
        keep_open: bool = False,
    ) -> str:
        """Drive the browser toward a goal, a step at a time, with a decision model picking each action.

        Opens `url` when given, then clicks, types, selects or scrolls until the goal is reached, the driver gets
        stuck, or `max_steps` actions have been taken. Returns the steps taken and the resulting page text.

        Args:
            ctx: The run context.
            goal: What to accomplish on the page.
            url: An `http://` or `https://` URL to open before driving.
            max_steps: The most browser actions to take, up to the driver's configured limit, which is the default.
            headless: `False` to show the browser in a window, `True` to hide it; switching restarts the browser.
            keep_open: Leave the browser open when this run ends, so the user can use it.
        """
        assert self.driver is not None
        if url is not None:
            await self._check_navigation(url)
        self._check_window(headless, keep_open)
        async with self._tab_lock:
            tab = await self._ensure_tab(headless, keep_open)
            assert self._client is not None
            runner = PageDriver(config=self.driver, tab=tab, client=self._client, ctx=ctx, goal=goal)
            self._active_driver = runner
            try:
                if isinstance(tab, OverlaySession):
                    with tab.shown_for(DRIVER_OVERLAY_DELAY):
                        return await runner.run(url=url, max_steps=max_steps)
                return await runner.run(url=url, max_steps=max_steps)
            finally:
                self._active_driver = None

    def _check_window(self, headless: bool | None, keep_open: bool) -> None:
        """Refuse `headless` and `keep_open` unless allowed, as the schema leaves them out."""
        if headless is not None and not self.allow_headless_override:
            raise ModelRetry('`headless` cannot be set on this browser: leave it out of the call.')
        if keep_open and not self.allow_keep_open:
            raise ModelRetry('`keep_open` cannot be set on this browser: leave it out of the call.')

    async def _check_navigation(self, url: str) -> None:
        """Refuse a navigation before it is sent, so the model learns why rather than reading a network error."""
        if (reason := await self._navigation_refusal(url)) is not None:
            raise ModelRetry(reason)

    async def _navigation_refusal(self, url: str) -> str | None:
        """Why opening `url` is refused, or `None` if it may be opened."""
        try:
            scheme = urlparse(url).scheme
        except ValueError:
            return f'{url!r} is not a valid URL'
        if scheme not in ('http', 'https'):
            return f'Only http and https URLs can be opened, got {url!r}'
        if (reason := await refusal_reason(self.policy, EgressRequest(url=url, kind='navigation'))) is not None:
            return f'{url!r} is refused by the egress policy: {reason}'
        return None
