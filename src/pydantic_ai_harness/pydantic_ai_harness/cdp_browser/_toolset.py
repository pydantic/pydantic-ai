"""The `browser_cdp` tool, and the per-run Chrome behind it."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import json
import ntpath
import os
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AsyncExitStack, nullcontext, suppress
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Annotated, Literal, Self, TypeAlias
from urllib.parse import urlparse

import anyio
from pydantic import Field

from pydantic_ai import RunContext
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.messages import BinaryContent, ToolReturn
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.workspaces import host_realpath
from pydantic_ai_harness._browser_egress import (
    DEFAULT_ALLOWLIST_REACH,
    DESKTOP_APP_BLOCK,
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
from pydantic_ai_harness.cdp_browser._driver import DRIVER_WORLD, PageDriver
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

GUARD_PREFERENCES: dict[str, object] = {'net': {'network_prediction_options': 2}, **DESKTOP_APP_BLOCK}
"""Profile preferences `CDPBrowser` always launches with, so Chrome matches the egress policy.

`chrome-headless-shell` does not read them.
"""


ALLOW_EVERYTHING = EgressPolicy(block_private_addresses=False)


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


KEPT_PROFILE_ARGS = ('--disable-extensions', '--disable-quic', '--profile-directory=Default')
"""Chrome flags added on a kept profile: an extension installed there could set a proxy that wins over `--proxy-server`,
a saved `Alt-Svc` host could be reached over QUIC with no request for the egress guard to check, and Chrome would open
the sub-profile it used last, which may not be the one `GUARD_PREFERENCES` are written to."""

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

REMOVE_WEBRTC = 'delete self.RTCPeerConnection; delete self.webkitRTCPeerConnection;'
"""Takes WebRTC from pages, since neither `Fetch` interception nor the proxies see its traffic. Workers don't have it."""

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


UserDataDirFunc: TypeAlias = Callable[[RunContext[AgentDepsT]], str | Path | Awaitable[str | Path]]
AllowedDomainsFunc: TypeAlias = Callable[[RunContext[AgentDepsT]], list[str] | Awaitable[list[str]]]
EgressPolicyFunc: TypeAlias = Callable[[RunContext[AgentDepsT]], EgressPolicy | Awaitable[EgressPolicy]]


async def call_resolver(resolver: Callable[[RunContext[AgentDepsT]], object], ctx: RunContext[AgentDepsT]) -> object:
    result = resolver(ctx)
    return await result if inspect.isawaitable(result) else result


def reject_per_run_callables_in_agent_scope(fields: str) -> None:
    raise UserError(
        "session_scope='agent' shares one Chrome across runs and cannot be combined with per-run callable "
        f"configuration ({fields}); use session_scope='run' instead."
    )


def _validate_user_data_dir(raw: object) -> Path:
    if isinstance(raw, str):
        if not raw.strip():
            raise UserError('`user_data_dir` callable must return a non-empty str or Path, got an empty string.')
        path = Path(raw)
        if path == Path():
            raise UserError('`user_data_dir` callable must return a non-empty str or Path, got current directory.')
        return path
    if isinstance(raw, Path):
        if raw == Path():
            raise UserError('`user_data_dir` callable must return a non-empty str or Path, got an empty Path.')
        return raw
    got = 'None' if raw is None else type(raw).__name__
    raise UserError(f'`user_data_dir` callable must return a str or Path, got {got}.')


def _validate_policy(raw: object) -> EgressPolicy:
    if not isinstance(raw, EgressPolicy):
        got = 'None' if raw is None else type(raw).__name__
        raise UserError(f'`policy` callable must return an EgressPolicy, got {got}.')
    return raw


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
        chrome_path: str | None = None,
        chrome_sandbox: bool = True,
        user_data_dir: str | Path | UserDataDirFunc[AgentDepsT] | None = None,
        extra_args: Sequence[str] = (),
        allowed_methods: Sequence[str] = DEFAULT_ALLOWED_CDP_METHODS,
        policy: EgressPolicy | EgressPolicyFunc[AgentDepsT] | None = None,
        overlay: bool = False,
        driver: CDPDriver | None = None,
        session_scope: Literal['run', 'agent'] = 'run',
        id: str | None = None,
    ):
        user_data_dir_resolver: UserDataDirFunc[AgentDepsT] | None = None
        if user_data_dir is not None and not isinstance(user_data_dir, str | Path):
            user_data_dir_resolver = user_data_dir
            user_data_dir = None

        policy_resolver: EgressPolicyFunc[AgentDepsT] | None = None
        unresolved_policy: EgressPolicy | None = None
        if policy is not None and not isinstance(policy, EgressPolicy):
            policy_resolver = policy
            unresolved_policy = EgressPolicy(allowed_domains=[])
            policy = unresolved_policy

        if session_scope == 'agent' and (user_data_dir_resolver is not None or policy_resolver is not None):
            reject_per_run_callables_in_agent_scope('user_data_dir or policy')

        self._user_data_dir_resolver = user_data_dir_resolver
        self._policy_resolver = policy_resolver
        self._unresolved_policy = unresolved_policy
        self._resolved: bool = user_data_dir_resolver is None and policy_resolver is None
        self._run_ctx: RunContext[AgentDepsT] | None = None
        self.user_data_dir = user_data_dir
        self.policy = policy if policy is not None else EgressPolicy()
        # CDP mistakes are common and cheap to correct, so allow a few in a row
        super().__init__(id=id, instructions=self._describe_tool, max_retries=3)
        self.headless = headless
        self.chrome_path = chrome_path
        self.chrome_sandbox = chrome_sandbox
        self.extra_args = check_extra_args(extra_args)
        self.allowed_methods = frozenset(allowed_methods)
        # A kept profile's pages have `Network` enabled (see `_attached`), whose events carry request headers, cookies
        # included, so the model then waits only for events of the domains it may send commands to.
        self._event_domains = self._compute_event_domains()
        self._lazy = False
        self.overlay = overlay
        self.driver = driver
        self.session_scope: Literal['run', 'agent'] = session_scope
        self.add_function(self.browser_cdp, takes_ctx=False, name='browser_cdp')
        if driver is not None:
            self.add_function(self.browser_drive, takes_ctx=True, name='browser_drive')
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
        self._closed = False

    @property
    def _needs_policy_resolution(self) -> bool:
        return self._policy_resolver is not None and self.policy is self._unresolved_policy

    @property
    def _needs_user_data_dir_resolution(self) -> bool:
        return self._user_data_dir_resolver is not None and not self._resolved and self.user_data_dir is None

    def _compute_event_domains(self) -> frozenset[str] | None:
        return (
            None
            if self.user_data_dir is None
            else frozenset(method.split('.', 1)[0] for method in self.allowed_methods)
        )

    def _describe_tool(self) -> str:
        """The tool's instructions, read from the policy on each request so they name the hosts the guard allows.

        Deferred toolsets with a callable policy keep the fixed generic notice across the entire run so resolving the
        policy on the first browser tool call does not invalidate the prompt cache mid-run.
        """
        if self._needs_policy_resolution or (self._lazy and self._policy_resolver is not None):
            reach = 'Hosts the browser may reach'
            hosts = 'determined by the per-run egress policy'
        else:
            default = self.policy.allowlist_reach == DEFAULT_ALLOWLIST_REACH
            reach = DEFAULT_REACH if default else 'Hosts the browser may reach'
            hosts = self.policy.describe()
        instructions = INSTRUCTIONS.format(reach=reach, hosts=hosts)
        return instructions if self.driver is None else instructions + DRIVE_INSTRUCTIONS

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> CDPBrowserToolset[AgentDepsT]:
        """Give each run a fresh toolset, so concurrent runs never share a browser, except in `'agent'` scope."""
        if self._closed:
            raise RuntimeError('`CDPBrowserToolset` is closed: `aclose()` was called, so it starts no other Chrome')
        if self.session_scope == 'agent':
            return self
        toolset = CDPBrowserToolset[AgentDepsT](
            headless=self.headless,
            chrome_path=self.chrome_path,
            chrome_sandbox=self.chrome_sandbox,
            user_data_dir=(
                self._user_data_dir_resolver if self._needs_user_data_dir_resolution else self.user_data_dir
            ),
            extra_args=self.extra_args,
            allowed_methods=tuple(self.allowed_methods),
            policy=self._policy_resolver if self._needs_policy_resolution else self.policy,
            overlay=self.overlay,
            driver=self.driver,
            id=self.id,
        )
        toolset._lazy = self._lazy
        toolset._run_ctx = ctx
        return toolset

    async def _ensure_resolved(self) -> None:
        """Resolve per-run callable configuration once under `_start_lock`."""
        if self._resolved:
            return
        if self._entered == 0:
            raise RuntimeError('`CDPBrowserToolset` must be entered (by an agent run) before its tool is called')
        async with self._start_lock:
            await self._resolve_locked()

    async def _resolve_locked(self) -> None:
        """Resolve per-run callables; caller must hold `_start_lock`. Never caches failures."""
        if self._resolved:
            return
        needs_dir = self._needs_user_data_dir_resolution
        needs_policy = self._needs_policy_resolution
        if not needs_dir and not needs_policy:
            self._event_domains = self._compute_event_domains()
            self._resolved = True
            return
        if self._run_ctx is None:
            raise RuntimeError(
                '`CDPBrowserToolset` with per-run callable configuration requires `for_run(ctx)` before use'
            )
        resolved_user_data_dir = self.user_data_dir
        if needs_dir:
            assert self._user_data_dir_resolver is not None
            resolved_user_data_dir = _validate_user_data_dir(
                await call_resolver(self._user_data_dir_resolver, self._run_ctx)
            )
        resolved_policy = self.policy
        if needs_policy:
            assert self._policy_resolver is not None
            resolved_policy = _validate_policy(await call_resolver(self._policy_resolver, self._run_ctx))
        self.user_data_dir = resolved_user_data_dir
        self.policy = resolved_policy
        self._event_domains = self._compute_event_domains()
        self._resolved = True

    async def _start(self) -> None:
        await self._resolve_locked()
        stack = AsyncExitStack()
        try:
            socket_port = await stack.enter_async_context(socks_proxy(self.policy))
            # Chrome opens no WebTransport connection when `https` has a proxy, so one runs for any enforced policy.
            http_policy = PRIVATE_ADDRESS_BLOCK if self.policy.block_private_addresses else ALLOW_EVERYTHING
            http_port = await stack.enter_async_context(socks_proxy(http_policy)) if self.policy.enforced() else None
            self._client, attached = await stack.enter_async_context(
                connect_or_launch_chrome(
                    extra_args=[
                        *proxy_args(socket_port, http_port),
                        *GUARD_ARGS,
                        *(KEPT_PROFILE_ARGS if self.user_data_dir is not None else ()),
                        *self.extra_args,
                    ],
                    preferences=GUARD_PREFERENCES,
                    headless=self.headless,
                    chrome_path=self.chrome_path,
                    sandbox=self.chrome_sandbox,
                    user_data_dir=self.user_data_dir,
                    # A window shares the desktop clipboard, so a headless run does not take one over either.
                    owner=json.dumps(
                        {
                            'egress': egress_owner(self.policy),
                            'sandbox': self.chrome_sandbox,
                            'headless': self.headless,
                            # A flag such as `--disable-web-security` weakens the browser for every run in it. Only a
                            # digest is kept, since a flag's value can be a secret.
                            'extra_args': hashlib.sha256(json.dumps(self.extra_args).encode()).hexdigest(),
                        }
                    ),
                )
            )
            # On a kept profile, Chrome can also open tabs the profile saved, so the run takes a tab of its own.
            tab = await self._open_tab(self._client, new_tab=attached or self.user_data_dir is not None)
            if self.overlay:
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

    async def _ensure_tab(self) -> CDPSession:
        if self._open():
            assert self._tab is not None
            return self._tab
        if self._entered == 0:
            raise RuntimeError('`CDPBrowserToolset` must be entered (by an agent run) before its tool is called')
        async with self._start_lock:
            if not self._open():
                exited = self._exit_stack is not None
                if exited and self.session_scope == 'run':
                    raise ConnectionError('Chrome DevTools connection closed')
                # In `'agent'` scope a Chrome that exited is replaced rather than left failing every later run.
                await self._close_browser()
                try:
                    await self._start()
                except (OSError, RuntimeError) as e:
                    raise ModelRetry(f'Could not start Chrome: {e}') from None
                if exited:
                    gone = (
                        'page and history are' if self.user_data_dir is not None else 'page, history and sign-ins are'
                    )
                    raise ModelRetry(f'Chrome exited and was relaunched: the previous {gone} gone, so navigate again')
            assert self._tab is not None
            return self._tab

    async def __aenter__(self) -> Self:
        # Under the lock, so concurrent runs of an `'agent'`-scoped toolset start one Chrome.
        # An unresolved prototype toolset (entered via `async with agent:` before `for_run(ctx)`)
        # stays unstarted; only the per-run copy returned by `for_run(ctx)` resolves and launches Chrome.
        async with self._start_lock:
            if self._closed:
                raise RuntimeError('`CDPBrowserToolset` is closed: `aclose()` was called, so it starts no other Chrome')
            if (
                self._entered == 0
                and not self._lazy
                and self._exit_stack is None
                and (
                    not (self._needs_user_data_dir_resolution or self._needs_policy_resolution)
                    or self._run_ctx is not None
                )
            ):
                await self._start()
            self._entered += 1
        return self

    async def __aexit__(self, *args: object) -> bool | None:
        self._entered -= 1
        if self._entered == 0 and (self.session_scope == 'run' or self._closed):
            await self._close_browser()
        return None

    async def aclose(self) -> None:
        """Close the toolset for good: a later run raises instead of starting Chrome.

        Runs already in progress keep the browser, and the last of them to end closes it.
        """
        async with self._start_lock:
            self._closed = True
            if self._entered == 0:
                await self._close_browser()

    async def _close_browser(self) -> None:
        stack, self._exit_stack = self._exit_stack, None
        await self._close_own_tab()
        self._tab = None
        try:
            if stack is not None:
                # Its events are still handled while it closes: a launching run waits there for the runs attached to
                # its Chrome, whose requests and new targets its sessions pause too.
                await stack.aclose()
        finally:
            self._client = None
            self._targets.clear()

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
            if self.policy.enforced():
                script: dict[str, object] = {'source': REMOVE_WEBRTC, 'runImmediately': True}
                await session.send('Page.addScriptToEvaluateOnNewDocument', script)
                # Each JavaScript world has its own globals, and the model can evaluate in the driver's.
                await session.send('Page.addScriptToEvaluateOnNewDocument', {**script, 'worldName': DRIVER_WORLD})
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
        """
        params = params or {}
        if method not in self.allowed_methods:
            raise ModelRetry(f'{method} is not allowed, allowed commands: {", ".join(sorted(self.allowed_methods))}')
        await self._ensure_resolved()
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
        # `browser_drive` needs the tab to itself, and runs sharing an `'agent'` tab must not interleave commands.
        serial = self.driver is not None or self.session_scope == 'agent'
        tab = await self._ensure_tab()
        async with self._tab_lock if serial else nullcontext():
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
    ) -> str:
        """Drive the browser toward a goal, a step at a time, with a decision model picking each action.

        Opens `url` when given, then clicks, types, selects or scrolls until the goal is reached, the driver gets
        stuck, or `max_steps` actions have been taken. Returns the steps taken and the resulting page text.

        Args:
            ctx: The run context.
            goal: What to accomplish on the page.
            url: An `http://` or `https://` URL to open before driving.
            max_steps: The most browser actions to take, up to the driver's configured limit, which is the default.
        """
        assert self.driver is not None
        await self._ensure_resolved()
        if url is not None:
            await self._check_navigation(url)
        tab = await self._ensure_tab()
        async with self._tab_lock:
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

    async def _check_navigation(self, url: str) -> None:
        """Refuse a navigation before it is sent, so the model learns why rather than reading a network error."""
        try:
            scheme = urlparse(url).scheme
        except ValueError:
            raise ModelRetry(f'{url!r} is not a valid URL') from None
        if scheme not in ('http', 'https'):
            raise ModelRetry(f'Only http and https URLs can be opened, got {url!r}')
        if (reason := await refusal_reason(self.policy, EgressRequest(url=url, kind='navigation'))) is not None:
            raise ModelRetry(f'{url!r} is refused by the egress policy: {reason}')
