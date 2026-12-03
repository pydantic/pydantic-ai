"""The `browser_cdp` tool, and the per-run Chrome behind it."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass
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
from pydantic_ai_harness._browser_egress import (
    DEFAULT_ALLOWLIST_REACH,
    EgressPolicy,
    EgressRequest,
    refusal_reason,
    request_kind,
)
from pydantic_ai_harness._typeguards import is_str_keyed_dict
from pydantic_ai_harness.cdp_browser._client import (
    CDPClient,
    CDPError,
    CDPSession,
    attach_chrome,
    connect_or_launch_chrome,
    launch_chrome,
)
from pydantic_ai_harness.cdp_browser._driver import MAX_STEPS, MIN_STEPS, CDPDriver, PageDriver
from pydantic_ai_harness.cdp_browser._extension import attach_extension
from pydantic_ai_harness.cdp_browser._overlay import DRIVER_OVERLAY_DELAY, STAGING_INSTRUCTIONS, OverlaySession
from pydantic_ai_harness.cdp_browser._websocket_proxy import proxy_args, websocket_proxy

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
`Network.*` (which could lift the egress guard), and `DOM.setFileInputFiles` and `Input.dispatchDragEvent` (which
take host file paths).
"""

CDPUrl: TypeAlias = str | Callable[[RunContext[AgentDepsT]], str | Awaitable[str]]
"""A CDP endpoint to attach to, or a function of the run context, sync or async, that returns one."""

CDPContext: TypeAlias = Literal['new', 'default']
"""Where the tab opens in a browser reached over `cdp_url`: a browser context of its own, or the default one."""

DEFAULT_TIMEOUT_SECONDS = 30.0
"""How long one `browser_cdp` call waits for its command and its awaited event, unless the model passes `timeout`."""

SETUP_TIMEOUT_SECONDS = 10.0
"""How long Chrome gets to attach its first tab once it is running."""

GUARD_ARGS = ('--disable-features=FedCm',)
"""Chrome flags `CDPBrowser` always launches with."""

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
Pass `headless=False` to launch a visible browser window, and `keep_open=True` to leave Chrome open after your turn
ends (e.g. so the user can sign in or interact with the page; the next turn will re-attach automatically).
{reach}: {hosts}. A refused request fails with `net::ERR_BLOCKED_BY_CLIENT`.\
"""

DRIVER_INSTRUCTIONS_ADDENDUM = """\

A fast browser driver is also available via the `drive` tool: pass a clear goal (and optional starting `url`) to
navigate, click, fill forms, and interact with the page automatically without sending raw CDP commands one by one.
Use `drive` for interactive browsing tasks, and `browser_cdp` when you need exact JS extraction, screenshots, or
fine-grained control.\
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
    """A toolset with one `browser_cdp` tool, which sends CDP commands to a Chrome tab.

    Each run gets its own throwaway Chrome, launched when the run starts and closed when it ends. Every request
    any of its targets makes is paused until `policy` allows or refuses it.

    With `cdp_url`, each run instead attaches to a Chrome that is already running, opens a tab in the browser
    context `cdp_context` names, and disconnects when the run ends. With `extension`, the Chrome is the one the
    Pydantic AI Browser Control extension is loaded in, and the tab opens in its default context.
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
        overlay: bool | None = None,
        cdp_url: CDPUrl[AgentDepsT] | None = None,
        cdp_context: CDPContext = 'new',
        extension: bool = False,
        allowed_methods: Sequence[str] = DEFAULT_ALLOWED_CDP_METHODS,
        policy: EgressPolicy | None = None,
        driver: CDPDriver | None = None,
        id: str | None = None,
    ):
        self.policy = policy if policy is not None else EgressPolicy()
        # CDP mistakes are common and cheap to correct, so allow a few in a row
        super().__init__(id=id, instructions=self._describe_tool, max_retries=3)
        self.headless = headless
        self.allow_headless_override = allow_headless_override
        self.allow_keep_open = allow_keep_open
        self.chrome_path = chrome_path
        self.chrome_sandbox = chrome_sandbox
        self.user_data_dir = user_data_dir
        self.extra_args = tuple(extra_args)
        self.overlay = overlay
        self.cdp_url = cdp_url
        self.cdp_context: CDPContext = cdp_context
        self.extension = extension
        self.allowed_methods = frozenset(allowed_methods)
        self.driver = driver
        self._lazy = False
        self.add_function(self.browser_cdp, takes_ctx=False, name='browser_cdp')
        if driver is not None:
            self.add_function(self.drive, takes_ctx=True, name='drive')
        self._exit_stack: AsyncExitStack | None = None
        self._entered = 0
        self._client: CDPClient | None = None
        self._tab: CDPSession | None = None
        self._first_page: asyncio.Future[CDPSession] | None = None
        self._wanted_target_id: str | None = None
        self._owned_target_id: str | None = None
        self._context_id: str | None = None
        self._run_ctx: RunContext[AgentDepsT] | None = None
        self._endpoint: str | None = None
        self._targets: dict[str, AttachedTarget] = {}
        self._start_lock = anyio.Lock()
        self._drive_lock = anyio.Lock()
        self._active_driver: PageDriver | None = None
        self._keep_open = False
        self._effective_headless = headless

    def _describe_tool(self) -> str:
        """The tool's instructions, read from the policy on each request so they name the hosts the guard allows."""
        default = self.policy.allowlist_reach == DEFAULT_ALLOWLIST_REACH
        reach = DEFAULT_REACH if default else 'Hosts the browser may reach'
        text = INSTRUCTIONS.format(reach=reach, hosts=self.policy.describe())
        if self.driver is not None:
            text += DRIVER_INSTRUCTIONS_ADDENDUM
        # The overlay stages clicks. A run can turn it on by going headed, so the configuration decides, not the run.
        if self.overlay or (self.overlay is None and (not self.headless or self.allow_headless_override)):
            text += STAGING_INSTRUCTIONS
        return text

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> CDPBrowserToolset[AgentDepsT]:
        """Give each run a fresh toolset, so concurrent runs never share a browser."""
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
            driver=self.driver,
            overlay=self.overlay,
            cdp_url=self.cdp_url,
            cdp_context=self.cdp_context,
            extension=self.extension,
            id=self.id,
        )
        toolset._lazy = self._lazy
        toolset._run_ctx = ctx
        return toolset

    async def _resolve_endpoint(self) -> str | None:
        """Return the run's CDP endpoint, calling a `cdp_url` function once and reusing its answer for the run.

        Kept apart from connecting, so an exception the function raises ends the run instead of becoming a retry
        that would call it, and provision a browser, again.
        """
        if self._endpoint is None and self.cdp_url is not None:
            if isinstance(self.cdp_url, str):
                self._endpoint = self.cdp_url
            else:
                if self._run_ctx is None:
                    raise UserError('A `cdp_url` function needs a run context: use the toolset through an agent run.')
                endpoint = self.cdp_url(self._run_ctx)
                self._endpoint = await endpoint if isinstance(endpoint, Awaitable) else endpoint
        return self._endpoint

    async def _start(self, *, headless: bool | None = None, attach: bool = True) -> None:
        effective_headless = self.headless if headless is None else headless
        self._effective_headless = effective_headless
        endpoint = await self._resolve_endpoint()
        stack = AsyncExitStack()
        try:
            if self.extension:
                # The extension cannot create a browser context, so the tab opens in the default one.
                self._client = await stack.enter_async_context(attach_extension())
                tab = await self._open_tab(self._client, create_tab=True)
            elif endpoint is not None:
                self._client = await stack.enter_async_context(attach_chrome(endpoint))
                tab = await self._open_tab(self._client, create_tab=True, new_context=self.cdp_context != 'default')
            else:
                tab = await self._launch(stack, effective_headless, attach)
            use_overlay = (not effective_headless) if self.overlay is None else self.overlay
            if use_overlay:
                overlay_tab = OverlaySession(tab)
                await overlay_tab.install()
                tab = overlay_tab
            self._tab = tab
        except BaseException:
            await stack.aclose()
            raise
        self._exit_stack = stack

    async def _launch(self, stack: AsyncExitStack, headless: bool, attach: bool) -> CDPSession:
        """Launch Chrome behind the WebSocket proxy, or attach to the one already running on `user_data_dir`."""
        proxy_port = await stack.enter_async_context(websocket_proxy(self.policy))
        if attach:
            self._client, attached = await stack.enter_async_context(
                connect_or_launch_chrome(
                    extra_args=[*proxy_args(proxy_port), *GUARD_ARGS, *self.extra_args],
                    headless=headless,
                    chrome_path=self.chrome_path,
                    sandbox=self.chrome_sandbox,
                    user_data_dir=self.user_data_dir,
                    keep_open=lambda: self._keep_open,
                )
            )
        else:
            self._client = await stack.enter_async_context(
                launch_chrome(
                    extra_args=[*proxy_args(proxy_port), *GUARD_ARGS, *self.extra_args],
                    headless=headless,
                    chrome_path=self.chrome_path,
                    sandbox=self.chrome_sandbox,
                    user_data_dir=self.user_data_dir,
                    keep_open=lambda: self._keep_open,
                )
            )
            attached = False
        return await self._open_tab(self._client, create_tab=attached)

    async def _restart_with_headless(self, headless: bool) -> None:
        """Close the current Chrome instance and relaunch with the requested `headless` mode."""
        stack, self._exit_stack = self._exit_stack, None
        self._client, self._tab, self._owned_target_id, self._wanted_target_id = None, None, None, None
        self._context_id = None
        self._targets.clear()
        prev_keep = self._keep_open
        self._keep_open = False
        assert stack is not None
        await stack.aclose()
        self._keep_open = prev_keep
        await self._start(headless=headless, attach=False)

    async def _ensure_tab(self, *, headless: bool | None = None) -> CDPSession:
        if headless is not None and headless != self.headless and not self.allow_headless_override:
            raise ModelRetry('headless override is disabled on this CDPBrowser capability')
        if self._tab is not None and (headless is None or headless == self._effective_headless):
            return self._tab
        if self._entered == 0:
            raise RuntimeError('`CDPBrowserToolset` must be entered (by an agent run) before its tool is called')
        await self._resolve_endpoint()
        async with self._start_lock:
            try:
                if self._tab is None:
                    await self._start(headless=headless)
                elif headless is not None and headless != self._effective_headless:  # pragma: no branch
                    await self._restart_with_headless(headless)
            except (OSError, RuntimeError) as e:
                raise ModelRetry(f'Could not start Chrome: {e}') from None
            assert self._tab is not None
            return self._tab

    async def __aenter__(self) -> Self:
        if self._entered == 0 and not self._lazy:
            await self._start()
        self._entered += 1
        return self

    async def __aexit__(self, *args: object) -> bool | None:
        self._entered -= 1
        if self._entered == 0 and self._exit_stack is not None:
            stack, self._exit_stack = self._exit_stack, None
            client, owned_target_id, keep_open = self._client, self._owned_target_id, self._keep_open
            context_id, self._context_id = self._context_id, None
            self._client, self._tab, self._owned_target_id, self._wanted_target_id = None, None, None, None
            self._targets.clear()
            if client is not None and owned_target_id is not None and not keep_open:
                with suppress(CDPError, OSError):
                    # Disposing the context closes its tabs, the run's own and any popup it opened.
                    if context_id is not None:
                        await client.send('Target.disposeBrowserContext', {'browserContextId': context_id})
                    else:
                        await client.send('Target.closeTarget', {'targetId': owned_target_id})
            await stack.aclose()
        return None

    async def _open_tab(self, client: CDPClient, *, create_tab: bool = False, new_context: bool = False) -> CDPSession:
        """Guard every target Chrome has or opens, and return the session of this run's tab.

        When `create_tab` is `True` (attached to an already-running Chrome), opens a fresh `about:blank` tab and
        attaches to it so parallel instances do not fight over each other's tabs.

        With `new_context`, the tab opens in a browser context of its own, with its own cookies and storage, and
        only that context's targets are guarded: the browser's other tabs are left as they are. Downloads are
        denied for the context alone. `disposeOnDetach` has Chrome drop the context if the connection is lost.
        """
        self._first_page = client.session_future()
        self._wanted_target_id = None
        self._owned_target_id = None
        self._context_id = None
        client.on('Target.attachedToTarget', self._attached)
        client.on('Fetch.requestPaused', self._request_paused)
        client.on('Page.javascriptDialogOpening', self._dialog_opening)
        try:
            with anyio.fail_after(SETUP_TIMEOUT_SECONDS):
                if create_tab:
                    new_target: dict[str, object] = {'url': 'about:blank'}
                    if new_context:
                        context = await client.send('Target.createBrowserContext', {'disposeOnDetach': True})
                        context_id = context.get('browserContextId')
                        if not isinstance(context_id, str):  # pragma: no cover
                            raise RuntimeError(f'Chrome did not return a browserContextId: {context!r}')
                        self._context_id = new_target['browserContextId'] = context_id
                        await client.send(
                            'Browser.setDownloadBehavior', {'behavior': 'deny', 'browserContextId': context_id}
                        )
                    created = await client.send('Target.createTarget', new_target)
                    target_id = created.get('targetId')
                    if not isinstance(target_id, str):  # pragma: no cover
                        raise RuntimeError(f'Chrome did not return a targetId from Target.createTarget: {created!r}')
                    self._wanted_target_id = target_id
                    self._owned_target_id = target_id
                    await client.send('Target.setAutoAttach', AUTO_ATTACH)
                    await client.send('Target.attachToTarget', {'targetId': target_id, 'flatten': True})
                else:
                    await client.send('Target.setAutoAttach', AUTO_ATTACH)
                return await self._first_page
        except TimeoutError:
            raise RuntimeError(f'Chrome did not attach its first tab within {SETUP_TIMEOUT_SECONDS:g}s') from None

    async def _attached(self, parent_session_id: str | None, params: dict[str, object]) -> None:
        """Pause a new target's requests for the egress guard, then let it run.

        A dedicated worker has no `Fetch` domain of its own: its requests are paused on the session of the page that
        started it. Any other target whose requests cannot be paused is never resumed, so it makes none: the guard
        fails closed.

        A top-level target that names a browser context other than the run's own belongs to someone else: it is
        resumed and detached from, untouched. One that names none is guarded. A child target is in its parent's
        context, so it is never one of those.
        """
        session_id = params.get('sessionId')
        info = params.get('targetInfo')
        if self._client is None or not isinstance(session_id, str) or not is_str_keyed_dict(info):
            return
        context_id = info.get('browserContextId')
        foreign = self._context_id is not None and isinstance(context_id, str) and context_id != self._context_id
        if parent_session_id is None and foreign:
            await self._client.send('Runtime.runIfWaitingForDebugger', session_id=session_id)
            await self._client.send('Target.detachFromTarget', {'sessionId': session_id})
            return
        target = AttachedTarget(target_id=str(info.get('targetId')), type=str(info.get('type')))
        self._targets[session_id] = target
        session = CDPSession(self._client, session_id)
        if target.type != 'worker':
            await session.send('Fetch.enable', FETCH_EVERY_REQUEST)
        if target.type in PAGE_TARGET_TYPES:
            await session.send('Page.enable')
            await session.send('Page.addScriptToEvaluateOnNewDocument', {'source': BLOCK_SERVICE_WORKER_REGISTRATION})
        await session.send('Target.setAutoAttach', AUTO_ATTACH)
        await session.send('Runtime.runIfWaitingForDebugger')
        matches_wanted = self._wanted_target_id is None or target.target_id == self._wanted_target_id
        if target.type == 'page' and matches_wanted and self._first_page is not None and not self._first_page.done():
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
        """Dismiss a dialog, or let the active `PageDriver` answer it while `drive` is running.

        A `beforeunload` prompt is accepted by default, so the navigation that raised it goes through.
        """
        if self._client is None or session_id is None:
            return
        if self._active_driver is not None and session_id == self._active_driver.tab.session_id:
            await self._active_driver.handle_dialog(session_id, params)
            return
        accept = params.get('type') == 'beforeunload'
        await self._client.send('Page.handleJavaScriptDialog', {'accept': accept}, session_id)

    async def drive(
        self,
        ctx: RunContext[AgentDepsT],
        goal: str,
        url: str | None = None,
        max_steps: Annotated[int | None, Field(ge=MIN_STEPS, le=MAX_STEPS)] = None,
        headless: bool | None = None,
        keep_open: bool = False,
    ) -> str:
        """Drive the browser toward a high-level goal using a fast decision model.

        Navigates to `url` (when given), inspects interactive controls on the page, and clicks,
        types, selects, or scrolls step by step until the goal is reached, the driver gets stuck,
        or `max_steps` is reached. Returns a summary of the actions taken and the resulting page text.

        Args:
            ctx: The outer agent run context (for usage accounting and fallback text/tiebreak model).
            goal: A clear description of what to accomplish on the page.
            url: Optional `http://` or `https://` URL to open before driving.
            max_steps: Maximum number of browser actions to take (defaults to the driver's configured limit).
            headless: Override headless mode (`False` to open a visible browser window, `True` for headless).
            keep_open: Leave Chrome open after this agent run finishes (e.g. so the user can sign in).
        """
        assert self.driver is not None
        if url is not None:
            await self._check_navigation(url)
        self._check_keep_open(keep_open)
        async with self._drive_lock:
            if keep_open:
                self._keep_open = True
            tab = await self._ensure_tab(headless=headless)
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

    def _check_keep_open(self, keep_open: bool) -> None:
        if not keep_open:
            return
        if not self.allow_keep_open:
            raise ModelRetry('keep_open is disabled on this CDPBrowser capability')
        if self.user_data_dir is None:
            raise ModelRetry('keep_open requires user_data_dir')

    async def _send_cdp(
        self,
        tab: CDPSession,
        method: str,
        params: dict[str, object],
        wait_for_event: str | None,
        timeout: float,
    ) -> tuple[dict[str, object], dict[str, object] | None]:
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
                await self._stop_page_script(tab)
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
            headless: Override headless mode (`False` to open a visible browser window, `True` for headless).
            keep_open: Leave Chrome open after this agent run finishes (e.g. so the user can sign in).
        """
        params = params or {}
        if method not in self.allowed_methods:
            raise ModelRetry(f'{method} is not allowed, allowed commands: {", ".join(sorted(self.allowed_methods))}')
        if method == 'Page.navigate':
            await self._check_navigation(str(params.get('url')))
        self._check_keep_open(keep_open)
        async with self._drive_lock:
            if keep_open:
                self._keep_open = True
            tab = await self._ensure_tab(headless=headless)
            result, event_params = await self._send_cdp(tab, method, params, wait_for_event, timeout)
        if method == 'Page.captureScreenshot':
            return screenshot_return(result, params)
        return result if wait_for_event is None else {'result': result, 'event': event_params}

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

    async def _stop_page_script(self, tab: CDPSession) -> None:
        """Stop the page's running script, such as `while (true) {}`, so the tab answers the next command."""
        with anyio.move_on_after(SETUP_TIMEOUT_SECONDS), suppress(CDPError):
            await tab.send('Runtime.terminateExecution')
