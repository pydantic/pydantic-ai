"""Playwright toolset -- gives an agent a real, stateful Chromium browser.

External-service assumptions (Playwright SDK + bundled Chromium + `playwright` CLI).
These depend on Playwright internals and Chromium packaging that change on the
vendor's schedule and that the mocked tests do not exercise. Re-verify against the
installed package and the linked sources before changing version, selector, or
teardown handling; bump the date when a fact still holds, update code and date
together when it changed. Pinned in the `[playwright]` extra as
`playwright>=1.61.0` (pyproject.toml). Every fact below was verified against
1.61.0, and the signature-checkable ones re-verified against 1.62.0 on 2026-08-18.

- `page.aria_snapshot(mode='ai')` returns an agent-oriented tree whose nodes carry
  `[ref=eN]` handles. `mode` accepts `Literal['ai', 'default'] | None` through
  1.62.0; the `ref` attributes have shipped since Playwright 1.52. Verified
  2026-08-18.
  Source: <https://playwright.dev/python/docs/aria-snapshots>. Re-check:
  `inspect.signature(playwright.async_api.Page.aria_snapshot)` still offers 'ai'.
- The `aria-ref=eN` handles from that snapshot are resolvable by the `aria-ref=`
  selector engine, so they can be passed straight to `page.click` / `page.fill`.
  Verified 2026-08-18 (engine present in the bundled driver `coreBundle.js`).
  Source: <https://playwright.dev/python/docs/other-locators>. Re-check: pass a
  `snapshot` ref back into `click` against a live page, or grep the installed
  driver bundle for `aria-ref`.
- `browser.new_context(service_workers='block')` disables page service workers;
  the option is `Literal['allow', 'block'] | None` through 1.62.0. Verified
  2026-08-18.
  Source: <https://playwright.dev/python/docs/api/class-browsercontext>
  (`serviceWorkers` option). Re-check: inspect the `service_workers` parameter of
  `Browser.new_context`.
- That `service_workers='block'` is an init script stubbing
  `ServiceWorkerContainer.prototype.register`, which the default-context path
  installs itself. Verified 2026-11-16 against the 1.64.1 driver source
  (`addInitScript` in `BrowserContext._initialize`). Re-check: search the bundled
  `coreBundle.js` for `Service Worker registration blocked by Playwright`.
- Playwright routes service-worker requests through `BrowserContext.route` in
  Chromium, including those of a worker registered before a CDP attach;
  `PLAYWRIGHT_DISABLE_SERVICE_WORKER_NETWORK=1` turns that off. Verified
  2026-11-16 against Chromium 156 with 1.64.1: a refused host received the
  worker's request only with the variable set. Source:
  <https://github.com/microsoft/playwright/releases/tag/v1.57.0>. Re-check: have a
  worker registered before attachment fetch a refused host.
- `connect_over_cdp(no_defaults=True)` leaves the default context's downloads and
  focus and media emulation at the browser's own settings; without it, Playwright
  sends `Browser.setDownloadBehavior` with `allowAndName` into its temporary
  artifacts directory. The parameter is present since 1.60.0, below the extra's
  `>=1.61.0` floor. Verified 2026-11-16
  against the 1.64.1 driver source (`_connectOverCDPImpl`,
  `CRBrowserContext.initialize`). Source:
  <https://playwright.dev/python/docs/api/class-browsertype#browser-type-connect-over-cdp>.
  Re-check: `inspect.signature(BrowserType.connect_over_cdp)` lists `no_defaults`.
- `Target.setAutoAttach` with `flatten: False` still attaches a page's child targets, and
  `Target.sendMessageToTarget`, which CDP marks deprecated, still reaches them. Playwright's
  `CDPSession` cannot address a flattened child session. Verified 2026-12-07 against
  Chromium 159 with 1.65.2. Source:
  <https://chromedevtools.github.io/devtools-protocol/tot/Target/#method-sendMessageToTarget>.
  Re-check: run `test_a_frame_inside_an_embedded_frame_is_checked`.
- `new_context` accepts downloads by default; `accept_downloads=False` refuses
  them, so a page cannot write attachments to the host's temporary storage.
  Verified 2026-08-18 (parameter documented as "Defaults to `true` where all the
  downloads are accepted"). Source:
  <https://playwright.dev/python/docs/api/class-browser#browser-new-context>.
  Re-check: `inspect.getdoc(Browser.new_context)` still states that default.
- `TargetClosedError` is not re-exported from `playwright.async_api` through
  1.62.0; it lives at `playwright._impl._errors`. A driver-raised instance only
  carries `.name`, so `isinstance` is the reliable discriminator. Verified
  2026-08-18.
  Source: <https://github.com/microsoft/playwright-python> (async_api `__init__`).
  Re-check: `hasattr(playwright.async_api, 'TargetClosedError')` (expect `False`);
  if it becomes `True`, switch to the public import.
- Missing-binary detection uses `chromium.executable_path` plus an on-disk
  existence check; the install command is `python -m playwright install
  chromium`. Verified 2026-08-18. Source:
  <https://playwright.dev/python/docs/browsers#install-browsers>. Re-check:
  confirm `BrowserType.executable_path` exists and `playwright install chromium`
  still fetches the binary.
- Playwright's own default action/navigation timeout is a single 30000ms, and
  `timeout=0` disables the deadline (the toolset treats 0 the same way in
  `_await_with_timeout`). The defaults here deliberately split that number in two:
  a missed element is usually a wrong selector and should fail fast, while a page
  load legitimately takes longer. Verified 2026-08-18
  (`DEFAULT_PLAYWRIGHT_TIMEOUT_IN_MILLISECONDS = 30000` in `_impl/_helper.py`).
  Source: <https://playwright.dev/python/docs/api/class-page#page-set-default-timeout>.
  Re-check: grep the installed package for `DEFAULT_PLAYWRIGHT_TIMEOUT`.
- `aria-ref=fNeM` handles from a `mode='ai'` snapshot resolve inside the child
  frame they came from: the ref carries the frame sequence and the driver jumps to
  that frame before matching (`_jumpToAriaRefFrameIfNeeded` in the bundled
  driver). Plain CSS selectors do not cross frames, so a snapshot ref is the only
  handle that reaches embedded content. Verified 2026-08-18 against a real
  Chromium (read and click inside a cross-origin child frame).
  Source: <https://playwright.dev/python/docs/other-locators>. Re-check: grep the
  driver bundle for `_jumpToAriaRefFrameIfNeeded`.
- A request aborted by a context route reaches `requestfailed` with the failure
  text `net::ERR_FAILED`, which is what lets the guard's own entry (carrying the
  reason) stand alone in the event log. Verified 2026-08-18 against a real
  Chromium: a refused navigation produced exactly one recorded event. Source:
  <https://playwright.dev/python/docs/api/class-route#route-abort> (`errorCode`
  defaults to `failed`). Re-check: the private-address scenario in
  `scripts/playwright_smoke.py` asserts the single entry.
- Attaching any `page.on('dialog')` handler takes Playwright out of its
  auto-dismiss behavior: the dialog then blocks the page until the handler calls
  `accept`/`dismiss`, so every path through the handler has to answer. Verified
  2026-08-18. Source: <https://playwright.dev/python/docs/dialogs>. Re-check: the
  dialog scenario in `scripts/playwright_smoke.py`.
- A page a site opens (`window.open`, `target="_blank"`) arrives on the opener's
  `popup` event and belongs to the same `BrowserContext`, so the context's route
  guard and storage state already cover it. Its `url` at event time is usually
  still `about:blank`. Verified 2026-08-18. Source:
  <https://playwright.dev/python/docs/pages#handling-new-pages>. Re-check: the
  tab scenario in `scripts/playwright_smoke.py`.
- `locator.press_sequentially(text, timeout=...)` types key by key, unlike
  `page.fill`, which sets the value and dispatches no key events. Verified
  2026-08-18 against 1.62.0. Source:
  <https://playwright.dev/python/docs/input#type-characters>. Re-check:
  `inspect.signature(playwright.async_api.Locator.press_sequentially)`.
- `wait_for_selector(state='hidden')` is satisfied by an element that is hidden
  *or* absent, so a frame that never contained it reports success immediately --
  which is why the disappearance wait requires every frame rather than the first.
  Verified 2026-08-18 against 1.62.0. Source:
  <https://playwright.dev/python/docs/api/class-page#page-wait-for-selector>.
  Re-check: the `state` parameter still accepts `'hidden'`.
- `frame.inner_text('body')` reads a child frame the page-level call cannot see;
  `page.wait_for_selector` matches in the main frame only. Verified 2026-08-18
  against a real Chromium. Source:
  <https://playwright.dev/python/docs/frames>. Re-check: the iframe scenario in
  `scripts/playwright_smoke.py`.
- A selector moves into a child frame only through a top-level step of the
  `internal:control` engine (`enter-frame`, `any-frame`), which is how frame
  locators serialize, and a nested selector that enters a frame is rejected.
  Verified 2026-12-03 against 1.65.2 (`parseSelectorString` and
  `splitSelectorByFrame` in the bundled driver's `coreBundle.js`). Re-check:
  grep the driver bundle for `splitSelectorByFrame`.
- The other engine that moves a query into another frame is `aria-ref`, through
  an `f<N>e<M>` body on a selector's first step. Verified 2026-12-04 against
  1.65.2 (`_jumpToAriaRefFrameIfNeeded` in the bundled driver). Re-check: grep
  the driver bundle for `_jumpToAriaRefFrameIfNeeded`.
- A frame's `url` changes on the page's `frameattached`, `framenavigated` and
  `framedetached` events; a navigation that fails emits none and keeps the URL.
  Verified 2026-12-04 against 1.65.2 (`_impl/frame.py`, `_impl/page.py`,
  `frameAbortedNavigation` in `coreBundle.js`). Re-check: grep those for
  `FrameNavigated`.
- Browser-target `Fetch.enable` pauses redirect hops and dedicated/nested worker
  HTTP requests that Playwright's `BrowserContext.route` misses, for documents
  loaded after `Fetch.enable`. Verified 2026-12-08 against Chromium 159 with
  1.65.2. Source:
  <https://chromedevtools.github.io/devtools-protocol/tot/Fetch/#method-enable>.
  Re-check: run `test_navigate_applies_policy_to_each_url` and
  `test_page_requests_apply_policy_to_each_url` in
  `tests/harness/playwright/test_playwright_chromium.py`.
- Chromium's speculative prefetch and prerender loader bypasses DevTools `Fetch`
  interception, which is why the session strips `Speculation-Rules` response
  headers and removes `<script type="speculationrules">` elements separately.
  Verified 2026-12-08 against Chromium 159 with 1.65.2. Source:
  <https://developer.mozilla.org/en-US/docs/Web/API/Speculation_Rules_API>.
  Re-check: run `test_page_content_loads_no_refused_url` and
  `test_another_contexts_document_is_passed_on_unchanged` in
  `tests/harness/playwright/test_playwright_chromium.py`.
- Playwright's Chromium switches sit in its driver bundle
  `driver/package/lib/coreBundle.js` as `disabledFeatures = [` with one quoted name
  per line (comments between) up to `].filter(`, it appends a launch's own `args`
  after its `--disable-features`, and Chromium keeps only the last
  `--disable-features`. `Reporting` and `NetworkErrorLogging` are the feature names
  that turn off Reporting API and NEL uploads. Verified 2026-12-12 against 1.61.0
  through 1.66.0 and Chromium 159. Source:
  <https://source.chromium.org/chromium/chromium/src/+/main:services/network/public/cpp/features.cc>.
  Re-check: run `test_the_installed_bundle_lists_playwrights_features` and
  `test_a_launched_browser_queues_no_report`, or grep the bundle for
  `disabledFeatures = [`.
- `launch_persistent_context` is the only launch that takes a profile. The context it
  returns has a `browser`, whose `new_context()` works and whose `close()` ends both
  contexts and the process. Verified 2026-12-24 against 1.61.0, 1.65.2 and 1.66.0 with
  Chromium 159. Source:
  <https://playwright.dev/python/docs/api/class-browsertype#browser-type-launch-persistent-context>.
  Re-check: run `test_a_page_opens_no_desktop_app`.
- A headless launch runs `chrome-headless-shell`, which opens no desktop apps. Verified
  2026-12-24 against 1.65.2 and Chromium 159. Source:
  <https://playwright.dev/python/docs/browsers#chromium-headless-shell>. Re-check: run
  the `headless` case of `test_a_page_opens_no_desktop_app`.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import re
import sys
import tempfile
import warnings
from collections import deque
from collections.abc import Awaitable
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from contextvars import ContextVar
from dataclasses import dataclass, replace
from enum import Enum
from functools import partial
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Protocol, Self, TypeVar
from urllib.parse import quote, quote_plus, unquote, unquote_plus, urlparse
from urllib.request import getproxies_environment

import anyio
from opentelemetry import trace
from opentelemetry.trace import NoOpTracer

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import BinaryContent, ToolReturn
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.toolsets import FunctionToolset, ToolsetTool
from pydantic_ai_harness._browser_egress import (
    BLANK_PAGE as _BLANK_PAGE,
    DEFAULT_ALLOWLIST_REACH as DEFAULT_ALLOWLIST_REACH,
    DEFAULT_RESOLVED_KINDS as DEFAULT_RESOLVED_KINDS,
    DESKTOP_APP_BLOCK,
    EgressPolicy as EgressPolicy,
    EgressRequest as EgressRequest,
    RequestKind as RequestKind,
    is_blocked_address as is_blocked_address,
    refusal_reason,
    refuse_under_egress,
    request_kind,
)
from pydantic_ai_harness._browser_proxy import PRIVATE_ADDRESS_BLOCK, socks_proxy
from pydantic_ai_harness._message_text import CHARS_PER_TOKEN
from pydantic_ai_harness._standalone_toolset import recording_ctx
from pydantic_ai_harness._typeguards import is_object_list, is_str_keyed_dict

try:
    import playwright  # only to find the driver bundle

    # `TargetClosedError` is not re-exported from `playwright.async_api`; see the module docstring.
    from playwright._impl._errors import TargetClosedError as TargetClosedError
    from playwright.async_api import (
        Error as PlaywrightError,
        TimeoutError as PlaywrightTimeoutError,
        async_playwright as async_playwright,
    )
except ImportError as _import_error:
    raise ImportError(
        'playwright is required for PlaywrightBrowser. '
        'Install it with: pip install "pydantic-ai-harness[playwright]"\n'
        'Then run: playwright install chromium'
    ) from _import_error

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine, Iterable, Sequence
    from contextlib import AbstractContextManager

    from opentelemetry.trace import Span, Tracer
    from playwright.async_api import (
        Browser as PlaywrightBrowserHandle,
        BrowserContext as PlaywrightBrowserContext,
        Page as PlaywrightPage,
        Playwright as PlaywrightDriver,
        ProxySettings,
        Request as PlaywrightRequest,
        Route as PlaywrightRoute,
        StorageState,
        WebSocketRoute as PlaywrightWebSocketRoute,
    )


_T = TypeVar('_T')

DEFAULT_MAX_CONTENT_TOKENS: int = 4000
"""Default token budget for textual tool results injected into the agent context."""

DEFAULT_ACTION_TIMEOUT_MS: int = 5_000
"""Default deadline for element actions (click, type, read, wait), in milliseconds.

Deliberately shorter than the navigation budget: an action that misses is
normally a selector that matches nothing, and a long deadline turns that into a
stall a developer reads as a hung agent rather than a fast, actionable failure.
"""

DEFAULT_NAVIGATION_TIMEOUT_MS: int = 60_000
"""Default deadline for navigation, load settling, and starting or attaching to the browser, in milliseconds."""

_FRAME_TEXT_BUDGET_MS: int = 2_000
"""Total deadline for reading text out of a page's child frames.

One budget for the whole sweep rather than one per frame: a page can carry many
frames, and an unresponsive one must not consume the action's deadline. Whatever
was collected before the budget runs out is kept.
"""

_FRAME_URL_WAIT_MS: int = 1_000
"""How long the default-context document check waits for a frame that reports no URL yet.

The check runs on every tool call, so the wait is kept short: a frame still loading
costs each call at most this long before the call is refused as one to retry.
"""

_WAIT_FRAME_CHECK_MS: int = 100
"""How often `wait_for` checks whether the session withholds a child frame it waits on."""

_DOCUMENT_CHECK_DEADLINE_MS: int = 5_000
"""Bound on one call's check of the default context's loaded documents, all frames together.

A page can carry many frames, each waiting on a lookup, so the bound covers the
whole check rather than each frame. It outlasts one frame's worst case (the URL
wait plus a host lookup), and documents that passed are remembered, so each
retry checks at least one more document than the last.
"""

_ERROR_PAGE_SCHEME = 'chrome-error://'
"""Scheme of Chromium's own error page, where a navigation the browser could not complete lands."""

_INLINE_SUBFRAME_PREFIXES = ('about:srcdoc', 'data:', 'blob:')
"""URL prefixes of subframes whose document the page supplied itself, so no request loads it."""

_WEB_URL_PREFIXES = ('http://', 'https://')
"""URL prefixes of documents loaded from a web origin, as opposed to pages the browser or a page supplies."""

_FRAME_EVENTS: tuple[Literal['frameattached', 'framenavigated', 'framedetached'], ...] = (
    'frameattached',
    'framenavigated',
    'framedetached',
)
"""The page events on which a frame's URL, or the set of frames, changes."""

_FRAME_SWITCH_ENGINE = 'internal:control'
"""The Playwright selector engine whose steps move a selector into a child frame; see the module docstring."""

_FRAME_SWITCH_REFUSAL = (
    f'Error: this browser does not accept selectors that switch frames (`{_FRAME_SWITCH_ENGINE}`). '
    'Target an element inside an iframe with its `aria-ref=` handle from `snapshot`.'
)

_ARIA_REF_ENGINE = 'aria-ref'
_BARE_ARIA_REF = re.compile(r'aria-ref=(f\d+)?e\d+', re.ASCII)
"""A `snapshot` handle on its own, the one form of `aria-ref` the default CDP context accepts.

`aria-ref` and `internal:control` are the engines that move a query into another frame; see the module docstring.
"""

_ARIA_REF_REFUSAL = (
    f'Error: this browser accepts an `{_ARIA_REF_ENGINE}=` handle only on its own, as `snapshot` issues it. '
    'Pass the handle alone, such as `aria-ref=e5`.'
)

_BLOCK_SERVICE_WORKER_REGISTRATION = (
    'if (self.ServiceWorkerContainer) ServiceWorkerContainer.prototype.register = async () => {'
    " console.warn('Service Worker registration blocked by PlaywrightBrowser'); };"
)
"""What `new_context(service_workers='block')` installs, for a context the session did not create.

Playwright implements that option as this init script. Re-check: search the bundled
driver's `coreBundle.js` for `Service Worker registration blocked by Playwright`.
"""

# A parameter that keeps these APIs can be added if a user needs one.
_ENFORCED_POLICY_PAGE_SCRIPT = """
delete self.RTCPeerConnection;
delete self.webkitRTCPeerConnection;
delete self.WebTransport;
delete self.WebSocketStream;
delete self.SharedWorker;
delete self.IdentityCredential;
delete self.IdentityProvider;
(() => {
  const selector = 'script[type="speculationrules" i]';
  const apply = Reflect.apply;
  const matches = Element.prototype.matches;
  const querySelectorAll = Element.prototype.querySelectorAll;
  const remove = Element.prototype.remove;
  const setAttribute = Element.prototype.setAttribute;
  const observe = MutationObserver.prototype.observe;
  const attach = Element.prototype.attachShadow;
  const getShadowRoot = Object.getOwnPropertyDescriptor(Element.prototype, 'shadowRoot')?.get;
  const getNodeType = Object.getOwnPropertyDescriptor(Node.prototype, 'nodeType')?.get;
  const getAddedNodes = Object.getOwnPropertyDescriptor(MutationRecord.prototype, 'addedNodes')?.get;
  const getTarget = Object.getOwnPropertyDescriptor(MutationRecord.prototype, 'target')?.get;
  const getNodeListLength = Object.getOwnPropertyDescriptor(NodeList.prototype, 'length')?.get;
  const stepDone = { __proto__: null, done: true };
  const stepType = { __proto__: null, value: 'type', done: false };
  const attributeFilter = {
    __proto__: null,
    [Symbol.iterator]() {
      let sent = false;
      return {
        __proto__: null,
        next() {
          if (sent) return stepDone;
          sent = true;
          return stepType;
        },
      };
    },
  };
  const observeOptions = {
    __proto__: null,
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter,
  };
  const disable = (script) => {
    apply(setAttribute, script, ['type', 'text/plain']);
    apply(remove, script, []);
  };
  const observer = new MutationObserver((records) => {
    for (let i = 0; i < records.length; i++) {
      const target = getTarget ? apply(getTarget, records[i], []) : records[i].target;
      if (target && (getNodeType ? apply(getNodeType, target, []) : target.nodeType) === 1 && apply(matches, target, [selector])) {
        disable(target);
      }
      const added = getAddedNodes ? apply(getAddedNodes, records[i], []) : records[i].addedNodes;
      const addedLen = getNodeListLength ? apply(getNodeListLength, added, []) : added.length;
      for (let j = 0; j < addedLen; j++) {
        const node = added[j];
        const nodeType = getNodeType ? apply(getNodeType, node, []) : node.nodeType;
        if (nodeType !== 1) continue;
        if (apply(matches, node, [selector])) {
          disable(node);
        } else {
          const found = apply(querySelectorAll, node, [selector]);
          const foundLen = getNodeListLength ? apply(getNodeListLength, found, []) : found.length;
          for (let k = 0; k < foundLen; k++) disable(found[k]);
        }
        const shadow = getShadowRoot ? apply(getShadowRoot, node, []) : null;
        if (shadow) watch(shadow);
      }
    }
  });
  const watch = (root) => apply(observe, observer, [root, observeOptions]);
  watch(document);
  Element.prototype.attachShadow = function (options) {
    const root = apply(attach, this, [options]);
    watch(root);
    return root;
  };
})();
(() => {
  const container = self.CredentialsContainer;
  if (!container) return;
  const get = container.prototype.get, apply = Reflect.apply, create = Object.create, keys = Object.keys;
  const toObject = Object;
  container.prototype.get = function (options) {
    try {
      if (toObject(options) !== options) return apply(get, this, [options]);
      const copy = create(null);
      const names = keys(options);
      for (let i = 0; i < names.length; i++) copy[names[i]] = options[names[i]];
      if (copy.identity !== undefined) return Promise.reject(new DOMException('Not supported.', 'NotSupportedError'));
      return apply(get, this, [copy]);
    } catch (error) {
      return Promise.reject(error);
    }
  };
})();
"""
"""Init script every context the session uses gets under an enforced policy.

The wrapper reads each of the caller's own options once, into an object with no prototype,
and hands the original only that copy. Like the original, it reports an error as a rejected
promise.
"""

_ENFORCED_POLICY_ARGS = ('--disable-blink-features=FedCm,SharedWorker,WebSocketStream',)
"""Chromium switches a browser the session launches always gets under an enforced policy."""

_PLAYWRIGHT_BUNDLE = anyio.Path(playwright.__file__).parent / 'driver' / 'package' / 'lib' / 'coreBundle.js'
_PLAYWRIGHT_FEATURE = re.compile(r'"(\w+)",?')


_FEATURE_SWITCHES: dict[anyio.Path, tuple[str, ...]] = {}
"""The `--disable-features` switch read from each driver bundle, which cannot change within a process."""


def _feature_switches(bundle: str) -> tuple[str, ...] | None:
    """Playwright's `--disable-features` from its driver `bundle` plus Reporting and NEL, or `None` if not read exactly."""
    listed, _, rest = bundle.partition('disabledFeatures = [')[2].partition(']')
    lines = [line for raw in listed.splitlines() if (line := raw.strip()) and not line.startswith('//')]
    matches = [_PLAYWRIGHT_FEATURE.fullmatch(line) for line in lines]
    if not rest.startswith('.filter(') or not matches or not all(matches):
        return None
    features = ','.join(match.group(1) for match in matches if match)
    return (f'--disable-features={features},Reporting,NetworkErrorLogging',)


async def _enforced_policy_launch_args() -> tuple[str, ...]:
    """Chromium switches a browser the session launches gets under an enforced policy.

    Chromium keeps only the last `--disable-features`, so the one added here repeats the list in Playwright's
    driver bundle before turning off the Reporting API and Network Error Logging, whose reports skip the route
    guard. A bundle whose list isn't exactly one quoted name per line leaves Playwright's switch, and those
    reports, in place, with a warning.
    """
    if (switches := _FEATURE_SWITCHES.get(_PLAYWRIGHT_BUNDLE)) is None:
        try:
            switches = _feature_switches(await _PLAYWRIGHT_BUNDLE.read_text('utf-8'))
        except OSError:
            switches = None
        if switches is None:
            warnings.warn(
                f"Playwright's disabled features could not be read from {_PLAYWRIGHT_BUNDLE}, so the browser keeps "
                'the Reporting API and Network Error Logging, whose reports skip the egress policy.',
                stacklevel=2,
            )
            switches = ()
        _FEATURE_SWITCHES[_PLAYWRIGHT_BUNDLE] = switches
    return (*_ENFORCED_POLICY_ARGS, *switches)


_ENFORCED_POLICY_CHILD_SCRIPT = 'delete self.WebSocket; delete self.WebSocketStream; delete self.WebTransport;'
"""Run in each dedicated script context, nested ones included, under an enforced policy.

A page's init script and socket guard do not reach these contexts.
"""

_MAX_CHILD_DEPTH = 10
"""How many targets deep the session sends setup to a child target."""

_MAX_CACHED_TARGETS = 512
"""Maximum CDP target metadata entries retained per session so churned workers cannot grow memory without bound."""

_AUTO_ATTACH: dict[str, object] = {'autoAttach': True, 'waitForDebuggerOnStart': True, 'flatten': False}
"""Ask Chromium to pause each new child target until the session has set it up.

Not flattened, because Playwright's `CDPSession` cannot address a flattened child session.
"""

_MAX_TABS = 8
"""Pages one session keeps open at once.

A tab is a live renderer process, and a page controls how many it opens. Past the
limit a newly opened one is closed and recorded rather than tracked, so a site
that opens windows in a loop costs a bounded amount instead of the host's memory.
"""

_MAX_SCREENSHOT_BYTES = 5_000_000
"""Largest screenshot PNG returned as image content.

Screenshots bypass the textual token budget, and a full-page capture of a long
page can exceed what model providers accept per image (5 MB is the strictest
mainstream limit). An oversized capture becomes a bounded error string instead
of a `BinaryContent` that would fail the next model request and abort the run.
"""


_WaitState = Literal['attached', 'detached', 'hidden', 'visible']
"""The `wait_for_selector` states the toolset asks for."""

_VisibilityState = Literal['hidden', 'visible']
"""The `wait_for_selector` states `wait_for` asks for."""


class _CDPSession(Protocol):
    """The part of Playwright's `CDPSession` the request check uses."""

    def on(self, event: str, f: Callable[..., Awaitable[None] | None]) -> None: ...  # pragma: no cover
    async def send(self, method: str, params: dict[str, object] | None = None) -> object: ...  # pragma: no cover


class _Locator(Protocol):
    """The subset of `playwright.async_api.Locator` the toolset drives."""

    async def press_sequentially(
        self, text: str, *, delay: float | None = None, timeout: float | None = None
    ) -> None: ...  # pragma: no cover


class _Dialog(Protocol):
    """The subset of `playwright.async_api.Dialog` the session answers."""

    @property
    def type(self) -> str: ...  # pragma: no cover
    @property
    def message(self) -> str: ...  # pragma: no cover
    @property
    def page(self) -> _Page | None: ...  # pragma: no cover
    async def accept(self, prompt_text: str | None = None) -> None: ...  # pragma: no cover
    async def dismiss(self) -> None: ...  # pragma: no cover


class _Mouse(Protocol):
    """The subset of `playwright.async_api.Mouse` the toolset drives."""

    async def click(self, x: float, y: float) -> None: ...  # pragma: no cover
    async def move(self, x: float, y: float) -> None: ...  # pragma: no cover
    async def wheel(self, delta_x: float, delta_y: float) -> None: ...  # pragma: no cover


class _Keyboard(Protocol):
    """The subset of `playwright.async_api.Keyboard` the toolset drives."""

    async def press(self, key: str) -> None: ...  # pragma: no cover


class _Frame(Protocol):
    """The subset of `playwright.async_api.Frame` the toolset reads.

    Child frames are read directly because page-level calls do not cross a frame
    boundary: an embedded schedule, checkout step, or chat widget is invisible to
    `page.inner_text` and to `page.wait_for_selector`.
    """

    @property
    def url(self) -> str: ...  # pragma: no cover
    async def wait_for_load_state(
        self, state: Literal['domcontentloaded'], *, timeout: float | None = None
    ) -> None: ...  # pragma: no cover
    async def inner_text(self, selector: str, *, timeout: float | None = None) -> str: ...  # pragma: no cover
    async def wait_for_selector(
        self, selector: str, *, timeout: float | None = None, state: _WaitState | None = None
    ) -> object: ...  # pragma: no cover


class _Page(Protocol):
    """The subset of `playwright.async_api.Page` the toolset drives.

    A structural type rather than the concrete `Page`: a real Playwright page
    satisfies it, and tests supply an in-memory double with the same surface
    without launching Chromium. Parameter types are subsets of the real
    signatures and return types supersets, so a real `Page` is assignable here.
    """

    @property
    def url(self) -> str: ...  # pragma: no cover
    def remove_listener(self, event: str, f: Callable[..., object]) -> None: ...  # pragma: no cover
    @property
    def mouse(self) -> _Mouse: ...  # pragma: no cover
    @property
    def keyboard(self) -> _Keyboard: ...  # pragma: no cover
    @property
    def frames(self) -> Sequence[_Frame]: ...  # pragma: no cover
    async def goto(self, url: str, *, timeout: float | None = None) -> object: ...  # pragma: no cover
    async def wait_for_load_state(
        self, state: Literal['domcontentloaded'], *, timeout: float | None = None
    ) -> None: ...  # pragma: no cover
    async def title(self) -> str: ...  # pragma: no cover
    async def inner_text(self, selector: str, *, timeout: float | None = None) -> str: ...  # pragma: no cover
    async def click(self, selector: str, *, timeout: float | None = None) -> None: ...  # pragma: no cover
    async def fill(self, selector: str, value: str, *, timeout: float | None = None) -> None: ...  # pragma: no cover
    async def screenshot(
        self, *, full_page: bool = False, timeout: float | None = None
    ) -> bytes: ...  # pragma: no cover
    async def evaluate(self, expression: str) -> object: ...  # pragma: no cover
    async def go_back(self, *, timeout: float | None = None) -> object: ...  # pragma: no cover
    async def go_forward(self, *, timeout: float | None = None) -> object: ...  # pragma: no cover
    async def wait_for_selector(
        self, selector: str, *, timeout: float | None = None, state: _WaitState | None = None
    ) -> object: ...  # pragma: no cover
    def locator(self, selector: str) -> _Locator: ...  # pragma: no cover
    async def bring_to_front(self) -> None: ...  # pragma: no cover
    async def close(self) -> None: ...  # pragma: no cover
    async def aria_snapshot(
        self, *, mode: Literal['ai', 'default'] = 'default', timeout: float | None = None
    ) -> str: ...  # pragma: no cover
    async def hover(self, selector: str, *, timeout: float | None = None) -> None: ...  # pragma: no cover
    async def press(self, selector: str, key: str, *, timeout: float | None = None) -> None: ...  # pragma: no cover
    async def select_option(
        self, selector: str, value: Sequence[str], *, timeout: float | None = None
    ) -> list[str]: ...  # pragma: no cover


@dataclass
class _Deadlines:
    """The budget one operation runs under, as time remaining rather than time allowed.

    A tool that acts on an element and a tool that loads a page fail for
    different reasons and deserve different budgets: a selector that matches
    nothing should fail fast, while a page load legitimately takes longer. A
    per-call `timeout_ms` collapses both to the value the model asked for.

    One tool call makes several Playwright calls in sequence, so `action` and
    `navigation` return what is left of the budget, counted from when the
    operation started. Handing every stage the whole number instead would let one
    call spend its deadline once per stage: `navigate(timeout_ms=2000)` waits on a
    goto, a load state, a title, a body read and a screenshot, and would be
    entitled to 2 seconds each.

    Both count down from that one start, which decides which budget each stage
    takes: a page load may legitimately spend the whole navigation budget, and
    the action budget is long gone by then, so the reads that follow it would get
    1ms and fail on arrival. Every stage after a completed `_settle` -- and in
    `navigate`, everything after the `goto` -- is therefore bounded by
    `navigation`, the budget that allowed for the time already spent. Stages
    before or without a navigation keep `action`.
    """

    action_ms: int
    navigation_ms: int
    started: float
    _first_stage: bool = True

    @property
    def action(self) -> int:
        """Milliseconds left of the element-action budget."""
        return self._remaining(self.action_ms)

    @property
    def navigation(self) -> int:
        """Milliseconds left of the navigation budget."""
        return self._remaining(self.navigation_ms)

    def _remaining(self, budget_ms: int) -> int:
        """Return the configured budget for the first stage, then what remains.

        `0` is Playwright's "no deadline", so a configured `0` stays `0` while
        every other budget keeps at least 1ms: counting down to zero would remove
        the deadline at the exact moment it should expire.
        """
        if self._first_stage:
            self._first_stage = False
            return budget_ms
        if budget_ms == 0:
            return 0
        return max(1, budget_ms - int((monotonic() - self.started) * 1000))


def _scroll_script(move: str) -> str:
    """Wrap a scroll expression so the page reports where it ended up."""
    return (
        '(() => { const before = window.scrollY; ' + move + '; return [before, window.scrollY, '
        'Math.max(0, document.documentElement.scrollHeight - window.innerHeight)].join("|"); })()'
    )


def _scroll_position(reported: object) -> str:
    """Say where the page now sits, so a scroll that moved nothing is visible as one.

    Without this a scroll that hit the end of the page, or a page with nothing to
    scroll, returns the same text as one that revealed new content, and the model
    has no way to tell that repeating it is pointless.
    """
    if not isinstance(reported, str):
        return ''
    parts = reported.split('|')
    if len(parts) != 3 or not all(part.lstrip('-').isdigit() for part in parts):
        # The test pages report whole numbers; a browser with subpixel scrolling can report a
        # fractional `scrollY`, which this does not parse.
        return ''  # pragma: no cover
    before, after, furthest = (int(part) for part in parts)
    if furthest == 0:
        return 'The page has nothing to scroll.'
    if after >= furthest:
        return 'At the bottom of the page.'
    if after == 0:
        return 'At the top of the page.'
    if after == before:
        return f'Position unchanged, {after} of {furthest} px down.'
    return f'{after} of {furthest} px down.'


_CREDENTIAL_PARAMETERS = (
    'access_token',
    'api_key',
    'apikey',
    'auth',
    'awsaccesskeyid',
    'client_secret',
    'code',
    'id_token',
    'key',
    'oauth_token',
    'password',
    'pwd',
    'refresh_token',
    'secret',
    'session',
    'sig',
    'signature',
    'token',
    'x-amz-signature',
    'x-goog-signature',
)
"""Query and fragment parameters whose values are treated as credentials.

Names rather than whole query strings: which endpoint a page called is what makes
a recorded request useful, and the OTel HTTP conventions redact known-sensitive
parameters rather than dropping the query. The list covers the OAuth grant and
the signed-URL parameters of the major clouds. Prefixed spellings are listed in
full because the pattern anchors a name at `?`, `&` or `#`, so `secret` does not
cover `client_secret`.
"""

_USERINFO = re.compile(r'(?<![\w.+-])([a-zA-Z][\w+.\-]*://)[^/?#\s@]*@')
"""A URL's `user:password@` prefix, wherever the URL sits.

Unanchored, because this also cleans console text, where the URL a page logged is
rarely the first thing on the line. Whitespace ends the authority so an ordinary
sentence with an `@` in it later cannot be swallowed into one match.
"""

_CREDENTIAL_VALUE = re.compile(
    r'(?i)([?&#](?:' + '|'.join(_CREDENTIAL_PARAMETERS) + r')=)[^&#]*',
)


_URL_ORIGIN = re.compile(r'^([^:/?#]*:(?://[^/?#]*)?|).*', re.DOTALL)
"""Keeps a URL's scheme and authority, and drops everything after them."""


def _without_credentials(url: str) -> str:
    """Return `url` with userinfo removed and credential parameter values redacted.

    Applied to every URL that leaves the browser: the ones tools return, the ones
    events carry, and the one each operation's span records. An OAuth callback or
    a signed link puts a usable credential in the address bar, and a tool result
    is written into the message history like anything else the model reads.

    URLs reach the model and an OpenTelemetry backend, where a bearer
    token, an OAuth code, or a signed-URL signature is replayable by anyone who
    can read them. Regexes rather than a parse-and-rebuild, so a URL Chromium
    accepted but `urlsplit` rejects is still cleaned rather than raising. The
    scheme, host, path, and the names of every parameter survive: they are what
    identifies the request the model is looking for.
    """
    return _CREDENTIAL_VALUE.sub(r'\1REDACTED', _USERINFO.sub(r'\1', url))


def _url_origin(url: str) -> str:
    """Name a page the session refuses to expose by its scheme and authority only.

    The rest of its URL is part of what it withholds: a path and query on an internal
    host, or, for a `data:` URL, the document itself.
    """
    return _without_credentials(_URL_ORIGIN.sub(r'\1', url, count=1))


_PENDING_URL_SCHEME = re.compile(r'^[a-zA-Z][a-zA-Z0-9+.\-]*:')


def _sanitize_tab_title(title: str, *, enforced: bool) -> str:
    """Suppress Playwright's provisional `Loading <pending URL>` fallback title.

    While a navigation is in flight, `page.title()` falls back to
    `Loading <pending request URL>` before `page.url` updates. Under an enforced
    policy keep only the URL's origin so neither a disallowed path nor a query
    credential leaks; otherwise strip credentials as for the tab's own URL.
    """
    if title.startswith('Loading '):
        pending = title.removeprefix('Loading ')
        if _PENDING_URL_SCHEME.match(pending):
            cleaned = _url_origin(pending) if enforced else _without_credentials(pending)
            return f'Loading {cleaned}'
    return title


_URL_IN_TEXT = re.compile(r'[a-zA-Z][\w+.\-]{0,31}://\S+')
"""A URL anywhere in a message, up to the next whitespace.

The scheme is capped so a long run of word characters costs a linear scan rather
than a quadratic one. A longer scheme still matches, from partway into it.
"""


def _without_endpoint_credentials(message: str, cdp_url: str) -> str:
    """Replace the CDP endpoint in `message` with a form carrying no credentials.

    A failure to attach reaches the model as a tool result, and Playwright quotes
    the endpoint it tried, call log included. Managed-browser providers routinely
    put a token in that URL's query string or path, so only the scheme, host and
    port survive -- enough to see which endpoint was unreachable, which the driver
    reports separately anyway.

    Playwright also quotes forms of the endpoint that do not contain `cdp_url`
    verbatim: the `/json/version/` URL it builds for an `http(s)` endpoint, and the
    endpoint as its URL parser normalized it (host lower-cased, query
    percent-encoded). Every URL left after the exact replacement is cut to its
    origin too, so a credential there does not depend on `_without_credentials`
    knowing its parameter name.

    A credential can also appear outside any URL. When the endpoint answers the
    WebSocket handshake with an error status, Playwright quotes the response body,
    in the message and again in the call log, and a server may repeat the token it
    rejected there. So the endpoint's userinfo password and every query value are
    replaced wherever they still appear: as written, decoded, and percent-encoded
    by `quote` and `quote_plus`. Every value counts, whatever its parameter is
    called. A value shorter than eight characters, such as `headless=true` or
    `timeout=60000`, is left alone, since the message can contain that text for
    other reasons. A longer value is replaced whatever it holds, so a setting such
    as `browser=chromium` is replaced like a credential. Eight is the shortest
    password NIST SP 800-63B allows, for one used alongside a second factor.
    """
    values: list[str] = []
    try:
        parsed = urlparse(cdp_url)
        values = [parameter.partition('=')[2] for parameter in parsed.query.split('&')]
        if parsed.password is not None:
            values.append(parsed.password)
        host = parsed.hostname or ''
        # `.port` parses lazily and raises on a non-numeric port, so it has to be
        # read inside the guard: this runs while an error is already being built.
        if parsed.port is not None:
            host = f'{host}:{parsed.port}'
        safe = f'{parsed.scheme}://{host}' if parsed.scheme else host
    except ValueError:
        safe = '<cdp_url>'
    cut = _URL_IN_TEXT.sub(lambda url: _url_origin(url.group()), message.replace(cdp_url, safe))
    forms = {
        form
        for value in values
        if len(unquote(value)) >= 8
        for variant in (value, unquote(value), unquote_plus(value))
        for form in (variant, quote(variant), quote_plus(variant))
    }
    if not forms:
        return cut
    # Longest first, so a form that contains another is replaced whole.
    return re.sub('|'.join(re.escape(form) for form in sorted(forms, key=len, reverse=True)), 'REDACTED', cut)


def _truncate(text: str, max_chars: int) -> str:
    """Cap tool output at `max_chars`, keeping the head where the substance sits."""
    if len(text) <= max_chars:
        return text
    marker = f'\n[... tool output truncated at {max_chars} characters]'
    if len(marker) >= max_chars:
        return text[:max_chars]
    return f'{text[: max_chars - len(marker)]}{marker}'


class BrowserUnavailableError(RuntimeError):
    """No browser could be started for this run.

    Raised by `PlaywrightBrowserSession.ensure_page` and turned into a tool result
    by the toolset, rather than ending the run: installing a browser is something
    an agent with a shell can do once it is told what is missing.
    """


class BrowserUnavailableWarning(UserWarning):
    """A browser could not be started, warned once where the process can see it.

    The model learns this from the tool result and a trace shows the failed
    operation, but a developer watching a terminal sees neither. Filter it with
    `warnings.simplefilter('ignore', BrowserUnavailableWarning)` when the miss is
    expected.
    """


_CHROMIUM_MISSING_MESSAGE = (
    'Chromium is not installed. Run `playwright install chromium` (on a fresh Linux or CI image use '
    '`playwright install --with-deps chromium` to also install the required system libraries) and restart '
    'the agent to enable browser tools.'
)


async def _auto_install_chromium() -> str | None:
    """Run `playwright install chromium` in this interpreter; `None` on success, else the installer output.

    Only invoked when `auto_install_chromium=True` and the binary is missing. It
    shells out to a subprocess and downloads a browser, so it runs outside the
    mocked test surface. On failure the merged stdout/stderr is returned so the
    launch path can surface why the install failed instead of the generic hint.
    """
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        '-m',
        'playwright',
        'install',
        'chromium',
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        stdout, _ = await process.communicate()
    except asyncio.CancelledError:
        process.terminate()
        await process.wait()
        raise
    if process.returncode == 0:
        return None
    return stdout.decode(errors='replace')


_FALLBACK_TRACER = trace.get_tracer('pydantic-ai-harness.playwright')
"""Tracer used when the session is driven outside an agent run.

Inside a run the session takes the run's own tracer, so browser spans land
wherever the agent's instrumentation settings send its tool calls.
"""

_calling_ctx: ContextVar[RunContext[Any] | None] = ContextVar(
    'pydantic_ai_harness.playwright.calling_ctx', default=None
)
"""The `ctx` of the tool call running in this task, set by `PlaywrightBrowserToolset.call_tool`.

The tools take no `ctx`, and the session can outlive a run, so an operation reads the calling run's
tracer and content setting from here at call time.
"""


class _StandaloneBrowser(AbstractCapability[Any]):
    """Stands in as the capability a standalone toolset's spans are recorded for, as no capability contributed it."""

    telemetry_namespace = 'playwright'


_STANDALONE_BROWSER = _StandaloneBrowser()


def _traced_calling_ctx() -> tuple[RunContext[Any] | None, bool]:
    """The calling tool call's `ctx` when its run is traced, else `None`, and whether to record content.

    Outside a run, and in an uninstrumented one, there is no content setting to follow, so the session's
    tracer records content as it always has.
    """
    ctx = _calling_ctx.get()
    if ctx is None:
        return None, True
    try:
        tracer = ctx.tracer
    except UserError:
        # A context rebuilt in a durable unit that didn't carry the tracer raises on reading it, so the span
        # goes to the session's tracer. The content setting is still the run's, and reads as `False` when it
        # wasn't carried either.
        return None, ctx.trace_include_content
    if isinstance(tracer, NoOpTracer):
        return None, True
    # A toolset used directly, or contributed by another capability such as `Toolset`, records for the stand-in, as
    # its keys are outside any other capability's namespace.
    return recording_ctx(ctx, _STANDALONE_BROWSER), ctx.trace_include_content


_ABORTED_FAILURE = 'net::ERR_FAILED'
"""Failure text Chromium reports for a request the route guard aborted.

The guard records its own refusal with the reason, so the matching
`requestfailed` event is dropped rather than logged a second time without one.
"""

_EVENT_LOG_LIMIT = 500
"""Browser events retained per run. A ring buffer: a chatty page cannot grow it without bound."""

_MAX_EVENT_CHARS = 2_000
"""Longest message or URL kept on one recorded browser event.

The page controls both, and every event is held for the length of the run and
exported as span attributes, so an unbounded one lets the page decide how much
memory and telemetry volume the run spends.
"""


def _clip(text: str) -> str:
    """Cap a page-controlled string at the per-event limit."""
    return text if len(text) <= _MAX_EVENT_CHARS else f'{text[:_MAX_EVENT_CHARS]}...'


@dataclass(frozen=True)
class _DialogDecision:
    """How the next dialog a page opens is answered."""

    accept: bool
    prompt_text: str | None


@dataclass(frozen=True)
class BrowserEvent:
    """Something the browser did that no tool call records.

    Console output, uncaught page errors, responses, requests the egress policy
    refused, dialogs the page opened, and tabs it opened or that the session
    refused to open. The `console_messages` and
    `network_requests` tools read this log, and every entry is also added as an
    OpenTelemetry span event on the browser operation that was running, so a
    trace shows what the page did between tool calls.
    """

    kind: Literal[
        'console',
        'page_error',
        'response',
        'request_failed',
        'request_blocked',
        'popup_opened',
        'popup_closed',
        'dialog',
    ]
    level: Literal['info', 'warning', 'error']
    message: str
    url: str | None = None
    method: str | None = None
    status: int | None = None

    def describe(self) -> str:
        """Render the event as one model-facing line."""
        parts = [f'[{self.level}] {self.kind}']
        if self.method is not None:
            parts.append(self.method)
        if self.status is not None:
            parts.append(str(self.status))
        if self.url is not None:
            parts.append(self.url)
        if self.message:
            parts.append(self.message)
        return ' '.join(parts)

    def attributes(self) -> dict[str, str | int]:
        """Render the event as OpenTelemetry span-event attributes.

        Names follow the OTel HTTP semantic conventions where one applies, so a
        backend that already understands `url.full` or `http.response.status_code`
        reads these without a custom mapping.
        """
        attributes: dict[str, str | int] = {
            'pydantic_ai.playwright.event.kind': self.kind,
            'pydantic_ai.playwright.event.level': self.level,
        }
        if self.message:
            attributes['pydantic_ai.playwright.event.message'] = self.message
        if self.url is not None:
            attributes['url.full'] = self.url
        if self.method is not None:
            attributes['http.request.method'] = self.method
        if self.status is not None:
            attributes['http.response.status_code'] = self.status
        return attributes


class _ConsoleMessage(Protocol):
    """The subset of `playwright.async_api.ConsoleMessage` the session reads."""

    @property
    def type(self) -> str: ...  # pragma: no cover
    @property
    def text(self) -> str: ...  # pragma: no cover
    @property
    def page(self) -> _Page | None: ...  # pragma: no cover


class _Response(Protocol):
    """The subset of `playwright.async_api.Response` the session reads."""

    @property
    def url(self) -> str: ...  # pragma: no cover
    @property
    def status(self) -> int: ...  # pragma: no cover
    @property
    def request(self) -> _FailedRequest: ...  # pragma: no cover


class _RequestFrame(Protocol):
    """The subset of `playwright.async_api.Frame` the session reads off a request."""

    @property
    def url(self) -> str: ...  # pragma: no cover
    @property
    def parent_frame(self) -> _RequestFrame | None: ...  # pragma: no cover


class _FailedRequest(Protocol):
    """The subset of `playwright.async_api.Request` the session reads."""

    @property
    def url(self) -> str: ...  # pragma: no cover
    @property
    def method(self) -> str: ...  # pragma: no cover
    @property
    def failure(self) -> str | None: ...  # pragma: no cover
    @property
    def frame(self) -> _RequestFrame: ...  # pragma: no cover


class _PausedOutcome(Enum):
    """Non-refusal outcomes of deciding a CDP `Fetch.requestPaused` event."""

    CONTINUE = 'continue'
    STRIP_SPECULATION_RULES = 'strip_speculation_rules'


class _TargetInfo(NamedTuple):
    """Cached CDP target metadata used for request ownership and document classification."""

    browser_context_id: str | None
    type: str


@dataclass(frozen=True)
class _Blocked:
    """Policy refusal error returned by `_capture_checked`."""

    error: str


CdpContextMode = Literal['new', 'default']
"""Whether a CDP-attached session creates an isolated context or uses the browser's default one."""


class PlaywrightBrowserSession:
    """One agent run's Chromium: how a page is obtained, guarded, and released.

    Entering the session arms it; nothing starts until `ensure_page` is first
    awaited, so a run that never calls a browser tool never launches a browser.
    Exiting closes whatever was started, in the order that a half-built session
    still tears down cleanly.

    `PlaywrightBrowser` creates one session per run. Sessions using the same
    default CDP context share its pages. It can also be driven directly:

    ```python
    async with PlaywrightBrowserSession(policy=EgressPolicy()) as session:
        page = await session.ensure_page()
    ```

    `storage_state` and `cdp_url` can each be a function, sync or async, that
    takes no arguments and returns the value for this session: the first launch
    calls them under the launch lock, and their results are reused until the
    session is entered again.
    """

    def __init__(
        self,
        *,
        policy: EgressPolicy | None = None,
        headless: bool = True,
        storage_state: StorageState | Callable[[], StorageState | None | Awaitable[StorageState | None]] | None = None,
        cdp_url: str | Callable[[], str | Awaitable[str]] | None = None,
        cdp_context: CdpContextMode = 'new',
        auto_install_chromium: bool = False,
        chromium_sandbox: bool = True,
        launch_timeout_ms: int = DEFAULT_NAVIGATION_TIMEOUT_MS,
    ) -> None:
        if cdp_context not in ('new', 'default'):
            raise UserError('`cdp_context` must be `new` or `default`.')
        if cdp_context == 'default':
            if cdp_url is None:
                raise UserError('`cdp_context="default"` requires `cdp_url`.')
            if storage_state is not None:
                raise UserError('`storage_state` cannot be applied to the default CDP context.')
        self.policy = policy if policy is not None else EgressPolicy()
        """Egress policy the route guard enforces, and the default for a toolset built on this session."""
        self._headless = headless
        self._storage_state_function: Callable[[], StorageState | None | Awaitable[StorageState | None]] | None = (
            storage_state if callable(storage_state) else None
        )
        self._storage_state: StorageState | None = None if callable(storage_state) else storage_state
        self._storage_state_resolved: bool = not callable(storage_state)
        self._cdp_url_function = None if cdp_url is None or isinstance(cdp_url, str) else cdp_url
        self._cdp_url = cdp_url if isinstance(cdp_url, str) else None
        self._cdp_context: CdpContextMode = cdp_context
        self._auto_install_chromium = auto_install_chromium
        self._chromium_sandbox = chromium_sandbox
        self._launch_timeout_ms = launch_timeout_ms
        self.page: _Page | None = None
        """Active page: the one every tool acts on, or `None` before the browser is launched."""
        self.pages: list[_Page] = []
        """Every open tab, in the order it opened. The first entry is the page the session started on."""
        self.dialog_decision: _DialogDecision | None = None
        """How the next dialog is answered, or `None` to dismiss it.

        A dialog blocks the page until it is answered and the tool call that
        triggered it is still running, so the decision has to exist before the
        action rather than be asked for while the dialog is open. It is consumed
        by the first dialog that arrives, so an armed `accept` cannot go on
        silently answering every later one.
        """
        self.launch_error: str | None = None
        """Set when a launch attempt failed (e.g. the Chromium binary is missing)."""
        self._driver_cm: AbstractAsyncContextManager[PlaywrightDriver] | None = None
        self._driver: PlaywrightDriver | None = None
        self._driver_entered = False
        self._browser: PlaywrightBrowserHandle | None = None
        self._browser_context_id: str | None = None
        self._frame_ids: set[str] = set()
        self._targets: dict[str, _TargetInfo] = {}
        self._pending_child_replies: dict[int, anyio.Event] = {}
        self._message_ids = itertools.count(1)
        self._context: PlaywrightBrowserContext | None = None
        self._proxy_stack = AsyncExitStack()
        self._profile_stack = AsyncExitStack()
        self._proxy: ProxySettings | None = None
        self._event_tasks: set[asyncio.Task[None]] = set()
        # Playwright hands a page error over without its page, so each tab gets a listener bound to it.
        self._page_error_listeners: dict[_Page, Callable[[object], None]] = {}
        self._frame_listeners: dict[_Page, Callable[[object], None]] = {}
        self._withheld_tabs: dict[_Page, bool] = {}
        """`_withholds_tab`'s verdict per wired page, dropped when a frame of the page changes."""
        self._launch_lock = anyio.Lock(fast_acquire=True)
        # The policy is fixed for the session, so a document's verdict depends only on its URL
        # and whether it is the top-level one. Kept across attach attempts: a retried attach
        # reconnects and gets new frame objects for the same documents.
        self._admitted_documents: set[tuple[str, bool]] = set()
        self.tracer: Tracer = _FALLBACK_TRACER
        """Tracer browser operations report to when the calling run is not instrumented, or there is none.

        An instrumented run's operations report to that run's tracer instead. `PlaywrightBrowser.wrap_run`
        sets the run's own, so an uninstrumented run reports nothing.
        """
        self.events: deque[BrowserEvent] = deque(maxlen=_EVENT_LOG_LIMIT)
        """What the browser did outside the tool calls, newest last."""
        self.events_recorded = 0
        """How many events have been recorded, including those the log has dropped.

        The log is bounded, so a position in it is not stable; this count is, which
        is what lets an operation ask only about the events its own action caused.
        """
        self.operation_events_mark = 0
        """Value of `events_recorded` when the running operation started."""
        self.operation_span: Span | None = None
        """Span of the browser operation currently running, when one is.

        Playwright delivers page events from its own receive task, so the
        operation's span cannot be recovered from the OpenTelemetry context there.
        The toolset publishes it here for the length of an operation instead.
        """
        self._omit_content = False
        """Whether the toolset's running operation belongs to a run that leaves content out of traces."""

    async def _resolve_storage_state_unlocked(self) -> StorageState | None:
        """Resolve a dynamic `storage_state` function while `_launch_lock` is held; failures are not cached."""
        if self._storage_state_resolved:
            return self._storage_state
        assert self._storage_state_function is not None
        raw = self._storage_state_function()
        resolved = await self._bounded(raw) if isinstance(raw, Awaitable) else raw
        if resolved is not None and not isinstance(resolved, dict):
            raise UserError(
                f'`storage_state` callable must return a storage state dict or `None`, got {type(resolved).__name__}.'
            )
        self._storage_state = resolved
        self._storage_state_resolved = True
        return resolved

    async def _resolve_cdp_url_unlocked(self) -> str | None:
        """Resolve a dynamic `cdp_url` function while `_launch_lock` is held; failures are not cached."""
        if self._cdp_url is None and self._cdp_url_function is not None:
            endpoint = self._cdp_url_function()
            resolved: object = await self._bounded(endpoint) if isinstance(endpoint, Awaitable) else endpoint
            if not isinstance(resolved, str) or not resolved.strip():
                raise UserError('`cdp_url` callable must return a non-empty URL string.')
            self._cdp_url = resolved
        return self._cdp_url

    def record(self, event: BrowserEvent) -> None:
        """Log a browser event and attach it to the operation that was running.

        Credentials are removed here, at the one point every event passes
        through, so neither the tool output nor the exported span carries them.
        """
        # The message is sanitised alongside the URL: a page that logs its own
        # request (`console.error('...?access_token=...')`) reaches the model and
        # the exporter through exactly the same two methods.
        event = replace(
            event,
            url=None if event.url is None else _clip(_without_credentials(event.url)),
            message=_clip(_without_credentials(event.message)),
        )
        self.events.append(event)
        self.events_recorded += 1
        span = self.operation_span
        if span is not None and span.is_recording():
            attributes = event.attributes()
            if self._omit_content:
                # The message and URL can quote page text, form values or tokens in a query string.
                attributes.pop('pydantic_ai.playwright.event.message', None)
                attributes.pop('url.full', None)
            span.add_event(f'browser.{event.kind}', attributes)

    def failure_since_operation_start(self) -> BrowserEvent | None:
        """The last refused or failed request caused by the running operation, if any.

        A navigation Chromium could not complete leaves the page on its own error
        page, whose URL (`chrome-error://chromewebdata/`) names neither the
        destination nor what stopped it. The event log holds both, and scoping the
        search to this operation keeps an older refusal from being reported as the
        cause of this one.
        """
        caused_here = self.events_recorded - self.operation_events_mark
        for event in reversed(list(self.events)[-caused_here:] if caused_here > 0 else []):
            if event.kind in ('request_blocked', 'request_failed'):
                return event
        return None

    def _on_console(self, message: _ConsoleMessage) -> None:
        """Record a console message, keeping the page's own severity."""
        if self._withholds_tab(message.page):
            return
        level: Literal['info', 'warning', 'error'] = 'info'
        if message.type == 'error':
            level = 'error'
        elif message.type == 'warning':
            level = 'warning'
        self.record(BrowserEvent(kind='console', level=level, message=f'{message.type}: {message.text}'))

    def _on_page_error(self, page: _Page, error: object) -> None:
        """Record an uncaught exception from the scripts of `page`."""
        if self._withholds_tab(page):
            return
        self.record(BrowserEvent(kind='page_error', level='error', message=str(error)))

    def _on_response(self, response: _Response) -> None:
        """Record a response, so the agent can find the request a page made for its data."""
        if self._withholds_request(response.request):
            return
        self.record(
            BrowserEvent(
                kind='response',
                level='error' if response.status >= 400 else 'info',
                message='',
                url=response.url,
                method=response.request.method,
                status=response.status,
            )
        )

    def _on_request_failed(self, request: _FailedRequest) -> None:
        """Record a request the network layer never completed.

        Requests the egress policy aborts arrive here too, but the guard has
        already recorded those with their reason, so they are dropped to keep one
        entry per refusal.
        """
        failure = request.failure or 'failed'
        if failure == _ABORTED_FAILURE or self._withholds_request(request):
            return
        self.record(
            BrowserEvent(kind='request_failed', level='error', message=failure, url=request.url, method=request.method)
        )

    async def ensure_page(self) -> _Page:
        """Return the active page, launching Chromium lazily on the first call.

        Tool calls in one model response run concurrently, so the launch is
        serialized: the first caller runs it under the lock and the rest observe
        the populated `page` (or the launch error) instead of launching a second
        Chromium.

        A launch that fails raises `BrowserUnavailableError`, which the tools turn
        into a result rather than an exception. The recorded failure is cleared
        once it has been reported, so a later call tries again: an agent that just
        installed the browser gets one, instead of a session that refuses for the
        rest of the run.
        """
        if self.launch_error is not None:
            raise BrowserUnavailableError(self.launch_error)
        if self.page is None:
            async with self._launch_lock:
                if self.page is None and self.launch_error is None:
                    if self._driver_cm is None:
                        # Not a `BrowserUnavailableError`: nothing the model does can
                        # fix a capability that was never started, so this one ends
                        # the run rather than becoming a tool result.
                        raise RuntimeError(
                            'PlaywrightBrowser is not running: browser tools need a run with PlaywrightBrowser active, '
                            'or an entered PlaywrightBrowserSession.'
                        )
                    await self._launch()
            if self.launch_error is not None:
                raise BrowserUnavailableError(self.launch_error)
            if self.page is None:
                raise BrowserUnavailableError('Browser failed to launch.')  # pragma: no cover
        if self._cdp_context == 'default':
            await self._leave_tabs_off_the_web()
            await self._validate_default_context_pages(self.pages)
        return self.page

    async def _leave_tabs_off_the_web(self) -> None:
        """Stop using every tracked tab that moved off the web, and refuse the call that found one.

        The tab is neither navigated nor closed: in the default context it can be the
        profile owner's, so it stays open in the browser, unwired and unlisted, the way
        attaching leaves such a tab out. The active tab moves to another tracked one, or
        to a new blank tab when none is left, so the next call works. The blank tab opens
        whenever the active pointer names a tab the session no longer tracks, so an open
        that failed is retried on the next call rather than handing the dropped tab back,
        whatever URL it shows by then.
        """
        left = [(page, url) for page in self.pages if (url := self._off_web_document(page)) is not None]
        for page, _ in left:
            # Every listener `_wire_page` added, so the tab reports nothing more.
            for event, handler in (
                ('popup', self._on_popup),
                ('console', self._on_console),
                ('pageerror', self._page_error_listeners[page]),
                ('response', self._on_response),
                ('requestfailed', self._on_request_failed),
                ('dialog', self._on_dialog),
                ('close', self._on_page_closed),
                *((event, self._frame_listeners[page]) for event in _FRAME_EVENTS),
            ):
                page.remove_listener(event, handler)
            # The same bookkeeping as a tab that closed.
            self._on_page_closed(page)
        if self.page is not None and self.page not in self.pages:
            # The tab was dropped by this call or by one whose open failed, or it was the last one and closed.
            await self._bounded(self.open_tab())
        if not left:
            return
        raise BrowserUnavailableError(self._off_web_tab_message([url for _, url in left]))

    async def _validate_default_context_pages(self, pages: Sequence[_Page]) -> None:
        """Check loaded documents before listeners or tools can expose their contents.

        Request routes cannot check documents loaded before attachment. Recheck
        every tab because listing reads inactive titles and closing the active
        tab can select another inherited page. A document that passed is not checked
        again, and one deadline covers the whole check: a call that runs out of time
        is refused as one to retry, and the next starts from what this one admitted.
        """
        try:
            async with asyncio.timeout(_DOCUMENT_CHECK_DEADLINE_MS / 1000):  # noqa: TID251  (not converted to anyio yet)
                for page in pages:
                    for index, frame in enumerate(page.frames):
                        await self._check_inherited_frame(frame, top_level=index == 0)
        except TimeoutError:
            raise BrowserUnavailableError(
                'The default CDP context holds more documents than one call can check against the browser '
                f'policy in {_DOCUMENT_CHECK_DEADLINE_MS // 1000} seconds. The documents checked so far are '
                'remembered: retry the call to check the rest.'
            ) from None

    async def _check_inherited_frame(self, frame: _Frame, *, top_level: bool) -> None:
        """Refuse the call when `frame` holds a document the policy blocks, or has no URL to check yet.

        A document outside the web, top-level or a subframe other than an inline one, is
        refused whatever the policy says: in this mode it holds the profile's own state,
        such as its history or an extension's UI, and no request the policy could judge
        loaded it.
        """
        if not frame.url:
            # CDP can expose a cross-origin frame before its URL is populated.
            try:
                await frame.wait_for_load_state('domcontentloaded', timeout=_FRAME_URL_WAIT_MS)
            except PlaywrightTimeoutError:
                pass
            if not frame.url:
                raise BrowserUnavailableError(
                    'A frame in the default CDP context is still loading, so its document cannot be '
                    'checked against the browser policy yet. Retry the call in a moment.'
                )
        if frame.url.startswith(_ERROR_PAGE_SCHEME) or (
            not top_level and frame.url.startswith(_INLINE_SUBFRAME_PREFIXES)
        ):
            # Chromium's error page holds nothing from the origin that failed to load, and an
            # inline subframe's document came from a page this check covers, not a request.
            return
        if self._is_off_web(frame.url):
            # Reached when the URL arrived during the wait above: the next call leaves the tab out.
            raise BrowserUnavailableError(self._off_web_tab_message([frame.url]))
        admitted = (frame.url, top_level)
        if admitted in self._admitted_documents:
            return
        document = EgressRequest(url=frame.url, kind='navigation' if top_level else 'subframe', top_level=top_level)
        if (reason := await self.decide(document)) is None:
            self._admitted_documents.add(admitted)
            return
        raise BrowserUnavailableError(
            f'The default CDP context contains a document blocked by the browser policy '
            f'({reason}): {_url_origin(document.url)}. Close its tab in the provider browser, '
            'or navigate that tab to an allowed URL, then retry.'
        )

    async def _launch(self) -> None:
        """Start the driver and Chromium, then open the guarded page.

        The driver is entered once per session rather than once per attempt: a
        launch that failed is retried on the next tool call, and re-entering the
        context manager would start a second driver connection and leave the first
        one running until teardown.

        Each step runs under `launch_timeout_ms` -- the connect through
        Playwright's own `timeout`, the rest through `_bounded` -- because all of
        it happens inside a tool call holding the operation lock: a browser that
        accepts the connection and then never opens a context would stall the run
        with no deadline of its own. The auto-install download inside `_connect`
        is the documented exception.
        """
        assert self._driver_cm is not None
        # Resolve storage state before starting the driver or launching/attaching to a browser,
        # so an invalid resolver fails closed without launching Chromium or provisioning a remote browser.
        await self._resolve_storage_state_unlocked()
        if self._driver is None:
            self._driver = await self._driver_cm.__aenter__()
            self._driver_entered = True
        # An attempt that connected and then failed to build its context left a browser
        # behind. It is closed before another is started, since teardown holds only the
        # latest handle; a close that fails keeps the handle so teardown can try again.
        if self._browser is not None:
            stale = self._browser
            await self._bounded(stale.close())
            self._browser = None
            await self._profile_stack.aclose()
        self._browser_context_id = None
        self._frame_ids.clear()
        self._targets.clear()
        self._pending_child_replies.clear()
        browser = await self._connect(self._driver)
        if browser is None:
            return
        # Assigned before the context and page are built, so teardown closes Chromium
        # even when a later setup step raises.
        self._browser = browser
        if self._cdp_context == 'default':
            if not browser.contexts:
                raise BrowserUnavailableError('The CDP browser has no default context.')
            context = browser.contexts[0]
            self._context = context
            # The inherited pages keep running while the checks below wait on a lookup or a
            # loading frame, so the guards go on first.
            await self._install_guards(context)
            # A tab showing anything outside the web, such as the browser's own start page or an
            # extension's frame, is left out whatever the policy says, rather than failing every
            # attach to a browser that opened on one.
            pages = [page for page in context.pages if self._off_web_document(page) is None]
            if len(pages) > _MAX_TABS:
                raise BrowserUnavailableError(
                    f'The default CDP context has more than {_MAX_TABS} tabs. Close some first.'
                )
            if not pages:
                pages = [await self._bounded(context.new_page())]
            await self._check_every_request(pages)
            await self._validate_default_context_pages(pages)
        else:
            # Blocked workers stay off the request path even with Playwright's worker routing
            # off; downloads have no tool-level contract.
            context = await self._bounded(
                browser.new_context(
                    storage_state=self._storage_state,
                    service_workers='block',
                    accept_downloads=False,
                )
            )
            self._context = context
            await self._install_guards(context)
            # On before the page exists, so the page's own requests are paused from the start.
            await self._check_every_request([])
            pages = [await self._bounded(context.new_page())]
            await self._close_startup_window(browser)
            await self._track_pages(pages)
        for page in pages:
            self._wire_page(page)
            self.pages.append(page)
        self.page = pages[0]

    async def _close_startup_window(self, browser: PlaywrightBrowserHandle) -> None:
        """Close the window a launched browser opened in a context of its own, now that the session has one open."""
        if self._cdp_url is not None:
            return
        for context in browser.contexts:
            if context is not self._context:
                for page in context.pages:
                    await self._bounded(page.close())

    @staticmethod
    def _off_web_tab_message(urls: Sequence[str]) -> str:
        """The error for a default-context tab found showing a page outside the web.

        Each page is named by its scheme and authority only: the rest of such a URL can
        be the document itself, such as a `data:` URL's content or a `file:` path.
        """
        pages = ', '.join(_url_origin(url) for url in urls)
        return (
            f'A tab in the default CDP context is showing a page the agent cannot read ({pages}). The agent '
            'stops using that tab, which stays open in the browser. Retry the call.'
        )

    def _off_web_document(self, page: _Page) -> str | None:
        """The URL of the first document in `page` the session never exposes, or `None` when there is none.

        That is a top-level page outside the web, or a subframe outside it other than an
        inline one. Extensions inject such frames into the pages they run on, such as a
        password manager's menu, and the frame holds the extension's own UI, which
        `snapshot` would read along with the page.
        """
        for index, frame in enumerate(page.frames):
            withheld = self._is_off_web(frame.url) if index == 0 else self.withholds_subframe(frame.url)
            if withheld:
                return frame.url
        return None

    @property
    def cdp_context(self) -> CdpContextMode:
        """Which browser context the session uses."""
        return self._cdp_context

    def withholds_subframe(self, url: str) -> bool:
        """Whether the session keeps a subframe showing `url` from the agent.

        In the default context that is a subframe showing a document outside the web other than
        an inline one; a tab holding it is left out too. Other contexts withhold no subframe.
        """
        return (
            self._cdp_context == 'default' and self._is_off_web(url) and not url.startswith(_INLINE_SUBFRAME_PREFIXES)
        )

    def _withholds_tab(self, page: _Page | None) -> bool:
        """Whether the default context keeps what `page` reports from the agent while it holds a withheld document.

        Console messages, page errors and dialogs do not say which frame produced them, so the
        whole tab is left out until the next call drops it. A page can report thousands of them, so
        a wired page keeps its verdict until one of its frames changes.
        """
        if self._cdp_context != 'default' or page is None:
            return False
        withheld = self._withheld_tabs.get(page)
        if withheld is None:
            withheld = self._off_web_document(page) is not None
            # An unwired page reports no frame changes, so its verdict is not kept.
            if page in self._frame_listeners:
                self._withheld_tabs[page] = withheld
        return withheld

    def _on_frames_changed(self, page: _Page, frame: object) -> None:
        """Forget the verdict on `page`: a frame of it was attached, navigated or detached."""
        self._withheld_tabs.pop(page, None)

    def _withholds_request(self, request: _FailedRequest) -> bool:
        """Whether the session keeps `request` from the agent: one a subframe it withholds makes or loads.

        A main-frame request is kept: the tab guard judges that frame's document, and a refused
        top-level navigation is what `failure_since_operation_start` reports. A request whose frame
        cannot be read anymore is judged by its own URL.
        """
        if self._cdp_context != 'default':
            return False
        try:
            frame = request.frame
            if frame.parent_frame is None:
                return False
            frame_url = frame.url
        except PlaywrightError:
            frame_url = ''
        return self.withholds_subframe(request.url) or self.withholds_subframe(frame_url)

    @staticmethod
    def _is_off_web(url: str) -> bool:
        """Whether a default-context tab's page is one the session never exposes: anything but a web page or a blank one.

        Covers the browser's own pages (`chrome://newtab/`, settings, history),
        extension pages, and `file:`, `data:` and `blob:` documents. Chromium's
        error page stays in: it holds nothing from the origin that failed to load.
        A tab that reports no URL yet is still loading, and stays in for the
        document check to wait on.
        """
        return bool(url) and url != _BLANK_PAGE and not url.startswith((_ERROR_PAGE_SCHEME, *_WEB_URL_PREFIXES))

    async def _install_guards(self, context: PlaywrightBrowserContext) -> None:
        """Keep requests of `context` on a path routes see, and route them when the policy enforces anything.

        A context the session did not create keeps the service-worker setting it was
        created with, so registrations are refused the way `service_workers='block'`
        refuses them, whatever the policy. Playwright routes a worker's requests like a
        page's unless `PLAYWRIGHT_DISABLE_SERVICE_WORKER_NETWORK` is set, and the refusal
        covers that case too. It reaches each document created or navigated from now on:
        documents already loaded can register a worker until they navigate.

        Under an enforced policy, every context also gets `_ENFORCED_POLICY_PAGE_SCRIPT`,
        with the same reach.
        """
        if self._cdp_context == 'default':
            await self._bounded(context.add_init_script(script=_BLOCK_SERVICE_WORKER_REGISTRATION))
        if not self.policy.enforced():
            return
        await self._bounded(context.route('**/*', self._route_guard))
        # A network route never sees a WebSocket, so sockets get a guard of their own.
        await self._bounded(context.route_web_socket('**/*', self._websocket_guard))
        await self._bounded(context.add_init_script(script=_ENFORCED_POLICY_PAGE_SCRIPT))

    async def _check_every_request(self, pages: Sequence[PlaywrightPage]) -> None:
        """Ask the policy about HTTP requests at the browser target, alongside the route guard.

        The route handler covers only what Playwright asks it about, while interception at the
        browser target pauses each URL Chromium loads through it. `pages`, the ones already open, are
        tracked first, so the session can tell which paused requests are its own from the first one.
        """
        if not self.policy.enforced():
            return
        await self._track_pages(pages)
        assert self._browser is not None
        cdp = await self._open_cdp_session(self._browser.new_browser_cdp_session())
        cdp.on('Fetch.requestPaused', partial(self._on_paused_request, cdp))
        patterns = [
            {'urlPattern': '*'},
            {'urlPattern': '*', 'resourceType': 'Document', 'requestStage': 'Response'},
        ]
        await self._bounded(cdp.send('Fetch.enable', {'patterns': patterns}))

    def _on_paused_request(self, cdp: _CDPSession, event: dict[str, object]) -> None:
        self._spawn(self._settle_paused_request(cdp, event))

    async def _settle_paused_request(self, cdp: _CDPSession, event: dict[str, object]) -> None:
        """Check a paused request, and fail it when the check raises, so none stays paused."""
        try:
            verdict = await self._decide_paused_event(cdp, event)
        except Exception as exc:
            request = event['request']
            assert is_str_keyed_dict(request)
            url = str(request['url'])
            # The URL is recorded only for a request known to be the session's.
            owned = self._cdp_url is None or str(event.get('frameId')) in self._frame_ids
            recorded = None if not owned else _url_origin(url) if self._cdp_context == 'default' else url
            message = f'the egress policy check raised {type(exc).__name__}'
            self.record(BrowserEvent(kind='request_blocked', level='error', message=message, url=recorded))
            await cdp.send('Fetch.failRequest', {'requestId': event['requestId'], 'errorReason': 'Failed'})
            return
        if verdict is _PausedOutcome.CONTINUE:
            await cdp.send('Fetch.continueRequest', {'requestId': event['requestId']})
        elif verdict is _PausedOutcome.STRIP_SPECULATION_RULES:
            await self._continue_response(cdp, event)
        else:
            request = event['request']
            assert is_str_keyed_dict(request)
            self._record_refusal(str(request['url']), verdict, tracked=str(event['frameId']) in self._frame_ids)
            # `Failed` reads as `_ABORTED_FAILURE`, so the refusal is not recorded a second time.
            await cdp.send('Fetch.failRequest', {'requestId': event['requestId'], 'errorReason': 'Failed'})

    async def _open_cdp_session(self, opening: Awaitable[_CDPSession]) -> _CDPSession:
        """Narrow Playwright's untyped `CDPSession` to what the session uses, under `launch_timeout_ms`."""
        return await self._bounded(opening)

    async def _track_pages(self, pages: Sequence[PlaywrightPage]) -> None:
        if self.policy.enforced():
            for page in pages:
                await self._track_frames(page)

    async def _track_frames(self, page: PlaywrightPage) -> None:
        """Learn the session's browser context and the frames of `page`.

        A browser reached over `cdp_url` can hold other contexts, whose requests are left alone.
        """
        assert self._context is not None
        cdp = await self._open_cdp_session(self._context.new_cdp_session(page))
        cdp.on('Page.frameAttached', self._on_frame_attached)
        cdp.on('Target.attachedToTarget', partial(self._on_child_target, cdp, ()))
        cdp.on('Target.receivedMessageFromTarget', partial(self._on_child_message, cdp, ()))
        await self._bounded(cdp.send('Target.setAutoAttach', _AUTO_ATTACH))
        await self._bounded(cdp.send('Page.enable'))
        info = await self._bounded(cdp.send('Target.getTargetInfo'))
        assert is_str_keyed_dict(info)
        target = info['targetInfo']
        assert is_str_keyed_dict(target)
        self._browser_context_id = str(target['browserContextId'])
        self._remember_target(target)
        tree = await self._bounded(cdp.send('Page.getFrameTree'))
        assert is_str_keyed_dict(tree)
        self._add_frame_tree(tree['frameTree'])

    def _remember_target(self, target: dict[str, object]) -> str | None:
        if (target_id := target.get('targetId')) is None:
            return None
        key = str(target_id)
        if key not in self._targets and len(self._targets) >= _MAX_CACHED_TARGETS:
            del self._targets[next(iter(self._targets))]
        raw_context_id = target.get('browserContextId')
        context_id = raw_context_id if isinstance(raw_context_id, str) else None
        self._targets[key] = _TargetInfo(context_id, str(target.get('type', '')))
        return key

    def _on_child_target(self, cdp: _CDPSession, parents: tuple[str, ...], event: dict[str, object]) -> None:
        info = event['targetInfo']
        assert is_str_keyed_dict(info)
        self._remember_target(info)
        path = (*parents, str(event['sessionId']))
        # Each level wraps the whole message again, so setup stops at this depth.
        if len(path) <= _MAX_CHILD_DEPTH:
            self._spawn(self._set_up_child_target(cdp, path, str(info['type'])))

    def _on_child_message(self, cdp: _CDPSession, parents: tuple[str, ...], event: dict[str, object]) -> None:
        """Follow the targets a child attaches, which arrive wrapped in a message from that child."""
        message: object = json.loads(str(event['message']))
        assert is_str_keyed_dict(message)
        method, params = message.get('method'), message.get('params')
        path = (*parents, str(event['sessionId']))
        if method == 'Target.attachedToTarget':
            assert is_str_keyed_dict(params)
            self._on_child_target(cdp, path, params)
        elif method == 'Target.receivedMessageFromTarget':
            assert is_str_keyed_dict(params)
            self._on_child_message(cdp, path, params)
        elif method == 'Page.frameAttached':
            assert is_str_keyed_dict(params)
            self._on_frame_attached(params)
        elif isinstance(message_id := message.get('id'), int):
            if is_str_keyed_dict(result := message.get('result')) and 'frameTree' in result:
                self._add_frame_tree(result['frameTree'])
            if (reply := self._pending_child_replies.get(message_id)) is not None:
                reply.set()

    async def _set_up_child_target(self, cdp: _CDPSession, path: tuple[str, ...], target_type: str) -> None:
        """Apply the context script and watch for further children, then let the target run."""
        if target_type == 'worker':
            await self._send_to_child(cdp, path, 'Runtime.evaluate', {'expression': _ENFORCED_POLICY_CHILD_SCRIPT})
        elif target_type == 'iframe':
            # A frame in the same process as its parent has no target, so its id is learned here
            # before the iframe is resumed and its scripts can start making requests.
            await self._send_to_child(cdp, path, 'Page.enable', {})
            reply_id = next(self._message_ids)
            replied = anyio.Event()
            self._pending_child_replies[reply_id] = replied
            try:
                await self._send_to_child(cdp, path, 'Page.getFrameTree', {}, message_id=reply_id)
                await self._bounded(replied.wait())
            finally:
                self._pending_child_replies.pop(reply_id, None)
        await self._send_to_child(cdp, path, 'Target.setAutoAttach', _AUTO_ATTACH)
        await self._send_to_child(cdp, path, 'Runtime.runIfWaitingForDebugger', {})

    async def _send_to_child(
        self,
        cdp: _CDPSession,
        path: tuple[str, ...],
        method: str,
        params: dict[str, object],
        *,
        message_id: int | None = None,
    ) -> None:
        # Chromium rejects a message whose id is still in flight, so each gets its own.
        for index, session_id in enumerate(reversed(path)):
            resolved_message_id = message_id if index == 0 and message_id is not None else next(self._message_ids)
            message = json.dumps({'id': resolved_message_id, 'method': method, 'params': params})
            method, params = 'Target.sendMessageToTarget', {'sessionId': session_id, 'message': message}
        await cdp.send(method, params)

    def _on_frame_attached(self, event: dict[str, object]) -> None:
        self._frame_ids.add(str(event['frameId']))

    def _add_frame_tree(self, tree: object) -> None:
        assert is_str_keyed_dict(tree)
        frame = tree['frame']
        assert is_str_keyed_dict(frame)
        self._frame_ids.add(str(frame['id']))
        children = tree.get('childFrames', [])
        assert is_object_list(children)
        for child in children:
            self._add_frame_tree(child)

    def _owns_request(self, frame_id: str, target: _TargetInfo | None) -> bool:
        """Whether a paused request is the session's to decide."""
        # A launched browser holds nothing but the session's own context.
        if self._cdp_url is None:
            return True
        if target is None:
            return frame_id in self._frame_ids
        return target.browser_context_id == self._browser_context_id

    async def _decide_paused_event(self, cdp: _CDPSession, event: dict[str, object]) -> _PausedOutcome | str:
        """Return whether to continue, strip response headers, or fail (with a refusal reason)."""
        frame_id = str(event['frameId'])
        if 'responseStatusCode' in event:
            owned = (
                self._cdp_url is None
                or frame_id in self._frame_ids
                or self._owns_request(frame_id, await self._target(cdp, frame_id))
            )
            return _PausedOutcome.STRIP_SPECULATION_RULES if owned else _PausedOutcome.CONTINUE
        request = event['request']
        assert is_str_keyed_dict(request)
        url = str(request['url'])
        if not url.startswith(_WEB_URL_PREFIXES):
            return _PausedOutcome.CONTINUE
        resource_type = str(event['resourceType']).lower()
        is_document = resource_type == 'document'
        if not is_document and (self._cdp_url is None or frame_id in self._frame_ids):
            owned, top_level = True, False
        else:
            target = await self._target(cdp, frame_id)
            owned = self._owns_request(frame_id, target)
            top_level = is_document and target is not None and target.type == 'page'
        if not owned:
            return _PausedOutcome.CONTINUE
        kind = request_kind(resource_type, is_navigation=is_document, top_level=top_level)
        reason = await self._decide_paused(
            EgressRequest(
                url=url, kind=kind, resource_type=resource_type, method=str(request['method']), top_level=top_level
            )
        )
        return _PausedOutcome.CONTINUE if reason is None else reason

    async def _decide_paused(self, request: EgressRequest) -> str | None:
        """Why the policy refuses a paused request, or `None` to allow it."""
        reason = await self.decide(request)
        if reason is None and request.resource_type == 'xhr':
            # Chromium reports both as XHR, so the policy is asked about each.
            return await self.decide(replace(request, resource_type='fetch'))
        return reason

    def _record_refusal(self, url: str, reason: str, *, tracked: bool) -> None:
        """Record a refused request, with less detail in the default context."""
        if self._cdp_context == 'default':
            # The URL can belong to a tab the agent does not see, so only its origin is recorded,
            # and the reason, which can quote the URL, is kept only for the session's own tabs.
            url = _url_origin(url)
            if not tracked:
                reason = 'refused by the egress policy'
        self.record(BrowserEvent(kind='request_blocked', level='warning', message=reason, url=url))

    async def _continue_response(self, cdp: _CDPSession, event: dict[str, object]) -> None:
        """Pass a document on without the response header that asks Chromium to load other URLs itself."""
        headers = event.get('responseHeaders', [])
        assert is_object_list(headers)
        kept = [h for h in headers if is_str_keyed_dict(h) and str(h['name']).lower() != 'speculation-rules']
        if len(kept) == len(headers):
            await cdp.send('Fetch.continueRequest', {'requestId': event['requestId']})
            return
        try:
            await cdp.send(
                'Fetch.continueResponse',
                {
                    'requestId': event['requestId'],
                    'responseCode': event['responseStatusCode'],
                    'responsePhrase': str(event.get('responseStatusText') or 'OK'),
                    'responseHeaders': kept,
                },
            )
        except Exception:
            # Fail closed so a rejected rewrite never leaves the response paused to resume with
            # `Speculation-Rules` intact on disconnect, without recording a policy error.
            await cdp.send('Fetch.failRequest', {'requestId': event['requestId'], 'errorReason': 'Failed'})

    async def _target(self, cdp: _CDPSession, frame_id: str) -> _TargetInfo | None:
        """The `(browserContextId, type)` for the target whose id is `frame_id`, which a main frame shares with its page."""
        if (cached := self._targets.get(frame_id)) is not None:
            return cached
        result = await cdp.send('Target.getTargets', {'filter': [{}]})
        assert is_str_keyed_dict(result)
        targets = result['targetInfos']
        assert is_object_list(targets)
        matched: dict[str, object] | None = None
        for target in targets:
            assert is_str_keyed_dict(target)
            if self._remember_target(target) == frame_id:
                matched = target
        if matched is not None:
            self._remember_target(matched)
        return self._targets.get(frame_id)

    async def _bounded(self, awaitable: Awaitable[_T]) -> _T:
        """Run a setup step that has no `timeout` parameter under `launch_timeout_ms`.

        A configured `0` keeps Playwright's meaning of "no deadline", the same way
        the per-call deadlines treat it.
        """
        if self._launch_timeout_ms == 0:
            return await awaitable
        try:
            async with asyncio.timeout(self._launch_timeout_ms / 1000):  # noqa: TID251  (not converted to anyio yet)
                return await awaitable
        except TimeoutError as exc:
            # Raised as a Playwright timeout so the tools map it like any other
            # deadline they already handle.
            raise PlaywrightTimeoutError(f'Timeout {self._launch_timeout_ms}ms exceeded.') from exc

    async def _connect(self, pw: PlaywrightDriver) -> PlaywrightBrowserHandle | None:
        """Attach to or start a browser, or record why none is available.

        Both paths are bounded by `launch_timeout_ms`: a `cdp_url` pointing at an
        unresponsive endpoint would otherwise hold the operation lock with no
        deadline at all. The auto-install download is deliberately left unbounded,
        since a first-run browser fetch legitimately outlasts an action timeout.

        A launched browser gets Chromium's renderer sandbox, which Playwright
        leaves off by default. This capability exists to open pages nobody vetted,
        and the sandbox is what keeps a compromised renderer inside the browser.
        A browser reached over `cdp_url` is already running, so its own
        configuration decides this. Under an enforced policy, a launched browser also
        gets `_enforced_policy_launch_args`, and `_launch_proxy` decides what it
        connects through.
        """
        cdp_url = await self._resolve_cdp_url_unlocked()
        if cdp_url is not None:
            try:
                # Without `no_defaults`, Playwright makes the default context save downloads to
                # its own temporary directory and emulates focus in the user's tabs.
                return await pw.chromium.connect_over_cdp(
                    cdp_url, timeout=self._launch_timeout_ms, no_defaults=self._cdp_context == 'default'
                )
            except PlaywrightError as exc:
                raise PlaywrightError(_without_endpoint_credentials(str(exc), cdp_url)) from exc
        if await anyio.Path(pw.chromium.executable_path).exists():
            return await self._launch_chromium(pw)
        # Binary genuinely absent: raise a clear install hint, or fetch it when
        # opted in. A launch failure with the binary present (sandbox, missing
        # system libs, no display) is left to surface as its own error rather than
        # being masked as "Chromium is not installed".
        browser = await self._install_and_retry(pw) if self._auto_install_chromium else None
        if browser is None:  # pragma: no branch
            if self.launch_error is None:
                self.launch_error = _CHROMIUM_MISSING_MESSAGE
            # The model hears about this through the tool result and a trace shows
            # the failed operation. Neither reaches a developer reading a terminal.
            warnings.warn(self.launch_error, BrowserUnavailableWarning, stacklevel=2)
        return browser

    async def _launch_chromium(self, pw: PlaywrightDriver) -> PlaywrightBrowserHandle:
        """Launch Chromium, with a window on a profile holding `DESKTOP_APP_BLOCK` under an enforced policy.

        Only `launch_persistent_context` takes a profile, and the context it opens is left unused. A headless launch runs
        `chrome-headless-shell`, which opens no desktop apps.
        """
        args = await _enforced_policy_launch_args() if self.policy.enforced() else ()
        proxy = await self._launch_proxy()
        if self._headless or not self.policy.enforced():
            return await pw.chromium.launch(
                headless=self._headless,
                chromium_sandbox=self._chromium_sandbox,
                timeout=self._launch_timeout_ms,
                args=args,
                proxy=proxy,
            )
        async with AsyncExitStack() as stack:
            directory = await anyio.to_thread.run_sync(
                partial(tempfile.TemporaryDirectory[str], prefix='pydantic-ai-chromium-', ignore_cleanup_errors=True)
            )
            stack.push_async_callback(anyio.to_thread.run_sync, directory.cleanup)
            profile = directory.name
            settings = anyio.Path(profile) / 'Default'
            await settings.mkdir()
            await (settings / 'Preferences').write_text(json.dumps(DESKTOP_APP_BLOCK), 'utf-8')
            context = await pw.chromium.launch_persistent_context(
                profile,
                headless=False,
                chromium_sandbox=self._chromium_sandbox,
                timeout=self._launch_timeout_ms,
                args=args,
                proxy=proxy,
            )
            # Chromium launched, so its profile is kept until that browser is closed.
            self._profile_stack.push_async_exit(stack.pop_all())
        assert context.browser is not None
        return context.browser

    async def _launch_proxy(self) -> ProxySettings | None:
        """The proxy a launched Chromium connects through, started on first use, or `None` to keep its own settings.

        `None` without the address block, and when a proxy is already set: replacing it would cut off a host that
        reaches the web only through it. A proxy is set when the `http_proxy`, `https_proxy` or `all_proxy` variable
        is, or on macOS and Windows when the system settings hold an HTTP, HTTPS or SOCKS proxy. A `socks_proxy`
        variable does not count, since Chromium ignores it. The system settings are read directly because
        `urllib.request.getproxies` skips them whenever any `*_proxy` variable is set, `NO_PROXY` included.

        A proxy set any other way, such as a PAC script, a Linux desktop setting, `socks_proxy` alone, or a SOCKS-only
        macOS system setting under Python 3.11, isn't detected: the browser still connects through the local proxy,
        so a host it can reach only through that proxy fails.

        The proxy applies the private-address block to every address it dials, so a name that resolved to a public
        address for the route guard cannot reach a private one when Chromium connects. `<-loopback>` is passed
        explicitly, so loopback and link-local hosts go through the proxy whatever
        `PLAYWRIGHT_DISABLE_FORCED_CHROMIUM_PROXIED_LOOPBACK` says.
        """
        if not self.policy.block_private_addresses:
            return None
        proxies = set(getproxies_environment()) & {'http', 'https', 'all'}
        if sys.platform == 'darwin':
            from urllib.request import getproxies_macosx_sysconf

            proxies |= set(getproxies_macosx_sysconf()) & {'http', 'https', 'all', 'socks'}
        elif sys.platform == 'win32':
            from urllib.request import getproxies_registry

            proxies |= set(getproxies_registry()) & {'http', 'https', 'all', 'socks'}
        if proxies:
            return None
        if self._proxy is None:
            port = await self._proxy_stack.enter_async_context(socks_proxy(PRIVATE_ADDRESS_BLOCK))
            self._proxy = {'server': f'socks5://127.0.0.1:{port}', 'bypass': '<-loopback>'}
        return self._proxy

    async def _install_and_retry(self, pw: PlaywrightDriver) -> PlaywrightBrowserHandle | None:
        """Fetch Chromium and relaunch once.

        Returns the browser on success. On install failure it records a launch
        error carrying a bounded tail of the installer output (so the failure is
        diagnosable) and returns `None`.
        """
        install_output = await _auto_install_chromium()
        if install_output is None:
            return await self._launch_chromium(pw)
        self.launch_error = f'{_CHROMIUM_MISSING_MESSAGE}\nAuto-install failed:\n{install_output[-300:]}'
        return None

    async def decide(self, request: EgressRequest) -> str | None:
        """Why the policy refuses `request`, or `None` to allow it, resolving the host first if needed.

        Every enforcement point goes through here rather than calling `refuse`
        directly, so a name that points at a private address is caught wherever it
        is asked about: the route guard, the socket guard, the `navigate`
        pre-check, and the post-action re-check.
        """
        return await refusal_reason(self.policy, request)

    async def _route_guard(self, route: PlaywrightRoute, request: PlaywrightRequest) -> None:
        """Network-layer egress policy: abort what the policy refuses, pass the rest.

        Every request reaches here, whatever its type and whichever frame made it,
        so the policy is asked about all of them and decides which distinctions
        matter. The frame lookup can raise for a request whose frame is already
        gone; that request is treated as a top-level navigation, which is the
        strictest reading.
        """
        try:
            frame = request.frame
            top_level = frame == frame.page.main_frame
        except PlaywrightError:
            top_level = True
        kind = request_kind(request.resource_type, is_navigation=request.is_navigation_request(), top_level=top_level)
        reason = await self.decide(
            EgressRequest(
                url=request.url,
                kind=kind,
                resource_type=request.resource_type,
                method=request.method,
                top_level=top_level and kind == 'navigation',
            )
        )
        if reason is None:
            await route.continue_()
            return
        await self._abort(route, request, reason)

    async def _websocket_guard(self, websocket: PlaywrightWebSocketRoute) -> None:
        """Apply the egress policy to WebSocket connections.

        `context.route` never sees a WebSocket, so without this a page could open
        `ws://127.0.0.1:<port>` and talk to an internal service the HTTP guard
        refuses. A socket is asked about as `data`, the kind it belongs to, so the
        allowlist bounds it exactly as it bounds `fetch`; the guard is therefore
        installed whenever anything is enforced, not only for the address block.

        A socket that is permitted has to be connected explicitly: registering a
        handler at all takes Playwright out of its pass-through mode.
        """
        reason = await self.decide(
            EgressRequest(url=websocket.url, kind='data', resource_type='websocket', top_level=False)
        )
        if reason is not None:
            # `WebSocketRoute` does not expose its owning page or frame, so in the default
            # context refusals cannot be attributed to a tracked tab.
            self._record_refusal(websocket.url, reason, tracked=False)
            await websocket.close()
            return
        websocket.connect_to_server()

    async def _abort(self, route: PlaywrightRoute, request: PlaywrightRequest, reason: str) -> None:
        """Refuse a request and record why, so a blocked page is diagnosable."""
        if not self._withholds_request(request):
            tracked = False
            if self._cdp_context == 'default':
                try:
                    tracked = request.frame.page in self.pages
                except PlaywrightError:
                    tracked = False
            self._record_refusal(request.url, reason, tracked=tracked)
        await route.abort()

    def _wire_page(self, page: PlaywrightPage) -> None:
        """Subscribe to what a page reports, for the session's first page and every tab it opens.

        A tab the session does not listen to is a tab whose console output,
        requests and dialogs never reach the model, so every page goes through
        here rather than only the one the context started with.
        """
        page.on('popup', self._on_popup)
        page.on('console', self._on_console)
        on_page_error = partial(self._on_page_error, page)
        self._page_error_listeners[page] = on_page_error
        page.on('pageerror', on_page_error)
        page.on('response', self._on_response)
        page.on('requestfailed', self._on_request_failed)
        page.on('dialog', self._on_dialog)
        page.on('close', self._on_page_closed)
        if self._cdp_context == 'default':
            on_frames_changed = partial(self._on_frames_changed, page)
            self._frame_listeners[page] = on_frames_changed
            for event in _FRAME_EVENTS:
                page.on(event, on_frames_changed)

    def _spawn(self, coro: Coroutine[object, object, None]) -> None:
        """Run work a synchronous page event cannot await, keeping a strong task reference.

        Playwright delivers page events from its own receive task, so answering a
        dialog or closing a refused tab -- both async -- can only be scheduled from
        here. A task nobody holds can be garbage collected mid-flight.
        """
        task = asyncio.create_task(coro)
        self._event_tasks.add(task)
        task.add_done_callback(self._event_task_done)

    def _event_task_done(self, task: asyncio.Task[None]) -> None:
        """Release a finished event task and retrieve any error it carried."""
        self._event_tasks.discard(task)
        if not task.cancelled():
            task.exception()

    def _on_popup(self, popup: PlaywrightPage) -> None:
        """Track a tab the site opened, or close it when the session is already full.

        The page is kept rather than closed: a `target="_blank"` link, a sign-in
        popup and a payment step all arrive this way, and closing them made those
        flows impossible to complete. It does not become active -- the model
        selects it through the `tabs` tool -- so a popup cannot take the page out
        from under the operation that triggered it.
        """
        if len(self.pages) >= _MAX_TABS:
            self.record(
                BrowserEvent(
                    kind='popup_closed',
                    level='warning',
                    message=f'tab limit of {_MAX_TABS} reached',
                    url=popup.url,
                )
            )
            self._spawn(popup.close())
            return
        self.record(BrowserEvent(kind='popup_opened', level='info', message='opened by the page', url=popup.url))
        self._wire_page(popup)
        self.pages.append(popup)
        if self.policy.enforced():
            self._spawn(self._track_frames(popup))

    def _on_page_closed(self, closed: object) -> None:
        """Drop a tab that has closed, and move the active pointer off it."""
        self.pages = [page for page in self.pages if page is not closed]
        self._page_error_listeners = {
            page: listener for page, listener in self._page_error_listeners.items() if page is not closed
        }
        self._frame_listeners = {
            page: listener for page, listener in self._frame_listeners.items() if page is not closed
        }
        self._withheld_tabs = {page: verdict for page, verdict in self._withheld_tabs.items() if page is not closed}
        if self.page is closed and self.pages:
            self.page = self.pages[-1]

    def _on_dialog(self, dialog: _Dialog) -> None:
        """Answer a dialog from the armed decision, and record what it said.

        Registering any handler takes Playwright out of its auto-dismiss mode and
        leaves the page blocked until the dialog is answered, so every path here
        answers. A `beforeunload` is accepted, as it is by Playwright on its own,
        so the navigation that raised it goes through. Every other dialog is
        dismissed unless `handle_next_dialog` armed an accepting decision:
        `alert` and `confirm` take the cancelling branch, and a `prompt` is left
        empty. A `beforeunload` does not consume that decision; it stays armed for
        the next `alert`, `confirm` or `prompt`.

        A dialog from a tab the default context leaves out is not recorded. An
        `alert`, `confirm` or `prompt` from it is dismissed without consuming the
        decision.
        """
        withheld = self._withholds_tab(dialog.page)
        if dialog.type == 'beforeunload':
            accepted, prompt_text = True, None
        elif withheld:
            accepted, prompt_text = False, None
        else:
            decision, self.dialog_decision = self.dialog_decision, None
            accepted = decision is not None and decision.accept
            prompt_text = decision.prompt_text if decision is not None else None
        if not withheld:
            self.record(
                BrowserEvent(
                    kind='dialog',
                    level='warning',
                    message=f'{dialog.type} {"accepted" if accepted else "dismissed"}: {dialog.message}',
                )
            )
        self._spawn(self._answer_dialog(dialog, accepted, prompt_text))

    async def _answer_dialog(self, dialog: _Dialog, accepted: bool, prompt_text: str | None) -> None:
        """Accept or dismiss a dialog. Errors are swallowed: the page may already be gone."""
        try:
            if accepted:
                await dialog.accept(prompt_text)
            else:
                await dialog.dismiss()
        except PlaywrightError:
            pass

    async def open_tab(self) -> _Page:
        """Open a blank tab in the same context, wire it, and make it active."""
        assert self._context is not None
        page = await self._context.new_page()
        self._wire_page(page)
        self.pages.append(page)
        if self.policy.enforced():
            await self._track_frames(page)
        self.page = page
        return page

    async def activate(self, page: _Page) -> _Page:
        """Make `page` the tab every tool acts on."""
        self.page = page
        await page.bring_to_front()
        return page

    async def close_tab(self, page: _Page) -> None:
        """Close a tab, moving the active pointer off it when it was the active one.

        The removal is repeated here rather than left to the `close` handler:
        whether Playwright has delivered that event yet must not decide which tab
        the next tool call acts on.
        """
        await page.close()
        self._on_page_closed(page)

    async def __aenter__(self) -> Self:
        """Arm the session. Cheap by design: no driver and no browser start here.

        The driver flag is cleared as well as set: a session entered a second time
        gets a fresh, unentered context manager, and a flag left over from the
        first use would have teardown exit a driver that was never started. A
        recorded launch failure is cleared for the same reason: it described the
        previous use, and keeping it would refuse every tool call of this one
        without ever trying to start a browser. So is an armed dialog decision,
        which would otherwise answer the first dialog of this use with an intent
        expressed during the last one.
        """
        self._driver_cm = async_playwright()
        self._driver = None
        self._driver_entered = False
        if self._storage_state_function is not None:
            self._storage_state = None
            self._storage_state_resolved = False
        if self._cdp_url_function is not None:
            self._cdp_url = None
        self.launch_error = None
        self.dialog_decision = None
        self._admitted_documents.clear()
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None, *_: object) -> None:
        """Release everything the session started, without masking the run's own failure.

        Page-event tasks are cancelled first so none outlives the browser it acts
        on. A `close()` failure still exits the driver and stops the proxy, and when the run is
        already unwinding the teardown error is dropped: the exception the caller
        is carrying is the one worth reporting.

        Teardown is shielded, so a run cancelled by an `anyio` scope still closes
        Chromium and exits the driver before the cancellation propagates: a
        cancelled wait for an in-flight page-event task would skip both closes and
        leave the processes running.
        """
        driver_cm = self._driver_cm
        self._driver_cm = None
        self._driver = None
        # No deadline: the deprecated `TemporalAgent` wrapper runs `wrap_run` in the workflow, where
        # a deadline becomes a durable timer that breaks replay of earlier histories.
        with anyio.CancelScope(shield=True):
            if self._event_tasks:
                for task in self._event_tasks:
                    task.cancel()
                await asyncio.gather(*self._event_tasks, return_exceptions=True)
                self._event_tasks.clear()
            if driver_cm is None:  # pragma: no cover
                return
            try:
                browser = self._browser
                if browser is not None:
                    self.page = None
                    self.pages = []
                    self._page_error_listeners = {}
                    self._frame_listeners = {}
                    self._withheld_tabs = {}
                    self._browser = None
                    try:
                        await browser.close()
                    finally:
                        # Cleared only after `browser.close()` disconnects CDP so any late
                        # `Fetch.requestPaused` event arriving during teardown still sees
                        # accurate ownership state.
                        self._browser_context_id = None
                        self._frame_ids.clear()
                        self._targets.clear()
                        self._pending_child_replies.clear()
                        await driver_cm.__aexit__(None, None, None)
                elif self._driver_entered:
                    await driver_cm.__aexit__(None, None, None)
            except Exception:
                if exc_type is None:
                    raise
            finally:
                self._proxy = None
                await self._profile_stack.aclose()
                await self._proxy_stack.aclose()


async def _moved_through_history(page: _Page, traverse: Callable[[], Awaitable[object]]) -> bool:
    """Run a `go_back`/`go_forward` traversal, and say whether it moved the page.

    Playwright returns `None` both when there is no history entry and after a same-document traversal, such as a
    `history.pushState` route or a `#hash` entry, since only a new document has a response. So a `None` result counts
    as no move only when the URL didn't change either. `traverse` starts the traversal only once the URL before it
    has been read.
    """
    before = page.url
    return await traverse() is not None or page.url != before


class PlaywrightBrowserToolset(FunctionToolset[AgentDepsT]):
    """Async Playwright-backed browser tools: navigate, interact, extract, screenshot, run JS, inspect.

    The tools read the active page from a shared `PlaywrightBrowserSession`, which
    `PlaywrightBrowser.wrap_run` populates lazily on the first tool call. Use the
    toolset through `PlaywrightBrowser`, or supply a session held open with
    `async with` when driving the toolset directly.

    Page text is extracted with Playwright itself (`inner_text`), across the main
    frame and the child frames the session does not withhold, and every textual
    result is truncated to `max_content_tokens`; no HTML-to-Markdown dependency is pulled in. `screenshot`
    returns a `ToolReturn` carrying `BinaryContent` so vision models see the image
    natively instead of a base64 string bloating the text context.

    Each operation runs inside an OpenTelemetry span, and browser events the page
    produced during it (console output, responses, refused requests) are attached
    to that span as events.
    """

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        """List the tools, refusing a run under `Egress`, which this browser does not go through.

        The capability refuses in `before_run`, which neither a deferred capability nor a toolset handed to the agent
        directly reaches, so the toolset refuses as well.
        """
        refuse_under_egress(ctx, 'PlaywrightBrowser')
        return await super().get_tools(ctx)

    def __init__(
        self,
        *,
        session: PlaywrightBrowserSession,
        screenshot_on_navigate: bool = False,
        max_content_tokens: int = DEFAULT_MAX_CONTENT_TOKENS,
        action_timeout_ms: int = DEFAULT_ACTION_TIMEOUT_MS,
        navigation_timeout_ms: int = DEFAULT_NAVIGATION_TIMEOUT_MS,
    ) -> None:
        if max_content_tokens < 0:
            raise ValueError('max_content_tokens must be greater than or equal to 0')
        if action_timeout_ms < 0:
            raise ValueError('action_timeout_ms must be greater than or equal to 0')
        if navigation_timeout_ms < 0:
            raise ValueError('navigation_timeout_ms must be greater than or equal to 0')
        super().__init__(id='playwright')
        self._session = session
        # The session's policy, never a separate one. These checks and the route
        # guard the session installs are two layers of one decision: a toolset
        # holding its own policy could refuse what the guard allows, or -- worse --
        # let the guard send a request the tools would have refused, since the
        # guard acts first and the tool check only bounces the page afterwards.
        # Both layers therefore ask the session, which owns the policy.
        self._screenshot_on_navigate = screenshot_on_navigate
        self._max_content_tokens = max_content_tokens
        self._action_timeout_ms = action_timeout_ms
        self._navigation_timeout_ms = navigation_timeout_ms
        self._operation_lock = anyio.Lock(fast_acquire=True)
        # Page- and session-mutating tools are sequential so multiple calls in one
        # model response run in emission order rather than racing for `_operation_lock`.
        self.add_function(self.navigate, name='navigate', sequential=True)
        self.add_function(self.click, name='click', sequential=True)
        self.add_function(self.type_text, name='type_text', sequential=True)
        self.add_function(self.press_key, name='press_key', sequential=True)
        self.add_function(self.select_option, name='select_option', sequential=True)
        self.add_function(self.hover, name='hover', sequential=True)
        self.add_function(self.screenshot, name='screenshot')
        self.add_function(self.get_text, name='get_text')
        self.add_function(self.scroll, name='scroll', sequential=True)
        self.add_function(self.go_back, name='go_back', sequential=True)
        self.add_function(self.go_forward, name='go_forward', sequential=True)
        self.add_function(self.execute_js, name='execute_js', sequential=True)
        self.add_function(self.wait_for, name='wait_for')
        self.add_function(self.snapshot, name='snapshot')
        self.add_function(self.tabs, name='tabs', sequential=True)
        self.add_function(self.handle_next_dialog, name='handle_next_dialog', sequential=True)
        self.add_function(self.console_messages, name='console_messages')
        self.add_function(self.network_requests, name='network_requests')

    async def _frame_text(self, page: _Page, budget_ms: int) -> list[str]:
        """Return the text of each child frame that has any, newest layout first.

        Page-level reads stop at the frame boundary, so an embedded schedule,
        checkout step, or chat widget is absent from `inner_text` even though the
        model can see it in a `snapshot`. Reading the frames directly closes that
        gap for every tool that returns page text.

        Failures are skipped rather than raised: a frame can detach mid-read, and
        a missing embed should not turn a successful action into an error. A frame
        the session withholds is skipped too.
        """
        texts: list[str] = []

        async def sweep() -> None:
            for frame in page.frames[1:]:
                if self._session.withholds_subframe(frame.url):
                    continue
                try:
                    text = await frame.inner_text('body', timeout=budget_ms)
                except PlaywrightError:
                    continue
                # Checked again because the frame can navigate while it is read.
                if text.strip() and not self._session.withholds_subframe(frame.url):
                    texts.append(f'[frame {_without_credentials(frame.url)}]\n{text}')

        try:
            await asyncio.wait_for(sweep(), budget_ms / 1000)  # noqa: TID251  (not converted to anyio yet)
        except TimeoutError:
            pass
        return texts

    async def _page_text(self, page: _Page, timeout_ms: int | None = None) -> str:
        """Return the visible text of `page` and its child frames, truncated to the token budget.

        The page is passed in rather than re-acquired: every caller already holds
        the one it just acted on, and re-entering `ensure_page` here would be a
        second path into the launch machinery, raising `RuntimeError` where the
        callers only guard against `PlaywrightError`.
        """
        text = await page.inner_text('body', timeout=timeout_ms)
        frames = await self._frame_text(page, self._frame_budget(timeout_ms))
        return self._truncate_output('\n\n'.join([text, *frames]))

    def _selector_refusal(self, selector: str | None) -> str | None:
        """Why the default CDP context refuses `selector`, or `None` when it accepts it.

        There, the frames a tool reaches are the ones the session shows, and a bare `aria-ref=` handle
        from `snapshot` is how a tool targets an element inside one. Engine names are matched in any
        letter case and anywhere in the selector, nested ones included, so the refusal does not depend
        on how a Playwright release parses them.
        """
        if self._session.cdp_context != 'default' or selector is None:
            return None
        lowered = selector.lower()
        if _FRAME_SWITCH_ENGINE in lowered:
            return _FRAME_SWITCH_REFUSAL
        if _ARIA_REF_ENGINE in lowered and _BARE_ARIA_REF.fullmatch(selector) is None:
            return _ARIA_REF_REFUSAL
        return None

    def _frame_budget(self, timeout_ms: int | None) -> int:
        """Return the deadline for the child-frame sweep.

        The sweep is capped so one unresponsive embed cannot spend the whole
        action budget, and it is capped again by a shorter caller deadline, so a
        tight `timeout_ms` is not overrun by the frames the caller never asked
        about. A caller with no deadline at all still gets the cap.
        """
        if timeout_ms is None or timeout_ms == 0:
            return _FRAME_TEXT_BUDGET_MS
        return min(timeout_ms, _FRAME_TEXT_BUDGET_MS)

    def _truncate_output(self, text: str) -> str:
        """Apply the configured token budget to a model-facing textual result."""
        return _truncate(text, self._max_content_tokens * CHARS_PER_TOKEN)

    def _error(self, message: str) -> str:
        """Bound an error result and record the failure on the operation's span.

        Tools return their failures as strings the model can act on, so a span
        that took its outcome from whether an exception escaped would report every
        one of them as a success.
        """
        span = self._session.operation_span
        if span is not None and span.is_recording():
            span.set_attribute('pydantic_ai.playwright.outcome', 'error')
        return self._truncate_output(message)

    def _truncate_output_keeping(self, text: str, note: str) -> str:
        """Bound `text` and `note` together, giving `note` its room first.

        Appending to an already-budgeted string and re-truncating drops the
        appended part, which is the opposite of what a note reporting a dropped
        result should do. A note too large for the budget on its own wins the
        whole budget: it carries why the result is missing.
        """
        budget = self._max_content_tokens * CHARS_PER_TOKEN
        separator = '\n\n'
        room = budget - len(note) - len(separator)
        if room <= 0:
            return _truncate(note, budget)
        return f'{_truncate(text, room)}{separator}{note}'

    def _playwright_error(self, action: str, exc: PlaywrightError, timeout_ms: int) -> str:
        """Map a Playwright error to a bounded, model-actionable string.

        A timeout, strict-mode match count, `net::ERR_*` code, or closed target is
        a routine event when a model drives a browser, so it is returned as a tool
        result the model can react to rather than raised to abort the run.
        `timeout_ms` is the deadline the call actually ran under, so a per-call
        override is reported accurately.

        Playwright quotes the URL it was working on, call log included, so the
        interpolated message is cleaned like any other URL that reaches the model.
        """
        if isinstance(exc, PlaywrightTimeoutError):
            return (
                f'Error: {action} timed out after {timeout_ms}ms. The element may not exist or '
                'the page may be slow; try a different selector, or navigate again. '
                'Content inside an iframe needs an `aria-ref=` handle from `snapshot`, not a CSS selector.'
            )
        if isinstance(exc, TargetClosedError):
            if not self._session.pages:
                # The active pointer deliberately stays on the closed page rather than
                # falling back to a fresh browser, which would drop the session's
                # cookies and history without saying so.
                return self._error(f"Error: {action} failed: the active tab has closed. Open one with tabs('new').")
            return (
                f'Error: {action} failed: the browser or page was closed unexpectedly. '
                'Browser tools may be unavailable for the rest of this run.'
            )
        return f'Error: {action} failed: {_without_credentials(str(exc))}'

    def _deadlines(self, timeout_ms: int | None) -> _Deadlines:
        """Resolve the deadlines an operation runs under.

        A per-call override replaces both: the model asked one call to take at
        most this long, and a navigation triggered by that call is part of it.
        """
        started = monotonic()
        if timeout_ms is not None:
            return _Deadlines(action_ms=timeout_ms, navigation_ms=timeout_ms, started=started)
        return _Deadlines(action_ms=self._action_timeout_ms, navigation_ms=self._navigation_timeout_ms, started=started)

    async def _await_with_timeout(self, awaitable: Awaitable[_T], timeout_ms: int) -> _T:
        """Bound an operation whose Playwright API has no `timeout` parameter."""
        if timeout_ms == 0:
            return await awaitable
        try:
            return await asyncio.wait_for(awaitable, timeout_ms / 1000)  # noqa: TID251  (not converted to anyio yet)
        except TimeoutError as exc:
            # Map the timeout to Playwright's error type so the tool's error handler catches it.
            raise PlaywrightTimeoutError(f'Timeout {timeout_ms}ms exceeded.') from exc

    def _timeout_error(self, timeout_ms: int | None) -> str | None:
        """Return a bounded error when a per-call timeout override is not positive, else `None`.

        `0` means "no deadline" to both Playwright and `_await_with_timeout`, so it
        stays available to the developer as a capability default but is refused as
        a per-call override: the model chooses that argument, and an injected page
        could otherwise ask for an unbounded call that never returns.
        """
        if timeout_ms is not None and timeout_ms <= 0:
            return self._truncate_output('Error: timeout_ms must be greater than 0.')
        return None

    def _oversized_screenshot_error(self, png: bytes) -> str | None:
        """Return a bounded error when a capture exceeds the image size limit, else `None`."""
        if len(png) <= _MAX_SCREENSHOT_BYTES:
            return None
        return (
            f'Error: screenshot is {len(png)} bytes, over the {_MAX_SCREENSHOT_BYTES} byte image limit; '
            'capture the viewport (full_page=False) or scroll and capture sections instead.'
        )

    async def _enforce_navigation_policy(self, page: _Page, action: str, timeout: int) -> str | None:
        """After an action, bounce to `about:blank` if the page left the permitted set.

        Navigation can happen through clicks, `execute_js` setting
        `location.href`, or history moves, so the current URL is re-checked --
        against both the allowlist and the private-address block -- after each
        such action. When it is disallowed the page is moved to `about:blank`
        and an error string is returned, so disallowed content never reaches the
        model. The network-level route guard installed by
        `PlaywrightBrowser.wrap_run` is the primary boundary; this is the second
        layer.

        The bounce runs under the caller's resolved `timeout` so a short
        per-call `timeout_ms` is not silently replaced by Playwright's default.

        A navigation the browser could not complete lands on Chromium's own error
        page, which is not a destination the policy has an opinion about: reporting
        it as an allowlist miss names `chrome-error://chromewebdata/` as the domain
        the model reached. That case reports the refused or failed request instead.
        """
        if page.url.startswith(_ERROR_PAGE_SCHEME):
            await page.goto(_BLANK_PAGE, timeout=timeout)
            failure = self._session.failure_since_operation_start()
            cause = 'the navigation did not complete' if failure is None else f'{failure.message}: {failure.url}'
            return self._error(f'Error: {action} loaded no page ({cause}); the browser is back at about:blank.')
        reason = await self._session.decide(EgressRequest(url=page.url, kind='navigation'))
        if reason is None:
            return None
        blocked = _without_credentials(page.url)
        await page.goto(_BLANK_PAGE, timeout=timeout)
        return self._error(f'Error: {action} reached a {reason}: {blocked}')

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[AgentDepsT], tool: ToolsetTool[AgentDepsT]
    ) -> Any:
        """Run the tool with `ctx` published to its operation, which reads the run's tracer and content setting.

        `FunctionToolset.call_tool` awaits the tool in this task, so the tool sees the value.
        """
        token = _calling_ctx.set(ctx)
        try:
            return await super().call_tool(name, tool_args, ctx, tool)
        finally:
            _calling_ctx.reset(token)

    @property
    def _policy_enforced(self) -> bool:
        return self._session.policy.enforced()

    async def _enforce_before_read(self, page: _Page, action: str, timeout: int) -> str | None:
        """`_enforce_navigation_policy` for a tool that only reads, when there is a policy to enforce."""
        if not self._policy_enforced:
            return None
        return await self._enforce_navigation_policy(page, action, timeout)

    async def _capture_checked(
        self,
        page: _Page,
        action: str,
        deadlines: _Deadlines,
        capture: Callable[[], Awaitable[_T]],
        *,
        precheck: bool = True,
    ) -> _T | _Blocked:
        """Run `capture` and re-check the page URL afterwards (and beforehand when `precheck` is true)."""
        if precheck and (blocked := await self._enforce_before_read(page, action, deadlines.navigation)) is not None:
            return _Blocked(blocked)
        captured = await capture()
        if (blocked := await self._enforce_before_read(page, action, deadlines.navigation)) is not None:
            return _Blocked(blocked)
        return captured

    async def _in_operation(
        self,
        action: str,
        timeout_ms: int | None,
        body: Callable[[_Page, _Deadlines], Awaitable[_T]],
        *,
        governed_by_navigation: bool = False,
    ) -> _T | str:
        """Run `body` as one complete operation on the shared page.

        Every tool needs the same things in the same order: exclusive use of the
        page, a per-call deadline that is either absent or positive, a span the
        page's own events can attach to, the page itself (launching Chromium on
        the first call), the resolved deadlines, and a Playwright failure turned
        into a result the model can read instead of an exception that ends the run.

        Acquiring the page is inside the guarded region: starting or attaching to
        a browser can fail the same way an action can -- an endpoint that is gone,
        a browser that was never installed -- and the model can act on either only
        if it arrives as a result rather than as an exception that ends the run.

        `governed_by_navigation` names which deadline a failure is reported
        against, so a navigation timeout is not described with the action budget.

        An argument check that must not launch a browser belongs in the tool,
        before this call -- see `_refuse`.
        """
        async with self._operation_lock:
            if (error := self._timeout_error(timeout_ms)) is not None:
                return error
            deadlines = self._deadlines(timeout_ms)
            # The configured budget, not what is left of it: the error copy tells the
            # model how long the call was allowed, which a countdown would understate.
            reported = deadlines.navigation_ms if governed_by_navigation else deadlines.action_ms
            # The session can outlive a run, so the tracer and content setting are the calling run's, read now.
            ctx, include_content = _traced_calling_ctx()
            with self._operation_span(
                ctx,
                action,
                # The outcome starts at `ok` and every failure path overwrites it,
                # because a tool failure is a returned string, not an exception.
                {
                    'pydantic_ai.playwright.action': action,
                    'pydantic_ai.playwright.timeout_ms': reported,
                    'pydantic_ai.playwright.outcome': 'ok',
                },
            ) as span:
                self._session.operation_span = span
                self._session._omit_content = not include_content  # pyright: ignore[reportPrivateUsage]
                self._session.operation_events_mark = self._session.events_recorded
                page: _Page | None = None
                try:
                    page = await self._session.ensure_page()
                    return await body(page, deadlines)
                except PlaywrightError as exc:
                    return self._error(self._playwright_error(action, exc, reported))
                except BrowserUnavailableError as exc:
                    # Forgotten once reported, so the next call launches again rather
                    # than refusing on a failure the agent may already have fixed.
                    self._session.launch_error = None
                    return self._error(str(exc))
                except BaseException:
                    span.set_attribute('pydantic_ai.playwright.outcome', 'error')
                    raise
                finally:
                    # Recorded whether or not the operation succeeded: which page a
                    # failed action was on is the part that makes it diagnosable.
                    # The session's active page rather than the one acquired above,
                    # because `tabs` can have moved it, and the span should name the
                    # tab the operation left rather than the one it started on.
                    ended_on = self._session.page if self._session.page is not None else page
                    if ended_on is not None and include_content:
                        span.set_attribute('url.full', _without_credentials(ended_on.url))
                    self._session.operation_span = None
                    self._session._omit_content = False  # pyright: ignore[reportPrivateUsage]

    async def _refuse(self, action: str, timeout_ms: int | None, message: str) -> str:
        """Return a bounded refusal without acquiring a page.

        A rejected argument must not start a browser, so these refusals happen
        before `_in_operation`. The deadline is still validated first, so a call
        that is wrong in both ways reports the same error either way.

        The refusal still opens the operation's span: a call the egress policy or
        an argument check turned away is something the agent did, and a trace
        showing only the calls that reached a page would not show it. There is no
        page, so no `url.full`.
        """
        async with self._operation_lock:
            if (error := self._timeout_error(timeout_ms)) is not None:
                return error
            # No page means no events and no URL, so the span is never published to the session.
            with self._operation_span(
                _traced_calling_ctx()[0],
                action,
                {'pydantic_ai.playwright.action': action, 'pydantic_ai.playwright.outcome': 'error'},
            ):
                return self._truncate_output(message)

    def _operation_span(
        self, ctx: RunContext[Any] | None, action: str, attributes: dict[str, str | int]
    ) -> AbstractContextManager[Span]:
        """Open an operation's span on the traced calling run's tracer, or on the session's `tracer` otherwise.

        Outside a traced run there is no content setting to follow, so the span records as it always has.
        """
        if ctx is not None:
            return ctx.instrumentation.open_span(f'browser {action}', attributes=attributes)
        return self._session.tracer.start_as_current_span(f'browser {action}', attributes=attributes)

    async def _settle(self, page: _Page, action: str, deadlines: _Deadlines) -> str | None:
        """Let the navigation finish, then re-check where it landed.

        The order is the point: the policy has to see the settled URL, because
        reading it before the load completes checks the page the action started
        from. Returns the bounced error, or `None` when the result is permitted.
        """
        await page.wait_for_load_state('domcontentloaded', timeout=deadlines.navigation)
        return await self._enforce_navigation_policy(page, action, deadlines.navigation)

    async def navigate(self, url: str, timeout_ms: int | None = None) -> str | ToolReturn[str]:
        """Navigate to a URL and return the page's title and visible text.

        Args:
            url: Full URL to navigate to (e.g. `https://example.com`).
            timeout_ms: Override the default timeout for this call, in milliseconds.
                Must be greater than 0.

        Returns:
            The page URL, title, and visible text, including the text of any
            embedded frames. When `screenshot_on_navigate` is set, a screenshot is
            attached as image content for vision models.
        """
        reason = await self._session.decide(EgressRequest(url=url, kind='navigation'))
        if reason is not None:
            # Refused before `_in_operation`, so a disallowed URL never launches Chromium.
            # Not redacted, unlike the URLs below: this one is the argument the model
            # just passed, so echoing it tells it nothing it did not write, and a
            # refusal that hid the userinfo would hide what was refused.
            return await self._refuse('navigate', timeout_ms, f'Error: {reason}: {url}')

        async def _navigate(page: _Page, deadlines: _Deadlines) -> str | ToolReturn[str]:
            await page.goto(url, timeout=deadlines.navigation)
            if (blocked := await self._settle(page, 'navigate', deadlines)) is not None:
                return blocked
            # Everything past the load runs on the navigation budget: the action one
            # is already spent by any page that took more than a moment to arrive.
            title = await self._await_with_timeout(page.title(), deadlines.navigation)
            text = await self._capture_checked(
                page, 'navigate', deadlines, lambda: self._page_text(page, deadlines.navigation), precheck=False
            )
            if isinstance(text, _Blocked):
                return text.error
            result = self._truncate_output(f'URL: {_without_credentials(page.url)}\nTitle: {title}\n\n{text}')
            if not self._screenshot_on_navigate:
                return result
            png = await self._capture_checked(
                page, 'navigate', deadlines, lambda: page.screenshot(timeout=deadlines.navigation), precheck=False
            )
            if isinstance(png, _Blocked):
                return png.error
            if (oversized := self._oversized_screenshot_error(png)) is not None:
                return self._truncate_output_keeping(result, oversized)
            return ToolReturn(result, content=[BinaryContent(data=png, media_type='image/png')])

        return await self._in_operation('navigate', timeout_ms, _navigate, governed_by_navigation=True)

    async def click(self, selector: str, timeout_ms: int | None = None) -> str:
        """Click an element on the current page.

        Args:
            selector: A CSS selector (e.g. `button#submit`), an `aria-ref=` handle
                from `snapshot` (the most reliable way to target an element, and
                the only one that reaches inside an iframe), or pixel coordinates
                as `'x,y'` (e.g. `'450,300'`).
            timeout_ms: Override the default timeout for this call, in milliseconds.
                Must be greater than 0.

        Returns:
            The page's visible text after the click.
        """
        if refusal := self._selector_refusal(selector):
            return await self._refuse('click', timeout_ms, refusal)
        parts = selector.split(',', 1)
        coordinates: tuple[int, int] | None = None
        if len(parts) == 2:
            try:
                coordinates = (int(parts[0]), int(parts[1]))
            except ValueError:
                pass

        async def _click(page: _Page, deadlines: _Deadlines) -> str:
            if coordinates is not None:
                # `Mouse.click` takes no `timeout`, so it is bounded externally like
                # the coordinate branch of `scroll`.
                await self._await_with_timeout(page.mouse.click(*coordinates), deadlines.action)
            else:
                await page.click(selector, timeout=deadlines.action)
            if (blocked := await self._settle(page, 'click', deadlines)) is not None:
                return blocked
            # The read follows a navigation the click may have triggered, so it takes
            # the budget that allowed for it rather than what is left of the action's.
            text = await self._capture_checked(
                page, 'click', deadlines, lambda: self._page_text(page, deadlines.navigation), precheck=False
            )
            if isinstance(text, _Blocked):
                return text.error
            return self._truncate_output(f"Clicked '{selector}'. URL: {_without_credentials(page.url)}\n\n{text}")

        return await self._in_operation('click', timeout_ms, _click)

    async def type_text(self, selector: str, text: str, sequential: bool = False, timeout_ms: int | None = None) -> str:
        """Type text into an input field, replacing any existing value.

        This sets the field's value; it does not submit. Use `press_key('Enter')`
        for a form or search box that submits on Enter.

        Args:
            selector: CSS selector for the target input element, or an `aria-ref=`
                handle from `snapshot`.
            text: Text to type into the field.
            sequential: Send the text as individual key presses rather than setting
                the value in one step. Slower, and what fields that react to
                keystrokes need: autocomplete and type-ahead widgets, masked or
                formatted inputs, and editors that ignore a value set directly.
            timeout_ms: Override the default timeout for this call, in milliseconds.
                Must be greater than 0.

        Returns:
            The page's visible text after typing.
        """
        if refusal := self._selector_refusal(selector):
            return await self._refuse('type_text', timeout_ms, refusal)

        async def _type_text(page: _Page, deadlines: _Deadlines) -> str:
            if sequential:
                # Cleared first: `press_sequentially` types at the cursor, so without
                # this the field would keep whatever it already held and the two
                # modes would not mean the same thing.
                await page.fill(selector, '', timeout=deadlines.action)
                await page.locator(selector).press_sequentially(text, timeout=deadlines.action)
            else:
                await page.fill(selector, text, timeout=deadlines.action)
            page_text = await self._capture_checked(
                page, 'type_text', deadlines, lambda: self._page_text(page, deadlines.action)
            )
            if isinstance(page_text, _Blocked):
                return page_text.error
            return self._truncate_output(f"Typed into '{selector}'.\n\n{page_text}")

        return await self._in_operation('type_text', timeout_ms, _type_text)

    async def press_key(self, key: str, selector: str | None = None, timeout_ms: int | None = None) -> str:
        """Press a keyboard key, optionally focusing an element first.

        Reaches what typing cannot: submitting a search box with `Enter`, closing
        an overlay with `Escape`, moving between fields with `Tab`.

        Args:
            key: A Playwright key name, e.g. `Enter`, `Escape`, `Tab`, `ArrowDown`,
                `Control+a`.
            selector: Element to focus before pressing. Omit to send the key to
                whatever currently has focus.
            timeout_ms: Override the default timeout for this call, in milliseconds.
                Must be greater than 0.

        Returns:
            The page's visible text after the key press.
        """
        if refusal := self._selector_refusal(selector):
            return await self._refuse('press_key', timeout_ms, refusal)

        async def _press_key(page: _Page, deadlines: _Deadlines) -> str:
            if selector is None:
                await self._await_with_timeout(page.keyboard.press(key), deadlines.action)
            else:
                await page.press(selector, key, timeout=deadlines.action)
            # A key press is a common way to trigger navigation (Enter in a search
            # box), so the result is settled and re-checked like a click.
            if (blocked := await self._settle(page, 'press_key', deadlines)) is not None:
                return blocked
            text = await self._capture_checked(
                page, 'press_key', deadlines, lambda: self._page_text(page, deadlines.navigation), precheck=False
            )
            if isinstance(text, _Blocked):
                return text.error
            return self._truncate_output(f"Pressed '{key}'.\n\n{text}")

        return await self._in_operation('press_key', timeout_ms, _press_key)

    async def select_option(self, selector: str, values: list[str], timeout_ms: int | None = None) -> str:
        """Choose one or more options in a `<select>` dropdown.

        A native dropdown does not open as page content, so clicking it does not
        expose its options.

        Args:
            selector: CSS selector for the `<select>` element, or an `aria-ref=`
                handle from `snapshot`.
            values: Option values (or labels) to select. Pass one value for a
                single-choice dropdown.
            timeout_ms: Override the default timeout for this call, in milliseconds.
                Must be greater than 0.

        Returns:
            The page's visible text after the selection.
        """
        if refusal := self._selector_refusal(selector):
            return await self._refuse('select_option', timeout_ms, refusal)

        async def _select_option(page: _Page, deadlines: _Deadlines) -> str:
            selected = await page.select_option(selector, values, timeout=deadlines.action)
            if (blocked := await self._settle(page, 'select_option', deadlines)) is not None:
                return blocked
            text = await self._capture_checked(
                page, 'select_option', deadlines, lambda: self._page_text(page, deadlines.navigation), precheck=False
            )
            if isinstance(text, _Blocked):
                return text.error
            return self._truncate_output(f"Selected {selected} in '{selector}'.\n\n{text}")

        return await self._in_operation('select_option', timeout_ms, _select_option)

    async def hover(self, selector: str, timeout_ms: int | None = None) -> str:
        """Hover over an element, revealing menus and tooltips that appear on hover.

        Args:
            selector: CSS selector for the element, or an `aria-ref=` handle from
                `snapshot`.
            timeout_ms: Override the default timeout for this call, in milliseconds.
                Must be greater than 0.

        Returns:
            The page's visible text after hovering.
        """
        if refusal := self._selector_refusal(selector):
            return await self._refuse('hover', timeout_ms, refusal)

        async def _hover(page: _Page, deadlines: _Deadlines) -> str:
            await page.hover(selector, timeout=deadlines.action)
            page_text = await self._capture_checked(
                page, 'hover', deadlines, lambda: self._page_text(page, deadlines.action)
            )
            if isinstance(page_text, _Blocked):
                return page_text.error
            return self._truncate_output(f"Hovered '{selector}'.\n\n{page_text}")

        return await self._in_operation('hover', timeout_ms, _hover)

    async def screenshot(self, full_page: bool = False, timeout_ms: int | None = None) -> str | ToolReturn[str]:
        """Capture a screenshot of the current page.

        Args:
            full_page: Capture the full scrollable page when `True`, else the
                current viewport.
            timeout_ms: Override the default timeout for this call, in milliseconds.
                Must be greater than 0.

        Returns:
            A short note with the page URL, and the PNG as image content so
            vision models can see it.
        """

        async def _screenshot(page: _Page, deadlines: _Deadlines) -> str | ToolReturn[str]:
            png = await self._capture_checked(
                page, 'screenshot', deadlines, lambda: page.screenshot(full_page=full_page, timeout=deadlines.action)
            )
            if isinstance(png, _Blocked):
                return png.error
            if (oversized := self._oversized_screenshot_error(png)) is not None:
                return self._error(oversized)
            return ToolReturn(
                self._truncate_output(f'Screenshot captured. URL: {_without_credentials(page.url)}'),
                content=[BinaryContent(data=png, media_type='image/png')],
            )

        return await self._in_operation('screenshot', timeout_ms, _screenshot)

    async def get_text(self, selector: str | None = None, timeout_ms: int | None = None) -> str:
        """Extract text from the page or a specific element.

        Args:
            selector: CSS selector to read, or an `aria-ref=` handle from
                `snapshot`. A CSS selector matches the main frame only; reading
                inside an iframe needs the `aria-ref=` handle. Omit for the whole
                page's visible text, which includes embedded frames.
            timeout_ms: Override the default timeout for this call, in milliseconds.
                Must be greater than 0.

        Returns:
            The element's text, or the full page's visible text when no selector
            is given.
        """
        if refusal := self._selector_refusal(selector):
            return await self._refuse('get_text', timeout_ms, refusal)

        async def _get_text(page: _Page, deadlines: _Deadlines) -> str:
            if not selector:
                captured = await self._capture_checked(
                    page, 'get_text', deadlines, lambda: self._page_text(page, deadlines.action)
                )
                return captured.error if isinstance(captured, _Blocked) else captured
            if (blocked := await self._enforce_before_read(page, 'get_text', deadlines.navigation)) is not None:
                return blocked
            try:
                text = await page.inner_text(selector, timeout=deadlines.action)
            except Exception as exc:
                # Named after the selector rather than the action: which selector failed
                # is the part the model needs to act on.
                return self._error(f"Error getting text from '{selector}': {_without_credentials(str(exc))}")
            if (blocked := await self._enforce_before_read(page, 'get_text', deadlines.navigation)) is not None:
                return blocked
            return self._truncate_output(text)

        return await self._in_operation('get_text', timeout_ms, _get_text)

    async def scroll(
        self, direction: str, x: int | None = None, y: int | None = None, timeout_ms: int | None = None
    ) -> str:
        """Scroll the page in a direction.

        Args:
            direction: One of `'up'`, `'down'`, `'left'`, `'right'` -- about one
                screenful each -- or `'top'`/`'bottom'` for the ends of the page.
            x: Optional x coordinate to scroll from (paired with `y`), which scrolls
                the element under that point by a fixed step instead of the page.
                Ignored for `'top'` and `'bottom'`, which always move the page.
            y: Optional y coordinate to scroll from (paired with `x`).
            timeout_ms: Override the default timeout for this call, in milliseconds.
                Must be greater than 0.

        Returns:
            The page's visible text after scrolling.
        """
        # A screenful, less a sliver of overlap, so consecutive scrolls do not skip
        # a line: the previous fixed 300px moved less than half a default viewport,
        # which cost several calls (and a full page read each) per screen.
        moves = {
            'up': 'window.scrollBy(0, -window.innerHeight * 0.9)',
            'down': 'window.scrollBy(0, window.innerHeight * 0.9)',
            'left': 'window.scrollBy(-window.innerWidth * 0.9, 0)',
            'right': 'window.scrollBy(window.innerWidth * 0.9, 0)',
            'top': 'window.scrollTo(0, 0)',
            'bottom': 'window.scrollTo(0, document.body.scrollHeight)',
        }
        deltas: dict[str, tuple[int, int]] = {
            'up': (0, -300),
            'down': (0, 300),
            'left': (-300, 0),
            'right': (300, 0),
        }
        move = moves.get(direction.lower())
        if move is None:
            return await self._refuse(
                'scroll', timeout_ms, f'Error: invalid direction {direction!r}; use up/down/left/right/top/bottom'
            )
        delta = deltas.get(direction.lower())

        async def _scroll(page: _Page, deadlines: _Deadlines) -> str:
            if x is not None and y is not None and delta is not None:
                # `Mouse.move`/`Mouse.wheel` take no `timeout`, so they are bounded
                # externally like `evaluate` below: an unbounded await here would
                # hold the operation lock for the rest of the run.
                await self._await_with_timeout(page.mouse.move(x, y), deadlines.action)
                await self._await_with_timeout(page.mouse.wheel(*delta), deadlines.action)
                done = f'Scrolled {direction}.'
            else:
                # `evaluate` has no `timeout` parameter and hangs if the page's
                # main thread is blocked, so it is bounded externally.
                reported = await self._await_with_timeout(page.evaluate(_scroll_script(move)), deadlines.action)
                done = f'Scrolled {direction}. {_scroll_position(reported)}'
            page_text = await self._capture_checked(
                page, 'scroll', deadlines, lambda: self._page_text(page, deadlines.action)
            )
            if isinstance(page_text, _Blocked):
                return page_text.error
            return self._truncate_output(f'{done}\n\n{page_text}')

        return await self._in_operation('scroll', timeout_ms, _scroll)

    async def go_back(self, timeout_ms: int | None = None) -> str:
        """Navigate back in the browser history.

        Args:
            timeout_ms: Override the default timeout for this call, in milliseconds.
                Must be greater than 0.

        Returns:
            The previous page's visible text, or a note when there is no history
            entry to go back to.
        """

        async def _go_back(page: _Page, deadlines: _Deadlines) -> str:
            if not await _moved_through_history(page, lambda: page.go_back(timeout=deadlines.navigation)):
                return self._truncate_output('No previous page in browser history.')
            if (blocked := await self._settle(page, 'go_back', deadlines)) is not None:
                return blocked
            text = await self._capture_checked(
                page, 'go_back', deadlines, lambda: self._page_text(page, deadlines.navigation), precheck=False
            )
            if isinstance(text, _Blocked):
                return text.error
            return self._truncate_output(f'Went back. URL: {_without_credentials(page.url)}\n\n{text}')

        return await self._in_operation('go_back', timeout_ms, _go_back, governed_by_navigation=True)

    async def go_forward(self, timeout_ms: int | None = None) -> str:
        """Navigate forward in the browser history.

        Args:
            timeout_ms: Override the default timeout for this call, in milliseconds.
                Must be greater than 0.

        Returns:
            The next page's visible text, or a note when there is no history entry
            to go forward to.
        """

        async def _go_forward(page: _Page, deadlines: _Deadlines) -> str:
            if not await _moved_through_history(page, lambda: page.go_forward(timeout=deadlines.navigation)):
                return self._truncate_output('No next page in browser history.')
            if (blocked := await self._settle(page, 'go_forward', deadlines)) is not None:
                return blocked
            text = await self._capture_checked(
                page, 'go_forward', deadlines, lambda: self._page_text(page, deadlines.navigation), precheck=False
            )
            if isinstance(text, _Blocked):
                return text.error
            return self._truncate_output(f'Went forward. URL: {_without_credentials(page.url)}\n\n{text}')

        return await self._in_operation('go_forward', timeout_ms, _go_forward, governed_by_navigation=True)

    async def execute_js(self, script: str, timeout_ms: int | None = None) -> str:
        """Evaluate a JavaScript expression and return its result.

        Args:
            script: JavaScript expression to evaluate, e.g. `document.title`.
            timeout_ms: Override the default timeout for this call, in milliseconds.
                Must be greater than 0.

        Returns:
            A string result as-is, objects/arrays as JSON, `null`/`undefined` as
            `'undefined'`, or `JS error: ...` when evaluation raises.
        """

        async def _execute_js(page: _Page, deadlines: _Deadlines) -> str:
            try:
                # `evaluate` waits for a returned promise and has no `timeout`
                # parameter, so a never-resolving promise (or a blocked main
                # thread) would hold the operation lock forever without the
                # external deadline.
                result = await self._await_with_timeout(page.evaluate(script), deadlines.action)
            except (PlaywrightTimeoutError, TargetClosedError):
                # `evaluate` raises for script exceptions too, so the browser's own
                # failures are picked out by type and left to the operation's mapper.
                raise
            except Exception as exc:
                return self._error(f'JS error: {_without_credentials(str(exc))}')
            try:
                blocked = await self._enforce_navigation_policy(page, 'execute_js', deadlines.navigation)
            except PlaywrightError as exc:
                # Kept out of the try above on purpose: that one ends early so a
                # script exception maps to 'JS error', which a failed bounce is not.
                return self._error(self._playwright_error('execute_js', exc, deadlines.navigation_ms))
            if blocked is not None:
                return blocked
            if result is None:
                return self._truncate_output('undefined')
            if isinstance(result, str):
                return self._truncate_output(result)
            try:
                return self._truncate_output(json.dumps(result, default=str))
            except TypeError:  # pragma: no cover
                return self._truncate_output(str(result))

        return await self._in_operation('execute_js', timeout_ms, _execute_js)

    async def wait_for(
        self,
        selector: str | None = None,
        text: str | None = None,
        gone: bool = False,
        timeout_ms: int | None = None,
    ) -> str:
        """Wait for dynamic content to appear or disappear, then return the page's visible text.

        Pass exactly one of `selector` or `text`. Use this after an action that
        loads content asynchronously, so a following read sees the settled page.
        The wait covers embedded frames as well as the main page.

        Args:
            selector: CSS selector (or an `aria-ref=` handle) to wait for.
            text: Visible text to wait for, matched with Playwright's text engine.
            gone: Wait for the match to disappear instead of appear. This is how a
                loading spinner, a progress bar, or an overlay is waited out when
                what replaces it is not known in advance.
            timeout_ms: Override the default timeout for this call, in milliseconds.
                Must be greater than 0.

        Returns:
            A short confirmation followed by the page's visible text, or a bounded
            error string when neither/both arguments are given or the wait times out.
        """
        invalid = 'Error: wait_for requires exactly one of selector or text.'
        if text is not None:
            if selector is not None:
                return await self._refuse('wait_for', timeout_ms, invalid)
            # Quoted inside `:text()` rather than interpolated after `text=`, where
            # the selector grammar would read a `>>` in the text as a chain and a
            # quote as an exact-match toggle. `:text` keeps the substring matching
            # `text=` has, and the quotes make the value inert.
            escaped = text.replace('\\', '\\\\').replace('"', '\\"')
            query = f':text("{escaped}")'
        elif selector is not None:
            if refusal := self._selector_refusal(selector):
                return await self._refuse('wait_for', timeout_ms, refusal)
            query = selector
        else:
            return await self._refuse('wait_for', timeout_ms, invalid)

        # The engine query matches; the caller's own argument is what the result
        # echoes, so the model reads back what it asked for.
        label = selector if selector is not None else text

        async def _wait_for(page: _Page, deadlines: _Deadlines) -> str:
            await self._wait_in_any_frame(page, query, deadlines.action, gone=gone)
            settled = 'Gone' if gone else 'Found'
            page_text = await self._capture_checked(
                page, 'wait_for', deadlines, lambda: self._page_text(page, deadlines.action)
            )
            if isinstance(page_text, _Blocked):
                return page_text.error
            return self._truncate_output(f"{settled} '{label}'.\n\n{page_text}")

        return await self._in_operation('wait_for', timeout_ms, _wait_for)

    async def _wait_in_any_frame(self, page: _Page, query: str, timeout_ms: int, *, gone: bool) -> None:
        """Wait until `query` matches in the main page or a child frame the session shows, or matches nowhere.

        `page.wait_for_selector` matches the main frame only, so content arriving
        inside an embed would never satisfy a wait even though the model can see
        that frame in a snapshot.

        The two directions combine the frames differently. Appearing is a race:
        every frame is watched at once and the first match wins, and when none
        matches the failure of whichever wait finished last is raised, which is the
        timeout the caller is waiting on anyway. Disappearing has to hold
        everywhere at once, so those are awaited together -- a frame that never
        contained the element reports it hidden immediately, and a race would
        settle on that frame before the one that does contain it has let go.
        """
        state: _VisibilityState = 'hidden' if gone else 'visible'
        waits = [page.wait_for_selector(query, timeout=timeout_ms, state=state)]
        if self._session.cdp_context == 'default':
            waits.extend(self._wait_in_child_frame(frame, query, timeout_ms, state) for frame in page.frames[1:])
        else:
            waits.extend(frame.wait_for_selector(query, timeout=timeout_ms, state=state) for frame in page.frames[1:])
        tasks = [asyncio.ensure_future(wait) for wait in waits]
        if gone:
            try:
                await asyncio.gather(*tasks)
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
            return
        failure: BaseException = PlaywrightTimeoutError(f'Timeout {timeout_ms}ms exceeded.')
        try:
            while tasks:
                done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                tasks = list(pending)
                if (batch_failure := self._finished_waits_failure(done, failure)) is None:
                    return
                failure = batch_failure
        finally:
            for task in tasks:
                task.cancel()
        raise failure

    async def _wait_in_child_frame(self, frame: _Frame, query: str, timeout_ms: int, state: _VisibilityState) -> None:
        """Wait for `query` in `frame` for as long as the session does not withhold the frame.

        A withheld frame holds no match: a wait for one to appear fails, and a wait for one
        to go is done. The frame can navigate during the wait, so its URL is checked throughout.
        """
        wait = asyncio.ensure_future(frame.wait_for_selector(query, timeout=timeout_ms, state=state))
        try:
            while not self._session.withholds_subframe(frame.url):
                if wait.done():
                    wait.result()
                    return
                await asyncio.wait([wait], timeout=_WAIT_FRAME_CHECK_MS / 1000)
        finally:
            wait.cancel()
            await asyncio.gather(wait, return_exceptions=True)
        if state == 'visible':
            raise PlaywrightTimeoutError(f'Timeout {timeout_ms}ms exceeded.')

    @staticmethod
    def _finished_waits_failure(done: Iterable[asyncio.Task[object]], failure: BaseException) -> BaseException | None:
        """`None` when one of the finished waits matched, else the last of their failures, or `failure` if none."""
        # Every finished wait is read, including when an earlier one in the
        # same batch already matched: an exception nobody retrieves surfaces
        # later, out of context, as an unhandled task error.
        matched = False
        for task in done:
            error = task.exception()
            if error is None:
                matched = True
            else:
                failure = error
        return None if matched else failure

    async def snapshot(self, timeout_ms: int | None = None) -> str:
        """Return the page's accessibility tree with `aria-ref` handles for targeting.

        The snapshot is the structured, low-cost way to read the page and obtain
        `aria-ref=eN` handles; pass one back to `click`, `type_text`, `hover` or
        `get_text` to target an element reliably. It includes iframe content that
        CSS selectors cannot reach: refs inside an embed look like `f1e4`, and they
        resolve in the frame they came from. Use `screenshot` only for visual
        checks (charts, layout).

        Args:
            timeout_ms: Override the default timeout for this call, in milliseconds.
                Must be greater than 0.

        Returns:
            The accessibility tree (truncated to the token budget), or a bounded
            error string when the snapshot fails.
        """

        async def _snapshot(page: _Page, deadlines: _Deadlines) -> str:
            tree = await self._capture_checked(
                page, 'snapshot', deadlines, lambda: page.aria_snapshot(mode='ai', timeout=deadlines.action)
            )
            if isinstance(tree, _Blocked):
                return tree.error
            return self._truncate_output(tree)

        return await self._in_operation('snapshot', timeout_ms, _snapshot)

    async def tabs(self, action: str = 'list', index: int | None = None) -> str:
        """List the open tabs, or switch to, open, or close one.

        A site opens a second tab for a `target="_blank"` link, a sign-in popup,
        or a payment step. Every other tool acts on the active tab, so a flow that
        continues in a new one needs `select` before it can be read or driven. A
        tab appears a moment after the action that opened it, so a `list` that does
        not show one you expected is worth repeating once.

        Args:
            action: One of `'list'`, `'select'`, `'close'`, `'new'`. A new tab
                starts blank and active; load it with `navigate`.
            index: Which tab `'select'` and `'close'` act on, numbered as `'list'`
                shows them. `'close'` defaults to the active tab.

        Returns:
            The tab list, or a confirmation followed by the active tab's visible
            text, or a bounded error string.
        """
        if action not in ('list', 'select', 'close', 'new'):
            return await self._refuse(
                'tabs', None, f'Error: unknown tabs action {action!r}; use list, select, close or new.'
            )
        return await self._in_operation('tabs', None, partial(self._tabs_body, action, index))

    async def _tabs_body(self, action: str, index: int | None, page: _Page, deadlines: _Deadlines) -> str:
        """The `tabs` operation, run by `_in_operation` with `page` the active tab."""
        session = self._session
        if action == 'list':
            return self._truncate_output(await self._describe_tabs(session.pages, page, deadlines))
        if action == 'new':
            if len(session.pages) >= _MAX_TABS:
                return self._error(f'Error: the tab limit of {_MAX_TABS} is reached. Close one first.')
            # The three tab mutations drive Playwright calls that take no
            # `timeout` of their own, so the operation's deadline is applied
            # around them rather than left to the driver.
            await self._await_with_timeout(session.open_tab(), deadlines.action)
            return self._truncate_output(
                f'Opened blank tab {len(session.pages) - 1} and made it active. Load it with navigate.'
            )
        if page not in session.pages:
            # A page can close itself, and the session moves the active pointer
            # to whatever is left. Nothing was, so there is no tab to act on.
            return self._error("Error: the active tab has closed. Open one with tabs('new').")
        target = session.pages.index(page) if index is None else index
        if not 0 <= target < len(session.pages):
            return self._error(f'Error: no tab {target}. {len(session.pages)} open; list them with tabs.')
        if action == 'close':
            if len(session.pages) == 1:
                return self._error('Error: the last tab cannot be closed.')
            closing = session.pages[target]
            await self._await_with_timeout(session.close_tab(closing), deadlines.action)
            # The session repoints only when the tab that closed was the active
            # one; otherwise the operation keeps acting on the page it started on.
            active = page if closing is not page else session.pages[-1]
            return self._truncate_output(f'Closed tab {target}. Active tab is now {session.pages.index(active)}.')
        selected = await self._await_with_timeout(session.activate(session.pages[target]), deadlines.action)
        if (blocked := await self._enforce_navigation_policy(selected, 'tabs', deadlines.navigation)) is not None:
            return blocked
        text = await self._capture_checked(
            selected, 'tabs', deadlines, lambda: self._page_text(selected, deadlines.action), precheck=False
        )
        if isinstance(text, _Blocked):
            return text.error
        url = _without_credentials(selected.url)
        return self._truncate_output(f'Selected tab {target}. URL: {url}\n\n{text}')

    async def _describe_tabs(self, pages: list[_Page], active: _Page, deadlines: _Deadlines) -> str:
        """Render one line per open tab, marking the active one.

        A title that cannot be read does not fail the listing: the reason to list
        tabs is often that one of them is misbehaving. Under an enforced policy,
        each tab's URL is checked before and after reading its title so a
        background tab that moved to a disallowed URL does not expose its title
        or full URL; listing stays read-only and leaves bouncing to `tabs('select')`
        and the other tools.
        """
        if not pages:
            return 'No tabs open.'
        enforced = self._policy_enforced
        # Under `cdp_context='default'`, `ensure_page()` just validated every open tab;
        # snapshot those URLs so we skip redundant lookups unless a tab navigates during listing.
        admitted_urls = {p.url for p in pages} if self._session.cdp_context == 'default' else set[str]()
        lines: list[str] = []
        for position, page in enumerate(pages):
            marker = ' (active)' if page is active else ''
            checked_url = page.url
            if (
                enforced
                and checked_url not in admitted_urls
                and (blocked := await self._tab_list_block(checked_url)) is not None
            ):
                lines.append(f'{position}{marker}: {blocked}')
                continue
            try:
                title = await self._await_with_timeout(page.title(), deadlines.action)
            except PlaywrightError:
                title = '<title unavailable>'
            after_url = page.url
            if enforced and after_url != checked_url and (blocked := await self._tab_list_block(after_url)) is not None:
                lines.append(f'{position}{marker}: {blocked}')
                continue
            lines.append(
                f'{position}{marker}: {_sanitize_tab_title(title, enforced=enforced)} -- {_without_credentials(after_url)}'
            )
        return '\n'.join(lines)

    async def _tab_list_block(self, url: str) -> str | None:
        """Return a redacted tab-list entry if `url` is refused by the policy."""
        if url.startswith(_ERROR_PAGE_SCHEME):
            return None
        reason = await self._session.decide(EgressRequest(url=url, kind='navigation'))
        if reason is None:
            return None
        return f'<blocked ({_without_credentials(reason)})> -- {_url_origin(url)}'

    async def handle_next_dialog(self, accept: bool, prompt_text: str | None = None) -> str:
        """Decide how the next `alert`, `confirm` or `prompt` dialog is answered.

        A dialog blocks the page until it is answered, so the decision has to be
        made before the action that opens one: call this, then click the button
        that triggers it. Left alone, a dialog is dismissed -- the cancelling
        branch of a `confirm`, and an empty `prompt` -- so this is how the
        accepting branch of a delete confirmation or a prompt is reached.

        The decision covers one `alert`, `confirm` or `prompt` dialog. Anything
        the page opens after that is dismissed again unless this is called once
        more. A `beforeunload` dialog is accepted automatically so navigation
        proceeds, and does not consume the armed decision.

        Args:
            accept: Take the OK branch when `True`, the Cancel branch when `False`.
            prompt_text: Text to answer a `prompt` with. Other dialogs ignore it.

        Returns:
            A confirmation of the armed decision.
        """

        def _arm() -> str:
            self._session.dialog_decision = _DialogDecision(accept=accept, prompt_text=prompt_text)
            answer = 'be accepted' if accept else 'be dismissed'
            return f'The next dialog will {answer}.'

        return await self._in_session('handle_next_dialog', _arm)

    async def console_messages(self, errors_only: bool = False) -> str:
        """Return the console output and uncaught script errors the page produced.

        Reaches what the page never renders: a failed script, a rejected request
        logged by the site's own code, a framework warning explaining why content
        is missing.

        Args:
            errors_only: Return only errors, dropping logs and warnings.

        Returns:
            One line per message, oldest first, or a note when there are none.
        """
        kinds = ('console', 'page_error', 'dialog')
        events = [event for event in self._session.events if event.kind in kinds]
        if errors_only:
            events = [event for event in events if event.level == 'error']
        return await self._in_session('console_messages', lambda: self._render_events(events, 'console messages'))

    async def network_requests(self, url_contains: str | None = None, errors_only: bool = False) -> str:
        """Return the network requests the page made, with their URL, method and status.

        Pages that render from an API often name the data more directly here than
        the DOM does: find the request, then fetch that URL with `navigate` or
        `execute_js`. Response bodies are not recorded, only what identifies the
        request. Requests the egress policy refused are listed with the reason, so
        a page that fails to load is diagnosable.

        Args:
            url_contains: Keep only requests whose URL contains this substring.
            errors_only: Keep only failures -- refused requests, requests the
                network never completed, and responses with a 4xx or 5xx status.

        Returns:
            One line per request, oldest first, or a note when there are none.
        """
        kinds = ('response', 'request_failed', 'request_blocked')
        events = [event for event in self._session.events if event.kind in kinds]
        if url_contains is not None:
            events = [event for event in events if event.url is not None and url_contains in event.url]
        if errors_only:
            events = [event for event in events if event.level != 'info']
        return await self._in_session('network_requests', lambda: self._render_events(events, 'network requests'))

    async def _in_session(self, action: str, body: Callable[[], str]) -> str:
        """Run an operation that reads or arms session state, without acquiring a page.

        These take no deadline and must not start a browser -- they act on what the
        session already holds -- but they are still operations, and a trace showing
        the page tools and not these would misrepresent what the agent did. The
        lock is still taken: what they read or arm is what a concurrent operation
        is producing or about to consume.
        """
        async with self._operation_lock:
            with self._operation_span(
                _traced_calling_ctx()[0],
                action,
                {'pydantic_ai.playwright.action': action, 'pydantic_ai.playwright.outcome': 'ok'},
            ):
                return body()

    def _render_events(self, events: list[BrowserEvent], label: str) -> str:
        """Render browser events as bounded, model-facing lines, keeping the recent ones.

        The budget is spent from the end. What makes this log worth reading is what
        just happened, and truncating from the head would keep the static assets a
        page loaded first and drop the failure that prompted the call.
        """
        if not events:
            return self._truncate_output(f'No {label} recorded.')
        lines = [event.describe() for event in events]
        budget = self._max_content_tokens * CHARS_PER_TOKEN
        kept: list[str] = []
        used = 0
        for line in reversed(lines):
            if kept and used + len(line) + 1 > budget:
                break
            used += len(line) + 1
            kept.append(line)
        if len(kept) == len(lines):
            return self._truncate_output('\n'.join(lines))
        # The marker counts against the budget like any other line, and dropping one
        # more entry to make room for it changes what it says.
        marker = f'[... {len(lines) - len(kept)} older {label} dropped]'
        while len(kept) > 1 and used + len(marker) + 1 > budget:
            used -= len(kept.pop()) + 1
            marker = f'[... {len(lines) - len(kept)} older {label} dropped]'
        return self._truncate_output('\n'.join([marker, *reversed(kept)]))
