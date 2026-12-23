"""Shared in-memory Playwright API doubles and test helpers for the Playwright harness test suite."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Awaitable, Callable, Sequence
from typing import Literal, Protocol

import anyio
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Tracer
from playwright.async_api import (
    Error as PlaywrightError,
    ProxySettings,
    StorageState,
)

import pydantic_ai_harness.playwright._toolset as toolset_module
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RunUsage

STORAGE_STATE: StorageState = {'cookies': [{'name': 'session', 'value': 'abc', 'domain': 'example.com', 'path': '/'}]}

HISTORY_RESPONSE = object()

# --- Doubles for the Playwright API surface ---------------------------------


class FakeLocator:
    def __init__(self, page: FakePage, selector: str) -> None:
        self._page = page
        self._selector = selector

    async def press_sequentially(self, text: str, *, delay: float | None = None, timeout: float | None = None) -> None:
        self._page.timeouts['press_sequentially'] = timeout
        self._page.typed.append((self._selector, text))


class FakeDialog:
    def __init__(self, *, type: str = 'confirm', message: str = 'Delete this?', page: FakePage | None = None) -> None:
        self.type = type
        self.message = message
        self.page = page
        self.accepted_with: str | None = None
        self.answer: str | None = None

    async def accept(self, prompt_text: str | None = None) -> None:
        self.answer = 'accept'
        self.accepted_with = prompt_text

    async def dismiss(self) -> None:
        self.answer = 'dismiss'


class FakeUnanswerableDialog(FakeDialog):
    """A dialog whose page has already gone away."""

    async def dismiss(self) -> None:
        raise PlaywrightError('Target page, context or browser has been closed')


class FakeMouse:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int, int]] = []

    async def click(self, x: float, y: float) -> None:
        self.calls.append(('click', int(x), int(y)))

    async def move(self, x: float, y: float) -> None:
        self.calls.append(('move', int(x), int(y)))

    async def wheel(self, delta_x: float, delta_y: float) -> None:
        self.calls.append(('wheel', int(delta_x), int(delta_y)))


class FakeKeyboard:
    def __init__(self) -> None:
        self.pressed: list[str] = []

    async def press(self, key: str) -> None:
        self.pressed.append(key)


class FakeFrameContent:
    """A child frame whose text page-level reads cannot see."""

    def __init__(
        self,
        *,
        url: str = 'https://embed.example.com/',
        text: str = 'Embedded schedule',
        inner_text_error: PlaywrightError | None = None,
        wait_for_error: PlaywrightError | None = None,
        wait_delay: float = 0.0,
        loaded_url: str | None = None,
        load_state_error: PlaywrightError | None = None,
    ) -> None:
        self.url = url
        self._text = text
        self._inner_text_error = inner_text_error
        self._wait_for_error = wait_for_error
        self._wait_delay = wait_delay
        self._loaded_url = url if loaded_url is None else loaded_url
        self._load_state_error = load_state_error
        self.wait_states: list[str | None] = []
        self.load_state_timeouts: list[float | None] = []

    async def wait_for_load_state(self, state: Literal['domcontentloaded'], *, timeout: float | None = None) -> None:
        self.load_state_timeouts.append(timeout)
        if self._load_state_error is not None:
            raise self._load_state_error
        self.url = self._loaded_url

    async def inner_text(self, selector: str, *, timeout: float | None = None) -> str:
        if self._inner_text_error is not None:
            raise self._inner_text_error
        return self._text

    async def wait_for_selector(
        self, selector: str, *, timeout: float | None = None, state: str | None = None
    ) -> object:
        self.wait_states.append(state)
        if self._wait_delay:
            await asyncio.sleep(self._wait_delay)
        if self._wait_for_error is not None:
            raise self._wait_for_error
        return None


class HangingFrame(FakeFrameContent):
    """A frame whose text read never returns, to drive the sweep budget."""

    async def inner_text(self, selector: str, *, timeout: float | None = None) -> str:
        await asyncio.Event().wait()
        return ''  # pragma: no cover -- unreachable; the wait is cancelled


class NavigatingFrame(FakeFrameContent):
    """A frame that moves to another URL while its text is read or waited on."""

    def __init__(self, *, url: str, moves_to: str) -> None:
        super().__init__(url=url)
        self._moves_to = moves_to

    async def inner_text(self, selector: str, *, timeout: float | None = None) -> str:
        self.url = self._moves_to
        return await super().inner_text(selector, timeout=timeout)

    async def wait_for_selector(
        self, selector: str, *, timeout: float | None = None, state: str | None = None
    ) -> object:
        self.url = self._moves_to
        return await super().wait_for_selector(selector, timeout=timeout, state=state)


class WaitingFrame(NavigatingFrame):
    """A frame that moves to another URL during a wait, and whose wait then ends only by being cancelled."""

    wait_ended = False

    async def wait_for_selector(
        self, selector: str, *, timeout: float | None = None, state: str | None = None
    ) -> object:
        await super().wait_for_selector(selector, timeout=timeout, state=state)
        try:
            await anyio.Event().wait()
        finally:
            self.wait_ended = True


class FakeConsoleMessage:
    def __init__(self, type: str, text: str, *, page: FakePage | None = None) -> None:
        self.type = type
        self.text = text
        self.page = page


class FakeNetworkRequest:
    def __init__(
        self,
        *,
        url: str,
        method: str = 'GET',
        failure: str | None = None,
        frame: FakeFrame | None = None,
        frame_error: PlaywrightError | None = None,
    ) -> None:
        self.url = url
        self.method = method
        self.failure = failure
        self._frame = frame if frame is not None else FakeRequestPage().main_frame
        self._frame_error = frame_error

    @property
    def frame(self) -> FakeFrame:
        if self._frame_error is not None:
            raise self._frame_error
        return self._frame


class FakeResponse:
    def __init__(
        self,
        *,
        url: str,
        status: int = 200,
        method: str = 'GET',
        frame: FakeFrame | None = None,
        frame_error: PlaywrightError | None = None,
    ) -> None:
        self.url = url
        self.status = status
        self.request = FakeNetworkRequest(url=url, method=method, frame=frame, frame_error=frame_error)


class FakeRoute:
    def __init__(self) -> None:
        self.aborted = False
        self.continued = False

    async def abort(self) -> None:
        self.aborted = True

    async def continue_(self) -> None:
        self.continued = True


class FakeRequestPage:
    def __init__(self) -> None:
        self.main_frame = FakeFrame(self)


class FakeFrame:
    def __init__(self, page: FakeRequestPage | FakePage, *, url: str = 'https://example.com/') -> None:
        self.page = page
        self.url = url

    @property
    def parent_frame(self) -> FakeFrame | None:
        return None if self is self.page.main_frame else self.page.main_frame


class FakeRequest:
    def __init__(
        self,
        url: str,
        *,
        navigation: bool,
        frame: FakeFrame | None = None,
        frame_error: PlaywrightError | None = None,
        resource_type: str | None = None,
        method: str = 'GET',
    ) -> None:
        self.url = url
        self._navigation = navigation
        self._frame = frame
        self._frame_error = frame_error
        self.resource_type = resource_type if resource_type is not None else ('document' if navigation else 'image')
        self.method = method

    def is_navigation_request(self) -> bool:
        return self._navigation

    @property
    def frame(self) -> FakeFrame:
        if self._frame_error is not None:
            raise self._frame_error
        assert self._frame is not None
        return self._frame


class FakeRouteHandler(Protocol):
    def __call__(self, route: FakeRoute, request: FakeRequest) -> Awaitable[None]: ...  # pragma: no cover


class FakeWebSocketRoute:
    def __init__(self, url: str) -> None:
        self.url = url
        self.closed = False
        self.connected = False

    async def close(self, *, code: int | None = None, reason: str | None = None) -> None:
        self.closed = True

    def connect_to_server(self) -> FakeWebSocketRoute:
        self.connected = True
        return self


class FakeCDPSession:
    """Records what the session sends, and lets a test deliver CDP events to it."""

    child_frames: list[dict[str, object]] = []
    root_frame_id: str = 'frame'

    def __init__(self) -> None:
        self.sent: list[tuple[str, dict[str, object] | None]] = []
        self.handlers: dict[str, Callable[..., Awaitable[None] | None]] = {}
        self.targets: list[dict[str, object]] = []
        self.fail_target_lookup = False
        self.fail_methods: set[str] = set()
        self.auto_reply_frame_tree = True

    def on(self, event: str, f: Callable[..., Awaitable[None] | None]) -> None:
        self.handlers[event] = f

    async def emit(self, event: str, params: dict[str, object]) -> None:
        self.handlers[event](params)
        await anyio.wait_all_tasks_blocked()

    async def send(self, method: str, params: dict[str, object] | None = None) -> object:
        self.sent.append((method, params))
        if method in self.fail_methods:
            raise PlaywrightError(f'{method} failed')
        if method == 'Target.getTargetInfo':
            return {'targetInfo': {'targetId': self.root_frame_id, 'type': 'page', 'browserContextId': 'context'}}
        if method == 'Page.getFrameTree':
            return {'frameTree': {'frame': {'id': self.root_frame_id}, 'childFrames': self.child_frames}}
        if method == 'Target.getTargets':
            if self.fail_target_lookup:
                raise RuntimeError('gone')
            return {'targetInfos': self.targets}
        if method == 'Target.sendMessageToTarget' and self.auto_reply_frame_tree and params is not None:
            self._maybe_reply_frame_tree(params)
        return {}

    def _maybe_reply_frame_tree(self, params: dict[str, object]) -> None:
        path: list[str] = []
        current: dict[str, object] = params
        message_id: object = None
        while True:
            path.append(str(current['sessionId']))
            message = json.loads(str(current['message']))
            if message['method'] == 'Target.sendMessageToTarget':
                current = message['params']
                continue
            if message['method'] != 'Page.getFrameTree':
                return
            message_id = message['id']
            break
        payload = json.dumps({'id': message_id, 'result': {'frameTree': {'frame': {'id': f'frame-{path[-1]}'}}}})
        for session_id in reversed(path[1:]):
            payload = json.dumps(
                {'method': 'Target.receivedMessageFromTarget', 'params': {'sessionId': session_id, 'message': payload}}
            )
        self.handlers['Target.receivedMessageFromTarget']({'sessionId': path[0], 'message': payload})


def unwrapped(params: dict[str, object] | None) -> tuple[tuple[str, ...], str, str | None]:
    """The session path of a `Target.sendMessageToTarget` call, the method it carries, and any script."""
    path: list[str] = []
    method, inner = 'Target.sendMessageToTarget', params
    while method == 'Target.sendMessageToTarget':
        assert inner is not None
        path.append(str(inner['sessionId']))
        message = json.loads(str(inner['message']))
        method, inner = message['method'], message['params']
    assert inner is not None
    expression = inner.get('expression')
    return tuple(path), method, None if expression is None else str(expression)


class FakeBrowserContext:
    async def new_cdp_session(self, page: FakePage) -> FakeCDPSession:
        cdp = FakeCDPSession()
        self.cdp_sessions.append(cdp)
        return cdp

    def __init__(
        self,
        page: FakePage,
        *,
        storage_state: StorageState | None = None,
        service_workers: str | None = None,
        accept_downloads: bool | None = None,
    ) -> None:
        self.page = page
        self.opened: list[FakePage] = []
        self.storage_state = storage_state
        self.service_workers = service_workers
        self.accept_downloads = accept_downloads
        self.routes: list[str] = []
        self.route_handler: FakeRouteHandler | None = None
        self.websocket_routes: list[str] = []
        self.websocket_handler: Callable[[FakeWebSocketRoute], Awaitable[None]] | None = None
        self.init_scripts: list[str] = []
        self.init_scripts_at_first_page: list[str] | None = None
        self.cdp_sessions: list[FakeCDPSession] = []

    @property
    def pages(self) -> list[FakePage]:
        return self.opened

    async def add_init_script(self, script: str | None = None) -> None:
        assert script is not None
        self.init_scripts.append(script)

    async def new_page(self) -> FakePage:
        if not self.opened:
            self.init_scripts_at_first_page = list(self.init_scripts)
            self.opened.append(self.page)
            return self.page
        page = FakePage(url='about:blank', title='')
        page._context = self  # pyright: ignore[reportPrivateUsage]
        self.opened.append(page)
        return page

    async def route(self, url: str, handler: FakeRouteHandler) -> None:
        self.routes.append(url)
        self.route_handler = handler

    async def route_web_socket(self, url: str, handler: Callable[[FakeWebSocketRoute], Awaitable[None]]) -> None:
        self.websocket_routes.append(url)
        self.websocket_handler = handler

    async def dispatch_websocket(self, url: str) -> FakeWebSocketRoute:
        assert self.websocket_handler is not None
        websocket = FakeWebSocketRoute(url)
        await self.websocket_handler(websocket)
        return websocket

    async def dispatch(self, request: FakeRequest) -> FakeRoute:
        assert self.route_handler is not None
        route = FakeRoute()
        await self.route_handler(route, request)
        return route


class FakePage:
    def __init__(
        self,
        *,
        url: str = 'https://example.com/',
        title: str = 'Example',
        body: str = 'Hello body',
        evaluate_result: object = None,
        evaluate_raises: Exception | None = None,
        selector_raises: bool = False,
        element_text: str | None = None,
        redirect_to: str | None = None,
        screenshot_bytes: bytes = b'PNG-BYTES',
        close_error: Exception | None = None,
        goto_error: PlaywrightError | None = None,
        bounce_error: PlaywrightError | None = None,
        click_error: PlaywrightError | None = None,
        fill_error: PlaywrightError | None = None,
        inner_text_error: PlaywrightError | None = None,
        screenshot_error: PlaywrightError | None = None,
        go_back_error: PlaywrightError | None = None,
        go_forward_error: PlaywrightError | None = None,
        go_back_result: object | None = HISTORY_RESPONSE,
        go_forward_result: object | None = HISTORY_RESPONSE,
        history_moves_to: str | None = None,
        wait_for_error: PlaywrightError | None = None,
        hover_error: PlaywrightError | None = None,
        press_error: PlaywrightError | None = None,
        select_option_error: PlaywrightError | None = None,
        aria_snapshot_tree: str = '- heading "Example" [ref=e1]\n- button "Go" [ref=e2]',
        aria_snapshot_error: PlaywrightError | None = None,
        title_error: PlaywrightError | None = None,
        navigate_during_capture_to: str | None = None,
        navigate_during_screenshot_to: str | None = None,
        on_title: Callable[[], None] | None = None,
    ) -> None:
        self._url = url
        self._title = title
        self._body = body
        self._evaluate_result = evaluate_result
        self._evaluate_raises = evaluate_raises
        self._selector_raises = selector_raises
        self._element_text = element_text
        self._redirect_to = redirect_to
        self._screenshot_bytes = screenshot_bytes
        self._close_error = close_error
        self._goto_error = goto_error
        self._bounce_error = bounce_error
        self._click_error = click_error
        self._fill_error = fill_error
        self._inner_text_error = inner_text_error
        self._screenshot_error = screenshot_error
        self._go_back_error = go_back_error
        self._go_forward_error = go_forward_error
        self._history_moves_to = history_moves_to
        self._go_back_result = go_back_result
        self._go_forward_result = go_forward_result
        self._wait_for_error = wait_for_error
        self._hover_error = hover_error
        self._press_error = press_error
        self._select_option_error = select_option_error
        self._aria_snapshot_tree = aria_snapshot_tree
        self._aria_snapshot_error = aria_snapshot_error
        self._title_error = title_error
        self._navigate_during_capture_to = navigate_during_capture_to
        self._navigate_during_screenshot_to = navigate_during_screenshot_to
        self._on_title = on_title
        self._context: FakeBrowserContext | None = None
        self._popup_on_screenshot: FakePage | None = None
        self.evaluated: list[str] = []
        self.mouse = FakeMouse()
        self.keyboard = FakeKeyboard()
        self.main_frame = FakeFrame(self)
        self.frames: list[FakePage | FakeFrameContent] = [self]
        self.timeouts: dict[str, float | None] = {}
        self.goto_calls: list[str] = []
        self.load_states: list[str] = []
        self.filled: list[tuple[str, str]] = []
        self.clicked: list[str] = []
        self.pressed: list[tuple[str, str]] = []
        self.hovered: list[str] = []
        self.selected: list[tuple[str, list[str]]] = []
        self.handlers: dict[str, list[Callable[[object], None]]] = {}
        self.popup_events: list[str] = []
        self.popup_handlers: list[Callable[[FakePage], None]] = []
        self.typed: list[tuple[str, str]] = []
        self.wait_states: list[str | None] = []
        self.wait_queries: list[str] = []
        self.brought_to_front = 0
        self.closed = False

    @property
    def url(self) -> str:
        return self._url

    @url.setter
    def url(self, value: str) -> None:
        self._url = value

    @property
    def context(self) -> FakeBrowserContext:
        assert self._context is not None
        return self._context

    async def goto(self, url: str, *, timeout: float | None = None) -> None:
        self.goto_calls.append(url)
        self.timeouts['goto'] = timeout
        if self._goto_error is not None and url != 'about:blank':
            raise self._goto_error
        if self._bounce_error is not None and url == 'about:blank':
            raise self._bounce_error
        # A configured redirect lands the page on a different host than requested,
        # modelling a 3xx to a disallowed domain (but never for the bounce itself).
        self._url = self._redirect_to if self._redirect_to is not None and url != 'about:blank' else url

    async def wait_for_load_state(self, state: str, *, timeout: float | None = None) -> None:
        self.load_states.append(state)
        self.timeouts['wait_for_load_state'] = timeout

    async def title(self) -> str:
        if self._title_error is not None:
            raise self._title_error
        if self._on_title is not None:
            self._on_title()
        if self._navigate_during_capture_to is not None:
            self._url = self._navigate_during_capture_to
        return self._title

    def locator(self, selector: str) -> FakeLocator:
        return FakeLocator(self, selector)

    async def bring_to_front(self) -> None:
        self.brought_to_front += 1

    async def inner_text(self, selector: str, *, timeout: float | None = None) -> str:
        self.timeouts['inner_text'] = timeout
        if self._inner_text_error is not None:
            raise self._inner_text_error
        if self._navigate_during_capture_to is not None:
            self._url = self._navigate_during_capture_to
        if selector == 'body':
            return self._body
        if self._selector_raises:
            raise RuntimeError('element not found')
        return self._element_text if self._element_text is not None else f'text:{selector}'

    async def click(self, selector: str, *, timeout: float | None = None) -> None:
        self.timeouts['click'] = timeout
        if self._click_error is not None:
            raise self._click_error
        self.clicked.append(selector)

    async def fill(self, selector: str, value: str, *, timeout: float | None = None) -> None:
        self.timeouts['fill'] = timeout
        if self._fill_error is not None:
            raise self._fill_error
        self.filled.append((selector, value))

    async def screenshot(self, *, full_page: bool = False, timeout: float | None = None) -> bytes:
        self.timeouts['screenshot'] = timeout
        if self._screenshot_error is not None:
            raise self._screenshot_error
        if self._navigate_during_capture_to is not None:
            self._url = self._navigate_during_capture_to
        if self._navigate_during_screenshot_to is not None:
            self._url = self._navigate_during_screenshot_to
        if self._popup_on_screenshot is not None:
            for handler in self.popup_handlers:
                handler(self._popup_on_screenshot)
            await asyncio.sleep(0)
            await asyncio.sleep(0)
        return self._screenshot_bytes

    async def evaluate(self, expression: str) -> object:
        self.evaluated.append(expression)
        if self._evaluate_raises is not None:
            raise self._evaluate_raises
        return self._evaluate_result

    async def go_back(self, *, timeout: float | None = None) -> object | None:
        self.timeouts['go_back'] = timeout
        if self._go_back_error is not None:
            raise self._go_back_error
        if self._history_moves_to is not None:
            self.url = self._history_moves_to
        return self._go_back_result

    async def go_forward(self, *, timeout: float | None = None) -> object | None:
        self.timeouts['go_forward'] = timeout
        if self._go_forward_error is not None:
            raise self._go_forward_error
        if self._history_moves_to is not None:
            self.url = self._history_moves_to
        return self._go_forward_result

    async def wait_for_selector(
        self, selector: str, *, timeout: float | None = None, state: str | None = None
    ) -> object:
        self.timeouts['wait_for_selector'] = timeout
        self.wait_states.append(state)
        self.wait_queries.append(selector)
        if self._wait_for_error is not None:
            raise self._wait_for_error
        return None

    async def aria_snapshot(self, *, mode: str = 'default', timeout: float | None = None) -> str:
        self.timeouts['aria_snapshot'] = timeout
        if self._aria_snapshot_error is not None:
            raise self._aria_snapshot_error
        if self._navigate_during_capture_to is not None:
            self._url = self._navigate_during_capture_to
        return self._aria_snapshot_tree

    async def close(self) -> None:
        self.closed = True
        if self._close_error is not None:
            raise self._close_error
        self.emit('close', self)

    async def hover(self, selector: str, *, timeout: float | None = None) -> None:
        self.timeouts['hover'] = timeout
        if self._hover_error is not None:
            raise self._hover_error
        self.hovered.append(selector)

    async def press(self, selector: str, key: str, *, timeout: float | None = None) -> None:
        self.timeouts['press'] = timeout
        if self._press_error is not None:
            raise self._press_error
        self.pressed.append((selector, key))

    async def select_option(self, selector: str, value: Sequence[str], *, timeout: float | None = None) -> list[str]:
        self.timeouts['select_option'] = timeout
        if self._select_option_error is not None:
            raise self._select_option_error
        self.selected.append((selector, list(value)))
        return list(value)

    def on(self, event: str, handler: Callable[[object], None]) -> None:
        self.handlers.setdefault(event, []).append(handler)
        if event == 'popup':
            self.popup_events.append(event)
            self.popup_handlers.append(handler)

    def remove_listener(self, event: str, f: Callable[..., object]) -> None:
        # Strict like Playwright's emitter: removing a handler that was never added fails.
        kept = [handler for handler in self.handlers[event] if handler != f]
        assert len(kept) < len(self.handlers[event]), f'{f!r} was never added for {event!r}'
        self.handlers[event] = kept
        self.popup_handlers = [handler for handler in self.popup_handlers if handler != f]

    def emit(self, event: str, payload: object) -> None:
        """Deliver a page event the way Playwright's receive loop would."""
        for handler in self.handlers.get(event, []):
            handler(payload)


class LateFramesPage(FakePage):
    """A page that gets its child frames when a call reads its text."""

    def __init__(self, *frames: FakeFrameContent) -> None:
        super().__init__(body='Page text')
        self._late_frames = frames

    async def inner_text(self, selector: str, *, timeout: float | None = None) -> str:
        self.frames.extend(self._late_frames)
        return await super().inner_text(selector, timeout=timeout)


class FramedWhileReadPage(FakePage):
    """A page that gets a child frame while a call reads its text, and then reports an event."""

    def __init__(self, frame: FakeFrameContent, event: str, payload: Callable[[FakePage], object]) -> None:
        super().__init__(body='Page text')
        self._frame = frame
        self._event = event
        self._payload = payload

    async def inner_text(self, selector: str, *, timeout: float | None = None) -> str:
        self.frames.append(self._frame)
        self.emit('frameattached', self._frame)
        self.emit(self._event, self._payload(self))
        return await super().inner_text(selector, timeout=timeout)


class ControlledNavigationPage(FakePage):
    def __init__(self) -> None:
        super().__init__()
        self.first_navigation_started = asyncio.Event()
        self.release_first_navigation = asyncio.Event()

    async def goto(self, url: str, *, timeout: float | None = None) -> None:
        self.goto_calls.append(url)
        self._url = url
        if url == 'https://example.com/first':
            self.first_navigation_started.set()
            await self.release_first_navigation.wait()


class HangingMousePage(FakePage):
    """A page whose mouse never settles, to drive the coordinate-scroll deadline."""

    def __init__(self) -> None:
        super().__init__()
        self.mouse = HangingMouse()


class HangingMouse(FakeMouse):
    async def move(self, x: float, y: float) -> None:
        await asyncio.Event().wait()

    async def wheel(self, delta_x: float, delta_y: float) -> None:
        await asyncio.Event().wait()  # pragma: no cover -- unreachable; move never returns


class HangingScreenshotPage(FakePage):
    """A page whose `screenshot` blocks until cancelled, to drive mid-tool teardown."""

    def __init__(self) -> None:
        super().__init__()
        self.screenshot_started = asyncio.Event()

    async def screenshot(self, *, full_page: bool = False, timeout: float | None = None) -> bytes:
        self.screenshot_started.set()
        await asyncio.Event().wait()
        return self._screenshot_bytes  # pragma: no cover -- unreachable; the wait is cancelled


class HangingTitlePage(FakePage):
    async def title(self) -> str:
        await asyncio.Event().wait()
        return self._title  # pragma: no cover -- unreachable; the wait is cancelled


class HangingEvaluatePage(FakePage):
    """A page whose `evaluate` never returns, modelling a never-resolving promise."""

    async def evaluate(self, expression: str) -> object:
        await asyncio.Event().wait()
        return None  # pragma: no cover -- unreachable; the wait is cancelled


class UnansweredDialog(FakeDialog):
    """A dialog whose dismissal the driver has not yet confirmed."""

    def __init__(self) -> None:
        super().__init__(type='alert', message='hi')
        self.dismiss_started = asyncio.Event()

    async def dismiss(self) -> None:
        self.dismiss_started.set()
        await asyncio.Event().wait()


class AlertingEvaluatePage(HangingEvaluatePage):
    """A page whose script opens a dialog and, like `alert()`, does not return until it is answered."""

    def __init__(self, dialog: FakeDialog) -> None:
        super().__init__()
        self._dialog = dialog

    async def evaluate(self, expression: str) -> object:
        self.emit('dialog', self._dialog)
        return await super().evaluate(expression)


class FakeInstallerProcess:
    def __init__(self, *, returncode: int, output: bytes, hang: bool = False) -> None:
        self.returncode = returncode
        self.output = output
        self.hang = hang
        self.communicate_started = asyncio.Event()
        self.terminated = False
        self.waited = False

    async def communicate(self) -> tuple[bytes, None]:
        self.communicate_started.set()
        if self.hang:
            await asyncio.Event().wait()
        return self.output, None

    def terminate(self) -> None:
        self.terminated = True

    async def wait(self) -> int:
        self.waited = True
        return self.returncode


def install_fake_installer_process(monkeypatch: pytest.MonkeyPatch, process: FakeInstallerProcess) -> None:
    async def _create_subprocess_exec(*args: str, **kwargs: int) -> FakeInstallerProcess:
        return process

    monkeypatch.setattr(asyncio, 'create_subprocess_exec', _create_subprocess_exec)


class FakePlaywrightBrowser:
    def __init__(self, page: FakePage, *, close_error: Exception | None = None) -> None:
        self._page = page
        self._close_error = close_error
        self.closed = False
        self.contexts: list[FakeBrowserContext] = []
        self.cdp = FakeCDPSession()

    async def new_context(
        self,
        *,
        storage_state: StorageState | None = None,
        service_workers: str | None = None,
        accept_downloads: bool | None = None,
    ) -> FakeBrowserContext:
        context = FakeBrowserContext(
            self._page,
            storage_state=storage_state,
            service_workers=service_workers,
            accept_downloads=accept_downloads,
        )
        self._page._context = context  # pyright: ignore[reportPrivateUsage]
        self.contexts.append(context)
        return context

    async def new_browser_cdp_session(self) -> FakeCDPSession:
        return self.cdp

    async def close(self) -> None:
        self.closed = True
        if self._close_error is not None:
            raise self._close_error


class FakeChromium:
    def __init__(
        self,
        page: FakePage,
        *,
        executable_missing: bool = False,
        launch_error: Exception | None = None,
        close_error: Exception | None = None,
    ) -> None:
        self._page = page
        # An existing path so the real existence pre-check takes the launch
        # branch; a bogus path models a missing Chromium binary.
        self._executable_path = '/nonexistent/chromium-binary' if executable_missing else sys.executable
        self._launch_error = launch_error
        self._close_error = close_error
        self.launched: list[bool] = []
        self.sandboxed: list[bool] = []
        self.connected: list[str] = []
        self.no_defaults: list[bool | None] = []
        self.launch_timeouts: list[int] = []
        self.launch_args: list[list[str]] = []
        self.proxies: list[ProxySettings | None] = []
        self.browser: FakePlaywrightBrowser | None = None
        self.browsers: list[FakePlaywrightBrowser] = []

    @property
    def executable_path(self) -> str:
        return self._executable_path

    async def launch(
        self,
        *,
        headless: bool,
        chromium_sandbox: bool = False,
        timeout: int | None = None,
        args: Sequence[str] | None = None,
        proxy: ProxySettings | None = None,
    ) -> FakePlaywrightBrowser:
        self.launched.append(headless)
        self.sandboxed.append(chromium_sandbox)
        self.launch_timeouts.append(timeout if timeout is not None else -1)
        self.launch_args.append(list(args or ()))
        self.proxies.append(proxy)
        if self._launch_error is not None:
            raise self._launch_error
        self.browser = FakePlaywrightBrowser(self._page, close_error=self._close_error)
        self.browsers.append(self.browser)
        return self.browser

    async def connect_over_cdp(
        self, endpoint_url: str, *, timeout: int | None = None, no_defaults: bool | None = None
    ) -> FakePlaywrightBrowser:
        self.connected.append(endpoint_url)
        self.no_defaults.append(no_defaults)
        self.launch_timeouts.append(timeout if timeout is not None else -1)
        if self._launch_error is not None:
            raise self._launch_error
        self.browser = FakePlaywrightBrowser(self._page, close_error=self._close_error)
        self.browsers.append(self.browser)
        return self.browser


class FakeDriver:
    def __init__(self, chromium: FakeChromium) -> None:
        self.chromium = chromium


class FakeDriverCM:
    def __init__(self, driver: FakeDriver) -> None:
        self.driver = driver
        self._driver = driver
        self.entered = False
        self.entries = 0
        self.exited = False

    async def __aenter__(self) -> FakeDriver:
        self.entered = True
        self.entries += 1
        return self._driver

    async def __aexit__(self, *exc: object) -> bool:
        self.exited = True
        return False


def make_ctx() -> RunContext[None]:
    return RunContext[None](deps=None, model=TestModel(), usage=RunUsage())


def install_fake_driver(
    monkeypatch: pytest.MonkeyPatch,
    page: FakePage,
    *,
    executable_missing: bool = False,
    launch_error: Exception | None = None,
    close_error: Exception | None = None,
) -> FakeDriverCM:
    """Point the capability's `async_playwright` at a fake driver chain."""
    chromium = FakeChromium(
        page, executable_missing=executable_missing, launch_error=launch_error, close_error=close_error
    )
    cm = FakeDriverCM(FakeDriver(chromium))
    monkeypatch.setattr(toolset_module, 'async_playwright', lambda: cm)
    return cm


def recording_tracer() -> tuple[Tracer, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer('test'), exporter
