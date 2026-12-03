"""Visual overlay showing where the agent is acting in a headed browser: moving cursor + labelled element box.

`OverlaySession` wraps a `CDPSession`, injecting `_overlay.js` into every new document and announcing mouse/focus/JS
interactions before they execute. Hidden automatically during `Page.captureScreenshot` and `Page.printToPDF`.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Coroutine, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, TypeVar

import anyio
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from pydantic_ai._utils import cancel_and_drain
from pydantic_ai_harness._typeguards import is_str_keyed_dict
from pydantic_ai_harness.cdp_browser._client import CLOSED_ERRORS, CDPError, CDPSession

OVERLAY_JS = Path(__file__).with_name('_overlay.js').read_text(encoding='utf-8')
BINDING = '__agentOverlayShown'
CALL_TIMEOUT = 0.5
MAX_REPORT_CHARS = 200
"""The longest binding report read; the overlay's own, `{"cursor":[x,y]}`, is far shorter."""
DRIVER_OVERLAY_DELAY = 0.2
OVERLAY_DELAY = 0.4
"""Seconds each interaction is shown before it takes effect."""

_T = TypeVar('_T')


Point = tuple[float, float]

_POINT = TypeAdapter(Point)
_QUADS = TypeAdapter(list[Annotated[list[float], Field(min_length=8)]])


class _Shown(BaseModel):
    """What the overlay in the page reports through `BINDING` once it has shown an interaction."""

    cursor: Point | None = None


def _as_point(value: object) -> Point | None:
    """The cursor position the page reported, or `None` for anything else, since the page can return any value."""
    try:
        return _POINT.validate_python(value)
    except ValidationError:
        return None


class OverlaySession(CDPSession):
    """A `CDPSession` that shows the agent's interactions on the page, each for `OVERLAY_DELAY` seconds."""

    def __init__(self, session: CDPSession) -> None:
        super().__init__(session.client, session.session_id)
        self._delay: float = OVERLAY_DELAY
        self._source = f'{OVERLAY_JS}({json.dumps({"delay": self._delay * 1000})})'
        self._armed = 0
        self._cursor: Point | None = None
        self._shown_at = 0.0
        self._stuck = False
        self._calls: set[asyncio.Task[object]] = set()
        self._input_lock = anyio.Lock()
        self.client.on('Runtime.bindingCalled', self._on_binding)

    @contextmanager
    def shown_for(self, delay: float) -> Generator[None]:
        """Within the block, show each interaction for `delay` seconds at most, for a caller making many."""
        usual: float = self._delay
        self._delay = min(usual, delay)
        try:
            yield
        finally:
            self._delay = usual

    async def install(self) -> None:
        """Add the overlay to the open page and to every page opened after it.

        The binding is added once: without an execution context, Chrome keeps it for every context, including the
        ones later navigations create.
        """
        await super().send('Runtime.addBinding', {'name': BINDING})
        await super().send('Page.addScriptToEvaluateOnNewDocument', {'source': self._source})
        await super().send('Runtime.evaluate', {'expression': self._source})

    async def aclose(self) -> None:
        """Cancel the overlay calls still in flight and wait for them, before the connection they use closes."""
        await cancel_and_drain(*self._calls)

    async def send(self, method: str, params: dict[str, object] | None = None) -> dict[str, object]:
        params = params or {}
        if method in ('Page.captureScreenshot', 'Page.printToPDF'):
            try:
                await self._call('hide')
                return await super().send(method, params)
            finally:
                await self._post('show')
        if method in ('Runtime.evaluate', 'Runtime.callFunctionOn'):
            return await self._watch(method, params, real_input=False)
        if method.startswith('Input.') or method == 'DOM.focus':
            async with self._input_lock:
                return await self._watch(method, params, real_input=True)
        result = await super().send(method, params)
        if method in ('Page.navigate', 'Page.reload', 'Page.navigateToHistoryEntry') and self._cursor:
            await self._post('place', *self._cursor)
        return result

    async def _watch(self, method: str, params: dict[str, object], *, real_input: bool) -> dict[str, object]:
        """Send a command that can interact with the page, with the overlay showing what it does."""
        started = time.monotonic()
        self._armed += 1
        arm: tuple[object, ...] = ('arm', method == 'Input.dispatchMouseEvent', *(self._cursor or ()))
        try:
            # Awaited, so the page's report of what it showed is in before the command runs and the pause below is
            # measured from this command's interaction rather than an earlier one.
            await self._call(*arm)
            if real_input:
                await self._announce(method, params)
            result = await super().send(method, params)
        finally:
            self._armed -= 1
            if not self._armed:
                await self._post('disarm', *(self._cursor or ()))
        if real_input:
            return result
        now = time.monotonic()
        if self._shown_at >= started and (wait := self._delay - (now - self._shown_at)) > 0:
            await anyio.sleep(wait)
        return result

    async def _on_binding(self, session_id: str | None, params: dict[str, object]) -> None:
        """Note what the page has shown and when, so the command that showed it can be paced.

        The page's own scripts can call the binding too, so only a short report that arrives while a command is armed
        is read: the overlay's own is a cursor position, and a page can't make this parse on its own schedule.
        """
        if session_id != self.session_id or params.get('name') != BINDING or not self._armed:
            return
        payload = params.get('payload')
        if not isinstance(payload, str) or len(payload) > MAX_REPORT_CHARS:
            return
        try:
            shown = _Shown.model_validate_json(payload)
        except ValidationError:
            return
        if shown.cursor is not None:
            self._cursor = shown.cursor
        self._shown_at = time.monotonic()

    async def _announce(self, method: str, params: dict[str, object]) -> None:
        """Show where a command is about to act, and give the person watching `delay` seconds to see it."""
        point: tuple[float, float] | None = None
        label = 'click'
        if method == 'Input.dispatchMouseEvent' and params.get('type') in ('mousePressed', 'mouseMoved'):
            point = _as_point((params.get('x', 0), params.get('y', 0)))
        elif method == 'DOM.focus':
            point = await self._centre(params)
            label = 'focus'
        wait = params.get('type') != 'mouseMoved'
        if point and await self._call('at', *point, wait, label, self._delay * 1000) and wait and self._delay > 0:
            await anyio.sleep(self._delay)

    async def _centre(self, node: dict[str, object]) -> tuple[float, float] | None:
        """The middle of a node in the viewport, taking the same node parameters as `DOM.focus`."""
        try:
            with anyio.fail_after(CALL_TIMEOUT):
                res = await super().send('DOM.getContentQuads', node)
        except (CDPError, OSError, TimeoutError, *CLOSED_ERRORS):
            return None
        try:
            quads = _QUADS.validate_python(res.get('quads'))
        except ValidationError:
            return None
        if not quads:
            return None
        xs, ys = quads[0][0:8:2], quads[0][1:8:2]
        return sum(xs) / 4, sum(ys) / 4

    async def _call(self, op: str, *args: object) -> object:
        """Call the overlay in the page and return its answer, or None if there's no overlay or no answer in time."""
        if self._stuck:
            await self._post(op, *args)
            return None
        call = self._start(self._evaluate(op, *args))
        done, _ = await asyncio.wait({call}, timeout=CALL_TIMEOUT)
        if not done:
            self._stuck = True
            return None
        return call.result()

    async def _post(self, op: str, *args: object) -> None:
        """Call the overlay in the page without waiting for it; it runs before any command sent after this."""
        self._start(self._evaluate(op, *args))
        await anyio.sleep(0)

    def _start(self, coro: Coroutine[object, None, _T]) -> asyncio.Task[_T]:
        call = asyncio.create_task(coro)
        self._calls.add(call)
        call.add_done_callback(self._calls.discard)
        return call

    async def _evaluate(self, op: str, *args: object) -> object:
        expression = f'window.__agentOverlay?.({json.dumps([op, *args])[1:-1]})'
        try:
            result = await super().send('Runtime.evaluate', {'expression': expression, 'returnByValue': True})
        except (CDPError, OSError, *CLOSED_ERRORS):
            return None
        self._stuck = False
        inner = result.get('result')
        value: object = inner.get('value') if is_str_keyed_dict(inner) else None
        if op == 'disarm' and (point := _as_point(value)) is not None:
            self._cursor = point
        return value
