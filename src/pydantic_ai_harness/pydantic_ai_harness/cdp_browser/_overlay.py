"""Visual overlay showing where the agent is acting in a headed browser: moving cursor + labelled element box.

`OverlaySession` wraps a `CDPSession`, injecting `_overlay.js` into every new document and announcing mouse/focus/JS
interactions before they execute. Hidden automatically during `Page.captureScreenshot` and `Page.printToPDF`.

Each interaction is shown for `delay` seconds before it takes effect:

- Real input (`Input.dispatchMouseEvent`, `DOM.focus`): the target is known here, so the overlay is shown and the
  command sent `delay` later.
- `el.click()`, `form.submit()` and `form.requestSubmit()` in the agent's JavaScript: the page stages them, shows them, and performs them
  `delay` later. The agent's command is kept open until they are done, so the click has happened by the time
  `browser_cdp` returns. The one difference the agent can see is that the click has not happened yet on the next
  line of the same script, which `STAGING_INSTRUCTIONS` tells it.
- Anything else, such as setting a value: shown as it happens, and the command's result held back for `delay`.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Coroutine, Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import anyio

from pydantic_ai_harness._typeguards import is_str_keyed_dict
from pydantic_ai_harness.cdp_browser._client import CLOSED_ERRORS, CDPError, CDPSession

OVERLAY_JS = Path(__file__).with_name('_overlay.js').read_text(encoding='utf-8')
BINDING = '__agentOverlayShown'
CALL_TIMEOUT = 0.5
STAGED_GRACE = 1.5
DRIVER_OVERLAY_DELAY = 0.2
OVERLAY_DELAY = 0.3
"""Seconds each interaction is shown for before it takes effect."""

STAGING_INSTRUCTIONS = """\

`el.click()`, `form.submit()` and `form.requestSubmit()` in `Runtime.evaluate` or `Runtime.callFunctionOn` take
effect just after that expression finishes, though before `browser_cdp` returns. So don't read the result of a
click in the same expression: read it with another `browser_cdp` call, which can be in the same turn.\
"""
"""For the agent, when clicks are staged, which is whenever the overlay is on."""


def _as_point(value: object) -> list[float] | None:
    if not isinstance(value, list):  # pragma: no cover
        return None
    items: list[object] = list(value)  # pyright: ignore[reportUnknownArgumentType]
    if len(items) == 2 and isinstance(items[0], int | float) and isinstance(items[1], int | float):
        return [float(items[0]), float(items[1])]
    return None  # pragma: no cover


class OverlaySession(CDPSession):
    """A `CDPSession` that shows the agent's interactions on the page.

    `cursor` and `box` turn on the moving dot and the labelled box. `delay` is the seconds each interaction is shown
    before it takes effect; with 0 nothing waits and clicks aren't staged, so only what has just happened is shown.
    """

    def __init__(
        self, session: CDPSession, *, cursor: bool = True, box: bool = True, delay: float = OVERLAY_DELAY
    ) -> None:
        super().__init__(session.client, session.session_id)
        self._delay: float = delay
        config = {'cursor': cursor, 'box': box, 'delay': delay * 1000}
        self._source = f'{OVERLAY_JS}({json.dumps(config)})'
        self._armed = 0
        self._cursor: list[float] | None = None
        self._shown_at = 0.0
        self._staged_until = 0.0
        self._nothing_staged = anyio.Event()
        self._stuck = False
        self._calls: set[asyncio.Task[Any]] = set()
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
        """Add the overlay to the open page and to every page opened after it."""
        await super().send('Page.addScriptToEvaluateOnNewDocument', {'source': self._source})
        await super().send('Runtime.evaluate', {'expression': self._source})

    async def send(self, method: str, params: dict[str, object] | None = None) -> dict[str, object]:
        params = params or {}
        if method in ('Page.captureScreenshot', 'Page.printToPDF'):
            await self._call('hide')
            try:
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
        arm: tuple[object, ...] = (
            'arm',
            # Real input is announced from here, so the page stages nothing.
            self._delay > 0 and not real_input,
            method == 'Input.dispatchMouseEvent',
            *(self._cursor or ()),
        )
        try:
            self._start(self._bind())
            if real_input:
                await self._call(*arm)
                await self._announce(method, params)
            else:
                await self._post(*arm)
            result = await super().send(method, params)
        finally:
            self._armed -= 1
            if not self._armed:  # pragma: no branch
                await self._post('disarm', *(self._cursor or ()))
        if real_input:
            return result
        now = time.monotonic()
        if self._staged_until > now:  # pragma: no cover
            with anyio.move_on_after(self._staged_until - now + STAGED_GRACE):
                await self._nothing_staged.wait()
            if self._cursor:
                await self._post('place', *self._cursor)
        elif self._shown_at >= started and (wait := self._delay - (now - self._shown_at)) > 0:  # pragma: no cover
            await anyio.sleep(wait)
        return result

    async def _on_binding(self, session_id: str | None, params: dict[str, object]) -> None:  # pragma: no cover
        if session_id != self.session_id or params.get('name') != BINDING:
            return
        payload = params.get('payload')
        if not isinstance(payload, str):
            return
        report: object = json.loads(payload)
        if not is_str_keyed_dict(report):
            return
        now = time.monotonic()
        point = _as_point(report.get('cursor'))
        if point is not None:
            self._cursor = point
        self._shown_at = now
        eta = report.get('eta')
        if isinstance(eta, int | float) and eta > 0:
            self._staged_until = now + float(eta) / 1000
            self._nothing_staged = anyio.Event()
        else:
            self._staged_until = 0.0
            self._nothing_staged.set()

    async def _announce(self, method: str, params: dict[str, object]) -> None:
        """Show where a command is about to act, and give the person watching `delay` seconds to see it."""
        point: tuple[float, float] | None = None
        label = 'click'
        if method == 'Input.dispatchMouseEvent' and params.get('type') in ('mousePressed', 'mouseMoved'):
            raw_x, raw_y = params.get('x', 0), params.get('y', 0)
            if isinstance(raw_x, int | float) and isinstance(raw_y, int | float):  # pragma: no branch
                point = (float(raw_x), float(raw_y))
        elif method == 'DOM.focus':
            point = await self._centre(params)
            label = 'focus'
        wait = params.get('type') != 'mouseMoved'
        if point and await self._call('at', *point, wait, label, self._delay * 1000) and wait and self._delay > 0:
            await anyio.sleep(self._delay)  # pragma: no cover

    async def _centre(self, node: dict[str, object]) -> tuple[float, float] | None:  # pragma: no cover
        """The middle of a node in the viewport, taking the same node parameters as `DOM.focus`."""
        try:
            with anyio.fail_after(CALL_TIMEOUT):
                res = await super().send('DOM.getContentQuads', node)
        except (CDPError, OSError, TimeoutError, *CLOSED_ERRORS):
            return None
        quads = res.get('quads')
        if not isinstance(quads, list):
            return None
        quad_list: list[object] = list(quads)  # pyright: ignore[reportUnknownArgumentType]
        if not quad_list:
            return None
        first_quad = quad_list[0]
        if not isinstance(first_quad, list):
            return None
        raw_coords: list[object] = list(first_quad)  # pyright: ignore[reportUnknownArgumentType]
        if len(raw_coords) < 8:
            return None
        coords: list[float] = []
        for value in raw_coords[:8]:
            if not isinstance(value, int | float):
                return None
            coords.append(float(value))
        xs, ys = coords[0::2], coords[1::2]
        return sum(xs) / 4, sum(ys) / 4

    async def _call(self, op: str, *args: object) -> object:
        """Call the overlay in the page and return its answer, or None if there's no overlay or no answer in time."""
        if self._stuck:  # pragma: no cover
            await self._post(op, *args)
            return None
        call = self._start(self._evaluate(op, *args))
        done, _ = await asyncio.wait({call}, timeout=CALL_TIMEOUT)
        if not done:  # pragma: no cover
            self._stuck = True
            return None
        return call.result()

    async def _post(self, op: str, *args: object) -> None:
        """Call the overlay in the page without waiting for it; it runs before any command sent after this."""
        self._start(self._evaluate(op, *args))
        await anyio.sleep(0)

    def _start(self, coro: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
        call = asyncio.create_task(coro)
        self._calls.add(call)
        call.add_done_callback(self._calls.discard)
        return call

    async def _bind(self) -> None:
        with suppress(CDPError, OSError, *CLOSED_ERRORS):
            await super().send('Runtime.addBinding', {'name': BINDING})

    async def _evaluate(self, op: str, *args: object) -> object:
        expression = f'window.__agentOverlay?.({json.dumps([op, *args])[1:-1]})'
        try:
            result = await super().send('Runtime.evaluate', {'expression': expression, 'returnByValue': True})
        except (CDPError, OSError, *CLOSED_ERRORS):  # pragma: no cover
            return None
        self._stuck = False
        inner = result.get('result')
        value: object = inner.get('value') if is_str_keyed_dict(inner) else None
        if op == 'disarm':
            point = _as_point(value)
            if point is not None:  # pragma: no branch
                self._cursor = point
        return value
