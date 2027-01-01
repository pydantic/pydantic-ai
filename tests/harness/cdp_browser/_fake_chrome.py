"""An in-process stand-in for Chrome: a DevTools websocket endpoint, and the process `launch_chrome` starts.

`FakeChrome` answers the commands `CDPBrowser` sends the way Chrome does, over a real websocket, so the client's
framing, response matching, event fan-out and teardown all run for real. Only the browser is faked: what Chrome
itself does with these commands is checked against a real one by `scripts/cdp_browser_smoke.py`.

A `Runtime.evaluate` expression that is a JSON object scripts the page: `{"pause": {...}}` makes it issue a request
that the egress guard must answer, and `{"dialog": "<type>"}` opens a dialog that blocks the command until it is
answered. The expression `hang` never answers, and `disconnect` closes the connection.
"""

from __future__ import annotations

import base64
import itertools
import json
import signal
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeGuard

import anyio
from websockets.asyncio.server import ServerConnection

CONNECTION: ContextVar[ServerConnection | None] = ContextVar('CONNECTION', default=None)
"""The connection whose message a task is answering."""

PAGE_TARGET_ID = 'PAGE-TARGET'
PAGE_SESSION = 'page-session'
OVERLAY_CALL = 'window.__agentOverlay?.('


@dataclass
class FakeProcess:
    """Stands in for Chrome's `anyio.abc.Process`: exits when Chrome is closed or its process group is killed."""

    pid: int
    returncode: int | None = None
    exited: anyio.Event = field(default_factory=anyio.Event)

    async def wait(self) -> int:
        await self.exited.wait()
        assert self.returncode is not None
        return self.returncode

    def exit(self, code: int) -> None:
        self.returncode = code
        self.exited.set()

    def kill(self) -> None:
        """What Windows teardown calls; like asyncio's, it raises for a process that already exited."""
        if self.returncode is not None:
            raise ProcessLookupError(self.pid)
        self.exit(-9)


def is_object_dict(value: object) -> TypeGuard[dict[str, object]]:
    return isinstance(value, dict)


def is_object_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def pause_expression(
    url: str, *, resource_type: str = 'Document', frame_id: str = PAGE_TARGET_ID, session_id: str = PAGE_SESSION
) -> str:
    """A `Runtime.evaluate` expression that makes the fake page issue a request, and returns the guard's verdict."""
    return json.dumps(
        {'pause': {'url': url, 'resourceType': resource_type, 'frameId': frame_id, 'sessionId': session_id}}
    )


@dataclass
class FakeChrome:
    """The browser end of the DevTools connection, with knobs for the cases a real Chrome produces rarely."""

    port: int = 0
    received: list[tuple[str | None, str, dict[str, object]]] = field(
        default_factory=list[tuple[str | None, str, dict[str, object]]]
    )
    """Every command received, as `(session id, method, params)`."""
    verdicts: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    """How the guard answered each paused request, as `(url, 'continue' | 'fail')`."""
    errors: dict[str, str] = field(default_factory=dict[str, str])
    """Methods to answer with a protocol error, and its message."""
    error_targets: set[str] = field(default_factory=set[str])
    """Target types whose `Fetch.enable` is answered with an error."""
    unanswered_targets: set[str] = field(default_factory=set[str])
    """Target types whose `Fetch.enable` is never answered."""
    unanswered_methods: set[str] = field(default_factory=set[str])
    """Methods never answered, as an input event a page handler never returns from."""
    redirects: dict[str, str] = field(default_factory=dict[str, str])
    """Navigation URLs that redirect, and where to: the redirect is paused as a request of its own, as Chrome does."""
    close_after_auto_attach: bool = False
    """Close the connection once the browser connection turns on auto-attach, before any tab is attached."""
    hanging: anyio.Event = field(default_factory=anyio.Event)
    """Set when the `hang` expression arrives."""
    bare_replies: set[str] = field(default_factory=set[str])
    """Methods to answer with no `result` at all."""
    child_targets: list[dict[str, object]] = field(default_factory=list[dict[str, object]])
    """Targets attached when the page session turns on auto-attach, as `targetInfo` dicts with a `sessionId`."""
    browser_events: list[object] = field(default_factory=list[object])
    """Raw messages sent when the browser connection turns on auto-attach, before the page is attached."""
    attach_page: bool = True
    write_port: bool = True
    exit_on_start: bool = False
    ignore_close: bool = False
    screenshot: bytes = b'\x89PNG fake image'
    driver_op_handler: Callable[[str, int | None, str | None], dict[str, object]] = lambda op, element_id, value: {}
    """Answers `Runtime.callFunctionOn` driver JS ops: `(op, id, value) -> result dict`."""
    stale_contexts: int = 0
    """How many of the next `Runtime.callFunctionOn` calls fail as if a navigation destroyed their context."""
    throwing_ops: set[str] = field(default_factory=set[str])
    """Driver JS ops that throw in the page, answered with `exceptionDetails`."""
    mouse_dialog: str | None = None
    """Dialog type `FakeChrome` opens on the first `mousePressed`, or `None` to open none."""
    dialog_answers: list[bool] = field(default_factory=list[bool])
    """How each dialog opened by `mouse_dialog` or `op_dialogs` was answered."""
    op_dialogs: dict[str, str] = field(default_factory=dict[str, str])
    """Dialog type to open once during a driver JS op or CDP method, keyed by op or method, held until answered."""
    overlay_ops: list[str] = field(default_factory=list[str])
    """Every call into the page's overlay, by op."""
    overlay_disarm: object = field(default_factory=lambda: {'cursor': [12.0, 34.0], 'shownAgo': None})
    """What the overlay answers to `disarm`: its cursor position and ms since an interaction was shown."""
    failing_overlay_ops: set[str] = field(default_factory=set[str])
    """Overlay ops answered with a protocol error, as when a navigation destroys the page mid-call."""
    hanging_overlay_ops: set[str] = field(default_factory=set[str])
    """Overlay ops never answered, as when the page's main thread is busy."""
    overlay_at_answer: object = None
    """What the overlay answers to `at`: truthy when it shows the point and asks for the pause before the action."""
    content_quads: object = field(default_factory=lambda: [[0, 0, 20, 0, 20, 10, 0, 10]])
    """What `DOM.getContentQuads` answers: the boxes of the node, as `[x1, y1, ..., x4, y4]` lists."""
    browser_pid: int | None = None
    """The browser process id `SystemInfo.getProcessInfo` reports; `None` reports the launched process's."""
    port_file_at_launch: list[bool] = field(default_factory=list[bool])
    """Whether each launch found a `DevToolsActivePort` already in its profile."""
    opened_tabs: dict[str, str] = field(default_factory=dict[str, str])
    """Tabs opened with `Target.createTarget`, and the DevTools path of the browser each is in.

    Each is attached after the first page when a connection to that browser turns on auto-attach.
    """
    auto_attached: list[ServerConnection] = field(default_factory=list[ServerConnection])
    """Open connections that turned on browser-level auto-attach, told of each tab their browser opens since."""
    launches: list[list[str]] = field(default_factory=list[list[str]])
    preferences: list[object] = field(default_factory=list[object])
    """The profile preferences each launch found, which are gone once the profile is removed."""
    processes: list[FakeProcess] = field(default_factory=list['FakeProcess'])
    killed_groups: list[int] = field(default_factory=list[int])
    signalled_groups: list[int] = field(default_factory=list[int])
    """Every `killpg` call, including those for a group already gone."""
    connections: list[ServerConnection] = field(default_factory=list[ServerConnection])
    """Every DevTools connection opened, in order."""
    _ws: ServerConnection | None = None
    _ids: itertools.count[int] = field(default_factory=lambda: itertools.count(1))
    _launches_by_path: dict[str, tuple[FakeProcess, Path]] = field(
        default_factory=dict[str, tuple['FakeProcess', Path]]
    )
    _verdict_events: dict[str, tuple[anyio.Event, list[str]]] = field(
        default_factory=dict[str, tuple[anyio.Event, list[str]]]
    )
    _dialog_answer: tuple[anyio.Event, list[bool]] | None = None

    @property
    def process(self) -> FakeProcess:
        return self.processes[-1]

    async def start(self, args: list[str]) -> FakeProcess:
        """Replaces `start_process`: write `DevToolsActivePort` to the profile, as Chrome does once it listens."""
        self.launches.append(args)
        process = FakeProcess(pid=4_000_000 + len(self.processes))
        self.processes.append(process)
        profile = Path(next(arg for arg in args if arg.startswith('--user-data-dir=')).split('=', 1)[1])
        self.port_file_at_launch.append(await anyio.Path(profile / 'DevToolsActivePort').exists())
        file = anyio.Path(profile / 'Default' / 'Preferences')
        preferences: object = json.loads(await file.read_text()) if await file.exists() else None
        self.preferences.append(preferences)
        path = f'/devtools/browser/fake-{process.pid}'
        self._launches_by_path[path] = (process, profile)
        if self.write_port:
            await anyio.Path(profile / 'DevToolsActivePort').write_text(f'{self.port}\n{path}\n')
        if self.exit_on_start:
            process.exit(21)
        return process

    def killpg(self, pgid: int, sig: int) -> None:
        """Replaces `os.killpg`: an exited Chrome has no group left to signal, as on Linux."""
        process = next(p for p in self.processes if p.pid == pgid)
        assert sig == signal.SIGKILL
        self.signalled_groups.append(pgid)
        if process.returncode is not None:
            raise ProcessLookupError(pgid)
        self.killed_groups.append(pgid)
        process.exit(-signal.SIGKILL)

    @property
    def ws(self) -> ServerConnection:
        """The connection the message being answered came on, so runs connected at once each get their own replies."""
        ws = CONNECTION.get(self._ws)
        assert ws is not None
        return ws

    def _browser_path(self, ws: ServerConnection) -> str:
        """The DevTools path `ws` connected on, which names the launched browser."""
        assert ws.request is not None
        return ws.request.path

    def _connection_launch(self) -> tuple[FakeProcess, Path]:
        return self._launches_by_path[self._browser_path(self.ws)]

    async def handle(self, ws: ServerConnection) -> None:
        self._ws = ws
        self.connections.append(ws)
        CONNECTION.set(ws)
        try:
            async with anyio.create_task_group() as tg:
                async for raw in ws:
                    message: dict[str, object] = json.loads(raw)
                    tg.start_soon(self._answer, message)
        finally:
            if ws in self.auto_attached:
                self.auto_attached.remove(ws)

    async def send_raw(self, message: object, ws: ServerConnection | None = None) -> None:
        await (ws or self.ws).send(json.dumps(message))

    async def _event(
        self, method: str, params: dict[str, object], session_id: str | None, ws: ServerConnection | None = None
    ) -> None:
        message: dict[str, object] = {'method': method, 'params': params}
        if session_id is not None:
            message['sessionId'] = session_id
        await self.send_raw(message, ws)

    async def _reply(self, message: dict[str, object], result: dict[str, object]) -> None:
        reply: dict[str, object] = {'id': message['id'], 'result': result}
        if 'sessionId' in message:
            reply['sessionId'] = message['sessionId']
        await self.send_raw(reply)

    async def _attach(self, info: dict[str, object], parent: str | None, ws: ServerConnection | None = None) -> None:
        session_id = info['sessionId']
        target_info = {k: v for k, v in info.items() if k != 'sessionId'}
        await self._event(
            'Target.attachedToTarget',
            {'sessionId': session_id, 'targetInfo': target_info, 'waitingForDebugger': True},
            parent,
            ws,
        )

    async def pause(self, request: dict[str, object], ws: ServerConnection | None = None) -> str:
        """Pause a request on `ws` (the connection being answered by default) and return how it was answered."""
        request_id = f'request-{next(self._ids)}'
        decided = anyio.Event()
        verdict: list[str] = []
        self._verdict_events[request_id] = (decided, verdict)
        await self._event(
            'Fetch.requestPaused',
            {
                'requestId': request_id,
                'request': {'url': request['url'], 'method': 'GET'},
                'frameId': request['frameId'],
                'resourceType': request['resourceType'],
            },
            str(request['sessionId']),
            ws,
        )
        await decided.wait()
        self.verdicts.append((str(request['url']), verdict[0]))
        return verdict[0]

    async def _answer(self, message: dict[str, object]) -> None:  # noqa: C901
        method = str(message['method'])
        raw_params = message.get('params')
        params = raw_params if is_object_dict(raw_params) else {}
        session_id = message.get('sessionId')
        session_id = session_id if isinstance(session_id, str) else None
        self.received.append((session_id, method, params))
        if method in self.errors:
            await self.send_raw({'id': message['id'], 'error': {'code': -32000, 'message': self.errors[method]}})
            return
        if method in self.unanswered_methods:
            return
        await self._open_op_dialog(method, session_id)
        if method in self.bare_replies:
            await self.send_raw({'id': message['id']})
            return
        if method == 'Target.setAutoAttach':
            await self._reply(message, {})
            if session_id is None and self.close_after_auto_attach:
                await self.ws.close()
            elif session_id is None:
                self.auto_attached.append(self.ws)
                for event in self.browser_events:
                    await self.send_raw(event)
                if self.attach_page:
                    await self._attach({'sessionId': PAGE_SESSION, 'targetId': PAGE_TARGET_ID, 'type': 'page'}, None)
                for target_id, path in self.opened_tabs.items():
                    if path == self._browser_path(self.ws):
                        await self._attach(
                            {'sessionId': f'session-{target_id}', 'targetId': target_id, 'type': 'page'}, None
                        )
            elif session_id == PAGE_SESSION:
                for child in self.child_targets:
                    await self._attach(child, PAGE_SESSION)
        elif method == 'Fetch.enable' and self._target_type(session_id) in self.unanswered_targets:
            return
        elif method == 'Fetch.enable' and self._target_type(session_id) in self.error_targets:
            await self.send_raw(
                {'id': message['id'], 'error': {'code': -32601, 'message': "'Fetch.enable' wasn't found"}}
            )
        elif method in ('Fetch.continueRequest', 'Fetch.failRequest'):
            decided, verdict = self._verdict_events.pop(str(params['requestId']))
            verdict.append('continue' if method == 'Fetch.continueRequest' else 'fail')
            decided.set()
            await self._reply(message, {})
        elif method == 'Page.navigate':
            url = str(params['url'])
            outcome = await self.pause(
                {'url': url, 'resourceType': 'Document', 'frameId': PAGE_TARGET_ID, 'sessionId': PAGE_SESSION}
            )
            if outcome == 'continue' and url in self.redirects:
                outcome = await self.pause(
                    {
                        'url': self.redirects[url],
                        'resourceType': 'Document',
                        'frameId': PAGE_TARGET_ID,
                        'sessionId': PAGE_SESSION,
                    }
                )
            if outcome == 'fail':
                await self._reply(message, {'frameId': PAGE_TARGET_ID, 'errorText': 'net::ERR_BLOCKED_BY_CLIENT'})
            else:
                await self._reply(message, {'frameId': PAGE_TARGET_ID})
                await self._event('Page.loadEventFired', {'timestamp': 1.0}, session_id)
        elif method == 'Page.getFrameTree':
            await self._reply(message, {'frameTree': {'frame': {'id': PAGE_TARGET_ID}}})
        elif method == 'Page.createIsolatedWorld':
            await self._reply(message, {'executionContextId': 42})
        elif method == 'Target.createTarget':
            target_id = f'TAB-{len(self.opened_tabs) + 1}'
            path = self.opened_tabs[target_id] = self._browser_path(self.ws)
            await self._reply(message, {'targetId': target_id})
            for ws in self.auto_attached:
                if self._browser_path(ws) == path:
                    await self._attach(
                        {'sessionId': f'session-{target_id}', 'targetId': target_id, 'type': 'page'}, None, ws
                    )
        elif method == 'Runtime.evaluate':
            await self._evaluate(message, str(params['expression']), session_id)
        elif method == 'Runtime.callFunctionOn':
            await self._call_function_on(message, params, session_id)
        elif method == 'Page.handleJavaScriptDialog':
            assert self._dialog_answer is not None
            answered, accepted = self._dialog_answer
            accepted.append(bool(params['accept']))
            answered.set()
            await self._reply(message, {})
        elif method == 'DOM.getContentQuads':
            await self._reply(message, {'quads': self.content_quads})
        elif method == 'Page.captureScreenshot':
            await self._reply(message, {'data': base64.b64encode(self.screenshot).decode()})
        elif method == 'Input.dispatchMouseEvent' and params.get('type') == 'mousePressed' and self.mouse_dialog:
            dialog_type, self.mouse_dialog = self.mouse_dialog, None
            answered, _ = self._dialog_answer = (anyio.Event(), self.dialog_answers)
            await self._event(
                'Page.javascriptDialogOpening',
                {'type': dialog_type, 'message': 'Continue?'},
                session_id,
            )
            await answered.wait()
            await self._reply(message, {})
        elif method == 'SystemInfo.getProcessInfo':
            process, _ = self._connection_launch()
            browser_pid = process.pid if self.browser_pid is None else self.browser_pid
            await self._reply(message, {'processInfo': [{'type': 'browser', 'id': browser_pid, 'cpuTime': 0}]})
        elif method == 'Browser.close':
            if not self.ignore_close:
                process, profile = self._connection_launch()
                process.exit(0)
                # Chrome removes its port file as it exits, so a later run on the profile launches a new one.
                (profile / 'DevToolsActivePort').unlink(missing_ok=True)
                await self.ws.close()
        else:
            await self._reply(message, {})

    async def _open_op_dialog(self, trigger: str, session_id: str | None) -> None:
        """Open the dialog `op_dialogs` names for `trigger`, once, and hold the command until it is answered."""
        dialog_type = self.op_dialogs.pop(trigger, None)
        if dialog_type is None:
            return
        answered, _ = self._dialog_answer = (anyio.Event(), self.dialog_answers)
        await self._event('Page.javascriptDialogOpening', {'type': dialog_type, 'message': 'Sure?'}, session_id)
        await answered.wait()

    async def _call_function_on(
        self, message: dict[str, object], params: dict[str, object], session_id: str | None
    ) -> None:
        if self.stale_contexts:
            self.stale_contexts -= 1
            await self.send_raw(
                {'id': message['id'], 'error': {'code': -32000, 'message': 'Cannot find context with specified id'}}
            )
            return
        raw_args = params['arguments']
        assert is_object_list(raw_args)
        arguments = [argument for argument in raw_args if is_object_dict(argument)]
        assert len(arguments) == len(raw_args)
        op, element_id, value = (argument['value'] for argument in arguments)
        assert isinstance(op, str)
        assert element_id is None or isinstance(element_id, int)
        assert value is None or isinstance(value, str)
        await self._open_op_dialog(op, session_id)
        if op in self.throwing_ops:
            await self._reply(message, {'exceptionDetails': {'text': f'{op} threw'}})
            return
        result = self.driver_op_handler(op, element_id, value)
        await self._reply(message, {'result': {'type': 'object', 'value': result}})

    async def _overlay_call(self, message: dict[str, object], args: list[object]) -> None:
        """Answer a call into the page's overlay as `_overlay.js` does."""
        op = args[0]
        self.overlay_ops.append(str(op))
        if op in self.hanging_overlay_ops:
            return
        if op in self.failing_overlay_ops:
            await self.send_raw(
                {'id': message['id'], 'error': {'code': -32000, 'message': 'Execution context destroyed'}}
            )
            return
        value = self.overlay_disarm if op == 'disarm' else self.overlay_at_answer if op == 'at' else None
        await self._reply(message, {'result': {'type': 'object', 'value': value}})

    async def _evaluate(self, message: dict[str, object], expression: str, session_id: str | None) -> None:
        if expression.startswith(OVERLAY_CALL):
            await self._overlay_call(message, json.loads(f'[{expression[len(OVERLAY_CALL) : -1]}]'))
            return
        if expression == 'hang':
            self.hanging.set()
            return
        if expression == 'disconnect':
            await self.ws.close()
            return
        if expression.startswith('{'):
            script: dict[str, object] = json.loads(expression)
            if is_object_dict(pause := script.get('pause')):
                outcome = await self.pause(pause)
                await self._reply(message, {'result': {'type': 'string', 'value': outcome}})
                return
            answered, accepted = self._dialog_answer = (anyio.Event(), [])
            await self._event('Page.javascriptDialogOpening', {'type': script['dialog']}, session_id)
            await answered.wait()
            await self._reply(message, {'result': {'type': 'boolean', 'value': accepted[0]}})
            return
        await self._reply(message, {'result': {'type': 'string', 'value': 'Example Domain'}})

    def _target_type(self, session_id: str | None) -> str:
        if session_id == PAGE_SESSION or session_id in {f'session-{tab}' for tab in self.opened_tabs}:
            return 'page'
        return next((str(child['type']) for child in self.child_targets if child['sessionId'] == session_id), 'page')
