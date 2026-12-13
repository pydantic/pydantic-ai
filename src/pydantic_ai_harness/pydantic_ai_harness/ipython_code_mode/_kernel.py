"""A persistent Jupyter kernel that `IPythonCodeMode` runs model-written code in."""

from __future__ import annotations

import base64
import json
import os
import re
import secrets
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Literal, Protocol, Self

import anyio

from pydantic_ai.messages import BinaryImage

try:
    import zmq
    import zmq.asyncio
    from jupyter_client.asynchronous.client import AsyncKernelClient
    from jupyter_client.kernelspec import KernelSpec
    from jupyter_client.manager import AsyncKernelManager
# Covered only in CI lanes that install the harness without the `ipython` extra.
except ImportError as _import_error:  # pragma: lax no cover
    raise ImportError(
        '`jupyter-client` and `ipykernel` are required for IPythonCodeMode. '
        'Install them with: pip install "pydantic-ai-harness[ipython]"'
    ) from _import_error


class _KernelManager(Protocol):
    """The part of `AsyncKernelManager` used here, typed: jupyter-client leaves its async methods' results unknown."""

    @property
    def kernel_spec(self) -> KernelSpec | None: ...
    def start_kernel(self, *, cwd: str | None, env: dict[str, str]) -> Awaitable[None]: ...
    def shutdown_kernel(self, now: bool = False) -> Awaitable[None]: ...
    def is_alive(self) -> Awaitable[bool]: ...
    def interrupt_kernel(self) -> Awaitable[None]: ...
    def client(self, *, context: zmq.asyncio.Context) -> AsyncKernelClient: ...


_RESULT_MIME = 'application/vnd.pydantic-ai.result+json'
"""Mimetype of the JSON form of a cell's last expression, added by a display formatter the bootstrap registers."""

_IMAGE_MIMES = ('image/png', 'image/jpeg', 'image/gif', 'image/webp')

MAX_OUTPUT_CHARS = 10 * 1024 * 1024
"""Printed and displayed text kept per cell; the rest is dropped and counted."""

_LIVENESS_POLL_SECONDS = 1.0
"""How often a running cell checks that the kernel process is still alive."""

_INTERRUPT_GRACE_SECONDS = 5.0
"""How long an interrupted cell gets to stop before the kernel is shut down."""

_SHUTDOWN_WAIT_SECONDS = 5.0
"""How long `shutdown()` waits for a running cell, before interrupting it and again before killing its kernel."""


_SHORT_OPTIONS = re.compile(r'-(?=[^-])(?P<flags>[^-WXcm]*)(?:(?P<valued>[WXcm])(?P<value>.*))?', re.DOTALL)
"""A cluster of Python's short options, the last of which may take a value: attached, or the next argument."""


def _isolates_cwd(argv: list[str]) -> bool:
    """Whether a kernelspec's interpreter options include `-I` or `-P`, which keep the working directory off `sys.path`."""
    args = iter(argv[1:])
    for arg in args:
        option = _SHORT_OPTIONS.fullmatch(arg)
        if option is None:
            # A long option, or the module, script or `-`/`--` that ends the interpreter's options.
            if not arg.startswith('--') or arg == '--':
                return False
            takes_next = arg == '--check-hash-based-pycs'
        elif {'I', 'P'} & set(option['flags']) or option['valued'] in ('c', 'm'):
            return bool({'I', 'P'} & set(option['flags']))
        else:
            takes_next = option['valued'] is not None and not option['value']
        if takes_next:
            next(args, None)
    return False


def _safe_path_restore(spec: KernelSpec, safe_path: str | None) -> tuple[bool, bool]:
    """Whether the bootstrap restores `PYTHONSAFEPATH`, and the working directory on `sys.path`, after launching with it.

    Neither is restored where the caller or the kernelspec asked for safe-path mode itself.
    """
    restore_env = 'PYTHONSAFEPATH' not in spec.env
    return restore_env, restore_env and not safe_path and not _isolates_cwd(spec.argv)


_ANSI_ESCAPE = re.compile(r'\x1b\[[0-9;?]*[A-Za-z]')

# Runs once in each new kernel. Defines how injected functions reach the host: a call sends an
# `input_request` over the Jupyter stdin channel with a per-kernel token, and the host answers it
# with the tool's JSON result. The stdin channel is the one channel a kernel can use while a cell
# runs, so no extra socket or port is opened. It also registers a display formatter that renders a
# cell's last expression as JSON when it can be, so results reach the model as data, not a repr.
_BOOTSTRAP = """\
def _pydantic_ai_bootstrap(token, mime, restore_env, safe_path, add_cwd):
    import json
    import os
    import sys
    from IPython import get_ipython
    from IPython.core.formatters import BaseFormatter
    from ipykernel.kernelapp import IPKernelApp

    if restore_env and safe_path is None:
        os.environ.pop('PYTHONSAFEPATH', None)
    elif restore_env:
        os.environ['PYTHONSAFEPATH'] = safe_path
    # The entries `PYTHONSAFEPATH` skipped: `runpy`'s working directory first, then IPython `init_path`'s `''`, which IPython 9.7+ skips.
    if add_cwd and '' not in sys.path and not IPKernelApp.instance().ignore_cwd:
        site = [i for i, path in enumerate(sys.path) if os.path.basename(path) in ('site-packages', 'dist-packages')]
        sys.path.insert(site[0] if site else 0, '')
    if add_cwd:
        sys.path.insert(0, os.getcwd())

    shell = get_ipython()
    kernel = shell.kernel

    class ToolCallError(Exception):
        '''A function backed by an agent tool failed; the message carries the tool's error.'''

    def call(name, kwargs):
        reply = json.loads(kernel.raw_input(token + json.dumps({{'name': name, 'args': kwargs}}, default=repr)))
        if 'error' in reply:
            raise ToolCallError(reply['error'])
        return reply['value']

    def define(names):
        def make(name):
            def function(**kwargs):
                __tracebackhide__ = True
                return call(name, kwargs)
            function.__name__ = function.__qualname__ = name
            return function
        shell.user_ns.update({{name: make(name) for name in names}}, ToolCallError=ToolCallError)

    class ResultFormatter(BaseFormatter):
        format_type = mime

        def __call__(self, obj):
            try:
                return json.dumps(obj, allow_nan=False)
            except Exception:
                return None

    shell.display_formatter.formatters[mime] = ResultFormatter(parent=shell.display_formatter)
    shell.pydantic_ai_define_functions = define

_pydantic_ai_bootstrap({token!r}, {mime!r}, {restore_env!r}, {safe_path!r}, {add_cwd!r})
del _pydantic_ai_bootstrap
"""

CellOutcome = Literal['ok', 'error', 'interrupted', 'restarted', 'died']
"""How a cell ended.

- `'ok'`: it ran to completion.
- `'error'`: it raised; `CellResult.error` has the traceback.
- `'interrupted'`: it ran past the timeout and stopped on an interrupt. The kernel keeps its state.
- `'restarted'`: it ran past the timeout and ignored the interrupt, so the kernel was shut down.
- `'died'`: the kernel process exited, before or while the cell ran.
"""


@dataclass
class CellResult:
    """What one cell produced."""

    outcome: CellOutcome = 'ok'
    output: str = ''
    """Printed text and the text of non-image displays, in order, capped at `MAX_OUTPUT_CHARS`."""
    result: Any = None
    """The last expression: its JSON value, an image, or its `repr` when it has no JSON form."""
    images: list[BinaryImage] = field(default_factory=list[BinaryImage])
    """Images the cell displayed, such as `matplotlib` figures, in order."""
    error: str | None = None
    """The traceback, without terminal colors, when the cell raised."""


@dataclass
class _Collector:
    """Accumulates the iopub messages of one cell into a `CellResult`."""

    cell: CellResult = field(default_factory=CellResult)
    chunks: list[str] = field(default_factory=list[str])
    size: int = 0
    dropped: int = 0
    idle: bool = False

    def add(self, msg_type: str, content: Mapping[str, Any]) -> None:
        if msg_type == 'stream':
            self._write(content['text'])
        elif msg_type == 'execute_result':
            self.cell.result = _decode_result(content['data'])
        elif msg_type == 'display_data':
            data: Mapping[str, Any] = content['data']
            image = _decode_image(data)
            if image is not None:
                self.cell.images.append(image)
            elif 'text/plain' in data:
                self._write(f'{data["text/plain"]}\n')
        elif msg_type == 'error':
            traceback: Sequence[str] = content['traceback']
            self.cell.error = _ANSI_ESCAPE.sub('', '\n'.join(traceback))
            self.cell.outcome = 'error'
        elif msg_type == 'status' and content['execution_state'] == 'idle':
            self.idle = True

    def add_message(self, message: Mapping[str, Any], msg_id: str) -> None:
        # Skips other requests' messages, such as startup `kernel_info` replies; whether any arrive
        # during a given cell depends on timing.
        if message['parent_header'].get('msg_id') == msg_id:  # pragma: no branch
            self.add(message['msg_type'], message['content'])

    def _write(self, text: str) -> None:
        kept = text[: max(MAX_OUTPUT_CHARS - self.size, 0)]
        if kept:
            self.chunks.append(kept)
            self.size += len(kept)
        self.dropped += len(text) - len(kept)

    def finish(self) -> CellResult:
        output = ''.join(self.chunks)
        if self.dropped:
            output += f'\n[output truncated: {self.dropped} more characters were dropped]'
        self.cell.output = output
        return self.cell


@dataclass
class _CellDeadline:
    """When a running cell is due to be interrupted, and once it is, when its kernel is shut down."""

    at: float | None
    """A `time.monotonic()` reading, or `None` for a cell without a timeout."""
    interrupted: bool = False

    @classmethod
    def after(cls, timeout: float | None) -> _CellDeadline:
        return cls(None if timeout is None else time.monotonic() + timeout)

    def due(self) -> Literal['interrupt', 'restart'] | None:
        """`'interrupt'` once the timeout has passed, `'restart'` once the grace period after the interrupt has too."""
        if self.at is not None and time.monotonic() >= self.at:
            return 'restart' if self.interrupted else 'interrupt'
        return None

    def start_grace(self) -> None:
        self.interrupted = True
        self.at = time.monotonic() + _INTERRUPT_GRACE_SECONDS

    def poll_ms(self) -> int:
        """How long to wait for a message: the liveness poll interval, cut short by the deadline."""
        wait = _LIVENESS_POLL_SECONDS
        if self.at is not None:
            wait = max(min(wait, self.at - time.monotonic()), 0)
        return int(wait * 1000)

    def exclude_since(self, started: float) -> None:
        """Move the deadline back by the time since `started`, unless the cell has been interrupted."""
        if self.at is not None and not self.interrupted:
            self.at += time.monotonic() - started


def _decode_image(data: Mapping[str, Any]) -> BinaryImage | None:
    for mime in _IMAGE_MIMES:
        encoded = data.get(mime)
        if isinstance(encoded, str):
            try:
                return BinaryImage(data=base64.b64decode(encoded), media_type=mime)
            except ValueError:
                # Code can display any string under an image mimetype; the text form is used instead.
                return None
    return None


def _decode_result(data: Mapping[str, Any]) -> Any:
    image = _decode_image(data)
    if image is not None:
        return image
    encoded = data.get(_RESULT_MIME)
    if isinstance(encoded, str):
        return json.loads(encoded)
    return data.get('text/plain')


def _kernel_manager(kernel_name: str, context: zmq.asyncio.Context) -> _KernelManager:
    """A manager for a new kernel, talking to it over Unix sockets in the temp directory where the platform has them.

    A TCP kernel listens on local ports that other users of the machine can reach, and ipykernel
    warns about it on every start. Windows has no IPC transport, so it keeps Jupyter's TCP default.
    The caller owns `context`: not every supported jupyter-client closes one it creates itself.
    """
    if sys.platform == 'win32':  # pragma: no cover
        return AsyncKernelManager(kernel_name=kernel_name, context=context)
    ip = os.path.join(tempfile.gettempdir(), f'pydantic-ai-kernel-{secrets.token_hex(6)}')
    return AsyncKernelManager(kernel_name=kernel_name, transport='ipc', ip=ip, context=context)


@dataclass
class IPythonKernel:
    """A persistent Jupyter kernel that `IPythonCodeMode` runs code in.

    Without one, `IPythonCodeMode` starts a kernel when the model first runs code and shuts it down
    when the agent run ends. Pass the same instance to `IPythonCodeMode(kernel=...)` to keep the
    kernel, with its variables, imports, and loaded data, across runs: a conversation of several
    runs then shares one namespace. You own its lifecycle, so shut it down with `async with` or
    `shutdown()`:

    ```python {test="skip"}
    from pydantic_ai import Agent
    from pydantic_ai_harness import IPythonCodeMode
    from pydantic_ai_harness.ipython_code_mode import IPythonKernel


    async def main():
        async with IPythonKernel() as kernel:
            agent = Agent('anthropic:claude-sonnet-4-6', capabilities=[IPythonCodeMode(kernel=kernel)])
            result = await agent.run('Load data.csv into a DataFrame named `df`.')
            result = await agent.run('Plot `df`.', message_history=result.all_messages())
    ```

    The kernel runs one cell at a time, so runs that share it wait for each other. It is bound to the
    event loop it was started on.
    """

    kernel_name: str = 'python3'
    """The Jupyter kernelspec to launch.

    The default `'python3'` runs ipykernel with the agent's own Python interpreter, so code can import
    whatever the agent's environment has installed. Name another installed kernelspec to run code in a
    different environment; it must be an IPython kernel.
    """

    _: KW_ONLY

    cwd: str | Path | None = None
    """Working directory of the kernel process; unset, it inherits the agent process's."""

    env: Mapping[str, str] | None = field(default=None, repr=False)
    """The kernel process's complete environment, replacing the agent process's; start from `os.environ` to add or remove variables. Unset, it inherits the agent process's."""

    startup_timeout: float = 60.0
    """Seconds to wait for a new kernel to answer before giving up."""

    _manager: _KernelManager | None = field(default=None, init=False, repr=False)
    _client: AsyncKernelClient | None = field(default=None, init=False, repr=False)
    _context: zmq.asyncio.Context | None = field(default=None, init=False, repr=False)
    _token: str = field(default='', init=False, repr=False)

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.shutdown()

    async def start(self) -> None:
        """Start the kernel process, unless it is already running."""
        async with self._lock:
            await self._ensure_started()

    async def restart(self) -> None:
        """Replace the kernel process with a fresh one, discarding its state."""
        async with self._lock:
            await self._stop()
            await self._ensure_started()

    async def shutdown(self) -> None:
        """Stop the kernel process. A later `start()` or cell starts a fresh one.

        Shielded, so a run ending in cancellation still stops the process. A cell another run is still
        running gets 5 seconds to finish, is then interrupted, and 5 seconds later its kernel is killed,
        so this returns within about 10 seconds.
        """
        with anyio.CancelScope(shield=True):
            if not await self._acquire_lock_within(_SHUTDOWN_WAIT_SECONDS):
                await self._interrupt()
                if not await self._acquire_lock_within(_SHUTDOWN_WAIT_SECONDS):
                    # The run still holding the lock, in a cell or a tool call it made, finds the process gone the
                    # next time it polls the kernel, and finishes stopping it.
                    await self._kill()
                    return
            # Outside the wait's deadline: once stopping has started, cutting it short would leave the process
            # running with nothing left to stop it.
            try:
                await self._stop()
            finally:
                self._lock.release()

    async def _acquire_lock_within(self, seconds: float) -> bool:
        with anyio.move_on_after(seconds):
            await self._lock.acquire()
            return True
        return False

    async def _interrupt(self) -> None:
        # Unset only while the run holding the lock is starting or stopping the kernel.
        if self._manager is not None:  # pragma: no branch
            await self._manager.interrupt_kernel()

    async def _kill(self) -> None:
        # Unset only while the run holding the lock is starting or stopping the kernel.
        if self._manager is not None:  # pragma: no branch
            await self._shutdown_kernel(self._manager)

    async def _shutdown_kernel(self, manager: _KernelManager) -> None:
        # `_kill()` runs without `_lock`, so the run holding it can find the process gone and stop the kernel
        # too. jupyter-client fails the later of two overlapping `shutdown_kernel()` calls with
        # `InvalidStateError`; one after the other, both succeed.
        async with self._shutdown_lock:
            await manager.shutdown_kernel(now=True)

    @cached_property
    def _lock(self) -> anyio.Lock:
        """Serializes cells, created on first use so it binds to the event loop that uses the kernel."""
        return anyio.Lock()

    @cached_property
    def _shutdown_lock(self) -> anyio.Lock:
        """Serializes stopping the kernel process, which `_kill()` does without holding `_lock`."""
        return anyio.Lock()

    async def _ensure_started(self) -> None:
        if self._manager is not None:
            return
        context = zmq.asyncio.Context()
        manager = _kernel_manager(self.kernel_name, context)
        cwd = None if self.cwd is None else str(self.cwd)
        try:
            # Skip an `ipykernel_launcher.py` in `cwd`; the bootstrap undoes this unless the kernelspec asks for it too.
            # Reading the kernelspec reads its file, and `start_kernel` reuses it.
            spec = await anyio.to_thread.run_sync(lambda: manager.kernel_spec)
            assert spec is not None
            env = dict(os.environ if self.env is None else self.env)
            safe_path = env.get('PYTHONSAFEPATH')
            env['PYTHONSAFEPATH'] = '1'
            restore_env, add_cwd = _safe_path_restore(spec, safe_path)
            await manager.start_kernel(cwd=cwd, env=env)
        except BaseException:
            context.destroy(linger=0)
            raise
        # Given the same context, as a client left to create its own keeps it open after `stop_channels()`
        # on jupyter-client before 8.7, until the garbage collector finds it.
        client = manager.client(context=context)
        client.start_channels()
        self._manager, self._client, self._context = manager, client, context
        self._token = f'\x00pydantic-ai-tool-call:{secrets.token_hex(16)}\x00'
        try:
            await client.wait_for_ready(timeout=self.startup_timeout)
            bootstrap = await self._run_cell(
                _BOOTSTRAP.format(
                    token=self._token, mime=_RESULT_MIME, restore_env=restore_env, safe_path=safe_path, add_cwd=add_cwd
                ),
                silent=True,
            )
            if bootstrap.outcome != 'ok':
                raise RuntimeError(
                    f'Kernel {self.kernel_name!r} could not be set up for code mode; it must be an IPython kernel.'
                    f'\n{bootstrap.error or ""}'
                )
        except BaseException:
            with anyio.CancelScope(shield=True):
                await self._stop()
            raise

    async def _stop(self) -> None:
        manager, client, context = self._manager, self._client, self._context
        self._manager = self._client = self._context = None
        try:
            if client is not None:
                client.stop_channels()
            if manager is not None:
                await self._shutdown_kernel(manager)
        finally:
            # Also when stopping is cancelled or fails: nothing else holds the context now, and the garbage
            # collector would find it unclosed later, in unrelated code.
            if context is not None:
                context.destroy(linger=0)

    async def _execute(
        self,
        code: str,
        *,
        functions: Sequence[str],
        call_function: Callable[[str], Awaitable[str]],
        timeout: float | None,
    ) -> CellResult:
        """Run one cell, answering the calls its code makes to `functions` with `call_function`.

        `call_function` takes the JSON request a function sent and returns the JSON reply, a
        `value` or an `error`. Time spent in it doesn't count toward `timeout`.
        """
        async with self._lock:
            await self._ensure_started()
            if functions:
                # Every cell, so a function the code overwrote or `%reset` removed is back, and one the catalog
                # dropped answers with an error. A kernel that died since the last cell is found here.
                defined = await self._run_cell(
                    f'get_ipython().pydantic_ai_define_functions({list(functions)!r})', silent=True
                )
                if defined.outcome != 'ok':
                    return defined
            return await self._run_cell(code, call_function=call_function, timeout=timeout)

    async def _run_cell(
        self,
        code: str,
        *,
        silent: bool = False,
        call_function: Callable[[str], Awaitable[str]] | None = None,
        timeout: float | None = None,
    ) -> CellResult:
        manager, client = self._manager, self._client
        assert manager is not None, 'the kernel is started before a cell runs'
        assert client is not None, 'the kernel is started before a cell runs'
        # `stop_on_error=False`: by default ipykernel aborts the requests queued behind a cell that fails,
        # which would drop the next call's cell after a timeout or a cancelled run interrupted this one.
        msg_id = client.execute(code, silent=silent, store_history=not silent, allow_stdin=True, stop_on_error=False)
        iopub, stdin = client.iopub_channel.socket, client.stdin_channel.socket
        poller = zmq.asyncio.Poller()
        poller.register(iopub, zmq.POLLIN)
        poller.register(stdin, zmq.POLLIN)
        collector = _Collector()
        deadline = _CellDeadline.after(timeout)
        try:
            while not collector.idle:
                # Checked every iteration, not only when the kernel is quiet: a cell that keeps printing
                # never leaves the poll empty.
                match deadline.due():
                    case 'restart':
                        await self._stop()
                        return CellResult(outcome='restarted')
                    case 'interrupt':
                        await manager.interrupt_kernel()
                        deadline.start_grace()
                    case None:
                        pass
                events = dict(await poller.poll(deadline.poll_ms()))
                if not events and not await manager.is_alive():
                    await self._stop()
                    return CellResult(outcome='died')
                if stdin in events:
                    await self._answer_input_request(client, msg_id, call_function, deadline)
                if iopub in events:
                    collector.add_message(await client.get_iopub_msg(timeout=0), msg_id)
        except BaseException:
            # The run was cancelled mid-cell: stop the cell so a kernel that outlives the run is free.
            with anyio.CancelScope(shield=True):
                await self._abandon_cell(manager, msg_id)
            raise
        cell = collector.finish()
        if deadline.interrupted:
            # Also when the code caught the `KeyboardInterrupt` and finished: it ran past the timeout.
            cell.outcome = 'interrupted'
        return cell

    async def _answer_input_request(
        self,
        client: AsyncKernelClient,
        msg_id: str,
        call_function: Callable[[str], Awaitable[str]] | None,
        deadline: _CellDeadline,
    ) -> None:
        """Answer the cell's next `input_request`, with `call_function`'s reply when the cell called a function.

        The time `call_function` takes moves `deadline` back.
        """
        request = await client.get_stdin_msg(timeout=0)
        # A request from an earlier, interrupted cell can't arrive: interrupting it ends its wait.
        if request['parent_header'].get('msg_id') == msg_id:  # pragma: no branch
            prompt: str = request['content']['prompt']
            reply = ''
            if call_function is not None and prompt.startswith(self._token):
                started = time.monotonic()
                reply = await call_function(prompt[len(self._token) :])
                deadline.exclude_since(started)
            client.input(reply)

    async def _abandon_cell(self, manager: _KernelManager, msg_id: str) -> None:
        """Free the kernel from a cell whose run was cancelled, interrupting the cell or closing a dead kernel's channels."""
        # Unset only when stopping the kernel itself failed.
        if self._manager is not None:  # pragma: no branch
            if await manager.is_alive():
                await self._interrupt_abandoned_cell(msg_id)
            else:
                # `shutdown()` killed it while this cell waited on a tool call; close the channels.
                await self._stop()

    async def _interrupt_abandoned_cell(self, msg_id: str) -> None:
        """Interrupt a cell whose run was cancelled, and stop the kernel if the cell keeps running.

        The lock is released right after, so a cell still running would leave the next one queued
        behind it with nothing to stop it.
        """
        manager, client = self._manager, self._client
        assert manager is not None and client is not None, 'only called while the kernel is running'
        await manager.interrupt_kernel()
        with anyio.move_on_after(_INTERRUPT_GRACE_SECONDS):
            while True:
                message = await client.get_iopub_msg()
                content = message['content']
                if (
                    message['parent_header'].get('msg_id') == msg_id
                    and message['msg_type'] == 'status'
                    and content['execution_state'] == 'idle'
                ):
                    return
        await self._stop()
