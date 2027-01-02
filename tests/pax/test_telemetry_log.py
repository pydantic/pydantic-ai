"""Telemetry SDK warnings and event loop errors go to files instead of over the interactive editor."""

import asyncio
import gc
import importlib
import io
import logging
import os
import sys
import threading
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

import pytest
from rich.console import Console
from rich.logging import RichHandler

import pydantic_ai
import pydantic_ai_pax.ui.telemetry_log as telemetry_log_module
from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.models.test import TestModel
from pydantic_ai_pax import chat
from pydantic_ai_pax.__main__ import quiet_telemetry_logs
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.ui.telemetry_log import detach_fastmcp_logger, runtime_log, telemetry_log, unhandled_log
from tests.pax.conftest import unconfigured_logging
from tests.pax.test_app_edges import inputs

_METRICS = 'opentelemetry.exporter.otlp.proto.http.metric_exporter'
_NOTICE = 'Logfire or OpenTelemetry reported problems, such as failed exports. See {}.\n'


class _Exports(AbstractCapability[None]):
    """`/fail` logs what Logfire's and OpenTelemetry's exporters log when a request to Logfire times out."""

    def get_commands(self, context: CommandContext) -> Sequence[Command]:
        def fail(args: list[str]) -> str:
            logging.getLogger('logfire').warning('Currently retrying %s failed export(s) (%s bytes)', 1, 955)
            logging.getLogger(_METRICS).error('Failed to export metrics batch code: %s, reason: %s', None, 'timed out')
            logging.getLogger('logfire').info('Not a problem')
            return 'Failed.'

        return [Command(name='fail', description='Log export failures', handler=fail)]


async def _chat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commands: list[str]) -> str:
    inputs(monkeypatch, [*commands, '/exit'])
    output = io.StringIO()
    await chat(
        Agent(TestModel()),
        deps=None,
        plugins=[_Exports()],
        settings=Settings(model='test'),
        console=Console(file=output, width=1000),
        store=SettingsStore(tmp_path / 'config.db'),
    )
    return output.getvalue()


async def test_export_problems_go_to_a_file_not_the_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    loggers = [logging.getLogger(name) for name in ('logfire', 'opentelemetry')]
    before = [(logger.propagate, list(logger.handlers)) for logger in loggers]

    # Even with INFO enabled on the logger, only warnings and errors reach the file, as only they reach `lastResort`.
    logging.getLogger('logfire').setLevel(logging.INFO)
    try:
        with unconfigured_logging():
            text = await _chat(tmp_path, monkeypatch, ['/fail'])
    finally:
        logging.getLogger('logfire').setLevel(logging.NOTSET)
    with unconfigured_logging():
        # Nothing fell through to `logging.lastResort`, which writes to stderr, over the editor.
        assert capsys.readouterr().err == ''
        # The session leaves logging as it found it, so later records reach stderr again.
        assert [(logger.propagate, list(logger.handlers)) for logger in loggers] == before
        logging.getLogger('logfire').warning('After the session')
        assert capsys.readouterr().err == 'After the session\n'

    log = tmp_path / 'telemetry.log'
    if os.name != 'nt':  # pragma: no branch
        assert log.stat().st_mode & 0o777 == 0o600
    assert [line.split(' ', 2)[2] for line in log.read_text().splitlines()] == [
        'WARNING logfire: Currently retrying 1 failed export(s) (955 bytes)',
        f'ERROR {_METRICS}: Failed to export metrics batch code: None, reason: timed out',
    ]
    assert 'Currently retrying' not in text
    assert text.endswith(_NOTICE.format(log))


async def test_null_handlers_do_not_keep_records_out_of_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The entry point's `NullHandler`, or one on a descendant, discards records, so they still go to the file."""
    monkeypatch.setattr(logging.getLogger(_METRICS), 'handlers', [logging.NullHandler()])

    # As `main()` runs the CLI: its `NullHandler` on the telemetry loggers is in place before the session starts.
    with unconfigured_logging(), quiet_telemetry_logs():
        text = await _chat(tmp_path, monkeypatch, ['/fail'])
        assert capsys.readouterr().err == ''

    log = tmp_path / 'telemetry.log'
    assert [line.split(' ', 2)[2] for line in log.read_text().splitlines()] == [
        'WARNING logfire: Currently retrying 1 failed export(s) (955 bytes)',
        f'ERROR {_METRICS}: Failed to export metrics batch code: None, reason: timed out',
    ]
    assert text.endswith(_NOTICE.format(log))


async def test_handlers_the_application_configured_still_get_their_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An application embedding `chat()` that handles `logfire` itself keeps those records; the rest are redirected."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    monkeypatch.setattr(logging.getLogger('logfire'), 'handlers', [handler])

    with unconfigured_logging():
        text = await _chat(tmp_path, monkeypatch, ['/fail'])

    assert stream.getvalue() == 'Currently retrying 1 failed export(s) (955 bytes)\n'
    log = tmp_path / 'telemetry.log'
    assert [line.split(' ', 2)[2] for line in log.read_text().splitlines()] == [
        f'ERROR {_METRICS}: Failed to export metrics batch code: None, reason: timed out',
    ]
    assert text.endswith(_NOTICE.format(log))


async def test_handlers_the_application_configured_on_a_descendant_still_get_their_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A record an application handles on a more specific logger is not also written to the file."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    monkeypatch.setattr(logging.getLogger(_METRICS), 'handlers', [handler])

    with unconfigured_logging():
        text = await _chat(tmp_path, monkeypatch, ['/fail'])

    assert stream.getvalue() == 'Failed to export metrics batch code: None, reason: timed out\n'
    log = tmp_path / 'telemetry.log'
    assert [line.split(' ', 2)[2] for line in log.read_text().splitlines()] == [
        'WARNING logfire: Currently retrying 1 failed export(s) (955 bytes)',
    ]
    assert text.endswith(_NOTICE.format(log))


async def test_the_log_rotates_at_its_limit_keeping_one_previous_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / 'telemetry.log'
    log.write_bytes(b'x' * 1_000_000)
    with unconfigured_logging():
        await _chat(tmp_path, monkeypatch, ['/fail'])
    assert (tmp_path / 'telemetry.log.1').read_bytes() == b'x' * 1_000_000
    assert 'Currently retrying' in log.read_text()
    if os.name != 'nt':  # pragma: no branch
        assert log.stat().st_mode & 0o777 == 0o600


async def test_a_root_handler_added_during_the_session_still_gets_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Records keep propagating, so an application handler added on the root mid-session is not cut off."""
    stream = io.StringIO()

    class _Late(AbstractCapability[None]):
        def get_commands(self, context: CommandContext) -> Sequence[Command]:
            def attach(args: list[str]) -> str:
                logging.getLogger().addHandler(logging.StreamHandler(stream))
                return 'Attached.'

            return [Command(name='attach', description='Add a root handler', handler=attach)]

    inputs(monkeypatch, ['/attach', '/fail', '/exit'])
    with unconfigured_logging():
        await chat(
            Agent(TestModel()),
            deps=None,
            plugins=[_Exports(), _Late()],
            settings=Settings(model='test'),
            console=Console(file=io.StringIO(), width=1000),
            store=SettingsStore(tmp_path / 'config.db'),
        )
    assert 'Currently retrying 1 failed export(s) (955 bytes)' in stream.getvalue()


class _Reset(AbstractCapability[None]):
    """`/reset` fails a loop callback as Windows' Proactor teardown does when the peer already reset the socket."""

    def get_commands(self, context: CommandContext) -> Sequence[Command]:
        def shutdown() -> None:
            raise ConnectionResetError(10054, 'An existing connection was forcibly closed by the remote host')

        def reset(args: list[str]) -> str:
            asyncio.get_running_loop().call_soon(shutdown)
            return 'Reset.'

        return [Command(name='reset', description='Fail a loop callback', handler=reset)]


async def test_event_loop_errors_go_to_a_file_not_the_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    inputs(monkeypatch, ['/reset', '/exit'])
    output = io.StringIO()
    loop = asyncio.get_running_loop()
    # The default handler, as under `pax`'s own loop, rather than the one anyio's test runner installs.
    runner_handler = loop.get_exception_handler()
    loop.set_exception_handler(None)
    try:
        with unconfigured_logging():
            await chat(
                Agent(TestModel()),
                deps=None,
                plugins=[_Reset()],
                settings=Settings(model='test'),
                console=Console(file=output, width=1000),
                store=SettingsStore(tmp_path / 'config.db'),
            )
            assert capsys.readouterr().err == ''
    finally:
        loop.set_exception_handler(runner_handler)

    log = (tmp_path / 'asyncio.log').read_text()
    assert 'ERROR asyncio: Exception in callback' in log
    assert 'ConnectionResetError: [Errno 10054]' in log
    assert output.getvalue().endswith(
        f'The event loop reported problems, such as connections reset while closing. See {tmp_path / "asyncio.log"}.\n'
    )
    assert not (tmp_path / 'telemetry.log').exists()


async def test_a_session_without_problems_creates_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with unconfigured_logging():
        text = await _chat(tmp_path, monkeypatch, [])
    assert not (tmp_path / 'telemetry.log').exists()
    assert not (tmp_path / 'asyncio.log').exists()
    assert not (tmp_path / 'pax.log').exists()
    assert 'Logfire or OpenTelemetry' not in text
    assert 'Background warnings or errors were logged' not in text


async def test_an_unwritable_file_stays_quiet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A record the file cannot take is dropped: a logging traceback on stderr would land over the editor."""
    (tmp_path / 'telemetry.log').mkdir()
    with unconfigured_logging():
        text = await _chat(tmp_path, monkeypatch, ['/fail'])
        assert capsys.readouterr().err == ''
    assert 'Logfire or OpenTelemetry' not in text


def test_a_dotted_logger_name_writes_to_a_new_directory(tmp_path: Path) -> None:
    """Local logging with no provider request, so not a VCR test."""
    log = tmp_path / 'logs' / 'dotted.log'
    with (
        unconfigured_logging(),
        unhandled_log(log, ('pax_test.dotted',), notice='Problems', console=Console(file=io.StringIO())),
    ):
        logging.getLogger('pax_test.dotted').warning('own')
        logging.getLogger('pax_test.dotted.child').warning('child')
    assert [line.split(' ', 2)[2] for line in log.read_text().splitlines()] == [
        'WARNING pax_test.dotted: own',
        'WARNING pax_test.dotted.child: child',
    ]
    if os.name != 'nt':  # pragma: no branch
        assert log.parent.stat().st_mode & 0o777 == 0o700


class _BackgroundNoise(AbstractCapability[None]):
    """`/noise` triggers the non-telemetry stderr paths that would otherwise tear through the live prompt."""

    def get_commands(self, context: CommandContext) -> Sequence[Command]:
        def noise(args: list[str]) -> str:
            try:
                raise PermissionError("Handle 'run/call.0' is outside the store directory.")
            except PermissionError as exc:
                logging.getLogger('pydantic_ai_harness.tool_output_limits._store').warning(
                    'ToolOutputLimits could not spill a result: %s', exc, exc_info=exc
                )
            logging.warning('Root logger warning')
            warnings.warn('Library deprecation note', UserWarning, stacklevel=2)

            class _BrokenDestructor:
                def __del__(self) -> None:
                    raise RuntimeError('destructor failed')

            _BrokenDestructor()
            gc.collect()

            def boom() -> None:
                raise RuntimeError('background thread crashed')

            def quiet_exit() -> None:
                raise SystemExit(0)

            for name, target in (('worker-boom', boom), ('worker-exit', quiet_exit)):
                thread = threading.Thread(target=target, name=name)
                thread.start()
                thread.join()

            assert pydantic_ai.BANNER_ENABLED is False
            return 'Noisy.'

        return [Command(name='noise', description='Emit background logs, warnings, and hooks', handler=noise)]


async def test_background_logs_warnings_and_hooks_go_to_pax_log_not_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    inputs(monkeypatch, ['/noise', '/exit'])
    output = io.StringIO()
    before_warning = warnings.showwarning
    before_unraisable = sys.unraisablehook
    before_thread = threading.excepthook
    before_last_resort = logging.lastResort
    before_banner = pydantic_ai.BANNER_ENABLED

    with unconfigured_logging(), warnings.catch_warnings():
        warnings.simplefilter('always', UserWarning)
        await chat(
            Agent(TestModel()),
            deps=None,
            plugins=[_BackgroundNoise()],
            settings=Settings(model='test'),
            console=Console(file=output, width=1000),
            store=SettingsStore(tmp_path / 'config.db'),
        )
        assert capsys.readouterr().err == ''
        assert warnings.showwarning is before_warning
        assert sys.unraisablehook is before_unraisable
        assert threading.excepthook is before_thread
        assert logging.lastResort is before_last_resort
        assert pydantic_ai.BANNER_ENABLED is before_banner

    log = (tmp_path / 'pax.log').read_text(encoding='utf-8')
    assert 'WARNING pydantic_ai_harness.tool_output_limits._store: ToolOutputLimits could not spill a result:' in log
    assert "PermissionError: Handle 'run/call.0' is outside the store directory." in log
    assert 'WARNING root: Root logger warning' in log
    assert 'WARNING py.warnings:' in log
    assert 'Library deprecation note' in log
    assert 'ERROR pydantic_ai_pax.unraisable:' in log
    assert 'RuntimeError: destructor failed' in log
    assert 'ERROR pydantic_ai_pax.thread: Exception in thread worker-boom' in log
    assert 'RuntimeError: background thread crashed' in log
    assert 'worker-exit' not in log
    assert output.getvalue().endswith(f'Background warnings or errors were logged. See {tmp_path / "pax.log"}.\n')
    assert not (tmp_path / 'telemetry.log').exists()
    assert not (tmp_path / 'asyncio.log').exists()


def test_non_propagating_logger_with_no_handlers_goes_to_pax_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A logger with `propagate=False` and no handlers (such as OTel's `.propagate.false`) hits `lastResort`.

    Local logging with no provider request, so not a VCR test.
    """
    isolated = logging.getLogger('pax_test.isolated_no_propagate')
    before = (isolated.propagate, list(isolated.handlers))
    isolated.propagate = False
    isolated.handlers = []
    log = tmp_path / 'pax.log'
    try:
        with unconfigured_logging(), runtime_log(log, console=Console(file=io.StringIO())):
            isolated.warning('Queue is full')
            assert capsys.readouterr().err == ''
    finally:
        isolated.propagate, isolated.handlers = before

    assert 'WARNING pax_test.isolated_no_propagate: Queue is full' in log.read_text(encoding='utf-8')


@dataclass
class _UnraisableArgs:
    exc_type: type[BaseException]
    exc_value: BaseException | None
    exc_traceback: TracebackType | None
    err_msg: str | None
    object: object


def test_runtime_log_respects_disabled_last_resort_explicit_warning_file_and_nesting_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover edge paths: `lastResort=None`, explicit warning `file`, `None` hook metadata, and reversed nesting.

    Local logging with no provider request, so not a VCR test.
    """
    explicit_file = io.StringIO()
    forwarded: list[tuple[Warning | str, type[Warning], str, int, object, str | None]] = []

    def previous_showwarning(
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: object = None,
        line: str | None = None,
    ) -> None:
        forwarded.append((message, category, filename, lineno, file, line))

    pax_log = tmp_path / 'pax.log'
    tel_log = tmp_path / 'telemetry.log'
    monkeypatch.setattr(logging, 'lastResort', None)
    monkeypatch.setattr(warnings, 'showwarning', previous_showwarning)
    with (
        unconfigured_logging(),
        runtime_log(pax_log, console=Console(file=io.StringIO())),
        telemetry_log(tel_log, console=Console(file=io.StringIO())),
    ):
        assert logging.lastResort is None
        logging.getLogger('logfire').warning('goes to telemetry even when nested inside runtime_log')
        warnings.showwarning('explicit target', UserWarning, 'sample.py', 1, file=explicit_file)
        sys.unraisablehook(_UnraisableArgs(RuntimeError, RuntimeError('no obj'), None, None, None))
        sys.unraisablehook(_UnraisableArgs(RuntimeError, RuntimeError('with obj'), None, None, 'the object'))
        threading.excepthook(threading.ExceptHookArgs((RuntimeError, RuntimeError('no thread'), None, None)))

    assert forwarded == [('explicit target', UserWarning, 'sample.py', 1, explicit_file, None)]
    assert 'goes to telemetry' in tel_log.read_text(encoding='utf-8')
    pax_text = pax_log.read_text(encoding='utf-8')
    assert 'goes to telemetry' not in pax_text
    assert 'ERROR pydantic_ai_pax.unraisable: Exception ignored in' in pax_text
    assert 'RuntimeError: no obj' in pax_text
    assert "ERROR pydantic_ai_pax.unraisable: Exception ignored in: 'the object'" in pax_text
    assert 'RuntimeError: with obj' in pax_text
    assert 'ERROR pydantic_ai_pax.thread: Exception in thread <unknown>' in pax_text
    assert 'RuntimeError: no thread' in pax_text


def test_runtime_log_detaches_and_restores_fastmcp_stderr_handlers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`runtime_log` detaches FastMCP's stderr handlers while active and restores them on exit, even when nested.

    Local logging with no provider request, so not a VCR test.
    """
    monkeypatch.delenv('FASTMCP_LOG_LEVEL', raising=False)
    monkeypatch.setitem(sys.modules, 'fastmcp', sys.modules[__name__])
    fastmcp_logger = logging.getLogger('fastmcp')
    before = (list(fastmcp_logger.handlers), fastmcp_logger.propagate)
    rich_stderr = RichHandler(console=Console(stderr=True))
    plain_stderr = logging.StreamHandler(sys.stderr)
    log = tmp_path / 'pax.log'
    try:
        fastmcp_logger.handlers = [rich_stderr, plain_stderr]
        fastmcp_logger.propagate = False
        # Outside `runtime_log`, `detach_fastmcp_logger` leaves FastMCP's handlers alone.
        detach_fastmcp_logger()
        assert fastmcp_logger.handlers == [rich_stderr, plain_stderr]
        assert fastmcp_logger.propagate is False

        with (
            unconfigured_logging(),
            runtime_log(log, console=Console(file=io.StringIO())),
        ):
            assert fastmcp_logger.handlers == []
            assert fastmcp_logger.propagate is True
            with runtime_log(tmp_path / 'inner.log', console=Console(file=io.StringIO())):
                detach_fastmcp_logger()
                assert fastmcp_logger.handlers == []
                # Nested `runtime_log` reuses the outer handler rather than mutually suppressing records.
                logging.getLogger('fastmcp.client').warning('FastMCP warning inside nested')
                assert capsys.readouterr().err == ''
            # Exiting the nested `runtime_log` keeps handlers detached until the outermost session ends.
            assert fastmcp_logger.handlers == []
            logging.getLogger('fastmcp.client').warning('FastMCP warning while active')
            assert capsys.readouterr().err == ''

        assert fastmcp_logger.handlers == [rich_stderr, plain_stderr]
        assert fastmcp_logger.propagate is False
    finally:
        fastmcp_logger.handlers, fastmcp_logger.propagate = before

    pax_text = log.read_text(encoding='utf-8')
    assert 'WARNING fastmcp.client: FastMCP warning inside nested' in pax_text
    assert 'WARNING fastmcp.client: FastMCP warning while active' in pax_text
    assert not (tmp_path / 'inner.log').exists()


def test_runtime_log_respects_fastmcp_env_absent_module_and_custom_handlers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`runtime_log` leaves FastMCP alone when `FASTMCP_LOG_LEVEL` is set, when absent, or with custom handlers.

    Local logging with no provider request, so not a VCR test.
    """
    fastmcp_logger = logging.getLogger('fastmcp')
    before = (list(fastmcp_logger.handlers), fastmcp_logger.propagate)
    custom_stream = io.StringIO()
    custom_handlers: list[logging.Handler] = [
        RichHandler(console=Console(file=custom_stream)),
        logging.StreamHandler(custom_stream),
        logging.NullHandler(),
    ]
    try:
        # 1. `fastmcp` absent on entry, then appears mid-session and `detach_fastmcp_logger()` is called.
        monkeypatch.delenv('FASTMCP_LOG_LEVEL', raising=False)
        monkeypatch.delitem(sys.modules, 'fastmcp', raising=False)
        stderr_handler = RichHandler(console=Console(stderr=True))
        fastmcp_logger.handlers = []
        fastmcp_logger.propagate = False
        with unconfigured_logging(), runtime_log(tmp_path / 'lazy.log', console=Console(file=io.StringIO())):
            monkeypatch.setitem(sys.modules, 'fastmcp', sys.modules[__name__])
            fastmcp_logger.handlers = [stderr_handler]
            detach_fastmcp_logger()
            assert fastmcp_logger.handlers == []
            assert fastmcp_logger.propagate is True
        assert fastmcp_logger.handlers == [stderr_handler]
        assert fastmcp_logger.propagate is False

        # 2. Custom non-stderr handlers are never detached.
        for custom in custom_handlers:
            fastmcp_logger.handlers = [custom]
            fastmcp_logger.propagate = False
            with unconfigured_logging(), runtime_log(tmp_path / 'custom.log', console=Console(file=io.StringIO())):
                assert fastmcp_logger.handlers == [custom]
                assert fastmcp_logger.propagate is False

        # 3. `FASTMCP_LOG_LEVEL` opts out of detaching stderr handlers.
        monkeypatch.setenv('FASTMCP_LOG_LEVEL', 'DEBUG')
        fastmcp_logger.handlers = [stderr_handler]
        fastmcp_logger.propagate = False
        with unconfigured_logging(), runtime_log(tmp_path / 'env.log', console=Console(file=io.StringIO())):
            assert fastmcp_logger.handlers == [stderr_handler]
            assert fastmcp_logger.propagate is False
    finally:
        fastmcp_logger.handlers, fastmcp_logger.propagate = before


def test_runtime_log_fastmcp_guard_survives_module_reload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reloading `ui.telemetry_log` (as `/reload` does) keeps the active FastMCP guard intact across lazy import and exit.

    Local logging with no provider request, so not a VCR test.
    """
    monkeypatch.delenv('FASTMCP_LOG_LEVEL', raising=False)
    fastmcp_logger = logging.getLogger('fastmcp')
    before = (list(fastmcp_logger.handlers), fastmcp_logger.propagate, list(fastmcp_logger.filters))
    unrelated_filter = logging.Filter()
    stderr_handler = RichHandler(console=Console(stderr=True))
    try:
        fastmcp_logger.filters = [unrelated_filter]

        # 1. Lazy FastMCP import after `/reload` while `runtime_log` is still open.
        monkeypatch.delitem(sys.modules, 'fastmcp', raising=False)
        fastmcp_logger.handlers = []
        fastmcp_logger.propagate = False
        with unconfigured_logging(), runtime_log(tmp_path / 'reload-lazy.log', console=Console(file=io.StringIO())):
            importlib.reload(telemetry_log_module)
            monkeypatch.setitem(sys.modules, 'fastmcp', sys.modules[__name__])
            fastmcp_logger.handlers = [stderr_handler]
            telemetry_log_module.detach_fastmcp_logger()
            assert fastmcp_logger.handlers == []
            assert fastmcp_logger.propagate is True
        assert fastmcp_logger.handlers == [stderr_handler]
        assert fastmcp_logger.propagate is False
        assert fastmcp_logger.filters == [unrelated_filter]

        # 2. Handlers detached before `/reload` are still restored on exit, and a later session still detaches.
        with (
            unconfigured_logging(),
            telemetry_log_module.runtime_log(tmp_path / 'reload-active.log', console=Console(file=io.StringIO())),
        ):
            assert fastmcp_logger.handlers == []
            assert fastmcp_logger.propagate is True
            importlib.reload(telemetry_log_module)
        assert fastmcp_logger.handlers == [stderr_handler]
        assert fastmcp_logger.propagate is False
        assert fastmcp_logger.filters == [unrelated_filter]

        with (
            unconfigured_logging(),
            telemetry_log_module.runtime_log(tmp_path / 'after-reload.log', console=Console(file=io.StringIO())),
        ):
            assert fastmcp_logger.handlers == []
            assert fastmcp_logger.propagate is True
        assert fastmcp_logger.handlers == [stderr_handler]
        assert fastmcp_logger.propagate is False
        assert fastmcp_logger.filters == [unrelated_filter]
    finally:
        fastmcp_logger.handlers, fastmcp_logger.propagate, fastmcp_logger.filters = before


def test_telemetry_asyncio_and_runtime_logs_survive_module_reload(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reloading `ui.telemetry_log` while `telemetry_log`, `asyncio` `unhandled_log`, and `runtime_log` are active keeps routing intact.

    Local logging with no provider request, so not a VCR test.
    """
    tel_log = tmp_path / 'telemetry.log'
    asyncio_log = tmp_path / 'asyncio.log'
    pax_log = tmp_path / 'pax.log'
    inner_log = tmp_path / 'inner.log'
    isolated = logging.getLogger('pax_test.isolated_after_reload')
    before_isolated = (isolated.propagate, list(isolated.handlers))
    isolated.propagate = False
    isolated.handlers = []
    try:
        with (
            unconfigured_logging(),
            telemetry_log(tel_log, console=Console(file=io.StringIO())),
            unhandled_log(asyncio_log, ('asyncio',), notice='Loop problems', console=Console(file=io.StringIO())),
            runtime_log(pax_log, console=Console(file=io.StringIO())),
        ):
            importlib.reload(telemetry_log_module)
            logging.getLogger('logfire').warning('logfire after reload')
            logging.getLogger('asyncio').warning('asyncio after reload')
            logging.getLogger('other.library').warning('generic after reload')
            isolated.warning('isolated after reload')
            with telemetry_log_module.runtime_log(inner_log, console=Console(file=io.StringIO())):
                logging.getLogger('other.library').warning('nested after reload')
            assert capsys.readouterr().err == ''
    finally:
        isolated.propagate, isolated.handlers = before_isolated

    tel_text = tel_log.read_text(encoding='utf-8')
    asyncio_text = asyncio_log.read_text(encoding='utf-8')
    pax_text = pax_log.read_text(encoding='utf-8')
    assert 'WARNING logfire: logfire after reload' in tel_text
    assert 'WARNING asyncio: asyncio after reload' in asyncio_text
    assert 'WARNING other.library: generic after reload' in pax_text
    assert 'WARNING pax_test.isolated_after_reload: isolated after reload' in pax_text
    assert 'WARNING other.library: nested after reload' in pax_text
    assert 'logfire after reload' not in pax_text
    assert 'asyncio after reload' not in pax_text
    assert not inner_log.exists()
