"""Telemetry SDK warnings and event loop errors go to files instead of over the interactive editor."""

import asyncio
import io
import logging
import os
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path

import pytest
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.models.test import TestModel
from pydantic_ai_pax import chat
from pydantic_ai_pax.__main__ import quiet_telemetry_logs
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.ui.telemetry_log import unhandled_log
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


@contextmanager
def unconfigured_logging() -> Generator[None]:
    """Logging as the CLI leaves it, with no handler, inside the test body.

    pytest's own root handlers would hide `logging.lastResort`, and it adds them again for the call phase, so a
    fixture cannot remove them; restoring the same list before the call phase ends lets pytest remove its own.
    """
    root = logging.getLogger()
    handlers = root.handlers
    root.handlers = []
    try:
        yield
    finally:
        root.handlers = handlers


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
    assert 'Logfire or OpenTelemetry' not in text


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
