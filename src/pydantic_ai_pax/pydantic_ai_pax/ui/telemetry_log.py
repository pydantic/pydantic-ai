"""Keep telemetry SDK and event loop log records, and on a terminal all of standard error, off the display.

Logfire and OpenTelemetry report export problems, such as a request to Logfire timing out, through `logging`, as
`asyncio` reports its warnings and errors, such as a loop callback's. With no handler configured, Python's
last-resort handler writes them to stderr, over the editor. While the interactive session runs they go to small
rotating files instead, and on a POSIX terminal so does everything else written to standard error.
"""

import logging
import os
from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from io import TextIOWrapper
from logging.handlers import RotatingFileHandler
from pathlib import Path

from rich.console import Console

from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.stderr_relay import capture_stderr

_MAX_BYTES = 1_000_000


class _StandardError(logging.LogRecord):
    """Text written to standard error during the session, which the log file writes as it came."""


class _LogFile(RotatingFileHandler):
    """A rotating log file that remembers what it wrote and never reports its own failures.

    It writes standard error's text too (`append`), so the same lock and size limit govern every rotation.
    """

    wrote = False
    """Whether it wrote a log record."""
    appended = False
    """Whether it wrote standard error's text."""
    terminator = ''  # `format` ends a record's line itself, so standard error's text is written as it came.
    _failed = False

    def append(self, text: str) -> None:
        """Write standard error's `text`, rotating first when it would reach the size limit, as a record does."""
        record = _StandardError(__name__, logging.WARNING, __file__, 0, text, None, None)
        self.acquire()
        try:
            self.emit(record)
        finally:
            self.release()

    def format(self, record: logging.LogRecord) -> str:
        return record.getMessage() if isinstance(record, _StandardError) else f'{super().format(record)}\n'

    def emit(self, record: logging.LogRecord) -> None:
        self._failed = False
        super().emit(record)
        if isinstance(record, _StandardError):
            self.appended = self.appended or not self._failed
        else:
            self.wrote = self.wrote or not self._failed

    def _open(self) -> TextIOWrapper:
        # Exporter errors can quote endpoint details, so the file (and each rotation's new one) is owner-only.
        os.close(os.open(self.baseFilename, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600))
        os.chmod(self.baseFilename, 0o600)
        return super()._open()

    def handleError(self, record: logging.LogRecord) -> None:
        # The default prints a traceback to stderr, over the editor; losing the record is the lesser harm.
        self._failed = True


def _writes(logger: logging.Logger) -> bool:
    """Whether the logger has a handler that writes records out.

    A `NullHandler`, such as the one the `pax` entry point adds for the whole process, only discards them.
    """
    return any(not isinstance(handler, logging.NullHandler) for handler in logger.handlers)


def _shown(logger: logging.Logger | None) -> bool:
    """Whether the logger, or an ancestor its records propagate to, writes records out."""
    while logger is not None:
        if _writes(logger):
            return True
        logger = logger.parent if logger.propagate else None
    return False


def _unhandled_below(record: logging.LogRecord) -> bool:
    """Whether no logger between the record's own and the top-level one it propagated to writes it out."""
    parts = record.name.split('.')
    loggers = logging.root.manager.loggerDict
    return not any(
        isinstance(logger := loggers.get('.'.join(parts[:depth])), logging.Logger) and _writes(logger)
        for depth in range(2, len(parts) + 1)
    )


@contextmanager
def telemetry_log(path: Path, *, console: Console) -> Generator[None]:
    """Send warnings and errors from the Logfire and OpenTelemetry loggers to `path`, and name it on exit if written.

    When `console` is the terminal, everything written to standard error goes to `path` too (`capture_stderr`),
    including what a handler the embedding application configured writes there.
    """
    with _log_file(
        path,
        ('logfire', 'opentelemetry'),
        notice='Logfire or OpenTelemetry reported problems, such as failed exports',
        console=console,
        stderr=True,
    ):
        yield


@contextmanager
def unhandled_log(path: Path, names: tuple[str, ...], *, notice: str, console: Console) -> Generator[None]:
    """Send warnings and errors from the `names` loggers to `path`, and print `notice` naming it on exit if written.

    A logger that already reaches a handler, one the embedding application configured on it, an ancestor, or a
    descendant, is left alone: only records no handler would write out are redirected, whether they would fall
    through to `logging.lastResort` or be discarded by a `NullHandler`.
    """
    with _log_file(path, names, notice=notice, console=console, stderr=False):
        yield


@contextmanager
def _log_file(path: Path, names: tuple[str, ...], *, notice: str, console: Console, stderr: bool) -> Generator[None]:
    # `delay` opens the file on the first record, so a session without problems creates nothing.
    handler = _LogFile(path, maxBytes=_MAX_BYTES, backupCount=1, encoding='utf-8', errors='surrogateescape', delay=True)
    handler.setLevel(logging.WARNING)
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(name)s: %(message)s'))
    handler.addFilter(_unhandled_below)
    # `lastResort` only fires when no handler at all is on a record's path, so a handler on these loggers is enough;
    # records still propagate, so a handler the application adds to the root later sees them too.
    loggers = [logger for name in names if not _shown(logger := logging.getLogger(name))]
    for logger in loggers:
        logger.addHandler(handler)
    try:
        with capture_stderr(handler.append) if stderr and console.is_terminal else nullcontext():
            yield
    finally:
        for logger in loggers:
            logger.removeHandler(handler)
        handler.close()
        if handler.appended:
            console.print(
                f'Warnings and errors from this session are in {path}.', style=theme.color(theme.MUTED), markup=False
            )
        elif handler.wrote:
            console.print(f'{notice}. See {path}.', style=theme.color(theme.MUTED), markup=False)
