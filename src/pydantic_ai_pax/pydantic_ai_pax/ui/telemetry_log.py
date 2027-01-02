"""Keep background log records, warnings, and unraisable tracebacks out of the interactive terminal.

Logfire and OpenTelemetry report export problems, such as a request to Logfire timing out, through `logging`,
`asyncio` reports its warnings and errors, such as a loop callback's, and other libraries or plugins can emit
unhandled logs, Python warnings, thread tracebacks, or unraisable destructor errors. With no handler configured,
Python writes them to stderr, over the editor. While the interactive session runs they go to small rotating files
instead.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import warnings
from collections.abc import Generator
from contextlib import contextmanager
from io import TextIOWrapper
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Protocol, TextIO, runtime_checkable

from rich.console import Console

import pydantic_ai
from pydantic_ai_pax.ui.rendering import theme

_MAX_BYTES = 1_000_000


@runtime_checkable
class _PaxLogFile(Protocol):
    _pax_log_file: bool


class _LogFile(RotatingFileHandler):
    """A rotating log file that remembers whether it wrote anything and never reports its own failures."""

    _pax_log_file = True
    wrote = False
    _failed = False

    def emit(self, record: logging.LogRecord) -> None:
        self._failed = False
        super().emit(record)
        self.wrote = self.wrote or not self._failed

    def _open(self) -> TextIOWrapper:
        Path(self.baseFilename).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Exporter errors can quote endpoint details, so the file (and each rotation's new one) is owner-only.
        os.close(os.open(self.baseFilename, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600))
        os.chmod(self.baseFilename, 0o600)
        return super()._open()

    def handleError(self, record: logging.LogRecord) -> None:
        # The default prints a traceback to stderr, over the editor; losing the record is the lesser harm.
        self._failed = True

    def filter(self, record: logging.LogRecord) -> bool:
        """Whether no other handler on the record's propagation path writes it out.

        A more specific `_LogFile` (such as `telemetry.log` on `logfire`) suppresses a broader one (such as `pax.log`
        on the root logger), while a broader `_LogFile` never suppresses a more specific one.
        """
        seen_self = False
        for logger in _propagation_chain(record.name):
            if _writes(logger, self, include_log_files=not seen_self):
                return False
            if self in logger.handlers:
                seen_self = True
        return True


def _propagation_chain(name: str) -> list[logging.Logger]:
    """Loggers a record for `name` visits, from most specific up to root, stopping at `propagate=False`."""
    loggers = logging.root.manager.loggerDict
    parts = name.split('.')
    chain: list[logging.Logger] = []
    for depth in range(len(parts), 0, -1):
        logger = loggers.get('.'.join(parts[:depth]))
        if isinstance(logger, logging.Logger):
            chain.append(logger)
            if not logger.propagate:
                return chain
    chain.append(logging.root)
    return chain


def _writes(
    logger: logging.Logger,
    ignoring: logging.Handler | None = None,
    *,
    include_log_files: bool = True,
) -> bool:
    """Whether the logger has a handler, other than `ignoring`, that writes records out.

    A `NullHandler`, such as the one the `pax` entry point adds for the whole process, only discards them.
    """
    return any(
        handler is not ignoring
        and not isinstance(handler, logging.NullHandler)
        and (include_log_files or not isinstance(handler, _PaxLogFile))
        for handler in logger.handlers
    )


def _shown(logger: logging.Logger | None) -> bool:
    """Whether `logger` already has a writing handler, or an ancestor it propagates to has an application handler."""
    include_log_files = True
    while logger is not None:
        if _writes(logger, include_log_files=include_log_files):
            return True
        include_log_files = False
        logger = logger.parent if logger.propagate else None
    return False


@contextmanager
def telemetry_log(path: Path, *, console: Console) -> Generator[None]:
    """Send warnings and errors from the Logfire and OpenTelemetry loggers to `path`, and name it on exit if written."""
    with unhandled_log(
        path,
        ('logfire', 'opentelemetry'),
        notice='Logfire or OpenTelemetry reported problems, such as failed exports',
        console=console,
    ):
        yield


@contextmanager
def unhandled_log(
    path: Path,
    names: tuple[str, ...],
    *,
    notice: str,
    console: Console,
    catch_last_resort: bool = False,
) -> Generator[None]:
    """Send warnings and errors from the `names` loggers to `path`, and print `notice` naming it on exit if written.

    A logger that already reaches an application handler, configured on it, an ancestor, or a descendant, is left
    alone: only records no application handler would write out are redirected, whether they would fall through to
    `logging.lastResort` or be discarded by a `NullHandler`. With `catch_last_resort`, `logging.lastResort` itself
    is also redirected while active so non-propagating loggers with no handlers stay off stderr.
    """
    # `delay` opens the file on the first record, so a session without problems creates nothing.
    handler = _LogFile(path, maxBytes=_MAX_BYTES, backupCount=1, encoding='utf-8', delay=True)
    handler.setLevel(logging.WARNING)
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(name)s: %(message)s'))
    # `lastResort` only fires when no handler at all is on a record's path, so a handler on these loggers is enough;
    # records still propagate, so a handler the application adds to the root later sees them too.
    loggers = [logger for name in names if not _shown(logger := logging.getLogger(name))]
    for logger in loggers:
        logger.addHandler(handler)
    previous_last_resort = logging.lastResort
    replace_last_resort = (
        catch_last_resort and previous_last_resort is not None and not isinstance(previous_last_resort, _PaxLogFile)
    )
    if replace_last_resort:
        logging.lastResort = handler
    try:
        yield
    finally:
        if replace_last_resort:
            logging.lastResort = previous_last_resort
        for logger in loggers:
            logger.removeHandler(handler)
        handler.close()
        if handler.wrote:
            console.print(
                f'{notice}. See {path}.',
                style=theme.color(theme.MUTED),
                markup=False,
            )


@contextmanager
def _runtime_hooks() -> Generator[None]:
    """Route warnings, unraisable errors, and uncaught thread tracebacks through `logging` and suppress core's banner."""
    previous_warning = warnings.showwarning
    previous_unraisable = sys.unraisablehook
    previous_thread = threading.excepthook
    previous_banner = pydantic_ai.BANNER_ENABLED

    # Save/restore directly rather than `logging.captureWarnings(True/False)`, which would disable an embedding app's
    # existing capture on exit.
    def show_warning(
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: TextIO | None = None,
        line: str | None = None,
    ) -> None:
        if file is not None:
            previous_warning(message, category, filename, lineno, file, line)
            return
        formatted = warnings.formatwarning(message, category, filename, lineno, line).rstrip()
        logging.getLogger('py.warnings').warning('%s', formatted)

    def log_unraisable(unraisable: sys.UnraisableHookArgs) -> None:
        message = unraisable.err_msg or 'Exception ignored in'
        if unraisable.object is not None:
            logging.getLogger('pydantic_ai_pax.unraisable').error(
                '%s: %r', message, unraisable.object, exc_info=unraisable.exc_value
            )
        else:
            logging.getLogger('pydantic_ai_pax.unraisable').error('%s', message, exc_info=unraisable.exc_value)

    def log_thread_exception(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is SystemExit:
            return
        name = args.thread.name if args.thread is not None else '<unknown>'
        logging.getLogger('pydantic_ai_pax.thread').error('Exception in thread %s', name, exc_info=args.exc_value)

    warnings.showwarning = show_warning
    sys.unraisablehook = log_unraisable
    threading.excepthook = log_thread_exception
    pydantic_ai.BANNER_ENABLED = False
    try:
        yield
    finally:
        pydantic_ai.BANNER_ENABLED = previous_banner
        warnings.showwarning = previous_warning
        sys.unraisablehook = previous_unraisable
        threading.excepthook = previous_thread


@runtime_checkable
class _FastMCPDetacher(Protocol):
    def detach_fastmcp(self) -> None: ...


def _is_stderr_handler(handler: logging.Handler) -> bool:
    """Whether `handler` writes to stderr (such as FastMCP's default `RichHandler` or `StreamHandler`)."""
    # Imported lazily here (only reached once `fastmcp` is loaded) so `rich.logging` stays off `app.py`'s startup path.
    from rich.logging import RichHandler

    if isinstance(handler, RichHandler):
        return handler.console.stderr
    # `logging.StreamHandler` is generic, so narrowing first makes `handler.stream` `Unknown` under strict Pyright.
    stream: object = getattr(handler, 'stream', None)
    return isinstance(handler, logging.StreamHandler) and stream in (sys.stderr, sys.__stderr__)


class _FastMCPGuard(logging.Filter):
    """Detaches FastMCP's stderr handlers while `runtime_log` is active, kept on the logger to survive `/reload`."""

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._closed = False
        self._saved: tuple[list[logging.Handler], bool] | None = None

    def detach_fastmcp(self) -> None:
        with self._lock:
            if (
                self._closed
                or self._saved is not None
                or 'FASTMCP_LOG_LEVEL' in os.environ
                or 'fastmcp' not in sys.modules
            ):
                return
            logger = logging.getLogger('fastmcp')
            if not logger.handlers or not all(_is_stderr_handler(handler) for handler in logger.handlers):
                return
            self._saved = (list(logger.handlers), logger.propagate)
            logger.handlers.clear()
            logger.propagate = True

    def restore(self) -> None:
        with self._lock:
            self._closed = True
            if self._saved is None:
                return
            handlers, propagate = self._saved
            self._saved = None
            logger = logging.getLogger('fastmcp')
            logger.handlers[:0] = handlers
            logger.propagate = propagate


def detach_fastmcp_logger() -> None:
    """Detach `fastmcp`'s stderr handlers while an interactive `runtime_log` session is active.

    `pydantic_ai_pax.mcp.client` is imported lazily, so FastMCP may install its handlers after `runtime_log`
    has already entered (including after `/reload`). Calling this on import attaches them to the active session
    guard stored on the `fastmcp` logger so they stay off the editor until `runtime_log` exits.
    """
    for existing in list(logging.getLogger('fastmcp').filters):
        if isinstance(existing, _FastMCPDetacher):
            existing.detach_fastmcp()
            return


@contextmanager
def _fastmcp_log() -> Generator[None]:
    """Detach FastMCP's stderr handlers for the duration of `runtime_log` and restore them on exit."""
    logger = logging.getLogger('fastmcp')
    guard = _FastMCPGuard()
    logger.addFilter(guard)
    detach_fastmcp_logger()
    try:
        yield
    finally:
        logger.removeFilter(guard)
        guard.restore()


@contextmanager
def runtime_log(path: Path, *, console: Console) -> Generator[None]:
    """Keep remaining unhandled logs, warnings, unraisable errors, and thread tracebacks off the terminal."""
    with (
        unhandled_log(
            path,
            ('',),
            notice='Background warnings or errors were logged',
            console=console,
            catch_last_resort=True,
        ),
        _runtime_hooks(),
        _fastmcp_log(),
    ):
        yield
