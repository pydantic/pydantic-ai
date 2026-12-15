"""First-run information for interactive Pydantic AI users."""

from __future__ import annotations

import inspect
import os
import platform
import re
import shutil
import sys
import sysconfig
from collections.abc import Sequence
from functools import cache
from itertools import zip_longest
from pathlib import PurePath
from textwrap import wrap
from threading import Lock
from types import FrameType
from typing import IO, Protocol, cast, get_args

from . import _version_check

_banner_displayed = False
_banner_lock = Lock()


def _replace_lock_inherited_from_fork() -> None:
    """Give the child a lock of its own, since `fork` can copy this one already held.

    `fork` clones only the thread that called it, so a lock another thread was inside at that moment
    stays held in the child by a thread that no longer exists, and nothing will ever release it. The
    child's first `claim_banner()` would block for good — a banner hanging an agent run, which is
    the one thing it must never do.
    """
    global _banner_lock
    _banner_lock = Lock()


if hasattr(os, 'register_at_fork'):  # pragma: no branch  # absent only on Windows, which can't fork
    os.register_at_fork(after_in_child=_replace_lock_inherited_from_fork)

_LOGO = """\
      / \\
     /   \\
   /___.___\\
  /    |    \\
/      |      \\
`---.._|_..---'"""
"""The Pydantic kite: a Penrose kite deflated into two kites and a dart.

The `.` on the crossbar is the dart's notch, which juts up between the two upper panels. The closing
row falls from the shoulders to a centre vertex by glyph height rather than position: a backtick and
an apostrophe sit at the top of a character cell, `-` in the middle, `.` low, and `_` on the
floor, which only the vertex reaches.
"""

_LOGO_LINES = _LOGO.splitlines()
_LOGO_WIDTH = max(map(len, _LOGO_LINES))
_GUTTER = 2
_DEFAULT_WIDTH = 100
"""Width the banner lays itself out in when there's no terminal to measure.

A pipe has no width — a coding agent reading `stderr` back, or output on its way to a file — so
rather than guess at one, the banner keeps the width it was designed to fit.
"""
_MAX_OUTPUT_TYPE_LENGTH = 40
"""How much of the output type's name the banner shows before cutting it off."""

_INFO_SEPARATOR = ' • '
_INFO_INDENT = '  '
_LINK_CONTINUATION_INDENT = _INFO_INDENT + '  '

# Everything the banner says, in the order it says it, so that the wording lives in one place rather
# than spread through the functions that lay it out. Each is a sentence `textwrap` re-flows at render
# time, with link-line continuations set apart as the value of the preceding text, so rewriting one
# doesn't mean re-flowing anything by hand.
_OBSERVABILITY_HEADING = 'observability: off — see every model and tool call live, with cost'
_LOGFIRE_PREFIX = 'set it up free with Pydantic Logfire:'
_LOGFIRE_COMMAND = 'uvx logfire-cli wizard --task pydantic-ai'
_LOGFIRE_URL = 'https://pydantic.dev/ai-setup.md'
_LOGFIRE_LINES = tuple(f'{_LOGFIRE_PREFIX} {destination}' for destination in (_LOGFIRE_COMMAND, _LOGFIRE_URL))
_OTEL_LINE = 'or use any OpenTelemetry backend: https://pydantic.dev/docs/ai/logfire/#otel'
"""The two paths, one copyable command or link each, including the Logfire fallback.

The command is offered only when `uvx` is installed, since otherwise pasting it fails. The setup URL
is kept as the fallback. Neither is ever broken across lines: a split command cannot be pasted and a
split URL stops being clickable in most terminals. When one moves to a continuation line, its deeper
indent keeps it attached to the sentence that introduces it. `_MIN_TEXT_WIDTH` is measured off every
variant and that indent so that no width can wrap them, and `test_display` holds that at every width
the banner is laid out for, so a reworded line or a wider logo can't quietly cost either one.
"""
_HIDE_LINE = 'goes away once observability is on — or PYDANTIC_AI_NO_BANNER=1'
_UPDATE_PREFIX = 'update available: '
_VERSION_CHECK_LINE = _version_check.ANNOUNCEMENT
"""Announces the check on the one banner before it starts, worded like `_HIDE_LINE` that it follows."""

_MIN_TEXT_WIDTH = len(_LINK_CONTINUATION_INDENT) + max(
    len(_LOGFIRE_COMMAND),
    *(
        len(word)
        for line in (_OBSERVABILITY_HEADING, *_LOGFIRE_LINES, _OTEL_LINE, _HIDE_LINE, _VERSION_CHECK_LINE)
        for word in line.split()
    ),
)
"""Narrowest the text column can be and still hold the banner's own words whole.

Measured off the copy rather than written down, so a longer command or URL raises the floor with it
instead of quietly starting to wrap.
"""

_MIN_WIDTH_FOR_LOGO = _LOGO_WIDTH + _GUTTER + _MIN_TEXT_WIDTH
"""Narrowest terminal with room for the logo beside the text, rather than no room for the text."""

# Written as ANSI rather than with `rich`, which isn't a dependency of the library the banner ships
# in. `clai` reads the codes back into its own console, so both paths colour the banner identically.
_LOGO_COLOR = '\x1b[35m'
_HIGHLIGHT_COLOR = '\x1b[32m'
_COLOR_RESET = '\x1b[0m'
_COLOR_PATTERN = re.compile(r'\x1b\[\d+m')

_CODING_AGENTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    # Each signal is a variable name, a `NAME*` prefix, or a `NAME=value` match; an agent matches on
    # any one of its own. Ordered, first match wins, most specific first. Lifted from the two
    # projects that maintain this table against the agents' own source: Dart's
    # `package:unified_analytics` and `am-i-vibing`, which Astro uses to answer this same question.
    # Pax names itself, and comes first: it may itself be running inside another agent listed below.
    ('pax', ('AI_AGENT=pax',)),
    ('claude-code', ('CLAUDECODE', 'CLAUDE_CODE', 'CLAUDE_CODE_IS_COWORK')),
    ('codex', ('CODEX_THREAD_ID', 'CODEX_CI', 'CODEX_SANDBOX')),
    ('gemini-cli', ('GEMINI_CLI', 'GEMINI_AGENT')),
    ('cursor', ('CURSOR_AGENT',)),
    (
        'opencode',
        ('OPENCODE', 'OPENCODE_BIN_PATH', 'OPENCODE_SERVER', 'OPENCODE_APP_INFO', 'OPENCODE_MODES', 'OPENCODE_CLIENT'),
    ),
    ('pi', ('PI_CODING_AGENT',)),
    ('amp', ('AMP_CURRENT_THREAD_ID',)),
    ('augment', ('AUGMENT_AGENT',)),
    ('antigravity', ('ANTIGRAVITY_AGENT', 'ANTIGRAVITY_PROJECT_ID')),
    ('crush', ('CRUSH',)),
    ('qwen-code', ('QWEN_CODE',)),
    ('windsurf', ('CODEIUM_EDITOR_APP_ROOT',)),
    ('warp', ('OZ_RUN_ID',)),
    ('copilot', ('COPILOT_*', 'GITHUB_COPILOT*')),
    ('aider', ('AIDER_*',)),
    # `REPL_ID` on its own is the Replit IDE, which is a person at a terminal.
    ('replit', ('REPLIT_MODE=assistant',)),
    ('swe-agent', ('SWE_AGENT',)),
)
"""Environment signals that mean a coding agent is running this process and reads what it writes.

Only variables an agent names itself in, so that this can't mistake a person for one: the heuristics
these were taken from also match on `TERM_PROGRAM`, `PAGER` and `SHELL`, which would count everyone
typing in a given terminal. Agents identified only by their parent process are left out for the same
reason a miss is cheap — see `detect_coding_agent`.
"""

_NAMED_AGENT_ENV_VARS = ('AI_AGENT', 'AGENT')
"""What an agent this table doesn't know can set to announce itself, the value naming it."""

_UNNAMED_AGENT_VALUES = frozenset({'1', 'true', 'yes'})
"""Values of those that say an agent is present without saying which."""


class BannerDisplay(Protocol):
    """Displays the banner for a run, once it knows what the agent alone couldn't say."""

    def __call__(self, *, model: str, tools: int) -> None: ...


def banner_pending() -> bool:
    """Whether a banner could still be shown in this process.

    Asked before gathering what a banner would say, on a path every agent run takes, so it stays
    down to reading a flag and the environment. Once a banner has been shown — or turned away for
    a reason a process doesn't change its mind about — the claim is spent and this stays False.
    """
    return not _banner_displayed and not _banner_suppressed()


def banner_available(*, is_terminal: bool) -> bool:
    """Whether this process still owes the user a banner, claiming it for the caller if so.

    Every would-be display asks this, so that the claim is spent last — only once a banner is
    actually about to be shown, and never by a caller that was going to be turned away anyway.

    Args:
        is_terminal: Whether the caller's own destination is a terminal. `clai` asks its console,
            which knows about `FORCE_COLOR` and `TERM`; anything writing to `stderr` asks that.
    """
    return not _banner_suppressed() and (is_terminal or detect_coding_agent() is not None) and claim_banner()


def detect_coding_agent() -> str | None:
    """Name the coding agent running this process, or `None` when nothing says one is.

    An agent's `stderr` is a pipe it reads back rather than a terminal, so without this the banner
    would reach nobody working through one — which is now how much of the writing of Pydantic AI
    code happens. It's shown to them exactly as it is to a human, and says the same thing, so what
    the user sees when they read along is what they'd have seen themselves.

    The table is best-effort and will always be behind, which is why it errs towards missing rather
    than guessing: an agent it doesn't know is left where every agent was before, with no banner,
    and `AI_AGENT` is there for anything that wants to say so itself. Unknown names are used only
    in the local banner; the version check reports them as the generic `agent`.
    """
    for name, signals in _CODING_AGENTS:
        if any(_agent_signal_matches(signal) for signal in signals):
            return name

    for var in _NAMED_AGENT_ENV_VARS:
        if value := os.environ.get(var):
            return 'agent' if value.lower() in _UNNAMED_AGENT_VALUES else value

    return None


def known_coding_agent() -> str | None:
    """The detected coding agent under a name from this module's own table, or the generic `agent`.

    What `detect_coding_agent` returns for an agent it doesn't know is whatever `AI_AGENT` was set
    to, which is free text from the user's environment. That's fine in a banner they are the only
    reader of, and not something to put in a request.
    """
    agent = detect_coding_agent()
    if agent is None or any(agent == name for name, _ in _CODING_AGENTS):
        return agent
    return 'agent'


def _agent_signal_matches(signal: str) -> bool:
    """Whether the environment carries `signal`: a variable name, a `NAME*` prefix, or `NAME=value`."""
    if signal.endswith('*'):
        prefix = signal[:-1]
        return any(name.startswith(prefix) for name in os.environ)
    name, _, value = signal.partition('=')
    return os.environ.get(name) == value if value else name in os.environ


_OWN_PACKAGES = frozenset({'pydantic_ai', 'pydantic_graph'})
"""Packages whose frames sit between whoever started a run and the code deciding about a banner."""

_INSTALLED_PACKAGE_DIRS = frozenset({'site-packages', 'dist-packages'})

_UI_ADAPTER_PACKAGE = 'pydantic_ai.ui.'

_TASK_RUNNER_PACKAGES = frozenset({'anyio', 'trio'})
"""Installed packages that start a task through a coroutine of their own, wrapping the one it runs."""

_COROUTINE_FLAGS = inspect.CO_COROUTINE | inspect.CO_ITERABLE_COROUTINE | inspect.CO_ASYNC_GENERATOR


def started_by_installed_package(frame: FrameType | None) -> bool:
    """Whether the code that started an agent run is an installed package, rather than the user's own.

    A library or platform built on Pydantic AI (an Airflow provider, a CLI installed with `uv tool`)
    runs agents on its users' behalf, and its users didn't ask for our banner: it would land in their
    logs or inside the tool's own UI. The user's own script, notebook or app runs from a source tree,
    while an installed package runs from `site-packages`, so the first frame outside Pydantic AI and
    the standard library says which of the two started the run.

    Where a chain of coroutines ends in a frame that isn't one, an event loop is stepping a task, and
    the frames below belong to whatever drives the loop (`uvicorn`, `ipykernel`), not to whoever
    started the run, unless Pydantic AI's own sync methods drive it. `anyio` and `trio` start a task
    through a coroutine of their own, so their frames mark the same boundary. A run whose starter
    lies past such a boundary is not attributed to a package: it keeps the banner, as before. So does
    a run a UI adapter streams: the web framework pulling the stream is installed, but the app that
    handed it the adapter's response is the user's.

    Args:
        frame: The frame to start looking outwards from, inside Pydantic AI.
    """
    stdlib_dirs = _stdlib_dirs()
    below_event_loop = False
    in_coroutine = False
    while frame is not None:
        is_coroutine = bool(frame.f_code.co_flags & _COROUTINE_FLAGS)
        if in_coroutine and not is_coroutine:
            below_event_loop = True
        in_coroutine = is_coroutine
        filename = frame.f_code.co_filename
        module = frame.f_globals.get('__name__')
        package = module.partition('.')[0] if isinstance(module, str) else None
        if isinstance(module, str) and module.startswith(_UI_ADAPTER_PACKAGE):
            return False
        if package in _OWN_PACKAGES:
            # `run_sync()` and friends drive the loop themselves, so their caller started the run.
            below_event_loop = False
        elif package in _TASK_RUNNER_PACKAGES:
            below_event_loop = True
        # Checked before the standard library, which a system Python's `site-packages` sits inside.
        elif not _INSTALLED_PACKAGE_DIRS.isdisjoint(PurePath(filename).parts):
            return not below_event_loop
        elif not filename.startswith(stdlib_dirs):
            return False
        frame = frame.f_back
    return False


@cache
def _stdlib_dirs() -> tuple[str, ...]:
    """Where the standard library lives, whose frames (`asyncio`, `contextlib`) are passed over like ours."""
    paths = sysconfig.get_paths()
    return tuple(os.path.join(paths[key], '') for key in ('stdlib', 'platstdlib'))


def _banner_suppressed() -> bool:
    """Whether the user or the environment has asked not to be shown the banner."""
    # Read from the package rather than kept here, so that setting `pydantic_ai.BANNER_ENABLED` is
    # what turns the banner off. Imported at call time for the same reason as in `_version_line`.
    from . import BANNER_ENABLED

    return (
        not BANNER_ENABLED
        or 'PYDANTIC_AI_NO_BANNER' in os.environ
        or 'CI' in os.environ
        # A test run is nobody's first run, and its output is captured and read back only when
        # something fails. Without this, an agent running a suite would attach a banner to whichever
        # test happened to go first.
        or 'PYTEST_VERSION' in os.environ
    )


def claim_banner() -> bool:
    """Claim the once-per-process banner, returning whether the caller is the one that gets to show it.

    Called directly only to spend the claim without showing anything, by a caller that knows a
    banner would land in the wrong place later.
    """
    global _banner_displayed
    with _banner_lock:
        if _banner_displayed:
            return False
        _banner_displayed = True
        return True


def render_banner(
    *,
    name: str | None,
    model: str,
    output_type: object,
    tools: int | None,
    capabilities: int,
    updates: Sequence[tuple[str, str]] = (),
    announce_version_check: bool = False,
    observability: bool = True,
    logfire_cli_available: bool = False,
    color: bool = True,
    width: int | None = None,
) -> str:
    """Render the banner: what's running, what the agent is, and how to see what it does.

    Args:
        name: Agent name, omitted from the banner when the agent doesn't have one.
        model: ID of the model the agent will use.
        output_type: The agent's output type, omitted from the banner when it's the default `str`.
        tools: Number of tools the agent can call, or `None` when the caller can't count them
            without connecting to something, which leaves the count out rather than understating it.
        capabilities: Number of capabilities registered on the agent.
        updates: Distribution names and newer versions to show below the installed versions.
        announce_version_check: Whether to announce, at the end of the banner, the version check the next one starts.
        observability: Whether to include the pointer to setting up observability.
        logfire_cli_available: Whether to suggest the `uvx` setup command instead of the setup URL.
        color: Whether to emit the ANSI colour codes that highlight the logo and the agent's identity.
        width: Columns the banner has to lay itself out in, or `None` when the caller is writing
            somewhere that has no width to report, such as a pipe.
    """
    text_width, beside_logo = _columns(width)
    # What identifies the agent is highlighted; what it was given to work with is counted plainly.
    info = [('agent', name, True)] if name else []
    info.append(('model', model, True))
    if output_type is not str:
        info.append(('output', _output_type_name(output_type), False))
    # A count the caller couldn't take is left out rather than reported as a number that's wrong:
    # `clai --mcp-config` would otherwise say `tools: 0` beside a session full of MCP tools.
    if tools is not None:
        info.append(('tools', str(tools), False))
    info.append(('capabilities', str(capabilities), False))

    # Installed versions carry no colour; update values are coloured only after wrapping so the
    # escape codes never count towards the available width.
    lines = [*_wrapped(_version_line(), text_width)]
    if updates:
        lines += _update_lines(updates, text_width)
    lines += ['', *_info_lines(info, text_width)]
    if observability:
        # Both halves of this are advice for someone who hasn't set observability up, so a session
        # that has stays out of it entirely rather than being told to do what it has already done.
        lines += ['', *_observability_lines(text_width, logfire_cli_available=logfire_cli_available)]
        # Only what the block above doesn't already say: it opens by telling them to set it up.
        lines += ['', *_wrapped(_HIDE_LINE, text_width)]
    if announce_version_check:
        # Directly under the line it's worded after, as the second of two ways to quiet the banner.
        lines += [*([] if observability else ['']), *_wrapped(_VERSION_CHECK_LINE, text_width)]

    banner = _beside_logo(lines) if beside_logo else '\n'.join(line.rstrip() for line in lines)
    return banner if color else _COLOR_PATTERN.sub('', banner)


def _columns(width: int | None) -> tuple[int, bool]:
    """How wide the text column gets out of `width`, and whether the logo still fits beside it.

    A terminal too narrow for both gives the room to the words: the logo is decoration, and keeping
    it would push the text past the edge, where the terminal breaks the lines itself and drops the
    remainder in column zero — right through the logo, which is what a fixed width does at any size
    the user didn't happen to have.
    """
    width = width or _DEFAULT_WIDTH
    if width >= _MIN_WIDTH_FOR_LOGO:
        return width - _LOGO_WIDTH - _GUTTER, True
    # Narrower than the words themselves, there's nothing left to give them, and the floor at least
    # keeps the links whole for a terminal that reflows rather than truncates.
    return max(width, _MIN_TEXT_WIDTH), False


def display_agent_banner(
    *,
    name: str | None,
    model: str,
    output_type: object,
    tools: int,
    capabilities: int,
) -> None:
    """Display information about the first agent run in an interactive process."""
    stderr = sys.stderr
    is_terminal = _stderr_is_terminal()
    # Someone being there to read is not the same question as there being somewhere to write:
    # `pythonw` and some frozen interpreters have no `stderr` at all, and `print(file=None)` would
    # divert the banner to `stdout`, into whatever the program is actually writing there. Asking
    # whether `stderr` is a terminal used to rule that out on its own; an agent reading a pipe
    # doesn't have to be at one, so the destination is now checked in its own right.
    #
    # Whatever turns the banner away — a suppressing environment, no reader, nowhere to write — is
    # not something a process changes its mind about, so spend the claim. Without this, every run
    # in a non-interactive process would gather a banner's details all over again only to throw
    # them away here.
    if stderr is None or not banner_available(is_terminal=is_terminal):
        claim_banner()
        return

    try:
        cache = _version_check.read_cache()
        banner = render_banner(
            name=name,
            model=model,
            output_type=output_type,
            tools=tools,
            capabilities=capabilities,
            updates=_version_check.cached_updates(cache),
            announce_version_check=_version_check.announcing(cache),
            logfire_cli_available=shutil.which('uvx') is not None,
            # Nothing renders this one for us, so the conventions have to be honored here: colour
            # belongs to a terminal, and an agent reading `stderr` back would get the codes raw.
            color=is_terminal and 'NO_COLOR' not in os.environ,
            width=terminal_width(stderr),
        )
        # Written to the stream that was checked, rather than to whatever `sys.stderr` is by now.
        print(banner, file=stderr)
        # Guards itself: does nothing when the check is turned off or not yet due.
        _version_check.start_version_check(cache)
    except Exception:
        # A banner is a courtesy, and a courtesy that fails is not worth an agent run. A terminal
        # whose encoding can't take the logo (`LC_ALL=C`) raises here, as does a `stderr` that has
        # been closed or wrapped in something unusual.
        pass


def terminal_width(stream: IO[str]) -> int | None:
    """Columns `stream`'s terminal has to write in, or `None` when it isn't one or won't say.

    Asked of the stream the banner is going to rather than of the process: `stdout` is often a pipe
    while `stderr` is the terminal the user is reading. `COLUMNS` then overrides what the terminal
    reports, as `shutil` and `rich` both read it. `clai` asks its console first, which knows the
    same two things and a width it was handed, and falls through to here when it has no terminal —
    so a `COLUMNS` the user exported is honoured whichever of the two shows the banner.
    """
    width: int | None = None
    try:
        width = os.get_terminal_size(stream.fileno()).columns
    except Exception:
        # Not a terminal, a stream with no `fileno()` at all, or one closed under us.
        pass

    columns = os.environ.get('COLUMNS', '')
    # `isdecimal` rather than `isdigit`, which also accepts the likes of `²` — a width `int` then
    # refuses, and the banner would be lost to the `except` that a failed measurement lands in
    # rather than simply falling back to the width it was designed for.
    if columns.isdecimal():
        width = int(columns)
    # A terminal that reports zero columns is one that doesn't know, not one with no room.
    return width or None


def _stderr_is_terminal() -> bool:
    """Whether `stderr` is a terminal, asked defensively because it isn't always even there.

    `sys.stderr` is `None` under `pythonw` and in some frozen and embedded interpreters, where
    `print(file=None)` would quietly redirect the banner to `stdout`, and it can be closed or
    replaced by the time an agent runs.
    """
    try:
        return sys.stderr is not None and sys.stderr.isatty()
    except Exception:
        return False


def _info_lines(info: Sequence[tuple[str, str, bool]], text_width: int) -> list[str]:
    """Lay `(label, value, highlight)` details out over as many lines as they need.

    Packed here rather than by `textwrap`, which would count the colour codes as width and break
    lines in the middle of a value.
    """
    lines: list[str] = []
    width = 0
    for label, value, highlight in info:
        value = _elided(value, text_width - len(_INFO_INDENT) - len(label) - len(': '))
        item = f'{label}: {value}'
        styled = f'{label}: {_colored(value, _HIGHLIGHT_COLOR)}' if highlight else item
        if lines and width + len(_INFO_SEPARATOR) + len(item) <= text_width:
            lines[-1] += _INFO_SEPARATOR + styled
            width += len(_INFO_SEPARATOR) + len(item)
        else:
            indent = _INFO_INDENT if lines else ''
            lines.append(indent + styled)
            width = len(indent) + len(item)
    return lines


def _elided(value: str, width: int) -> str:
    """`value` brought down to `width` by dropping its middle, which is the part that identifies least.

    A model ID too wide for the banner is usually an ARN or a deployment path, whose ends say the
    provider and the model and whose middle is an account and a region. Cutting the tail off instead
    would leave the banner naming a model without the model in it.
    """
    if len(value) <= width:
        return value
    head = (width - 1) // 2
    return value[:head] + '…' + value[len(value) - (width - 1 - head) :]


def _colored(text: str, color: str) -> str:
    return f'{color}{text}{_COLOR_RESET}'


def _output_type_name(output_type: object) -> str:
    """Name the agent's output type the way the user wrote it, as far as it fits.

    A union or a list of output functions can `repr` into something many times wider than the
    banner, so what doesn't fit is cut off rather than left to wrap into a wall of text.
    """
    if isinstance(output_type, (list, tuple)):
        name = ' | '.join(_output_type_name(member) for member in cast(Sequence[object], output_type))
    elif get_args(output_type):
        # `list[str]`, `Foo | None`: only `str()` renders these the way they were written.
        name = str(output_type)
    else:
        # A class or an output function names itself; a marker like `ToolOutput(...)` falls back to its `repr`.
        name = getattr(output_type, '__name__', None) or str(output_type)

    if len(name) > _MAX_OUTPUT_TYPE_LENGTH:
        name = name[: _MAX_OUTPUT_TYPE_LENGTH - 1] + '…'
    return name


def _version_line() -> str:
    """The versions in play: the library, the harness if it's installed, and Python."""
    # Imported here rather than at module scope so that this module, which the agent graph reaches
    # for mid-run, stays importable from anywhere in the package without an import cycle.
    from . import __version__

    version = f'pydantic-ai v{__version__}'
    if (harness_version := _version_check.harness_version()) is not None:
        version += f' • pydantic-ai-harness v{harness_version}'
    return version + f' • Python {platform.python_version()}'


def _wrapped(
    text: str,
    text_width: int,
    *,
    indented: bool = False,
    unbreakable: str | None = None,
    continuation_indent: str = _INFO_INDENT,
) -> list[str]:
    """`text` re-flowed to the text column, continuing under its own indent rather than the label."""
    if unbreakable is not None:
        # NUL is not whitespace, so `textwrap` keeps the span together. Restore its spaces before
        # returning text that could reach a terminal.
        text = text.replace(unbreakable, unbreakable.replace(' ', '\0'))
    lines = wrap(
        text,
        width=text_width,
        initial_indent=_INFO_INDENT if indented else '',
        subsequent_indent=continuation_indent,
        # Hyphens here are in URLs and flag names, which don't survive being broken across lines.
        break_on_hyphens=False,
    )
    return [line.replace('\0', ' ') for line in lines]


def _observability_lines(text_width: int, *, logfire_cli_available: bool = False) -> list[str]:
    """How to see what the agent did, falling back to a link when the `uvx` command would fail."""
    logfire_destination = _LOGFIRE_COMMAND if logfire_cli_available else _LOGFIRE_URL
    logfire_line = f'{_LOGFIRE_PREFIX} {logfire_destination}'
    return [
        *_wrapped(_OBSERVABILITY_HEADING, text_width),
        # One copyable command or link each, so either path is a single thing to follow.
        *_wrapped(
            logfire_line,
            text_width,
            indented=True,
            unbreakable=logfire_destination,
            continuation_indent=_LINK_CONTINUATION_INDENT,
        ),
        *_wrapped(_OTEL_LINE, text_width, indented=True, continuation_indent=_LINK_CONTINUATION_INDENT),
    ]


def _update_lines(updates: Sequence[tuple[str, str]], text_width: int) -> list[str]:
    """Lay out an update notice, highlighting versions without counting ANSI codes as width."""
    items = [f'{distribution} v{version}' for distribution, version in updates]
    # Indented under the versions line, as the part of it that's out of date.
    lines = _wrapped(_UPDATE_PREFIX + _INFO_SEPARATOR.join(items), text_width, indented=True)
    for item in items:
        lines = [line.replace(item, _colored(item, _HIGHLIGHT_COLOR)) for line in lines]
    return lines


def _beside_logo(lines: Sequence[str]) -> str:
    """Lay `lines` out in a column to the right of the logo, vertically centered against it."""
    # Whichever column is shorter is padded on top, so neither is left dangling at the bottom.
    logo_padding = max(0, (len(lines) - len(_LOGO_LINES)) // 2)
    text_padding = max(0, (len(_LOGO_LINES) - len(lines)) // 2)
    return '\n'.join(
        # Padded to width before it's coloured, so the codes never count towards the column.
        f'{_colored(logo, _LOGO_COLOR) if logo else ""}{" " * (_LOGO_WIDTH - len(logo) + _GUTTER)}{line}'.rstrip()
        for logo, line in zip_longest(
            [*[''] * logo_padding, *_LOGO_LINES], [*[''] * text_padding, *lines], fillvalue=''
        )
    )
