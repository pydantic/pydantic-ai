"""Loading a folder's `.env`, once the folder is trusted.

A `.env` holds your settings for a project, such as provider API keys, `PAX_MODEL`, and endpoints. Pax loads the
nearest one from the folder it starts in, or a parent within the same repository, after you trust that folder, as `runtime/workspace_trust.py`
decides: when it is already saved as trusted, or once you answer Yes at the trust prompt. A run nobody can be asked in,
such as `pax -p`, loads it only for a folder saved as trusted.

A `.env` never changes where Pax keeps its own files, so the variables that locate them (`PATH_VARIABLES`) are read
from your environment only.

Import-light, as the entry point cannot wait for the agent and UI dependencies.
"""

import os
import re
import sys
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING

from dotenv import load_dotenv

if TYPE_CHECKING:
    from pydantic_ai_pax.runtime.workspace_trust import WorkspaceTrust

PATH_VARIABLES = ('XDG_CONFIG_HOME', 'XDG_STATE_HOME', 'HOME', 'USERPROFILE', 'HOMEDRIVE', 'HOMEPATH')
"""What `paths.py` reads, directly or through `Path.home()`, to locate Pax's config and state folders.

`HOMEDRIVE` and `HOMEPATH` are where `Path.home()` falls back to on Windows when `USERPROFILE` is unset.
"""

PREVIEW_BYTES = 64 * 1024
"""How much of a `.env` the trust prompt reads to name its variables, as it runs before the folder is trusted.

Reading is bounded, and the variables are found line by line without parsing values, so a crafted `.env` cannot stall
startup before you can reject the folder.
"""

PREVIEW_LINES = 1000
"""How many lines of those bytes are read for names: a `.env` of many short lines is bounded too."""

# An empty quoted name doesn't match: python-dotenv can't parse one and skips the line, so it sets nothing.
_NAME = re.compile(r'(?:export\s+)?(?:\'([^\']+)\'|([^\s=#\'"]+))')


_AFTER_TRUST: ContextVar[bool] = ContextVar('pax_dotenv_after_trust', default=False)
"""Whether the terminal session loads the folder's `.env` once you trust it; only the `pax` command turns it on."""


@contextmanager
def loading_after_trust() -> Generator[None]:
    """Let the terminal session load the folder's `.env` after you answer Yes, and say so when it doesn't.

    The `pax` command runs its launch inside this. `chat()` called from code never touches a `.env` without it.
    """
    token = _AFTER_TRUST.set(True)
    try:
        yield
    finally:
        _AFTER_TRUST.reset(token)


def loads_after_trust() -> bool:
    """Whether this launch is the `pax` command's, which loads a trusted folder's `.env` in the terminal session."""
    return _AFTER_TRUST.get()


def _nearest_dotenv(folder: Path) -> str | None:
    """The nearest `.env` from `folder` up to the root, as `find_dotenv` walks."""
    for directory in (folder, *folder.parents):
        candidate = directory / '.env'
        if candidate.is_file():
            return str(candidate)
    return None


def _disabled() -> bool:
    """Whether `PYTHON_DOTENV_DISABLED` turns `.env` loading off, as `load_dotenv` reads it."""
    return os.getenv('PYTHON_DOTENV_DISABLED', '').casefold() in {'1', 'true', 't', 'yes', 'y'}


def _loadable_dotenv(
    *, report_outside: bool = False, trust: 'WorkspaceTrust | None' = None, folder: Path | None = None
) -> str | None:
    """The `.env` that trusting `folder` would load, or `None` when trusting it would load nothing.

    That is the nearest one from `folder` (the current folder by default), unless loading is disabled, it is not a
    regular file (named pipes must not block automatic startup), or it lies outside what the trust covers: the
    folder the decision was made for (`trust.decided_for`), or the folder the question is about until there is one,
    which is the repository. A parent's own `.env` is not covered by this folder's trust, so with `report_outside` it
    is named on stderr and skipped. Every caller goes through this, so they agree.
    """
    from pydantic_ai_pax.runtime.workspace_trust import trust_scope

    if _disabled():
        return None
    start = (folder or Path.cwd()).resolve()
    path = _nearest_dotenv(start)
    if not path or not Path(path).is_file():
        return None
    covered = (trust.decided_for or trust.scope.key) if trust is not None else trust_scope(start).key
    if not Path(path).parent.resolve().is_relative_to(covered.resolve()):
        if report_outside:
            print(
                f"Not loading the `.env` at {path!r}: it is outside the folder's trust, which covers {str(covered)!r}.",
                file=sys.stderr,
            )
        return None
    return path


def untrusted_notice(
    *, asked: bool = False, trust: 'WorkspaceTrust | None' = None, folder: Path | None = None
) -> str | None:
    """Say that the `.env` is not loaded because its folder is not trusted; `None` when trusting would load none.

    `asked` is for after the trust prompt, where `/trust` is the way to change the answer.
    """
    try:
        path = _loadable_dotenv(trust=trust, folder=folder)
    except OSError:  # pragma: no cover -- unreadable folders have no `.env` to mention.
        return None
    if path is None:
        return None
    how = (
        'Run `/trust` to trust it; the `.env` loads from the next start.'
        if asked
        else 'Start `pax` there and answer Yes to trust it.'
    )
    return f'Not loading the `.env` at {path!r}, as its folder is not trusted. {how}'


def _preview_names(path: str) -> tuple[list[str], bool]:
    """The variable names in the first `PREVIEW_BYTES` and `PREVIEW_LINES` of a `.env`, and whether the list is incomplete.

    Only names are read, never values: the lines a quoted multi-line value runs over are skipped, so what a value
    holds is not listed as a name. The list is incomplete when the file goes on past those limits, or when a quoted
    value never closes, since then the names after it are unsure. A `.env` that is a link is not read at all, as it can
    point at any file you can read, and this runs before you answer: its names are unsure too.
    """
    if os.path.islink(path):
        return [], True
    with open(path, 'rb') as file:
        data = file.read(PREVIEW_BYTES + 1)
    truncated = len(data) > PREVIEW_BYTES
    if truncated:
        head, newline, _ = data[:PREVIEW_BYTES].rpartition(b'\n')
        data = head if newline else data[:PREVIEW_BYTES]  # Drop the line the budget cut off, unless it is the only one.
    lines = data.decode(errors='ignore' if truncated else 'strict').splitlines()
    if len(lines) > PREVIEW_LINES:
        lines, truncated = lines[:PREVIEW_LINES], True
    names, unreliable = _names(lines)
    return list(dict.fromkeys(names)), truncated or unreliable


def _names(lines: list[str]) -> tuple[list[str], bool]:
    """The names assigned in `lines`, skipping the lines a quoted multi-line value runs over, and whether any is unsure.

    A line that isn't blank, a comment, `NAME` or `NAME=...` is skipped, as python-dotenv rejects it and reads on. The
    result is unsure when a quoted value never closes, which hides what follows it.
    """
    names: list[str] = []
    open_quote = ''
    for line in lines:
        if open_quote:  # Inside a quoted multi-line value: not a name, whatever it looks like.
            open_quote = '' if _closes(line, open_quote) else open_quote
        elif (assignment := _assignment(line.lstrip())) is not None:
            name, value = assignment
            names.append(name)
            if value[:1] in ('"', "'") and not _closes(value[1:], value[0]):
                open_quote = value[0]
    return names, bool(open_quote)


def _assignment(line: str) -> tuple[str, str] | None:
    """The name and the start of the value of a `NAME` or `NAME=value` line, or `None` for any other line."""
    match = _NAME.match(line)
    if match is None:
        return None
    rest = line[match.end() :].lstrip()
    if rest and rest[0] not in '=#':
        return None  # `NAME "`: python-dotenv rejects the line, and it opens no quoted value.
    return match.group(1) or match.group(2), rest.removeprefix('=').lstrip() if rest.startswith('=') else ''


def _closes(text: str, quote: str) -> bool:
    """Whether `text` holds a `quote` that is not escaped."""
    return re.search(rf'(?<!\\){quote}', text) is not None


def pending_variables(
    *, limit: int = 8, trust: 'WorkspaceTrust | None' = None, folder: Path | None = None
) -> str | None:
    """Say which variables a Yes at the trust prompt would apply from the `.env`, by name and never by value.

    `None` when there is no `.env` that `load_project_dotenv` would load, or nothing in it that it applies.
    """
    from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

    try:
        path = _loadable_dotenv(trust=trust, folder=folder)
        if path is None:
            return None
        found, incomplete = _preview_names(path)
        names = [name for name in found if name not in PATH_VARIABLES]
    except (OSError, UnicodeDecodeError):
        return None
    if not names and not incomplete:
        return None
    # The warning leads, so a narrow terminal clips the names and not the notice that Yes loads the file.
    warning = "Answering Yes loads the folder's `.env` into this session."
    if not names:
        return f'{warning} Which variables it sets could not be read reliably.'
    shown = ', '.join(terminal_text(name, keep='') for name in names[:limit])
    more = f' and {len(names) - limit} more' if len(names) > limit else ''
    suffix = ' The list may be incomplete.' if incomplete else ''
    return f'{warning} It sets {shown}{more}.{suffix}'


def load_project_dotenv(*, trust: 'WorkspaceTrust | None' = None, folder: Path | None = None) -> None:
    """Load the nearest `.env` from `folder` or a parent the trust covers, keeping what your environment sets.

    Values for `PATH_VARIABLES` are ignored, with a notice, as Pax's own folders are not the project's to move.
    """
    path: str | None = None
    try:
        path = _loadable_dotenv(report_outside=True, trust=trust, folder=folder)
        if path is not None:
            before = {name: os.environ.get(name) for name in PATH_VARIABLES}
            load_dotenv(path)
            ignored = [name for name in PATH_VARIABLES if os.environ.get(name) != before[name]]
            for name in ignored:
                if (value := before[name]) is None:
                    del os.environ[name]
                else:  # pragma: no cover -- `load_dotenv` keeps a value the environment already sets.
                    os.environ[name] = value
            if ignored:
                print(
                    f"Ignoring {', '.join(ignored)} in the `.env` at {path!r}: it cannot move Pax's own folders. "
                    'Set it in your environment instead.',
                    file=sys.stderr,
                )
    except (OSError, UnicodeDecodeError) as exc:
        print(f'Ignoring `.env` at {path or ".env"!r}: {exc}', file=sys.stderr)
