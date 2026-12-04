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
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

PATH_VARIABLES = ('XDG_CONFIG_HOME', 'XDG_STATE_HOME', 'HOME', 'USERPROFILE')
"""What `paths.py` reads, directly or through `Path.home()`, to locate Pax's config and state folders."""

PREVIEW_BYTES = 64 * 1024
"""How much of a `.env` the trust prompt reads to name its variables, as it runs before the folder is trusted.

Reading is bounded, and the variables are found line by line without parsing values, so a crafted `.env` cannot stall
startup before you can reject the folder.
"""

# An empty quoted name doesn't match: python-dotenv can't parse one and skips the line, so it sets nothing.
_NAME = re.compile(r'(?:export\s+)?(?:\'([^\']+)\'|([^\s=#\'"]+))')


def _disabled() -> bool:
    """Whether `PYTHON_DOTENV_DISABLED` turns `.env` loading off, as `load_dotenv` reads it."""
    return os.getenv('PYTHON_DOTENV_DISABLED', '').casefold() in {'1', 'true', 't', 'yes', 'y'}


def _loadable_dotenv(*, report_outside: bool = False) -> str | None:
    """The `.env` that trusting the current folder would load, or `None` when trusting it would load nothing.

    That is the nearest one, unless loading is disabled, it is not a regular file (named pipes must not block
    automatic startup), or it lies above the repository: a parent's own `.env` is not covered by this folder's trust,
    so with `report_outside` it is named on stderr and skipped. Every caller goes through this, so they agree.
    """
    from pydantic_ai_pax.runtime.workspace_trust import trust_scope

    if _disabled():
        return None
    path = find_dotenv(usecwd=True)
    if not path or not Path(path).is_file():
        return None
    if trust_scope(Path(path).parent).key != trust_scope(Path.cwd()).key:
        if report_outside:
            print(
                f"Not loading the `.env` at {path!r}: it is outside the folder's trust, which covers its repository.",
                file=sys.stderr,
            )
        return None
    return path


def untrusted_notice(*, asked: bool = False) -> str | None:
    """Say that the `.env` is not loaded because its folder is not trusted; `None` when trusting would load none.

    `asked` is for after the trust prompt, where `/trust` is the way to change the answer.
    """
    try:
        path = _loadable_dotenv()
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
    """The variable names in the first `PREVIEW_BYTES` of a `.env`, and whether the file goes on past them.

    Only names are read, never values: the lines a quoted multi-line value runs over are skipped, so what a value
    holds is not listed as a name.
    """
    with open(path, 'rb') as file:
        data = file.read(PREVIEW_BYTES + 1)
    truncated = len(data) > PREVIEW_BYTES
    if truncated:
        head, newline, _ = data[:PREVIEW_BYTES].rpartition(b'\n')
        data = head if newline else data[:PREVIEW_BYTES]  # Drop the line the budget cut off, unless it is the only one.
    text = data.decode(errors='ignore' if truncated else 'strict')
    return list(dict.fromkeys(_names(text))), truncated


def _names(text: str) -> list[str]:
    """The names assigned in `text`, skipping the lines a quoted multi-line value runs over."""
    names: list[str] = []
    open_quote = ''
    for line in text.splitlines():
        if open_quote:  # Inside a quoted multi-line value: not a name, whatever it looks like.
            open_quote = '' if _closes(line, open_quote) else open_quote
        elif match := _NAME.match(line := line.lstrip()):
            names.append(match.group(1) or match.group(2))
            value = line[match.end() :].lstrip().removeprefix('=').lstrip()
            if value[:1] in ('"', "'") and not _closes(value[1:], value[0]):
                open_quote = value[0]
    return names


def _closes(text: str, quote: str) -> bool:
    """Whether `text` holds a `quote` that is not escaped."""
    return re.search(rf'(?<!\\){quote}', text) is not None


def pending_variables(*, limit: int = 8) -> str | None:
    """Say which variables a Yes at the trust prompt would apply from the `.env`, by name and never by value.

    `None` when there is no `.env` that `load_project_dotenv` would load, or nothing in it that it applies.
    """
    from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

    try:
        path = _loadable_dotenv()
        if path is None:
            return None
        found, truncated = _preview_names(path)
        names = [name for name in found if name not in PATH_VARIABLES]
    except (OSError, UnicodeDecodeError):
        return None
    if not names:
        return None
    shown = ', '.join(terminal_text(name, keep='') for name in names[:limit])
    more = f' and {len(names) - limit} more' if len(names) > limit else ''
    incomplete = ' The list may be incomplete.' if truncated else ''
    return f'`.env` sets {shown}{more}.{incomplete} Answering Yes applies {"it" if len(names) == 1 else "them"} to this session.'


def load_project_dotenv() -> None:
    """Load the nearest `.env` from the current folder or a parent in its trust scope, keeping what your environment sets.

    Values for `PATH_VARIABLES` are ignored, with a notice, as Pax's own folders are not the project's to move.
    """
    path: str | None = None
    try:
        path = _loadable_dotenv(report_outside=True)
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
