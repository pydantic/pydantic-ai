"""Loading the `.env` in the folder Pax is launched from, which holds Pax's own configuration.

A `.env` there holds your settings for Pax itself, such as provider API keys for its models, `PAX_MODEL`, and
endpoints. Pax loads `<launch folder>/.env` once, from that folder only (never a parent's, nor that of a folder
`--worktree` or `--resume` moves to), and only when the folder is trusted, as other apps load a `.env` from the folder
they start in, whatever the session's workspace is: `cli/cli.py` loads it at startup for a folder saved as trusted,
and `app._decide_trust` right after you answer Yes at a trust question about the folder's trust scope. Otherwise it
says it is not loaded.

A `.env` never changes where Pax keeps its own files, which browser it launches, where it sends telemetry, or the port
and token of a web UI it serves again after `/update`, so the variables that set them (`IGNORED_VARIABLES` and
`TELEMETRY_PREFIXES`) are read from your environment only, and the trust decision is read before any `.env` loads.

The names a `.env` sets are recorded in `PAX_DOTENV_VARS` (`DOTENV_VARS_ENV`), so the environment
`runtime.git_command.without_api_keys` builds for commands can leave them out: the `.env` is Pax's own configuration.

Import-light, as the entry point cannot wait for the agent and UI dependencies.
"""

import os
import re
import sys
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from dotenv import load_dotenv

PATH_VARIABLES = ('XDG_CONFIG_HOME', 'XDG_STATE_HOME', 'HOME', 'USERPROFILE', 'HOMEDRIVE', 'HOMEPATH')
"""What `paths.py` reads, directly or through `Path.home()`, to locate Pax's config and state folders.

`HOMEDRIVE` and `HOMEPATH` are where `Path.home()` falls back to on Windows when `USERPROFILE` is unset.
"""

BROWSER_AND_TELEMETRY_VARIABLES = ('CHROME_PATH', 'LOGFIRE_BASE_URL')
"""The browser binary the `browser` plugin launches, and the Logfire endpoint the `observability` plugin sends to."""

WEB_HANDOFF_VARIABLES = ('PAX_RELAUNCH_WEB', 'CLAI_RELAUNCH_WEB')
"""The port and token of the web UI that `/update` hands to the new build, which serves it again (`cli/cli.py`).

The new build reads them after the first build loaded the `.env`, so one set there would choose them (#19182).
"""

IGNORED_VARIABLES = (*PATH_VARIABLES, *BROWSER_AND_TELEMETRY_VARIABLES, *WEB_HANDOFF_VARIABLES)
"""What a `.env` cannot set: your environment still can."""

_IGNORED_BECAUSE = {
    **dict.fromkeys(PATH_VARIABLES, "a `.env` cannot move Pax's own folders"),
    'CHROME_PATH': 'a `.env` cannot pick the browser Pax launches',
    'LOGFIRE_BASE_URL': 'a `.env` cannot pick where Pax sends telemetry',
    **dict.fromkeys(WEB_HANDOFF_VARIABLES, 'a `.env` cannot pick the port and token Pax serves the web UI on'),
}
"""Why each of `IGNORED_VARIABLES` is ignored, for the notice that says so."""

TELEMETRY_PREFIXES = ('LOGFIRE_TOKEN', 'OTEL_EXPORTER_')
"""Prefixes of the variables that set where Pax exports telemetry, and with what token: a `.env` cannot set them.

`LOGFIRE_API_KEY` and the other `LOGFIRE_*` settings are not here: they reach Pax's Logfire tools and the SDK, and
the key also reaches the Gateway on the same terms as any Gateway key — except when it came from a `.env` that
also set an ignored `LOGFIRE_BASE_URL`, where Pax does not count it as a Gateway key at all
(`IGNORED_LOGFIRE_BASE_URL_ENV`).
"""

_TELEMETRY_BECAUSE = 'a `.env` cannot pick where Pax sends telemetry'


def _is_ignored(name: str) -> bool:
    """Whether a `.env` cannot set `name`: one of `IGNORED_VARIABLES`, or a telemetry variable."""
    return name in IGNORED_VARIABLES or name.upper().startswith(TELEMETRY_PREFIXES)


def _ignored_because(name: str) -> str:
    return _IGNORED_BECAUSE.get(name, _TELEMETRY_BECAUSE)


DOTENV_VARS_ENV = 'PAX_DOTENV_VARS'
"""The variable naming, one per line, the variables Pax loaded from a `.env`, which commands it starts leave out.

Pax uses these values itself. A variable that was already exported is not named: the `.env` did not set it.
The names live in the environment they describe, so a process `/update` starts inherits them with the values,
and commands Pax starts build their environment from it far from startup.
"""


IGNORED_LOGFIRE_BASE_URL_ENV = 'PAX_DOTENV_IGNORED_LOGFIRE_BASE_URL'
"""Set when a loaded `.env` set `LOGFIRE_BASE_URL`, which Pax ignored, so the same file's `LOGFIRE_API_KEY`
belongs to that ignored self-hosted Logfire. Pax still gives that key to its Logfire tools, but does not count
it as a Gateway key (the Gateway fallback must not reach a self-hosted Logfire key). The name is recorded in
`PAX_DOTENV_VARS`, so commands Pax starts do not inherit it.
"""


def logfire_base_url_ignored_from_dotenv(environment: Mapping[str, str]) -> bool:
    """Whether a loaded `.env` set `LOGFIRE_BASE_URL` and Pax ignored it (see `IGNORED_LOGFIRE_BASE_URL_ENV`)."""
    return bool(environment.get(IGNORED_LOGFIRE_BASE_URL_ENV))


@contextmanager
def without_dotenv_logfire_gateway_key() -> Generator[None]:
    """Temporarily take `LOGFIRE_API_KEY` out of the environment when it must not count as a Gateway key.

    That is when `logfire_base_url_ignored_from_dotenv` holds and no Gateway variable is set: building a
    `gateway/` provider would otherwise send a self-hosted Logfire's key to the public Gateway. The key is
    restored after, so Pax's Logfire tools keep receiving it exactly as before.
    """
    from pydantic_ai.providers.gateway import API_KEY_ENV_VARS

    if not logfire_base_url_ignored_from_dotenv(os.environ) or any(os.getenv(name) for name in API_KEY_ENV_VARS):
        yield
        return
    value = os.environ.pop('LOGFIRE_API_KEY', None)
    try:
        yield
    finally:
        if value is not None:
            os.environ['LOGFIRE_API_KEY'] = value


def dotenv_var_names(environment: Mapping[str, str]) -> set[str]:
    """The names `environment` records as loaded from a `.env`."""
    return set(environment.get(DOTENV_VARS_ENV, '').split('\n')) - {''}


PREVIEW_BYTES = 64 * 1024
"""How much of a `.env` the trust prompt reads to name its variables, as it runs before the folder is trusted.

Reading is bounded, and the variables are found line by line without parsing values, so a crafted `.env` cannot stall
startup before you can reject the folder.
"""

PREVIEW_LINES = 1000
"""How many lines of those bytes are read for names: a `.env` of many short lines is bounded too."""

# An empty quoted name doesn't match: python-dotenv can't parse one and skips the line, so it sets nothing.
_NAME = re.compile(r'(?:export\s+)?(?:\'([^\']+)\'|([^\s=#\'"]+))')


_AFTER_TRUST: ContextVar[Path | None] = ContextVar('pax_dotenv_after_trust', default=None)
"""The launch folder whose `.env` the terminal session loads once you trust it; only the `pax` command sets one."""


@contextmanager
def loading_after_trust(folder: Path | None) -> Generator[None]:
    """Let the terminal session load `folder`'s `.env` after you answer Yes, and say so when it doesn't.

    The `pax` command runs its launch inside this, with the launch folder when it is the session's local workspace
    and you have not decided whether to trust it yet, else `None`. `chat()` called from code never touches a `.env`.
    """
    token = _AFTER_TRUST.set(folder)
    try:
        yield
    finally:
        _AFTER_TRUST.reset(token)


def loads_after_trust() -> Path | None:
    """The launch folder whose `.env` the trust prompt's Yes loads; `None` when a Yes loads none."""
    return _AFTER_TRUST.get()


def _disabled() -> bool:
    """Whether `PYTHON_DOTENV_DISABLED` turns `.env` loading off, as `load_dotenv` reads it."""
    return os.getenv('PYTHON_DOTENV_DISABLED', '').casefold() in {'1', 'true', 't', 'yes', 'y'}


def _launch_dotenv(folder: Path) -> str | None:
    """`folder`'s own `.env`, or `None` when loading is disabled or it is not a regular file.

    Named pipes must not block automatic startup. No parent is searched. Every caller goes through this, so they agree.
    """
    if _disabled():
        return None
    path = folder / '.env'
    return str(path) if path.is_file() else None


def untrusted_notice(folder: Path, *, undecided: bool) -> str | None:
    """Say that `folder`'s `.env` is not loaded because the folder is not trusted; `None` when it has none to load.

    `undecided` is for a folder nobody was asked about yet, which the trust question in a terminal session decides.
    Otherwise `/trust` is the way to change the decision. Neither is saved for your home folder or the filesystem
    root, so there the notice points to your environment instead.
    """
    from pydantic_ai_pax.runtime.workspace_trust import trust_scope

    try:
        path = _launch_dotenv(folder)
        remembered = path is not None and trust_scope(folder).remembered
    # Unreadable folders have no `.env` to mention.
    except OSError:  # pragma: no cover
        return None
    if path is None:
        return None
    if not remembered:
        return (
            f'Not loading the `.env` at {path!r}: trust in your home folder or the filesystem root lasts one session, '
            'so it loads only after a Yes when a terminal `pax` session started there asks about it. '
            'Set its variables in your environment to have them everywhere.'
        )
    if undecided:
        return f'Not loading the `.env` at {path!r}, as its folder is not trusted. Start `pax` there and answer Yes to trust it.'
    return f"Not loading the `.env` at {path!r}, as its folder isn't trusted: `/trust` changes it from the next start."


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
    # Break lines where python-dotenv does, which is not everywhere `str.splitlines()` does: a name it loads must not
    # hide inside what the preview took for one line.
    lines = re.split(r'\r\n|\r|\n', data.decode(errors='ignore' if truncated else 'strict'))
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
    return any(char == quote and text[index - 1 : index] != '\\' for index, char in enumerate(text))


def pending_variables(folder: Path, *, limit: int = 8) -> str | None:
    """Say which variables a Yes at the trust prompt would apply from `folder`'s `.env`, by name and never by value.

    `None` when there is no `.env` that `load_launch_dotenv` would load, or nothing in it that it applies.
    """
    from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

    try:
        path = _launch_dotenv(folder)
        if path is None:
            return None
        found, incomplete = _preview_names(path)
        names = [name for name in found if not _is_ignored(name)]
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


def _say_ignored(path: str, ignored: list[str]) -> None:
    """Say which ignored variables the `.env` at `path` set and were removed again, one line per reason."""
    for reason in dict.fromkeys(_ignored_because(name) for name in ignored):
        # A prefix match lists names the folder chose, so escape them: a control byte must not reach the terminal.
        names = [ascii(name)[1:-1] for name in ignored if _ignored_because(name) == reason]
        them = 'it' if len(names) == 1 else 'them'
        print(
            f'Ignoring {", ".join(names)} in the `.env` at {path!r}: {reason}. Set {them} in your environment instead.',
            file=sys.stderr,
        )


def load_launch_dotenv(folder: Path) -> None:
    """Load `folder`'s own `.env`, keeping what your environment sets.

    Values for `IGNORED_VARIABLES` and the telemetry variables (`TELEMETRY_PREFIXES`) are ignored, with a notice: Pax's
    own folders, its browser, its telemetry export and the web UI port and token `/update` hands over are set from your
    environment, not by a project's `.env`.

    The names it does set are added to `PAX_DOTENV_VARS`, so the commands Pax starts leave them out. An inherited
    `PAX_DOTENV_VARS` only adds names, so a preset value can never make Pax pass on more, and one the `.env` itself sets
    is replaced: a checkout must not choose which launcher variables commands lose. For the same reason, a variable
    whose name holds a line break is removed again rather than named, as it would read back as other names.
    """
    path: str | None = None
    try:
        path = _launch_dotenv(folder)
        if path is not None:
            inherited = dotenv_var_names(os.environ)
            before = set(os.environ)
            load_dotenv(path)
            _keep_and_record(path, before=before, inherited=inherited)
    except (OSError, UnicodeDecodeError) as exc:
        print(f'Ignoring `.env` at {path or ".env"!r}: {exc}', file=sys.stderr)


def _keep_and_record(path: str, *, before: set[str], inherited: set[str]) -> None:
    """After `load_launch_dotenv` loaded `path`, drop what a `.env` cannot set and record the rest in `PAX_DOTENV_VARS`.

    `before` is the environment's names before the load, `inherited` the names `PAX_DOTENV_VARS` held then.
    """
    # `load_dotenv` keeps what the environment already sets, so only a variable that was unset can change.
    added = [name for name in os.environ if name not in before and name != DOTENV_VARS_ENV]
    ignored = [name for name in IGNORED_VARIABLES if name in added]
    ignored += sorted(name for name in added if _is_ignored(name) and name not in IGNORED_VARIABLES)
    for name in {*ignored, *(name for name in added if '\n' in name)}:
        del os.environ[name]
    kept = [name for name in added if name in os.environ]
    recorded = inherited.union(kept)
    if 'LOGFIRE_BASE_URL' in ignored:
        os.environ[IGNORED_LOGFIRE_BASE_URL_ENV] = '1'
        recorded.add(IGNORED_LOGFIRE_BASE_URL_ENV)
    os.environ[DOTENV_VARS_ENV] = '\n'.join(sorted(recorded))
    _say_ignored(path, ignored)
