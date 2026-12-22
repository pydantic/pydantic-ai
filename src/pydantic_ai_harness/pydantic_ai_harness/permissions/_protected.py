"""Find the protected paths a file write or shell command names, best effort."""

from __future__ import annotations

import base64
import os
import re
import shlex
from bisect import bisect_left
from collections.abc import Sequence
from fnmatch import fnmatchcase
from functools import cache
from typing import NamedTuple

from pydantic_ai.workspaces import Workspace, WorkspaceError, WorkspacePaths
from pydantic_ai_harness.permissions._rules import COMMAND_LIMIT, command_segments

_OPERATORS = ';&|()<>'
"""Characters the shell reads as operators outside quotes, which split words like whitespace does."""

_COMMAND_ENDS = ';&|()'
"""The `_OPERATORS` that end a command; the rest, `<` and `>`, redirect."""

_GROUPING_OPERATORS = ';&|<>'
"""`_OPERATORS` without parentheses, to read a pattern's group, as in `*(D)` or `@(.pax)`, as part of its word too."""

_WORD_PARTS = re.compile(r'[`=]+')
"""Where a word splits further into words that may be paths: a backtick substitution and `--option=value`."""

_FALLBACK_SPLIT = re.compile(r'[\s;&|()<>`=]+')
"""How a command whose quotes don't balance is split, both as written and with its quotes removed."""

_GROUPING_FALLBACK_SPLIT = re.compile(r'[\s;&|<>`=]+')
"""`_FALLBACK_SPLIT` without splitting at parentheses, as `_GROUPING_OPERATORS` is to `_OPERATORS`."""

_FALLBACK_SPLITS = {False: _FALLBACK_SPLIT, True: _GROUPING_FALLBACK_SPLIT}
"""The fallback split to use, by whether parentheses stay in words."""

_QUOTES = re.compile(r'[\'"]')

_SHORT_OPTIONS = re.compile(r'-[A-Za-z]+')
"""A word's leading short options, as `-vt` in `-vt.git/hooks`, after any of whose letters a value may follow."""

_SHORT_OPTION_LIMIT = 16
"""More short options in one word than any program takes: such a word counts as protected."""

_CODE_PARTS = re.compile(r'[\'"(),;]+')
"""Where a word that may be code, such as an interpreter's one-liner, splits further into words that may be paths."""

_QUOTED = re.compile(r"'([^']*)'|\"([^\"]*)\"")
"""A quoted literal in such code, which may be a path with parentheses or commas in it."""

_DEVICE_PREFIX = re.compile(r'^//[.?]/')
"""A Windows device path's `//./` or `//?/` prefix, once its backslashes are `/`s."""

_DOT_OPTIONS = ('dotglob', 'globignore', 'globdots')
"""Shell options and variables that let a pattern match a name's leading `.`, without case or `_`, as zsh ignores."""

_GROUP_OPENERS = '*?+@!'
"""What opens a bash extglob group, such as `@(...)`, before its `(`; zsh's `*(D)` reads as one too."""

_GROUP = '\0'
"""Stands in for a pattern's group or zsh glob qualifier in `_shell_pattern`, as a character no shell word holds."""

_FOLDERS = '\1'
"""Stands in for a recursive `**/` in `_shell_pattern`, which zsh, or bash with `globstar`, expands to any folders."""

_READING_PROGRAMS = frozenset(
    {
        'cat',
        'cmp',
        'diff',
        'grep',
        'head',
        'ls',
        'md5sum',
        'readlink',
        'realpath',
        'sha256sum',
        'stat',
        'tail',
        'wc',
    }
)
"""Programs that only read the files they name, so a command made only of them, without redirection, changes none."""

_SHELLS = frozenset({'bash', 'dash', 'fish', 'ksh', 'sh', 'zsh'})
"""Shells whose `-c` runs the script that follows it."""

_POWERSHELLS = frozenset({'pwsh', 'powershell'})
"""PowerShell programs, which run the text after their `-Command` or, in Windows PowerShell, first positional word."""

_INVOKE_EXPRESSIONS = frozenset({'iex', 'invoke-expression'})
"""PowerShell commands that run the string they are given."""

_WINDOWS_SHELLS = _POWERSHELLS | _SHELLS | {'cmd'}
"""The programs on Windows whose scripts are looked into."""

_CMD_SWITCHES = re.compile(r'((?:[^/]*\\)?cmd(?:\.exe)?)?(?:/[a-z](?::[^/]*)?)+', re.IGNORECASE)
"""`cmd`'s switches as it reads them, run together or after the program's name or path, as in `/d/c` or `cmd/c`."""

_CMD_SCRIPT_SWITCHES = frozenset('ckr')
"""The `cmd` switches that run the command text that follows them: `/c`, `/k` and `/r`."""

_POWERSHELL_DASHES = '-\u2013\u2014\u2015/'
"""What starts a PowerShell switch: `-`, the en dash, em dash and horizontal bar it reads as one, and `/`."""

_SCRIPT_FLAG = re.compile(r'-[a-zA-Z]*c[a-zA-Z]*')
"""A shell option word that includes `-c`, as `-c`, `-lc` and `-ec` do."""

_SCRIPT_DEPTH_LIMIT = 3
"""How deep scripts run by a shell's `-c` or `eval` are looked into; a command nesting them deeper counts as
protected."""

_LENGTH_LIMIT = 4096
"""Longer words aren't globbed, which could take quadratic time: they count as protected."""

_WILDCARD_LIMIT = 64
"""A word with more wildcards, or `[`s, each read to the word's end, isn't globbed: it counts as protected."""

_PATTERN_LIMIT = 64
"""How many words of a command may hold a wildcard to be globbed, each a walk per glob: more count as protected."""

_PATTERN_SIZE_LIMIT = 2 * _LENGTH_LIMIT
"""How many characters a command's words with a wildcard may hold in all to be globbed: more count as protected."""

_EXPANSION_LIMIT = 4 * COMMAND_LIMIT
"""How many characters a command's words may expand to, braces and short options multiplied: more count as protected."""

_BRACE_LIMIT = 64
"""How many words a word's brace expansion is followed to; a word expanding to more counts as protected."""


class ProtectedMatch(NamedTuple):
    """One of `Permissions.protected_paths` a held call matched, and the location it matched."""

    glob: str
    """The glob, as given in `protected_paths`."""

    location: str
    """The path it matched, resolved against the working directory.

    For a command, it may be a pattern the shell expands, the folder holding a protected path, as `.git` for
    `.git/hooks`, or where a file the command copies would land in the working directory or home folder.
    """


class _Char(NamedTuple):
    """One part of a pattern: a character, or a wildcard for any one or, with `star`, any number of them."""

    char: str | None
    """The character this part matches, or `None` for a wildcard."""
    slash: bool = True
    """Whether a wildcard matches `/`, as an `fnmatch` one does and a shell's, which matches within a name, doesn't."""
    star: bool = False
    dot: bool = True
    """Whether this part may stand for a `.` that starts a name, which a shell's pattern matches only explicitly."""


def protected_matches(
    locations: Sequence[str],
    globs: Sequence[str],
    *,
    posix: bool,
    pattern: bool = False,
    home: bool = True,
    cwd: str | None = None,
) -> list[ProtectedMatch] | None:
    """Each of `globs` that one of `locations` matches by `matched_globs`; `None` when one can't be checked.

    With `pattern`, words with a wildcard cost a walk per glob, so their number and size are bounded: past
    `_PATTERN_LIMIT` or `_PATTERN_SIZE_LIMIT` the command isn't checked. One that isn't counts as protected.
    """
    if pattern:
        wildcards = [location for location in locations if any(char in location for char in '*?[(')]
        if len(wildcards) > _PATTERN_LIMIT or sum(map(len, wildcards)) > _PATTERN_SIZE_LIMIT:
            return None
    found: dict[ProtectedMatch, None] = {}
    for location in locations:
        matched = matched_globs(location, globs, posix=posix, pattern=pattern, home=home, cwd=cwd)
        if matched is None:
            return None
        found.update(dict.fromkeys(ProtectedMatch(glob, location) for glob in matched))
    return list(found)


def matched_globs(
    location: str,
    globs: Sequence[str],
    *,
    posix: bool,
    pattern: bool = False,
    home: bool = True,
    cwd: str | None = None,
) -> list[str] | None:
    """The `globs` that `location`, or a folder it is in, matches, or a relative one its end; `None` if unchecked.

    A `location` too long, or as a pattern with too many wildcards, to check in reasonable time counts as protected.

    Paths are compared case-insensitively, as macOS and Windows file systems do by default, and on Windows with
    `/` for separators. This only adds asks: on a case-sensitive file system, `.PAX/x` asks like `.pax/x`.

    With `pattern`, as for a command's word, `location` is a pattern the shell expands, read by `_shell_pattern`: it
    matches when a path it could expand to does, as `.git/hook?/x` does `.git/hooks/*`, and the folder holding a
    protected path matches too, as a copy into it may land on that path, except the working directory `cwd` and the
    home folder unless `home` is off, as inside a durable run, where this process's home may differ on replay.
    """
    if _too_long(location, pattern=pattern):
        return None
    location = (location if posix else _windows_path(location)).lower()
    shell = _shell_pattern(location, posix=posix) if pattern else []
    if shell is None or sum(part.char is None for part in shell) > _WILDCARD_LIMIT:
        return None
    wildcards = shell if any(part.char is None for part in shell) else []
    folders = (_home(posix=posix) if home else None, cwd) if pattern else ()
    skipped = [_folded(folder, posix=posix) for folder in folders if folder]
    return [
        glob
        for glob in globs
        if any(
            _matches_glob(location, wildcards, form)
            for form in _glob_forms(glob, posix=posix, parents=pattern, skipped=skipped)
        )
    ]


def _glob_forms(glob: str, *, posix: bool, parents: bool, skipped: list[str]) -> tuple[str, ...]:
    """The `fnmatch` patterns a location matches `glob` by; with `parents`, also the folder holding it.

    `parents` is for a command's word, as `cp x .git/` may put a file in that folder, but not for `skipped`, the
    working directory and home folder, which so many commands name that asking about each would make `auto`
    unusable; `_into` checks what lands there instead.
    """
    # A trailing `/` names a folder, as in `.gitignore`; locations never end in one, so it is dropped.
    folded = (glob if posix else glob.replace('\\', '/')).lower().rstrip('/') or '/'
    # `*` crosses `/` in a glob, so `{glob}/*` covers everything in a matching folder, as `.gitignore` does.
    # Only a relative glob also matches the end of a path.
    forms = _forms(folded, folded, f'{folded.rstrip("/")}/*', posix=posix)
    parent = folded.rpartition('/')[0].rstrip('/')
    if parents and parent and not any(fnmatchcase(s, parent) for s in skipped):
        forms += _forms(parent, parent, posix=posix)
    return forms


def _too_long(location: str, *, pattern: bool) -> bool:
    """Whether `location` is too long, or as a pattern holds too many `[`s, to match in reasonable time."""
    return len(location) > _LENGTH_LIMIT or (pattern and location.count('[') > _WILDCARD_LIMIT)


def _forms(glob: str, *forms: str, posix: bool) -> tuple[str, ...]:
    """`forms`, and for a relative `glob` each also after any folders."""
    return forms if _absolute(glob, posix=posix) else (*forms, *(f'*/{form}' for form in forms))


def _absolute(glob: str, *, posix: bool) -> bool:
    return glob.startswith('/') or (not posix and glob[1:2] == ':')


def _home(*, posix: bool) -> str:
    """The user's home folder, as `~` expands, compared as `matched_globs` compares locations."""
    return _folded(os.path.expanduser('~'), posix=posix)


def _folded(location: str, *, posix: bool) -> str:
    """`location` as `matched_globs` compares locations."""
    return (location if posix else _windows_path(location)).lower()


def _windows_path(location: str) -> str:
    """`location` with `/` separators, no device prefix, and names without an NTFS stream or trailing dots or spaces."""
    names = _DEVICE_PREFIX.sub('', location.replace('\\', '/')).split('/')
    return '/'.join(
        name if name in ('.', '..') else _without_stream(name, drive=i == 0).rstrip('. ')
        for i, name in enumerate(names)
    )


def _without_stream(name: str, *, drive: bool) -> str:
    """`name` up to an NTFS stream's `:`, after a leading drive's `C:`."""
    start = 2 if drive and name[1:2] == ':' else 0
    return name[:start] + name[start:].partition(':')[0]


def _matches_glob(location: str, wildcards: list[_Char], glob: str) -> bool:
    """Whether `location`, or with `wildcards` a path that pattern could expand to, matches `glob`."""
    # A quoted `[` is literal to the shell, so the word counts as written too.
    return fnmatchcase(location, glob) or (bool(wildcards) and _overlaps(wildcards, _glob_pattern(glob)))


@cache
def _glob_pattern(glob: str) -> tuple[_Char, ...]:
    """`glob`'s parts as `fnmatch` reads it, its bracket expressions as wildcards for any one character."""
    parts: list[_Char] = []
    i = 0
    while i < len(glob):
        char = glob[i]
        end = _bracket_end(glob, i, classes=False) if char == '[' else None
        if char in '*?':
            parts.append(_Char(None, star=char == '*'))
        elif end is not None:
            parts.append(_Char(None))
            i = end
        else:
            parts.append(_Char(char))
        i += 1
    return tuple(parts)


def _shell_pattern(text: str, *, posix: bool) -> list[_Char] | None:
    """`text`'s parts as a shell's pattern, which only asks more where the shells differ; `None` if it can't be read.

    Wildcards match within a name, and a bracket expression stands for any one character. On POSIX, a name's
    leading `.` is matched only by a pattern for the name that starts with one, as without bash's `dotglob` or zsh's
    `globdots`; `command_locations` counts a command that may turn those on as protected. A group, as bash's
    `@(...)`, or a zsh glob qualifier, as the `(.)` that ends `*.py(.)`, stands for any text, a leading `.` included.
    PowerShell's wildcards match a leading `.` too, so on Windows every wildcard may.
    """
    parts: list[_Char] = []
    for n, name in enumerate(_without_groups(text).replace('**/', _FOLDERS).split('/')):
        if n:
            parts.append(_Char('/'))
        name_parts = _name_pattern(name, posix=posix)
        if name_parts is None:
            return None
        parts += name_parts
    return parts


def _without_groups(text: str) -> str:
    """`text` with each group, and a zsh glob qualifier that ends it, as `_GROUP`; a `(` that doesn't close is kept.

    A group may hold a `/`, as zsh's `*(/D)` does. A qualifier follows a pattern, so `(wip)` alone is kept.
    """
    closes = _paren_closes(text)
    qualifier = next((start for start, end in closes.items() if end == len(text) - 1), None)
    if qualifier is not None and text[qualifier - 1 : qualifier] in ('', '/'):
        qualifier = None
    kept: list[str] = []
    i = 0
    while i < len(text):
        opens = i + 1 if text[i] in _GROUP_OPENERS and text[i + 1 : i + 2] == '(' else i
        if opens in closes and (opens > i or i == qualifier):
            kept.append(_GROUP)
            i = closes[opens] + 1
        else:
            kept.append(text[i])
            i += 1
    return ''.join(kept)


def _paren_closes(text: str) -> dict[int, int]:
    """Where each `(` in `text` that closes is closed, found in one pass."""
    opened: list[int] = []
    closes: dict[int, int] = {}
    for i, char in enumerate(text):
        if char == '(':
            opened.append(i)
        elif char == ')' and opened:
            closes[opened.pop()] = i
    return closes


def _name_pattern(name: str, *, posix: bool) -> list[_Char] | None:
    """One name's parts for `_shell_pattern`."""
    dot = name.startswith('.') or not posix
    parts: list[_Char] = []
    i = 0
    while i < len(name):
        char = name[i]
        end = _bracket_end(name, i, classes=True) if char == '[' else None
        if char == _GROUP:
            parts.append(_Char(None, slash=False, star=True))
        elif char == _FOLDERS:
            parts.append(_Char(None, star=True))
        elif char in '*?':
            parts.append(_Char(None, slash=False, star=char == '*', dot=dot))
        elif end == -1:
            return None
        elif end is not None:
            parts.append(_Char(None, slash=False, dot=dot))
            i = end
        else:
            parts.append(_Char(char, dot=dot))
        i += 1
    return parts


def _bracket_end(text: str, start: int, *, classes: bool) -> int | None:
    """Where the bracket expression opening at `start` closes, as in `[!]a]`, if it does.

    With `classes`, as in a shell, a `[:lower:]`, `[=a=]` or `[.a.]` inside it is skipped, and `-1` says one doesn't
    close, which shells read differently.
    """
    i = start + 1
    if text[i : i + 1] in ('!', '^'):
        i += 1
    if text[i : i + 1] == ']':
        i += 1
    while i < len(text):
        if text[i] == ']':
            return i
        if classes and text[i] == '[' and text[i + 1 : i + 2] in (':', '=', '.'):
            close = text.find(text[i + 1] + ']', i + 2)
            if close == -1:
                return -1
            i = close + 2
        else:
            i += 1
    return None


def _same_char(a: _Char, b: _Char, *, leading: bool) -> bool:
    """Whether one character matches both `a` and `b`, one other than `.` where `leading` says it starts `a`'s name."""
    no_dot = leading and not a.dot
    if a.char is not None and b.char is not None:
        return a.char == b.char and not (no_dot and a.char == '.')
    if a.char is not None:
        return (a.char != '/' or b.slash) and not (no_dot and a.char == '.')
    if b.char is not None:
        return (b.char != '/' or a.slash) and not (no_dot and b.char == '.')
    return True


def _overlaps(a: Sequence[_Char], b: Sequence[_Char]) -> bool:
    """Whether some text matches both patterns, found by walking them side by side; `a` starts a name."""
    seen: set[tuple[int, int, bool]] = set()
    todo = [(0, 0, True)]
    while todo:
        state = todo.pop()
        if state in seen:
            continue
        seen.add(state)
        if state[:2] == (len(a), len(b)):
            return True
        todo += _steps(a, b, *state)
    return False


def _steps(a: Sequence[_Char], b: Sequence[_Char], i: int, j: int, leading: bool) -> list[tuple[int, int, bool]]:
    """Where walking `a` from `i` and `b` from `j` side by side goes next: past a star, or past a character both match.

    `leading` says the next character starts a name in `a`, as at its start or after a `/`.
    """
    steps: list[tuple[int, int, bool]] = []
    if i < len(a) and a[i].star:
        steps.append((i + 1, j, leading))
    if j < len(b) and b[j].star:
        steps.append((i, j + 1, leading))
    if i < len(a) and j < len(b) and _same_char(a[i], b[j], leading=leading):
        steps.append((i if a[i].star else i + 1, j if b[j].star else j + 1, a[i].char == '/'))
    return steps


_LOCAL_DRIVE = re.compile(r'([\\/]{2}[?.][\\/])?([a-z]:|volume\{[0-9a-f-]+\})?', re.IGNORECASE)
"""A Windows drive on the machine itself: a letter or volume, maybe with the extended-length prefix, or none.

The same allow-list as `_LOCAL_DRIVE` in `pydantic_ai.workspaces._host`, which `host_realpath` uses: any other drive,
such as a network share or a device path that may reach one, is not looked up.
"""


async def write_locations(workspace: Workspace, path: str) -> list[str] | None:
    """Where a file write to `path` lands: as written, resolved against the working directory, and where it leads.

    `None` when that can't be known without looking up a Windows path that isn't on a local drive or on the drive the
    working directory is on: looking up a network share, or a device path that may reach one, connects to it, which
    can send the user's credentials to its host, before the write is refused or approved. Such a write counts as
    protected.
    """
    try:
        written = await workspace.resolve(path)
    except WorkspaceError:
        return [workspace.paths.normpath(path)]
    if workspace.platform == 'windows' and await _elsewhere(workspace, written):
        return None
    try:
        return [written, await workspace.realpath(written)]
    # `ValueError`: the host can't look up a path holding a NUL, which the model's arguments can.
    except (WorkspaceError, OSError, ValueError):
        return [written]


async def write_matches(
    workspace: Workspace, path: str, globs: Sequence[str], *, posix: bool
) -> list[ProtectedMatch] | None:
    """Each of `globs` a file write to `path` matches; `None` when where it lands can't be known, as protected."""
    locations = await write_locations(workspace, path)
    return None if locations is None else protected_matches(locations, globs, posix=posix)


async def _elsewhere(workspace: Workspace, path: str) -> bool:
    """Whether the Windows `path` is on neither a local drive nor the drive of the working directory, already in use."""
    paths = workspace.paths
    share = paths.splitdrive(path)[0]
    if _LOCAL_DRIVE.fullmatch(share):
        return False
    root = await working_dir(workspace)
    if root is None:
        return True
    # Only a drive that names its host and share, as `\\host\share` does, is the working directory's own share: a
    # device prefix such as `\\?\GLOBALROOT` is the drive of every path behind it, whatever host that names.
    root_share = _share_name(paths, paths.splitdrive(root)[0])
    return not _UNC_SHARE.fullmatch(root_share) or root_share != _share_name(paths, share)


_EXTENDED_UNC = re.compile(r'^\\\\[?.]\\unc\\', re.IGNORECASE)
r"""The extended-length or device prefix of a share's drive, `\\?\UNC\` or `\\.\UNC\`."""

_UNC_SHARE = re.compile(r'\\\\(?![?.]\\)[^\\]+\\[^\\]+')
r"""A share's drive in its plain spelling, `\\host\share`."""


def _share_name(paths: WorkspacePaths, drive: str) -> str:
    r"""A Windows share's drive in one spelling, so `\\?\UNC\host\share` is the same share as `\\host\share`."""
    return _EXTENDED_UNC.sub(r'\\\\', paths.normcase(drive), count=1)


async def working_dir(workspace: Workspace) -> str | None:
    """`workspace`'s working directory, `None` when it has none."""
    try:
        return await workspace.working_dir()
    except WorkspaceError:
        return None


async def command_locations(
    workspace: Workspace, command: str, *, cwd: str | None, posix: bool, expand: bool = True
) -> list[str] | None:
    """The paths `command`'s words could name, resolved against the working directory; none for a read-only command.

    Words are split as the shell would: quotes and, on POSIX, backslash escapes keep spaces in a word, and on
    Windows backslashes are separators. `~` and environment variables are expanded as in this process, and on POSIX
    brace expansions, as `a{b,c}`, too. Every word counts, redirection targets, `--option=value` values and what
    follows each letter of a short option such as `-o.pax/x` included. The paths may be patterns the shell expands,
    to match with `matched_globs(..., pattern=True)`. A command made only of programs that read the files they name,
    such as `cat` or `grep`, run by name rather than path and without redirection, names none.

    `None` when the paths can't be known, which counts as protected: with a word whose braces expand to more than
    `_BRACE_LIMIT` words, words that expand to more than `_EXPANSION_LIMIT` characters in all, a pattern that could
    name `.` or `..`, as `.*` can, which moves where the rest of it leads, or a mention of an option that lets
    patterns match a leading `.`, such as `dotglob`. With
    `expand=False`, as inside a durable run, where this process's environment may differ on replay and is not the
    workspace's, nothing is expanded, and `None` too when a word would need it.
    """
    if posix and _only_reads(command):
        return []
    words = _words(command, posix=posix)
    if words is None or _matches_dots(command, words):
        return None
    paths = workspace.paths
    expanded = _expanded(words, cwd, posix=posix, expand=expand)
    locations = None if expanded is None else _locations(expanded, paths, cwd, posix=posix)
    if locations is None:
        return None
    folders = [_home(posix=posix) if expand else None, cwd and _folded(cwd, posix=posix)]
    return locations + [
        joined for folder in folders if folder for joined in _into(locations, folder, paths, posix=posix)
    ]


def _into(locations: list[str], folder: str, paths: WorkspacePaths, *, posix: bool) -> list[str]:
    """Where each of `locations` would land when one of them is `folder`, as `cp x/.gitconfig ~` puts it.

    The home folder and working directory aren't protected as the folders holding a protected path, but what a copy
    or move into them would name is.
    """
    into = [location for location in locations if _folded(location, posix=posix) == folder]
    return [paths.join(into[0], paths.basename(location)) for location in locations] if into else []


def _locations(words: list[str], paths: WorkspacePaths, cwd: str | None, *, posix: bool) -> list[str] | None:
    """Where `words` lead from `cwd`, their braces expanded on POSIX; `None` when that can't be known or too long."""
    locations: list[str] = []
    size = 0
    for word in words:
        found = _word_locations(word, paths, cwd, posix=posix)
        size += sum(map(len, found or ()))
        if found is None or size > _EXPANSION_LIMIT:
            return None
        locations += found
    return locations


def _word_locations(word: str, paths: WorkspacePaths, cwd: str | None, *, posix: bool) -> list[str] | None:
    """Where `word` leads from `cwd`, its braces expanded on POSIX; `None` when that can't be known."""
    # A longer word is too long to glob in reasonable time.
    braced = None if len(word) > _LENGTH_LIMIT else _braces(word) if posix else [_PROVIDER.sub('', word)]
    if braced is None:
        return None
    locations = [location if cwd is None else paths.join(cwd, location) for location in braced]
    if any(_names_a_dot(location if posix else location.replace('\\', '/'), posix=posix) for location in locations):
        return None
    normalized = [paths.normpath(location) for location in locations]
    # POSIX keeps a leading `//`, which Linux reads as `/`.
    return normalized + [location[1:] for location in normalized if posix and location.startswith('//')]


def _braces(word: str) -> list[str] | None:
    """`word` and the words bash's brace expansion makes of it, as `a{b,c}` makes `ab` and `ac`; `None` past the limit.

    A sequence such as `{1..3}` becomes `*`, a pattern that matches its values. `word` itself counts too, as quoted
    or escaped braces are kept as written.
    """
    pending = [word]
    done: list[str] = []
    while pending:
        current = pending.pop()
        group = _brace_group(current)
        if group is None:
            done.append(current)
        else:
            start, end, alternatives = group
            pending += [current[:start] + alternative + current[end + 1 :] for alternative in alternatives]
        if len(pending) + len(done) > _BRACE_LIMIT:
            return None
    return done if done == [word] else [word, *done]


def _brace_group(word: str) -> tuple[int, int, list[str]] | None:
    """The first brace group `word` expands: where it opens and closes, and the words it stands for.

    A group expands when it has a comma outside the groups nested in it, or holds a sequence; others, like `{}`, are
    kept as they are, as is a `{` that doesn't close.
    """
    opened: list[int] = []
    closes: dict[int, int] = {}
    commas: dict[int, list[int]] = {}
    for i, char in enumerate(word):
        if char == '{':
            opened.append(i)
        elif char == '}' and opened:
            closes[opened.pop()] = i
        elif char == ',' and opened:
            commas.setdefault(opened[-1], []).append(i)
    for start in sorted(closes):
        end = closes[start]
        if start in commas:
            bounds = [start, *commas[start], end]
            return start, end, [word[a + 1 : b] for a, b in zip(bounds, bounds[1:])]
        if _is_sequence(word[start + 1 : end]):
            return start, end, ['*']
    return None


def _is_sequence(inner: str) -> bool:
    """Whether `inner` is the inside of a brace sequence, such as `{1..3}` or `{a..e..2}`, whose values hold no `/`.

    Read without a regular expression, which would backtrack over a long run of digits.
    """
    parts = inner.split('..')
    if len(parts) not in (2, 3) or (len(parts) == 3 and not _is_integer(parts[2])):
        return False
    first, last = parts[0], parts[1]
    letters = all(len(end) == 1 and end.isascii() and end.isalpha() for end in (first, last))
    return letters or (_is_integer(first) and _is_integer(last))


def _is_integer(text: str) -> bool:
    """Whether `text` is an optionally negative run of ASCII digits."""
    digits = text.removeprefix('-')
    return digits.isascii() and digits.isdecimal()


def _names_a_dot(location: str, *, posix: bool) -> bool:
    """Whether a name in `location` is a pattern that could expand to `.` or `..`, as `.*` can in some shells.

    It moves where the rest of `location` leads, so where it leads isn't known, nor is it for one too long to read.
    """
    if _too_long(location, pattern=True):
        return True
    parts = _shell_pattern(location, posix=posix)
    if parts is None:
        # A pattern that can't be read: `matched_globs` counts it as protected.
        return False
    names: list[list[_Char]] = [[]]
    for part in parts:
        if part.char == '/':
            names.append([])
        else:
            names[-1].append(part)
    return any(
        any(part.char is None for part in name)
        and (_overlaps(name, _glob_pattern('.')) or _overlaps(name, _glob_pattern('..')))
        for name in names
    )


_PROVIDER = re.compile(r'^(?:microsoft\.powershell\.core\\)?filesystem::', re.IGNORECASE)
"""PowerShell's provider prefix, as in `FileSystem::C:\\x`, which names the same file as the bare path."""


def _matches_dots(command: str, words: list[str]) -> bool:
    """Whether `command` may let a pattern match a name's leading `.`, as `shopt -s dotglob` or `setopt GLOB_DOTS` does.

    A persistent shell keeps such an option for the commands after, whose patterns are read as if it were off. The
    words count as well as the command, so the text of an `-EncodedCommand` does too.
    """
    folded = ' '.join([command, *words]).lower().translate(str.maketrans('', '', '_\\\'"'))
    if any(option in folded for option in _DOT_OPTIONS):
        return True
    return any(_has_dot_qualifier(word) for word in words)


def _has_dot_qualifier(word: str) -> bool:
    """Whether `word` is a pattern that ends in a zsh glob qualifier with `D`, as `*(D)` does."""
    start = next((start for start, end in _paren_closes(word).items() if end == len(word) - 1), None)
    return start is not None and 'D' in word[start:] and any(char in word[:start] for char in '*?[')


_PWD = re.compile(r'\$(?:PWD\b|\{PWD\})')
"""`$PWD`, which the shell sets to its working directory, not this process's."""


def _expanded(words: list[str], cwd: str | None, *, posix: bool, expand: bool) -> list[str] | None:
    """`words` with `~` and variables expanded as in this process, and `$PWD` as the working directory `cwd`.

    A word that expands is also kept as written, since quotes keep the shell from expanding it. Without `expand`,
    they are kept as they are, or `None` if one needs expanding.
    """
    if expand:
        if cwd is None and any(_PWD.search(word) for word in words):
            return None
        expanded = [os.path.expanduser(os.path.expandvars(_PWD.sub(lambda _: cwd or '', word))) for word in words]
        return expanded + [word for word, done in zip(words, expanded) if done != word]
    if any(word.startswith('~') or names_variable(word, posix=posix) for word in words):
        return None
    return words


def names_variable(text: str, *, posix: bool) -> bool:
    """Whether `text` may name an environment variable the shell expands, as `$X`, or `%X%` on Windows."""
    return '$' in text or (not posix and '%' in text)


def command_names_variable(command: str, *, posix: bool) -> bool:
    """Whether `command` may name a variable this process expands, in its text or, on Windows, in a script it decodes."""
    if names_variable(command, posix=False):
        return True
    return not posix and any(names_variable(word, posix=False) for word in _words(command, posix=posix) or ())


def _words(command: str, *, posix: bool, depth: int = 0) -> list[str] | None:
    """`command`'s words, their parts around a backtick or `=`, and what follows a short option's letters.

    The words of a script a shell runs with `-c`, or `eval` runs, count too, as the command runs them, and on Windows
    those of a script PowerShell, `cmd` or `Invoke-Expression` runs; `None` when
    such scripts nest deeper than `_SCRIPT_DEPTH_LIMIT`, a word holds more short options than
    `_SHORT_OPTION_LIMIT`, or a PowerShell's `-EncodedCommand` value can't be decoded, as the paths they name
    aren't looked for.
    """
    lexed = _tokens(command, posix=posix)
    tokens = _operands(lexed)
    # The shell reads parentheses as operators outside a pattern, so a word with a group counts both ways.
    grouped = [token for token in _operands(_tokens(command, posix=posix, grouping=True)) if '(' in token]
    words: list[str] = []
    for token in [*tokens, *grouped]:
        parts = _word_parts(token, posix=posix)
        if parts is None:
            return None
        words += parts
    scripts = _command_scripts(command, lexed, tokens, posix=posix)
    if scripts is None:
        return None
    for script in scripts:
        inner = None if depth >= _SCRIPT_DEPTH_LIMIT else _words(script, posix=posix, depth=depth + 1)
        if inner is None:
            return None
        words += inner
    return list(dict.fromkeys(word for word in words if word))


def _command_scripts(command: str, lexed: list[str], tokens: list[str], *, posix: bool) -> list[str] | None:
    """The scripts `command`'s `tokens` hand a shell, `eval` or, on Windows, PowerShell, `cmd` or `Invoke-Expression`.

    What Windows reads is added to what the POSIX reading finds, never instead of it. A Windows script is read with
    only its enclosing quotes removed, so a quoted path holding a space stays whole. `None` when a PowerShell's
    `-EncodedCommand` value can't be decoded.
    """
    scripts = _scripts(tokens)
    if posix:
        return scripts
    quoted = _tokens(command, posix=posix, keep_quotes=True)
    raw = _operands(quoted, of=lexed)
    try:
        return list(dict.fromkeys([*scripts, *_windows_scripts(tokens, raw), *_encoded_scripts(lexed, quoted)]))
    except _UndecodableScript:
        return None


def _operands(tokens: list[str], of: list[str] | None = None) -> list[str]:
    """`tokens` without the operators; with `of`, the tokens at the positions where `of` has operands."""
    return [
        token for token, kept in zip(tokens, tokens if of is None else of) if kept and not set(kept) <= set(_OPERATORS)
    ]


def _word_parts(token: str, *, posix: bool) -> list[str] | None:
    """`token`, its parts around a backtick or `=`, and, for a short option, what follows each of its letters.

    A word with quotes, parentheses, commas or `;`, as an interpreter's one-liner such as
    `python -c "open('.pax/x', 'w')"` has, splits at them and at whitespace too. On Windows, what follows the `:` of
    a PowerShell parameter written as `-Path:value` counts too. `None` for more short options than
    `_SHORT_OPTION_LIMIT`; a word longer than `_LENGTH_LIMIT` is kept whole, as it counts as protected.
    """
    if len(token) > _LENGTH_LIMIT:
        return [token]
    parts = [token, *_WORD_PARTS.split(token)] if _WORD_PARTS.search(token) else [token]
    if _CODE_PARTS.search(token):
        parts += _code_parts(token)
    if options := _SHORT_OPTIONS.match(token):
        if options.end() - 1 > _SHORT_OPTION_LIMIT:
            return None
        # A short option's value may follow it in the same word, as in `-o.pax/x`, after any of its letters.
        parts += [token[i:] for i in range(2, options.end() + 1)]
        if not posix and token[options.end() : options.end() + 1] == ':':
            parts.append(token[options.end() + 1 :])
    return parts


def _code_parts(token: str) -> list[str]:
    """The pieces of `token` read as code, split at punctuation and whitespace, and its quoted literals whole."""
    pieces = [piece for part in _CODE_PARTS.split(token) for piece in (part, *part.split())]
    return pieces + [single or double for single, double in _QUOTED.findall(token)]


def _tokens(command: str, *, posix: bool, grouping: bool = False, keep_quotes: bool = False) -> list[str]:
    """`command` split as the shell would, operators included; with `grouping`, parentheses kept in words.

    On Windows the quotes are removed from each word, unless `keep_quotes`; quotes that don't balance are removed
    only from the second reading.
    """
    try:
        lexer = shlex.shlex(command, posix=posix, punctuation_chars=_GROUPING_OPERATORS if grouping else _OPERATORS)
        lexer.whitespace_split = True
        # A `#` starts a comment only at the start of a word, and an unquoted one inside a word, as in `x#y`, is
        # part of it: with no comments, the words after a real one count too, which only asks more.
        lexer.commenters = ''
        return [token if posix or keep_quotes else _QUOTES.sub('', token) for token in lexer]
    except ValueError:
        # Quotes that don't balance: every way of reading the words counts, with POSIX escapes, as `.pa\x`, too.
        split = _FALLBACK_SPLITS[grouping]
        readings = [command, _QUOTES.sub('', command)]
        if posix:
            readings += [reading.replace('\\', '') for reading in readings]
        return [word for reading in readings for word in split.split(reading)]


def _program(word: str) -> str:
    """The program a Windows word names: its file name in lowercase, without `.exe`, or `cmd` for `cmd/c`."""
    if (switches := _CMD_SWITCHES.fullmatch(word)) and switches[1]:
        return 'cmd'
    return word.replace('\\', '/').rsplit('/', 1)[-1].lower().removesuffix('.exe')


def _powershell_switch(word: str) -> str | None:
    """The name of the PowerShell switch `word` is, as PowerShell reads it, in lowercase; `None` for another word."""
    if not word or word[0] not in _POWERSHELL_DASHES:
        return None
    name = word[1:]
    # A second dash is dropped only when the first is a dash too, as in `--command`.
    return name.removeprefix(word[0] if word[0] != '/' else '').lower()


class _UndecodableScript(Exception):
    """A PowerShell's `-EncodedCommand` value is no base64 UTF-16LE text, so the script it runs can't be read."""


def _is_encoded_command_switch(name: str) -> bool:
    """Whether the PowerShell switch `name` is `-EncodedCommand`, as `pwsh` reads it: `e` up to the whole name, or `ec`.

    Source: `MatchSwitch` and its `-EncodedCommand` branch in PowerShell's `CommandLineParameterParser.cs`, where
    a switch matches when it is a prefix of the name at least as long as the shortest spelling given.
    """
    return bool(name) and ('encodedcommand'.startswith(name) or name == 'ec')


def _decoded_script(value: str) -> str:
    """The script of a PowerShell `-EncodedCommand` `value`: base64 of UTF-16LE, whitespace skipped as .NET does."""
    try:
        return base64.b64decode(''.join(value.split()), validate=True).decode('utf-16-le')
    except ValueError as error:
        raise _UndecodableScript from error


def _script_text(word: str) -> str:
    """A Windows word with its enclosing quotes removed, and no others, so a quoted path with a space stays whole."""
    return word[1:-1] if len(word) > 1 and word[0] in '\'"' and word[-1] == word[0] else word


def _is_script_switch(program: str, word: str) -> bool:
    """Whether `word` is a switch after which the words are a script, for the shell `program`."""
    if program in _POWERSHELLS:
        name = _powershell_switch(word)
        return bool(name) and ('command'.startswith(name) or name in {'cwa', 'commandwithargs'})
    if program == 'cmd':
        return bool(_CMD_SWITCHES.fullmatch(word)) and not _CMD_SCRIPT_SWITCHES.isdisjoint(
            re.findall('/([a-z])', word.lower())
        )
    return bool(_SCRIPT_FLAG.fullmatch(word))


def _windows_scripts(words: list[str], raw: list[str]) -> list[str]:
    """The scripts `eval`, `Invoke-Expression`, a shell, `cmd` or PowerShell runs among `words`, read from `raw`.

    `raw` holds the same words with their quotes. Windows PowerShell runs its first positional word as its
    `-Command`, so a PowerShell counts the words that are no switch, up to a `-File`, besides those after a
    `-Command`. A single pass: a program with no switch among the words after it is not searched again, as no later
    one has it either.
    """
    unswitched: set[str] = set()
    positional: list[str] = []
    scanned = 0
    for i, word in enumerate(words):
        program = _program(word)
        if (evaluated := _evaluated_scripts(program, raw, i)) is not None:
            return [*positional, *evaluated]
        if program not in _WINDOWS_SHELLS:
            continue
        if program not in unswitched and (scripts := _after_script_switch(program, words, raw, i)) is not None:
            return [*positional, *scripts]
        unswitched.add(program)
        if program in _POWERSHELLS and i >= scanned:
            found, scanned = _positional_scripts(words, raw, i)
            positional += found
    return positional


def _is_operator(token: str) -> bool:
    """Whether `token` is a shell operator, as `;`, `&&` or `>`."""
    return bool(token) and set(token) <= set(_OPERATORS)


def _is_redirection(token: str) -> bool:
    """Whether `token` is a redirection operator, as `>`, `2>&1`'s `>&` or `<`, whose next token is its target."""
    return _is_operator(token) and not set(token) <= set(_COMMAND_ENDS)


def _encoded_value(lexed: list[str], switch: int) -> int | None:
    """The index of the value of the `-EncodedCommand` at `switch`, after any redirection, as `2>&1`; `None` if none."""
    at = switch + 1
    while at < len(lexed):
        if _is_redirection(lexed[at]):
            at += 2
        elif len(lexed[at]) == 1 and lexed[at].isdigit() and at + 1 < len(lexed) and _is_redirection(lexed[at + 1]):
            at += 3
        else:
            break
    return at if at < len(lexed) and not _is_operator(lexed[at]) else None


def _comment_closers(quoted: list[str]) -> list[int]:
    """The indices of the `>` tokens that follow a token ending in `#`, as the `#>` of a block comment lexes."""
    return [k for k in range(1, len(quoted)) if quoted[k] == '>' and quoted[k - 1].endswith('#')]


def _block_comment_end(quoted: list[str], start: int, closers: list[int]) -> int | None:
    """The index of the `>` that ends the `<#` block comment opened at `start`; `None` if none opens or ends one."""
    if quoted[start] != '<' or start + 1 >= len(quoted) or not quoted[start + 1].startswith('#'):
        return None
    first = bisect_left(closers, start + 2)
    return next((end for end in closers[first : first + 2] if end > start + 2 or len(quoted[start + 1]) > 1), None)


def _skipped_to(quoted: list[str], at: int, closers: list[int]) -> int | None:
    """The index of the last token the block comment or redirection at `at` takes with it; `None` for another token."""
    if (end := _block_comment_end(quoted, at, closers)) is not None:
        return end
    return at + 1 if _is_redirection(quoted[at]) else None


def _encoded_scripts(lexed: list[str], raw: list[str]) -> list[str]:
    """The scripts that the `-EncodedCommand` values of every PowerShell among the `lexed` tokens hold, decoded.

    A value belongs to the nearest PowerShell before its switch, up to that PowerShell's `-Command` or `-File`, or an
    operator that ends its command. A redirection and its target are skipped. PowerShell trims a switch's padding.
    `raw` holds the same tokens with their quotes, so a quoted operator character is read as a word. A block comment,
    `<# ... #>`, is skipped.
    """
    quoted = raw if len(raw) == len(lexed) else lexed
    closers = _comment_closers(quoted)
    scripts: list[str] = []
    reading = False
    resume = -1
    for j, word in enumerate(lexed):
        if j <= resume:
            continue
        name = _powershell_switch(word.strip())
        if (skipped := _skipped_to(quoted, j, closers)) is not None:
            resume = skipped
        elif _is_operator(quoted[j]):
            reading = False
        elif _program(word) in _POWERSHELLS:
            reading = True
        elif not (reading and name):
            continue
        elif not _is_encoded_command_switch(name):
            reading = not (_is_script_switch('pwsh', word.strip()) or 'file'.startswith(name))
        elif (value := _encoded_value(quoted, j)) is not None:
            scripts.append(_decoded_script(_script_text(quoted[value])))
            resume = value
    return scripts


def _evaluated_scripts(program: str, raw: list[str], index: int) -> list[str] | None:
    """The scripts `eval` or `Invoke-Expression` at `index` runs; `None` for another program.

    `eval` joins its words into one script. `Invoke-Expression` runs one string, so each word counts alone, and so
    does the word before it, as in `"..." | iex`.
    """
    if program == 'eval':
        return [' '.join(map(_script_text, raw[index + 1 :]))]
    if program in _INVOKE_EXPRESSIONS:
        return list(dict.fromkeys(map(_script_text, [*raw[max(index - 1, 0) : index], *raw[index + 1 :]])))
    return None


def _after_script_switch(program: str, words: list[str], raw: list[str], start: int) -> list[str] | None:
    """The scripts of the shell `program` at index `start`, from its first script switch; `None` if it has none.

    A PowerShell's words that are no switch count too, as Windows PowerShell runs a positional word before the switch
    as part of its command.
    """
    flag = next((j for j in range(start, len(words)) if _is_script_switch(program, words[j])), None)
    if flag is None:
        return None
    positional = _positional_scripts(words, raw, start)[0] if program in _POWERSHELLS else []
    return list(dict.fromkeys([*positional, *map(_script_text, raw[flag + 1 :])]))


def _positional_scripts(words: list[str], raw: list[str], start: int) -> tuple[list[str], int]:
    """The words after the PowerShell at index `start` that are no switch, up to a `-File`, and where that ends.

    With no such word, every word up to the end holds no other PowerShell's positional words either.
    """
    scripts: list[str] = []
    end = len(words)
    for j in range(start + 1, len(words)):
        name = _powershell_switch(words[j])
        if name is None:
            scripts.append(_script_text(raw[j]))
        elif name and 'file'.startswith(name):
            end = j
            break
    return list(dict.fromkeys(scripts)), end


def _scripts(words: list[str]) -> list[str]:
    """The scripts `words` may hand a shell's `-c`, such as `sh -c '...'` or `bash -lc -- '...'`, or `eval`.

    A shell or `eval` counts wherever it is among the words, so behind a prefix such as `env` or `sudo` too. Rather
    than parse a shell's options, every word after its `-c` counts as a script, which only checks more words. Only the
    first `eval`, or shell with a `-c`, is looked at: the words after it hold any later one, whose script is checked
    inside them. A shell without a `-c`, as in `sh build.sh`, runs no script of its words, but a later `eval` still
    counts.
    """
    shells = True
    for i, word in enumerate(words):
        program = word.replace('\\', '/').rsplit('/', 1)[-1]
        if program == 'eval':
            return [' '.join(words[i + 1 :])]
        if shells and program in _SHELLS:
            flag = next((j for j in range(i + 1, len(words)) if _SCRIPT_FLAG.fullmatch(words[j])), None)
            if flag is not None:
                return list(dict.fromkeys(words[flag + 1 :]))
            # No `-c` follows, so no later shell has one either.
            shells = False
    return []


def _only_reads(command: str) -> bool:
    """Whether `command` only runs reading programs by bare name, as a path such as `./cat` may be another program."""
    segments = command_segments(command)
    return bool(segments) and all(
        not redirected and words and words[0] in _READING_PROGRAMS for words, redirected in segments or ()
    )
