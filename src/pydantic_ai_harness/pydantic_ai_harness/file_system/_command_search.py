"""One in-workspace POSIX search for command-capable workspaces without ripgrep."""

from __future__ import annotations

import re
import shlex
from collections.abc import Awaitable, Callable
from typing import TypeVar

from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.workspaces import Workspace

from ._ripgrep import Record, Unreadable
from ._workspace_search import MAX_OUTPUT_BYTES, MAX_RECORD_BYTES, SEARCH_TIMEOUT, realpath_snippet

_T = TypeVar('_T')
_STATUS = '__harness_posix_status='
_UNREADABLE = '__harness_posix_unreadable='
"""Prefix of the NUL-terminated stderr record naming a file `grep` could not read."""
_TOO_LARGE = '__harness_posix_too_large='
"""Prefix of the NUL-terminated stderr record naming a file skipped for being over `max_file_bytes`."""
TOO_LARGE = 'too large'
"""The reason `run_posix_search` gives for a file it skipped for being over `max_file_bytes`."""
_REASONS = {_UNREADABLE: 'Permission denied', _TOO_LARGE: TOO_LARGE}
_GIT = 'git -c core.fsmonitor= -c core.hooksPath=/dev/null -c safe.bareRepository=explicit'
"""Git that runs no `core.fsmonitor` program or hook named in the repository's config.

An empty `core.fsmonitor` turns it off on every git version; before git 2.36, `false` named a program to run.
The workspace can write files that form a repository at the search root, without a `.git` path;
`safe.bareRepository=explicit` makes git use such a repository only when `GIT_DIR` names it.
"""


def validate_posix_pattern(pattern: str) -> None:
    """Reject rg syntax that POSIX ERE would interpret as different text."""
    # POSIX ERE lacks rg's \d/\w/\s classes, lazy quantifiers, named groups,
    # inline flags and Unicode properties; lookaround/backreferences are unsupported by rg too.
    if re.search(r'\\[dDsSwWpP]|\(\?|[+*?]\?|\{[0-9,]+\}\?', pattern):
        raise ValueError(
            'This regex requires ripgrep; POSIX grep does not support that syntax. Use literal=True or install rg.'
        )


async def run_posix_search(
    workspace: Workspace,
    *,
    cwd: str,
    target: str = '.',
    explicit_file: bool = False,
    pattern: str | None = None,
    literal: bool = False,
    ignore_case: bool = False,
    context: int = 0,
    include_hidden: bool = False,
    max_file_bytes: int | None = None,
    limit: int,
    accept: Callable[[Record], Awaitable[_T | None]],
    prepare: Callable[[list[Record]], Awaitable[None]],
) -> tuple[list[_T], bool, list[Unreadable]]:
    """Enumerate sorted files and optionally grep them without transferring their contents to the host.

    Returns the accepted records, whether more were cut, and the files `grep` could not read,
    which are skipped rather than failing the search. With a `pattern`, files over `max_file_bytes`
    are skipped too, and returned with those with the reason `TOO_LARGE`.
    """
    if pattern is not None and not literal:
        validate_posix_pattern(pattern)
    # Git applies nested .gitignore files, but --exclude-from=.ignore only reads the
    # search-root .ignore; nested .ignore rules need rg. Without git, find ignores neither.
    # --exclude-standard keeps tracked files, and even untracked dotfiles; like rg without
    # --hidden, skip every path with a dot-prefixed component before it is grepped.
    pathspec = shlex.quote(target) + ('' if include_hidden else " ':(exclude,glob)**/.*' ':(exclude,glob)**/.*/**'")
    enumeration = (
        'if [ -f .ignore ]; then extra=--exclude-from=.ignore; else extra=; fi; '
        'if command -v git >/dev/null 2>&1; then '
        # Older git ignores safe.bareRepository; in a bare repository rev-parse prints `false` and exits 0.
        f'if [ "$({_GIT} rev-parse --is-inside-work-tree 2>/dev/null)" = true ]; then '
        f'{_GIT} ls-files -co --exclude-standard $extra -z -- ' + pathspec + '; else tmp=$(mktemp -d) || exit 2; '
        f'{_GIT} init --bare -q "$tmp" || exit 2; '
        f'GIT_DIR="$tmp" GIT_WORK_TREE="$PWD" {_GIT} ls-files -o --exclude-standard '
        '-z $extra -- ' + pathspec + '; status=$?; rm -rf -- "$tmp"; [ "$status" -eq 0 ]; fi; '
        'else find '
        + shlex.quote(target)
        + (" ! -path . -name '.*' -prune -o " if not include_hidden else ' ')
        + '-type f -print0; fi'
    )
    if explicit_file:
        # An explicit path bypasses gitignore, but still passes through canonical authorization.
        enumeration = 'printf "%s\\0" ' + shlex.quote(target)
    processing = _processing(
        pattern, literal=literal, ignore_case=ignore_case, context=context, max_file_bytes=max_file_bytes
    )
    # Capture enumeration's and sort's statuses separately: a failed git/find/sort must not
    # masquerade as an empty successful search through the pipeline's final xargs status.
    script = (
        f'cd {shlex.quote(cwd)} || exit\n'
        '{ list=$(mktemp) || exit 2; '
        f'{{ {enumeration}; }} > "$list"; code=$?; '
        'if [ "$code" -eq 0 ]; then LC_ALL=C sort -z -o "$list" "$list"; code=$?; fi; '
        f'if [ "$code" -eq 0 ]; then {processing} < "$list"; code=$?; fi; rm -f -- "$list"; '
        f'echo "{_STATUS}$code" >&2; }} | head -c {MAX_OUTPUT_BYTES}'
    )
    result = await workspace.run(script, shell=True, timeout=SEARCH_TIMEOUT)
    stderr, _, status = result.stderr.rpartition(_STATUS)
    unreadable, stderr = _split_unreadable(stderr)
    output = result.stdout
    cut = len(output.encode('utf-8', errors='surrogateescape')) >= MAX_OUTPUT_BYTES
    # head closes the pipe at the cap; xargs can report its child dying of SIGPIPE.
    pipe_cut = cut and ('signal 13' in stderr or status.strip() == '141')
    if result.exit_code != 0 or not status or (status.strip() != '0' and not pipe_cut):
        raise ModelRetry(f'POSIX search failed: {stderr.strip() or result.stderr.strip() or result.exit_code}')
    results: list[_T] = []
    records, incomplete = _parse_records(output, listing=pattern is None)
    cut |= incomplete
    await prepare(records)
    for record in records:
        kept = await accept(record)
        if kept is not None:
            if len(results) >= limit:
                cut = True
                break
            results.append(kept)
    return results, cut, unreadable


def _split_unreadable(stderr: str) -> tuple[list[Unreadable], str]:
    """The files the search script reported it could not read or skipped, and the rest of `stderr`.

    Each report is a NUL-terminated record, so `stderr` is split at each NUL rather than searched for the
    prefix: a search would read the rest of `stderr` again from every prefix that no NUL follows.
    """
    *records, rest = stderr.split('\0')
    unreadable: list[Unreadable] = []
    others: list[str] = []
    for record in records:
        # The first prefix in the record starts the report; the path after it may hold either prefix.
        found = [(start, prefix) for prefix in _REASONS if (start := record.find(prefix)) >= 0]
        if not found:
            others.append(f'{record}\0')
            continue
        start, prefix = min(found)
        unreadable.append(Unreadable(record[start + len(prefix) :], _REASONS[prefix]))
        others.append(record[:start])
    return unreadable, ''.join(others) + rest


def _processing(
    pattern: str | None, *, literal: bool, ignore_case: bool, context: int, max_file_bytes: int | None
) -> str:
    """The command that reads the NUL-separated file list and prints a record per file, or per line `grep` prints."""
    # Carry the canonical path with each candidate, so a single search command can
    # authorize thousands of files without per-result sandbox round trips.
    canonical = realpath_snippet('continue')
    if pattern is None:
        return "xargs -0 sh -c 'for file do " + canonical + 'printf "%s\\0%s\\0" "$file" "$real"; done\' sh'
    flags = '-nIhF' if literal else '-nIhE'
    if ignore_case:
        flags += 'i'
    if context:
        flags += f' -C {context}'
    # A file over the limit is reported rather than grepped. The size is that of `$real`, the file `grep` reads
    # through a symlink too, and as an absolute path it can't read as an option to `find`.
    size_check = (
        ''
        if max_file_bytes is None
        else f'if [ -n "$(find "$real" -prune -size +{max_file_bytes}c -print 2>/dev/null)" ]; then '
        f'printf "{_TOO_LARGE}%s\\0" "$file" >&2; continue; fi; '
    )
    # Grep's 1 means no matches, while 2 (including an invalid ERE or a read error)
    # must not be turned into a plausible empty result by xargs or the output pipe.
    return (
        "xargs -0 sh -c 'tmp=$(mktemp) || exit 2; "
        # When head closes the pipe at the cap, remove the temp file, then die of SIGPIPE
        # again so xargs still reports the signal that marks the output as cut.
        'trap "rm -f -- \\"\\$tmp\\"; trap - PIPE; kill -PIPE \\$\\$" PIPE; '
        'pattern=$1; shift; for file do '
        + canonical
        + size_check
        + f'grep {flags} -e "$pattern" -- "$file" > "$tmp"; code=$?; '
        # A file grep cannot read is skipped and reported; any other error (an invalid ERE
        # fails on every file) still ends the search.
        'if [ "$code" -gt 1 ]; then if [ -r "$file" ] || [ ! -e "$file" ]; then rm -f -- "$tmp"; exit "$code"; fi; '
        f'printf "{_UNREADABLE}%s\\0" "$file" >&2; continue; fi; '
        # With -n, every output line is numbered except the `--` between context groups.
        'while IFS= read -r line; do [ "$line" = -- ] && continue; '
        'printf "%s\\0%s\\0%s\\n" "$file" "$real" "$line"; done < "$tmp"; '
        'done; rm -f -- "$tmp"\' sh ' + shlex.quote(pattern)
    )


def _parse_records(output: str, *, listing: bool) -> tuple[list[Record], bool]:
    records: list[Record] = []
    start = 0
    incomplete = False
    while (end := output.find('\0', start)) >= 0:
        path = output[start:end]
        real_end = output.find('\0', end + 1)
        if real_end < 0:
            incomplete = True
            break
        real_path = output[end + 1 : real_end]
        if listing:
            text = ''
            start = real_end + 1
        else:
            line_end = output.find('\n', real_end + 1)
            if line_end < 0:
                incomplete = True
                break
            text = output[real_end + 1 : line_end]
            start = line_end + 1
        if start - end > MAX_RECORD_BYTES:
            # Drop only the oversized record; later records are still complete.
            incomplete = True
            continue
        records.append(Record(path=path, text=text, real_path=real_path))
    return records, incomplete or start < len(output)
