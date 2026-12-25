"""Run ripgrep inside the workspace and split its NUL-delimited output into records.

`rg` is invoked with `--null`, so every file path it prints ends in a NUL byte
and cannot be confused with the `:`/`-` separators of the match text that
follows it. The workspace returns a command's output whole, so the output is
cut inside the workspace at `MAX_OUTPUT_BYTES` (`head -c`) and records are then
streamed through the caller's `accept` filter until `limit` accepted records
have been collected; only kept records count towards the cap.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.workspaces import CommandResult, Workspace, WorkspaceOutputLimitError

from ._workspace_search import MAX_OUTPUT_BYTES, MAX_RECORD_BYTES, SEARCH_TIMEOUT

_SEPARATOR = '--\n'
"""What `rg` prints between non-adjacent context groups; carries no path and is dropped."""

_PREPARE_BATCH = 500
"""Records handed to `prepare` at once."""

_STATUS_PREFIX = '__harness_rg_status='
"""Prefix of the last stderr line, which carries `rg`'s own exit status past the `head` pipe."""

_MISSING = 127

_ERROR_STATUS = '2'

_UNREADABLE = re.compile(
    # The lookahead checks how the line ends once, so a line that cannot match fails there rather
    # than once for every way of splitting it at `: `; `\A` keeps a search from retrying it at each `rg: `.
    r'\Arg: (?=.*: [^:]+ \(os error \d+\)\Z)'
    r'(?P<path>.+?): (?:IO error for operation on .+?: )?(?P<reason>[^:]+?) \(os error \d+\)'
)
"""An error `rg` reports for one path it could not open, after which it carries on with the rest."""

_T = TypeVar('_T')


class RipgrepNotFoundError(Exception):
    """`rg` is not on the workspace's PATH; the caller serves the request without it."""


@dataclass(frozen=True)
class Unreadable:
    """A path the search could not read, and why; the rest of the search went on without it."""

    path: str
    """The path as the search printed it, relative to the directory it was run in."""
    reason: str
    """The operating system's reason, such as `Permission denied`."""


@dataclass(kw_only=True, frozen=True)
class Record:
    """One line of ripgrep output: the file it refers to, and the rest of the line."""

    path: str
    """The path as `rg` printed it, relative to the directory it was run in."""
    text: str
    """Empty for a file listing; otherwise `<line>:<text>` for a match or `<line>-<text>` for context."""
    real_path: str | None = None
    """POSIX search may supply the canonical path alongside each candidate."""


async def run_ripgrep(
    workspace: Workspace,
    arguments: Sequence[str],
    *,
    cwd: str,
    limit: int,
    listing: bool = False,
    accept: Callable[[Record], _T | None],
    prepare: Callable[[list[Record]], Awaitable[None]] | None = None,
    output_filter: str | None = None,
) -> tuple[list[_T], bool, list[Unreadable]]:
    """Run `rg --null` in `cwd` inside the workspace.

    Returns up to `limit` accepted records, whether more were cut, and the paths `rg` could not
    read. `accept` maps a record to what the caller keeps, or `None` to drop it; only kept records
    count towards `limit`. `listing` reads `--files` output, where each record is a bare path.
    `output_filter` is shell that `rg`'s output is piped through before it is cut, on POSIX only;
    it must write nothing to stderr, whose last line carries `rg`'s exit status.
    Raises `RipgrepNotFoundError` when `rg` is not on the workspace's PATH, and `ModelRetry` when it
    reports any other error (an invalid pattern, say), so the model can correct the call.
    """
    windows = workspace.platform == 'windows'
    # On Windows, `/` keeps the paths it prints in the form the rest of the search reads.
    argv = ['rg', '--null', '--color=never', *(['--path-separator', '/'] if windows else []), *arguments]
    if windows:
        output, output_cut, status, detail = await _run_windows(workspace, argv, cwd)
    else:
        output, output_cut, status, detail = await _run_posix(workspace, argv, cwd, output_filter)
    results: list[_T] = []
    records, truncated = _split_records(output, listing=listing, output_cut=output_cut)
    # Prepared a batch at a time, so a capped search stops preparing once it has enough.
    for offset in range(0, len(records), _PREPARE_BATCH):
        batch = records[offset : offset + _PREPARE_BATCH]
        if prepare is not None:
            await prepare(batch)
        if not _collect(batch, accept, results, limit):
            truncated = True
            break
    # `rg` exits 2 when a path could not be read but still searches the rest, so that is a
    # partial result; any other error line (an invalid pattern, say) fails the call.
    errors = [line for line in detail.split('\n') if line]
    unreadable = [Unreadable(m['path'], m['reason']) for line in errors if (m := _UNREADABLE.fullmatch(line))]
    partial = status == _ERROR_STATUS and len(unreadable) == len(errors) > 0
    # `rg` exits 1 for "no match"; a cut output makes `rg` see a closed pipe, which is not its error.
    if not truncated and not output_cut and status not in ('0', '1') and not partial:
        raise ModelRetry(f'ripgrep failed: {detail or f"exit code {status}"}')
    return results, truncated, unreadable


async def ripgrep_files_over(
    workspace: Workspace, filters: Sequence[str], targets: Sequence[str], *, cwd: str, max_bytes: int, limit: int
) -> tuple[list[Record], bool]:
    """The files `rg --files` lists with `filters` under `targets` that are over `max_bytes`, and if there may be more.

    POSIX only: `find` checks the size of each listed file in the same command, so only the paths over the limit
    come back. The list may be incomplete when the output was cut, when more than `limit` files are over the
    limit, or when the size check failed, which it marks with an empty record.
    """
    # With `./` in front, which `rg` keeps in the paths it prints, no path can read as an option to `find`.
    relative = [target if target.startswith(('.', '/')) else f'./{target}' for target in targets]
    size_check = f'[ $# -gt 0 ] || exit 0; exec find "$@" -prune -size +{max_bytes}c -print0'
    records, truncated, _ = await run_ripgrep(
        workspace,
        ['--files', '--sort', 'path', *filters, '--', *relative],
        cwd=cwd,
        limit=limit,
        listing=True,
        accept=lambda record: record,
        output_filter=f"xargs -0 sh -c {shlex.quote(size_check)} sh 2> /dev/null || printf '\\0'",
    )
    over = [record for record in records if record.path]
    return over, truncated or len(over) < len(records)


async def _run_posix(
    workspace: Workspace, argv: list[str], cwd: str, output_filter: str | None
) -> tuple[str, bool, str, str]:
    """Run `rg` in a shell: its output, cut at `MAX_OUTPUT_BYTES`, whether it was cut, its status, and its stderr."""
    stage = f' | {{ {output_filter}; }}' if output_filter else ''
    script = (
        f'cd {shlex.quote(cwd)} || exit\n'
        f'command -v rg > /dev/null 2>&1 || exit {_MISSING}\n'
        f'{{ {shlex.join(argv)}; echo "{_STATUS_PREFIX}$?" >&2; }}{stage} | head -c {MAX_OUTPUT_BYTES}'
    )
    result = await workspace.run(script, shell=True, timeout=SEARCH_TIMEOUT)
    status, detail = _exit_status(result)
    output = result.stdout
    return output, len(output.encode('utf-8', errors='surrogateescape')) >= MAX_OUTPUT_BYTES, status, detail


async def _run_windows(workspace: Workspace, argv: list[str], cwd: str) -> tuple[str, bool, str, str]:
    """Run `rg` without a shell: its output, whether it was cut, its exit status, and its stderr.

    Output past the workspace's own cap is cut there, rather than by `head -c`: up to that cap, about 10 MiB, it is
    kept whole, and past it only the workspace's preview of its start is, so a search that the caller filters
    heavily may return fewer matches than on POSIX. Either way, the result is marked as cut.
    """
    try:
        result = await workspace.run(argv, cwd=cwd, timeout=SEARCH_TIMEOUT)
    except WorkspaceOutputLimitError as error:
        return error.stdout, True, '0', ''
    return result.stdout, False, str(result.exit_code), result.stderr.strip()


def _exit_status(result: CommandResult) -> tuple[str, str]:
    """`rg`'s own exit status, from the last stderr line, and the stderr lines before it.

    Raises `RipgrepNotFoundError` when `rg` is not on the workspace's PATH, and `ModelRetry` when the
    script ended before `rg` could report its status.
    """
    stderr_lines = result.stderr.rstrip('\n').split('\n')
    status_line = stderr_lines[-1] if stderr_lines else ''
    detail = '\n'.join(stderr_lines[:-1]).strip()
    if result.exit_code == _MISSING or not status_line.startswith(_STATUS_PREFIX):
        if result.exit_code == _MISSING or 'not found' in result.stderr:
            raise RipgrepNotFoundError
        raise ModelRetry(f'ripgrep failed: {result.stderr.strip() or f"exit code {result.exit_code}"}')
    return status_line.removeprefix(_STATUS_PREFIX), detail


def _split_records(output: str, *, listing: bool, output_cut: bool) -> tuple[list[Record], bool]:
    """The records in `rg` output, without the separators between context groups, and whether any were cut."""
    records: list[Record] = []
    terminator = '\0' if listing else '\n'
    start = 0
    while (end := output.find(terminator, start)) >= 0:
        line, start = output[start : end + 1], end + 1
        if len(line) > MAX_RECORD_BYTES:
            return records, True
        if line == _SEPARATOR:
            continue
        records.append(_record(line, listing=listing))
    # Anything left is a record without its terminator: cut off by the output cap, or one
    # too long to keep, which a well-formed `rg` listing never prints.
    return records, output_cut or len(output) - start > MAX_RECORD_BYTES


def _collect(batch: list[Record], accept: Callable[[Record], _T | None], results: list[_T], limit: int) -> bool:
    """Append what `accept` keeps from `batch` to `results`; `False` once one more than `limit` was kept."""
    for record in batch:
        kept = accept(record)
        if kept is not None:
            if len(results) >= limit:
                return False
            results.append(kept)
    return True


def _record(line: str, *, listing: bool) -> Record:
    if listing:
        return Record(path=line[:-1], text='')
    path, _, text = line.rstrip('\n').partition('\0')
    return Record(path=path, text=text)
