"""`/memory import`: copy Claude Code's memory of this project into Pax's, after you approve the exact change.

Claude Code keeps a project's memory in `projects/<project>/memory/` under `CLAUDE_CONFIG_DIR` or `~/.claude`, where
`<project>` is the repository's path with every character but a letter or digit replaced by `-`. Only the folder for
the session's own project is read, so no other project's notes come in. Its `MEMORY.md` goes between two marker
headings in Pax's `MEMORY.md`, leaving Pax's own notes around it alone; every other file keeps its name. Running
it again shows what changed since and replaces the marked section and the copied files.

A file a repository ships can't approve this: Pax reads nothing from the repository, and approval is a `/command`,
which the model's tools never reach.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from pathlib import Path

import anyio.to_thread

from pydantic_ai_harness.memory import FileMemoryStore, Memory, MemoryConflictError
from pydantic_ai_pax.runtime import claude_code_sessions

BEGIN = '## From Claude Code memory'
"""The heading that opens the section of Pax's `MEMORY.md` holding Claude Code's."""
END = '## End of Claude Code memory'
"""The heading that closes it."""

INDEX = 'MEMORY.md'
MAX_CHARS: int = Memory.max_memory_size
"""The largest file imported: the `memory` plugin's `Memory` keeps its default limit, and reads and edits no more."""


def claude_folder(project: Path) -> Path:
    """Where Claude Code keeps the memory of the project at `project` by default.

    A memory folder Claude Code was configured to keep elsewhere is not found, and the preview says there is none.
    """
    return claude_code_sessions.home() / 'projects' / re.sub(r'[^a-zA-Z0-9]', '-', str(project)) / 'memory'


@dataclass(frozen=True, kw_only=True)
class Change:
    """One file of Pax's memory as the import leaves it."""

    name: str
    before: str | None
    """What the file holds now, `None` when it doesn't exist."""
    after: str


@dataclass(frozen=True, kw_only=True)
class Plan:
    """What `/memory import` showed, which `/memory import approve` writes as it was shown."""

    source: Path
    target: Path
    read: dict[str, str]
    """Each Claude Code file, by name, as it was read."""
    changes: tuple[Change, ...]
    unchanged: tuple[str, ...]
    skipped: tuple[str, ...]


def read_source(source: Path) -> tuple[dict[str, str], list[str]]:
    """The Markdown files directly in `source`, by name, and the ones left out with why. Blocking."""
    read: dict[str, str] = {}
    skipped: list[str] = []
    if not source.is_dir():
        return read, skipped
    for path in sorted(source.glob('*.md')):
        if path.is_symlink() or not path.is_file():
            # A link could point anywhere, including another project's memory.
            skipped.append(f'{path.name} (not a regular file)')
        elif path.name.startswith('.'):
            skipped.append(f'{path.name} (hidden)')
        else:
            try:
                text = path.read_text(encoding='utf-8')
            except (OSError, UnicodeDecodeError) as exc:
                skipped.append(f'{path.name} (unreadable: {type(exc).__name__})')
                continue
            if len(text) > MAX_CHARS:
                skipped.append(f'{path.name} (over {MAX_CHARS:,} characters)')
            else:
                read[path.name] = text
    return read, skipped


def with_section(current: str | None, index: str) -> str:
    """Pax's `MEMORY.md` with Claude Code's `index` between the marker headings, replacing an earlier import."""
    section = f'{BEGIN}\n\n{index.strip()}\n\n{END}\n'
    if not current:
        return section
    lines = current.splitlines(keepends=True)
    stripped = [line.rstrip('\r\n') for line in lines]
    # The last opening heading: one left without its closing heading got a new section after it, which is the one
    # to replace, so Pax's notes between the two stay.
    start = len(stripped) - 1 - stripped[::-1].index(BEGIN) if BEGIN in stripped else None
    if start is not None and END in stripped[start:]:
        end = start + stripped[start:].index(END)
        return ''.join(lines[:start]) + section + ''.join(lines[end + 1 :])
    return current.rstrip('\n') + '\n\n' + section


async def plan(*, source: Path, target: Path, store: FileMemoryStore, scope: str) -> Plan:
    """What importing `source` into the memory `scope` of `store` (whose files are in `target`) would change."""
    read, skipped = await anyio.to_thread.run_sync(read_source, source)
    changes: list[Change] = []
    unchanged: list[str] = []
    for name, text in read.items():
        try:
            current = await store.read(f'{scope}/{name}', max_chars=MAX_CHARS)
        except ValueError:
            # The store refuses names with characters a memory path can't hold, such as spaces.
            skipped.append(f"{name} (a name Pax memory can't hold)")
            continue
        if current is not None and current.truncated:
            skipped.append(f'{name} (the copy in Pax is over {MAX_CHARS:,} characters)')
            continue
        before = None if current is None else current.content
        after = with_section(before, text) if name == INDEX else text
        if len(after) > MAX_CHARS:
            # Past the limit, `Memory` could no longer read or edit the whole file, nor a later import.
            skipped.append(f'{name} (with the import, the copy in Pax would be over {MAX_CHARS:,} characters)')
        elif after == before:
            unchanged.append(name)
        else:
            changes.append(Change(name=name, before=before, after=after))
    return Plan(
        source=source,
        target=target,
        read=read,
        changes=tuple(changes),
        unchanged=tuple(unchanged),
        skipped=tuple(skipped),
    )


def preview(found: Plan) -> str:
    """The files the import reads and the diff it would write."""
    lines = [f'Claude Code memory: {found.source}', f"This project's Pax memory: {found.target}"]
    if not found.read and not found.skipped:
        lines.append('Nothing to import: no Markdown files there.')
        return '\n'.join(lines)
    lines.extend(f'  {"new" if change.before is None else "changed"}: {change.name}' for change in found.changes)
    lines.extend(f'  unchanged: {name}' for name in found.unchanged)
    lines.extend(f'  skipped: {reason}' for reason in found.skipped)
    for change in found.changes:
        lines.append('')
        lines.extend(
            line.rstrip('\n')
            for line in difflib.unified_diff(
                (change.before or '').splitlines(keepends=True),
                change.after.splitlines(keepends=True),
                fromfile=f'pax/{change.name}' if change.before is not None else '/dev/null',
                tofile=f'pax/{change.name}',
            )
        )
    lines.append('')
    if found.changes:
        lines.append('/memory import approve writes exactly this. Files only Pax has stay; nothing is deleted.')
    else:
        lines.append("Nothing to change: Pax's memory already holds this.")
    return '\n'.join(lines)


async def apply(found: Plan, *, store: FileMemoryStore, scope: str) -> str:
    """Write `found` if neither side changed since it was shown; otherwise refuse, so you see the new diff first."""
    read, _ = await anyio.to_thread.run_sync(read_source, found.source)
    if read != found.read:
        raise ValueError('Claude Code memory changed since the preview. Run /memory import to see it again.')
    versions: list[str | None] = []
    for change in found.changes:
        current = await store.read(f'{scope}/{change.name}', max_chars=MAX_CHARS)
        # A capped read of a file that grew past the limit can still equal the preview.
        grown = current is not None and current.truncated
        if grown or (None if current is None else current.content) != change.before:
            raise ValueError(
                f"Pax's {change.name} changed since the preview. Run /memory import to see it again. Nothing written."
            )
        versions.append(None if current is None else current.version)
    written: list[str] = []
    for change, version in zip(found.changes, versions):
        try:
            await store.write(f'{scope}/{change.name}', change.after, expected_version=version)
        except MemoryConflictError:
            done = f' Written already: {", ".join(written)}.' if written else ' Nothing written.'
            raise ValueError(
                f"Pax's {change.name} changed while importing. Run /memory import to see it again.{done}"
            ) from None
        written.append(change.name)
    return f'Imported {", ".join(written)} into {found.target}.'
