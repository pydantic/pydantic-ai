"""Walk-up discovery, dedup, precedence, and rendering of instruction files."""

from __future__ import annotations

import hashlib
import html
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic_ai._framing import neutralize_tags
from pydantic_ai._utils import is_str_dict
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import Authority
from pydantic_ai.workspaces import Workspace
from pydantic_ai_harness._workspace import stat_or_none, workspace_path

# TODO: switch to `wrap()` from the public `pydantic_ai.framing` module once it lands (#10957), registering
# `context-file` as a framing tag there.
# The `<` of an opening or closing `context-file` tag, in any case, with whitespace around the `/`, carrying
# attributes, or cut off at the end of the content, where the frame's own end tag would complete it; a longer tag
# name is left alone. Core's own framing tags are left to `neutralize_tags`.
_CONTEXT_FILE_TAG_OPENER = re.compile(r'<(?=\s*(?:/\s*)?context-file(?=[\s/>]|$))', re.IGNORECASE)


@dataclass(frozen=True)
class ContextSource:
    """An extra instruction file or directory Strategy 1 loads alongside the walk-up."""

    path: str | Path
    """Workspace path to an instruction file or a directory holding one; relative paths resolve against the working directory."""

    position: Literal['before', 'after'] = 'before'
    """Load `'before'` the walk-up (lower precedence, as for user-global files) or `'after'` it (higher precedence, as for sub-repositories)."""

    def __post_init__(self) -> None:
        if self.position not in ('before', 'after'):
            raise UserError(f"`ContextSource.position` must be 'before' or 'after', not {self.position!r}.")


@dataclass(frozen=True)
class ContextFile:
    """A single instruction file discovered during walk-up or nested traversal."""

    directory: Path
    """The directory the file was found in."""

    path: Path
    """The file's path, named after its target when it is a symlink to a file in the same directory."""

    content: str
    """The file's text content."""


@dataclass(frozen=True)
class LoadedContextFile:
    """An autoloaded instruction file paired with its resolved authority and whether it came from the walk-up."""

    file: ContextFile
    authority: Authority
    from_walk_up: bool


def coerce_context_source(source: object) -> ContextSource:
    """Coerce a bare path, `ContextSource`, or agent-spec mapping into a `ContextSource`."""
    if isinstance(source, ContextSource):
        return source
    if isinstance(source, (str, Path)):
        return ContextSource(source)
    if (
        is_str_dict(source)
        and set(source) <= {'path', 'position'}
        and isinstance(raw_path := source.get('path'), (str, Path))
    ):
        position = source.get('position', 'before')
        if position in ('before', 'after'):
            return ContextSource(raw_path, position=position)
        raise UserError(f"`ContextSource.position` must be 'before' or 'after', not {position!r}.")
    raise UserError(f'`RepoContext.extra_sources` entries must be paths or `ContextSource`s, not {source!r}.')


def directories_up_to(directory: Path, top: Path | None) -> list[Path]:
    """`directory` and each of its ancestors up to `top` inclusive, ancestor-first.

    When `top` is `None`, or is not an ancestor of `directory`, only `directory` is
    returned. The walk-up scans these with `top` as the home directory, and nested
    traversal with `top` as the working directory. The workspace backend handles
    filesystem path behavior.
    """
    if top is None:
        return [directory]
    chain: list[Path] = [directory]
    if directory != top:
        for parent in directory.parents:
            chain.append(parent)
            if parent == top:
                break
        else:
            return [directory]
    return list(reversed(chain))


async def find_root(workspace: Workspace, working_dir: Path, markers: Sequence[str]) -> Path | None:
    """The nearest of `working_dir` and its ancestors that contains an entry named in `markers`, or `None`.

    An entry of any kind counts, so a linked worktree's `.git` file marks its root like a `.git` directory.
    """
    for directory in (working_dir, *working_dir.parents):
        for marker in markers:
            if await workspace.exists(str(directory / marker)):
                return directory
    return None


_INSTRUCTION_NAMES = frozenset({'AGENTS.md', 'CLAUDE.md'})
"""Names a symlinked instruction file may point to whatever `filenames` holds, so `CLAUDE.md -> AGENTS.md` keeps
loading when only `CLAUDE.md` is configured."""


async def _real_file(
    workspace: Workspace,
    directory: Path,
    filename: str,
    filenames: Sequence[str],
    *,
    autoload_symlink_roots: Sequence[Path] = (),
) -> tuple[Path, Path] | None:
    """Return the resolved read/dedup target and display path of an authorized instruction file.

    The file must resolve inside `directory`, so a linked directory in a `filename` such as
    `.github/copilot-instructions.md` cannot reach outside it. A same-directory link such as
    `CLAUDE.md -> AGENTS.md` is labeled by its target's name. Its target must itself be an instruction file,
    named in `filenames` or one of `AGENTS.md` and `CLAUDE.md`: a repository's `AGENTS.md -> .env` would
    otherwise send a file the file tools may deny to the model.
    """
    path = directory / filename
    text = str(path)
    entry = await stat_or_none(workspace, text)
    if entry is None or entry.is_dir:
        return None
    real = Path(await workspace.realpath(text))
    real_parent = Path(await workspace.realpath(str(path.parent)))
    if real.parent == real_parent and (
        path.parent == directory or real_parent.is_relative_to(await workspace.realpath(str(directory)))
    ):
        if real.name != path.name and real.name not in filenames and real.name not in _INSTRUCTION_NAMES:
            return None
        return real, path.parent / real.name
    # External targets require explicit authorization; their entry directory still defines their scope.
    if any(real.is_relative_to(root) for root in autoload_symlink_roots):
        return real, path
    return None


@dataclass(frozen=True)
class ResolvedExtraSource:
    """One existing, accepted extra source resolved before reading its bytes."""

    target: Path
    label: Path
    directory: Path
    source_path: Path
    position: Literal['before', 'after']
    is_dir_source: bool
    requires_operator_authority: bool = False


def _is_authorized_extra_file_target(
    resolved: Path,
    target: Path,
    real_parent: Path,
    filenames: Sequence[str],
    autoload_symlink_roots: Sequence[Path],
) -> bool:
    """Whether a file extra source is safe to read even below `'operator'` authority."""
    if target.parent == real_parent:
        return target.name == resolved.name or target.name in filenames or target.name in _INSTRUCTION_NAMES
    return any(target.is_relative_to(root) for root in autoload_symlink_roots)


async def resolve_extra_sources(
    workspace: Workspace,
    working_dir: Path,
    extra_sources: Sequence[ContextSource],
    filenames: Sequence[str],
    *,
    autoload_symlink_roots: Sequence[Path] = (),
) -> list[ResolvedExtraSource]:
    """Resolve every existing, accepted extra source once, before authority checks and reads."""
    if not extra_sources:
        return []
    real_working_dir: Path | None = None
    resolved_sources: list[ResolvedExtraSource] = []
    for source in extra_sources:
        resolved = Path(await workspace.resolve(workspace_path(Path(source.path))))
        entry = await stat_or_none(workspace, str(resolved))
        if entry is None:
            continue
        if entry.is_dir:
            candidate = await _dir_context_file(workspace, resolved, filenames, autoload_symlink_roots)
            if candidate is None:
                continue
            target, label = candidate
            resolved_sources.append(
                ResolvedExtraSource(
                    target=target,
                    label=label,
                    directory=resolved,
                    source_path=resolved,
                    position=source.position,
                    is_dir_source=True,
                )
            )
            continue
        target = Path(await workspace.realpath(str(resolved)))
        if real_working_dir is None:
            real_working_dir = Path(await workspace.realpath(str(working_dir)))
        real_parent = Path(await workspace.realpath(str(resolved.parent)))
        if (resolved.is_relative_to(working_dir) or real_parent.is_relative_to(real_working_dir)) and (
            not target.is_relative_to(real_working_dir)
            and not any(target.is_relative_to(root) for root in autoload_symlink_roots)
        ):
            continue
        requires_operator_authority = not _is_authorized_extra_file_target(
            resolved, target, real_parent, filenames, autoload_symlink_roots
        )
        resolved_sources.append(
            ResolvedExtraSource(
                target=target,
                label=resolved,
                directory=resolved.parent,
                source_path=resolved,
                position=source.position,
                is_dir_source=False,
                requires_operator_authority=requires_operator_authority,
            )
        )
    return resolved_sources


async def _record_candidate(
    workspace: Workspace,
    target: Path,
    label: Path,
    directory: Path,
    *,
    from_walk_up: bool,
    level: Authority,
    seen_paths: set[tuple[Authority, Path]],
    seen_hashes: set[tuple[Authority, str]],
    found: list[LoadedContextFile],
) -> None:
    if (level, target) in seen_paths:
        return
    content = (await workspace.read_bytes(str(target))).decode('utf-8', errors='replace')
    digest = hashlib.sha256(content.encode('utf-8')).hexdigest()
    if (level, digest) in seen_hashes:
        return
    seen_paths.add((level, target))
    seen_hashes.add((level, digest))
    found.append(
        LoadedContextFile(
            file=ContextFile(directory=directory, path=label, content=content),
            authority=level,
            from_walk_up=from_walk_up,
        )
    )


async def _collect_resolved_extras(
    workspace: Workspace,
    resolved_extras: Sequence[ResolvedExtraSource],
    position: Literal['before', 'after'],
    *,
    authority_of: Callable[[Path], Awaitable[Authority]] | None,
    seen_paths: set[tuple[Authority, Path]],
    seen_hashes: set[tuple[Authority, str]],
    found: list[LoadedContextFile],
    loaded_extra_dirs: set[str],
    accepted_sources: list[ContextSource],
) -> None:
    for extra in resolved_extras:
        if extra.position != position:
            continue
        level: Authority = 'operator' if authority_of is None else await authority_of(extra.label)
        if extra.requires_operator_authority and level != 'operator':
            continue
        accepted_sources.append(ContextSource(extra.source_path.as_posix(), position=extra.position))
        if extra.is_dir_source:
            loaded_extra_dirs.add(str(extra.directory))
        await _record_candidate(
            workspace,
            extra.target,
            extra.label,
            extra.directory,
            from_walk_up=False,
            level=level,
            seen_paths=seen_paths,
            seen_hashes=seen_hashes,
            found=found,
        )


async def discover_autoload_files(
    workspace: Workspace,
    working_dir: Path,
    home_dir: Path | None,
    filenames: Sequence[str],
    *,
    resolved_extras: Sequence[ResolvedExtraSource] = (),
    include_walk_up: bool = True,
    autoload_symlink_roots: Sequence[Path] = (),
    authority_of: Callable[[Path], Awaitable[Authority]] | None = None,
) -> tuple[list[LoadedContextFile], set[str], list[ContextSource]]:
    """Collect autoloaded instruction files in precedence order: `'before'` extras, walk-up, then `'after'` extras.

    Returns the deduped files with their resolved authorities, the stringified directories of directory extra
    sources that contributed a file (so Strategy 3 does not repeat them), and the accepted resolved extra sources.
    """
    seen_paths: set[tuple[Authority, Path]] = set()
    seen_hashes: set[tuple[Authority, str]] = set()
    found: list[LoadedContextFile] = []
    loaded_extra_dirs: set[str] = set()
    accepted_sources: list[ContextSource] = []
    await _collect_resolved_extras(
        workspace,
        resolved_extras,
        'before',
        authority_of=authority_of,
        seen_paths=seen_paths,
        seen_hashes=seen_hashes,
        found=found,
        loaded_extra_dirs=loaded_extra_dirs,
        accepted_sources=accepted_sources,
    )
    if include_walk_up:
        for directory in directories_up_to(working_dir, home_dir):
            candidate = await _dir_context_file(workspace, directory, filenames, autoload_symlink_roots)
            if candidate is None:
                continue
            target, label = candidate
            level: Authority = 'operator' if authority_of is None else await authority_of(label)
            await _record_candidate(
                workspace,
                target,
                label,
                directory,
                from_walk_up=True,
                level=level,
                seen_paths=seen_paths,
                seen_hashes=seen_hashes,
                found=found,
            )
    await _collect_resolved_extras(
        workspace,
        resolved_extras,
        'after',
        authority_of=authority_of,
        seen_paths=seen_paths,
        seen_hashes=seen_hashes,
        found=found,
        loaded_extra_dirs=loaded_extra_dirs,
        accepted_sources=accepted_sources,
    )
    return found, loaded_extra_dirs, accepted_sources


async def discover_instruction_files(
    workspace: Workspace,
    workspace_dir: Path,
    home_dir: Path | None,
    filenames: Sequence[str],
    *,
    autoload_symlink_roots: Sequence[Path] = (),
    authority_of: Callable[[Path], Awaitable[Authority]] | None = None,
) -> list[ContextFile]:
    """Collect one instruction file per directory from `home_dir` down to `workspace_dir`.

    Precedence is ancestor-first, workspace-last: the broadest context comes first and the
    most specific (closest to the model's recency window) comes last. Each directory contributes the first of
    `filenames` that exists there and is an accepted file or link.

    Files are deduped by resolved target and content hash, so an ancestor file with the same content as an
    earlier one loads once. Same-directory links use the target's name. External targets must be beneath a
    resolved `autoload_symlink_roots` path and keep the scanned entry's name.

    With `authority_of`, files are only deduped against files at the same level, so a copy at a lower
    [authority][pydantic_ai.workspaces.Workspace.authority_of] can't drop a higher one from the result.
    """
    loaded, _, _ = await discover_autoload_files(
        workspace,
        workspace_dir,
        home_dir,
        filenames,
        autoload_symlink_roots=autoload_symlink_roots,
        authority_of=authority_of,
    )
    return [item.file for item in loaded]


async def _dir_context_file(
    workspace: Workspace, directory: Path, filenames: Sequence[str], autoload_symlink_roots: Sequence[Path] = ()
) -> tuple[Path, Path] | None:
    """The resolved target and label of the first of `filenames` in `directory` that `_real_file` accepts."""
    for filename in filenames:
        candidate = await _real_file(
            workspace, directory, filename, filenames, autoload_symlink_roots=autoload_symlink_roots
        )
        if candidate is not None:
            return candidate
    return None


async def dir_context_file_path(workspace: Workspace, directory: Path, filenames: Sequence[str]) -> Path | None:
    """Return the path of the first existing instruction file in `directory`, without reading it."""
    candidate = await _dir_context_file(workspace, directory, filenames)
    return None if candidate is None else candidate[1]


async def find_dir_context_file(workspace: Workspace, directory: Path, filenames: Sequence[str]) -> ContextFile | None:
    """Return the first existing instruction file in `directory`, or `None`."""
    path = await dir_context_file_path(workspace, directory, filenames)
    if path is None:
        return None
    content = (await workspace.read_bytes(str(path))).decode('utf-8', errors='replace')
    return ContextFile(directory=directory, path=path, content=content)


def render_context_file(file: ContextFile, *, label: str) -> str:
    """Render one file as a labeled block.

    The file and its path come from the repository, so neither can end the block: the `<` of every
    opening or closing `context-file` tag and of every framing tag core writes (`<system>`, `<pyai:context>`,
    `<pyai:tool_result>` and the rest) is escaped as `&lt;`, and the label is attribute-escaped. Everything
    else goes in as written.

    The closing tag sits on its own line, so the content's trailing line terminators go: keeping them
    would put a blank line before the tag for every file that ends the way a text file should. Only the
    terminators -- trailing spaces and tabs stay, being a hard line break in Markdown.
    """
    content = _CONTEXT_FILE_TAG_OPENER.sub('&lt;', neutralize_tags(file.content.rstrip('\r\n')))
    return f'<context-file path="{html.escape(label)}">\n{content}\n</context-file>'


def context_file_part_content(file: ContextFile) -> str:
    """A nested file's text as a `ContextFilePart` holds it: as written, without trailing line terminators.

    Pydantic AI sends a data part's content byte for byte: text in it that opens or closes the `<context_file>` frame, or
    looks like one of the application's frames, gets a note saying the file's author wrote it.
    """
    return file.content.rstrip('\r\n')


def render_context_files(files: Sequence[ContextFile], *, relative_to: Path) -> str:
    """Render discovered files as labeled blocks in precedence order."""
    blocks = [render_context_file(file, label=context_file_label(file.path, relative_to)) for file in files]
    return '\n\n'.join(blocks)


def context_file_label(path: Path, relative_to: Path) -> str:
    """A stable display label: relative to `relative_to`, with `..` steps for a file in one of its ancestors.

    An ancestor's file is labeled `../AGENTS.md` rather than by its absolute path, so the label doesn't
    carry the host's directory layout into the instructions or vary between machines.
    """
    if path.is_relative_to(relative_to):
        return path.relative_to(relative_to).as_posix()
    if relative_to.is_relative_to(path.parent):
        return '../' * len(relative_to.relative_to(path.parent).parts) + path.name
    return path.as_posix()
