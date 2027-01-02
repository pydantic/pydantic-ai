"""Walk-up discovery, dedup, precedence, and rendering of instruction files."""

from __future__ import annotations

import hashlib
import html
import re
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic_ai._utils import is_str_dict
from pydantic_ai.exceptions import UserError
from pydantic_ai.framing import neutralize_tags
from pydantic_ai.messages import Authority
from pydantic_ai.workspaces import Workspace
from pydantic_ai_harness._workspace import stat_or_none, workspace_path
from pydantic_ai_harness.repo_context._load_once import LoadOnceWorkspace, Question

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

    label: str | None = None
    """Optional display label shown in `<context-file path="...">` and `AgentContextInventory.loaded_files`.

    When omitted, files inside the working directory or its ancestors use relative paths, and other
    external files use `extra:<parent>/<name>` (or `extra:<name>` at the filesystem root) so host
    usernames and layouts never leak and labels cannot be mistaken for workspace paths.
    """

    def __post_init__(self) -> None:
        if self.position not in ('before', 'after'):
            raise UserError(f"`ContextSource.position` must be 'before' or 'after', not {self.position!r}.")
        if self.label is not None and not self.label.strip():
            raise UserError('`ContextSource.label` must be a non-empty string when provided.')


@dataclass(frozen=True)
class ContextFile:
    """A single instruction file discovered during walk-up or nested traversal."""

    directory: Path
    """The directory the file was found in."""

    path: Path
    """The file's path, named after its target when it is a symlink to a file in the same directory."""

    content: str
    """The file's text content."""

    real_path: Path | None = None
    """Where `content` was read from, after links: the file whose authority counts, not the path a link names."""


@dataclass(frozen=True)
class LoadedContextFile:
    """An autoloaded instruction file paired with its resolved authority, source section, and display label."""

    file: ContextFile
    authority: Authority
    source: Literal['before', 'walk_up', 'after']
    label: str


def coerce_context_source(source: object) -> ContextSource:
    """Coerce a bare path, `ContextSource`, or agent-spec mapping into a `ContextSource`."""
    if isinstance(source, ContextSource):
        return source
    if isinstance(source, (str, Path)):
        return ContextSource(source)
    if (
        is_str_dict(source)
        and set(source) <= {'path', 'position', 'label'}
        and isinstance(source.get('path'), (str, Path))
        and (source.get('label') is None or isinstance(source.get('label'), str))
    ):
        return ContextSource(**source)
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


def file_questions(path: Path) -> list[Question]:
    """What `_real_file` asks about an instruction file at `path`, if there is one."""
    return [('stat', str(path)), ('realpath', str(path)), ('realpath', str(path.parent))]


async def look_ahead_for_files(
    workspace: LoadOnceWorkspace,
    directories: Sequence[Path],
    extra_sources: Sequence[str | Path | ContextSource],
    filenames: Sequence[str],
) -> None:
    """Ask side by side what finding the instruction files of `extra_sources` and `directories` takes.

    The `stat` of each extra source already has its answer. A directory's next filename is only asked about when
    it has no file with an earlier one, as the load does.
    """
    questions: list[Question] = []
    pending: list[Path] = []
    for source in extra_sources:
        path = await extra_source_path(workspace, source)
        if workspace.has_dir(str(path)):
            pending.append(path)
        elif not workspace.lacks_file(str(path)):
            questions += file_questions(path)
    pending += directories
    for filename in filenames:
        for directory in pending:
            questions += file_questions(directory / filename)
        await workspace.ask_together(questions)
        questions = []
        pending = [directory for directory in pending if workspace.lacks_file(str(directory / filename))]


@dataclass(frozen=True)
class ResolvedExtraSource:
    """One existing, accepted extra source resolved before reading its bytes."""

    target: Path
    label: Path
    directory: Path
    source_path: Path
    position: Literal['before', 'after']
    is_dir_source: bool
    display_label: str | None = None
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


async def _resolve_dir_extra_source(
    workspace: Workspace,
    resolved: Path,
    source: ContextSource,
    filenames: Sequence[str],
    autoload_symlink_roots: Sequence[Path],
) -> ResolvedExtraSource | None:
    candidate = await _dir_context_file(workspace, resolved, filenames, autoload_symlink_roots)
    if candidate is None:
        return None
    target, label = candidate
    dir_display_label = f'{source.label.rstrip("/")}/{label.name}' if source.label is not None else None
    return ResolvedExtraSource(
        target=target,
        label=label,
        directory=resolved,
        source_path=resolved,
        position=source.position,
        is_dir_source=True,
        display_label=dir_display_label,
    )


async def extra_source_path(workspace: Workspace, source: str | Path | ContextSource) -> Path:
    """Where `source` is in the workspace, before links are followed."""
    return Path(await workspace.resolve(workspace_path(Path(coerce_context_source(source).path))))


async def resolve_extra_sources(
    workspace: Workspace,
    working_dir: Path,
    extra_sources: Sequence[str | Path | ContextSource],
    filenames: Sequence[str],
    *,
    autoload_symlink_roots: Sequence[Path] = (),
) -> list[ResolvedExtraSource]:
    """Resolve every existing, accepted extra source once, before authority checks and reads."""
    if not extra_sources:
        return []
    real_working_dir: Path | None = None
    resolved_sources: list[ResolvedExtraSource] = []
    for raw_source in extra_sources:
        source = coerce_context_source(raw_source)
        resolved = await extra_source_path(workspace, source)
        entry = await stat_or_none(workspace, str(resolved))
        if entry is None:
            continue
        if entry.is_dir:
            resolved_dir = await _resolve_dir_extra_source(
                workspace, resolved, source, filenames, autoload_symlink_roots
            )
            if resolved_dir is not None:
                resolved_sources.append(resolved_dir)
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
                display_label=source.label,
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
    source: Literal['before', 'walk_up', 'after'],
    display_label: str,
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
            source=source,
            label=display_label,
        )
    )


def _extra_source_label(extra: ResolvedExtraSource, working_dir: Path) -> str:
    """Stable display label for an extra source that avoids leaking host paths or colliding with repo paths."""
    if extra.display_label is not None:
        return extra.display_label
    path = extra.label
    if path.is_relative_to(working_dir) or working_dir.is_relative_to(path.parent):
        return context_file_label(path, working_dir)
    tail = f'{path.parent.name}/{path.name}' if path.parent.name else path.name
    return f'extra:{tail}'


async def _collect_resolved_extras(
    workspace: Workspace,
    working_dir: Path,
    resolved_extras: Sequence[ResolvedExtraSource],
    position: Literal['before', 'after'],
    *,
    authority_of: Callable[[Path], Awaitable[Authority]] | None,
    seen_paths: set[tuple[Authority, Path]],
    seen_hashes: set[tuple[Authority, str]],
    found: list[LoadedContextFile],
    loaded_extra_dirs: set[str],
) -> None:
    for extra in resolved_extras:
        if extra.position != position:
            continue
        level: Authority = 'operator' if authority_of is None else await authority_of(extra.label)
        if extra.requires_operator_authority and level != 'operator':
            continue
        if extra.is_dir_source:
            loaded_extra_dirs.add(str(extra.directory))
        display_label = _extra_source_label(extra, working_dir)
        await _record_candidate(
            workspace,
            extra.target,
            extra.label,
            extra.directory,
            source=position,
            display_label=display_label,
            level=level,
            seen_paths=seen_paths,
            seen_hashes=seen_hashes,
            found=found,
        )


async def _look_ahead_for_contents(
    workspace: LoadOnceWorkspace,
    directories: Sequence[Path],
    filenames: Sequence[str],
    resolved_extras: Sequence[ResolvedExtraSource],
    autoload_symlink_roots: Sequence[Path],
    exclude_files: Collection[Path],
) -> None:
    """Read side by side the files the load is sure to read.

    Each is a target that following the file's links accepted, so a link to a file the load refuses is never read. An
    extra source that needs `'operator'` authority is left to the load, which reads it once it knows the level.
    """
    targets = [extra.target for extra in resolved_extras if not extra.requires_operator_authority]
    for directory in directories:
        try:
            candidate = await _dir_context_file(workspace, directory, filenames, autoload_symlink_roots, exclude_files)
        except Exception as error:
            if workspace.ends_run(error):
                raise
            # The load meets the same kept error once it has read the files before it.
            break
        if candidate is not None:
            targets.append(candidate[0])
    await workspace.ask_together([('read_bytes', str(target)) for target in targets])


async def discover_autoload_files(
    workspace: Workspace,
    working_dir: Path,
    home_dir: Path | None,
    filenames: Sequence[str],
    *,
    resolved_extras: Sequence[ResolvedExtraSource] = (),
    autoload_symlink_roots: Sequence[Path] = (),
    authority_of: Callable[[Path], Awaitable[Authority]] | None = None,
    exclude_files: Collection[Path] = (),
) -> tuple[list[LoadedContextFile], set[str]]:
    """Collect autoloaded instruction files in precedence order: `'before'` extras, walk-up, then `'after'` extras.

    Returns the deduped files with their resolved authorities and the stringified directories of directory extra
    sources that contributed a file (so Strategy 3 does not repeat them).
    """
    seen_paths: set[tuple[Authority, Path]] = set()
    seen_hashes: set[tuple[Authority, str]] = set()
    found: list[LoadedContextFile] = []
    loaded_extra_dirs: set[str] = set()
    directories = directories_up_to(working_dir, home_dir)
    if isinstance(workspace, LoadOnceWorkspace) and workspace.looks_ahead:
        await _look_ahead_for_contents(
            workspace, directories, filenames, resolved_extras, autoload_symlink_roots, exclude_files
        )
    await _collect_resolved_extras(
        workspace,
        working_dir,
        resolved_extras,
        'before',
        authority_of=authority_of,
        seen_paths=seen_paths,
        seen_hashes=seen_hashes,
        found=found,
        loaded_extra_dirs=loaded_extra_dirs,
    )
    for directory in directories:
        candidate = await _dir_context_file(workspace, directory, filenames, autoload_symlink_roots, exclude_files)
        if candidate is None:
            continue
        target, label = candidate
        level: Authority = 'operator' if authority_of is None else await authority_of(label)
        await _record_candidate(
            workspace,
            target,
            label,
            directory,
            source='walk_up',
            display_label=context_file_label(label, working_dir),
            level=level,
            seen_paths=seen_paths,
            seen_hashes=seen_hashes,
            found=found,
        )
    await _collect_resolved_extras(
        workspace,
        working_dir,
        resolved_extras,
        'after',
        authority_of=authority_of,
        seen_paths=seen_paths,
        seen_hashes=seen_hashes,
        found=found,
        loaded_extra_dirs=loaded_extra_dirs,
    )
    return found, loaded_extra_dirs


async def _dir_context_file(
    workspace: Workspace,
    directory: Path,
    filenames: Sequence[str],
    autoload_symlink_roots: Sequence[Path] = (),
    exclude: Collection[Path] = (),
) -> tuple[Path, Path] | None:
    """The resolved target and label of the first of `filenames` in `directory` that `_real_file` accepts.

    A file whose resolved target is in `exclude` counts as absent.
    """
    for filename in filenames:
        candidate = await _real_file(
            workspace, directory, filename, filenames, autoload_symlink_roots=autoload_symlink_roots
        )
        if candidate is not None and candidate[0] not in exclude:
            return candidate
    return None


async def dir_context_file_path(
    workspace: Workspace, directory: Path, filenames: Sequence[str], exclude: Collection[Path] = ()
) -> Path | None:
    """Return the path of the first existing instruction file in `directory` not in `exclude`, without reading it."""
    candidate = await _dir_context_file(workspace, directory, filenames, exclude=exclude)
    return None if candidate is None else candidate[1]


async def find_dir_context_file(
    workspace: Workspace, directory: Path, filenames: Sequence[str], exclude: Collection[Path] = ()
) -> ContextFile | None:
    """Return the first existing instruction file in `directory` not in `exclude`, or `None`."""
    candidate = await _dir_context_file(workspace, directory, filenames, exclude=exclude)
    if candidate is None:
        return None
    target, path = candidate
    # Resolved once, and read from there, so the bytes and the authority checked for them are of the same file even when
    # a link on the way is retargeted afterwards.
    real = Path(await workspace.realpath(str(target)))
    content = (await workspace.read_bytes(str(real))).decode('utf-8', errors='replace')
    return ContextFile(directory=directory, path=path, content=content, real_path=real)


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

    Pydantic AI sends a data part's content byte for byte: text in it that opens or closes its `<pyai:data>` frame, or
    looks like one of the application's frames, gets a note saying the file's author wrote it.
    """
    return file.content.rstrip('\r\n')


def context_file_label(path: Path, relative_to: Path) -> str:
    """A stable display label: relative to `relative_to`, with `..` steps for a file in one of its ancestors.

    An ancestor's file is labeled `../AGENTS.md` rather than by its absolute path, so the label doesn't
    carry the host's directory layout into the instructions or vary between machines.
    """
    if path.is_relative_to(relative_to):
        return path.relative_to(relative_to).as_posix()
    assert relative_to.is_relative_to(path.parent), f'{path} is neither under nor an ancestor file of {relative_to}'
    return '../' * len(relative_to.relative_to(path.parent).parts) + path.name
