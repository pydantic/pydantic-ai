"""Apply launch-folder trust to agent and run workspaces."""

import os
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from copy import copy as shallow_copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generic, TypeVar, cast

from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentCapability,
    CombinedCapability,
    LocalWorkspace,
    WrapperCapability,
)
from pydantic_ai.messages import Authority
from pydantic_ai_pax.runtime.workspace_trust import works_in

DepsT = TypeVar('DepsT')


def resolved_path(path: Path) -> Path | None:
    """`path` resolved; `None` when it cannot be, as for a symlink loop before Python 3.13."""
    resolved = None
    with suppress(OSError, RuntimeError):
        resolved = path.resolve()
    return resolved


def lower_local_workspace(
    own: LocalWorkspace[DepsT],
    folder: Path,
    *,
    authority: Authority,
    path_authority: Mapping[str, Authority] | None = None,
    apply_pax_paths: bool = False,
) -> LocalWorkspace[DepsT]:
    """A copy of `own` at `authority` with its folder grants capped, leaving `own` untouched."""
    own_root = Path(os.path.normpath(own.working_dir))
    own_paths = _absolute(own.path_authority, own_root)
    capped_own = _cap_own_path_authority(own_paths, own_root=own_root, folder=folder, authority=authority)
    paths: dict[str, Authority] = (
        {**_capped(_absolute(path_authority, folder), capped_own), **capped_own} if apply_pax_paths else capped_own
    )
    # A copy, not `replace`, which would drop a `with_authority` ceiling.
    promoted = shallow_copy(own)
    promoted.authority = authority
    promoted.path_authority = paths or None
    promoted.__post_init__()
    return promoted


def _within_folder(
    written: Path, target: Path | None, own_real: Path, folder_real: Path, roots: Sequence[Path]
) -> bool:
    return (
        target is None
        or target.is_relative_to(own_real)
        or target.is_relative_to(folder_real)
        or any(written.is_relative_to(root) for root in roots)
    )


def _contains_folder(written: Path, target: Path, own_real: Path, folder_real: Path, roots: Sequence[Path]) -> bool:
    return (
        own_real.is_relative_to(target)
        or folder_real.is_relative_to(target)
        or any(root.is_relative_to(written) for root in roots)
    )


def _cap_own_path_authority(
    own_paths: Mapping[str, Authority], *, own_root: Path, folder: Path, authority: Authority
) -> dict[str, Authority]:
    """Cap `own_paths` entries inside or containing the untrusted folder at `authority`, keeping `'none'` and outside grants."""
    if not own_paths or authority == 'operator':
        return dict(own_paths)
    folder_norm = Path(os.path.normpath(folder))
    own_real = resolved_path(own_root) or own_root
    folder_real = resolved_path(folder_norm) or folder_norm
    roots = tuple(dict.fromkeys((own_root, own_real, folder_norm, folder_real)))
    capped: dict[str, Authority] = {}
    has_elevating_ancestor = False
    for path, level in own_paths.items():
        written = Path(path)
        target = resolved_path(written)
        if _within_folder(written, target, own_real, folder_real, roots):
            capped[path] = min(level, authority, key=_RANK.__getitem__)
            continue
        capped[path] = level
        if (
            target is not None
            and _RANK[level] > _RANK[authority]
            and _contains_folder(written, target, own_real, folder_real, roots)
        ):
            has_elevating_ancestor = True
    if has_elevating_ancestor:
        # Cap each root spelling so an ancestor grant such as `'~'` cannot elevate the untrusted folder,
        # without raising a folder already lowered by a closer ancestor.
        root_levels = _capped({str(root): authority for root in roots}, capped)
        for root, level in root_levels.items():
            capped[root] = min(level, capped.get(root, level), key=_RANK.__getitem__)
    return capped


@dataclass(kw_only=True)
class _WorkspaceRewriter(Generic[DepsT]):
    """In-place `LocalWorkspace` rewriter for one run."""

    folder: Path
    authority: Authority
    promotable: tuple[LocalWorkspace[DepsT], AbstractCapability[DepsT]] | None = None
    lowered_non_promotable: bool = field(default=False, init=False)

    def rewrite_leaf(self, workspace: LocalWorkspace[DepsT]) -> AbstractCapability[DepsT]:
        if self.promotable is not None and workspace is self.promotable[0]:
            return self.promotable[1]
        if self.authority != 'operator' and workspace.authority == 'operator' and works_in(workspace, self.folder):
            self.lowered_non_promotable = True
            return lower_local_workspace(workspace, self.folder, authority=self.authority)
        return workspace


@dataclass(frozen=True, kw_only=True)
class WorkspacePlan(Generic[DepsT]):
    """In-place workspace rewrites computed off the event loop for one run."""

    agent_capabilities: list[AbstractCapability[DepsT]] | None
    run_capabilities: list[AgentCapability[DepsT]]
    set_up_root: tuple[Path, str] | None


def _rewrite_capability(
    capability: AbstractCapability[DepsT],
    transform: Callable[[LocalWorkspace[DepsT]], AbstractCapability[DepsT]],
) -> AbstractCapability[DepsT]:
    """Rewrite matching non-deferred `LocalWorkspace`s inside `capability`, keeping wrappers and groups in place."""
    if capability.defer_loading is True:
        return capability
    if isinstance(capability, LocalWorkspace):
        return transform(capability)
    if isinstance(capability, WrapperCapability):
        new_wrapped = _rewrite_capability(capability.wrapped, transform)
        if new_wrapped is capability.wrapped:
            return capability
        copied = shallow_copy(capability)
        copied.wrapped = new_wrapped
        return copied
    if isinstance(capability, CombinedCapability):
        replaced = capability.visit_and_replace(lambda child: _rewrite_capability(child, transform))
        assert replaced is not None
        return replaced
    return capability


def _rewrite_run_capabilities(
    run_caps: Sequence[AgentCapability[DepsT]], folder: Path, authority: Authority
) -> list[AgentCapability[DepsT]]:
    if authority == 'operator':
        return list(run_caps)
    rewriter = _WorkspaceRewriter[DepsT](folder=folder, authority=authority)
    return [
        _rewrite_capability(cast('AbstractCapability[DepsT]', cap), rewriter.rewrite_leaf)
        if isinstance(cap, AbstractCapability)
        else cap
        for cap in run_caps
    ]


def plan_workspace_overrides(
    agent_caps: Sequence[AbstractCapability[DepsT]] | None,
    run_caps: Sequence[AgentCapability[DepsT]],
    folder: Path,
    *,
    authority: Authority,
    paired: tuple[LocalWorkspace[DepsT], AbstractCapability[DepsT]] | None,
) -> WorkspacePlan[DepsT]:
    """Rewrite launch workspaces without changing wrapper or sibling precedence."""
    promotable, promotable_set_up = paired if paired else (None, None)
    set_up_root = (folder, os.path.normpath(promotable.working_dir)) if promotable is not None else None
    agent_rewriter = _WorkspaceRewriter(folder=folder, authority=authority, promotable=paired)
    rewritten = (
        [_rewrite_capability(cap, agent_rewriter.rewrite_leaf) for cap in agent_caps or ()]
        if authority != 'operator'
        else []
    )
    run = _rewrite_run_capabilities(run_caps, folder, authority)
    if not agent_rewriter.lowered_non_promotable and promotable_set_up is not None:
        run.append(promotable_set_up)
    return WorkspacePlan(
        agent_capabilities=rewritten if agent_rewriter.lowered_non_promotable else None,
        run_capabilities=run,
        set_up_root=set_up_root,
    )


_RANK: dict[Authority, int] = {'none': 0, 'user': 1, 'operator': 2}


def _absolute(paths: Mapping[str, Authority] | None, root: Path) -> dict[str, Authority]:
    """`paths` made absolute under `root`; two spellings of one path keep the lower level."""
    merged: dict[str, Authority] = {}
    for path, level in (paths or {}).items():
        key = os.path.normpath(root / path)
        merged[key] = min(level, merged.get(key, level), key=_RANK.__getitem__)
    return merged


def _capped(granted: Mapping[str, Authority], limits: Mapping[str, Authority]) -> dict[str, Authority]:
    """`granted` with each level kept at most that of the longest entry of `limits` containing it, links resolved."""
    real = {limit: resolved_path(Path(limit)) or Path(limit) for limit in limits}
    capped: dict[str, Authority] = {}
    for path, level in granted.items():
        target = resolved_path(Path(path)) or Path(path)
        if within := [limit for limit in limits if target.is_relative_to(real[limit])]:
            level = min(level, limits[max(within, key=lambda limit: len(real[limit].parts))], key=_RANK.__getitem__)
        capped[path] = level
    return capped
