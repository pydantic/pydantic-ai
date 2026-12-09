"""A policy wrapper that caps the authority of a workspace's files."""

from __future__ import annotations

import warnings
from collections.abc import Mapping

from .._warnings import PydanticAIDeprecationWarning
from ..exceptions import UserError
from ..messages import Authority
from ._authority_paths import AuthorityLayer, is_within
from .workspace import Workspace, WrapperWorkspace

__all__ = ('AuthorityWorkspace',)


class AuthorityWorkspace(WrapperWorkspace):
    """A [`Workspace`][pydantic_ai.workspaces.Workspace] whose files carry at most the [authority][pydantic_ai.messages.Authority] it states.

    Use `lower_all='none'` for files nobody on the application's side wrote, such as a cloned third-party
    repository or a sandbox another process filled, and `lower_all='user'` for the user's own files, such as
    their uploads. Every operation works as before. A capability that puts text read from the workspace in front
    of the model sends it with no more authority than
    [`authority_of`][pydantic_ai.workspaces.Workspace.authority_of] gives its file, as a
    [capability part](../capabilities/custom.md#capability-parts) whose source is
    [`WorkspaceSource.from_workspace`][pydantic_ai.messages.WorkspaceSource.from_workspace]. This changes how
    file text reaches the model; it doesn't restrict what the agent can do in the workspace.

    `lower` gives directories and files their own level, such as `'none'` for a vendored dependency in the
    operator's repository, and `lower_all` caps the whole workspace. Both can only state a level: the level a file
    gets is the lowest of the wrapped workspace's and the ones stated here, so a level above the wrapped workspace's
    has no effect, and `lower_all='none'` with `lower={'docs': 'user'}` leaves `docs` at `'none'`. To raise a level
    for the operator's own files, use [`LocalWorkspace`][pydantic_ai.capabilities.LocalWorkspace]'s `path_authority`.
    Paths resolve against the working directory (`~` is not expanded, so a path starting with it raises `UserError`),
    and the longest matching path wins. A `lower` path above `'none'` must be in the workspace
    the wrapper wraps: one outside its working directory that the wrapped workspace doesn't cover makes `authority_of`
    raise `UserError`, since naming a path brings it into the workspace, which only the operator may do, with
    [`LocalWorkspace`][pydantic_ai.capabilities.LocalWorkspace]'s `path_authority`. A path at `'none'` can be anywhere:
    it stays at `'none'` when an outer wrapper brings it into the workspace, such as a view that reads the working
    directory's ancestors. Wrapping never raises a level: with several wrappers, a file gets the lowest level any of
    them gives it.

    Args:
        wrapped: The workspace whose files' authority is capped.
        lower: A level for each path, which can only lower it.
        lower_all: A level for the whole workspace, which can only lower it.
        authority: Deprecated, use `lower_all`.
        path_authority: Deprecated, use `lower`.
    """

    def __init__(
        self,
        wrapped: Workspace,
        *,
        lower: Mapping[str, Authority] | None = None,
        lower_all: Authority | None = None,
        authority: Authority | None = None,
        path_authority: Mapping[str, Authority] | None = None,
    ):
        super().__init__(wrapped)
        self._strict = authority is None and path_authority is None
        if self._strict:
            # One layer per path, so no entry can raise another's level, and `lower_all` caps them all.
            paths: dict[str, Authority] = dict(lower or {})
            self._layers: list[AuthorityLayer] = [(lower_all or 'operator', {})]
            self._layers.extend(('operator', {path: level}) for path, level in paths.items())
            self._policy: tuple[object, ...] = ('lower', lower_all or 'operator', paths)
        else:
            if lower is not None or lower_all is not None:
                raise UserError(
                    'Pass `lower` and `lower_all`, or the deprecated `authority` and `path_authority`, not both.'
                )
            # TODO(v3): remove `authority` and `path_authority`, along with the layers `LocalWorkspace` and the
            # workspace capabilities build with `layered_authority_workspace`.
            warnings.warn(
                '`authority` and `path_authority` on `AuthorityWorkspace` are deprecated and will be removed in v3; '
                "use `lower_all` and `lower`, which can only lower a level. To raise a level for the operator's "
                'own files, use `LocalWorkspace(path_authority=...)`.',
                PydanticAIDeprecationWarning,
                stacklevel=2,
            )
            paths = dict(path_authority or {})
            self._layers = [(authority or 'operator', paths)]
            self._policy = (authority or 'operator', paths)
        if home_relative := [path for path in paths if path.startswith('~')]:
            # Read as relative, `~/x` would name `<working_dir>/~/x`, which the workspace's files can create.
            raise UserError(
                f'`lower` paths are workspace paths, so `~` is not expanded: got {home_relative[0]!r}. '
                'Pass an absolute path, or use `LocalWorkspace(path_authority=...)`, which expands `~` on this machine.'
            )

    def _check_authority_layers(self, root: str, layers: list[AuthorityLayer], written: list[AuthorityLayer]) -> None:
        if not self._strict:
            return
        # `lower` only lowers: a path it names outside what the wrapped workspace covers would join the workspace.
        paths = self.paths
        own = len(self._layers)
        zones = [root, *(key for _, entries in layers[:-own] for key in entries)]
        # The paths as written: a link among them that leads outside only has its target covered, which isn't a name.
        # A path at `'none'` may be outside: it joins the workspace at the level a path outside it has, so it can't
        # raise anything, and it keeps the path at `'none'` once an outer wrapper, such as a walk-up view, names it.
        for path, level in (item for _, entries in written[-own:] for item in entries.items()):
            if level != 'none' and not any(is_within(path, zone, sep=paths.sep) for zone in zones):
                raise UserError(
                    f'`lower` names {path!r}, which is outside the workspace: it can only lower the level of a '
                    'path the wrapped workspace covers. An operator declares its own files outside the '
                    'working directory with `LocalWorkspace(path_authority=...)`.'
                )

    def _only_lowers(self) -> bool:
        return self._strict

    def _authority_layers(self) -> list[AuthorityLayer]:
        return [*super()._authority_layers(), *self._layers]

    def durable_policy(self) -> tuple[object, ...]:
        return self._policy
