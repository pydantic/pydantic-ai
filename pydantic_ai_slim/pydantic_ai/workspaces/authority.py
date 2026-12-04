"""A policy wrapper that caps the authority of a workspace's files."""

from __future__ import annotations

import warnings
from collections.abc import Mapping

from .._warnings import PydanticAIDeprecationWarning
from ..exceptions import UserError
from ..messages import Authority
from ._authority_paths import AuthorityLayer, lowest_authority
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
    and the longest matching path wins. A path outside the working directory is part of the workspace only when some
    `lower` entry names it, so naming it at `'operator'` includes it at the wrapped workspace's own level. Wrapping
    never raises a level: with several wrappers, a file gets the lowest level any of them gives it.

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
        if authority is None and path_authority is None:
            level: Authority = lower_all or 'operator'
            # A path is capped by `lower_all` too, so a level in `lower` never raises one.
            paths = {path: lowest_authority((path_level, level)) for path, path_level in (lower or {}).items()}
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
            level = authority or 'operator'
            paths = dict(path_authority or {})
        self._authority: Authority = level
        self._path_authority: dict[str, Authority] = paths
        if home_relative := [path for path in paths if path.startswith('~')]:
            # Read as relative, `~/x` would name `<working_dir>/~/x`, which the workspace's files can create.
            raise UserError(
                f'`lower` paths are workspace paths, so `~` is not expanded: got {home_relative[0]!r}. '
                'Pass an absolute path, or use `LocalWorkspace(path_authority=...)`, which expands `~` on this machine.'
            )

    def _authority_layers(self) -> list[AuthorityLayer]:
        return [*super()._authority_layers(), (self._authority, self._path_authority)]

    def durable_policy(self) -> tuple[object, ...]:
        return (self._authority, self._path_authority)


def layered_authority_workspace(
    wrapped: Workspace, authority: Authority, path_authority: Mapping[str, Authority] | None
) -> AuthorityWorkspace:
    """`wrapped` in an `AuthorityWorkspace` whose `path_authority` can raise a level within its own `authority`.

    This is for the operator's own `authority` and `path_authority` settings on a workspace capability, such as
    `LocalWorkspace`'s, where naming a path at a higher level declares the operator's own files. Everything else
    states levels with `AuthorityWorkspace(lower=..., lower_all=...)`, which can only lower.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', PydanticAIDeprecationWarning)
        return AuthorityWorkspace(wrapped, authority=authority, path_authority=path_authority or {})
