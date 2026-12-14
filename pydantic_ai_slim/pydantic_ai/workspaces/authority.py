"""A policy wrapper that caps the authority of a workspace's files."""

from __future__ import annotations

from collections.abc import Mapping

from ..exceptions import UserError
from ..messages import Authority
from ._authority_paths import AuthorityLayer, authority_layer, with_path_authority
from .workspace import Workspace, WrapperWorkspace

__all__ = ('AuthorityWorkspace',)


class AuthorityWorkspace(WrapperWorkspace):
    """A [`Workspace`][pydantic_ai.workspaces.Workspace] whose files carry at most the given [authority][pydantic_ai.messages.Authority].

    Use `authority='none'` for files nobody on the application's side wrote, such as a cloned third-party
    repository or a sandbox another process filled, and `authority='user'` for the user's own files, such as
    their uploads. Every operation works as before. A capability that puts text read from the workspace in front
    of the model sends it with no more authority than
    [`authority_of`][pydantic_ai.workspaces.Workspace.authority_of] gives its file, as a
    [capability part](../capabilities/custom.md#capability-parts) whose source is
    [`WorkspaceSource.from_workspace`][pydantic_ai.messages.WorkspaceSource.from_workspace]. This changes how
    file text reaches the model; it doesn't restrict what the agent can do in the workspace.

    `authority` can also map paths to levels, such as `{'vendor': 'none'}` for a vendored dependency in the
    operator's repository. `'.'` is the working directory, along with any path outside it that another wrapper
    brings into the workspace; left out, it's `'operator'`, so a plain level is `{'.': level}`. Other paths resolve
    against the working directory (`~` is not expanded, so a path starting with it raises `UserError`), and the most
    specific path wins, so a file beats its directory. Naming a path outside the working directory brings it into the
    workspace, such as `{'/var/lib/my-app/authored': 'operator'}` for a directory of the operator's own.

    A path can be above its directory, such as `{'.': 'none', 'AGENTS.md': 'operator'}` for the operator's own
    instruction file in a cloned repository. That trusts whatever is at that path: in a directory someone else
    controls, they choose that file's contents. Wrapping never raises a level: with several wrappers, a file gets the
    lowest level any of them gives it.

    Args:
        wrapped: The workspace whose files' authority is capped.
        authority: The level of the workspace's files, or a level for each path.
        path_authority: Deprecated: put these paths in the `authority` mapping instead.
    """

    def __init__(
        self,
        wrapped: Workspace,
        *,
        authority: Authority | Mapping[str, Authority],
        path_authority: Mapping[str, Authority] | None = None,
    ):
        super().__init__(wrapped)
        authority = with_path_authority(authority, path_authority, owner='AuthorityWorkspace', stacklevel=2)
        layer = authority_layer(authority)
        self._authority: Authority = layer[0]
        self._path_authority: Mapping[str, Authority] = layer[1]
        if home_relative := [path for path in self._path_authority if path.startswith('~')]:
            # Read as relative, `~/x` would name `<working_dir>/~/x`, which the workspace's files can create.
            raise UserError(
                f'`authority` paths are workspace paths, so `~` is not expanded: got {home_relative[0]!r}. '
                'Pass an absolute path, or use `LocalWorkspace(authority=...)`, which expands `~` on this machine.'
            )

    def _authority_layers(self) -> list[AuthorityLayer]:
        return [*super()._authority_layers(), (self._authority, self._path_authority)]

    def durable_policy(self) -> tuple[object, ...]:
        return (self._authority, self._path_authority)
