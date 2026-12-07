"""Internal: an `AuthorityWorkspace` built from a level and path levels the way the operator's own settings state them."""

from __future__ import annotations as _annotations

import warnings
from collections.abc import Mapping

from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.messages import Authority

from .authority import AuthorityWorkspace
from .workspace import Workspace


def layered_authority_workspace(
    wrapped: Workspace, authority: Authority, path_authority: Mapping[str, Authority] | None
) -> AuthorityWorkspace:
    """`wrapped` in an `AuthorityWorkspace` whose `path_authority` can raise a level within its own `authority`.

    The operator's own `authority` and `path_authority` settings on a workspace capability, such as
    `LocalWorkspace`'s, use this: naming a path at a higher level declares the operator's own files. The framework's
    views, such as the walk-up one, use it to name paths outside the working directory at the wrapped workspace's
    level. Public callers state levels with `AuthorityWorkspace(lower=..., lower_all=...)`, which can only lower.
    """
    if not path_authority:
        # Nothing to raise, so this is what `AuthorityWorkspace(lower_all=authority)` states, and it is the same
        # durable policy: a run's explicit `workspace=` wrapper matches the one the capability builds.
        return AuthorityWorkspace(wrapped, lower_all=authority)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', PydanticAIDeprecationWarning)
        return AuthorityWorkspace(wrapped, authority=authority, path_authority=path_authority)
