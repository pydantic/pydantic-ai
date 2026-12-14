"""Warning categories and deprecation helpers shared across pydantic-ai-harness."""

import warnings


class HarnessDeprecationWarning(UserWarning):
    """Warning emitted when a deprecated pydantic-ai-harness API is used.

    Inherits from `UserWarning` instead of `DeprecationWarning` so that deprecations are
    visible by default at runtime, matching Pydantic AI's `PydanticAIDeprecationWarning`.
    Silence every harness deprecation at once with:

    ```python
    import warnings
    from pydantic_ai_harness import HarnessDeprecationWarning

    warnings.filterwarnings('ignore', category=HarnessDeprecationWarning)
    ```
    """


class MCPReadOnlyNoToolsWarning(UserWarning):
    """`read_only=True` removed every tool from a hosted MCP server, so the agent gets none of its tools.

    The filter keeps only tools the server annotates with `readOnlyHint: true`, and some servers
    publish no annotations at all. Disable `read_only`, or filter this category when an empty
    toolset is intended.
    """


def warn_argument_renamed(owner: str, old: str, new: str, *, stacklevel: int = 3) -> None:
    """Emit a `HarnessDeprecationWarning` that `<owner>(<old>=...)` is now `<owner>(<new>=...)`."""
    warnings.warn(
        f'`{owner}({old}=...)` has been renamed to `{owner}({new}=...)`. '
        'Update the call; this deprecated alias will be removed in a future release.',
        category=HarnessDeprecationWarning,
        stacklevel=stacklevel,
    )
