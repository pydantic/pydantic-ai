"""Warning categories and deprecation helpers shared across pydantic-ai-harness."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from pydantic_ai.capabilities.abstract import DeferLoading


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


def warn_argument_renamed(owner: str, old: str, new: str, *, note: str = '', stacklevel: int = 3) -> None:
    """Emit a `HarnessDeprecationWarning` that `<owner>(<old>=...)` is now `<owner>(<new>=...)`.

    `note` follows the new name, such as a unit change.
    """
    warnings.warn(
        f'`{owner}({old}=...)` has been renamed to `{owner}({new}=...)`{note}. '
        'Update the call; this deprecated alias will be removed in a future release.',
        category=HarnessDeprecationWarning,
        stacklevel=stacklevel,
    )


_SelectorT = TypeVar('_SelectorT')


def renamed_selector(
    owner: str, old: str, value: _SelectorT | None, tools: _SelectorT, *, stacklevel: int = 5
) -> _SelectorT:
    """Return `tools`, or a deprecated `<old>` tool selector in its place when one was passed, warning when it was.

    `stacklevel` defaults to reporting the caller of a dataclass `__post_init__`.
    """
    if value is None:
        return tools
    if tools != 'all':
        raise TypeError(f'Pass `tools` only: `{old}` is its deprecated name.')
    warn_argument_renamed(owner, old, 'tools', stacklevel=stacklevel)
    return value


class _NoTools(tuple[str, ...]):
    """A `tools` field's default when not passed: its own object, as every plain `()` is one."""


NO_TOOLS = _NoTools()


def tools_from_flag(
    owner: str,
    flag: str,
    value: bool | None,
    tools: Sequence[str],
    *,
    default: Sequence[str],
    tool: str,
    available: Sequence[str],
    stacklevel: int = 4,
) -> Sequence[str]:
    """Return `tools`, checked against `available`, with a deprecated `<flag>` bool that turned `tool` on folded in.

    `tools` is taken as passed when it isn't the `default` object. `stacklevel` defaults to reporting the caller of a
    dataclass `__post_init__`.
    """
    if value is not None:
        if tools is not default:
            raise TypeError(f'Pass `tools` only: `{flag}` is its deprecated form.')
        warnings.warn(
            f'`{owner}({flag}=...)` is deprecated: pass `{owner}(tools={(*default, tool) if value else tuple(default)!r})` instead. '
            'Update the call; this deprecated argument will be removed in a future release.',
            category=HarnessDeprecationWarning,
            stacklevel=stacklevel,
        )
        tools = (*default, tool) if value else tuple(default)
    if not isinstance(tools, Sequence) or isinstance(tools, str):
        raise TypeError(f'`{owner}.tools` must be a sequence of tool names, got {type(tools).__name__}.')
    if unknown := sorted(set(tools) - set(available)):
        raise ValueError(f'Unknown {owner} tools: {", ".join(unknown)}. Available: {", ".join(available)}.')
    return tools if isinstance(tools, tuple) else tuple(tools)


def warn_deferred_control(owner: str, defer_loading: DeferLoading, *, stacklevel: int = 4) -> None:
    """Emit a `UserWarning` when the safety control `owner` is deferred on its own.

    Its hooks do not run until the model loads it, so the model can avoid the control by never loading it.
    `stacklevel` defaults to reporting the caller of a dataclass `__post_init__`.
    """
    if defer_loading:
        warnings.warn(
            f'`{owner}(defer_loading={defer_loading!r})` does nothing until the model loads it, so the run goes unchecked '
            'until then. Keep it always on, or defer it inside the `CombinedCapability` of the tools it guards.',
            stacklevel=stacklevel,
        )
