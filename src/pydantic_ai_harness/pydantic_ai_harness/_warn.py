"""Deprecation warning machinery for renamed APIs and changed defaults.

Used by the compatibility shims left behind by the capability naming pass: a renamed
module keeps a shim package at its old path, and a renamed class keeps a module-level
`__getattr__` alias, both emitting `HarnessDeprecationWarning` through these helpers.
`warn_default_changed` covers an option whose default moved, where existing callers keep
working but get different behavior, `warn_argument_ignored` an argument that is still
accepted but no longer does anything, `warn_argument_renamed` an argument still accepted
under its old name, `renamed_selector` a tool selector now named `tools`, `tools_from_flag` a bool that turned
on an optional tool `tools=` now names,
`warn_callable_renamed` a method still callable under its old name, and
`renamed_duration_limit` a `resource_limits` dict still using the `max_duration_secs` key, and
`positional_args_deprecated` a constructor that went keyword-only but still takes its old positional calls.
`warn_deferred_control` is not a deprecation: it flags a safety control deferred on its own.
"""

from __future__ import annotations

import functools
import inspect
import warnings
import weakref
from collections.abc import Callable, Sequence
from copy import copy
from types import CodeType, FunctionType
from typing import TYPE_CHECKING, Literal, TypeVar

from typing_extensions import TypedDict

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


def warn_module_renamed(old: str, new: str, *, reason: str = '') -> None:
    """Emit a `HarnessDeprecationWarning` that `pydantic_ai_harness.<old>` is now `pydantic_ai_harness.<new>`.

    Called at import time from the shim package left at the old module path, so existing
    imports keep working with a clear pointer to the new location. `reason`, one or more
    sentences, says why, when the new name alone doesn't.
    """
    message = f'`pydantic_ai_harness.{old}` has been renamed to `pydantic_ai_harness.{new}`.'
    if reason:
        message += f' {reason}'
    warnings.warn(
        f'{message} Update your imports; this compatibility shim will be removed in a future release.',
        category=HarnessDeprecationWarning,
        stacklevel=2,
    )


def warn_default_changed(
    *, owner: str, option: str, old: object, new: object, impact: str, stacklevel: int = 4
) -> None:
    """Emit a `HarnessDeprecationWarning` that `<owner>`'s `<option>` default changed.

    For an option whose default moved to a value that changes behavior rather than breaking
    the call: existing code still runs, so nothing surfaces unless it is said out loud. Call
    this only when the caller left the option unset, so an explicit choice of either value
    stays silent, and call it once per construction rather than per use.

    `impact` states what the new default does differently; the rest of the message names the
    value that restores the old behavior and the value that keeps the new one without warning.
    `stacklevel` defaults to reporting the caller of a dataclass `__post_init__`.
    """
    warnings.warn(
        f'`{owner}` now defaults to `{option}={new!r}`; it previously defaulted to `{option}={old!r}`. '
        f'{impact} '
        f'Pass `{option}={old!r}` to restore the previous behavior, or `{option}={new!r}` to keep '
        f'the new one and silence this warning.',
        category=HarnessDeprecationWarning,
        stacklevel=stacklevel_past_positional_shim(stacklevel),
    )


def warn_class_renamed(old: str, new: str, module: str, *, new_module: str | None = None) -> None:
    """Emit a `HarnessDeprecationWarning` that class `<module>.<old>` is now `<new_module or module>.<new>`.

    Called from a module-level `__getattr__` that resolves the old class name to the new
    class, so `isinstance` checks and existing imports keep working. A renamed module's shim
    passes `new_module` so the message names the class's current home.
    """
    warnings.warn(
        f'`{module}.{old}` has been renamed to `{new_module or module}.{new}`. '
        f'Update your imports; this deprecated alias will be removed in a future release.',
        category=HarnessDeprecationWarning,
        stacklevel=3,
    )


def warn_argument_renamed(owner: str, old: str, new: str, *, note: str = '', stacklevel: int = 3) -> None:
    """Emit a `HarnessDeprecationWarning` that `<owner>(<old>=...)` is now `<owner>(<new>=...)`.

    For an argument accepted under its old name as an alias of the new one. `note` follows the new name, such as
    a unit change.
    """
    warnings.warn(
        f'`{owner}({old}=...)` has been renamed to `{owner}({new}=...)`{note}. '
        'Update the call; this deprecated alias will be removed in a future release.',
        category=HarnessDeprecationWarning,
        stacklevel=stacklevel_past_positional_shim(stacklevel),
    )


def warn_callable_renamed(old: str, new: str) -> None:
    """Emit a `HarnessDeprecationWarning` that `<old>()` is now `<new>()`.

    Called from the thin wrapper left under the old method name.
    """
    warnings.warn(
        f'`{old}()` has been renamed to `{new}()`. '
        'Update the call; this deprecated alias will be removed in a future release.',
        category=HarnessDeprecationWarning,
        stacklevel=3,
    )


SET_WORKING_DIR_ON_THE_WORKSPACE = (
    "commands/paths start in the workspace's working directory; set it on the workspace, e.g. "
    "`LocalWorkspace('./repo')`."
)
"""The fix for a removed working-directory argument, for `warn_argument_ignored`."""

PASS_WORKING_DIR = (
    "commands/paths start in the workspace's working directory; pass `working_dir='./repo'`, or set it on the "
    "workspace, e.g. `LocalWorkspace('./repo')`."
)
"""`SET_WORKING_DIR_ON_THE_WORKSPACE` for a capability that takes `working_dir=`."""


def warn_argument_ignored(owner: str, argument: str, fix: str, *, stacklevel: int = 4) -> None:
    """Emit a `HarnessDeprecationWarning` that `<owner>(<argument>=...)` is deprecated and now has no effect.

    For an argument whose job moved elsewhere: the value is accepted so existing code still
    constructs, but it is ignored, so the warning has to say what to do instead. `fix` is that
    instruction. `stacklevel` defaults to reporting the caller of a dataclass `__post_init__`.
    """
    warnings.warn(
        f'`{owner}({argument}=...)` is deprecated and ignored: {fix}',
        category=HarnessDeprecationWarning,
        stacklevel=stacklevel_past_positional_shim(stacklevel),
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
            stacklevel=stacklevel_past_positional_shim(stacklevel),
        )
        tools = (*default, tool) if value else tuple(default)
    if not isinstance(tools, Sequence) or isinstance(tools, str):
        raise TypeError(f'`{owner}.tools` must be a sequence of tool names, got {type(tools).__name__}.')
    if unknown := sorted(set(tools) - set(available)):
        raise ValueError(f'Unknown {owner} tools: {", ".join(unknown)}. Available: {", ".join(available)}.')
    return tools if isinstance(tools, tuple) else tuple(tools)


class _DurationLimit(TypedDict, total=False):
    max_duration_seconds: float
    max_duration_secs: float


_LimitsT = TypeVar('_LimitsT', bound=_DurationLimit)


def renamed_duration_limit(
    limits: _LimitsT | Literal['unlimited'] | None, owner: str, *, stacklevel: int = 4
) -> _LimitsT | Literal['unlimited'] | None:
    """Return `limits` with a deprecated `max_duration_secs` key moved to `max_duration_seconds`, warning about it.

    Called from the `__post_init__` of the dataclasses that take `resource_limits`, which store the result
    so that their per-run copies do not warn again.
    """
    if limits is None or limits == 'unlimited' or 'max_duration_secs' not in limits:
        return limits
    if 'max_duration_seconds' in limits:
        raise TypeError('Pass `max_duration_seconds` only: `max_duration_secs` is its deprecated name.')
    warnings.warn(
        f"`{owner}(resource_limits={{'max_duration_secs': ...}})` has been renamed to "
        f"`{owner}(resource_limits={{'max_duration_seconds': ...}})`. "
        'Update the call; this deprecated alias will be removed in a future release.',
        category=HarnessDeprecationWarning,
        stacklevel=stacklevel_past_positional_shim(stacklevel),
    )
    renamed = copy(limits)
    renamed['max_duration_seconds'] = renamed.pop('max_duration_secs')
    return renamed


def warn_deferred_control(owner: str, defer_loading: DeferLoading, *, stacklevel: int = 4) -> None:
    """Emit a `UserWarning` when the safety control `owner` is deferred on its own.

    Its hooks do not run until the model loads it, so the model can avoid the control by never loading it.
    `stacklevel` defaults to reporting the caller of a dataclass `__post_init__`.
    """
    if defer_loading:
        warnings.warn(
            f'`{owner}(defer_loading={defer_loading!r})` does nothing until the model loads it, so the run goes unchecked '
            'until then. Keep it always on, or defer it inside the `CombinedCapability` of the tools it guards.',
            stacklevel=stacklevel_past_positional_shim(stacklevel),
        )


_ClassT = TypeVar('_ClassT', bound=type)
_SHIM_INIT_CODES: set[CodeType] = set()
_CHECKED_INITS: weakref.WeakSet[FunctionType] = weakref.WeakSet()


def stacklevel_past_positional_shim(stacklevel: int) -> int:
    """Add one frame when `stacklevel` would blame `positional_args_deprecated`'s `__init__` wrapper.

    `stacklevel` is what the caller would pass to `warnings.warn()`. Direct calls and wrapped
    `@dataclass` subclasses have the shim frame on the stack; unwrapped subclasses (such as a
    `@dataclass` subclass that adds positional fields) do not, so both reach the caller.
    """
    frame = inspect.currentframe()
    for _ in range(stacklevel):
        # Only unreachable when called shallower than `stacklevel` frames (e.g. top-level REPL).
        if frame is None:  # pragma: no cover
            return stacklevel
        frame = frame.f_back
    # Shims can stack, like `reject_trigger_fields`' wrapper around this one's.
    while frame is not None and frame.f_code in _SHIM_INIT_CODES:
        stacklevel += 1
        frame = frame.f_back
    return stacklevel


def register_init_shim(code: CodeType) -> None:
    """Register another `__init__` wrapper's code, so a warning raised under it blames the caller."""
    _SHIM_INIT_CODES.add(code)


def _wrap_init(cls: type, kept: tuple[str, ...], accepted: frozenset[str], old_order: tuple[str, ...]) -> None:
    init = cls.__init__

    def __init__(self: object, *args: object, **kwargs: object) -> None:
        if len(kept) < len(args) <= len(old_order):
            names = old_order[len(kept) : len(args)]
            owner = type(self).__name__
            _check_moved_arguments(owner, names, kept, accepted, kwargs)
            _warn_positional_arguments(owner, names)
            kwargs.update(zip(names, args[len(kept) :]))
            args = args[: len(kept)]
        init(self, *args, **kwargs)

    functools.update_wrapper(__init__, init)
    _SHIM_INIT_CODES.add(__init__.__code__)
    _CHECKED_INITS.add(__init__)
    setattr(cls, '__init__', __init__)


def _maybe_wrap_subclass_init(
    subcls: type, kept: tuple[str, ...], base_accepted: frozenset[str], old_order: tuple[str, ...]
) -> None:
    sub_init = subcls.__init__
    # Non-Python `__init__` (e.g. a C `wrapper_descriptor`) cannot be inspected or weak-referenced.
    if not isinstance(sub_init, FunctionType):  # pragma: no cover
        return
    _CHECKED_INITS.add(sub_init)
    code = sub_init.__code__
    sub_kept = code.co_varnames[1 : code.co_argcount]
    sub_accepted = frozenset(code.co_varnames[1 : code.co_argcount + code.co_kwonlyargcount])
    # Wrap a subclass's freshly generated `@dataclass` `__init__` when it keeps the parent's positional
    # signature and accepts every parent field; a subclass that adds its own positional fields (or uses
    # `*args`/`**kwargs`) keeps its own `__init__` untouched.
    if (
        not (code.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS))
        and sub_kept == kept
        and base_accepted <= sub_accepted
    ):
        _wrap_init(subcls, kept, sub_accepted, old_order)


def positional_args_deprecated(*old_order: str) -> Callable[[_ClassT], _ClassT]:
    """Keep accepting a dataclass's old positional arguments until 1.0, with a `HarnessDeprecationWarning`.

    For a class whose constructor went keyword-only except for its subject. Apply it above `@dataclass`,
    passing every parameter the constructor took positionally before, in that order. Write the order out
    rather than deriving it, because the fields behind the `KW_ONLY` marker are free to move. A call that
    passes more positional arguments than the constructor now takes gets each extra one forwarded by
    keyword to the parameter that held its slot, with one warning per call. Type checkers still see the
    keyword-only signature `@dataclass` generates; this only keeps the old runtime calls working.

    `@dataclass` subclasses that do not add positional fields have their generated `__init__` wrapped
    lazily on first instantiation via `__new__`. `@dataclass` subclasses that add non-`KW_ONLY` fields
    keep their own positional signature. Construction-time warnings use `stacklevel_past_positional_shim`
    so both wrapped and unwrapped call paths report the caller.

    A name in `old_order` the constructor no longer takes stays in the list: a positional argument in its
    slot then raises `TypeError` instead of silently landing in the next field.
    """

    def decorate(cls: _ClassT) -> _ClassT:
        init = cls.__init__
        code = init.__code__
        # The parameters after `self`: the positional ones come first, then the keyword-only ones.
        kept: tuple[str, ...] = code.co_varnames[1 : code.co_argcount]
        accepted = frozenset(code.co_varnames[1 : code.co_argcount + code.co_kwonlyargcount])
        if old_order[: len(kept)] != kept:  # pragma: no cover
            raise TypeError(f'`{cls.__name__}` takes {kept} positionally, which `old_order` must start with.')

        _wrap_init(cls, kept, accepted, old_order)

        # `@functools.wraps(init)` keeps `inspect.signature(cls)` showing the dataclass `__init__` signature
        # on Python 3.11-3.12 (where `inspect` does not unwrap `__new__` to `object.__new__`), while
        # `@dataclass` subclasses define their own `__init__` earlier in the MRO so `inspect.signature(Sub)`
        # still sees `Sub.__init__`.
        def __new__(subcls: type[object], *args: object, **kwargs: object) -> object:
            if subcls.__init__ not in _CHECKED_INITS:
                _maybe_wrap_subclass_init(subcls, kept, accepted, old_order)
            return object.__new__(subcls)

        functools.update_wrapper(__new__, init)
        setattr(cls, '__new__', staticmethod(__new__))
        return cls

    return decorate


def _check_moved_arguments(
    owner: str, names: tuple[str, ...], kept: tuple[str, ...], accepted: frozenset[str], kwargs: dict[str, object]
) -> None:
    """Raise the `TypeError` a call would get if the positional arguments for `names` were passed by keyword."""
    for name in names:
        if name not in accepted:
            other_than = f' other than {", ".join(f"`{p}`" for p in kept)}' if kept else ''
            raise TypeError(
                f'{owner}() got a positional argument for `{name}`, which it no longer takes. '
                f'Pass every argument{other_than} by keyword.'
            )
        if name in kwargs:
            raise TypeError(f"{owner}() got multiple values for argument '{name}'")


def _warn_positional_arguments(owner: str, names: tuple[str, ...]) -> None:
    listed = ', '.join(f'`{name}`' for name in names)
    warnings.warn(
        f'Passing {listed} positionally to `{owner}` is deprecated; '
        f'pass {"it" if len(names) == 1 else "them"} by keyword. '
        'Positional arguments will stop working in 1.0.',
        category=HarnessDeprecationWarning,
        # Past this shim, and any wrapping it, to the caller.
        stacklevel=stacklevel_past_positional_shim(2),
    )
