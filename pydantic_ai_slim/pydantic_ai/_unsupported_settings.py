"""When a model warns that it ignores a setting: see `Model.unsupported_settings` and `UnsupportedSettingWarning`.

`suppress_warnings` also covers the other warnings a model emits while it prepares a request: `DeprecatedModelWarning`,
and the warning that Anthropic's strict-schema transformation removed a tool's constraints.
"""

from __future__ import annotations as _annotations

import warnings
from collections.abc import Generator, Iterable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

from .exceptions import UnsupportedSettingWarning
from .settings import ModelSettingName

if TYPE_CHECKING:
    from .realtime.settings import RealtimeModelSettingName

GUARANTEE_SETTINGS: dict[ModelSettingName, str] = {
    'timeout': ' Use `request_timeout` instead, which Pydantic AI enforces for every model.',
    'max_retries': '',
    'stop_sequences': '',
    'parallel_tool_calls': '',
    'extra_headers': '',
    'extra_body': '',
}
"""The settings a model warns about ignoring, with a hint to append to the warning.

These change what a request guarantees, so ignoring one silently would surprise the user. The other settings are
tuning knobs that a model ignores silently, so the same settings work across models.
"""

_TOOL_CALL_GUARANTEES = frozenset({'parallel_tool_calls', 'async_tool_calls'})
"""Settings that are a guarantee only when `False` and the request offers function tools."""

SUPPRESSED_WARNINGS: ContextVar[frozenset[ModelSettingName]] = ContextVar(
    'unsupported_setting_warnings_suppressed', default=frozenset()
)
"""The settings `Model.prepare_request` doesn't warn about, set by `suppress_warnings`.

For `thinking` and `thinking_summary`, the suppressed warning is that a provider-specific setting from the model's
`settings` takes precedence over them; for the others, that the model ignores them.
"""


_RAISED: ContextVar[bool] = ContextVar('unsupported_setting_warnings_raised', default=False)
"""Whether `warn_unsupported_settings` raises the `UnsupportedSettingWarning` instead of emitting it, set by `raise_warnings`."""


_RAISED_FOR_FALLBACK = '_pydantic_ai_raised_for_fallback'
"""The attribute that marks an `UnsupportedSettingWarning` `raise_warnings` had raised, rather than a warnings filter."""


def raised_for_fallback(warning: UnsupportedSettingWarning) -> bool:
    """Whether `warning` was raised by `raise_warnings`, for a `fallback_on` that names it, rather than by a filter."""
    return getattr(warning, _RAISED_FOR_FALLBACK, False) is True


@contextmanager
def raise_warnings() -> Generator[None]:
    """Raise the `UnsupportedSettingWarning` a model would emit for a request inside this block, instead of emitting it.

    For a fallback whose `fallback_on` names `UnsupportedSettingWarning`: the raised warning is the attempt's error, so
    the fallback moves on to the next model, as the warnings filter `'error'` would make it, but only for its own
    attempts. A suppressed warning (see `suppress_warnings`) isn't raised either.
    """
    token = _RAISED.set(True)
    try:
        yield
    finally:
        _RAISED.reset(token)


PREPARE_WARNINGS_SUPPRESSED: ContextVar[bool] = ContextVar('prepare_warnings_suppressed', default=False)
"""Whether a model doesn't emit the warnings about the request it prepares, set by `suppress_warnings()` without
arguments.

These are `DeprecatedModelWarning` and the strict-schema warning of `AnthropicModel`.
"""


@contextmanager
def suppress_warnings(settings: Iterable[ModelSettingName] | None = None) -> Generator[None]:
    """Don't warn about `settings` in `Model.prepare_request` calls inside this block.

    Without `settings`, don't emit any warning `prepare_request` emits: about each of the `GUARANTEE_SETTINGS` a model
    may ignore, about `thinking` and `thinking_summary`, which a provider-specific setting from the model's `settings`
    may take precedence over, about a model its provider deprecated, and about the constraints Anthropic's strict-schema
    transformation removes from a tool.

    For framework code that prepares a request without sending it (to resolve the output mode, count its tokens, or
    describe it on a span, possibly in a Temporal workflow), so a request warns once, when the model that sends it
    prepares it; and, with `settings`, for settings the user didn't choose, like the `stop_sequences` an MCP server's
    sampling request sends.
    """
    names = (*GUARANTEE_SETTINGS, 'thinking', 'thinking_summary') if settings is None else settings
    token = SUPPRESSED_WARNINGS.set(SUPPRESSED_WARNINGS.get() | frozenset(names))
    deprecation_token = PREPARE_WARNINGS_SUPPRESSED.set(settings is None or PREPARE_WARNINGS_SUPPRESSED.get())
    try:
        yield
    finally:
        PREPARE_WARNINGS_SUPPRESSED.reset(deprecation_token)
        SUPPRESSED_WARNINGS.reset(token)


def warn_unsupported_settings(
    model_id: str,
    settings: Mapping[str, object],
    unsupported: Iterable[str],
    *,
    has_function_tools: bool,
    guarantees: Mapping[ModelSettingName, str] | Mapping[RealtimeModelSettingName, str] = GUARANTEE_SETTINGS,
    stacklevel: int = 3,
) -> None:
    """Warn about each set setting in `guarantees` that the model `model_id` ignores (`unsupported`).

    Shared by `Model.prepare_request` and the realtime session, which passes its own `guarantees`, so both
    follow the same rule.
    """
    unsupported = frozenset(unsupported)
    suppressed = SUPPRESSED_WARNINGS.get()
    for name, hint in guarantees.items():
        if name not in settings or name not in unsupported or name in suppressed:
            continue
        # For these, only `False` is a guarantee, and only one about how function tools are called.
        if name in _TOOL_CALL_GUARANTEES and (settings.get(name) is not False or not has_function_tools):
            continue
        message = f'The `{name}` setting is not supported by model {model_id!r} and will be ignored.{hint}'
        if _RAISED.get():
            warning = UnsupportedSettingWarning(message)
            setattr(warning, _RAISED_FOR_FALLBACK, True)
            raise warning
        warnings.warn(message, UnsupportedSettingWarning, stacklevel=stacklevel)
