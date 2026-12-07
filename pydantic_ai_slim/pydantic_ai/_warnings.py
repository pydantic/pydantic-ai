from __future__ import annotations

import warnings
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar

provider_field_warnings_suppressed: ContextVar[bool] = ContextVar('provider_field_warnings_suppressed', default=False)


@contextmanager
def suppress_provider_field_warnings() -> Generator[None]:
    """Build native tools from values the user didn't set on the tool directly, without warning them.

    Uses a context variable rather than `warnings.catch_warnings()`, which changes global state and so isn't safe when
    runs happen concurrently.
    """
    token = provider_field_warnings_suppressed.set(True)
    try:
        yield
    finally:
        provider_field_warnings_suppressed.reset(token)


class PydanticAIDeprecationWarning(UserWarning):
    """Warning emitted when a deprecated Pydantic AI API is used.

    Inherits from `UserWarning` instead of `DeprecationWarning` so that
    deprecations are visible by default at runtime, following the approach
    described in https://sethmlarson.dev/deprecations-via-warnings-dont-work-for-python-libraries.
    """


class CostCalculationFailedWarning(Warning):
    """Warning raised when cost calculation fails."""


class UsageExtractionFailedWarning(Warning):
    """Warning raised when usage extraction fails."""


class CostNotFoundWarning(Warning):
    """Warning raised when cost is not found."""


class UsageLimitUnavailableWarning(Warning):
    """Warning raised when some responses omit usage while a token or cost limit is configured."""


# TODO(v3): remove, with the deprecated hook names it aliases.
def alias_deprecated_hooks(cls: type, renames: Mapping[str, str]) -> None:
    """Keep a hook's old private name working on `cls`, in both directions, and warn when a subclass overrides it.

    Called from `__init_subclass__`, and once on the class that defines the hooks. An override of the old name also
    serves as the public name, and one of the public name wins over one of the old name. A class that defines only the
    public name gets the old one too, so an override that calls `super()` by the old name reaches it.
    """
    for old, new in renames.items():
        if old in cls.__dict__:
            warnings.warn(
                f'`{cls.__qualname__}.{old}` is deprecated, override the public `{new}` instead.',
                PydanticAIDeprecationWarning,
                # This function, `__init_subclass__`, `ABCMeta.__new__`, then the `class` statement.
                stacklevel=4,
            )
            if new not in cls.__dict__:
                setattr(cls, new, cls.__dict__[old])
        elif new in cls.__dict__:
            setattr(cls, old, cls.__dict__[new])
