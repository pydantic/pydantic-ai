"""The settings capabilities add to a model request where it's sent, which are never recorded with it.

See [`AbstractCapability.resolve_model_settings`][pydantic_ai.capabilities.AbstractCapability.resolve_model_settings].
"""

from __future__ import annotations as _annotations

import warnings
from typing import TYPE_CHECKING, Any

from ._warnings import PydanticAIDeprecationWarning
from .settings import ModelSettings, merge_model_settings

if TYPE_CHECKING:
    from ._run_context import RunContext
    from .models import Model

__all__ = (
    'credential_header_names',
    'merge_request_settings',
    'resolve_request_settings',
    'sent_request_settings',
    'warn_recorded_credential_headers',
)

_CREDENTIAL_HEADER_NAMES = frozenset({'authorization', 'proxy-authorization', 'cookie'})
_CREDENTIAL_HEADER_SUFFIXES = ('-key', '-token', '-secret')


def merge_request_settings(base: ModelSettings | None, overrides: ModelSettings | None) -> ModelSettings | None:
    """Merge `overrides` over `base`: `extra_headers` header by header, other keys replaced.

    Header names are matched case-insensitively, as HTTP matches them, so an override of `authorization` replaces a
    base `Authorization` rather than sending both.
    """
    if (
        base
        and overrides
        and (headers := overrides.get('extra_headers'))
        and (base_headers := base.get('extra_headers'))
    ):
        replaced = {name.lower() for name in headers}
        merged = base | overrides
        merged['extra_headers'] = {
            **{name: value for name, value in base_headers.items() if name.lower() not in replaced},
            **headers,
        }
        return merged
    return merge_model_settings(base, overrides)


async def resolve_request_settings(run_context: RunContext[Any] | None, model: Model) -> ModelSettings | None:
    """The settings the run's capabilities add with `resolve_model_settings` to a request `model` sends.

    The capabilities of the runs this run was started in are asked first, so the run's own win a conflict.
    """
    from .models import ModelResolutionContext

    # A model called without a run, such as through `pydantic_ai.direct`, has no capabilities to ask.
    contexts = () if run_context is None else (*run_context._enclosing_runs, run_context)  # pyright: ignore[reportPrivateUsage]
    askable = [
        (ctx.agent, ctx.root_capability, ctx.deps)
        for ctx in contexts
        if ctx.agent is not None and ctx.root_capability is not None
    ]
    settings: ModelSettings | None = None
    for agent, capability, deps in askable:
        resolved = await capability.resolve_model_settings(ModelResolutionContext(agent=agent, deps=deps), model=model)
        settings = merge_request_settings(settings, resolved)
    return settings


async def sent_request_settings(
    model: Model, model_settings: ModelSettings | None, run_context: RunContext[Any]
) -> ModelSettings | None:
    """The settings `model` is called with: `model_settings`, plus what capabilities add with `resolve_model_settings`.

    A model that hands its requests to a durable unit is called with `model_settings` alone, which the unit records:
    the unit adds the capabilities' settings itself, where the request is sent.
    """
    if model._hands_requests_to_durable_unit():  # pyright: ignore[reportPrivateUsage]
        return model_settings
    return merge_request_settings(model_settings, await resolve_request_settings(run_context, model))


def credential_header_names(model_settings: ModelSettings | None) -> list[str]:
    """The credential-shaped names in `model_settings`'s `extra_headers`, such as `Authorization` or `X-Api-Key`."""
    return [
        name
        for name in (model_settings or {}).get('extra_headers') or {}
        if name.lower() in _CREDENTIAL_HEADER_NAMES or name.lower().endswith(_CREDENTIAL_HEADER_SUFFIXES)
    ]


def warn_recorded_credential_headers(model_settings: ModelSettings | None) -> None:
    """Warn about each credential-shaped `extra_headers` name in settings a durable engine records with a request."""
    for name in credential_header_names(model_settings):
        warnings.warn(
            f'The {name!r} header in `extra_headers` is recorded in the durable engine history with every model '
            "request. Return it from a capability's `resolve_model_settings`, which runs where the request is "
            "sent and is never recorded, or set it on the provider's HTTP client. Credential headers in the "
            'settings of a durable run are deprecated.',
            PydanticAIDeprecationWarning,
            stacklevel=2,
        )
